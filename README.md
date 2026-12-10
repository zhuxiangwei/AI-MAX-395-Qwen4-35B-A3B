# AI-MAX-395-Qwen4-35B-A3B — Qwen4-35B-A3B 本地推理部署工程

AMD Ryzen AI Max+ 395（Strix Halo）128 GB 统一内存推理机上的 **Qwen4-35B-A3B BF16 主力推理底座**（MoE 35B 总参 / 每 token 激活 3B，512K 上下文，文本/图片/视频；Q8 档已下线）。姊妹仓库：主仓 [AI-MAX-395](https://github.com/zhuxiangwei/AI-MAX-395)、[Qwen3.8](https://github.com/zhuxiangwei/AI-MAX-395-Qwen3.8)、[Hy4-flash](https://github.com/zhuxiangwei/AI-MAX-395-Hy4-flash)、[Inkling2mini](https://github.com/zhuxiangwei/AI-MAX-395-Inkling2mini)。

仓库内容：**部署配置（router preset 段）、模型部署要点、实测性能基线**。

> 已脱敏的公开副本：密钥为占位符，路径为示例。四服务（llama-router / strata-hy4 / strata-inkling / comfyui）共用统一内存/GTT，**互斥**，同一时刻只跑一个；切换需重启整机才能彻底归还 GTT（llama.cpp 冷启动实测 27 s）。

**占位符约定**：

| 占位符 | 替换为 |
|--------|--------|
| `/home/user` | 实际部署用户的主目录（systemd **user** unit 里也可用 `%h`） |
| `LLAMA_API_KEY` 环境变量 | 自行生成的随机密钥，如 `export LLAMA_API_KEY=$(openssl rand -hex 16)` |

---

## 1. 部署前提

- **APU**：AMD Ryzen AI Max+ 395 w/ Radeon 8060S（**gfx1151**），16C/32T；128 GB LPDDR5X 统一内存（CPU/GPU 共享），推理可用约 124 GB
- **GTT 124 GB**，GRUB 内核参数：
  `amd_iommu=off amdgpu.gttsize=126976 processor.max_cstate=1 ttm.pages_limit=32505856 ttm.page_pool_size=32505856 amdgpu.no_system_mem_limit=1`
- **ROCm 7.14**（`/opt/rocm/core-7.14`）

⚠️ **`ttm.pages_limit` 必须与 `amdgpu.gttsize` 对齐**（页数 = GiB × 262144）。

---

## 2. Qwen4-35B-A3B BF16 · llama.cpp

### 2.1 部署终态

| 项 | 值 |
|---|---|
| 模型 | `Qwen4-35B-A3B-BF16`，MoE 35B 总参 / 每 token 激活 3B，三分片 33.63 + 33.28 + 38.15 G（第三片含 engram 表）+ 独立 MTP 3.6 G；512K 上下文 |
| 权重 | 三分片 33.63 + 33.28 + 38.15 G（第三片含 engram 表）+ 独立 MTP 3.6 G，来源 `unsloth/Qwen4-35B-A3B-GGUF` |
| mmproj | `mmproj-Qwen4-35B-A3B-BF16.gguf`（861 M） |
| 引擎 | llama.cpp **v1.1.1**（`build-hip714-v1.1.1`；PR #33626 引入 Qwen4，内部架构 `qwen4exp`/`qwen4_moe`；v1.1.0 及更早报 `qwen4_moe is not supported`） |
| 服务 | `llama-router.service` → `llama-router.sh`（router `--host 0.0.0.0` :8080，`--models-max 1`），模型参数在 `router-preset.ini`；内网 `http://192.168.3.123:8080/v1` 与公网 `https://dashenzhiyan.com/v1` 双入口 |
| ctx / 预算 | **524288（512K，本机限用）** / `reasoning-budget 262144`（模型卡：推理上限 262144、最终回复 131072） |
| 采样 | 思考模式 temp 1.0 / top_p 0.95 / top_k 20 / min_p 0 / presence 0 / repeat 1.0（模型卡值；非思考模式为 0.7 / 0.80 / 1.5，本机固定思考模式故不用） |
| 草稿加速 | `spec-type draft-mtp` + `spec-draft-n-max 2` + `spec-draft-model` 指向独立 `mtp-Qwen4-35B-A3B-BF16.gguf`（3.6 G） |
| 内存优化 | `load-mode none` + `lazy-mode on` + `override-tensor per_layer_token_embd=CPU`（20B n-gram 表走 CPU/磁盘按需读） |
| KV cache | `kv-unified 1` + `cache-ram = 0` + `cache-idle-slots = 0` |
| 思考 | `reasoning = on`（= `enable_thinking=true`）+ `reasoning-effort xhigh` + `chat-template-kwargs {"preserve_thinking": true}` |
| 视觉 | ✅ 图片 + 视频（实测红图答 "Red"，prompt 47 tok；预热后 `/v1/models` 模态补齐为 `[text,image,video]`）。视频走 PATH 中 ffmpeg 8.0.1 抽帧（默认 4 fps） |

**模型 id 约定**：router 模式按 `--models-dir` 扫描文件名，分片模型的实际 id 是 `Qwen4-35B-A3B-BF16-00001-of-00003`（**带分片后缀**），preset 段名必须与之一致，否则参数不生效（会退回默认 4 slots / 1M ctx）。段另配请求别名 `Qwen4-35B-A3B-BF16`，可用短名调用但返回 id 仍为段名。其余分片注册为 unloaded 幽灵项，不影响使用。传错模型名报 `model_not_found`。

**preset 组织**：`router-preset.ini` 内含两段（`[Qwen3.8-27B-UD-Q8_K_XL]` 与 `[Qwen4-35B-A3B-BF16-00001-of-00003]`），两模型共用同一 router、按需加载其一（`--models-max 1`）。本仓 `router-preset-qwen4.ini` 只含 35B 段，部署时把该段并入 `~/models/llamacpp/router-preset.ini`。BF16 段须 `load-mode none`（`mmap + override-tensor=CPU` 会卡死加载），`lazy-mode on`（表 38 G 常驻会贴边 124 G）。

⚠️ preset **不接受 `repetition-penalty`**（CLI 参数名是 `--repeat-penalty`，默认 1.00 = disabled，已满足模型卡要求，勿写入 preset 否则 router 初始化失败）。

### 2.2 内存账

512K + MTP 长任务实测 used **94 G / 124 G**，可用 30 G。30 层 Gated DeltaNet 状态固定不随 ctx 涨，仅 10 层 QSA 有 KV；第三分片 38.15 G 的 engram 表按 `lazy-mode on` 从 SSD 按需读，不常驻。

### 2.3 实测性能

| 指标 | 值 |
|---|---|
| 样本 / TG 中位 | 327 任务 / **28.2 t/s**（0–50K），13.8（448K） |
| PP 中位 | 296 t/s（0–50K）→ 52（448K） |
| MTP 接受 | 0.69–0.77 全程稳定，与上下文长度无相关 |
| ctx 范围 / 峰值 | 12,431–447,550（512K 的 85%） |
| TG 衰减 | 28.2→13.8（**−51%**，12K→448K）；prefill **−82%** |
| 生成量 / eval | 255,453 tok / 累计 4.1 h |
| 最长单次 | 5,021 tok / 421 s / TG 11.9 |
| 失败 / 截断 | 0 / 0 |

LCP 前缀复用生效：prompt_n 增量中位 238 token（均值 749，最大 24,710），prefill 只占少量比例；engram 表 lazy 按需读未造成卡顿（MTP 稳定可证）。TG 衰减为 attention/带宽的架构性代价，扩 ctx 无收益，超长文档应走检索/分段。

**选型定位**：日常多轮 agent 首选（BF16 源精度无损、512K ctx、长任务内存 94 G 可用 30 G）。Q8 档已下线，历史基线 38–41→10.2 t/s（650K，−75%），BF16 起点低约 25% 但衰减率更低。长文档**单轮**冷读用 Inkling（prefill 更快但 160K+ 极慢）；纯速度短上下文用 Hy4-Flash。

## 3. 引擎构建（ROCm / gfx1151）

```bash
cd ~/llama.cpp
git -c http.version=HTTP/1.1 pull --ff-only --depth=1
git -c http.version=HTTP/1.1 fetch --depth=1 origin tag v1.1.1
git checkout --detach v1.1.1

export ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm
cmake -B build-hip714-v1.1.1 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_RPC=OFF \
  -DGPU_TARGETS=gfx1151 \
  -DGGML_HIP_GRAPHS=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON \
  -DGGML_HIP_RCCL=OFF -DGGML_HIP_EXPORT_METRICS=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_IS_DEV=OFF
cmake --build build-hip714-v1.1.1 -j16
```

- ⚠️ 升级流程固定：先 pull 主线，再 checkout release tag，最后编译；切换源码后**必须重新 cmake configure**。
- ⚠️ **删/换构建目录前必须先重启服务**（运行中进程靠 inode 存活，下一次 spawn 必败）。
- 运行时 env：`ROCBLAS_USE_HIPBLASLT=1`，`LD_LIBRARY_PATH` 含 `/opt/rocm/core-7.14/lib` 与构建 `bin/`。

## 4. 服务安装与文件清单

| 文件 | 部署位置 | 用途 |
|------|---------|------|
| `llama-router.service` / `llama-router.sh` | `~/.config/systemd/user/` / `~/scripts/` | router（`llama-router.sh` 见 Qwen3.8 姊妹仓库） |
| `router-preset-qwen4.ini` | 并入 `~/models/llamacpp/router-preset.ini` | 35B preset 段 |
| `rocm-wait-devices.sh` | `~/scripts/` | ExecStartPre：开机后设备节点由 udev 延迟创建，显式轮询兜底 |

模型权重不入库（体积原因）：BF16 三分片 + mmproj-BF16 + MTP-BF16 从 ModelScope / hf-mirror.com 获取。

---

*硬件：AMD Ryzen AI Max+ 395 · 128 GB 统一内存（GTT 124G）· ROCm 7.14 · llama.cpp v1.1.1 + Qwen4-35B-A3B BF16（三分片 + 独立 MTP + mmproj BF16）*
