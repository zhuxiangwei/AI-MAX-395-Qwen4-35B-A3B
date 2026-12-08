# AI-MAX-395-Qwen4-35B-A3B — Qwen4-35B-A3B 本地推理部署工程

AMD Ryzen AI Max+ 395（Strix Halo）128 GB 统一内存推理机上的 **Qwen4-35B-A3B Q8 主力推理底座**（MoE 35B 总参 / 每 token 激活 3B，原生 1M 上下文，文本/图片/视频）。姊妹仓库：主仓 [AI-MAX-395](https://github.com/zhuxiangwei/AI-MAX-395)、[Qwen3.8](https://github.com/zhuxiangwei/AI-MAX-395-Qwen3.8)、[Hy4-flash](https://github.com/zhuxiangwei/AI-MAX-395-Hy4-flash)、[Inkling2mini](https://github.com/zhuxiangwei/AI-MAX-395-Inkling2mini)。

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

## 2. Qwen4-35B-A3B Q8 · llama.cpp

### 2.1 部署终态

| 项 | 值 |
|---|---|
| 模型 | `Qwen4-35B-A3B-UD-Q8_K_XL`，MoE 35B 总参 / 每 token 激活 3B，另含 20B n-gram 表（PLE）+ 2B MTP；原生 1M 上下文 |
| 权重 | 双分片 `...-00001-of-00002.gguf`（40.53 G，主体+MTP）+ `...-00002-of-00002.gguf`（21.76 G，n-gram 表），ModelScope `unsloth/Qwen4-35B-A3B-GGUF` |
| mmproj | `mmproj-Qwen4-35B-A3B-F16.gguf`（899 M） |
| 引擎 | llama.cpp **v1.1.1**（`build-hip714-v1.1.1`；PR #33626 引入 Qwen4，内部架构 `qwen4exp`/`qwen4_moe`；v1.1.0 及更早报 `qwen4_moe is not supported`） |
| 服务 | `llama-router.service` → `llama-router.sh`（router :8080，`--models-max 1`），模型参数在 `router-preset.ini` |
| ctx / 预算 | **1048576（原生 1M）** / `reasoning-budget 262144`（模型卡：推理上限 262144、最终回复 131072） |
| 采样 | 思考模式 temp 1.0 / top_p 0.95 / top_k 20 / min_p 0 / presence 0 / repeat 1.0（模型卡值；非思考模式为 0.7 / 0.80 / 1.5，本机固定思考模式故不用） |
| 草稿加速 | `spec-type draft-mtp` + `spec-draft-n-max 2`（内置 MTP 头，无 sidecar） |
| 内存优化 | `load-mode mmap` + `lazy-mode on` + `override-tensor per_layer_token_embd=CPU`（20B n-gram 表走 CPU/磁盘按需读） |
| KV cache | `cache-ram = 0` + `cache-idle-slots = 0` + `slot-prompt-similarity 0.8` |
| 思考 | `reasoning = on`（= `enable_thinking=true`）+ `reasoning-effort xhigh` + `chat-template-kwargs {"preserve_thinking": true}` |
| 视觉 | ✅ 图片 + 视频（实测红图答 "Red"，prompt 47 tok；预热后 `/v1/models` 模态补齐为 `[text,image,video]`）。视频走 PATH 中 ffmpeg 8.0.1 抽帧（默认 4 fps） |

**模型 id 约定**：router 模式按 `--models-dir` 扫描文件名，分片模型的实际 id 是 `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002`（**带分片后缀**），preset 段名必须与之一致，否则参数不生效（会退回默认 4 slots / 1M ctx）。第二分片也会被注册为独立条目（unloaded 幽灵项），不影响使用。传错模型名报 `model_not_found`。

**preset 组织**：`router-preset.ini` 内含两段（`[Qwen3.8-27B-UD-Q8_K_XL]` 与 `[Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002]`），两模型共用同一 router、按需加载其一（`--models-max 1`）。本仓 `router-preset-qwen4.ini` 只含 35B 段，部署时把该段并入 `~/models/llamacpp/router-preset.ini`。

⚠️ preset **不接受 `repetition-penalty`**（CLI 参数名是 `--repeat-penalty`，默认 1.00 = disabled，已满足模型卡要求，勿写入 preset 否则 router 初始化失败）。

### 2.2 内存账

加载后 used 约 **72 G / 125 G**，available 约 53 G（KV 约 23 G）。30 层 Gated DeltaNet 状态固定不随 ctx 涨，仅 10 层 QSA 有 KV——这是 1M 上下文能落位的关键。

### 2.3 实测性能

| 指标 | 值 |
|---|---|
| 样本 / TG 中位 | 280 请求 / **28.47 t/s**（另 57 次真实 agent 任务 28.47） |
| PP 中位 | 231.41 t/s |
| MTP 接受 | 67.5%（冒烟 80%） |
| 峰值 ctx | 165K（大样本 198,171） |
| TG 衰减 | 38.4→27.2（**−29%**，0–32K→128–200K） |
| 最长单次 | 25,916 tok / TG 34.1 |
| 失败 / 截断 | 0 / 0 |

冷读 ≥5k 占 7.1%，占 prefill 时间 53.3%；LCP 前缀命中 258/280（92.1%，相似度中位 0.995），prefill 仅占引擎计算 6.0%。

**选型定位**：日常多轮 agent 首选（TG 28.47、1M ctx、内存余量 41%、长上下文衰减仅 29%）。长文档**单轮**冷读用 Inkling（prefill 更快但 160K+ 极慢）；纯速度短上下文用 Hy4-Flash。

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

模型权重不入库（体积原因）：双分片 + mmproj F16 从 ModelScope / hf-mirror.com 获取。

---

*硬件：AMD Ryzen AI Max+ 395 · 128 GB 统一内存（GTT 124G）· ROCm 7.14 · llama.cpp v1.1.1 + Qwen4-35B-A3B UD-Q8_K_XL（双分片 + 内置 MTP + mmproj F16）*
