# AI-MAX-395-Qwen4-35B-A3B — Qwen4-35B-A3B 双档本地推理部署工程

AMD Ryzen AI Max+ 395，Strix Halo，128 GB 统一内存推理机上的 **Qwen4-35B-A3B 双档推理工程**。MoE 35B 总参 / 每 token 激活 3B。原生支持文本/图片/视频。

**UD-Q8_K_XL 走 Strata @ 1M，根默认**。**BF16 走 llama.cpp @ 1M，互补档，lazy + cache-ram 16G**。

姊妹仓库：主仓 [AI-MAX-395](https://github.com/zhuxiangwei/AI-MAX-395)、[Inkling2mini](https://github.com/zhuxiangwei/AI-MAX-395-Inkling2mini)、[Qwen3.8](https://github.com/zhuxiangwei/AI-MAX-395-Qwen3.8)、[Mistral-5-Nano](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano)、[Muse-Glimmer-1.5-30B](https://github.com/zhuxiangwei/AI-MAX-395-Muse-Glimmer-1.5-30B)、[Hy4.1-flash](https://github.com/zhuxiangwei/AI-MAX-395-Hy4.1-flash)、[MiniMax-H3](https://github.com/zhuxiangwei/AI-MAX-395-MiniMax-H3)。

仓库内容：部署终态、权重/引擎、实测性能基线、选型，以及两档脱敏配置/服务副本。生产真源在推理机：Strata 配置 `~/.config/strata/runs/strata-qwen4-q8.json`，llama.cpp 配置 `~/models/llamacpp/router-preset.ini` 的 Qwen4 段。仓库副本路径占位，密钥为占位符。

**占位符约定**

| 占位符 | 替换为 |
|--------|--------|
| `/home/user` | 实际部署用户的主目录 |
| `LLAMA_API_KEY` | 自行生成的随机密钥，环境变量注入 `llama-router.sh`，勿硬编码入库 |
| `CHANGE_ME_TO_A_RANDOM_SECRET` | `strata-qwen4-q8.json` 的 `api_key`，换成随机密钥 |
| `your-public-host.example` | 允许访问的公网入口域名，写入 `allowed_hosts` |

systemd user unit 里也可用 `%h` 代替 `/home/user`。

---

## 1. 部署前提

- **APU**：AMD Ryzen AI Max+ 395 w/ Radeon 8060S，gfx1151，16C/32T；128 GB LPDDR5X 统一内存，CPU/GPU 共享，推理可用约 124 GB。
- **GTT 124 GB**，GRUB 内核参数：`amd_iommu=off amdgpu.gttsize=126976 processor.max_cstate=1 ttm.pages_limit=32505856 ttm.page_pool_size=32505856 amdgpu.no_system_mem_limit=1`。
- **ROCm 7.14.1**，路径 `/opt/rocm/core-7.14`。
- **互斥**：llamacpp / comfyui / strata inkling / mistral / glimmer / hy4 / qwen4 共 7 个 target，共用统一内存/GTT，同一时刻只跑一个。切换需整机重启，`qie_ai strata qwen4` 或 `qie_ai llamacpp`。

⚠️ `ttm.pages_limit` 必须与 `amdgpu.gttsize` 对齐，页数 = GiB × 262144。另需 `amdgpu.no_system_mem_limit=1`。

---

## 2. 档位一：UD-Q8_K_XL · Strata @ 1M，根默认

| 项 | 值 |
|---|---|
| 模型 id | `qwen4-35b-a3b-ud-q8_k_xl`，客户端 `lan-llm/qwen4-35b-a3b-ud-q8_k_xl` |
| 权重 | Unsloth UD-Q8_K_XL：shard1 40.53 G + PLE Q8_0 21.76 G |
| 预处理产物 | `prepared/UD-Q8_K_XL/` 含 trunk40 38.8 GB + `mtp-rt` 923 MiB + expert-profile；`packs/qwen4-35b-a3b-ud-q8_k_xl/` 3.4 GB；额外占盘约 41.5 GB |
| 草稿 | MTP K=3，`mtp-rt` 923 MiB，`--spec 3 --spec-min-p 0.5` |
| 视觉 | mmproj BF16 0.9 G |
| 引擎 | Strata 0.2.44 / Control 0.1.96 / `strata-q4-lite` 0.1.94，hip-halo |
| 服务 | `strata-qwen4.service`，user 级，与其余四个 strata unit `Conflicts=` 互斥 |
| 切换 | `qie_ai strata qwen4` |
| 日志 | `~/logs/strata/run-qwen4.log` + `qwen4-engine.log` |
| ctx | 1048576，1M 原生上限 |
| KV | fp16，不降档；`--parallel 1`、Vision on |
| 加载 | `--ple-io ram`，启动 7.3 s 内 mlock 整张 21.76 GB PLE 表，prompt/token 路径零 SSD 读 |
| 内存 | `--vram-reserve-mib 512`、`--prefill 4096`；1M 实测 29 s 就绪，used 91 GiB / available 33 GiB，swap 40 KiB；`expert cache 10240 slots, 31.88 GiB of VRAM` 完整保留 |
| 会话缓存 | `--conversation-cache-mib 24064` + SSD tier `conversation-spill/`，显式 `--conversation-spill-mib 65536`，64 GiB，引擎默认 32 GiB。仅停车会话 KV，不读权重 |
| 采样 | temp 1.0 / top_p 0.95 / top_k 20 / min_p 0 / presence 0 |
| 思考 | `reasoning_effort xhigh`、`reasoning_budget_tokens 131072`、`thinking on`、`ui_thinking_written on` |
| 客户端 max_tokens | 256000 = 思考 131072 + 回复 124928。Strata 服务端硬上限 256000，客户端传 262144 会被裁至 256000。opencode / WorkBuddy 均已对齐 256000 |

不重新量化，权重与 llama.cpp Q8 同源。

**1M 拉满冒烟**：128K 冷 prompt prefill 1383.6 t/s，生成 64 tok 73.5 tok/s，MTP 38/39。首次冷启动因 page cache 冷触发约 64 GB 存储读 / 81,616 major faults；同长度热态复测 0.0 MB 读 / 0 major faults。

**`--ple-io ram` A/B**，同口径 256 tok 输出：

| 指标 | file tier | `--ple-io ram` |
|---|---|---|
| 存储读 4K / 64K / 256K | 255 / 3007.7 / 10912.7 MB | 0 / 0 / 0 |
| prefill 4K | 1361 t/s | 1609 t/s，+18.2% |
| prefill 64K | 1427 t/s | 1442 t/s，+1.0% |
| prefill 256K | 1296 t/s | 1301 t/s，+0.3% |
| decode | — | 基本不变 |
| 可用内存 | 65 GiB | 45 GiB，锁约 21 GiB |

启动慢约 7 s。收益主要是消除 SSD 读与短 prompt 延迟。

---

## 3. 档位二：BF16 · llama.cpp @ 1M，互补档 lazy

| 项 | 值 |
|---|---|
| preset 段名 = 返回 id | `Qwen4-35B-A3B-BF16-00001-of-00003`，带分片后缀 |
| 请求别名 | `Qwen4-35B-A3B-BF16` |
| 权重 | 三分片 33.63 + 33.28 + 38.15 G + mmproj BF16 861 M + 独立 MTP BF16 3.6 G，来源 `unsloth/Qwen4-35B-A3B-GGUF` |
| 引擎 | llama.cpp v1.2.0，`build-hip714-1.2.0`，ROCm 7.14.1 |
| 服务 | `llama-router.service` → `llama-router.sh`，与 27B 共用 router，`--models-max 1`，`0.0.0.0:8080` |
| 切换 | `qie_ai llamacpp` |
| ctx | 1048576，lazy 档 |
| 思考预算 | `reasoning-budget 131072` = 思考 131072 + 回复 131072 |
| 客户端 max_tokens | 262144。llama.cpp 侧无 256000 裁剪 |
| 采样 | temp 1.0 / top_p 0.95 / top_k 20 / min_p 0 / presence 0 / repeat 1.0 |
| 思考 | `reasoning on` + `reasoning-effort xhigh` + `chat-template-kwargs {"preserve_thinking": true}` |
| 草稿 | `spec-type draft-mtp` + `spec-draft-n-max 2` + `spec-draft-model mtp-Qwen4-35B-A3B-BF16.gguf` |
| 加载 | `load-mode none` + `lazy-mode on` + `override-tensor per_layer_token_embd=CPU` |
| KV | `kv-unified 1` + `cache-ram 16384` + `cache-idle-slots 1`；`parallel 1` + `slot-prompt-similarity 0.8` |
| 视觉 | ✅ 图片 + 视频 |

- 段名必须匹配文件名，否则参数失效退回 4 slots / 1M。返回 id 与 `/v1/models` 仍显示段名。第二分片注册为 unloaded 幽灵项，无害。
- 第三分片 40.96 G 含 n-gram engram 表，张量 `per_layer_token_embd.weight`。
- `lazy-mode on`：权重/PLE 数据按需从 SSD 读，page cache 可驱逐。
- ⚠️ `mmap` + `override-tensor=CPU` 会卡在加载阶段，须 `load-mode none`。
- 冷启动 `/v1/models` 只报 `[text,image]`，媒体请求触发后补齐 video。

**1M lazy 档内存**：三分片 105.06 GiB + mmproj 0.84 + MTP 3.50 = 109.40 GiB 固定占用。全量常驻档下 124 GiB UMA 仅余 4–8 GiB KV，512K 即打满。生产用 `lazy-mode on` + `cache-ram 16384` + `ctx 1048576`。`n_ctx_slot = 1048576` 25.9 s 就绪；13,679 prompt tok 压测 prefill 544.5 t/s / decode 34.6 t/s，可用 21.6 GB / swap 36 KiB。长会话实测见 §4.2b。

全量常驻档逐档实测：

| ctx | 实测结果 |
|---|---|
| 512K | 打满 124 GiB，swap 增长，卡在草稿模型加载不可就绪 |
| 384K | 可启动但仅剩 1.5 GiB 可用，decode 掉到 1.91 tok/s |
| 320K | 3.0 GiB 余量，21.19 tok/s，44.8 s 就绪 |
| 256K | 4.8 GiB 余量，21.13 tok/s |

⚠️ preset 不接受 `repetition-penalty`，CLI 名 `--repeat-penalty`，写入会令 router 初始化失败。512K 以上/1M 上下文请用 Strata Q8 档。

---

## 4. 实测性能与选型

### 4.1 Strata Q8 对 llama.cpp Q8

A/B 口径：同 Q8、512K、fp16 KV、全量常驻，4K→448K。

| 指标 | Strata Q8 | llama.cpp Q8 |
|---|---|---|
| prefill | 1403→1128 t/s | 987→274 t/s |
| decode 无草稿 | 43.8→38.6 t/s | 29.0→10.8 t/s |
| decode 带 MTP | 59.1→49.3 t/s | 40.6→14.2 t/s |

llama.cpp 长上下文受限于 gfx1151/HIP 无 `Flash Attention over K/V rows`；短上下文亦有约 1.4–1.5× 差距。Q8 档归 Strata 作为根默认。

### 4.2 BF16 llama.cpp 性能

以下为 512K 窗口档大样本，lazy-mode on。引用须带口径。

| 指标 | 值 |
|---|---|
| 16K 分档全量 | 6,307 请求 / 5,546,177 tokens，加权 TG 20.68 t/s，prompt 中位 157,319 / 最大 445,344，首 token 中位 1.4 s，整请求中位 15.6 s，内存 89.3–97.1 GB，截断 0 |
| 16K 分档衰减 | 0–16K 30.15 → 432–448K 14.77 t/s，−51%，每档 ≥12 样本 |
| 单会话 327 任务 | TG 中位 28.2，0–50K → 13.8，448K，−51%；prefill 296→52，−82%；MTP 接受率 0.69–0.77 全程稳定；峰值 ctx 447,550，占 512K 的 85%；255,453 tokens；失败/截断 0/0 |

### 4.2b 1M lazy 长会话实测

117 任务 / 382,482 生成 / truncated 0。

| 段 | 时段 / 档 | 任务 / 生成 | 加权 TG | 累积 n_tokens | 已用内存中位 / 峰值 |
|---|---|---|---:|---|---|
| 51043 | 06:44–08:46，320K 全量常驻 | 33 / 151,019 | 21.95 | 8,708→240,625 | 123.4 / 124.1 GB |
| 58031 | 08:57–09:00，1M lazy 压测 | 2 / 23 | 35.86 | 31→13,693 | 64.8 / 123.9 GB |
| 41199 | 12:43–17:52，1M lazy | 82 / 231,440 | 14.11 | 241,209→550,129 | 106.4 / 107.5 GB |

- 段 51043 内存顶格；段 41199 可用约 16.5 GB，稳定未顶格。
- 按累积上下文分档 TG 中位：250–300K 17.62 → 300–350K 17.59 → 350–400K 14.47 → 400–450K 15.20 → 450–500K 13.73 → 500–550K 12.07 t/s。500–550K 档 min 11.56 / max 14.48，零截断。
- 单次生成最大 45,633，320K 全量常驻档 task 1771。1M lazy 档最大 20,209，task 9723。
- 安全水位约 550K；超过 550K 须分段观察。

### 4.3 同提示词真实任务

同一提示词，智能抄表审核 391 字 + 同一张 1778×789 图片，各模型完整多轮 agent 任务。

内存为忙时 `MemTotal−MemAvailable` 中位 / 峰值；填充 = 首请求冷读 prompt token ÷ prefill 耗时；生成 = 扣除 prefill 后纯解码，首请求 / 整轮加权。

| 档位 | 内存 GB | 填充 t/s，token / 耗时 | 纯解码 t/s，首 / 整轮 | 首 token | 请求 / 生成 token / 墙钟 | 峰值 prompt | 草稿接受率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strata Q8_K_XL @1M | 92.1 / 92.1 | 1441.8，8,579 / 5.95 s | 66.4 / 66.1 | 5.95 s | 35 / 82,399 / 25.5 min | 143,345 | 72.6% |
| llama.cpp BF16 @320K 全量常驻 | 123.5 / 124.2 | 390.2，8,514 / 21.8 s | 30.8 / 24.2 | 21.8 s | 60* / 83,245* / 66.7 min | 16,023* | 78.1% |

\* llama.cpp `print_timing` 仅周期性打印完整 `prompt eval` + `eval` 行；请求数 / 生成量 / 峰值 prompt 为完整计时样本口径。

Q8 档填充与生成均居首，内存在六模型中排第三。BF16 档内存贴近 124 GiB GTT 上限，冷填充比 Strata Q8 慢 3.7×，生成为其 1/2.2。六档零取消、零 length 截断。

### 4.4 选型

- **Strata Q8_K_XL，根默认**：日常 agent 编码与长上下文优先。1M 原生窗口，prefill/decode 显著占优。`--ple-io ram` 锁约 21 GiB，内存 used 91 / available 33 GiB。
- **llama.cpp BF16，互补档**：BF16 源精度无损，1M 窗口 + `lazy-mode on` + `cache-ram 16384`。权重/PLE 按需从 SSD 读，不锁 109.40 GiB 常驻。冷读/长上下文弱于 Strata Q8。
- 两档共享同一套权重来源与模型家族，均只支持单并发。`qie_ai llamacpp` / `qie_ai strata qwen4` 切换，整机重启后换客户端模型名。

---

## 5. 仓库文件，脱敏副本

| 文件 | 部署位置 | 用途 |
|------|---------|------|
| `strata-qwen4-q8.json` | `~/.config/strata/runs/strata-qwen4-q8.json` | Strata Q8_K_XL 生产 config 脱敏副本，部署前替换占位符并 `chmod 600` |
| `strata-qwen4.service` | `~/.config/systemd/user/strata-qwen4.service` | Strata Q8 服务 unit，与其余四个 strata `Conflicts=` 互斥 |
| `strata-serve.sh` | `~/scripts/strata-serve.sh` | 读 Control `active.json` 后 exec 活动组件的 `strata serve` |
| `rocm-wait-devices.sh` | `~/scripts/rocm-wait-devices.sh` | ExecStartPre：等待 `/dev/kfd`、`/dev/dri/renderD*` |
| `router-preset-qwen4.ini` | 并入 `~/models/llamacpp/router-preset.ini` | BF16 段，段名 `Qwen4-35B-A3B-BF16-00001-of-00003`；同文件在 27B 仓库也有一份完整两段副本 |
| `logrotate-strata` | `~/.config/logrotate/strata` | 轮转 `~/logs/strata/*.log` |

```bash
install -Dm600 strata-qwen4-q8.json ~/.config/strata/runs/strata-qwen4-q8.json
install -Dm644 strata-qwen4.service ~/.config/systemd/user/strata-qwen4.service
install -Dm755 strata-serve.sh rocm-wait-devices.sh ~/scripts/
install -Dm644 logrotate-strata ~/.config/logrotate/strata
# BF16 preset 段：把 router-preset-qwen4.ini 并入 ~/models/llamacpp/router-preset.ini
systemctl --user daemon-reload
# 推荐：在 WSL 用 qie_ai strata qwen4 切换；BF16 互补档用 qie_ai llamacpp
```

日志：Strata `~/logs/strata/run-qwen4.log` + `~/logs/strata/qwen4-engine.log`；llama.cpp `~/logs/llama/router.log`。切换后客户端模型名必须同步换：Q8 用 `lan-llm/qwen4-35b-a3b-ud-q8_k_xl`，BF16 用 `Qwen4-35B-A3B-BF16`，返回 id 带分片后缀。

---

*硬件：AMD Ryzen AI Max+ 395 · 128 GB 统一内存，GTT 124G · ROCm 7.14.1 · Strata 0.2.44 / Control 0.1.96 / strata-q4-lite 0.1.94，Q8_K_XL @ 1M + MTP3 + Vision · llama.cpp v1.2.0 / build-hip714-1.2.0，BF16 三分片 @ 1M + lazy + cache-ram 16G + MTP-BF16 + mmproj BF16*
