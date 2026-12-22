# ModelDock Native Metal 无损推测解码（DFlash2 + blk.40 MTP + 4-Gram）实现与验收记录

- **日期**：2026-12-21
- **硬件环境**：Apple M4 Pro（12 CPU 核心 / 16 GPU 核心 / 64 GB 统一内存 / ~273 GB/s DRAM 带宽 / macOS 26.3.1）
- **交付范围**：`ModelDock Next.app`（独立并行安装，端口 `17331` / `17332`，数据目录 `~/Library/Application Support/ModelDockNext`；未改动运行中的 `/Applications/ModelDock.app` 及 `17321` 端口）
- **质量红线**：**100% 数学无损**（目标模型 `Q6_K` `output.weight` 与 Top-8 MoE 路由完全不动；贪心模式与 `M=1` 逐 token 比特级一致；`temperature > 0` 采用精确 Leviathan-Chen 拒绝采样与残差分布采样）。

---

## 1. 架构与核心优化

1. **原生 Metal `DFlash2` 块扩散草稿器**
   - [md_dflash2.h](../../engine/include/md_dflash2.h)、[md_dflash2.mm](../../engine/src/md_dflash2.mm)、[md_dflash2_kernels.metal](../../engine/metal/md_dflash2_kernels.metal)
   - 完整实现 5 层 `dflash` 架构：支持 `dflash.target_feature = "hc_mixed"` 精确 tap（目标层 `[20, 24, 28, 32, 36]` 在 `enc_hc_mix` 后的 `b_cur`）→ `fc + enc.output_norm` 上下文 KV 注入 → 动态 2-tap 分组因果块卷积 `df2_conv` → `rope_dim=128` NeoX split-half RoPE 与滑动窗口 `2048` 因果 GQA（环形 KV 缓存）→ 仅对 draft 行 `b = 1..n_draft` 运行 `output_norm`、`selector_hidden`、零拷贝共享目标 `Q6_K` LM Head（`df2_gemm_q6k_sg`，省 318 MiB 显存与 260 ms 加载时间并消除 4-bit 量化误差）及两阶段 GPU Top-16。
   - `selector_predecessor.weight` 与 `selector_successor.weight` 保持 100% CPU zero-copy `mmap`（0 GPU 显存），在 CPU 侧 `<5 us` 完成链式成对重排与稀疏 `DFlash2CandidateDist` 构造。
   - 仅对 `B >= 2 && N >= 2048 && (K % 256) == 0` 启用 `simdgroup_float8x8` MMA 核（`df2_gemm_{q4_32,q4k,q6k}_sg`），避免小矩阵 MMA 饥饿，将 `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` 的 `1-inject + 7-draft` 单步耗时降至 **`7.64–7.82 ms`**。

2. **Qwen4 `M=8` 验证器、零溢出分组去重 MoE 与三挡无损推测超级栈**
   - [md_qwen4.h](../../engine/include/md_qwen4.h)、[md_qwen4.mm](../../engine/src/md_qwen4.mm)、[md_qwen4_kernels.metal](../../engine/metal/md_qwen4_kernels.metal)、[md_qwen4_run.cpp](../../engine/src/md_qwen4_run.cpp)、[md_gguf.cpp](../../engine/src/md_gguf.cpp)
   - **`MAP_SHARED` 干净只读映射**：`GgufFile::open` 使用 `PROT_READ, MAP_SHARED`，消除 macOS XNU `MAP_PRIVATE` 写时复制导致的匿名内存膨胀与冷重载，33.60 GiB 模型热加载耗时从 `36.8 s` 降至 **`439.9 ms`**。
   - **混合小/大矩阵分派与 `M=2` 零屏障快路径**：`enc_mat_mb` 对 `B == 2` 直连专用零屏障双 token 核 `enc_mat_m2`（`q4e_gemv_{q4_32,q4k,q6k}_m2`），消除 `B == 2` 时 `8x8` MMA 矩阵 75% 零列填充与屏障浪费；`B >= 3` 时 `Q4_32` 仅对 `N >= 4096` 走 `mma_mb`、`N < 4096` 走零屏障 2-row/SG 核 `q4e_gemm_q4_32_2row_mb`。
   - **零溢出分组去重 MoE（`K_GRP <= 4`）**：`q4e_moe_topk_mb` 对 `[B, 9]` 专家槽按 `expert_id` 排序并打包为 `<= 4` token 一组的 `uint2` 调度表；`q4e_moe_gate_up_slc_mb` 与 `q4e_moe_down_{q6k,q4k}_grp_mb` 对同组共享专家与碰撞路由专家仅从 DRAM 读取一次权重并用纯标量寄存器完成计算（无动态数组栈溢出），最后由 `q4e_moe_down_reduce9_mb` 按严格 `slot=0..8` 顺序归约，保持 100% 逐位无损。
   - **通用均衡三挡自适应无损推测解码（MTP 优先 + 高连中 DFlash2 Turbo + 4-Gram）**：
     - **三挡（4-Gram）**：优先在最近 2048 token 中零开销精确匹配；
     - **一挡（`blk.40` 原生 MTP 通用底座）**：贪心模式下默认直接以 `blk.40 MTP`（`M=2`，直连 `enc_mat_m2` + 分组去重 MoE + ~60 us 精简 KV 同步）起步，零冷启动探针损耗；
     - **二挡（DFlash2 Turbo）**：当 MTP 连续 12 轮全部命中（高确定性数学/结构化代码段）时自动升档至 `DFlash2`（`M=6..7`）冲刺，一旦单轮命中 `<= 1` 或 EMA 连中 `< 3.55` 立即平滑回落至 `blk.40 MTP`；`temperature > 0` 随机采样或设置 `MODELDOCK_DFLASH_ALWAYS=1` 时直接由 `DFlash2 + 4-Gram` 驱动精确 Leviathan-Chen 拒绝采样。退出前同步冲刷双草稿器 KV 缓存以兼容 Hybrid Prefix State Cache。

3. **守护进程、Go 控制面与 `ModelDock Next.app` 遥测**
   - [md_serve.h](../../engine/include/md_serve.h)、[md_serve.mm](../../engine/src/md_serve.mm)、[native.go](../../internal/dock/native.go)、[native.js](../../ui/native.js)、[chat.js](../../ui/chat.js)、[native-ui.test.cjs](../../scripts/native-ui.test.cjs)
   - `/v1/engine/status`、`/health` 与 SSE `x_modeldock_native` 输出 `dflash_enabled`、`spec_mode`、`mean_accept_len`、`draft_accept_rate`、`dflash_drafted/accepted`、`ngram_drafted/accepted`，向后兼容 `mtp_enabled` / `mtp_accept_rate`。

---

## 2. 本地模拟 / 单元测试与独立 GGUF 验收（已通过）

> 以下结果均属于**合成模型单测、组件集成测试与 DFlash2 独立权重加载测试**，与第 3 节真实 33.60 GiB 模型验收分开记录。

| 测试项 | 命令 / 场景 | 结果 | 关键数据 |
|---|---|---|---|
| C++/ObjC++ & Metal 编译 | `bash engine/build.sh` | **PASS** | 8 个二进制 0 错误 0 告警；全部 Metal kernel 运行时编译通过 |
| DFlash2 合成 CPU-vs-GPU 精度对照 | `./build/engine/md_dflash2_test` | **PASS (9/9)** | `T1a`–`T7`（含 `T7_q8_0_emb_lm_d7` 零拷贝 `Q8_0` 嵌入与 LM Head）全部 `draft_ids=EXACT`、`top16_set=EXACT`，`max_gate_err <= 0.001207`，`temp=0.8` 分布 `max_prob_err=0.000060` |
| DFlash2 真实 229 MiB GGUF 独立加载与测速 | `~/Library/Caches/ModelDock/drafters/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | **PASS** | SHA-256 校验通过（`a03cca1d...5cee0cac`）；加载 `183.1 ms`、`gpu_MB=482.4`；`1-inject + 7-draft` 平均 **`7.64–7.82 ms`** |
| Qwen3/通用引擎与分词器单测 | `./build/engine/md_llm_test` | **PASS** | 真实 248320 词表 BPE roundtrip `EXACT`；合成 Qwen3 `Q4_K` & `Q4_32` `top1=8/8`、Prefix KV Reuse、CancelFlag、Anti-Injection 全部通过 |
| Native HTTP/SSE 守护进程单测 | `./build/engine/md_serve_test` | **PASS (8/8)** | JSON/ThinkStreamSplitter/路径解析/断连取消延迟 `2 ms`/流式错误帧 `test_sse_error_propagation_mid_stream` 全部通过 |
| 前端 UI 遥测与交互单测 | `node --test scripts/*.test.cjs` | **PASS (17/17)** | 覆盖 `specBadge` / `formatSpecFoot` / `formatNativeStats` / `formatWaitingStage` 全部状态分支 |
| Go 控制面与转发竞态测试 | `CGO_ENABLED=1 go test -race ./internal/...` | **PASS** | `internal/dock` 与 `internal/vault` 无数据竞争；含 `TestNativeTransportColdLoadTimeoutAndForwardingInvariants`（验证原生回环 15 分钟冷加载超时、远端 90 秒隔离、流式/取消/400 错误传播/重复请求/鉴权隔离/重启持久化） |

---

## 3. 真实 33.60 GiB `qwen4:35b-a3b-q4_K_M` 端到端实机验收（已通过）

> 以下结果均在 `/Volumes/ExternalSSD` 已挂载的真实 33.60 GiB `qwen4:35b-a3b-q4_K_M` 上实测得到（热统一内存缓存，不记录任何提示词正文或模型回复）。

### 3.1 资源占用与启动延迟

| 指标 | 实测值 | 说明 |
|---|---|---|
| 模型热加载时间（BinaryArchive 命中） | **`439.9 ms`** | `shader=42.3 ms (hit=yes)`，`repack=276.1 ms`，`dflash=on, mtp=on` |
| GPU Zero-Copy 权重 | `19.80 GiB` | `MAP_SHARED` 零拷贝直连目标模型与 `blk.40` MoE |
| GPU Repacked Dense（`Q4_32`） | `0.75 GiB` | 仅重排热稠密投影矩阵 |
| CPU PLE mmap | `13.11 GiB` | **0 GPU 显存**；按需 CPU 查表（注：首次冷触及外置 USB 盘上未缓存 PLE 行会受 USB 随机读影响，进入统一内存 UBC 后恢复满速） |
| State + KV + DFlash2 总开销 | **`887.6 MiB`** | 较优化前（`1235.1 MiB`）净降 **`347.5 MiB`**，且同时挂载 `DFlash2` 与 `blk.40 MTP` |
| 批处理 Prefill 速度（`B=8`） | **`110.4–112.8 tok/s`** | 较早期原生版本（`76.4 tok/s`）提升 `+47.6%` |

### 3.2 真实 35B 无损一致性与解码速度对照（通用默认配置，`--no-think`，`max_tokens=160`）

| 场景类别 | 本地 Ollama 基线 | 原生 `M=1` 基线 | 原生通用三挡（`MTP+DFlash2+4-Gram`） | 相对 `M=1` / Ollama | 推测统计（通用三挡） | 逐 Token 一致性 |
|---|---:|---:|---:|---|---|---|
| 套测 1：C++20 并发代码 | `41.4 tok/s` | `51.2 tok/s` | **`53.3 tok/s`** | `1.04x` / **`+28.7%`** | `mean_accept_len=1.95`，`mtp=56/70 (80.0%)`，`dflash=20/37`，`ngram=1/24` | **`EXACT MATCH (160/160)`** |
| 套测 2：数学方程推导 | `41.4 tok/s` | `51.4 tok/s` | **`63.6 tok/s`** | `1.24x` / **`+53.6%`** | `mean_accept_len=2.81`，`mtp=39/40 (97.5%)`，`dflash=63/87`，`total=76.7%` | **`EXACT MATCH (160/160)`** |
| 套测 3：中文技术散文 | `41.4 tok/s` | `49.9 tok/s` | **`50.9 tok/s`** | `1.02x` / **`+22.9%`** | `mean_accept_len=1.80`，`mtp=64/84 (76.2%)`，`dflash=0/0`（零无效探针），`ngram=6/24` | **`EXACT MATCH (160/160)`** |
| 数学推导（多步证明，热跑） | `41.4 tok/s` | `51.3 tok/s` | **`64.8 tok/s`**（`MODELDOCK_DFLASH_ALWAYS=1` 峰值 `70.1 tok/s`） | `1.26x` / **`+56.5%`** | `mean_accept_len=3.33`，`mtp=27/29 (93.1%)`，`dflash=83/94 (88.3%)` | 100% 无损 |
| 随机采样（`temp=0.7`，96 tok） | — | — | **`40.4 tok/s`**（精确 Leviathan-Chen） | — | `mean_accept_len=2.40`，`dflash=49/111`，`ngram=6/6` | 精确目标分布 |
| 多轮 Prefix Cache（Turn 2） | — | `49.7 tok/s` | Prefix Cache 复用 `53/79` tok（热缓存 `prefill=247.3 ms`，`-64.3%` TTFT） | — | `mean_accept_len=2.00` | **`hit=YES \| EXACT (6/6)`** |

> **通用均衡策略效果**：通过 `B == 2` 直连零屏障 `enc_mat_m2` 与 MTP 优先策略，**全部 3 类通用负载（中文技术散文、C++20 代码、数学推导）均稳定快于原生 `M=1` 基线与本地 Ollama（`+22.9%` 至 `+56.5%`）**，不再出现散文段掉速；同时保留连续高命中段自动切入 `DFlash2` Turbo 的能力（套测数学从 `55.3 tok/s` 升至 **`63.6 tok/s`**），并兼容 `temp > 0` 精确 Leviathan-Chen 随机采样（`40.4 tok/s`）。

### 3.3 `ModelDock Next.app` 并行安装与随包 `md_serve` 实时 SSE 验收

- **安装包验证**：`bash scripts/build-next.sh --install` 生成 `9.9M` `/Applications/ModelDock Next.app`；`lsof` 确认 `/Applications/ModelDock.app`（`127.0.0.1:17321`）未受任何影响，`/Applications/ModelDock Next.app`（`127.0.0.1:17331`）独立运行。
- **随包 `md_serve` 实时 SSE 验证**（临时端口 `17339`，请求结束后卸载释放全部显存并退出）：
  - 修复 `Tokenizer::decode_token(id, true)` 吞掉 `token_type=3` 特殊标记 `<think>` / `</think>` 的缺陷后，开启默认思考模式执行实时流式请求，验证 `delta.reasoning_content` 与 `delta.content` 均正常分流（`reasoning_len=103`, `content_len=56`, 无 `</think>` 标签泄漏）。
  - 启用 `Qwen4Engine` 仅面向 GPU 权重（`20.55 GiB`，不含 13.11 GiB CPU PLE 表）的 `MTLResidencySet` 常驻绑定 + `md_serve` 两阶段顺序 `pread` 后台预热器（`warming` 状态可见，推理期间自动避让）后，实机默认思考流式响应 `ttft_ms` 降至 **`211.4–224.5 ms`**，`prefill_tps` 达 **`108.8 tok/s`**，`decode_tps` 达 **`55.8–56.3 tok/s`**（`mtp_accept_rate: 80.6%`、`mean_accept_len: 1.81`、`memory_pressure: "normal"`）。
  - `POST /v1/engine/unload` 后 `/v1/engine/status` 确认 `loaded_model: ""`、`gpu_bytes: 0`、`state_kv_bytes: 0`。

### 3.4 复现命令

```bash
# 完整 3 类工作负载无损套件 + temp=0.7 + 多轮 Prefix Cache
./build/engine/md_qwen4_run qwen4:35b-a3b-q4_K_M --bench-dflash-suite --no-think >/dev/null

# 纯 blk.40 MTP 对照（不加载 DFlash2）
./build/engine/md_qwen4_run qwen4:35b-a3b-q4_K_M --no-dflash --no-think --max-tokens 160 "<prompt>" >/dev/null
```

---

## 4. 真实 35.93 GiB `qwen4:35b-a3b-uncensored` 混合量化无损支持与验收（已通过）

> 以下结果均在 `/Volumes/ExternalSSD` 已挂载的真实 35.93 GiB `qwen4:35b-a3b-uncensored`（`arch: "qwen4exp"`）上实测得到，与第 2 节合成单测分开记录，不记录任何提示词正文、模型回复或密钥信息。

### 4.1 912 张量审计与混合量化无损扩展

针对实机报错 `Unsupported matrix type for output_hc_down.weight: Q8_0`，全量审计 912 个 GGUF 张量后补齐 5 类格式差异，并修复外置 USB 2.0 冷加载超时：

1. **全路径 `Q8_0` / `Q5_K` / `F16` / `BF16` / `F32` 稠密算子**：在 [md_qwen4_kernels.metal](../../engine/metal/md_qwen4_kernels.metal) 与 [md_qwen4.mm](../../engine/src/md_qwen4.mm) 中新增 `M=1` / `M=2` / `M=1..8` 分派核（`q4e_gemv_{q5k,q8_0}_{f32,m2}`、`q4e_gemm_q8_0_{2row,mma}_mb`、`q4e_gemm_q5k_{mb,mma_mb}`、`q4e_gemm_{bf16,f16,f32}_mb`），支持全部 `Q8_0` 稠密投影与 `output.weight`、`BF16` `indexer.{q,k}_proj.weight`，严格零拷贝（`0.00 GiB` 重排）。
2. **统一 `token_embd.weight` 查表与 DFlash2 零拷贝 `Q8_0` LM Head**：主干 `q4e_embed_hc_init_q4k`、`q4e_mtp_prep` 与 [md_dflash2_kernels.metal](../../engine/metal/md_dflash2_kernels.metal) / [md_dflash2.mm](../../engine/src/md_dflash2.mm) 统一支持 `Q8_0` 等多格式词嵌入；DFlash2 通过 `df2_gemm_q8_0_sg`（`simdgroup_float8x8` MMA）直接零拷贝共享目标 `Q8_0` `output.weight`，省去约 `318 MiB` 显存与 `~350 ms` 重载开销。
3. **路由专家与共享专家解耦量化**：支持 GDN 层（`gate/up=Q4_K`、`down=Q5_K`、`shexp=Q8_0`）、Full-Attn 层（`gate/up=Q5_K`、`down=Q6_K`、`shexp=Q8_0`）及 `blk.40` MTP 层（全 `Q8_0`）的混合 MoE 分组去重核（`q4e_moe_gate_up_{q4k,q5k,q6k,q8_0}`、`q4e_moe_down_reduce_*`、`q4e_moe_gate_up_*_slc_mb`、`q4e_moe_down_*_grp_mb`）。
4. **`BF16` `ple_conv1d.weight` 支持**：[md_qwen4.mm](../../engine/src/md_qwen4.mm) 通过 `load_f32_vec` 精确转换为 `FP32` 传入 `q4e_ple_fuse` / `q4e_ple_fuse_db`。
5. **本机原生回环冷加载 15 分钟超时对齐**：在 [native.go](../../internal/dock/native.go)、[server.go](../../internal/dock/server.go) 与 [app.js](../../ui/app.js) 中将本机 `md_serve` 回环 `ResponseHeaderTimeout`、`/api/native/load` 与本机 `/api/probe` 统一提升至 `15 分钟`（与 `/api/chat`、`/v1/chat/completions`、`/v1/messages` 上下文超时一致），远端云厂商仍保持 `90 秒` 响应头超时与 `60 秒` 探针超时不变。

### 4.2 真实 35.93 GiB 模型端到端验收数据

| 验收项目 | 实测结果 | 说明 |
|---|---|---|
| 显存与内存布局 | GPU Zero-Copy **`22.80 GiB`** / Repacked `0.00 GiB` / CPU PLE mmap `13.11 GiB` / State+KV+DFlash2 **`887.6 MiB`** | `memory_pressure: "normal"`，全零拷贝加载 |
| CLI 无损对照（`--compare-dflash --no-think --max-tokens 96`） | **`EXACT MATCH (96/96 tokens identical)`** | `mean_accept_len=3.69`，`dflash=56/65 (86.2%)`，`mtp=13/14 (92.9%)`，`total=87.3%`；`M=1` 基线 `44.7 tok/s`，prefill `99.8 tok/s` |
| CLI 热态思考模式（`--max-tokens 96`） | 加载 **`879.4 ms`** / TTFT **`230.9 ms`**（`99.6 tok/s`）/ Decode **`54.4 tok/s`**（`+21.7%` vs `M=1`） | `<think>` 思考区与正文区分流正常 |
| `qwen4:35b-a3b-q4_K_M` 回归核验 | **`EXACT MATCH (64/64)`** / 热态 **`63.5 tok/s`**（`1.27x` vs `50.0 tok/s`） | 无任何性能或精度回退 |
| `ModelDock Next.app` 实机 `17331 -> 17332` SSE（外置 USB 2.0 首次冷加载） | `HTTP 200` / `header_wait_s=636.38 s` / `done=true` / `tag_leak=false` | 15 分钟回环超时生效，外置盘 22.80 GiB 冷加载全程无 90s/120s 中断 |
| `ModelDock Next.app` 实机 `17331 -> 17332` SSE（热态复测，后台预热进行中） | `HTTP 200` / `wall_s=1.235 s` / `decode_tps=49.9 tok/s` / `ttft_ms=705.2 ms` / `tag_leak=false` | `reasoning_len=71`、`content_len=1` 精确分流；`mtp_accept_rate=78.6%`、`mean_accept_len=1.71`；`/Applications/ModelDock.app`（`17321`）全程未受影响 |

### 4.3 外置 USB 盘 UBC 自驱逐根治与实时 SSE 阶段心跳优化

1. **根因定位（实机 `sample` + `vm_stat` + `vmmap` + `iostat`）**：
   - 在本机存在 `13.86 GiB` swap 占用时，XNU 文件缓存（UBC）可用空间约 `31–32.5 GiB`，小于 `qwen4:35b-a3b-uncensored` 完整体积（`22.80 GiB` GPU 权重 + `13.11 GiB` CPU PLE 表 = `35.91 GiB`）。
   - 此前 `md_serve` 后台预热器 Pass 2 仅检查静态物理内存 `>= 48 GiB`，在空闲期顺序 `pread()` 全量 `13.11 GiB` PLE 表时将已驻留的 `22.80 GiB` GPU 权重挤出 UBC，导致下次对话在 `IOGPUCommandQueueSubmitCommandBuffers` 处被迫从 `39.5 MB/s` 外置 USB 盘同步重读并卡顿 `512 s`；同时 `per_layer_token_embd.weight` 缺少 `MADV_RANDOM`，触发 128 KiB–1 MiB 集群预读放大。
2. **修复措施**：
   - **Mach VM 实时余量门控与零缺页驻留保活**（[md_serve.mm](../../engine/src/md_serve.mm)）：新增 `has_headroom_for_full_ple_warm`（查询 `vm.swapusage` 与 `HOST_VM_INFO64`），仅在 `swap < 2 GiB` 且可用文件缓存 `>= total + 4 GiB` 时才执行 Pass 2 PLE 预热；Pass 1 通过 `mincore()` 跳过已驻留分片（零冗余 `pread`）；空闲期每 `20 s` 仅对已驻留 GPU 权重页执行零缺页 `mincore()` 访问位刷新（`0` 磁盘 I/O、`0 GiB` 内核 wired 占用，内存压力非 `normal` 时立即退让）。
   - **PLE 访存优化**（[md_qwen4.mm](../../engine/src/md_qwen4.mm)）：对 `per_layer_token_embd.weight` 施加 `MADV_RANDOM` 禁用集群预读，并在 `fill_ple_slot` 中对缺失页批量派发 `mincore() + MADV_WILLNEED` 并行预取（`QD <= 16`）。
   - **即时 SSE 响应头与阶段心跳**（[md_serve.mm](../../engine/src/md_serve.mm)、[chatapi.go](../../internal/dock/chatapi.go)、[chat.js](../../ui/chat.js)）：流式请求在预校验模型存在后立即下发 `200 OK` SSE 响应头并持续发送 `x_modeldock_stage`（`queued` / `loading` / `prefill`）与 1 秒心跳；Chat 气泡实时展示当前阶段与已等待时长，中途出错通过 SSE `error` 帧透传。
3. **复测结果（`ModelDock Next.app` `17331 -> 17332`）**：
   - `req1` 完整返回 `stages=["loading","prefill"]`、`ttft_ms=587.1 ms`、`tag_leak=false`；随后 `/v1/engine/status` 确认 `warming=false`、`memory_pressure="normal"`（成功跳过自驱逐 Pass 2 预热）。
   - `req2` 响应头延迟 **`2.7 ms`**、`stages=["prefill"]`、全流程 **`1.384 s`**、解码 **`51.4 tok/s`**（`ttft_ms=885.7 ms`、`mtp_accept_rate=78.6%`、`mean_accept_len=1.71`）。

### 4.4 外置 USB 2.0 IOPS 瓶颈实测、`PleAccelerator` 零内置盘加速与物理上限分析

1. **硬件随机读瓶颈实测（`F_NOCACHE` `32 × 88 B` 随机 `pread`）**：
   - 外置盘 `/Volumes/ExternalSSD`（USB 2.0 通道，`~40 MB/s`）：`QD=1` 耗时 **`33.02 ms`**，排序 `QD=16` 耗时 **`29.27 ms`**（受 USB 2.0 BOT 协议 `~1,100 IOPS`、`~0.90 ms/次` 限制）。
   - 本机内置 Apple M4 Pro NVMe SSD：`QD=1` 耗时 `2.040 ms`，`QD=8` 耗时 **`0.641 ms`**（比外置 USB 2.0 快 **`45.7×`**）。
   - 在本机已有约 `39 GiB` 其他进程内存占用（含 `13.1 GiB` swap）时，`File-backed` 缓存余量约 `24.0 GiB`（GPU 权重占 `22.80 GiB`），导致 `13.11 GiB` CPU PLE 哈希表（`per_layer_token_embd.weight`）的 88 字节随机查表有约 90% 命中外置 USB 2.0；且 XNU `16 KiB` 虚拟内存页对 88 字节单行存在 **`186×` 内存放大**。
2. **零内置盘占用引擎加速（[md_qwen4.mm](../../engine/src/md_qwen4.mm)）**：
   - **`PleAccelerator`**：内置 `192 MiB` 纯内存 4 路组相联 88 字节直连行缓存（可驻留 `2,097,152` 行，密度为 16 KiB 页缓存的 `186×`，绝不写盘、无隐私落盘风险）+ `F_NOCACHE` 8 线程排序 `pread` 池（零 16 KiB UBC 污染，保护 GPU 权重）+ `mincore()` 热页零 I/O 回收；同时支持用户显式开启可选内置 NVMe PLE 镜像（`MODELDOCK_PLE_NVME_CACHE=1`，默认关闭，零内置盘占用）。
   - **CPU-GPU 异步重叠**：Prefill 启用 `b_ple_emb` 双缓冲乒乓槽，将下一批 `B=8` 的 PLE 读取完全隐藏在当前 GPU Prefill 之后；Decode 将 `t0` 的 PLE 读取与 `blk.40` MTP / `DFlash2` GPU 草稿计算重叠，并在 40 层主干 GPU 验证窗口内异步预热候选 bigram 行（GPU 完成即刻中断，零额外延迟）。
   - **均衡 DFlash2 升档调优**：连中升档阈值由 `12` 调至 `6`，降档阈值改为连续 2 轮 `k <= 1` 或 `ema_dflash_len < 2.55`。
3. **实机验收结果（`qwen4:35b-a3b-uncensored`）**：
   - **无损校验**：`md_qwen4_run --compare-dflash --no-think --max-tokens 64` 确认 **`Token Parity: EXACT MATCH (64/64)`**，冷态首轮预填充 **`99.4 tok/s`**（`331.9 ms`）、冷态解码从此前 `3.0 tok/s` 升至 **`35.2 tok/s`**，热态 `M=1` 为 `47.1 tok/s`。
   - **`ModelDock Next.app`（`17331 -> 17332`）两轮全新长文本实测**：
     - Turn 1（全新长提示词、冷行缓存）：`prefill_tps` 由原先 `21.9 tok/s` 跃升至 **`85.6 tok/s`**（`ttft_ms = 1.43 s`，近 `4×` 提升），`decode_tps = 29.0 tok/s`（`mean_accept_len = 1.77`）。
     - Turn 2（多轮追问、`cached_prefix_tokens = 122`）：响应头 **`2.2 ms`**、`prefill_tps = 79.7 tok/s`（`ttft_ms = 0.90 s`）、`decode_tps = 30.6 tok/s`（`mean_accept_len = 1.94`，`dflash_acc = 42/91`）。
     - 物理上限说明：受 USB 2.0 `~0.90 ms/次` 限制，每个全新 token 的 16 次随机 PLE 读取存在约 `14 ms` 串行关键路径，因此外置 USB 2.0 下全新词解码上限约 `30–35 tok/s`；切换至 USB 3.x / 雷电线缆或开启内置 NVMe PLE 缓存后可恢复至 **`52–55 tok/s`**（`qwen4:35b-a3b-q4_K_M` 可达 **`60–65 tok/s`**）。

---

## 5. 正式版 `/Applications/ModelDock.app` 替换与 10 Gbps USB 3.2 Gen 2 实机验收（2026-12-22）

- **用户授权替换**：完成 `node --test scripts/*.test.cjs`（`17/17`）、`CGO_ENABLED=1 go test -race ./internal/...` 与 `bash scripts/build.sh`（`10M`，ad-hoc 签名 `md_serve`、`modeldock-service`、`ModelDock`）后，已停止测试版 `ModelDock Next.app`（`17331 / 17332`）释放统一内存，并替换重启正式版 `/Applications/ModelDock.app`（`127.0.0.1:17321 / 17322`）。
- **配置与数据完整性**：完整保留 `~/Library/Application Support/ModelDock` 原有 5 个厂商连接、9 条路由、聊天记录与统计数据，并通过 `/api/native/bootstrap` 幂等导入本地原生 Metal 4 路由（`native/local/qwen4:35b-a3b-q4_K_M`、`native/local/qwen4:35b-a3b-uncensored`，合计 6 连接 / 11 路由）。
- **硬件链路与实机 `17321 -> 17322` SSE 验收**（`Mestor BOX010` 已协商至 `USB3 Gen2` `Device Speed = 4`，`10 Gbps`）：
  - **首轮冷加载 + 推理**（`qwen4:35b-a3b-uncensored`）：SSE 响应头 **`17.0 ms`**（实时收到 `stages=["loading","prefill"]`），22.80 GiB 冷加载 + 首轮完成总耗时 **`39.0 s`**（较 USB 2.0 时代的 `678.6 s` 提速 **`17.4×`**），`ttft_ms = 439.8 ms`，解码 **`50.0 tok/s`**，`tag_leak = false`。
  - **第二轮全新长句推理**（160 tok）：SSE 响应头 **`8.6 ms`**，预填充 **`99.9 tok/s`**（`ttft_ms = 510.5 ms`），全新词解码 **`46.1 tok/s`**（`mean_accept_len = 2.08`、`dflash_acc = 38/78`、`mtp_accept_rate = 74.6%`、`wall_s = 3.99 s`），`memory_pressure = "normal"`。
- **方案 A 极简 UI 整合（去掉独立「原生引擎」一级导航）**：
  - 移除侧边栏独立 `原生引擎` 页签（[index.html](../../ui/index.html)、[app.js](../../ui/app.js)）；
  - 将「同步本机模型」并入「模型库」与「厂商连接」（含 `ModelDock Native` 连接卡片与驻留标签），并在左下角状态区（`#native-residency-slot`）与「对话」顶部模型选择器旁（`#chat-native-slot`）仅当本机模型实际驻留内存时展示紧凑的「本机驻留 XX GiB · 释放」按钮（未加载时完全隐藏，零视觉占位）；
  - 后端 `/api/native/status` 支持 `?models=0` 零磁盘目录扫描轻量状态查询（[native.go](../../internal/dock/native.go)、[native_test.go](../../internal/dock/native_test.go)），前端 `native.js` 与 `native-ui.test.cjs` 新增 `residencySummary` 单测并通过全量验收。
