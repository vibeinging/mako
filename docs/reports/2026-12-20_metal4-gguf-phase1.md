# ModelDock Native Metal 4 Engine — Phase 1 实机突破报告

日期：2026-12-20 · 架构规格：[2026-12-19_native-metal-engine.md](../../docs/specs/2026-12-19_native-metal-engine.md) · 核心模块：`engine/include/md_gguf.h`、`engine/src/md_gguf.cpp`、`engine/src/md_inspect.cpp`、`engine/metal/md_kernels.metal`、`engine/src/md_metal.mm`、`engine/src/md_bench.cpp`

## 1. 本阶段核心里程碑

1. **零拷贝 GGUF v2/v3 解析器 + Ollama Blob 直读器（`md_gguf.cpp` / `md_inspect`）**：
   - 纯 C++20 零依赖 `mmap` 解析，直接对接本机 Ollama 权重目录（无需重复下载或拷盘），并用 `MTLDevice.newBufferWithBytesNoCopy` 页对齐零拷贝映射进 Apple Silicon 统一内存。
   - 实测剖析本机 33.60 GiB `qwen4:35b-a3b-q4_K_M`（912 tensors）发现重大内存优化点：
     - `per_layer_token_embd.weight`（`Q5_0`, `[128, 160003584]`）独自占 **13.11 GiB（39% 体积）**，解码时仅按 token 查几 KB，**保持 CPU `mmap` 不锁入 GPU 内存，即可将 GPU 常驻权重从 33.6 GiB 直降到 ~20.5 GiB**。
     - GPU 主力矩阵集中在 `Q4_K`（15.71 GiB）与 `Q6_K`（5.14 GiB），MoE 真实拓扑为 `41 层 · E=256 · topK=8 · hidden=2048 · moe_inter=512`，自带 `nextn_predict_layers=1` 原生 MTP 投机层。
2. **macOS 26 原生 Metal 4 持久编码管线**：
   - 使用 `MTL4CommandQueue` + `MTL4CommandAllocator` + `MTL4CommandBuffer` + `MTL4ComputeCommandEncoder` + 预绑定 `MTL4ArgumentTable` + 显式 `MTLResidencySet` + 轻量 `barrierAfterEncoderStages`，彻底消除 Metal 3 逐次 dispatch 依赖追踪与资源驻留开销。
3. **Apple 硬件 `simdgroup_half8x8` 矩阵单元投机验证（`q4_spec_verify_mma8`）**：
   - 单次读取 4-bit 权重并用硬件 8×8 矩阵指令并行验证 8 个候选 token。
4. **位级对齐 GGML 的零拷贝 `Q4_K` / `Q6_K` Apple SIMD 算子**：
   - 利用 `block_q4_K.qs[128]` 恰好等于 32-lane SIMD 单条 128B 缓存行（每 lane 读 1 个 `uint32_t`），配合 4-row 寄存器复用，直接在本机真实 `qwen4` 权重上跑通精度验证与带宽测速。

## 2. Apple M4 Pro（64 GB / macOS 26.3.1 / Metal 4）实测数据

> 说明：前 3 组为合成张量算子基准，后 3 组为**零拷贝直读本机真实 33.6 GiB `qwen4:35b-a3b-q4_K_M` GGUF 权重**的真实算子实测（尚非完整端到端 token 生成）。全部算子均与 CPU FP32 参考实现比对通过。

| 算子 / 真实权重张量 | GPU 耗时 | 有效带宽 | CPU 精度比对 | 关键结论 |
| --- | ---: | ---: | ---: | --- |
| `Q4 GEMV (Apple SIMD Swizzled 4-row)` `[14336×4096]` | **`140.7 us`** | **`235.1 GB/s`** | `4.05e-04 PASS` | 触及 M4 Pro 273 GB/s 峰值的 **86.1%** |
| `Metal 3 Fused MoE`（`E=256, topK=8, inter=512`） | `293.6 us` | `51.8 GB/s` | `1.91e-03 PASS` | Metal 3 自动依赖追踪基线 |
| **`Metal 4 Fused MoE`**（同规格 `qwen4` MoE 层） | **`208.2 us`** | **`73.0 GB/s`** | `1.91e-03 PASS` | **比 Metal 3 快 `1.41×`**；41 层 MoE FFN 仅 **`8.54 ms/tok`（`117.1 tok/s` 算力天花板）** |
| `Q4 Spec Verify Scalar` (`M=1` / `M=4` / `M=8`) | `227.2 / 343.1 / 466.3 us` | `145.5 / 96.7 / 71.5 GB/s` | `4.58e-04 PASS` | 标量多 token 展开基线 |
| **`Q4 Spec Verify simdgroup_matrix MMA (M=8)`** | **`270.7 us`** | **`123.1 GB/s`** | `9.36e-03 PASS` | 比标量 `M=8` 快 **`1.72×`**，仅相当于 `M=1` 的 **`1.19×`（8 接受即 `6.71×` 吞吐）** |
| **Zero-Copy `Q4_K` 真实权重** `blk.0.ffn_gate_exps` `[16384×2048]` | **`147.2 us`** | **`128.2 GB/s`** | `4.43e-04 PASS` | 128B 合并加载比初版提速 **`1.73×`**；同时也量化证明加载期预重排到 Swizzled Q4（`235 GB/s`）可再提 **`1.83×`** |
| **Zero-Copy `Q6_K` 真实权重** `blk.0.ffn_down_exps` `[65536×512]` | **`152.0 us`** | **`181.1 GB/s`** | `4.54e-04 PASS` | 真实 MoE Down 权重零拷贝即达高带宽 |
| **Zero-Copy `Q6_K` 真实权重** `output.weight` `[248320×2048]` | **`2465.0 us`** | **`169.2 GB/s`** | `4.47e-04 PASS` | 398 MiB 248K 词表 LM Head 零拷贝单步仅 **2.47 ms** |

## 3. Code Review 加固与诚实 Cold-DRAM 复测

针对初版实现的全面 Review，已完成全部 P0 / P1 / P2 修复并重新编译验证（`-Wall -Wextra` 零警告）：

1. **Metal 4 内存可见性与独立校验（P0）**：
   - 将 Metal 4 MoE 管线内依赖 dispatch 间的 `MTL4VisibilityOptionNone` 全部升级为 **`MTL4VisibilityOptionDevice`**，确保 producer 写出的 `logits / expert_ids / act_out` 经设备一致性点对 consumer 可见。
   - Metal 4 路径在执行前主动将输出缓冲清零（`memset`），独立完成一次 Metal 4 前向并独立比对 CPU FP32 参考结果（含 `expert_ids`、softmax 权重及 `y` 输出），不再复用 Metal 3 预热结果。
   - 删除无用成员 `arg_table4` 与未消费的 `MTLSharedEvent`。
2. **`MTLBinaryArchive` 内容哈希自动失效（P0）**：
   - 按 `FNV-1a 64-bit(shader_src, gpu_name)` 生成版本化缓存路径 `<cache_path>.<hex16>`。实测修改 `md_kernels.metal` 后首次自动重建（`170.0 ms`, `hit=no`），二次直接命中（`28.7–36.1 ms`, `hit=yes`），杜绝陈旧二进制缓存隐患。
3. **GGUF 解析器边界安全 + 离线 Ollama Manifest 直读（P0/P1）**：
   - 限制字符串长度（`<= 64 MiB`）、数组递归深度（`<= 8`）、KV/Tensor 数量上限（`1,000,000`）、`alignment` 2 的幂校验、`uint64_t` 乘法溢出检查，以及全部 tensor 的 `file_offset + n_bytes <= file_size` 越界校验。
   - 优先直读 `$OLLAMA_MODELS` / `~/.ollama/models` 下的 manifest JSON，离线不依赖 `ollama` 守护进程，失败时再回退 `ollama show --modelfile`。
4. **Metal 算子安全、精度与 `head_dim=256` 适配（P1/P2）**：
   - `moe_router_topk` 增加 NaN 安全兜底（`safe_id = (win_id < p.num_experts) ? win_id : 0u`），防止 NaN 写出 `0xFFFFFFFFu` 引发 GPU 越界页错误。
   - `flash_decode_q8_splitk` 模板化并同时导出 `d128`（`TILE_T=16`, 4 KB SRAM）与 **`d256`（`TILE_T=8`, 4 KB SRAM — 精确匹配 `qwen4:35b-a3b` 的 `head_dim=256`）**；`flash_decode_q8_reduce` 泛化支持任意 128 倍数维度；多 Q-head / 多 KV-head 交叉比对全部通过。
   - `q4_spec_verify_mma8` 经扩展校验（覆盖全部 8 个 token + 首尾行）发现 FP16 权重量化累积误差达 `3.62e-02`，升级为全 FP32 tile 的 `simdgroup_float8x8` 硬件矩阵乘后，全量精度收敛至 **`4.75e-04`**（与 FP32 标量完全一致，提升 **76×**）。
   - 为所有宿主机基准函数补全参数维度/对齐/除零守卫；为 MoE 增加 32-token 轮转输入环（触发 ~160+ 唯一专家、>250 MB 权重集，彻底穿透 M4 Pro SLC）及等量 32 步 DVFS 预热。

### 复测结果（Apple M4 Pro · `MTL4VisibilityOptionDevice` + 独立校验 + Cold DRAM）

> 注：前 5 组为合成算子基准，后 3 组为**零拷贝直读本机真实 `qwen4:35b-a3b-q4_K_M` GGUF 权重**的算子基准（非端到端完整推理）。全部 13 项检查 + 11 项 Node 测试 + Go `internal/...` 单测 100% 通过。

| 算子 / 真实权重张量 | GPU 耗时 | 有效带宽 | CPU 精度比对 | 说明 |
| --- | ---: | ---: | ---: | --- |
| `Q4 GEMV (Apple SIMD Swizzled 4-row)` `[14336×4096]` | `147.2–236.0 us` | `140.1–224.6 GB/s` | `4.05e-04 PASS` | 视 GPU DVFS 频率稳定在 ~147 us / 225 GB/s |
| `Fused RMSNorm+GateUp+SwiGLU (1 dispatch)` | `287.4–446.5 us` | `148.1–230.0 GB/s` | `4.59e-04 PASS` | 单次 dispatch 融合 |
| `Metal 3 Fused MoE`（`E=256, K=8, Warm SLC`） | `163.8 us` | `92.8 GB/s` | `1.98e-03 PASS` | 等量 32 步预热 |
| **`Metal 4 Fused MoE`**（`E=256, K=8, Warm SLC`） | **`139.6 us`** | **`108.9 GB/s`** | `1.98e-03 PASS` | 含 `MTL4VisibilityOptionDevice`，比 Metal 3 快 **`1.17×`** |
| `Metal 3 Fused MoE`（`E=256, K=8, Cold DRAM`） | `191.7 us` | `79.3 GB/s` | `1.98e-03 PASS` | 32-token 轮转穿透 SLC |
| **`Metal 4 Fused MoE`**（`E=256, K=8, Cold DRAM`） | **`153.4 us`** | **`99.1 GB/s`** | `1.98e-03 PASS` | 含 `MTL4VisibilityOptionDevice`，比 Metal 3 快 **`1.25×`**；41 层冷 DRAM MoE FFN **`6.29 ms/tok`（算子上限 ~`159.0 tok/s`）** |
| `Q4 Spec Verify Scalar` (`M=1` / `M=4` / `M=8`) | `166.0 / 331.1 / 413.0 us` | `199.2 / 100.2 / 80.7 GB/s` | `4.75e-04 PASS` | 全 `M` token + 首尾行校验 |
| **`Q4 Spec Verify simdgroup_matrix MMA (M=8, FP32)`** | **`313.5 us`** | **`106.3 GB/s`** | **`4.75e-04 PASS`** | 精度与标量一致；比标量 `M=8` 快 **`1.32–1.69×`** |
| `Split-K Q8_0 Flash Decoding` (`ctx=32768, H=32/4, D=128`) | `687.8 us` | `49.5 GB/s` | `3.57e-04 PASS` | 多 Q-head / 多 KV-head 交叉校验 |
| **`Split-K Q8_0 Flash Decoding`**（`ctx=32768, H=16/2, D=256`） | **`672.1 us`** | **`50.3 GB/s`** | **`3.78e-04 PASS`** | 精确匹配 `qwen4:35b-a3b` 注意力维度 |
| **Zero-Copy `Q4_K` 真实权重** `blk.0.ffn_gate_exps` `[16384×2048]` | **`147.1 us`** | **`128.3 GB/s`** | `4.43e-04 PASS` | 零拷贝直读真实 `qwen4` GGUF |
| **Zero-Copy `Q6_K` 真实权重** `blk.0.ffn_down_exps` `[65536×512]` | **`161.8 us`** | **`170.1 GB/s`** | `4.54e-04 PASS` | 零拷贝直读真实 `qwen4` GGUF |
| **Zero-Copy `Q6_K` 真实权重** `output.weight` `[248320×2048]` | **`2558.7 us`** | **`163.0 GB/s`** | `4.47e-04 PASS` | 零拷贝直读真实 `qwen4` LM Head |

## 4. 下一步（Phase 2：端到端完整推理 & 正面 PK 本机 Ollama）

已验证的积木已经齐备，下一步将把引擎从“算子层”推进到“可生成文本的完整本地推理引擎”：
1. **完整 Transformer / Hybrid 模型前向循环 + BPE Tokenizer（直接从 GGUF KV 读取词表）**：先打通一个标准 Dense/MoE 架构（如 Qwen3 / Llama3 或 `qwen4exp` 完整层），做到真实端到端出字并与本机 Ollama 跑同一 Prompt 同上下文正面测速对比。
2. **加载期异步权重预重排缓存（`Q4_K → Apple SIMD Swizzled Q4`）**：把上面测出来的 `128 GB/s → 235 GB/s` 的 **1.83×** 红利直接兑现到真实模型里。
3. **动态 Paged KV Block Manager + 两级 Radix SSD Prefix Cache + `Memory Pressure` 守护 + Go 控制面 UDS 接入**：正式在 ModelDock App 里直接加载并替代 Ollama 运行本地模型。
