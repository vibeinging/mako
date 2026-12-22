# ModelDock Native Metal Engine & Infra 架构设计方案

日期：2026-12-19 · 目标平台：Apple Silicon（macOS 14+ / macOS 26 Metal 4 优先优化） · 基准目标机：Apple M4 Pro（16 GPU Core / 64 GB Unified Memory / ~273 GB/s）

## 1. 目标与核心判断

ModelDock 的目标不是再做一个“套壳 Ollama”或“进程启停代理（如 `llama-swap`）”，而是打造 **Apple Silicon 原生 AI 推理引擎 + 本地/云端统一工作台**，在以下四个核心指标上对本机 Ollama 实现硬核超越：

1. **稀疏 MoE 与稠密模型 Decode 吞吐**：通过原生 Metal 算子融合、Apple 32-wide SIMD 权重预重排、零 CPU 同步 Fused MoE，突破框架调度与反量化瓶颈（目标相对 Ollama 默认路径 **+20% ~ +50%**）。
2. **代码/Agent 场景突破带宽物理墙**：通过 Few-Row `simdgroup_matrix` / Metal 4 TensorOps MMA（`M = 2..16`）+ 无损 **Prompt-Lookup（N-gram）** 及 **Tree-Based Speculative Decoding**（借鉴 `trymirai/uzu`），一次权重读取并行验证多个候选 token（目标代码编辑与结构化输出 **+40% ~ +120%**）。
3. **长上下文与多轮 Agent 首字延迟（TTFT）**：通过 **动态 Paged KV Block Manager**（`Q8_0`/`Q4_0` 量化 KV + Split-K Flash Decoding）与 **两级 Radix Prefix Cache（RAM 热块 + NVMe SSD 冷块）**（借鉴 `oMLX` / SGLang），消除 Ollama 静态预分配内存悬崖与重复 prefill（多轮 TTFT 压降 **3×–10×**）。
4. **整机体验与统一控制面**：零 Python 依赖、单二进制原生引擎、监听 macOS `Memory Pressure` 优雅让位、请求取消 `<15ms` 级 GPU 中止，并与 ModelDock 现有 Go 网关（OpenAI + Anthropic `/v1/messages` 双协议、云端多 Key 路由、看板、对话面板）无缝融合。

---

## 2. 站在开源巨人的肩膀上（明确吸收与边界）

| 开源项目（协议） | 我们直接吸收的设计与实现思路 | 不照搬的部分 |
| --- | --- | --- |
| **`trymirai/uzu`（MIT）** | 零 Python 原生 Metal 路线、树状投机解码（Tree Speculative）、紧耦合统一内存零拷贝执行循环 | 不引入其闭环 `.mirai-m` 私有转换门槛，优先直读 GGUF / Ollama Blob / SafeTensors |
| **`ml-explore/mlx`（MIT）** | Apple Silicon 专属 Affine 4-bit（`group_size=64`）量化数学布局、Metal 4 / 新硬件指令演进方向 | 不引入 Python 解释器与通用惰性计算图调度开销 |
| **`philipturner/metal-flash-attention`（MIT）** | Threadgroup SRAM Tiled FlashAttention 与 Metal 寄存器排布优化 | 按需精简为推理专用（Forward + Split-K Flash Decoding + 量化 KV） |
| **`jundot/omlx`（Apache-2.0）** | Paged SSD 分层 Prefix KV Cache、4-bit KV 压缩、OpenAI + Anthropic 双协议面向 Coding Agent 的设计 | 用原生 C++/ObjC++ 替代 Python 服务层 |
| **`ggml-org/llama.cpp`（MIT）** | GGUF 格式规范、Tokenizer/Chat Template 生态兼容、冷门架构与视觉编码器兜底 | 不走其通用跨平台图执行主循环，主力模型走 ModelDock 融合 Metal 路径 |

---

## 3. 总体分层架构

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                     ModelDock.app (Swift + WKWebView)                    │
│   总览看板(TTFT/Prefill/Decode/KV命中率) · 本地模型库 · 内存水位 · 对话   │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     │ HTTP / SSE (127.0.0.1:17321)
┌────────────────────────────────────▼─────────────────────────────────────┐
│                   ModelDock Control Plane (Go 1.25)                      │
│  · OpenAI (/v1/chat/completions, /v1/responses, /v1/embeddings)          │
│  · Anthropic (/v1/messages) 本地协议桥接（Thinking + Tool Calling）      │
│  · 本地引擎 + 云端厂商统一路由 · 用量与吞吐统计 · 模型下载(HF/ModelScope) │
└────────────────────┬──────────────────────────────────┬──────────────────┘
                     │ Unix Domain Socket + SHM Ring    │ HTTPS (Cloud APIs)
┌────────────────────▼───────────────────────────┐      ▼
│   modeldock-engine (C++20 / ObjC++ + Metal)    │   云端厂商路由
│  ┌──────────────────────────────────────────┐  │
│  │  1. Scheduler & Continuous Batcher       │  │
│  │     · 树状/N-gram 投机解码器              │  │
│  │     · <15ms Step 边界即时取消             │  │
│  ├──────────────────────────────────────────┤  │
│  │  2. Unified Memory & Radix KV Governor   │  │
│  │     · DISPATCH_SOURCE_TYPE_MEMORYPRESSURE│  │
│  │     · Paged KV Pool (Q8_0 / Q4_0)        │  │
│  │     · RadixTree RAM ↔ NVMe SSD 冷热分层  │  │
│  ├──────────────────────────────────────────┤  │
│  │  3. Zero-Copy Model Loader & Repacker    │  │
│  │     · 直读 GGUF / Ollama Blob / MLX      │  │
│  │     · mmap + newBufferWithBytesNoCopy    │  │
│  │     · 128B SIMD Swizzle 权重预重排缓存   │  │
│  ├──────────────────────────────────────────┤  │
│  │  4. Native Metal 4 / MSL Compute Kernels │  │
│  │     · Fused RMSNorm + QKV + RoPE + KVWr  │  │
│  │     · Fused RMSNorm + GateUp + SwiGLU    │  │
│  │     · Fused MoE (GPU-only TopK + GEMV)   │  │
│  │     · Few-Row MMA (M=2..16 投机验证)      │  │
│  │     · Split-K Paged Flash Decoding       │  │
│  │     · Hybrid Linear/DeltaNet State Kernel│  │
│  └──────────────────────────────────────────┘  │
└────────────────────────────────────────────────┘
```

### 为什么选 **C++20 / Objective-C++ + MSL（运行时编译 + `MTLBinaryArchive`）**？
1. **零工具链障碍**：macOS 原生 `MTLDevice.newLibraryWithSource` 在运行时直接编译 Metal Shader 为当前芯片最优机器码，并通过 `MTLBinaryArchive` 持久化缓存到磁盘（二次启动 `<5ms`），**不强依赖用户安装 Xcode MetalToolchain**。
2. **Day-1 吃满 Metal 4**：macOS 26 SDK 的 `MTL4CommandQueue`、`MTL4ComputeCommandEncoder`、`MTLResidencySet` 与 MSL 4.0 `metal::tensor` / `mpp::tensor_ops::matmul2d` 在 Objective-C++ 中零封装延迟直调。
3. **极小体积与确定性内存**：无 Python、无 GC 停顿，单原生二进制 `<3 MB`，直接操作 `mmap` / `madvise` / `bytesNoCopy` / `os_proc_available_memory`。

---

## 4. 6 大核心 Metal 算子设计规格

### 4.1 `md_q4_gemv_swizzled` — Apple 32-wide SIMD 预重排 4-bit GEMV
- **痛点**：通用 `Q4_K_M` 需在 shader 内做多层 scale 解包和跨 lane 跳跃访问，ALU 与 cache 效率低于硬件峰值。
- **方案**：支持两种路径：
  - **直读路径**：原生 `Q4_0` / `Q4_K` Metal SIMD GEMV（首次加载即跑）；
  - **极速预重排路径（Swizzled Affine-Q4, `group_size=64`）**：权重加载或后台转换时，将每组 64 个 4-bit 权重按 Apple GPU 32-thread SIMDgroup 连续 128B cache-line 布局重排，32 个线程每个线程一次 `uint32_t` 加载处理 8 个权重，配合纯位运算移位反量化 + `half2` / `float` FMA + `simd_sum` 归约，最大化逼近 273 GB/s（M4 Pro）物理带宽上限。

### 4.2 `md_fused_norm_ffn` & `md_fused_norm_qkv` — 单 Pass 融合算子
- **痛点**：每层 15–20 次独立 Metal Dispatch 造成频繁统一内存读写与编码延迟。
- **方案**：
  - **`Fused_RMSNorm_GateUp_SwiGLU`**：单 Threadgroup 将 `x`（2048–8192 维）一次性读入 32KB Threadgroup SRAM 计算 RMSNorm（`simd_sum` + 一次 `threadgroup_barrier`），随后同一组线程共享 SRAM 里的归一化向量，并行计算 `Gate` 与 `Up` 两路量化投影，并在寄存器中直接完成 `silu(gate) * up` 输出，**消除中间激活写回与两次输入重读**。
  - **`Fused_RMSNorm_QKV_RoPE_KVWrite`**：同理融合归一化、Q/K/V 投影、原地 RoPE 旋转编码及 `Q8_0` 量化写入 Paged KV Block。

### 4.3 `md_fused_moe` — 零 CPU 同步稀疏 MoE 融合内核
- **痛点**：针对 30B–60B 稀疏 MoE（如本机 `qwen4:35b-a3b`），传统实现常在路由器输出后回读 CPU 再逐专家 dispatch，产生严重 GPU bubble。
- **方案**：
  - Step 1：GPU 单 Kernel 计算 Router Logits → Softmax/Top-K → 写入 GPU Resident Buffer `expert_ids[top_k]` & `expert_weights[top_k]`（**永不回读 CPU**）；
  - Step 2：**`Fused_MoE_GateUp_SiLU`** 网格维度按 `(out_blocks, top_k)` 发射，各 Threadgroup 直接从 GPU buffer 读取 `expert_ids[k]` 计算对应专家权重指针偏移，完成 Gate/Up 量化投影与 SiLU 融合；
  - Step 3：**`Fused_MoE_Down_WeightedReduce`** 读取各激活专家隐状态，完成 Down 投影并按 `expert_weights[k]` 在单 Kernel 内累加融合写回残差流（附带 Shared Expert 并行路径）。

### 4.4 `md_few_row_mma` — 投机验证与微批专用 MMA（`M = 2..16`）
- **痛点**：`B=1` 读 1 次权重只出 1 个 token，受死于显存带宽；若 `M=4..8` 退化为慢速 GEMM，投机验证失去意义。
- **方案**：针对 `M ∈ {2, 4, 8, 16}`，在寄存器中**只读取一次 4-bit 权重块**，实时反量化后同时与 `M` 个输入向量做外积/FMA（或使用 `simdgroup_matrix` / Metal 4 `mpp::tensor_ops::matmul2d`），实现 **验证 4–8 个 token 仅耗时单 token 的 1.05×–1.30×**，使 N-gram / Tree / MTP 投机解码实现真正的 **2×–4× Decode 跃升**。

### 4.5 `md_flash_decode_paged` — Split-K 分页量化 Flash Decoding
- 按 KV Page（16/32 tokens/page）与 Sequence 分片（Split-K）调度，确保 4–8 个 KV Head 的 GQA 模型在长上下文也能打满 M4 Pro 全部 16 个 GPU 核；寄存器内即时反量化 `Q8_0` / `Q4_0` KV Cache，配合 Online Softmax 归约。

### 4.6 `md_hybrid_recurrent` — 现代混合架构支持（线性注意力 / DeltaNet）
- 现代超长上下文模型（如 Qwen3.5 / Qwen4 1M 上下文混合架构）包含线性注意力 / Gated DeltaNet 与 GQA 混合层；通过单 Kernel 在 Threadgroup SRAM 内完成循环状态矩阵更新，避免大状态反复写回统一内存。

---

## 5. 5 大核心 Infra 子系统

1. **Zero-Copy Loader & Ollama Blob 直读**：支持解析 `~/.ollama/models/manifests` 与 `blobs`，直接 `mmap` + `newBufferWithBytesNoCopy` 映射已有 GGUF（零复制、不占双份硬盘）；首次加载可选生成 SIMD 预重排缓存文件。
2. **Paged KV Block Manager + 两级 Radix Prefix Cache**：
   - 按 16/32 token 分配固定大小 KV Block，显存占用随实际对话长度线性增长，彻底解决 256K `num_ctx` 启动即爆内存的问题。
   - 前缀树索引系统提示词与多轮历史，内存不足或切换模型时异步压缩写入本机 NVMe SSD（`~/Library/Application Support/ModelDock/kvcache/`），再次命中毫秒级恢复。
3. **Apple Silicon Unified Memory Governor**：
   - 启动时探测芯片型号、物理内存、`recommendedMaxWorkingSetSize` 与 `iogpu.wired_limit_mb`；
   - 运行期挂载 `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`；进入 `WARN` 时主动驱逐冷 KV 至 SSD，进入 `CRITICAL` 时优雅暂停新请求并释放非活跃模型 Residency Set。
4. **Go ↔ Native Engine IPC 协议**：
   - 通过 Unix Domain Socket 传输结构化控制帧（load / unload / infer / cancel / stats），推理 token 流与实时遥测（`ttft_ms`、`prefill_tps`、`decode_tps`、`spec_accept_rate`、`kv_hit_rate`、`gpu_mem_mb`）低延迟回传 Go 网关，直接驱动 ModelDock 总览看板与聊天界面。
5. **模型架构渐进覆盖**：
   - **自研极速引擎优先覆盖**：Qwen3/4（Dense + MoE）、Llama 3/4、Gemma 3/4、BGE-M3 Embedding；
   - **兼容策略**：先在 Phase 0 验证底层算子实测带宽与吞吐，再在 Phase 1 接通真实 GGUF 端到端推理与 Ollama 真机对决。

---

## 6. 里程碑与硬验收指标（拒绝纸上谈兵）

| 阶段 | 交付物 | 硬验收指标（M4 Pro 64GB 实机） |
| --- | --- | --- |
| **Phase 0（当前）** | `engine/` 原生 C++/ObjC++/Metal 内核工程 + 4 大核心融合算子微基准（Swizzled Q4 GEMV、Fused RMSNorm+GateUp+SwiGLU、Zero-CPU-Sync Fused MoE、Few-Row Speculative Verify MMA） | Q4 GEMV 有效带宽达到 **≥ 75% 理论峰值（>200 GB/s）**；Fused 算子相对非融合基线 **+20% 以上**；`M=4..8` 投机验证相对 `M=1` 耗时比 **< 1.35×** |
| **Phase 1** | Zero-Copy GGUF 解析器（含 Ollama Blob 直读）+ Qwen Dense/MoE 完整前向推理 + Tokenizer + CLI Benchmark | 与本机 Ollama 同模型同 Prompt 实测对比，**Decode 吞吐或代码场景提速 ≥ 25%**，内存峰值显著更低 |
| **Phase 2** | Paged KV Block Manager + 两级 Radix SSD Prefix Cache + Prompt-Lookup / Tree Speculative + Memory Pressure Governor | 32K 上下文多轮 TTFT 相比 Ollama **降低 ≥ 3×**，取消请求 GPU 中止 `< 20ms` |
| **Phase 3** | 接入 ModelDock Go 控制面（UDS IPC、Anthropic `/v1/messages` 本地桥接、UI 本地模型管理与实时性能遥测） | 无缝替代本机 Ollama 服务于 Claude Code / Codex / ModelDock 内置对话 |
