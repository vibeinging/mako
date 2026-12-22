# ModelDock Native Metal Engine — Phase 2 端到端推理引擎与无损预重排报告

日期：2026-12-20 · 架构规格：[2026-12-19_native-metal-engine.md](../../docs/specs/2026-12-19_native-metal-engine.md)

## 1. 本阶段交付内容

将引擎从“单算子验证”升级为**完整的端到端纯原生 Metal LLM 推理引擎**（零 Python 依赖、单二进制、直接加载本机 Ollama GGUF Blob）：

1. **GGUF 按需数组读取 + 原生 GPT-2/Qwen Byte-Level BPE Tokenizer**
   - [md_gguf.h](../../engine/include/md_gguf.h) / [md_gguf.cpp](../../engine/src/md_gguf.cpp)：记录数组 `array_data_offset`，不增加 `open()` 内存开销，按需零拷贝解析 `tokenizer.ggml.tokens` / `merges` / `token_type`。
   - [md_tokenizer.h](../../engine/include/md_tokenizer.h) / [md_tokenizer.cpp](../../engine/src/md_tokenizer.cpp)：纯 C++20 实现字节级 BPE 编解码、特殊控制符最长前缀匹配，以及 ChatML（Qwen2/3/4）与 Llama-3 对话模板格式化。
2. **全套 Transformer 推理 Metal 算子 + 无损 `Q4_K → Swizzled Q4_32` 预重排**
   - [md_llm_kernels.metal](../../engine/metal/md_llm_kernels.metal)：
     - **Embedding**：支持 `Q4_K` / `Q6_K` / `Q8_0` / `F16` / `BF16` / `F32` 全部原生 GPU 查表。
     - **无损 Apple SIMD Swizzled `Q4_32` 算子**：加载期利用 GCD `dispatch_apply` 多核并行将 `Q4_K` 的 32 元素子块无损展开为连续 `uint32_t` nibble + `half2(d*sc, -dm*m)`（`5.0 bpw`，零 6-bit scale 位解包、零 nibble 反交织），支持融合残差加（`flags & 1`）、融合偏置（`flags & 2`）及单 dispatch `llm_gate_up_swiglu_q4_32`。
     - **零拷贝直读算子**：同时提供 `Q4_K` / `Q6_K` / `Q8_0` / `F16` / `BF16` / `F32` 全格式直读内核（支持 `--no-repack` 对比）。
     - **四合一注意力预处理内核（`llm_qk_norm_rope_kv_write`）**：单次 dispatch 完成 Qwen3 逐头 QK-RMSNorm + NeoX/Interleaved RoPE + K/V 写入 GPU KV Cache。
     - **自适应 Split-K GQA Flash Decoding**：支持 `head_dim = 64 / 128 / 256` 与任意 GQA 比例。
     - **两阶段 GPU Argmax**：256K 词表贪心采样仅回读 4 字节 `token_id`。
3. **端到端 GPU 推理引擎与流式 CLI**
   - [md_llm.h](../../engine/include/md_llm.h) / [md_llm.mm](../../engine/src/md_llm.mm)：支持 `llama`、`qwen2`、`qwen3`（含 Qwen2 QKV Bias 与 Qwen3 QK-Norm）；单 token 全层前向 + 采样编码进**单个 `MTLCommandBuffer`**（零层间 CPU 同步），附带 `MTLResidencySet` 驻留优化与**多轮自动 Prefix KV Cache 复用**。
   - [md_run.cpp](../../engine/src/md_run.cpp)：流式推理命令行（`./build/engine/md_run <ollama-model-or-gguf> "prompt"`），支持 `--max-tokens`、`--temp`、`--ctx`、`--no-repack`、`--raw`。

## 2. 实机验证证据（Apple M4 Pro · macOS 26.3.1）

> 严格区分说明：以下 Test 1 为**本机真实 33.6 GiB `qwen4:35b-a3b-q4_K_M` 词表实测**；Test 2 为**合成 4 层 Qwen3 GGUF 文件的端到端 CPU-FP32 vs GPU 逐 token 精确等价性校验**（尚非真实大权重模型与 Ollama 的端到端吞吐对决）。

| 验证项 | 测试内容 | 实测结果 | 结论 |
| --- | --- | --- | --- |
| **Test 1: 真实 248K BPE Tokenizer** | 直读本机 `qwen4:35b-a3b-q4_K_M` 的 248,320 词表与 merges，中英代码 + ChatML 编解码往返 | 3 组样本 100% EXACT round-trip；ChatML 特殊 token 正确识别 | **PASS** |
| **Test 2A: Zero-Copy Raw `Q4_K` 全层前向** | 4 层 Qwen3（含 QK-Norm、QKV Bias、NeoX RoPE、GQA KV Cache、Q8_0 LM Head）连续 8 步 vs 独立纯 CPU FP32 参考 | `top1=8/8`、`max_abs=1.16e-02`、`first_tok=361` 完全一致 | **PASS** |
| **Test 2B: Lossless `Q4_32` 预重排全层前向** | 同 GGUF 开启多核并行 `Q4_K → Swizzled Q4_32` 重排 vs 独立纯 CPU FP32 参考 | `top1=8/8`、`max_abs=1.08e-02`（无精度损失），4 层合成模型 `generate()` 提速 `3.1×`（`1099.8 → 3461.6 tok/s`） | **PASS** |
| **Test 2C: 多轮 Prefix KV 复用** | Turn 1（4 tok）后不清空 KV，Turn 2（8 tok 共享前 4 tok）执行 `generate()` | `reused=4 tok`，生成序列与冷 Prefill **100% 逐 token 一致** | **PASS** |
| **原有项目回归测试** | `node --test scripts/*.test.cjs` + `CGO_ENABLED=1 go test ./internal/...` | 11/11 Node + Go 全绿 | **PASS** |

## 3. 下一步：真实模型端到端正面 PK 本机 Ollama

目前本机 Ollama 仅拉取了 `qwen4:35b-a3b-q4_K_M`（`qwen4exp` 混合 SSM+HC+PLE+256-MoE 架构）与 `bge-m3` 嵌入模型，尚未安装标准 `qwen3` / `qwen2.5` / `llama3.2` 模型。下一步有两条并行路线可选：
1. **立刻实机 PK Ollama**：在本机拉取一个标准模型（如 `qwen3:4b` ~2.5 GB 或 `qwen2.5:7b` ~4.7 GB），立即用 `./build/engine/md_run`（分别测 Zero-Copy `Q4_K` 与 Lossless `Q4_32` 预重排）和本机 `ollama run` 跑同一 Prompt 同上下文正面测速与输出对比。
2. **接入 ModelDock Go 网关 & UI**（或补齐 `qwen4exp` 的 SSM/DeltaNet + 256-MoE 前向）：将原生引擎封装为 UDS/HTTP 本地推理后端，直接接入 ModelDock App 对话面板与性能看板。
