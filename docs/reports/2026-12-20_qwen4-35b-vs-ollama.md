# ModelDock Native Metal Engine vs 本机 Ollama — `qwen4:35b-a3b-q4_K_M` 实机正面 PK 报告

日期：2026-12-20 · 测试机器：Apple M4 Pro（16 GPU Core / 64 GB Unified Memory / ~273 GB/s / macOS 26.3.1） · 模型：本机真实 33.60 GiB `qwen4:35b-a3b-q4_K_M`（`qwen4exp`, 40 层主干 + 1 层原生 MTP `blk.40`, 912 tensors）

> 严格声明：本报告全部速度数据均为**本机真实 33.60 GiB `qwen4:35b-a3b-q4_K_M` 完整端到端 128-token 生成实测**（非合成算子、非模拟），同模型、同 Prompt、同贪心采样（`temperature = 0`）。

## 1. 实机端到端正面 PK 成绩单

| 引擎与运行模式 | 热态 Decode 速度 | 相对 Ollama 提速 | 单 Token 延迟 | GPU 内存占用（不含 OS 页缓存） | 备注 |
| --- | ---: | ---: | ---: | ---: | --- |
| **本机 Ollama (`llamacpp`, 100% GPU)** | `41.4 tok/s`（冷态 `38.7 tok/s`） | `1.00×` | `24.15 ms/tok` | `22.0 GiB`（`ollama ps`） | 冷加载 `45.16 s`；未启用 `blk.40` 原生 MTP |
| **ModelDock Native Metal (`M=1`, `--no-mtp`)** | **`52.1 tok/s`** | **`+25.8%`（`1.26×`）** | **`19.21 ms/tok`** | `19.28 GiB` ZeroCopy + `0.72 GiB` `Q4_32` + `166 MiB` State/KV | 零 Python、零 `llama.cpp`、纯自研 Metal + 无损 `Q4_32` 预重排 |
| **ModelDock Native Metal (`blk.40` 原生 MTP `M=2`)** | **`55.4–57.1 tok/s`** | **`+33.8% ~ +37.9%`（`1.34×–1.38×`）** | **`17.52–18.04 ms/tok`** | `19.77 GiB` ZeroCopy + `0.75 GiB` `Q4_32` + `170 MiB` State/KV | **MTP 接受率 `82.9%`（`58/70`）**；与 `M=1` **逐字节完全一致（100% 无损）** |

- **冷启动 / 首次加载说明**：模型文件位于外置磁盘 `/Volumes/ExternalSSD`，Ollama 首次加载阻塞 `45.16 s`；ModelDock 采用懒加载零拷贝 `mmap`（`load = 3.5 s`，含 0.75 GiB 稠密矩阵多线程无损重排与 `38 ms` `MTLBinaryArchive` 命中），首次 Prefill 按需分页约 `43.5 s`（热态 Prefill `516–600 ms`，约 `50–58 tok/s`）。
- **13.11 GiB PLE N-gram 词表零 GPU 占用**：`per_layer_token_embd.weight`（`Q5_0`, `160M × 128`）完全保持 CPU 懒加载 `mmap`，每 token 仅按需读取 16 行（`1.4 KB`），省去 **13.11 GiB（39%）** GPU 内存占用。

## 2. 跑赢本机 Ollama +26% ~ +38% 的 6 项核心自研突破

核心源码：[md_qwen4_kernels.metal](../../engine/metal/md_qwen4_kernels.metal)、[md_qwen4.h](../../engine/include/md_qwen4.h)、[md_qwen4.mm](../../engine/src/md_qwen4.mm)、[md_qwen4_run.cpp](../../engine/src/md_qwen4_run.cpp)、[md_tokenizer.cpp](../../engine/src/md_tokenizer.cpp)。

1. **完整原生 `qwen4exp` 极简融合执行图（20 dispatches/层，单 `MTLCommandBuffer` 全 40 层零 CPU 同步）**：
   - 完整实现 4 流 Hyper-Connections（`hc_norm / hc_down_inject(融合 ×0.25+SiLU) / hc_up / hc_gate_mix / hc_combine`）、Layer 1 膨胀因果卷积 PLE、30 层 Gated DeltaNet、10 层门控 GQA + IMRoPE（`head_dim=256, rope_dim=64`）与 40 层 256 专家 MoE + 门控 Shared Expert。
2. **Gated DeltaNet 单次写回融合内核（`q4e_gdn_step_norm`）**：
   - Pass 1 只读计算 `pred = decay * dot(S, k)`，Pass 2 合并衰减、外积更新与 `q` 点积并在同一 Threadgroup 内完成门控 RMSNorm（`sigmoid(z)`），每 token 直接省去 **60 MB DRAM 写回**。
3. **无损 `Q4_K → Apple SIMD Swizzled Q4_32` 预重排 + 无分支 32-bit `Q4_K` + 4-SG 低寄存器 `Q6_K`**：
   - 将所有高频稠密矩阵（`attn_qkv_gate` 16 层、`hc_*`、`ssm_out`、`attn_q/k/v/o` 共 `0.75 GiB`）多核无损重排为 `Q4_32`，消除 6-bit scale 位解包；对 `Q6_K`（含 `398 MiB` `output.weight`）改为 4 SIMDgroup × 2 row 降低寄存器压力。
4. **零 CPU 同步 256 专家 MoE + Shared Expert 融合**：
   - 单 Kernel 并行计算 256 专家 Router Logits + Shared Expert Sigmoid Gate，32-lane SIMD GPU 内 Top-8 Softmax，Gate+Up+SiLU 与 Down+加权归约（同时兼容 20 层 `Q4_K` 与 20 层 `Q6_K`）直接合并 8 路路由专家 + 1 路共享专家。
5. **原生 `blk.40` MTP 投机解码 + `M=2` 单次权重读取验证**：
   - 完整接通 GGUF 自带的 `blk.40`（`nextn_predict_layers=1`），实测接受率 **`82.9%`（`58/70`）**；`M=2` 验证内核对全部稠密矩阵及 `398 MiB` `output.weight` 只读一次权重同时产出两步 logits，与 `M=1` 逐字节 `diff` **EXACT MATCH**。
6. **O(1) 零拷贝双缓冲混合态回滚**：
   - 为 30 层 Gated DeltaNet 状态与 Layer 1 PLE 卷积历史维护双缓冲槽位（总计仅 `~170 MiB`）；`M=2` 验证时 `tok0` 写槽 `1-cur`、`tok1` 写槽 `cur`，接受零开销保留、拒绝仅翻转 `cur ^= 1` 完成 **0.000 ms 状态回滚**。

## 3. 回归验证与后续冲刺方向

- **全量回归**：`node --test scripts/*.test.cjs`（11/11 pass）、`CGO_ENABLED=1 go test ./internal/...`（全绿）、`./build/engine/md_llm_test`（真实 248K BPE + 4 层 Qwen3 CPU/GPU 等价性 + Prefix KV 复用全绿）。
- **继续拉大优势的下一步（冲击 `70–85+ tok/s` 与接入 App）**：
  1. **将 `md_qwen4` 封装为本地 OpenAI/SSE 常驻守护进程（`md_serve`）并接入 ModelDock Go 网关与 UI**：让 ModelDock App 直接驱动自研原生引擎（常驻内存后彻底消除冷加载，直接享受 `55–57 tok/s`）。
  2. **2-Step MTP（`M=3`）+ `M=2` 合并 Router / 专家去重**：82.9% 接受率下 2-step MTP 期望产出 `2.52 tok/周期`，同时对 `M=2/3` 共享激活专家只读一次权重，预计可进一步冲向 **`70+ tok/s`**（Ollama 的 **`1.7×`**）。
  3. **长上下文（>2048）QSA Block-4 Indexer 与 Batched Prefill GEMM**：把 Prefill 也从 `~55 tok/s` 拉到 `500+ tok/s`。
