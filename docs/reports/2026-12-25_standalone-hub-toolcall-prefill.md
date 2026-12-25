# Standalone Model Hub, Native Tool Calling, and MoE Cold-Prefill Verification Report

- **Date**: 2026-12-25
- **Branch**: `feature/standalone-hub-tools-prefill`
- **Target Hardware**: Apple Mac mini (M4 Pro, 12 CPU / 16 GPU cores, 64 GB Unified Memory, ~273 GB/s DRAM bandwidth, macOS 26.3.1, Metal 4)
- **Storage Topology**: Internal APFS NVMe (`~48.6 GiB` free) + External USB 3.2 Gen 2 UASP SSD (`~581.4 GiB` free)
- **Primary Test Model**: `qwen4:35b-a3b-q4_K_M` (`33.60 GiB` GGUF, `qwen4exp`, 256 routed experts, top-8 + 1 shared expert, hybrid Gated DeltaNet + Full Attention, `full` residency mode, stored on external USB SSD)

---

## 1. Scope of Changes

Three parallel engineering tracks were implemented and integrated into `Mako.app` (`v0.5.0`):

1. **Standalone Model Hub & External-SSD Resumable Downloader**:
   - Backend (`pkg/makocore/downloader.go`, `pkg/makocore/server.go`): HTTP `Range` (`206 Partial Content`) resumable `.part` downloader, optional SHA-256 verification, atomic rename, free-space guard, single-level external volume discovery (filtering read-only mounts and `< 4 GiB` volumes), `model_dirs.conf` custom directory persistence, and automatic model route import (`mako/<stem>`).
   - Native Engine (`engine/src/md_gguf.cpp`): Single-level GGUF discovery from `$MAKO_DATA_DIR/model_dirs.conf` on every scan without daemon restart.
   - Workbench UI (`ui/app/model-hub.js`, `ui/app/model-hub.css`, `ui/index.html`, `ui/app/app.js`): Curated GGUF catalog dialog, storage volume selector, HuggingFace / `hf-mirror.com` mirror switch, custom HF repo or HTTPS URL form, and pause/resume/cancel controls.
2. **Native Engine Tool Calling (OpenAI & Anthropic Protocols)**:
   - Tokenizer & Prompt Renderer (`engine/include/md_tokenizer.h`, `engine/src/md_tokenizer.cpp`): Preserves `<tool_call>` (`248058`) and `</tool_call>` (`248059`) special tokens during decoding; implements the `qwen4exp` XML tool prompt/history template (`<tool_call><function=...><parameter=...>`) alongside ChatML/Qwen3/Llama JSON tool formatting and tool-result turn ordering.
   - Server & Stream Parser (`engine/include/md_serve.h`, `engine/src/md_serve.mm`): `ToolCallStreamParser` supporting both Qwen4 XML (with schema-aware JSON parameter coercion for integers, numbers, booleans, arrays, and objects) and JSON tool-call formats across streaming and non-streaming `/v1/chat/completions`, plus Anthropic `/v1/messages` (`tool_use` / `input_json_delta` / `tool_result`) via `pkg/makocore/anthropic_bridge.go`.
3. **MoE Cold-Prefill Metal Optimization & Long-Context Scaling**:
   - Engine & Shaders (`engine/include/md_expert.h`, `engine/src/md_qwen4.mm`, `engine/metal/md_qwen4_kernels.metal`): Raised full-residency prefill batch limit `kMaxPrefillBatch` from `256` to `512` (keeping dynamic Flash-MoE capped at `8`), widened `b_moe_hot_tiles` to `1024`, moved MTP token IDs to a dedicated `MTLBuffer` (avoiding the `4 KiB` `setBytes` limit), added GPU-driven indirect dispatch (`b_moe_indirect`, `dispatchThreadgroupsWithIndirectBuffer:`), exposed runtime ablation toggles (`MD_QWEN4_PREFILL_BATCH`, `MD_QWEN4_MOE_HOT_THRESH`, `MD_QWEN4_MOE_INDIRECT`), and hoisted invariant super-block constants/zero-padding in the FP32 MMA16 MoE kernels.

---

## 2. Real-Hardware Verification (`qwen4:35b-a3b-q4_K_M`, M4 Pro 64 GB)

### 2.1 Single-Variable Cold-Prefill Ablation (`N=3`, Warm Residency, `cached_prefix_tokens = 0`)

Each trial used a fresh leading nonce on a `~1,800`-token structured prompt (`temperature = 0.0`, `seed = 42`, `enable_thinking = false`, `max_tokens = 128`) with the model resident in full-memory mode and `0` cached prefix tokens.

| Config | `B` (Batch) | `hot_thresh` | `indirect` | Prompt Tokens | Engine TTFT (ms, mean ± std) | Prefill Throughput (tok/s) | Decode Throughput (tok/s) | Parity SHA-256 (128 tok, fixed prompt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P0` (Baseline) | 256 | 5 | 0 | 1,800 | `4,867.9 ± 11.8` | `369.8 ± 0.9` | `50.5 ± 0.3` | `62d149a1cf7220e8` (repeat `P0_a/b` identical) |
| `P1` (+Indirect only) | 256 | 5 | 1 | 1,797 | `5,144.8 ± 36.3` | `349.3 ± 2.5` | `46.8 ± 1.0` | `c14a4a116fac5bca` |
| `P2` (+Hot Thresh `5→3`) | 256 | 3 | 1 | 1,797 | `5,075.5 ± 49.7` | `354.1 ± 3.5` | `48.9 ± 3.2` | `dd0b4d3cb86a4c46` |
| `P4` (`B=512, T=5`, direct) | 512 | 5 | 0 | 1,787 | `4,760.0 – 4,910.8` *(diag, N=2)* | `363.7 – 375.4` | — | `e19cece5bd42f648` |
| `P5` (`B=512, T=3`, direct) | 512 | 3 | 0 | 1,787 | `4,904.7 – 5,144.1` *(diag, N=2)* | `347.2 – 364.3` | — | `9f6443313dfbf67f` |
| **`P3` (Selected Default)** | **512** | **3** | **1** | **1,799** | **`4,767.2 ± 18.9`** | **`377.4 ± 1.5`** | **`49.5 ± 1.7`** | **`9f6443313dfbf67f`** |

**Key Ablation & Numerical Parity Findings**:
- **Hardware Crossover for Indirect Dispatch (Negative Result at `B=256`, Positive Result at `B=512`)**:
  - At `B=256, hot_thresh=5` (`P0 → P1`), enabling `dispatchThreadgroupsWithIndirectBuffer:` **regressed** cold prefill TTFT by `+276.9 ms` (`-5.5%`), because the worst-case direct grid bound was small enough that indirect-argument fetch overhead outweighed skipping empty threadgroups.
  - At `B=512, hot_thresh=3` (`P5 → P3`), the direct dispatch upper bound (`total_hot_y` up to `548`) launches large numbers of empty MMA16 threadgroups across 40 layers, degrading direct dispatch to `4,904.7 – 5,144.1 ms` (`347.2 – 364.3 tok/s`). Enabling GPU indirect dispatch (`P3`) eliminated those empty threadgroups and improved TTFT to **`4,767.2 ± 18.9 ms` (`377.4 ± 1.5 tok/s`, peaking at `391.5 tok/s` at `1,789` tokens under `max_seq_len=8192`)** — `+8.7%` faster than `P5` and faster than baseline `P0` (`-100.7 ms` / `+2.1%`).
- **Bit-Exact Indirect Dispatch & FP32 Re-Association**:
  - Holding `(B=512, hot_thresh=3)` fixed, `P3` (`indirect=1`) and `P5` (`indirect=0`) produced **100% bit-exact identical 128-token output SHA-256 (`9f6443313dfbf67f == 9f6443313dfbf67f`)**.
  - Changing `hot_thresh` (`5 → 3`) shifts experts with `3–4` routed tokens from 32-lane `simd_sum` (`slc_mb`) to 8×8 hardware `simdgroup_multiply_accumulate` (`mma16_mb`), and changing `B` (`256 → 512`) alters prefill chunk boundaries. Both are pure IEEE-754 FP32 reduction-order differences (zero additional quantization loss), which can flip near-tied greedy argmax tokens over a 1,787-token prompt + 128-token rollout.

### 2.2 Head-to-Head Long-Context Scaling Curve: Mako (`P3`) vs. Local Ollama

Both engines ran on the same Mac mini M4 Pro with mutual exclusion (`0` competing models loaded; `ollama ps` empty during Mako runs and `md_serve` unloaded during Ollama runs), `temperature = 0.0`, `seed = 42`, `think = false`, `max_tokens = 128`, `num_ctx / max_seq_len = 8192`, `0` prefix cache hits.

| Target Context | Mako Actual Prompt Tokens | Mako Cold Prefill (ms / tok/s) | Mako Decode (tok/s) | Ollama Actual Prompt Tokens | Ollama Cold Prefill (ms / tok/s) | Ollama Decode (tok/s) | Decode Ratio (Mako / Ollama) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ~512 | 608 | `1,687.7 ms` / `360.3 tok/s` | **`49.41`** | 566 | `1,393.9 ms` / `406.1 tok/s` | `34.49` | **`1.43×` (+43.3%)** |
| ~1,343 | 1,789 | `4,569.2 ms` / `391.5 tok/s` | **`50.52`** | 1,656 | `3,756.2 ms` / `440.9 tok/s` | `33.35` | **`1.51×` (+51.5%)** |
| ~2,048 | 2,699 | `7,355.5 ms` / `366.9 tok/s` | **`50.03`** | 2,496 | `5,564.7 ms` / `448.5 tok/s` | `38.05` | **`1.31×` (+31.5%)** |
| ~4,096 | 5,429 | `15,112.7 ms` / `359.2 tok/s` | **`44.68`** | 5,016 | `11,901.4 ms` / `421.5 tok/s` | `38.33` | **`1.17×` (+16.6%)** |

*(Note: Prompt token counts differ slightly between Mako and Ollama due to minor chat-template boilerplate length differences; throughput is normalized per each engine's actual prompt token count.)*

- **Honest Assessment**:
  - **Decode advantage**: Mako maintains `49.4 – 50.5 tok/s` through `2,699` tokens and `44.7 tok/s` at `5,429` tokens (`+16.6%` to `+51.5%` faster than local Ollama across the entire curve).
  - **Cold prefill boundary**: On completely uncached cold prompts (`0` prefix cache reuse), Mako reaches `359 – 392 tok/s` vs. Ollama's `406 – 449 tok/s` (`~11–18%` slower on dense uncached prefill due to full-FP32 MMA accumulation vs. mixed-precision FP16/BF16 GEMM). In multi-turn Agent workloads with shared system/tool prefixes, Mako's Hybrid Prefix Cache bypasses repeated prefill (`~55 ms` warm TTFT).

### 2.3 Real-Model Native Tool Calling & 6 Forwarding Invariants (`qwen4:35b-a3b-q4_K_M`)

Executed end-to-end through `makocore.Server` driving `/Applications/Mako.app/Contents/MacOS/md_serve` on a live `qwen4:35b-a3b-q4_K_M` instance (`load_sec = 4.98 s` from warm UBC):

| Verification Case | Protocol / Mode | Turn 1 Result | Turn 2 Result | Status |
| :--- | :--- | :--- | :--- | :---: |
| OpenAI non-streaming, thinking off | `POST /v1/chat/completions` (`stream=false`) | `finish_reason="tool_calls"`, `lookup_model_spec`, `top_k` typed as JSON `int(8)`, `0` XML leak | `finish_reason="stop"`, final answer incorporates `role="tool"` JSON | **PASS** |
| OpenAI streaming, thinking off | `POST /v1/chat/completions` (`stream=true`) | `finish_reason="tool_calls"`, `delta.tool_calls` valid JSON `int(8)`, `0` XML leak | `finish_reason="stop"`, final answer incorporates tool result | **PASS** |
| OpenAI streaming, thinking on | `POST /v1/chat/completions` (`enable_thinking=true`) | `reasoning_content` populated cleanly, `finish_reason="tool_calls"`, `top_k=int(8)`, `0` XML leak | `finish_reason="stop"`, final answer incorporates tool result | **PASS** |
| Anthropic streaming (Claude Code bridge) | `POST /v1/messages` (`stream=true`) | `content_block_start(tool_use)` + `input_json_delta` (`top_k=int(8)`) + `stop_reason="tool_use"` | `tool_result` accepted, `stop_reason="end_turn"`, coherent reply | **PASS** |
| Streaming + Mid-stream Cancel | SSE client `context.CancelFunc` after 3 chunks | Client abort completed in `0.09 ms`; subsequent request returned `200` cleanly | — | **PASS** |
| Error Propagation | Unknown model alias | Structured `HTTP 400` error without engine crash | — | **PASS** |
| Concurrent Duplicate Requests | `2×` simultaneous identical `POST /v1/chat/completions` | Both returned `HTTP 200` cleanly via engine serialization | — | **PASS** |
| Auth & Origin Isolation | Missing Bearer on `/api/hub/state`; untrusted `Origin` on `/v1/chat/completions` | `HTTP 401` and `HTTP 403` respectively | — | **PASS** |
| Restart Persistence | Close & reopen `Activity` SQLite store | All `12` recorded request metadata rows persisted cleanly | — | **PASS** |

### 2.4 Real External-SSD Detection (`GET /api/hub/state`)

- Detected mounted external USB SSD (`external=true`, `581.37 GiB` free) alongside the internal disk (`48.6 GiB` free).
- Correctly excluded read-only `< 4 GiB` mounted installer volumes (`small_readonly_filtered=true`).

---

## 3. Local Synthetic, Unit & Browser UI Verification (Separated from Real-Model Results)

The following checks verified downloader mechanics, parser edge cases, Metal kernel compilation, and frontend UI without making external internet model downloads:

| Suite / Check | Scope | Result |
| :--- | :--- | :---: |
| Synthetic GGUF `206` Pause/Resume -> Hot Discovery | Local `httptest.Server` (`2 MiB` valid GGUF v3 header) -> `POST /api/hub/download` -> pause (`131,072 B` `.part`) -> `HTTP 206` Range resume (`1` range req) -> SHA-256 verified -> auto-import (`mako/synth-e2e-qwen3`) -> `model_dirs.conf` written -> live `md_serve` `GET /v1/models` discovered `mako/synth-e2e-qwen3` with **zero restart** | **PASS** |
| C++ Engine Tests | `md_llm_test`, `md_expert_test`, `md_dflash2_test`, `md_serve_test` (`13/13` tool-calling & tokenizer cases), Metal indirect-dispatch `10/10` GPU parity & 0-ULP MMA16 parity | **PASS** |
| Go Race Suite | `go test -race -count=1 ./pkg/makocore/... ./pkg/makovault/... ./ui/...` (including `TestHub*` downloader, space guard, SHA-256 mismatch, cancel, and `model_dirs.conf`) | **PASS** |
| Node UI Unit Suite | `node --test scripts/*.test.cjs` (`28/28`, including `5/5` in `scripts/model-hub.test.cjs`) | **PASS** |
| Browser UI Verification | Isolated `v0.5.0` server (`http://127.0.0.1:17394`) inspected in live browser: `6` curated catalog cards, `2` storage volumes (`1` internal + `1` external `581 GiB` free), HuggingFace / `hf-mirror.com` toggle, custom download form (`5` inputs), Light & Dark themes, `0` console errors, `0` failed requests | **PASS** |
| Bundle & Code Signing | `bash scripts/build.sh` -> `/Applications/Mako.app` synced; `codesign --verify --deep --strict /Applications/Mako.app` clean | **PASS** |

---

## 4. Applicability Boundaries & Known Limitations

1. **Cold Prefill Ceiling vs. Mixed-Precision Backends**: Mako keeps full FP32 accumulation in its prefill MMA16/MMA32 kernels to preserve numerical accuracy without FP16 overflow. On completely uncached prompts (`0` prefix cache), Ollama remains `11–18%` faster on prompt evaluation, whereas Mako leads on token generation (`+16.6%` to `+51.5%`) and on repeated-prefix Agent loops via Hybrid Prefix Cache.
2. **Indirect Dispatch Crossover**: GPU indirect dispatch is beneficial at `B=512` (`+8.7%` vs. direct dispatch) but slightly negative (`-5.5%`) if a user manually overrides `MD_QWEN4_PREFILL_BATCH=256`. Keeping `B=512, hot_thresh=3, indirect=1` as the full-residency default avoids that crossover penalty.
3. **Curated Catalog Live Network Downloads**: Real internet downloads from HuggingFace / `hf-mirror.com` were not executed during automated verification to preserve disk space and avoid external network variance; HTTP `206` Range resume, `.part` cleanup, SHA-256 verification, and `model_dirs.conf` hot discovery were verified end-to-end against a local `httptest.Server`.
4. **Ad-Hoc Re-Signing Keychain Prompt**: Updating `/Applications/Mako.app` with an ad-hoc signature changes the `mako-service` CDHash, so macOS Keychain prompts once on first launch after upgrade until the user clicks "Always Allow".
