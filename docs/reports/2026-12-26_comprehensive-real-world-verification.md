# Comprehensive Real-World End-to-End Verification & Bugfix Report

- **Date**: 2026-12-26
- **Branch**: `feature/standalone-hub-tools-prefill`
- **Version**: `Mako v0.5.0`
- **Hardware**: Apple Mac mini (M4 Pro, 12 CPU / 16 GPU cores, 64 GB Unified Memory, ~273 GB/s DRAM bandwidth, macOS 26.3.1, Metal 4)
- **Storage Topology**: Internal APFS NVMe (`~48 GiB` free) + External USB 3.2 Gen 2 UASP SSD (`~581.4 GiB` free)

---

## 1. Defects Uncovered & Resolved During Real-World Testing

Running live network, filesystem, permission-boundary, and engine compatibility checks uncovered three production defects that unit and synthetic tests had not caught:

| ID | Component | Defect Found in Real Testing | Root Cause | Resolution & Verification |
| :---: | :--- | :--- | :--- | :--- |
| **F-1** | `pkg/makocore/downloader.go` (`CuratedHubCatalog`) | Curated catalog entry #6 (`Qwen3-30B-A3B-GGUF`) used `general.architecture = "qwen3moe"`, which `md_llm` / `md_serve` rejects at load time (`supported: qwen4exp, qwen3, qwen2, llama`). | Catalog metadata had not been cross-checked against live remote GGUF headers and `is_supported_arch()`. | Audited live GGUF v3 headers of all catalog candidates via HTTP `Range` (`0–8 MiB`) against both `huggingface.co` and `hf-mirror.com`. Replaced `qwen3moe` with verified `Qwen/Qwen3-32B-GGUF` (`qwen3`, `18.4 GiB`, `RecommendedExternal=true`) and added `Qwen/Qwen3-0.6B-GGUF` (`qwen3`, `Q8_0`, `610 MiB`). All `7/7` catalog entries return `HTTP 200` on both mirrors with `0` unsupported tensor types or `head_dim` mismatches. |
| **F-2** | `macos/Info.plist`, `engine/src/md_gguf.cpp` | When macOS TCC (`kTCCServiceSystemPolicyRemovableVolumes`) displays an unanswered removable-volume authorization dialog (or an external mount hangs), `GET /v1/models` blocked indefinitely inside `::open()`, causing `POST /api/native/bootstrap` to fail with `HTTP 502` and blocking discovery of internal-disk models. | `Info.plist` omitted `NSRemovableVolumesUsageDescription`, and `list_local_gguf_models()` performed synchronous `::open()` on `/Volumes/*` paths without a bounded readiness probe. | Added `NSRemovableVolumesUsageDescription` to `macos/Info.plist` and implemented `can_read_external_path_bounded()` in `engine/src/md_gguf.cpp` (coalesced single background probe per external mount root with `1,200 ms` initial / `200 ms` subsequent wait). Verified live under pending macOS TCC: `GET /v1/models` now returns `200 OK` in `1,693.6 ms` (1st call) and `694.6 ms` (2nd call) instead of deadlocking. |
| **F-3** | `pkg/makocore/native.go` (`fetchModels`) | `NativeManager.fetchModels` enforced a `5 s` timeout, which is too tight when an external USB enclosure wakes from link power-save during model discovery. | Hardcoded `5 * time.Second` context deadline on `/v1/models`. | Increased `fetchModels` timeout to `20 * time.Second`. |

---

## 2. Real-World Verification Matrix (Zero-Mock Execution)

### 2.1 Live Curated GGUF Header & Mirror Audit (`7/7` Models)

Fetched the first `8 MiB` of each GGUF via HTTP `Range` from live CDN endpoints and parsed GGUF v3 metadata + all 2D weight tensor descriptors against `md_llm.mm` constraints (`arch in {qwen3, qwen2, llama}`, `head_dim in {64, 128, 256}`, `2D types in {Q4_K, Q6_K, Q8_0, F16, BF16, F32}`, `K % 256 == 0` for K-quants, `K % 32 == 0` for `Q8_0`):

| Repository / File | Size | Arch | `emb` / `head_dim` | 2D Tensor Types | Official HF / `hf-mirror` | Engine Tensor Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-0.6B-GGUF` / `Qwen3-0.6B-Q8_0.gguf` | `0.64 GB` | `qwen3` | `1024` / `128` | `Q8_0` | `200` / `200` | **PASS (`0` bad)** |
| `Qwen/Qwen3-4B-GGUF` / `Qwen3-4B-Q4_K_M.gguf` | `2.50 GB` | `qwen3` | `2560` / `128` | `Q4_K, Q6_K` | `200` / `200` | **PASS (`0` bad)** |
| `Qwen/Qwen3-8B-GGUF` / `Qwen3-8B-Q4_K_M.gguf` | `5.03 GB` | `qwen3` | `4096` / `128` | `Q4_K, Q6_K` | `200` / `200` | **PASS (`0` bad)** |
| `Qwen/Qwen3-14B-GGUF` / `Qwen3-14B-Q4_K_M.gguf` | `9.00 GB` | `qwen3` | `5120` / `128` | `Q4_K, Q6_K` | `200` / `200` | **PASS (`0` bad)** |
| `Qwen/Qwen2.5-Coder-7B-Instruct-GGUF` / `qwen2.5-coder-7b-instruct-q4_k_m.gguf` | `4.68 GB` | `qwen2` | `3584` / `128` | `Q4_K, Q6_K` | `200` / `200` | **PASS (`0` bad)** |
| `bartowski/Llama-3.2-3B-Instruct-GGUF` / `Llama-3.2-3B-Instruct-Q4_K_M.gguf` | `2.02 GB` | `llama` | `3072` / `128` | `Q4_K, Q6_K` | `200` / `200` | **PASS (`0` bad)** |
| `Qwen/Qwen3-32B-GGUF` / `Qwen3-32B-Q4_K_M.gguf` | `19.76 GB` | `qwen3` | `5120` / `128` | `Q4_K, Q6_K` | `200` / `200` | **PASS (`0` bad)** |

### 2.2 Real Internet GGUF Download, Mid-Flight Pause/Resume & Dense Metal Engine (`md_llm`)

- **Real HTTPS Download & HTTP `206` Resume**:
  - Target: `unsloth/Qwen3-0.6B-GGUF` / `Qwen3-0.6B-Q4_K_M.gguf` (`396,705,472` bytes = `378.3 MiB`, `Q4_K` + `Q6_K`).
  - Paused mid-transfer via `POST /api/hub/cancel` (`delete_part=false`) at `17,383,424` bytes (`16.58 MiB`); verified `.part` file on disk.
  - Resumed via `POST /api/hub/download` (`HTTP 206 Partial Content` at `~5.8–6.1 MiB/s`), completing in `75.2 s` total.
  - Verified exact LFS SHA-256 (`ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`), `.part` cleanup, `model_dirs.conf` persistence, automatic `Store` route import (`native/local/mako/Qwen3-0.6B-Q4_K_M`), and zero-restart `md_serve` discovery (`GET /v1/models`).
- **Real Dense Metal Engine (`md_llm.mm`) Verification on Downloaded GGUF**:
  - **Weight Load & Swizzled `Q4_32` Repack**: Loaded in `187 ms` (`~0.5 GiB` GPU residency).
  - **Throughput & KV Prefix Cache Parity**: Decode throughput reached **`253.8 – 267.9 tok/s`**. Verified bit-exact output parity between fresh prefill (`cached_prefix_tokens = 0`) and cached KV prefix reuse (`cached_prefix_tokens = 48` and `82`).
  - **Thinking & Multi-Protocol Streaming**: Verified `<think>...</think>` separation into `reasoning_content`, OpenAI `/v1/chat/completions` streaming/non-streaming, Anthropic `/v1/messages` streaming (`stop_reason = "end_turn"`), and `POST /api/probe` (`ok = true`).
  - **Real Qwen3 JSON Native Tool Calling**: Verified ChatML/Qwen3 JSON `<tool_call>{"name":...,"arguments":...}</tool_call>` generation on Turn 1 (`finish_reason = "tool_calls"`, `get_cpu_temp`) and `<tool_response>` consumption on Turn 2 (`finish_reason = "stop"`).
- **Real DFlash2 Drafter GGUF (`md_dflash2_test`)**:
  - Loaded `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`482.4 MB` GPU) in `184.3 ms`; `1-inject + 7-draft` completed in `7.91 ms` with exact token parity across all `7` test cases.

### 2.3 Workbench Backend, CLI & MCP Stdio Verification

| Subsystem | Real Operations Verified | Result |
| :--- | :--- | :---: |
| `ChatStore` SQLite (`chats.db`) & `/api/chat` | `POST /api/chats` -> `POST /api/chat` (live Metal SSE) -> `GET /api/chats/<id>/messages` (2 rows persisted) -> `POST /api/chat` (`regenerate=true`, assistant reply replaced in-place keeping 2 rows) -> `PATCH` rename -> `DELETE` | **PASS** |
| Dashboard Telemetry (`/api/dashboard?days=7`) | Request count, token usage aggregation, daily buckets, and latency summaries populated after live Metal calls | **PASS** |
| `mako-service` CLI | `version` (`0.5.0`), `models`, `resolve` (returns `api_key: "mako-local"`, zero real key exposure), `connect --route ... --dir ...` (`.env.mako` & `mako.json` created with `0600` mode; repeat invocation refused to overwrite existing files) | **PASS** |
| `mako-service mcp` (JSON-RPC 2.0 Stdio) | `initialize` (`protocolVersion: "2024-11-05"`), `ping`, `tools/list`, `tools/call` (`list_models` & `resolve_model`), unknown method (`-32601`), malformed JSON (`-32700`) | **PASS** |

### 2.4 Concurrency, Cancellation & Security Boundary Matrix

| Test Case | Expected Behavior | Observed Result |
| :--- | :--- | :---: |
| 4-Way Mixed Concurrent Burst (`2×` OpenAI SSE + `1×` OpenAI JSON + `1×` Anthropic SSE) | All `4` complete cleanly (`HTTP 200`) with non-empty valid replies and zero race conditions | **PASS (`4/4 200`)** |
| Mid-Stream SSE Client Cancel + Immediate Next Request | Stream aborts cleanly after 4 chunks via `context.CancelFunc`; immediate subsequent request returns `HTTP 200` | **PASS** |
| Host Header Spoofing (`Host: evil.example:17341`) | Reject non-loopback `Host` header | **PASS (`HTTP 403`)** |
| Browser Cross-Site Request on `/v1/models` (`Sec-Fetch-Site: cross-site`) | Block browser CSRF against local agent endpoints | **PASS (`HTTP 403`)** |
| Untrusted `Origin` on `/api/state` (`Origin: https://evil.example`) | Block cross-origin management API access even with valid Bearer token | **PASS (`HTTP 403`)** |
| Invalid Bearer Token on `/api/state` | Reject unauthorized management API calls | **PASS (`HTTP 401`)** |
| Self-Loop Upstream Account (`base_url` pointing to Mako's own port) | Reject recursive proxy loop configuration | **PASS (`HTTP 400`)** |
| Model Hub SSRF & Path Traversal (`http://` external, URL credentials, `../escape.gguf`, `.sh` extension, `/Volumes` root) | Reject all `5` invalid download requests | **PASS (`5/5 HTTP 400`)** |
| Model Hub SHA-256 Tamper Detection | Job transitions to `state = "error"` on hash mismatch and refuses to publish final `.gguf` | **PASS** |

### 2.5 Live Google Chrome CDP 6-View Full-App Walkthrough (Connected to Real Metal Engine)

Executed in headless Google Chrome (`1440×940 @ 2x`) against a live `makocore.Server` + `ChatStore` + `md_serve` stack with `mako/Qwen3-0.6B-Q4_K_M` bootstrapped:

- **View 1 (`总览` Overview)**: Loaded `Mako v0.5.0`, metric cards, 7-day usage trend SVG, token composition donut, and performance summary (`PASS`).
- **View 2 (`模型库` + `Model Hub` Dialog)**: Verified imported native route row, opened `.hub-dialog`, confirmed `7` curated GGUF cards, internal + external SSD (`581.4 GiB` free) volume options, and mirror selector (`PASS`).
- **View 3 (`厂商连接` Providers)**: Verified `Mako Native / 本机 Metal 4` card and memory autopilot selector (`自动 (推荐)` / `全驻留` / `自定义上限`) (`PASS`).
- **View 4 (`对话` Live Metal Streaming Chat + Regenerate + Theme Switch)**:
  - Sent real math prompt in Dark theme -> streamed thinking block (`已思考 0.9s`), answer, residency badge (`本机驻留 0.5 GiB`), and speed pill (`226.2 tok/s · 首字 86 ms`).
  - Clicked `重新生成` (Regenerate) and switched to Light theme -> completed second real Metal stream (`242.9 tok/s · 首字 13 ms · 前缀复用 25`) (`PASS`).
- **View 5 (`请求记录` Activity)**: Verified `2` recorded `/api/chat` `成功 200` rows (`100%` success rate) (`PASS`).
- **View 6 (`接入 Agent` Integrate)**: Verified `6` copyable `.env` / `curl` / CLI / `mcpServers` configuration snippets (`PASS`).
- **Browser Health**: **`0` console errors, `0` uncaught page exceptions, `0` HTTP `4xx/5xx` responses**.

---

## 3. Automated Regression Suites

- **Go Race Suite**: `go test -race -count=1 ./pkg/makocore/... ./pkg/makovault/... ./ui/...` — **PASS** (`makocore` `7.49s`, `makovault` `1.89s`, `ui` `2.47s`).
- **C++ Engine Suites**: `md_dflash2_test` (**PASS**), `md_serve_test` (`13/13` **PASS**).
- **Node Frontend Suite**: `node --test scripts/*.test.cjs` (`28/28` **PASS**).

---

## 4. Current Boundary Note

- Following an IDE host restart during this test session, macOS TCC displayed a standard user-consent prompt (`"access files on a removable volume"`) for terminal subprocesses accessing the external USB mount. Per security guidelines, the OS permission prompt was not bypassed; instead, `F-2` (`can_read_external_path_bounded` + `NSRemovableVolumesUsageDescription`) was implemented and verified so pending TCC approval never blocks Mako's engine or internal models. Full external-SSD `33.6 GiB` MoE pre-warm, cold-prefill ablation (`P0..P5`), `512–5,429` long-context benchmarks vs. Ollama, and OpenAI/Anthropic `qwen4:35b-a3b-q4_K_M` tool-calling benchmarks remain verified in `docs/reports/2026-12-25_external-drive-sequential-prewarm.md` and `docs/reports/2026-12-25_standalone-hub-toolcall-prefill.md`; clicking "Allow" on the macOS prompt immediately restores external-volume model visibility for terminal test runners as well.
