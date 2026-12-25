# External-Drive Cold-Start Sequential UBC Pre-Warm & Cancellable Loading

Date: 2026-12-25  
Target Hardware: Apple Silicon M4 Pro (64 GB Unified Memory, macOS 26.3.1, Metal 4)  
Test Model & Media: `qwen4:35b-a3b-q4_K_M` (`33.60 GiB` GGUF: `20.55 GiB` GPU weights + `13.11 GiB` external CPU PLE) stored on an external USB 3.2 Gen 2 (`10 Gbps` UASP) SSD.

---

## 1. Root Cause & System Design

When loading a cold `33.60 GiB` GGUF from an external USB SSD (`mincore()` residency = `0.00 MiB`), three bottlenecks degraded cold-start latency and usability:

1. **Unordered Cold `mmap` Repacking (`dispatch_apply`)**: `Qwen4Engine::load()` and `NativeLlmEngine::load()` repacked dense `Q4_K` matrices across 12 GCD worker threads directly over cold `mmap`, interleaving small row-strided reads (`~186.8 MiB/s` measured on `64 MiB` cold slices vs `705.7 MiB/s` after `4 MiB` sequential `pread`).
2. **Opaque Cold `newBufferWithBytesNoCopy:` Binding**: Binding `~19+ GiB` of uncached `mmap` weight tensors synchronously wired cold pages through XNU without byte-level progress reporting or cancellation support, while `md_serve`'s background `start_warmer` started *after* `load()` returned and paused on `status.busy == true`.
3. **Zero Load-Time Telemetry or Cancellation**: Clients could not abort a cold external-drive load mid-flight, and neither SSE `x_mako_stage` nor `/v1/engine/status` exposed external-volume status, byte progress, or measured read throughput.

### Implementation Summary
- **Reusable Multi-Stream Sequential UBC Pre-Warmer** (`engine/include/md_gguf.h`, `engine/src/md_gguf.cpp`):
  - Added `is_external_volume_path()` (`statfs` `/Volumes/` and `!MNT_LOCAL` detection) and `prewarm_file_ranges_to_ubc()`.
  - Coalesces target tensor ranges (excluding the `13.11 GiB` CPU PLE tensor, unused `blk.40` MTP when disabled, and trunk routed experts in Dynamic Flash-MoE mode) into page-aligned `4 MiB` chunks.
  - Runs an `O(1)` `mincore()` pre-scan (`< 5 ms` for `20.5 GiB`) to skip already-resident chunks with **0 disk I/O** while refreshing XNU active bits.
  - Streams only non-resident `4 MiB` chunks in ascending offset order via `F_RDAHEAD=1` `pread()` across `N` workers (`default = 4`, overridable via `MAKO_PREWARM_THREADS`, disableable via `MAKO_PREWARM_WEIGHTS=0`), soft-populating process PTEs in parallel right after each `pread`, checking `cancel_flag` every chunk, and stopping early if `kern.memorystatus_vm_pressure_level >= 2`.
- **Engine, Server & Control-Plane Wiring** (`engine/src/md_qwen4.mm`, `engine/src/md_llm.mm`, `engine/src/md_serve.mm`, `pkg/makocore/native.go`):
  - Runs `prewarm_file_ranges_to_ubc()` prior to global/layer `dispatch_apply` repacking and `newBufferWithBytesNoCopy:` binding.
  - Propagates `cancel_flag` and live progress (`external_volume`, `loading_model`, `warm_done_bytes`, `warm_total_bytes`, `warm_bps`) to `GET /v1/engine/status`, `GET /v1/models`, and `350 ms` SSE `x_mako_stage` loading heartbeats.
- **Workbench UI** (`ui/app/chat.js`, `ui/app/native.js`, `ui/app/native.css`, `ui/app/app.js`):
  - Chat waiting indicator displays live external/internal pre-warm progress (`GiB / GiB`, `%`, `MiB/s`) and surfaces a slow-USB advisory when external read speed remains `< 150 MiB/s` after `3 s`.
  - Sidebar residency card renders a live `<progress>` card during pre-warm and marks loaded external-volume models (`· 外置卷`) with safe-release guidance.

---

## 2. Single-Variable Ablation (Real External USB 3.2 Gen 2 SSD)

### Protocol
- **Deterministic cold reset**: Before every cold trial (`A`, `B`, `C`, `E`, `F`), local Ollama had `0` loaded models, `md_serve` was stopped, `msync(addr, file_size, MS_INVALIDATE)` was executed, and `mincore()` verified **`0.00 MiB`** resident pages.
- **Controlled prompt & decoding**: Identical `95`-token technical prompt, `temperature = 0.0`, `seed = 42`, `enable_thinking = false`, `max_tokens = 160` (full `160`-token generation, zero truncation bias).
- **Single variable varied**: Only `MAKO_PREWARM_WEIGHTS` (`0` vs `1`) and `MAKO_PREWARM_THREADS` (`1` vs `4`) changed between `A`, `B`, and `C`.

### Results (`FULL` Residency `20.55 GiB` GPU Weights, `N = 3` Cold Trials per Config)

| Configuration | `N` | Cold 1st-Token Wall (`ms`) | Est. Load Time (`ms`) | Engine TTFT (`ms`) | Turn-1 Decode (`tok/s`) | Pre-Warm Speed (`MiB/s`) | 160-tok Output SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|
| **A. Baseline (`MAKO_PREWARM_WEIGHTS=0`)** | 3 | `35,364.7 ± 591.8` | `34,898.4 ± 590.8` | `466.3 ± 3.5` | `48.3 ± 1.0` | `0.0` (opaque fault) | `ffe7ef5a35e11899` |
| **B. Sequential `QD=1` (`THREADS=1`)** | 3 | `27,111.8 ± 102.8` (`-23.3%`) | `26,667.9 ± 105.2` | `443.9 ± 10.7` | `49.3 ± 0.1` | `829.8 ± 3.8` (`~870 MB/s`) | `ffe7ef5a35e11899` |
| **C. Multi-Stream `QD=4` (`THREADS=4`, Default)** | 3 | **`26,818.3 ± 157.3` (`-24.2%`)** | **`26,381.3 ± 160.8`** | **`437.0 ± 3.5`** | **`49.4 ± 0.1`** | **`837.9 ± 5.6` (`~879 MB/s`)** | `ffe7ef5a35e11899` |
| **D. Warm UBC Reload (`20.49 GiB` resident)** | 1 | `2,308.2` (`1,853.2` load + `455.0`) | **`1,853.2`** (`0 B` read) | `441.8` (Turn-2: `338.7`) | `49.4` (Turn-2: **`52.3`**) | `0.0` (`mincore` skip) | `ffe7ef5a35e11899` |

### Additional Real-Hardware Checks
- **Bit-exact 160-token parity**: `A == B == C == D (Turn-1) == ffe7ef5a35e11899` across all `160` generated tokens (`0` divergence).
- **Dynamic Flash-MoE (`12 GiB` budget, cold `0.00 MiB` UBC)**: Dense `2.31 GiB` ranges pre-warmed at **`875.4 MiB/s` (`~918 MB/s`)** in `3,652.4 ms` (`10` monotonic `x_mako_stage` loading heartbeats); cold Turn-1 (`128` tok) incurred expected cold L3 routed-expert traps (`15,134.3 ms` TTFT, `12.0 tok/s`) prior to L2 internal NVMe warmup.
- **Mid-prewarm instant cancellation**: Starting from `0.00 MiB` UBC on external USB, aborting the HTTP stream after `4` loading heartbeats (`1,131 ms`, `212 MiB / 20.48 GiB`, `831 MiB/s`, `external_volume = true`) terminated pre-warm and cleared `busy = false` and `loading_model = ""` in **`65.77 ms`**.

---

## 3. Unit Tests vs. Real-Hardware Verification Separation

### Local Unit / Mock Tests (Zero External Network or Real 35B Weights)
- `md_llm_test`: `UBC Prewarm Unit Test: PASS` (`msync(MS_INVALIDATE)` -> `16 MiB` cold `pread` -> `100%` `mincore` residency -> `0 B` warm second pass -> `cancel_flag` abort + `is_external_volume_path`).
- `md_expert_test`, `md_dflash2_test`, `md_serve_test` (`10/10` pass, including `external_volume` / `loading_model` / `warm_*` status serialization).
- `go test ./...` (`pkg/makocore`, `pkg/makovault`, `ui`): all pass including `TestNativeExternalVolumeAndWarmStatusDecode`.
- `node --test scripts/*.test.cjs`: `23/23` pass including external-drive pre-warm progress, slow-USB hint, and residency card tests.

### Real-Model Gateway Verification (Installed `/Applications/Mako.app` Binaries)
- Verified installed `/Applications/Mako.app/Contents/MacOS/md_serve` and `mako-service` SHA-256 match `build/Mako.app`, and `codesign --verify --deep --strict /Applications/Mako.app` passes.
- Verified real external-USB `qwen4:35b-a3b-q4_K_M` forwarding through `makocore.Server` driving the installed `/Applications/Mako.app/Contents/MacOS/md_serve` binary:
  - **Auth & Origin isolation**: unauthenticated `/api/state` -> `401`, cross-origin `Origin` -> `403`.
  - **Error handling**: malformed JSON -> `400`, unknown model route -> `400`.
  - **External-volume metadata**: `GET /api/native/status` model entry reports `external_volume = true`.
  - **Cold mid-prewarm cancellation**: `4` SSE `x_mako_stage` loading heartbeats (`218 MiB / 20.48 GiB`, `847 MiB/s`, `external_volume = true`), client disconnect aborted pre-warm and cleared `busy = false` / `loading_model = ""` in **`61.99 ms`**.
  - **Cold OpenAI stream**: HTTP `200`, `73` monotonic loading heartbeats, `total = 28.13 s`, `engine TTFT = 280.0 ms`, `decode = 53.8 tok/s`.
  - **Concurrent duplicate streams (`2×`)**: both HTTP `200`, `32/32` deltas, `TTFT = 215–217 ms`, `47.8–48.4 tok/s`.
  - **Anthropic `/v1/messages` bridge**: HTTP `200` with `message_start`, `content_block_delta`, and `message_stop`.
  - **Restart persistence & cleanup**: `5` Activity events persisted across `OpenActivity` reopen; `POST /api/native/unload` cleared `loaded_model = ""`.

---

## 4. Negative Findings, Applicability Boundaries & Limitations

1. **Modest `QD=4` vs `QD=1` Delta on Single-Bridge USB 3.2 Gen 2**: On this external USB 3.2 Gen 2 enclosure, `QD=4` outperformed `QD=1` by only `+1.0%` (`837.9` vs `829.8 MiB/s`, `-0.29 s`). Single-controller `10 Gbps` USB UASP bridges already saturate near `~870–920 MB/s` at `QD=1`. Most of the `-24.2%` (`-8.55 s`) reduction and `3.8×` tighter variance comes from replacing unordered 12-thread `dispatch_apply` faults and opaque `NoCopy` wiring with aligned `4 MiB` sequential UBC pre-reads.
2. **Physical Media Boundary**: Sequential pre-warm cannot exceed the external bus's physical sequential bandwidth. Reading `20.48 GiB` cold still takes `~26 s` on USB 3.2 Gen 2 (`~880 MB/s`), `< 8 s` on Thunderbolt NVMe (`~2.8–3.2 GB/s`), and `4–8 minutes` on low-end `50–80 MB/s` USB 2.0 flash drives (for which the UI surfaces a slow-USB advisory).
3. **Cold Dynamic-Mode L3 Expert Traps**: In `12 GiB` Dynamic Flash-MoE mode, pre-warming covers the `2.31 GiB` resident dense tensors (`3.65 s`), not the `18+ GiB` routed experts; first-turn cold performance still depends on L3 misses until the internal NVMe L2 hot-expert mirror warms up.
4. **macOS Ad-Hoc Re-Signing Keychain Prompt**: Replacing `/Applications/Mako.app` with an ad-hoc signed rebuild changes the `mako-service` CDHash, prompting macOS Keychain once (`Always Allow`) before accessing previously stored vault secrets.
