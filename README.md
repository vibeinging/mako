# Mako

**Run large MoE models faster on memory-constrained Macs — saving `13.11 GiB` of GPU memory and outperforming local Ollama by `17%` in sustained 35B decoding, with lossless external-SSD paging and profile-driven adaptive expert pruning — while routing local and cloud models into Claude Code and Codex through a Keychain-isolated gateway.**

**English** · [简体中文](README.zh-CN.md) · `macOS 13+ Apple Silicon` · [**Metal 4 Engine**](#1-native-metal-4-engine) · [**Agent Gateway**](#2-local-agent-gateway) · [**MIT License**](LICENSE) · [**Release v0.7.0**](https://github.com/vibeinging/mako/releases/tag/v0.7.0)

- **Lower Memory, Faster MoE Decode & Batched Prefill**: Offloads `13.11 GiB` PLE of `Qwen4-35B` to CPU (`0 GiB` GPU) with auto-scaled `32k` lossless FP16 context (`940.2 MiB` `State+KV` on `>= 24 GiB` Macs, lazy `DFlash2`); fused `M=2 MTP` averages **`55.0 tok/s`** decode (`+17.0%` over local Ollama). Standard LLMs & general MoE (`llama` / `qwen2` / `qwen3` / `qwen3moe` / `qwen2moe`) now use `32×32` `mma32` batched prefill (`B=64`, **`6.49×`** faster on Dense `Qwen3-0.6B`, **`2.71×`** faster on `Qwen3-MoE-2.4B` with zero decode regression).
- **Native Metal `/v1/embeddings` & MoE Autopilot**: Zero-copy native Metal `bert` (`bge-m3:latest`, **`0.999984–0.999994`** cosine parity vs Ollama across 8 benchmarks up to `1,550` tokens, **`2,094 tok/s`** warm throughput, `float`/`base64`/`dimensions`) and LLM embeddings via `POST /v1/embeddings`; plus 3-tier lossless Flash-MoE paging (`33.7–38.8 tok/s` on `Qwen4-35B` in `16 GiB` RAM, now generalized up to 64-layer `qwen3moe`/`qwen2moe`) and zero-text REAP pruning.
- **Keychain-Isolated Agent Gateway & 1-Click Onboarding**: Encrypts API keys in macOS Keychain (AES-GCM), bridges Anthropic `/v1/messages` ↔ OpenAI / local Metal on `127.0.0.1:17321`, parses native OpenAI + Anthropic `tool_use`, and provides 4-tab 1-click onboarding (`Claude Code`, `Codex CLI`, `Cursor / Cline`, and `.env.mako` / MCP project setup).
- **Native Residency, Live Model Hub Search & Self-Updater**: Single `~18 MB` SwiftUI + AppKit app (no Electron, Python, `llama.cpp`, or `MLX`) with `SMAppService` Launch at Login, close-to-Menu-Bar background residency, live online GGUF search & multi-segment resumable HTTP `Range` downloader across **ModelScope (`modelscope.cn`)**, **`hf-mirror.com`**, and **HuggingFace** (with RAM-fit badges & LFS SHA-256), and a zero-telemetry in-app updater (SHA-256 + Ed25519 + atomic swap).

---

## Preview

> Rendered with synthetic local demo data (no real keys or user conversations): built-in streaming chat (`<think>` folding, unified-memory status, speed telemetry) and Light/Dark usage overview.

![Mako Native Metal 4 Chat Workbench](docs/assets/chat-native.png)

<details>
<summary>Overview Dashboard (Light / Dark theme follows macOS)</summary>

| Light | Dark |
| :---: | :---: |
| ![Overview Light](docs/assets/overview-light.png) | ![Overview Dark](docs/assets/overview-dark.png) |

</details>

---

## Architecture & Capabilities

![Mako Architecture](docs/assets/architecture.svg)

### 1. Native Metal 4 Engine

Standalone C++20 / Objective-C++ / Metal 4 runtime in [`engine/`](engine/) (`md_serve`), currently supporting **`qwen4exp`** (`Qwen4-35B-A3B` hybrid Gated DeltaNet + Full Attention + 256-Expert MoE + PLE), standard **`llama` / `qwen2` / `qwen3`**, general GGUF MoE **`qwen3moe` / `qwen2moe`** (batched `mma32` prefill & up to 64-layer dynamic Flash-MoE), and **`bert`** embeddings (`bge-m3:latest` via SentencePiece Unigram + Metal Post-LN Transformer):

1. **Adaptive Lossless Speculative Decoding & Lazy Drafter**: Greedy decoding (`temp=0`) defaults to fused `blk.40 MTP (M=2)` (~12 unique experts/step) with only a 2-slot state ring (`329.7 MiB` `State+KV`, `0 MiB` resident `DFlash2` weights); random sampling (`temp>0`) hot-attaches 5-layer block-diffusion `DFlash2 (M=8)` + 8-slot ring + `4-Gram` on demand with Leviathan-Chen rejection sampling.
2. **CPU-Mapped `13.11 GiB` PLE (`PleAccelerator`)**: Keeps per-layer embeddings at `0.00 GiB` GPU memory via a `192 MiB` 4-way set-associative line cache, sorted 8-thread `F_NOCACHE` `pread`, and double-buffered prefetch.
3. **MoE Autopilot (3-Tier Exclusive Paging & REAP Pruning)**:
   - **Flash-MoE Paging**: Coordinates `L1` unified-memory 2Q slots, `L2` persistent exclusive internal-NVMe `.l2cache` (single `preadv`, `250 ms` idle-gated writes avoiding APFS vnode contention, and crash-safe Clock slot recycling at cap), and `L3` external SSD via First-Miss Trap-and-Resume (100% SHA-256 bit-exact).
   - **Zero-Text REAP Pruning (`md_prune` / `mako prune`)**: Tracks only committed-token expert hit counts and output-norm saliency in `.eprof` (no prompts, replies, or token IDs), then runs two-pass streaming export (`<50 MiB` peak RAM) with `--external-ple` and `--anchor-weight`.
4. **Full-FP32 `B=512` Prefill, `32k` Context & 4-Slot LRU Hybrid Prefix Cache**: Combines 2D stride-padded MMA (`64×32` / `32×32`), 256-thread parallel Top-8 histogram routing + GPU indirect-dispatch cold/hot `mma16` MoE (`B=512` full residency; `B=128` dynamic Flash-MoE via `kMaxTrapMissingIds=256`), 4-row register-resident Gated DeltaNet recurrence, and single-pass causal GQA / `B=32` QSA sub-batching; auto-scales lossless FP16 KV up to `32,768` tokens (`>= 24 GiB` Macs), caches up to 4 concurrent session checkpoints (GDN + PLE + KV + QSA), supports OpenAI/Anthropic native Tool Calling, and cancels at layer boundaries in `<5 ms`.
5. **Zero-Copy Local GGUF Loading & Standalone Model Hub**: Auto-discovers `~/.ollama/models` (`OLLAMA_MODELS`), `~/.lmstudio/models`, Finder-dropped `.gguf` files, and Mako's built-in resumable Model Hub downloads (supporting **ModelScope `modelscope.cn`**, **`hf-mirror.com`**, and **HuggingFace**) via `MAP_SHARED` with multi-stream sequential UBC pre-warm (`-24.2%` external-SSD cold load), `MTLBinaryArchive`, and `MTLResidencySet`.

### 2. Local Agent Gateway

- **Single Loopback Entry (`127.0.0.1:17321`)**: Point all agents to one local endpoint with placeholder key `mako-local` and stable aliases (`native/local/qwen4:35b-a3b-q4_K_M`, `bailian/project-1/deepseek`).
- **macOS Keychain AES-GCM Vault**: Login Keychain master key (`dev.mako.vault.v1`) with per-key random-nonce AES-GCM (`0600`); real keys are injected only in flight and never stored in agent repos.
- **Anthropic ↔ OpenAI Streaming Bridge**: Serves `/v1/messages`, `/v1/messages/count_tokens`, `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, and `/v1/models`, transparently bridging Claude Code to OpenAI-compatible and local Metal routes (`thinking_delta`, `text_delta`, `tool_use`).
- **31 Provider Presets & Menu-Bar Workbench**: Presets for OpenAI, Anthropic, Gemini, DeepSeek, Bailian, GLM, OpenRouter, Ollama, LM Studio, and `Mako Native`, plus a native AppKit/WKWebView UI with 90-day CNY/USD cost tracking, SQLite multimodal chat, and one-click VRAM release.

---

## Benchmarks & Limitations

> End-to-end measurements on real 35B weights (kept strictly separate from synthetic unit tests). Hardware: **Apple Mac mini (M4 Pro, 12C CPU / 16C GPU, 64 GB Unified Memory, ~273 GB/s, macOS 26.3.1, Metal 4)** vs local **`Ollama v0.40.22`** (unloaded via `keep_alive: 0` before Mako runs; daemon-to-daemon `N=3` counterbalanced alternating trials). Full ablations: [`prefill-lazy-drafter-l2-eviction.md`](docs/reports/2026-12-25_prefill-lazy-drafter-l2-eviction.md), [`long-horizon-benchmark-study.md`](docs/reports/2026-12-24_long-horizon-benchmark-study.md), [`flash-moe-exclusive-l2-nvme.md`](docs/reports/2026-12-24_flash-moe-exclusive-l2-nvme.md), [`moe-rigorous-ablation-study.md`](docs/reports/2026-12-24_moe-rigorous-ablation-study.md).

### `Qwen4-35B-A3B-Q4_K_M` (`33.60 GiB`) — Long-Horizon Decode & Prefill vs Ollama

| Workload (`temp=0`, `think=off`) | Output Length | Local Ollama `v0.40.22` | Mako `M=1` | Mako Fused `M=2` MTP (Default) | vs Ollama |
| --- | ---: | ---: | ---: | ---: | ---: |
| Math Proofs (`D1`) | `1,024 tok` × `N=3` | `50.9 ± 2.0 tok/s` | `45.8 tok/s` | **`56.7 ± 1.9 tok/s`** (`acc=1.93`) | **`+11.4%`** |
| C++20 Lock-Free Code (`D2`) | `1,024 tok` × `N=3` | `44.2 ± 2.0 tok/s` | `46.9 tok/s` | **`53.1 ± 1.7 tok/s`** (`acc=1.83`) | **`+20.1%`** |
| Go Streaming Gateway (`D3`) | `1,024 tok` × `N=3` | `50.2 ± 2.6 tok/s` | `46.4 tok/s` | **`56.7 ± 1.6 tok/s`** (`acc=1.94`) | **`+12.9%`** |
| Python Graph & Tests (`D4`) | `1,024 tok` × `N=3` | `47.2 ± 2.5 tok/s` | `46.3 tok/s` | **`55.3 ± 1.6 tok/s`** (`acc=1.90`) | **`+17.2%`** |
| PostgreSQL & JSON (`D5`) | `1,024 tok` × `N=3` | `46.0 ± 2.1 tok/s` | `45.8 tok/s` | **`55.7 ± 1.2 tok/s`** (`acc=1.92`) | **`+21.0%`** |
| Systems Architecture Essay (`D6`) | `1,024 tok` × `N=3` | `43.2 ± 1.8 tok/s` | `44.2 tok/s` | **`52.2 ± 1.5 tok/s`** (`acc=1.79`) | **`+20.8%`** |
| **6-Domain Macro Average** | `18,432 tok` / engine | **`47.0 tok/s`** | **`45.9 tok/s`** | **`55.0 tok/s`** | **`+17.0%`** |
| Extended Code (`D2`) / Essay (`D6`) | `2,048 tok` | `44.8` / `41.5 tok/s` | `44.4` / `42.7` | **`52.5` / `49.9 tok/s`** | **`+17.1%` / `+20.1%`** |
| Sampling (`temp=0.7`, `DFlash2`) | `96 tok` | — | — | `40.4 tok/s` (Leviathan-Chen) | — |
| Cold `B=256` Prefill (`192` / `1,338` / `6,849` tok) | `N=3` | `376.9` / `474.3` / `397.4 tok/s` | `100.9–103.8` (`B=8`) | **`350.4` / `361.2` / `344.9 tok/s`** | `93.0%` / `76.2%` / `86.8%` |
| Warm Reload & Default `State+KV` (`temp=0`) | — | — | `887.6 MiB` (old) | Load `440–684 ms` · **`329.7 MiB`** (`-62.9%`) | Lazy `DFlash2` |

> Mixed-precision `Qwen4-35B-A3B-Uncensored` (`35.93 GiB`, `Q8_0`/`Q5_K`/`Q4_K`/`BF16`): `22.80 GiB` GPU weights, `0.00 GiB` GPU PLE, `54.4 tok/s` CLI (`46.1–50.0 tok/s` UI).

### Constrained Memory & External SSD: Flash-MoE Exclusive L2 & REAP Pruning (`Qwen4-35B-A3B-Q4_K_M`)

| Configuration (USB 3.2 Gen2 SSD) | Eval Scale | GPU Weight Pool | Decode Throughput | Exactness / Quality |
| --- | ---: | ---: | ---: | --- |
| `16 GiB` Budget · External SSD (`L3-Only`) | `512 tok` × `N=3` | `12.51 GiB` | `24.8 ± 0.2 tok/s` (TTFT `8,035 ms`) | `100%` SHA-256 bit-exact |
| **`16 GiB` Budget · Exclusive NVMe L2 (`8 GiB`)** | `512 tok` × `N=3` | `12.51 GiB` | **`33.7 ± 0.4 tok/s`** (`+35.9%`, TTFT `-42.5%`; `38.8` sat.) | **`100%` SHA-256 bit-exact** |
| `12 GiB` Budget · Exclusive NVMe L2 (`8 GiB`) | `512 tok` × `N=3` | `8.51 GiB` | `17.9 ± 1.2 tok/s` (`+12.6%`, ext. read `-50.6%`) | `100%` SHA-256 bit-exact |
| `REAP 62.5%` Pruned (`--external-ple`, `α=0.15`) | `3,871 tok` holdout | `13.18 GiB` (`-35.9%`) | `~52 tok/s` (fully resident) | Lossy (`KL=0.18` in-domain, `0.25` OOD) |

### Known Limitations

- **Full-FP32 Cold Prefill & Lazy Attach Trade-offs**: `B=256` full-FP32 prefill reaches `344.9–361.2 tok/s` (`86.8%–93.0%` of Ollama at `192` / `6.8k` tokens; `76.2%` at `1.3k` tokens where Ollama uses `n_ubatch=512` FP16 activation GEMMs). At `6.8k` tokens (`>2,048` QSA threshold), `B=256` may show a single-point ULP tie-flip vs `B=8/128` (pin `MD_QWEN4_PREFILL_BATCH=128` for strict bit-reproducibility). Dynamic Flash-MoE caps prefill at `B=8` to protect L1 2Q working sets, and the first `temp=0 → temp>0` transition in a session pays a one-time `~195 ms` lazy `DFlash2` load + tap-KV resync.
- **Speculative Routing & Fast-Math Boundary**: Wide `M=5..7 DFlash2` suffers 30–42 unique expert fan-out in 256-expert MoE (`44.0–51.9 tok/s`), so greedy defaults to fused `M=2 MTP` while `DFlash2` serves `temp>0`. Under `MTLMathModeFast`, `M=2` matches `M=1` bit-for-bit for the first `230–1,621` tokens before rare FP32 FMA tie-flips on near-equal logits.
- **`12 GiB` L2 Working-Set Ceiling**: Although `.l2cache` recycles cold slots via crash-safe Clock eviction across domain shifts within its `MAKO_L2_MAX_GIB` cap, `512`-token generation under `12 GiB` exceeds the `8 GiB` L2 working set (`17.9 tok/s`); use `16 GiB` budget or REAP pruning for heavy long-horizon workloads.
- **Lossy Pruning & Scope**: Static REAP pruning increases out-of-domain KL divergence (keep the full model alongside slim variants). Dynamic Flash-MoE excels on high-sparsity MoE (`64–256` experts, `<10%` active) but thrashes on low-sparsity `4-expert / top-2` models when pool slots fall below `top_k`/layer (keep `auto`/`full` when RAM fits). Multi-segment HTTP `Range` downloads saturate link bandwidth on single-WAN-capped networks without exceeding link capacity. Full `v0.7.0` real-weight ablations: [`v0.7-llm-prefill-embeddings-hub-search.md`](docs/reports/2026-12-27_v0.7-llm-prefill-embeddings-hub-search.md).

---

## Quick Start

Requires **macOS 13+ on Apple Silicon** (building from source also requires Xcode CLT and Go 1.25+, `CGO_ENABLED=1`).

### Install

```bash
# Option A: Prebuilt release (v0.7.0 from https://github.com/vibeinging/mako/releases/tag/v0.7.0)
shasum -a 256 -c Mako-0.7.0-macos-arm64.zip.sha256
unzip -q Mako-0.7.0-macos-arm64.zip -d /Applications/
xattr -dr com.apple.quarantine /Applications/Mako.app   # Ad-hoc signed open-source build
open /Applications/Mako.app

# Option B: Build from source (use ./scripts/build-next.sh --install for an isolated side-by-side Mako Next)
git clone https://github.com/vibeinging/mako.git && cd mako
./scripts/build.sh && cp -R build/Mako.app /Applications/ && open /Applications/Mako.app
```

Open Mako and click **Sync Local Models** to index existing Ollama / LM Studio GGUF weights via `MAP_SHARED`, or add cloud keys under **Providers**. Greedy decoding uses built-in `blk.40 MTP (M=2)` out of the box; optionally drop `*DFlash2*.gguf` into `~/Library/Caches/Mako/drafters/` (`MAKO_DFLASH2_PATH`) for `temp>0` `M=8` sampling acceleration. For external SSDs, use USB 3.2 Gen2 (10 Gbps) or Thunderbolt.

### Connect Coding Agents & CLI

```bash
# Claude Code (Anthropic /v1/messages; omit /v1 — auto-bridges OpenAI & local Metal routes)
ANTHROPIC_BASE_URL=http://127.0.0.1:17321 ANTHROPIC_API_KEY=mako-local \
  claude --model native/local/qwen4:35b-a3b-q4_K_M

# OpenAI-compatible SDKs / Codex / Cursor
export OPENAI_BASE_URL=http://127.0.0.1:17321/v1 OPENAI_API_KEY=mako-local

# CLI symlink (query, resolve, connect, and prune)
mkdir -p ~/.local/bin && ln -sf /Applications/Mako.app/Contents/MacOS/mako-service ~/.local/bin/mako
mako models
mako resolve bailian project-1 deepseek
mako connect --route bailian/project-1/deepseek --dir /path/to/your-agent
mako prune --model qwen4:35b-a3b-q4_K_M --keep-ratio 0.625   # shares source PLE by default; add --standalone for self-contained file
```

<details>
<summary>MCP Server (stdio) & Codex Skill Setup</summary>

Add read-only MCP tools (`list_models`, `resolve_model` — no raw keys or write access):

```json
{
  "mcpServers": {
    "mako": {
      "command": "/Applications/Mako.app/Contents/MacOS/mako-service",
      "args": ["mcp"]
    }
  }
}
```

Or link the built-in agent skill [`skills/mako/SKILL.md`](skills/mako/SKILL.md): `ln -s "$(pwd)/skills/mako" ~/.codex/skills/mako`.

</details>

### Standalone Metal 4 Engine CLI

```bash
./engine/build.sh
./build/engine/md_qwen4_run qwen4:35b-a3b-q4_K_M "Prove there are infinitely many primes." --max-tokens 256 --temp 0
./build/engine/md_qwen4_run qwen4:35b-a3b-q4_K_M "Write a cancellable SSE proxy in Go." --memory-mode budget --memory-budget-gib 16 --max-tokens 256 --temp 0
./build/engine/md_prune --model qwen4:35b-a3b-q4_K_M --keep-ratio 0.625 --external-ple
./build/engine/md_run qwen3:8b "Explain Apple Silicon Unified Memory." --max-tokens 256
./build/engine/md_serve --port 17322   # also built: md_inspect, md_bench
```

---

## Local Storage & Security

Data lives under `~/Library/Application Support/Mako/` (`0700`; sensitive files `0600`):

| Location | Contents & Boundary |
| --- | --- |
| Keychain `dev.mako.vault.v1` | Random AES-256 master key; never written to source or disk |
| `config.json` (`0600`) | Providers, model aliases, and per-key AES-GCM encrypted API keys |
| `activity.jsonl` / `statistics.json` / `pricing.json` | 1,000-entry request metadata, 90-day usage aggregates, and unit prices; **never logs prompts, replies, or auth headers** |
| `chats.db` | Local SQLite store for built-in workbench chat only |
| `profiles/<fp>.eprof` | Zero-text MoE expert hit counts & REAP saliency (`0700`); **no prompts, replies, or token IDs** |
| `~/Library/Caches/Mako/hot_experts/<fp>.l2cache` (`0600`) | Exclusive internal-NVMe hot-expert weight slice cache (external-SSD budget mode only; checksummed, no chat data) |
| `runtime.json` (`0600`) | Ephemeral session Bearer token & PID; removed on clean exit |

Listens only on IPv4 loopback (`127.0.0.1:17321` / `17322`), blocks browser `Origin`/`Sec-Fetch-*` cross-origin calls, and validates fixed `Host`. **Not OS-level per-process isolation**: trusted local processes under the same macOS user can invoke enabled aliases.

---

## Development & Verification

```text
mako/
├── cmd/mako/       # Go CLI & daemon (serve [--headless] / prune / models / resolve / connect / mcp / version)
├── pkg/            # Headless reusable packages: makocore (gateway, Anthropic↔OpenAI bridge, stats, SQLite) & makovault (Keychain AES-GCM)
├── macos/ · ui/    # DesktopShellKit.swift + Mako.swift shell; ui/kit/ (reusable desktop-tool UI kit) & ui/app/ (workbench views)
├── engine/         # Standalone C++20 / Obj-C++ / Metal 4 engine (include/, metal/, src/, build.sh)
├── scripts/ · skills/mako/ · docs/   # Packaging, UI/acceptance tests, architecture & benchmark reports
```

See [`docs/architecture-decoupling.md`](docs/architecture-decoupling.md) for the three-layer reuse boundaries (`engine/`, `pkg/{makocore,makovault}`, and `ui/kit/` + `DesktopShellKit.swift`).

```bash
./scripts/build.sh
./build/engine/md_expert_test && ./build/engine/md_dflash2_test && ./build/engine/md_serve_test && ./build/engine/md_llm_test
GOARCH=arm64 CGO_ENABLED=1 go test -count=1 -race ./... && GOARCH=arm64 CGO_ENABLED=1 go vet ./...
node --check ui/app/app.js && node --check ui/app/native.js && node --test scripts/*.test.cjs
# Isolated mock end-to-end acceptance (no paid upstream calls):
# python3 scripts/mock_provider.py  |  MAKO_DATA_DIR="$PWD/.local/acceptance" build/Mako.app/Contents/MacOS/Mako &  |  python3 scripts/acceptance.py --data-dir .local/acceptance
```

---

## Acknowledgements & License

Gateway UX inspired by [Magpie](https://github.com/yetone/magpie) (no code or assets copied); Metal 4 engine and speculative/MoE architecture implemented from scratch in this repository. Detailed design specs and reports live in [`docs/specs/`](docs/specs/) and [`docs/reports/`](docs/reports/).

[MIT License](LICENSE) © 2026 [vibeinging](https://github.com/vibeinging)
