<div align="center">

<img src="docs/assets/app-icon.png" width="92" alt="Mako icon" />

# Mako

**Native Apple Silicon model workbench and Keychain-isolated local Agent gateway**

Run large MoE, dense LLM, and embedding GGUF models natively on memory-constrained Macs: `Qwen4-35B` saves `13.11 GiB` of GPU memory and decodes `17.0%` faster than local Ollama (M4 Pro 6-domain macro average `55.0` vs `47.0 tok/s`), with lossless external-SSD paging, adaptive expert pruning, and tiered NVMe KV caching (`Flash-KV`).  
At the same time, a loopback gateway on `127.0.0.1:17321` keeps cloud API keys encrypted in macOS Keychain and bridges local Metal routes plus 31 cloud presets into Claude Code, Codex CLI, and Cursor.

<sub>Config, chats, and keys stay on your Mac · macOS Keychain AES-GCM vault · ~18 MB native app (no Electron, Python, llama.cpp, or MLX) · MIT License</sub>

<p>
  <b>English</b> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <code>macOS 13+ Apple Silicon</code> &nbsp;|&nbsp;
  <a href="https://github.com/vibeinging/mako/releases/tag/v0.7.0">Download v0.7.0</a> &nbsp;|&nbsp;
  <a href="LICENSE">MIT License</a>
</p>

[Why Mako](#why-mako) · [Preview](#preview) · [Get Started in 3 Steps](#get-started-in-3-steps) · [Benchmarks & Limitations](#benchmarks--limitations) · [Local Storage & Security](#local-storage--security) · [FAQ](#faq)

</div>

---

## Why Mako

### 1. Memory-constrained Macs and external SSDs struggle with 30B+ models
Weights, embedding tables, and long-context KV caches quickly exceed 16 GB / 24 GB Unified Memory; running `.gguf` directly from USB SSDs stalls on random page faults.
- **CPU-side embedding offload**: Keeps `13.11 GiB` per-layer embeddings (PLE) of `Qwen4-35B` on CPU (`0 GiB` GPU memory).
- **Lossless external-SSD paging & adaptive pruning**: Three-tier Flash-MoE paging (`L1` Unified Memory + `L2` internal NVMe `.l2cache` + `L3` external SSD) sustains **`33.7 ± 0.4 tok/s`** in a `16 GiB` budget (`100%` SHA-256 bit-exact), alongside optional zero-text REAP static pruning.
- **Tiered NVMe KV caching (`v0.8` source branch)**: **Flash-KV** pages cold KV blocks to internal NVMe with hardware AES-256-GCM encryption (cutting `128K` GPU KV memory from `3,256.0 MiB` to **`180.81 MiB`**, `-94.4%`) and persists encrypted `.mkvc` prefix snapshots across restarts.

### 2. Scattered plaintext `.env` keys across Coding Agents
When using Claude Code, Codex CLI, and Cursor side by side, API keys often end up in plaintext project files, and switching between Anthropic `/v1/messages`, OpenAI `/v1/chat/completions`, and local models requires editing environment variables repeatedly.
- **Keychain-isolated injection**: Real keys are encrypted with a macOS login Keychain master key (`dev.mako.vault.v1`) using per-key random-nonce AES-GCM (`0600`) and injected only in memory during forwarding.
- **Single loopback endpoint & protocol bridge**: Point all agents to `127.0.0.1:17321` with placeholder key `mako-local` for transparent streaming conversion of `<think>`, `thinking_delta`, native `tool_use`, and `/v1/embeddings`.

### 3. Finding GGUF quantizations, checking memory fit, and resuming large downloads
Multi-gigabyte downloads are slow to restart on interrupted networks, quantization fit is hard to gauge up front, and copying weights already downloaded by Ollama or LM Studio wastes disk space.
- **Zero-copy local reuse**: Maps existing Ollama / LM Studio / external-SSD `.gguf` files directly via `MAP_SHARED` without duplicating bytes on disk.
- **Live search & resumable multi-segment downloads**: Built-in Model Hub searches **ModelScope (`modelscope.cn`)**, **`hf-mirror.com`**, and **HuggingFace** without login, labels RAM fit (`comfortable` / `tight` / `offload`), verifies official LFS SHA-256 checksums, and supports 4-connection HTTP `Range` resume (`.part.meta`).

### 4. Heavy background clients that hold memory while idle
Wrapper-based clients and resident local models continue holding hundreds of megabytes to tens of gigabytes of Unified Memory when idle.
- **Lightweight native residency**: The SwiftUI + AppKit shell is `~18 MB`, with `SMAppService` Launch at Login, close-to-Menu-Bar residency, one-click VRAM release, and an idle auto-unload watchdog (`idle_unload_sec`).
- **Built-in native embeddings**: Zero-copy Metal `bge-m3` sustains **`2,094 tok/s`** warm throughput (`0.999984–0.999994` cosine parity vs Ollama) for local retrieval pipelines.

---

## Preview

> Rendered with synthetic local demo data (no real keys or user conversations).

<p align="center">
  <img src="docs/assets/chat-native.png" width="860" alt="Mako Native Metal 4 Chat Workbench" />
  <br /><sub><b>Built-in Streaming Chat Workbench</b> (<code>&lt;think&gt;</code> folding, unified-memory status, decode speed, and prefix reuse telemetry)</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/overview-light.png" alt="Overview Light" />
      <br /><sub><b>Overview Dashboard · Light Theme</b> (request volume, latency, and cost tracking)</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/overview-dark.png" alt="Overview Dark" />
      <br /><sub><b>Overview Dashboard · Dark Theme</b> (follows macOS appearance automatically)</sub>
    </td>
  </tr>
</table>

---

## Get Started in 3 Steps

Requires **`macOS 13+ Apple Silicon`** (building from source also requires Xcode Command Line Tools and Go 1.25+, `CGO_ENABLED=1`).

### Step 1: Install and launch

```bash
# Option A: Prebuilt release (v0.7.0 from https://github.com/vibeinging/mako/releases/tag/v0.7.0)
shasum -a 256 -c Mako-0.7.0-macos-arm64.zip.sha256
unzip -q Mako-0.7.0-macos-arm64.zip -d /Applications/
xattr -dr com.apple.quarantine /Applications/Mako.app   # Ad-hoc signed open-source build
open /Applications/Mako.app

# Option B: Build from source (includes v0.8 Flash-KV; use ./scripts/build-next.sh --install for isolated side-by-side Mako Next)
git clone https://github.com/vibeinging/mako.git && cd mako
./scripts/build.sh && cp -R build/Mako.app /Applications/ && open /Applications/Mako.app
```

### Step 2: Sync local weights or download GGUF models

- Click **Sync Local Models** to index existing Ollama / LM Studio `.gguf` files via zero-copy `MAP_SHARED`;
- Or open **Model Hub** to search and download GGUF models from **ModelScope**, **`hf-mirror.com`**, or **HuggingFace** (supports custom external-SSD folders; use USB 3.2 Gen2 10 Gbps or Thunderbolt);
- Or add cloud API keys under **Providers**.

Greedy decoding uses built-in `blk.40 MTP (M=2)` out of the box; optionally drop `*DFlash2*.gguf` into `~/Library/Caches/Mako/drafters/` (`MAKO_DFLASH2_PATH`) for `temp>0` `M=8` sampling acceleration.

### Step 3: Connect Coding Agents

Use the in-app **Integrate** 4-tab wizard (`Claude Code`, `Codex CLI`, `Cursor / Cline`, and `.env.mako` / MCP), or connect directly from the terminal:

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

---

## Benchmarks & Limitations

> End-to-end measurements on real weights (kept strictly separate from synthetic unit tests). Hardware: **Apple Mac mini (M4 Pro, 12C CPU / 16C GPU, 64 GB Unified Memory, ~273 GB/s, macOS 26.3.1, Metal 4)** vs local **`Ollama v0.40.22`** (unloaded via `keep_alive: 0` before Mako runs; daemon-to-daemon `N=3` counterbalanced alternating trials).  
> Full ablation reports: [`2026-12-27_v0.8-flash-kv-nvme-ablation.md`](docs/reports/2026-12-27_v0.8-flash-kv-nvme-ablation.md), [`2026-12-27_v0.7-llm-prefill-embeddings-hub-search.md`](docs/reports/2026-12-27_v0.7-llm-prefill-embeddings-hub-search.md), [`2026-12-25_prefill-lazy-drafter-l2-eviction.md`](docs/reports/2026-12-25_prefill-lazy-drafter-l2-eviction.md), [`2026-12-24_long-horizon-benchmark-study.md`](docs/reports/2026-12-24_long-horizon-benchmark-study.md), [`2026-12-24_flash-moe-exclusive-l2-nvme.md`](docs/reports/2026-12-24_flash-moe-exclusive-l2-nvme.md), [`2026-12-24_moe-rigorous-ablation-study.md`](docs/reports/2026-12-24_moe-rigorous-ablation-study.md).

### A. `Qwen4-35B-A3B-Q4_K_M` (`33.60 GiB`) — Long-Horizon Decode & Prefill vs Ollama

| Workload (`temp=0`, `think=off`) | Output Length | Local Ollama `v0.40.22` | Mako (Default, Lossless) | vs Ollama |
| --- | ---: | ---: | ---: | ---: |
| Math Proofs (`D1`) | `1,024 tok` × `N=3` | `50.9 ± 2.0 tok/s` | **`56.7 ± 1.9 tok/s`** (`acc=1.93`) | **`+11.4%`** |
| C++20 Lock-Free Code (`D2`) | `1,024 tok` × `N=3` | `44.2 ± 2.0 tok/s` | **`53.1 ± 1.7 tok/s`** (`acc=1.83`) | **`+20.1%`** |
| Go Streaming Gateway (`D3`) | `1,024 tok` × `N=3` | `50.2 ± 2.6 tok/s` | **`56.7 ± 1.6 tok/s`** (`acc=1.94`) | **`+12.9%`** |
| Python Graph & Tests (`D4`) | `1,024 tok` × `N=3` | `47.2 ± 2.5 tok/s` | **`55.3 ± 1.6 tok/s`** (`acc=1.90`) | **`+17.2%`** |
| PostgreSQL & JSON (`D5`) | `1,024 tok` × `N=3` | `46.0 ± 2.1 tok/s` | **`55.7 ± 1.2 tok/s`** (`acc=1.92`) | **`+21.0%`** |
| Systems Architecture Essay (`D6`) | `1,024 tok` × `N=3` | `43.2 ± 1.8 tok/s` | **`52.2 ± 1.5 tok/s`** (`acc=1.79`) | **`+20.8%`** |
| **6-Domain Macro Average** | `18,432 tok` / engine | **`47.0 tok/s`** | **`55.0 tok/s`** | **`+17.0%`** |
| Extended Code (`D2`) / Essay (`D6`) | `2,048 tok` | `44.8` / `41.5 tok/s` | **`52.5` / `49.9 tok/s`** | **`+17.1%` / `+20.1%`** |
| Sampling (`temp=0.7`, `DFlash2`) | `96 tok` | — | `40.4 tok/s` (Leviathan-Chen) | — |
| Cold `B=256` Prefill (`192` / `1,338` / `6,849` tok) | `N=3` | `376.9` / `474.3` / `397.4 tok/s` | **`350.4` / `361.2` / `344.9 tok/s`** | `93.0%` / `76.2%` / `86.8%` |
| Warm Reload & Default `State+KV` (`temp=0`) | — | — | Load `440–684 ms` · **`329.7 MiB`** (`-62.9%` vs prior default) | Lazy `DFlash2` |

> **Ablation note**: Default greedy decoding uses the model's built-in fused `M=2 MTP` multi-token prediction (lossless verification); without MTP, the single-step `M=1` baseline averages `45.9 tok/s` across the 6 domains, prior `B=8` prefill measured `100.9–103.8 tok/s`, and pre-lazy `State+KV` was `887.6 MiB` (see linked ablation reports).  
> Mixed-precision `Qwen4-35B-A3B-Uncensored` (`35.93 GiB`, `Q8_0`/`Q5_K`/`Q4_K`/`BF16`): `22.80 GiB` GPU weights, `0.00 GiB` GPU PLE, `54.4 tok/s` CLI (`46.1–50.0 tok/s` UI).

### B. Constrained Memory & External SSD: Flash-MoE Exclusive L2 & REAP Pruning (`Qwen4-35B-A3B-Q4_K_M`)

| Configuration (USB 3.2 Gen2 SSD) | Eval Scale | GPU Weight Pool | Decode Throughput | Exactness / Quality |
| --- | ---: | ---: | ---: | --- |
| `16 GiB` Budget · External SSD (`L3-Only`) | `512 tok` × `N=3` | `12.51 GiB` | `24.8 ± 0.2 tok/s` (TTFT `8,035 ms`) | `100%` SHA-256 bit-exact |
| **`16 GiB` Budget · Exclusive NVMe L2 (`8 GiB`)** | `512 tok` × `N=3` | `12.51 GiB` | **`33.7 ± 0.4 tok/s`** (`+35.9%`, TTFT `-42.5%`; `38.8` sat.) | **`100%` SHA-256 bit-exact** |
| `12 GiB` Budget · Exclusive NVMe L2 (`8 GiB`) | `512 tok` × `N=3` | `8.51 GiB` | `17.9 ± 1.2 tok/s` (`+12.6%`, ext. read `-50.6%`) | `100%` SHA-256 bit-exact |
| `REAP 62.5%` Pruned (`--external-ple`, `α=0.15`) | `3,871 tok` holdout | `13.18 GiB` (`-35.9%`) | `~52 tok/s` (fully resident) | Lossy (`KL=0.18` in-domain, `0.25` OOD) |

- **General LLM Batched Prefill & Embeddings (`v0.7.0` real weights)**: `mma32` (`B=64`) accelerates dense `Qwen3-0.6B` prefill by **`6.49×`** and `Qwen3-MoE-2.4B` by **`2.71×`** with zero decode regression. Native Metal `bge-m3:latest` achieves **`0.999984–0.999994`** cosine parity vs local Ollama across 8 benchmarks up to `1,550` tokens at **`2,094 tok/s`** warm throughput.

### C. Flash-KV Tiered NVMe Cache & Encrypted Prefix Store (`v0.8` source branch, `Qwen4-35B-A3B-Q4_K_M`, `--no-dflash`)

| Experiment | Configuration & Scale | Measured Result | Baseline / Quality Check |
| --- | --- | --- | --- |
| GPU KV Memory Scaling | `max_seq=32K / 64K / 128K` (fixed `4,160` phys. slots) | `gpu_kv` **`114.3 / 136.5 / 180.8 MiB`** | Full equiv. KV `814 / 1,628 / 3,256 MiB` (`128K` saves **`-94.4%` / `18.01×`**) |
| Full-Vocab KL & PPL | `6.4K` context, `248,320` dim × `256` rows (`ri=16`) | `FP16` (`tail=64`): `PPL=1.35673`, `mean_kl=5.98e-04`, `io_wait=782 ms`<br>`Q8_0` (pre-fix): `PPL=1.35412`, `nvme=47.11 MiB` (`-46.8%` vs `FP16`) | `full_fp16` `PPL=1.35206` (pre-fix `1.35221`); `FP16` `max_kl=2.77e-02`, Top-1 `95.70%`; `Q8_0` `mean_kl=1.10e-03`, `max_kl=1.40e-01` |
| `8K` / `16K` Throughput (`N=3`) | `8K` (`7,582` tok) `FP16 r16`<br>`16K` (`15,079` tok) `Q8_0 r16, tail=64` | `8K`: Prefill `263.4 ± 4.3`, Decode **`47.1 ± 0.6 tok/s`**<br>`16K`: Prefill **`308.4 ± 0.5`**, Decode **`47.9 ± 0.3 tok/s`** | `8K` AES-256-GCM overhead is `-1.1%`; `16K Q8_0` reaches `96.1%` of `full` prefill and `97.8%` decode |
| Multi-Depth 8-Needle Recall | `8K` (`7,427` tok) & `16K` (`14,560` tok), chat template | `full_fp16` / `flash_fp16_r16` / `flash_q8_r16`: **8/8 across all 6 runs** | Two `16K` runs initially hit `240 s` timeout under host contention, passing in `~91 s` with a `300 s` cap |
| Cross-Restart `.mkvc` Prefix | `13,620`-tok strict prefix → `13,655`-tok follow-up | End-to-end wall **`8.17 s` vs `48.64 s` (`5.95×`)** | **`0`** plaintext leaks, `disk_hits=1`, greedy **`exact_match=true`** (post-restore `ttft_ms` `3,184` vs `45,221 ms`) |

### Known Limitations

- **Full-FP32 Cold Prefill & Lazy Attach Trade-offs**: `B=256` full-FP32 prefill reaches `344.9–361.2 tok/s` (`86.8%–93.0%` of Ollama at `192` / `6.8k` tokens; `76.2%` at `1.3k` tokens where Ollama uses `n_ubatch=512` FP16 activation GEMMs). At `6.8k` tokens (`>2,048` QSA threshold), `B=256` may show a single-point ULP tie-flip vs `B=8/128` (pin `MD_QWEN4_PREFILL_BATCH=128` for strict bit-reproducibility). Dynamic Flash-MoE caps prefill at `B=8` to protect L1 2Q working sets, and the first `temp=0 → temp>0` transition in a session pays a one-time `~195 ms` lazy `DFlash2` load + tap-KV resync.
- **Speculative Routing & Fast-Math Boundary**: Wide `M=5..7 DFlash2` suffers 30–42 unique expert fan-out in 256-expert MoE (`44.0–51.9 tok/s`), so greedy defaults to fused `M=2 MTP` while `DFlash2` serves `temp>0`. Under `MTLMathModeFast`, `M=2` matches `M=1` bit-for-bit for the first `230–1,621` tokens before rare FP32 FMA tie-flips on near-equal logits.
- **`12 GiB` L2 Working-Set Ceiling**: Although `.l2cache` recycles cold slots via crash-safe Clock eviction across domain shifts within its `MAKO_L2_MAX_GIB` cap, `512`-token generation under `12 GiB` exceeds the `8 GiB` L2 working set (`17.9 tok/s`); use `16 GiB` budget or REAP pruning for heavy long-horizon workloads.
- **Lossy Pruning & Scope**: Static REAP pruning increases out-of-domain KL divergence (keep the full model alongside slim variants). Dynamic Flash-MoE excels on high-sparsity MoE (`64–256` experts, `<10%` active) but thrashes on low-sparsity `4-expert / top-2` models when pool slots fall below `top_k`/layer (keep `auto`/`full` when RAM fits). Multi-segment HTTP `Range` downloads saturate link bandwidth on single-WAN-capped networks without exceeding link capacity.
- **Flash-KV Thresholds & Negative Results (`v0.8` branch)**: `Qwen4` allocates a fixed `4,160`-token physical pool, so prompts with `<= 4,160` tokens see **zero GPU KV savings** (keep default `full` for short prompts). Per-step refresh (`ri=1`) is a clear negative result (`8K` decode drops to `35.7 ± 1.2 tok/s`, `-24.1%`, `p99=59.28 ms`; default is `ri=16`). At `16K`, `FP16` prefill averages `237.8 ± 17.0 tok/s` (`-25.9%` vs `full_fp16`). `.mkvc` currently saves snapshots only at the end of prefill (not at intermediate `checkpoint_pos` boundaries). General GQA/MHA `Quest` (`B=16`) passes synthetic unit tests (`md_llm_test` `10A`/`10B` max KL `< 7e-5`) and awaits real-weight long-context evaluation.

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
| `~/Library/Caches/Mako/kv_cache/` (`0700` dir, `kv_store.key` `0600`) | `Flash-KV` ARMv8 AES-256-GCM encrypted spill files and HMAC-SHA256 `.mkvc` prefix snapshots (key shredded with `memset_s` on exit; no plaintext tokens or KV on disk) |
| `runtime.json` (`0600`) | Ephemeral session Bearer token & PID; removed on clean exit |

Listens only on IPv4 loopback (`127.0.0.1:17321` / `17322`), blocks browser `Origin`/`Sec-Fetch-*` cross-origin calls, and validates fixed `Host`. **Not OS-level per-process isolation**: trusted local processes under the same macOS user can invoke enabled aliases.

---

## FAQ

<details>
<summary><b>1. Does Mako replace Ollama or LM Studio, or can they run side by side?</b></summary>

They coexist cleanly. Mako maps existing GGUF files in `~/.ollama/models` (`OLLAMA_MODELS`) and `~/.lmstudio/models` via zero-copy `MAP_SHARED`, avoiding duplicate disk usage while exposing its own gateway and Metal 4 engine. Before running benchmarks or heavy memory-constrained workloads, unload Ollama (`keep_alive: 0`) so both engines do not compete for Unified Memory.

</details>

<details>
<summary><b>2. Can a 16 GB / 24 GB Mac or an external SSD run Qwen4-35B?</b></summary>

Yes. Mako keeps the `13.11 GiB` per-layer embedding table (PLE) on CPU. When weights exceed available RAM, enable lossless **Flash-MoE** `budget` mode with the exclusive internal-NVMe `.l2cache` (`33.7 ± 0.4 tok/s` at `16 GiB`, `100%` SHA-256 bit-exact), or run `mako prune` for smaller lossy REAP variants. For external SSDs, use USB 3.2 Gen2 (10 Gbps) or Thunderbolt.

</details>

<details>
<summary><b>3. When should I turn on Flash-KV tiered caching?</b></summary>

`Flash-KV` keeps a fixed `4,160`-token physical pool on `Qwen4`, so prompts of `<= 4,160` tokens see no GPU KV savings—leave `full` enabled for short chats. Enable `flash_kv` for long-document/codebase contexts or cross-restart `.mkvc` prefix reuse (recommended defaults: `ri=16`, `fp16` or `1.88×` smaller `q8_0`).

</details>

<details>
<summary><b>4. Where are API keys stored, and does Mako upload configs or chats?</b></summary>

Real API keys are encrypted with a macOS login Keychain master key (`dev.mako.vault.v1`) using per-key random-nonce AES-GCM inside `config.json` (`0600`) and injected only in memory while forwarding. Mako contains no telemetry; `activity.jsonl` and usage stats record metadata only—never prompts, replies, or `Authorization` headers.

</details>

<details>
<summary><b>5. Which model architectures and HTTP endpoints are supported?</b></summary>

Architectures: `qwen4exp` (`Qwen4-35B-A3B`), dense LLMs (`llama` / `qwen2` / `qwen3`), general GGUF MoE (`qwen3moe` / `qwen2moe`, up to 64-layer dynamic Flash-MoE), and `bert` embeddings (`bge-m3:latest`).  
Endpoints: `/v1/messages`, `/v1/messages/count_tokens`, `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, and `/v1/models`.

</details>

---

## Architecture & Developer Guide

<details>
<summary><b>⚙️ Native Metal 4 Engine & Local Gateway Internals (with diagram)</b></summary>

![Mako Architecture](docs/assets/architecture.svg)

### Native Metal 4 Engine ([`engine/`](engine/))

1. **Adaptive Lossless Speculative Decoding & Lazy Drafter**: Greedy decoding (`temp=0`) defaults to fused `blk.40 MTP (M=2)` (~12 unique experts/step) with only a 2-slot state ring (`329.7 MiB` `State+KV`, `0 MiB` resident `DFlash2` weights); random sampling (`temp>0`) hot-attaches 5-layer block-diffusion `DFlash2 (M=8)` + 8-slot ring + `4-Gram` on demand with Leviathan-Chen rejection sampling.
2. **CPU-Mapped `13.11 GiB` PLE (`PleAccelerator`)**: Keeps per-layer embeddings at `0.00 GiB` GPU memory via a `192 MiB` 4-way set-associative line cache, sorted 8-thread `F_NOCACHE` `pread`, and double-buffered prefetch.
3. **MoE Autopilot (3-Tier Exclusive Paging & REAP Pruning)**:
   - **Flash-MoE Paging**: Coordinates `L1` unified-memory 2Q slots, `L2` persistent exclusive internal-NVMe `.l2cache` (single `preadv`, `250 ms` idle-gated writes, crash-safe Clock slot recycling at cap), and `L3` external SSD via First-Miss Trap-and-Resume (`100%` SHA-256 bit-exact).
   - **Zero-Text REAP Pruning (`md_prune` / `mako prune`)**: Tracks only committed-token expert hit counts and output-norm saliency in `.eprof`, then runs two-pass streaming export (`<50 MiB` peak RAM) with `--external-ple` and `--anchor-weight`.
4. **Full-FP32 `B=512` Prefill, `32k` Context & 4-Slot LRU Hybrid Prefix Cache**: Combines 2D stride-padded MMA (`64×32` / `32×32`), 256-thread parallel Top-8 histogram routing + GPU indirect-dispatch cold/hot `mma16` MoE (`B=512` full residency; `B=128` dynamic Flash-MoE via `kMaxTrapMissingIds=256`), 4-row register-resident Gated DeltaNet recurrence, and single-pass causal GQA / `B=32` QSA sub-batching; auto-scales lossless FP16 KV up to `32,768` tokens, supports native OpenAI/Anthropic Tool Calling, and cancels at layer boundaries in `<5 ms`.
5. **Flash-KV Tiered NVMe Cache & Persistent Prefix Store (`v0.8` source branch)**: `QsaTieredKvManager` (`4,160`-token fixed layout = `2,048` hot ring + `64` sinks + `2,048` working set, `1,024`-token `idx_k_raw` ring, `tail_cap=64` to prevent tail-batch read amplification) and `QuestTieredKvManager` (`B=16` outward-rounded FP16 `[min_k, max_k]` bounding boxes); ARMv8 hardware AES-256-GCM + PMULL GHASH, `F_NOCACHE` sorted contiguous run coalescing with `dispatch_apply` parallel I/O, and HMAC-SHA256 atomic `.mkvc` snapshots with LRU eviction.
6. **Zero-Copy Loading & Standalone Model Hub**: Maps local weights via `MAP_SHARED` with multi-stream sequential UBC pre-warm (`-24.2%` external-SSD cold load), `MTLBinaryArchive`, and `MTLResidencySet`, paired with login-free ModelScope / `hf-mirror.com` / HuggingFace search and 4-connection HTTP `Range` downloads.

### Local Agent Gateway

- **Single Loopback Entry (`127.0.0.1:17321`)**: Placeholder key `mako-local` and stable aliases (`native/local/qwen4:35b-a3b-q4_K_M`, `bailian/project-1/deepseek`).
- **macOS Keychain AES-GCM Vault**: Login Keychain master key (`dev.mako.vault.v1`) with per-key random-nonce AES-GCM (`0600`).
- **Anthropic ↔ OpenAI Streaming Bridge**: Bridges Claude Code to OpenAI-compatible and local Metal routes (`thinking_delta`, `text_delta`, `tool_use`), with 31 provider presets, 90-day CNY/USD cost tracking, and a zero-telemetry in-app updater (SHA-256 + Ed25519 + atomic swap).

</details>

<details>
<summary><b>🛠️ Repository Layout, Engine CLI, Build & Verification</b></summary>

```text
mako/
├── cmd/mako/       # Go CLI & daemon (serve [--headless] / prune / models / resolve / connect / mcp / version)
├── pkg/            # Headless reusable packages: makocore (gateway, Anthropic↔OpenAI bridge, stats, SQLite) & makovault (Keychain AES-GCM)
├── macos/ · ui/    # DesktopShellKit.swift + Mako.swift shell; ui/kit/ (reusable desktop-tool UI kit) & ui/app/ (workbench views)
├── engine/         # Standalone C++20 / Obj-C++ / Metal 4 engine (include/, metal/, src/, build.sh)
├── scripts/ · skills/mako/ · docs/   # Packaging, UI/acceptance tests, architecture & benchmark reports
```

See [`docs/architecture-decoupling.md`](docs/architecture-decoupling.md) for the three-layer reuse boundaries (`engine/`, `pkg/{makocore,makovault}`, and `ui/kit/` + `DesktopShellKit.swift`).

### Standalone Metal 4 Engine CLI

```bash
./engine/build.sh
./build/engine/md_qwen4_run qwen4:35b-a3b-q4_K_M "Prove there are infinitely many primes." --max-tokens 256 --temp 0
./build/engine/md_qwen4_run qwen4:35b-a3b-q4_K_M "Write a cancellable SSE proxy in Go." --memory-mode budget --memory-budget-gib 16 --max-tokens 256 --temp 0
./build/engine/md_qwen4_run qwen4:35b-a3b-q4_K_M "Summarize key constraints in this long document." --kv-mode flash_kv --kv-quant q8_0 --max-seq 32768 --max-tokens 256 --temp 0
./build/engine/md_prune --model qwen4:35b-a3b-q4_K_M --keep-ratio 0.625 --external-ple
./build/engine/md_run qwen3:8b "Explain Apple Silicon Unified Memory." --max-tokens 256
./build/engine/md_serve --port 17322   # also built: md_inspect, md_bench
```

### Build & Verification

```bash
./scripts/build.sh
./build/engine/md_flash_kv_test && ./build/engine/md_expert_test && ./build/engine/md_dflash2_test && ./build/engine/md_serve_test && ./build/engine/md_llm_test
GOARCH=arm64 CGO_ENABLED=1 go test -count=1 -race ./... && GOARCH=arm64 CGO_ENABLED=1 go vet ./...
node --check ui/app/app.js && node --check ui/app/native.js && node --test scripts/*.test.cjs
# Isolated mock end-to-end acceptance (no paid upstream calls):
# python3 scripts/mock_provider.py  |  MAKO_DATA_DIR="$PWD/.local/acceptance" build/Mako.app/Contents/MacOS/Mako &  |  python3 scripts/acceptance.py --data-dir .local/acceptance
```

</details>

---

## Acknowledgements & License

Gateway UX inspired by [Magpie](https://github.com/yetone/magpie) (no code or assets copied); `Flash-KV` design draws on paging concepts from `HorizonKV`, `Quest` / `BasinKV`, and `oMLX`; the Metal 4 engine and speculative/MoE/tiered-KV architecture are implemented from scratch in this repository. Detailed design specs and reports live in [`docs/specs/`](docs/specs/) and [`docs/reports/`](docs/reports/).

<div align="center">
  <br />
  <sub><a href="LICENSE">MIT License</a> © 2026 <a href="https://github.com/vibeinging">vibeinging</a></sub>
</div>
