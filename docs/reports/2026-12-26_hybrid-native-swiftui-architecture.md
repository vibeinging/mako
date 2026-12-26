# Hybrid Native macOS Architecture & Verification Report (SwiftUI + AppKit + Embedded Chat `WKWebView`)

- **Date**: 2026-12-26
- **Branch**: `feature/standalone-hub-tools-prefill`
- **Target Platform**: macOS 13.0+ (verified on Apple Mac mini M4 Pro, macOS 26.3.1, Swift 6.3.3, `-target arm64-apple-macos13.0`)
- **Design Profile**: Neutral `desktop-tool` palette, system SF Pro & SF Mono tabular numerals, Light / Dark / System appearance parity

---

## 1. Architecture Summary

`Mako.app` (`v0.5.0`) now runs on a **Hybrid Native macOS architecture** that eliminates WebKit `<dialog>` CSS layout fragility while retaining high-throughput streaming Markdown and cross-block text selection in the Chat workspace:

| Layer | Implementation | Responsibility |
| :--- | :--- | :--- |
| **Native Shell & Menu Bar Popover** | `macos/Mako.swift`, `macos/MakoRootView.swift` | Native `NSWindow` (`1280×850`, min `940×640`), 224 px fixed sidebar + 52 px draggable topbar (`WindowDragArea`), live Metal residency card (with inline memory policy menu & slow-USB warning), Finder `.gguf` zero-copy drag-and-drop import overlay, keyboard shortcuts (`⌘1–6`, `⌘N`, `⇧⌘D`, `⌘R`), background macOS notifications (`UNUserNotificationCenter`), and `NSStatusItem` + `NSPopover` (`MenuBarPopoverView`) with GPU memory status, one-click `释放内存` / `预热加载`, and download progress. |
| **Typed Models & Reactive Store** | `macos/MakoModels.swift`, `macos/MakoStore.swift` | `Codable` models aligned 1-to-1 with `/api/{state,dashboard,discover,import-models,native/*,hub/*}`, `MakoSlimEstimator` dynamic ratio interpolation, per-model slim profile cache, `mako-service` child lifecycle & stdout handshake, Bearer-authenticated `URLSession` client, adaptive polling (`5 s` idle / `1 s` during pre-warm or downloads), native `NSOpenPanel` folder selection, and zero-copy `.gguf` drag-drop registration. |
| **5 Native SwiftUI Management Pages** | `macos/MakoPages.swift` | `OverviewPageView` (6 metric cards with dual-currency note, stacked input/output bar chart, expandable daily table, token donut ring, latency strip, top-10 ranking grouped by model/account/provider), `ModelsPageView` (search, filter, one-click native pre-warm/unload, `已学习习惯 · 生成精简版` badge, CRUD), `AccountsPageView` (provider grid + Metal memory policy & early-access slim button), `ActivityPageView` (24h 4-card metrics strip + metadata table + footer), `IntegratePageView` (`.env` / `curl` / `models` / `resolve` / `connect` / MCP snippets). |
| **6 Native SwiftUI `.sheet` Dialogs** | `macos/MakoSheets.swift` | `ModelHubSheet` (curated GGUF catalog, internal/external volume picker, native `NSOpenPanel`「选择文件夹…」, mirror switch, pause/resume/cancel jobs, custom HF/URL form), `AccountEditorSheet` (custom Base URL preservation & slug validation), `ModelPickerSheet` (real `/api/discover`, select-all toggle, 500-model guard), `RouteEditorSheet` (live alias auto-suggestion), `PricingSheet`, `MoESlimSheet` (dynamic 2×2 GPU/file estimate table + live progress/cancel). |
| **Persistent Embedded Chat `WKWebView`** | `macos/MakoChatWebView.swift`, `ui/kit/appearance.js`, `ui/app/{app.js,chat.css}` | Single persistent `WKWebView` loaded at `/?embed=chat#session=<token>`, kept mounted across SwiftUI tab switches (`opacity`/`allowsHitTesting`) so active streaming responses never drop. Implements `WKUIDelegate.runOpenPanelWith` (`NSOpenPanel`) for native multimodal image attachment and forwards navigation/sheet intents back to SwiftUI. |
| **Reusable Shell & Headless Web Fallback** | `macos/DesktopShellKit.swift`, `ui/` | `DesktopShellKit.swift` remains intact for reuse; opening `http://127.0.0.1:<port>/#session=<token>` without `?embed=chat` continues to serve the full standalone Web UI. |

---

## 2. Verification Evidence

### 2.1 Real macOS SwiftUI + Embedded `WKWebView` Verification (Isolated Local Server)

Verified by compiling the production SwiftUI modules against a live local `makocore.Server` (`ui.WebFS()` + real `/api/{state,dashboard,hub/state}`) and capturing real AppKit `NSWindow` / `WKWebView` snapshots:

| Check | Measured Result | Status |
| :--- | :--- | :---: |
| Live JSON `Codable` Decoding & Discovery | `AppStateResponse` (`v0.5.0`), `DashboardResponse` (`5` events, `25.7K` tokens), `DiscoverResponse` (`POST /api/discover` returning `3` models), and `HubStateResponse` (`7` curated catalog entries, `2` storage volumes including `581 GiB`-free external SSD) decoded cleanly | **PASS** |
| Finder `.gguf` Zero-Copy Drag-Drop Import | `importDroppedGGUFFiles` registered parent directory in `model_dirs.conf`, ran `POST /api/native/bootstrap`, and imported `mako/dropped-demo` without copying weights (`routes: 2 → 3`) | **PASS** |
| MoE Slim Dynamic Estimator | `MakoSlimEstimator.estimate` interpolated `50%` (`12.3 GiB / 10.2 GiB`) vs `62.5%` (`14.4 GiB / 12.2 GiB`) cleanly | **PASS** |
| Native Main Window (`1280×850`, Light) | Populated `OverviewPageView` (stacked input/output bars, donut ring, `每日数据`, rankings), `ModelsPageView` (pre-warm/eject + slim pill), and `ActivityPageView` (4-card 24h metrics + table footer) visually verified | **PASS** |
| Native Sheets (`ModelHubSheet` & `ModelPickerSheet`, Light) | Zero WebKit flexbox collapse; storage/mirror pickers, `选择文件夹…`, curated catalog, and discovered model list with Select-All toggle verified visually | **PASS** |
| Native `MenuBarPopoverView` (`344×320`, Dark) | High-contrast dark surface, live Metal residency (`20.5 GiB · 外置卷`, `50.5 tok/s`, `释放内存`), download card, and quick actions verified visually | **PASS** |
| Embedded Chat `WKWebView` (`?embed=chat`, Dark, `ChatStore` active) | `data-embed="chat"`, `colorMode="dark"`, `0` error toasts, `3` selectable models, `.chat-layout` height `797 px == innerHeight (797 px)` (zero double-chrome) | **PASS** |
| Headless Standalone Web UI Fallback | `GET /` without `?embed=chat` returns `HTTP 200` with full standalone Web shell intact | **PASS** |

### 2.2 Automated Unit Suites & Bundle Verification

| Suite | Scope & Result | Status |
| :--- | :--- | :---: |
| Node UI Unit Suite | `node --test scripts/*.test.cjs` — `29/29` PASS (including `appearance.js`, `model-hub.js`, `formatWaitingStage`, and `describeWaitingStage`) | **PASS** |
| Go Race Suite | `go test -race -count=1 ./pkg/makocore/... ./pkg/makovault/... ./ui/...` (including canonical `added` path assertion on `POST /api/hub/dirs`, authenticated `GET /api/chat/stage`, Ollama cold-to-prefill and warm `/api/ps` detection, concurrent request isolation, and cancel cleanup) | **PASS** |
| C++ Engine Daemon Suite | `./build/engine/md_serve_test` — `13/13` PASS (`0` C++/Go/Swift compiler warnings) | **PASS** |
| Production Bundle & Code Signing | `bash scripts/build.sh` -> `build/Mako.app` synced to `/Applications/Mako.app`; `codesign --verify --deep --strict /Applications/Mako.app` PASS | **PASS** |

### 2.3 Granular Cold-Load & Prefill Lifecycle Telemetry

- **Native Engine (`engine/src/{md_qwen4.mm,md_llm.mm,md_serve.mm}`)**: Emits structured `x_mako_stage` subphases across cold start (`gguf_meta` -> `prewarm` byte/throughput progress -> `metal_bind` per-layer GPU binding progress) and chunked prefill (`done_tokens / prompt_tokens` + `cached_tokens` prefix reuse), keeping default SSE payloads byte-identical when fields are empty.
- **Control Plane (`pkg/makocore/{chatapi.go,server.go,native.go}`)**: Adds authenticated sideband `GET /api/chat/stage?id=<X-Mako-Request-Id>` without altering `POST /api/chat` HTTP status codes or stream framing. For local loopback Ollama routes, queries `/api/ps` first (`< 5 ms` warm-residency check, skipping `/api/tags` when resident) and falls back to lazy `/api/tags` size lookup only on cold load (`ollama_load` -> `ollama_prefill`).
- **Chat UI & SwiftUI Shell (`ui/app/{chat.js,chat.css}`, `macos/{MakoModels,MakoStore,MakoRootView}.swift`)**: Uses CSP-compliant native `<progress>` determinate bars (verified in real `WKWebView` Light and Dark snapshots) and gates the 3-step cold-start card strictly on backend-confirmed `waking`/`loading` events so warm turns stay inline unless prefill exceeds `1.8 s`. Fixed SwiftUI sidebar and menu bar popover cold-load cards to key on `loading_model` rather than post-load `warming`.

---

## 3. Known Boundaries & Tradeoffs

1. **Embedded Chat `WKWebView` Memory Footprint**: Because `对话` remains hosted in a persistent `WKWebView` for smooth streaming Markdown and cross-block text selection, macOS still spawns one `WebKit.WebContent` helper process once `Mako.app` launches.
2. **Ad-Hoc Re-Signing Keychain Prompt**: Replacing `/Applications/Mako.app` changes the ad-hoc CDHash of `mako-service`; macOS Keychain prompts once for confirmation when decrypting stored cloud provider keys.
3. **Interactive Menu Bar Click & Finder Sheet Testing**: `NSOpenPanel` folder selection and `NSPopover` rendering were verified programmatically and via isolated window snapshots; interactive OS-level sheet dismissal relies on standard AppKit `beginSheetModal(for:)` APIs.
