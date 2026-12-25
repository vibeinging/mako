# Mako 三层解耦与跨项目复用架构

本文档说明 Mako 的三层单向依赖架构。每一层都可以脱离 Mako 自身的工作台业务，被其他 macOS 桌面应用或后台服务独立复用。

## 1. 分层与单向依赖关系

```mermaid
flowchart TD
    subgraph App["Mako 桌面应用装配层"]
        MakoSwift["macos/Mako.swift (~50 行配置入口)"]
        CmdMako["cmd/mako/main.go (CLI / serve / --headless)"]
        UIApp["ui/app/ (总览 / 模型库 / 厂商 / 原生引擎 / 对话)"]
    end

    subgraph Reusable["三层独立可复用基座"]
        Engine["engine/ (C++20 + Metal 4 推理内核 / md_serve)"]
        Core["pkg/makocore + pkg/makovault (无头网关 / 保险箱 / SQLite 会话)"]
        Kit["ui/kit/ + macos/DesktopShellKit.swift (桌面工具样式与 WKWebView 壳)"]
    end

    MakoSwift --> Kit
    CmdMako --> Core
    CmdMako --> UIApp
    UIApp --> Kit
    Core -. "HTTP / SSE (127.0.0.1)" .-> Engine
```

**核心不变量**：
- `engine/`：**0 Go 依赖、0 UI 依赖**，纯 C++20 / Metal 4 / Objective-C++，可独立打包为无头推理进程 `md_serve` 与 Metal shader 目录。
- `pkg/makocore` 与 `pkg/makovault`：**0 `mako/ui` 依赖**（通过 `go list -f '{{.Imports}}' ./pkg/makocore` 校验）；厂商预设目录 `providers.json` 内嵌在 `pkg/makocore/presets.go`；`Server.UIFS` 为可选注入字段（`nil` 即无头模式）。
- `ui/kit/` 与 `macos/DesktopShellKit.swift`：**0 Mako 业务依赖**，只包含通用 `desktop-tool` 设计变量、布局/原子控件样式、安全 Markdown 渲染器、明暗主题同步和 `WKWebView` 透明标题栏拖拽壳。

---

## 2. 各层独立复用方式

### 2.1 仅复用原生 Metal 推理引擎（`engine/`）

适合已有独立应用壳和前后端的 macOS 原生项目（Swift / Rust / C++ / Go）：
- 仅复制构建产物 `md_serve`（可选 `md_prune`）与 `Resources/metal/*.metal`；
- 拉起 `md_serve --host 127.0.0.1 --port <port> --parent <pid>`，直接通过本机 OpenAI `/v1/chat/completions` 与 `/v1/engine/*` 管理接口调用本地 GGUF 模型。

### 2.2 仅复用无头多厂商网关与本地存储（`pkg/makocore` + `pkg/makovault`）

适合需要“Keychain 加密凭证托管 + OpenAI / Anthropic 统一代理 + 用量/计费统计 + 本地引擎按需唤醒”，但不使用 Mako 前端的项目：

1. **命令行无头拉起**：
   ```sh
   mako-service serve --headless --port 17321 --native-port 17322 --data-dir /path/to/isolated-data
   ```
   无头模式下 `/health`、`/v1/*` 与 `/api/*` 全部正常提供服务，访问 `/` 返回标准 JSON 404（不加载前端界面）。

2. **Go SDK 直接嵌入**：
   ```go
   store, _ := makocore.OpenStore(dir, makovault.New())
   act, _ := makocore.OpenActivity(dir)
   srv := makocore.NewServer(store, act, "http://127.0.0.1:17321")
   // srv.UIFS 保持 nil 即纯无头；若需挂载宿主自己的前端，直接赋值为宿主 fs.FS
   ```

### 2.3 仅复用前端样式与 macOS 窗口壳（`ui/kit/` + `macos/DesktopShellKit.swift`）

适合新立项的 macOS 桌面工具保持一致的中性克制设计语言与原生窗口体验：

- **`ui/kit/` 清单**（也可在 Go 中通过 `ui.KitFS()` 获取纯净 `fs.FS`）：
  - `theme.css`：中性明暗双色 Design Tokens（`--ui-*`）。
  - `appearance.css` & `appearance.js`：首帧零闪烁 `light / dark / system` 切换与 AppKit 桥接；宿主项目在 `<html>` 设置 `data-theme-storage-key="my-app-theme"` 即可隔离 `localStorage` 键名。
  - `kit.css`：避让 macOS 红黄绿交通灯的侧边栏骨架（`.app-shell / .sidebar / .topbar`）、按钮、表格、表单、状态标签（`.tag`）、弹窗（`dialog`）与 Toast。
  - `markdown.css` & `markdown.js`：先转义后排版的流式 GFM Markdown 渲染器（宿主容器加 `class="md-prose"`，浏览器挂载 `window.DesktopMarkdown`，Node 支持 `require`）。
  - `window-drag.js`：把 `[data-window-drag]` / `[data-window-no-drag]` 几何区域同步给 AppKit，实现无边框透明标题栏跨屏拖拽。
- **`macos/DesktopShellKit.swift`**：
  宿主项目只需约 40 行 Swift 配置 `DesktopShellConfig` 并调用 `runDesktopShell(config)`，即可获得透明标题栏窗口、系统菜单栏常驻图标、来源受限的 `WKScriptMessageHandler` 剪贴板/外观/拖拽桥接，以及随主进程退出的本地子服务生命周期托管。
