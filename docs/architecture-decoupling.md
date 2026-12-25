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

---

## 3. 解耦后已安装 `Mako.app` 真实端到端验收记录（`6aa69b2`）

以下均基于解耦后实际安装并运行中的 `Mako.app`（`127.0.0.1:17321`）实测，真实云端厂商、本机真实模型与独立浏览器 UI 验证严格分项记录，不记录任何密钥、会话 Token、请求正文或模型回复内容。

### 3.1 真实云端厂商路由验收（`max_tokens = 16`，`stream = true`）

| 厂商类别 | 转发接口 | HTTP | 客户端首字 TTFT (ms) | 总耗时 (ms) | 输入 / 输出 Token | 流式事件 | 备注 |
|---|---|---:|---:|---:|---:|---|---|
| 百炼（OpenAI 协议） | `/v1/chat/completions` | `200` | `1,698.7` | `1,824.8` | `34 / 9` | `4` chunks | 正常输出 |
| 百炼（Anthropic 桥接） | `/v1/messages` | `200` | `384.9` | `510.8` | `8 / 8` | `lifecycle_valid = true` | 正常 `text_delta` |
| DeepSeek（OpenAI 协议） | `/v1/chat/completions` | `200` | `346.9` | `545.3` | `34 / 14` | `13` chunks | 正常输出 |
| 腾讯混元（OpenAI 协议） | `/v1/chat/completions` | `200` | `469.5` | `707.4` | `34 / 8` | `7` chunks | 正常输出 |
| 智谱（OpenAI 协议） | `/v1/chat/completions` | `200` | `890.6` | `1,535.1` | `16 / 16` | `14` chunks | 正常输出 |
| 智谱（Anthropic 桥接） | `/v1/messages` | `200` | `610.5` | `784.4` | `8 / 16` | `lifecycle_valid = true` | 云端默认开启思考，16 tok 全落入 `thinking_delta` |

### 3.2 本机真实模型、内置 `/api/chat` 与六维转发验收

- **本机 Ollama 路由（经 Mako `17321` 网关）**：
  - `bge-m3:latest`（`/v1/embeddings`）：`HTTP 200`，输出 `1024` 维向量，耗时 `2,922.7 ms`。
  - `qwen4:35b-a3b-uncensored`（`/v1/chat/completions`，热态）：`HTTP 200`，`TTFT = 249.8 ms`，总耗时 `839.6 ms`（`24` deltas）。
- **管理接口与工作台内置 `/api/chat`**：
  - `GET /api/state`（`HTTP 200`，31 项内置厂商预设完整，响应体零 `encrypted_key` / 明文 `key` 字段）、`GET /api/dashboard?days=7`（`HTTP 200`）。
  - 创建临时会话并经 `POST /api/chat` 完成 2 轮真实流式对话，`GET /api/chats/<id>/messages` 确认 `chats.db` 落盘 `4` 条消息，随后 `DELETE` 清理完毕。
- **本机原生 Metal 引擎 `qwen4:35b-a3b-q4_K_M`（六维转发实测）**：
  - **并存压力观测**：测试期间宿主机 Ollama 同时驻留 `qwen4:35b-a3b-uncensored`（约 `22.8 GiB`）与 `bge-m3`；在此双 35B 内存争用下，Mako `memory_mode = auto` 自动降级为最小动态 Flash-MoE（`dynamic_moe = true`，GPU 仅占 `2.62 GiB` + `State+KV 329.69 MiB`），未触发 OOM 或进程崩溃（受限于小池频繁外置盘换入，吞吐退化为 `1.5 tok/s`；独享内存时 `auto` 切入全量零拷贝可达 `50.6–52.1 tok/s`，详见 `2026-12-25` 评测报告）。
  - **流式与前缀复用**：`/v1/chat/completions` Turn 1 与 Turn 2 均 `HTTP 200`，Turn 2 命中 Hybrid Prefix Cache（`46 / 115` tok）；`/v1/messages` `HTTP 200`、`lifecycle_valid = true`、`input_tokens = 37`、`output_tokens = 48`、`TTFT = 14.5 s << total = 45.6 s`。
  - **取消**：`/v1/messages` 收到 6 个 delta 后主动断开，`17322` 在 **`26.44 ms`** 内清除 `busy` 状态，`Activity` 记录 `outcome = "cancelled"`。
  - **错误**：畸形 JSON 与未知模型别名在 `/v1/chat/completions`、`/v1/messages` 均准确返回 `HTTP 400`。
  - **并发重复请求**：2 条并发 `/v1/messages` 均顺利排队完成并各自返回 `HTTP 200`（`lifecycle_valid = true`）。
  - **鉴权与来源隔离**：无 Token / 错误 Token 访问 `/api/state` 返回 `401`；跨源 `Origin` 访问 `/api/state`、`/v1/models`、`Sec-Fetch-Site: cross-site` 访问 `/v1/messages`、以及伪造 `Host` 均返回 `403`。
  - **重启持久化**：卸载模型后退出并重启 `Mako.app`，新会话 Token 正常轮换，原有全部账号、路由与最新请求记录 ID 100% 保留。

### 3.3 独立空目录实例真实浏览器渲染验证（`ui/kit` + `ui/app`）

在独立空数据目录实例上使用真实浏览器核验拆分后的前端资源与交互：
- **网络与控制台**：捕获 `47` 条请求（含全部 `/kit/*`、`/app/*` 与 `/api/*`）均为 `HTTP 200 OK`，控制台 **`0` 报错**。
- **主题切换**：`#theme-preference` 在 `system → light → dark → system` 间切换时，画布底色按 `/kit/theme.css`（`#F5F6F7` / `#11171E`）实时生效。
- **全页面与弹窗**：`总览`、`模型库`、`厂商连接`（含「添加连接」弹窗加载 `31` 项厂商预设）、`请求记录`、`对话`、`接入 Agent` 全部渲染正常、无布局破损与脚本异常。
