# 内置聊天面板验收报告（v0.3.0）

日期：2026-12-16 · 模块：`internal/dock/chatstore.go`、`internal/dock/chatapi.go`、`ui/chat.js`、`ui/chat.css`

## 功能范围

- 侧边栏「对话」页：会话列表（新建 / 切换 / 两步删除）、模型选择器（仅 OpenAI 协议启用路由）、流式对话、图片输入（选择 / 粘贴 / 拖入，发送前缩略图）。
- 会话历史 SQLite 持久化：`~/Library/Application Support/ModelDock/chats.db`（0600、WAL、外键级联删除）。
- 多模态：用户消息按 OpenAI content-parts 原样透传（`image_url` base64 不落地改写）；助手回复含思考过程时单独存 `reasoning` 列，UI 折叠展示。
- 明确不做：系统提示词编辑、重生成 / 编辑消息、Anthropic 协议对话、导入导出。

## 设计要点

- **UI 不能直连 `/v1`**（该入口拒绝带 Origin 的浏览器请求），新增 `POST /api/chat` 服务端转发，鉴权与其它 `/api/*` 一致（Origin 校验 + Bearer 会话 token）。
- 转发不复用 `proxy()`（与 tracker/event 耦合），在 chatapi.go 内用 `s.Transport` + `newUsageObserver` + `observedBody` 独立实现：20 MB `MaxBytesReader`、Resolve 注入 Key、15 分钟超时、SSE 逐块 `ResponseController.Flush`。
- **服务端边流边收**：`chatCollector` 逐行解析 `data:` 事件累积 `delta.content` / `delta.reasoning_content`，流结束（含客户端取消的部分回复）由服务端落库，前端无需二次保存请求。
- 用户消息在转发前落库——上游失败时问题不丢，仅助手气泡显示错误且不入库。
- 每轮对话计入活动事件（Endpoint `/api/chat`，取消 / 错误 / 用量与费用口径同 `/v1`）。

## 存储

- 首个外部依赖 `github.com/mattn/go-sqlite3 v1.14.55`（cgo，build.sh 本就 CGO_ENABLED=1）。
- 表：`conversations(id,title,model_alias,created_at,updated_at)`、`messages(id,conversation_id,role,content,reasoning,created_at)`；content 列存 OpenAI 原始 JSON（字符串或 parts 数组），重放无损。
- 时间戳毫秒 + 进程内单调递增（`ChatStore.now()`），避免同毫秒写入导致排序退化。
- 标题 = 首条用户消息前 30 字（含 …）。

## 测试

- `chatstore_test.go`：CRUD、重开持久化、多模态 parts 往返、标题截断与排序、文件权限 0600。
- `chatapi_test.go`：401 / 存储禁用 503、会话 CRUD、流式透传 + parts 原样到达上游、首块即时刷出、客户端取消后部分回复落库 + cancelled 事件、别名与角色校验、Anthropic 拒绝、上游错误透传、非流式 JSON 回复、reasoning 收集。
- `GOARCH=arm64 CGO_ENABLED=1 go test -race ./...` 全绿；`go vet`、`gofmt`、`node --check` 通过。

## 用户反馈修复（同日第二、三轮）

1. **面板留白**：`calc(100vh - 208px)` 猜高度导致底部空白。改为 `main:has(.chat-layout)` 变 flex 容器 + `.chat-layout{flex:1}`，面板自动填满 topbar 与 footer 之间，任意窗口尺寸贴合。
2. **流式期间 markdown 不渲染**（用户截图反馈）：原实现流式中 `textContent` 原样追加、结束后才整体 md 重绘，长回复（本地 Qwen4 30–60 秒）全程显示 `**` 字面量。修复：流式增量走 120ms 节流的 `chatPaintStream()`，实时 md 渲染 + 尾部闪烁光标；首个 reasoning delta 到达时整泡重绘补挂载思考块；未闭合代码块降级为纯文本等待后续 chunk。历史加载路径经 DOM 实测正常（strong/ul 均渲染）。
3. **输入框交互**：Enter 在 WebKit 中文组词（keyCode 229）不误发；发送后焦点保持输入框；进入对话页自动打开最近会话。
4. **UI 缓存**：嵌入文件无 validator 头，`no-cache` 下 WKWebView 升级后仍可能用旧 JS（实测复现）。静态资源改 `Cache-Control: no-store`。
5. **安装位置**：App 正式副本在 `/Applications/ModelDock.app`，构建后以 `ditto` 同步并从该位置重启。

## 用户反馈修复（同日第四轮：输入框固定 + 性能）

1. **输入框随内容漂移**（用户："输入框不应该固定吗"）：`main` 原为内容自适应高度，消息多时 composer 被顶出视口。修复：`.main-shell:has(.chat-layout){height:100vh}` 把 shell 从 `min-height` 收紧为严格视口高度，`main` 与 `.chat-layout` 以 `min-height:0` flex 链下传，仅 `.chat-scroll` 内部滚动。
2. **长对话页面卡顿**（用户："页面有些卡啊"），三处根因分别处理：
   - app.js 轮询 `render()` 每次整体重建 `#main`，聊天页每个气泡中途被反复重建——加 `skipMain` 守卫（chat 视图且已挂载时跳过 innerHTML 重写与焦点恢复）。
   - 输入框 autosize 在每个 input 事件同步读写布局——包进 `requestAnimationFrame` 合并。
   - 流式重渲染对全文重跑 markdown——节流延迟随回复长度自适应（>16000 字 800ms、>4000 字 400ms、否则 120ms）。
3. 浏览器回归（IAB 实测，注入 50 条长消息）：整页文档高度 == 视口（655px==655px，`scrollY` 恒 0）、composer 底缘 576 ≤ 视口 655 固定在位、消息区 `scrollHeight > clientHeight` 内部滚动、跨 2.6s 多个轮询周期气泡节点 `isConnected` 且同节点存活（守卫生效）；测试后假消息已清理。
4. 调试备注：同 hash 的 goto 不重载文档，WKWebView 内旧 JS/CSS 会滞留——IAB 验证必须先 `about:blank` 再跳回（产品侧已由静态资源 `no-store` 根治，仅影响调试路径）。

## 真机验收（本地 Ollama，与模拟测试分开记录）

| 项目 | 结果 |
| --- | --- |
| `/health` 报告 0.3.0 | ✅ |
| `GET /api/chats` 空列表、`POST` 建会话 | ✅ |
| `ollama/local/qwen4:35b-a3b-uncensored` 流式一轮，SSE 逐块到 `data: [DONE]` | ✅ |
| 消息落库：用户消息 + 助手正文 + reasoning 分列 | ✅ |
| 标题自动派生、`model_alias` 记录 | ✅ |
| 重启 App 后会话仍在 | ✅ |
| `/chat.js` `/chat.css` 由嵌入 FS 正常服务 | ✅ |
| 删除会话后列表清空 | ✅ |
| 测试会话已清理 | ✅ |

UI 肉眼验收（对话交互、图片粘贴）待用户在 App 内确认；预期纯文本模型收到图片时返回上游错误并在气泡展示（设计如此，不做能力探测）。

## 开源借鉴

- [quikchat](https://github.com/deftio/quikchat)（BSD-2-Clause）：借鉴其 sanitize→format 顺序（先转义再做 markdown 转换）、流式打字指示器与 historyGet 的 OpenAI 消息形态。未复制其代码，界面按 ModelDock 设计系统原生实现。
