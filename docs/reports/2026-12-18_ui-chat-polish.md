# ModelDock UI 与对话体验优化报告（v0.3.0）

日期：2026-12-18 · 范围：`ui/chat.js`、`ui/chat.css`、`ui/app.js`、`ui/style.css`、`ui/dashboard.css`、`ui/appearance.css`、`ui/index.html`、`internal/dock/chatstore.go`、`internal/dock/chatapi.go`、`internal/dock/server.go`、`macos/ModelDock.swift`、`macos/Info.plist`

## 发现与修复的核心问题

### 对话模块（Chat）
1. **后台轮询重建整页 DOM（严重缺陷）**：`app.js` 原 `skipMain` 守卫读取了不存在的 `ModelDockChat.loaded`（实际在模块私有 `Chat.loaded`），导致每 5 秒轮询或窗口聚焦时直接覆盖 `#main.innerHTML`，打断输入、IME 组词、选区、滚动位置与思考块展开状态。已改为暴露 `ModelDockChat.isMounted()` + `onStateUpdate()` 增量同步模型下拉与控件状态。
2. **整页重绘导致输入与滚动丢失**：流式首个思考分片到达及生成结束时原逻辑调用 `chatRepaint()` 重建整个对话视图，并强行滚动到底部。已重构为局部 DOM 更新（仅更新消息流、思考块、底部按钮或会话列表），不触碰 `#chat-input`；同时追踪用户上滚状态，提供悬浮「回到底部」按钮。
3. **Markdown 渲染缺失与错误**：原实现所有标题均渲染为 `<h5>`、有序列表误渲染为 `<ul>`、不支持表格 / 引用 / 分隔线 / 斜体 / 删除线、空白行插入多余 `<br>`、行内代码内的 `**` 会被误加粗。已重写为严格「先转义后格式化」解析器，先隔离行内代码 span，再处理链接（仅 `http/https`）、加粗、斜体、删除线、多级标题、有序/无序列表、引用、GFM 表格（含对齐与横向滚动）、分隔线及流式未闭合代码块。
4. **思考过程（Reasoning）体验**：思考块改为卡片式折叠面板，思考期间显示状态点与实时计时、内部自动跟随滚动，进入正文输出后自动平滑收起（若用户手动切换则尊重用户操作），且不再在思考阶段残留空正文闪烁光标。
5. **交互与布局完善**：
   - 对话页采用全视口贴边分栏布局（隐藏冗余页脚与外边距），新增可持久化折叠/展开的对话侧栏按钮与居中舒适阅读宽度（`820px`）。
   - 延迟创建新会话：点击「新对话」（或 `⌘N`）进入空白草稿态，首条消息发送时再落库，避免产生大量空白「新对话」。
   - 新增对话搜索、双击/按钮内联重命名（`PATCH /api/chats/{id}`）、按「厂商 / 连接」分组的模型选择器（切换同步保存至当前会话）。
   - 修复嵌套 `<button>` 非法 HTML 与删除确认遮挡标题问题；统一卡片式输入栏、按钮禁用态、拖拽图片遮罩与点击查看大图（`<dialog>` lightbox）。
   - 新增消息级操作：复制 Markdown 原文、代码块复制即时「已复制 ✓」反馈、失败卡片「重试」（`retry: true` 复用已落库用户消息不重复入库）、末条助手回复「重新生成」（`regenerate: true` 替换末条助手回复），以及无内容提前停止时自动清理空气泡。
   - 修复 `chatRefreshListOnly()` 对 `textContent` 二次 `h()` 转义及首句后顶部标题不更新的问题。

### 全局桌面 UI 与交互
1. **禁用按钮光标与样式**：修复 `style.css` 全局 `button:disabled { cursor: wait }` 误显等待光标，以及 `.button.primary` 覆盖禁用态样式的问题；改用 `cursor: not-allowed` 与清晰的禁用外观。
2. **字号可读性提升**：沿用共享 `theme.css` 中性色阶与系统字体，消除全站与总览看板中难以辨认的 `8px–10px` 极小字号（辅助标签/表头提升至 `11px–12px`，正文与控件提升至 `12.5px–14px`）。
3. **macOS 桌面细节**：增加侧边栏顶部留白以避让 macOS 红绿灯按钮，收紧顶栏高度至 `54px`，柔和默认控件边框并加强悬停/聚焦反馈，修正主题切换器焦点框与图标间距；模型库为已启用的 OpenAI 兼容模型增加「开始对话」一键入口；顶栏刷新按钮增加旋转状态反馈；同步版本号至 `0.3.0`。

## 验证记录（本地模拟与单元测试，未调用真实厂商模型）

| 验证项 | 结果 | 说明 |
| --- | --- | --- |
| JS 语法检查（`node --check ui/*.js`） | 通过 | 全部前端脚本无语法错误 |
| Node 单元测试（`node --test scripts/*.test.cjs`） | 通过（11/11） | 含新增 `scripts/chat-markdown.test.cjs` 4 项（XSS 拦截、行内代码保护、表格/列表/引用/代码块、未闭合流式代码块） |
| Go 格式化与静态检查（`gofmt`、`go vet ./...`） | 通过 | 无告警 |
| Go 竞态测试（`CGO_ENABLED=1 go test -race ./...`） | 通过 | 含新增 `TestChatStoreUpdateAndRetry`、`TestChatUpdateRetryAndRegenerate`（校验 `PATCH` 鉴权隔离、重命名、失败重试不重复用户消息、重新生成替换末条回复） |
| macOS 应用构建与临时签名（`scripts/build.sh`） | 通过 | 产出 `build/ModelDock.app`（8.8M） |
| 隔离本地预览浏览器验收（`1280×820`） | 通过 | 零控制台错误；验证总览浅色、模型库快捷对话入口、对话视口锁定（页脚隐藏、无外层滚动）、Markdown 表格/代码/引用/列表、流式与思考块自动折叠、模拟 502 后点击重试无重复用户消息、内联重命名、侧栏收起/展开、新对话不落库与模板仅填充不自动发送、深色模式视觉对比 |

> 注：本次验收全部基于本地模拟服务与单元测试，未调用真实外部模型厂商，也未修改运行中的 `/Applications/ModelDock.app` 及个人配置文件。
