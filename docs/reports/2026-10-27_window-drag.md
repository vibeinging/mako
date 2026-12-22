# v0.1.4 窗口顶部拖动

日期：2026-10-27。用户反馈：顶部空白区无法拖动窗口。

## 原因与修复

原生窗口使用透明标题栏及 fullSizeContentView，WebView 占满窗口。页面顶部只是网页内容，没有启动 AppKit 窗口移动。

沿用 desktop-tool 布局，给顶部栏与品牌区域标记拖动范围。页面只发送区域与控件的矩形信息；原生透明视图在实际 mouseDown 中调用 NSWindow.performDrag(with:)，不从网页伪造事件。顶部按钮、原生红黄绿按钮和已打开的 dialog 排除在拖动范围外。页面布局、滚动、窗口尺寸及弹窗变化会更新范围，不锁死顶部按钮坐标。

透明拖动层不进入辅助功能树，避免挡住 WebView 控件的读取与点击。复制桥仍使用原有同源、主 frame 和内容大小限制；拖动桥同样验证来源、数量及有限坐标。没有改动模型转发、凭证存储或真实厂商配置。

## 验证

- 原生构建、JS 语法检查通过，现有 2 个厂商表单 Node 用例通过。本次没有更改 Go 逻辑，未重复执行完整代理回归。
- 使用同一 WindowDragSurface 的独立原生窗口和现有页面检查实际拖动，窗口移动事件记录了真实位置变化；测试窗口随后退出，没有保存测试连接。
- 原生 hitTest 检查通过：顶部与品牌可拖动，刷新按钮、普通页面、覆盖顶部的 dialog 不被拖动层截获；弹窗外剩余顶部仍可拖动。检查脚本位于忽略的 .local 目录，不作为产品运行依赖。
- 最终 ModelDock v0.1.4 原生窗口实际检查：顶部拖动操作完成；点击刷新触发页面重绘；拖动后侧栏“厂商连接”能打开对应页面，辅助功能树能读取控件。
- 用户最初有尚未保存的 Key 输入，因此先保留原窗口，待用户明确回复“已保存，可以重启”后再重启；对已保存配置做前后 SHA-256 比较，文件完全一致。没有读取真实 Key 明文，没有调用真实厂商进行测试。
- 尚未覆盖全部 macOS 版本、多显示器组合与全屏状态。未 commit、未 push。

## API 依据

- [Apple NSWindow.performDrag(with:)](https://developer.apple.com/documentation/appkit/nswindow/performdrag(with:))：使用触发拖动的鼠标按下事件。
- [Apple contentLayoutRect](https://developer.apple.com/documentation/appkit/nswindow/contentlayoutrect)：原生标题栏与完整内容视图的布局范围。

## 制品

已构建并打开 `build/ModelDock.app` v0.1.4；临时签名和 Info.plist 验证通过。ZIP：`dist/ModelDock-0.1.4-macos-arm64.zip`，3,148,815 bytes；SHA-256 `af004c87e3a529a847cf513efd09c57e1efee399e62bc9a4ac0cf5570017c9a2`。


## v0.1.5：滚动时保留顶部

用户要求页面滚动时顶部固定。顶部栏改为 sticky / top:0，保持在当前视口顶部；保留不透明面板背景和边框，以 z-index:4 覆盖滚动内容。侧栏原有 fixed 布局继续使用，弹窗保留浏览器 top layer，不被顶部遮挡。顶部自身禁止 flex 压缩，响应式高度规则继续生效。

本次只修改一条 CSS 布局规则与版本号，没有修改转发、凭证或原生拖动代码；原有 scroll / resize 监听继续同步窗口拖动区域。不新增依赖或低价值单元测试，验证以原生构建和实际窗口滚动为准。


### v0.1.5 验证结果

- 原生构建通过；默认 App 已打开并显示 v0.1.5，健康接口确认版本，已保存配置文件前后 SHA-256 一致。未调用任何真实厂商。
- 原生自动化本次获取窗口滚动控件遇到 AX / noWindowsAvailable 错误，因此没有将原生滚动操作计为通过。使用同一 HTML/CSS/JS 与空状态模拟管理接口，在隔离的本机 17425 端口进行浏览器布局验收；没有连接或修改个人配置。
- 1280×720 视口：页面 scrollY 从 0 到 551，顶部栏 top 始终为 0、bottom 为 65，侧栏 top 为 0；顶部刷新按钮位置的命中元素仍是 refresh。滚动后刷新点击成功，顶部仍为 0。已关闭隔离测试页并停止测试服务。
- 本次没有改变原生拖动代码，拖动与排除按钮的验收沿用 v0.1.4；未宣称新增全屏、多显示器或全部系统版本验收。

- v0.1.5 制品：`dist/ModelDock-0.1.5-macos-arm64.zip`，3,148,804 bytes，SHA-256 `cf92dadaf6569b0eebc69e8907af8951d44e61de7a0a323323c808a3fd0f058b`；临时签名与 Info.plist 检查通过。未 commit、未 push。
