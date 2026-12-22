# ModelDock v0.2.1 明暗主题验收

日期：2026-10-27。用户要求明暗主题；只修改 ModelDock，沿用 desktop-tool 中性设计。没有 commit / push，没有修改 Gateway / Server，没有调用真实厂商推理。

## 实现

- 右上角“界面主题”：跟随系统 / 浅色 / 深色，默认跟随系统。主题在页面首次渲染前设置；模式、元数据 color-scheme 和原生表单控件一致。
- 浏览器偏好保存在本机 localStorage；原生 App 另存 UserDefaults，并在文档启动时注入。原生保存值优先，正常刷新 / 重启保留。系统模式监听媒体查询，手动模式不被系统变化覆盖。
- NSApplication.appearance 负责原生窗口、菜单、弹窗的系统外观；窗口底色及 WebView 滚动边界底色同步。恢复系统时清除强制外观，用原生返回的实际模式纠正旧媒体查询；过期的异步回复不能覆盖后来的选择。
- 沿用共享 theme.css 的浅深 surface / text / action / status 映射，没有编辑共享生成资产。ModelDock 的图表、阴影、遮罩统一扩展为 appearance.css 中的语义别名。深色图表输入 / 输出对面板的平面色对比度约为 9.43 / 3.18，不代表全站可访问性认证。
- 模式切换期间暂停悬停过渡，避免文字与背景短暂使用不同模式。切换只更新主题属性，保留页面、筛选和表单内容。补充数据表格内部横向滚动。
- 不增加框架、图表库、字体、数据库、主题 API 或后台任务。没有改动模型转发、用量采集、单价或 Key 存储。

## 验证

- Node 行为检查 5 项通过：首屏与保存优先级、手动选择 / 系统变化、本地存储失败、原生回复 / 竞态、跨页面偏好同步。媒体查询的系统变化分支采用模拟事件验证，没有更改电脑的全局外观设置。
- Go 测试、Go vet、JS 语法、Swift macOS 13 目标类型检查、实际构建、Info.plist 和临时签名验证通过。本次不改代理逻辑，没有额外执行付费模型验收。
- 隔离页面中验证浅 / 深切换、刷新保留、看板 / 图表 / 厂商表单 / 单价弹窗。最终版本没有控制台错误；900×650 时页面宽度仍为 900，主题选择器可达；临时视口覆盖已恢复。
- 实际 macOS App 验证系统模式 → 手动浅色 → 深色，原生选择菜单、窗口与页面一致。深色下正常退出后重开，仍选中深色；再次从浅色切回系统，正确恢复本机当前的深色系统外观。
- 验收完成恢复为“跟随系统”，正常 App 保持运行。3 个厂商连接、3 个模型、6 条近期请求保留，config.json 加密配置的更新前后 SHA-256 一致。没有填写真实 API Key、发送模型测试请求或修改原有单价。

实际窗口预览保留在忽略目录：`.local/appearance-light-0.2.1.png`、`.local/appearance-dark-0.2.1.png`。隔离数据未写入个人配置。未做最低系统版本实机、其他架构或完整读屏审计。

## 制品

- `build/ModelDock.app` 约 7.0 MiB，`dist/ModelDock-0.2.1-macos-arm64.zip` 约 3.0 MiB。
- ZIP SHA-256：`895668f1671b5027f7f30e6103465e1c01a5186bc3fc9df8cb20573ef8e758eb`。仍使用本机临时签名，稳定签名 / 公证不在本次范围。

## 官方依据

通过 Context7 查询 Apple 官方 AppKit / WebKit 文档：

- [NSApplication appearance](https://developer.apple.com/documentation/appkit/nsapplication/appearance)：nil 跟随系统，显式指定 Aqua / Dark Aqua。
- [NSApplication effectiveAppearance](https://developer.apple.com/documentation/appkit/nsapplication/effectiveappearance)：当前生效的外观。
- [WKUserScript](https://developer.apple.com/documentation/webkit/wkuserscript)：文档启动时注入已保存偏好。
- [WKWebView underPageBackgroundColor](https://developer.apple.com/documentation/webkit/wkwebview/underpagebackgroundcolor)：WebView 底色和滚动边界。
