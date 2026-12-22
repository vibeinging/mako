# ModelDock v0.1 验收记录

以下为 v0.1.0 初版交付快照。后续 v0.1.1 的连接流程、小眼睛与模型清单选择见 [更新验收记录](2026-10-27_connection-picker.md)。

日期：2026-10-27。环境：Apple Silicon、macOS 26.3.1、Go 1.25.0、Swift 6.3.3。范围：本机个人工具第一版，无外部部署。

## 交付

- 项目：`<repo-root>`。
- 分支：`feature/modeldock-v1`，新建 Git 仓库，未 commit、未 push。
- App：`build/ModelDock.app`。最终逻辑文件总量 7,134,589 bytes，约 6.80 MiB。
- 压缩包：`dist/ModelDock-0.1.0-macos-arm64.zip`，3,116,513 bytes，约 2.97 MiB。
- ZIP SHA-256：`f00030cec1608c6a87159f6db9bb1e109a8564f4e26624c7f67682825f713a13`。
- macOS 本地临时签名；`codesign --verify --deep --strict` 通过。不是开发者签名、公证或外部分发验收。
- 当前默认个人配置为空，App 已打开，`/health` 返回 0.1.0，`models` 返回空数组。模拟账号与请求仅保留在忽略的 `.local/acceptance` 中，没有写进默认个人配置。
- Codex 技能已校验，并以符号链接安装到 `~/.codex/skills/modeldock`。新会话发现技能后可通过 `$modeldock` 使用；当前会话可直接读仓库内技能。

## 实现结果

Go 标准库转发服务、AppKit/WKWebView 原生窗口、菜单栏、静态界面，无 Electron、Node 运行时或第三方 Go 模块。支持厂商项目及 Key 管理、模型别名管理与启停、OpenAI 兼容 Chat/Responses/Embeddings、Anthropic 原生 Messages/Token Count、流式响应、CLI、只读 MCP 查询、独立项目配置生成。

已提供真实请求的基础看板：可用模型、近 24 小时请求数、HTTP 传输成功率、平均完成耗时、每小时请求活动。保留最近 1,000 条元数据；文件定期压缩，磁盘短期最多约 1,499 条。未采集费用与 token，界面不显示伪造数值。

UI 使用 `product-ui-design` 的 `desktop-tool` 场景与共享中性 tokens。实际原生窗口截图检查为 1280×850；检查了空状态、添加项目、创建模型、中文名称、编辑保留已有 Key、列表、请求记录、复制成功、弹窗取消及焦点回归。启用了 WebKit 官方 `tabFocusesLinks`，但未将此次检查称为完整键盘/读屏认证。未完成最小窗口、200% 放大、移动端与所有长文本组合的逐项验收。

## 回归检查

`GOARCH=arm64 CGO_ENABLED=1 go test -race ./...`：14 项测试通过（13 项代理/配置/记录，1 项加密）；`go vet ./...` 与 `node --check ui/app.js` 通过。Go 1.25.0 的 race 构建产生 Darwin 链接器 LC_DYSYMTAB 警告，测试退出码仍为 0；普通 App 构建没有该警告。

覆盖内容：

- 同名上游模型在不同项目下使用准确的项目 Key；入站 Cookie、其他鉴权与私密头不传给上游。
- SSE 首段及时到达，客户端取消传播到上游；未完成流不会计为成功。
- 429 等上游错误状态与响应透传，不自动重试。20 个并发独立请求对应 20 次上游调用与 20 条记录。
- OpenAI/Anthropic 协议不匹配拒绝；原生 Anthropic 鉴权；Responses/Embeddings 与未知 JSON 字段保留。
- 管理会话鉴权、浏览器 Origin/Fetch Metadata 与固定 Host 检查；公共模型目录和管理状态不暴露真实 Key 或密文。
- 禁用项目/模型、重复别名、无效 URL、16 MB 请求上限、空 Key 保留旧值、删除项目清理关联模型。
- 加密配置重启恢复、0600/0700 权限、篡改密文与错误主密钥拒绝、磁盘写入失败时内存配置回滚。
- 请求元数据保留上限和重启恢复；管理测试接口需会话，并通过正常路由实际发送请求。

## 本地端到端与性能

独立数据目录 `.local/acceptance`，Python 模拟上游仅监听 `127.0.0.1:17400`。在真实原生界面创建含“项目1 / 本地模拟”的厂商项目与模型，保存测试专用假 Key。通过 App 服务真正调用 macOS Keychain 创建/读取主密钥，AES-GCM 解密后向本地上游注入测试凭证。配置文件、管理 API、Agent 文件均不含测试 Key 明文。

`scripts/acceptance.py` 通过 CLI 目录、中文项目匹配、不唯一匹配拒绝、项目文件创建与拒绝覆盖、MCP initialize/tools/list/tools/call、SSE、并发、日志不含提示词检查。重启原生 App 与服务后重新通过，证明配置、Key 与活动记录可恢复。另调用 `/api/probe` 返回 `ok=true, status=200`。

结果见 [结构化证据](2026-10-27_local-acceptance.json)：本机模拟环境、连接预热后，各 50 次串行样本，8 个线程发 80 个并发请求。

| 指标 | 实测 |
| --- | --- |
| 直连模拟上游 p50 | 0.246 ms |
| 经 ModelDock p50 | 0.293 ms |
| 经 ModelDock p95 | 0.428 ms |
| 80 个并发请求总耗时 | 0.019 s |
| 此短样本观察吞吐 | 约 4,298 请求/秒 |

这些数字只描述本机短时模拟请求，包含 Python 客户端与模拟服务、连接、JSON 和记录开销；不是厂商延迟、长期吞吐承诺或模型能力验收。测试未调用真实百炼/DeepSeek/OpenAI/Anthropic 服务，未产生模型费用。窗口与服务 RSS 还会受系统 WebKit 与检查工具影响，此次不报告不完整的进程内存合计。

## 修复与已知边界

打包初次验证发现默认 macOS 文件系统不区分大小写，原生 `ModelDock` 和后端 `modeldock` 发生覆盖并重复启动。所有该次测试进程已停止；后端改名为 `modeldock-service`，构建时运行 `version` 校验，原生进程收到服务参数时立即以 2 退出。最终构建已实际验证该保护，当前只有一个窗口进程和一个服务进程。

第一版不含跨协议转换、自动备用切换、模型能力自动发现、预算上限、云同步、开机自启、稳定签名、公证与自动更新。Responses 存储接口、图像/音频/实时接口尚未接入。MCP 提供只读目录与解析，目标 Agent 的具体配置适配由 Codex 按该项目规则执行，不宣称已适配所有 Agent。

真实厂商 Key 和真实 Agent 调用仍待用户配置后验收。没有读取其他项目中的 Key，也没有修改 其他独立业务仓库 的源码、配置和账本。

参考：[Magpie](https://github.com/yetone/magpie)、[Go ReverseProxy](https://github.com/golang/go/blob/master/src/net/http/httputil/reverseproxy.go)、[百炼官方说明](https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope)、[DeepSeek 官方入口](https://api-docs.deepseek.com/)、[WebKit 键盘焦点属性](https://developer.apple.com/documentation/webkit/wkpreferences/tabfocuseslinks)。
