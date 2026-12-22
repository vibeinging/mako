# ModelDock v0.2 看板验收

日期：2026-10-27。用户已确认第一批看板，并明确不做余额。本次仅修改 `<repo-root>`，分支 `feature/modeldock-v1`；没有提交、推送或修改 Gateway / Server。

## 已实现

- 首页六项指标：厂商报告的 Token、预估费用、缓存命中率、请求次数 / HTTP 成功率、平均成功完成耗时、流式生成速度。
- 今天 / 近 7 天 / 近 30 天，连接与模型筛选；输入 / 输出堆叠趋势、费用 / 请求趋势、每日数据表；模型 / 连接 / 厂商排行。顶部与侧栏继续固定。
- Token 构成、缓存读取 / 写入、首次有效内容、首字节等待、失败 / 取消及估价覆盖。缓存与推理均为总量的子集，不重复相加。
- 单价表单按连接 + 上游模型保存每百万 Token 的输入 / 输出 / 缓存单价，支持 CNY 和 USD。允许免费金额 0；缺失必填、负数、非有限数值拒绝。费用采用调用开始时的价格，之后调整单价不会改写历史费用。单价没有默认厂商定价，需要用户填写。
- 汇总保留 90 个自然日，按 Asia/Shanghai 的日期聚合；近期明细最多 1,000 条。新增 `statistics.json` 与 `pricing.json`，均为本机 0600 文件。统计不依赖近期明细是否被裁剪。

## 采集与解释

OpenAI Chat / Responses / Embeddings 与 Anthropic Messages 使用各自的 usage 字段。SSE 按字节块增量观察，可跨读取边界、CRLF、多行 data；Anthropic 的 output_tokens 按累计值覆盖，不累加每个消息。普通响应及单个 SSE 事件最多观察 1 MiB，超限不影响转发，放弃对应统计；后续合法事件仍能恢复观察。

不增加自动重试，不改写流式响应，不强制给原请求增加 `include_usage`。接入指南的 Chat 流式示例明确请求该字段；厂商或调用方未提供完整用量时显示未知。未保存提示词、回复、工具正文、真实 Key 或 Authorization。

缓存命中率分母仅采用已报告缓存信息的输入量。Anthropic 输入归一为普通输入 + 缓存读 + 缓存写。输出速度为完整成功流的输出 Token /（结束时刻 - 首次有效正文、思考或工具参数时刻）；包含网络影响和非可见输出，是观测估计。首字节可能为角色块 / 心跳，不冒充首 Token。

估价只处理配置的 Token 单价；缺用量、缓存信息或所需缓存价格时保持未知。人民币和美元独立累加，不做汇率换算；套餐、折扣、阶梯、多模态及其他收费仍以厂商账单为准。余额、会话、工具执行时长及内部上下文拆分均未加入。

## 持久化与兼容

- 更新前的日志仅导入已有请求与耗时，不补造 Token 和费用。原配置不迁移、不重写；配置与加密凭证文件的更新前后 SHA-256 一致。
- 日志追加记录带递增序号。快照先保存序号水位，再裁剪日志；重启只重放水位之后的记录，避免重复统计。快照每 100 个新请求或新请求距离上次快照 5 秒时保存；正常关闭也保存。
- 进程异常退出可从追加日志恢复；每次请求并不 fsync，不承诺断电耐久性。汇总损坏时保留原文件并从近期日志恢复，持续提示较早统计可能缺失，不能伪装成完整历史。

## 验证

- `GOTOOLCHAIN=go1.25.0 GOARCH=arm64 CGO_ENABLED=1 go test -race ./...` 通过。新增测试覆盖 JSON / SSE 用量、累计输出、有效内容、未知 / 非法数值、观察上限、缓存子集、价格快照、免费与缺价、币种分离、筛选、90 天保留、旧日志、并发、超过 1,000 条明细的重启恢复、重复日志去重、损坏提示与正文不落盘。
- 原有流式及时刷新、取消、上游错误、重复 POST 不合并 / 不重试、项目凭证隔离、专属地址、管理鉴权及文件权限回归继续通过。新增代理测试逐字节比较原始 SSE，管理看板 / 单价接口要求管理会话。
- Go vet、JS 语法检查、macOS 构建、Info.plist、临时签名校验通过。Go race 链接器有既存 LC_DYSYMTAB 警告，退出码为 0。
- 隔离 Go 服务与真实 UI 使用模拟数据验证 7 / 30 天、厂商与连接筛选、排行切换、单价保存及历史费用保持、未知币种、最小 900×650 宽度与滚动顶部 top=0；无页面横向溢出，无控制台错误。模拟记录独立保存在忽略目录 `.local/dashboard-fixture/`，不注入用户数据。
- 真实 App v0.2.0 打开成功，保留 3 个厂商连接、3 个模型及 6 条旧请求。旧记录用量覆盖为 0，费用为空，界面显示未知；没有发出真实厂商推理请求。

本次厂商数据解析由官方文档与本地模拟验证，未宣称所有真实厂商的 usage 格式均完成付费调用验收。Apple Silicon 当前机器通过；最低 macOS 13 和其他架构未实机验证。稳定签名 / 公证仍未提供。

## 官方依据

- [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)：可选流式 usage 最终块，中断时可能缺失。
- [OpenAI Prompt Caching](https://developers.openai.com/api/docs/guides/prompt-caching)：输入中的缓存统计。
- [OpenAI Chat streaming events](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events)：流式结构与 usage。
- [Anthropic Streaming](https://platform.claude.com/docs/en/build-with-claude/streaming)：message_start / message_delta 用量及累计输出。
- [DeepSeek Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)：输入、输出、缓存命中及推理 Token。

## 制品

- App：`build/ModelDock.app`，磁盘占用约 7.0 MiB；压缩包：`dist/ModelDock-0.2.0-macos-arm64.zip`，约 3.0 MiB。
- ZIP SHA-256：`9011b0bd44891608313e5f3ad1afbb8cdc35b0a5d791da8f568cd32db0d915ec`。
- 原有配置和加密凭证指纹一致；第二次重启仍为 6 条旧请求，没有重复导入。
- 实际窗口截图保留在忽略目录 `.local/dashboard-native-0.2.0.png`；隔离测试服务在验收后关闭，用户的正常 App 继续运行。
