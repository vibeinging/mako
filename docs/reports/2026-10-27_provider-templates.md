# 厂商模板与入口核对

日期：2026-10-27。用户请求：厂商模板多加一些。

## 变化

- 由原有 5 个预设扩为 25 个预设，另保留自定义厂商。按国内厂商、国际厂商、本机服务分组；同厂商的不同地区与套餐入口单独标注。
- 选择模板自动填写厂商名、Base URL 和协议，显示入口说明。连接名称、Key、启用状态和已有前缀不会因切换模板被覆盖。
- 百炼普通 API 与 Coding Plan、智谱普通 API 与 Coding Plan 分开，避免混用不同入口的 Key。本机 Ollama / LM Studio 提示先启动服务，并说明本机无鉴权时的占位 Key。
- `ui/providers.json` 是前后端共用清单，管理接口提供表单元数据，模型导入使用同一厂商别名前缀。原有厂商前缀保持不变；不重写已有连接、Key 或模型别名。
- 沿用中性 desktop-tool 设计与原生 select / optgroup，不增加 UI 库、外部字体或运行时依赖。

## 默认地址及依据

以下入口在实现时核对官方文档，仍可按地区、业务空间或厂商要求编辑。预设只提供入口，厂商返回的模型范围、权限和接口支持取决于具体连接；模型列表失败时保留手动添加。智谱 Coding Plan 的本模板适用 Chat Completions，Responses 需其单独入口。没有实现协议转换或额外厂商鉴权。

| 分组 | 模板 | 默认 Base URL | 协议 / 官方依据 |
| --- | --- | --- | --- |
| 国内厂商 | 百炼 · 中国内地 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | [OpenAI 兼容](https://help.aliyun.com/en/model-studio/base-url) |
| 国内厂商 | 百炼 · 新加坡 | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` | [OpenAI 兼容](https://help.aliyun.com/en/model-studio/base-url) |
| 国内厂商 | 百炼 · Coding Plan | `https://coding.dashscope.aliyuncs.com/v1` | [OpenAI 兼容](https://help.aliyun.com/zh/model-studio/coding-plan) |
| 国内厂商 | DeepSeek | `https://api.deepseek.com` | [OpenAI 兼容](https://api-docs.deepseek.com/) |
| 国内厂商 | Kimi · 月之暗面 | `https://api.moonshot.cn/v1` | [OpenAI 兼容](https://platform.kimi.com/docs/get-api-key) |
| 国内厂商 | 智谱 GLM · 通用 API | `https://open.bigmodel.cn/api/paas/v4` | [OpenAI 兼容](https://docs.bigmodel.cn/cn/guide/develop/openai/introduction) |
| 国内厂商 | 智谱 GLM · Coding Plan | `https://open.bigmodel.cn/api/coding/paas/v4` | [OpenAI 兼容](https://docs.bigmodel.cn/cn/coding-plan/quick-start) |
| 国内厂商 | 火山方舟 · 豆包 | `https://ark.cn-beijing.volces.com/api/v3` | [OpenAI 兼容](https://console.volcengine.com/ark/region:cn-beijing/docs/base-url-and-authentication) |
| 国内厂商 | 腾讯混元 | `https://api.hunyuan.cloud.tencent.com/v1` | [OpenAI 兼容](https://cloud.tencent.com/document/product/1729/111007) |
| 国内厂商 | 百度千帆 · 文心 | `https://qianfan.baidubce.com/v2` | [OpenAI 兼容](https://ai.baidu.com/ai-doc/WENXINWORKSHOP/2m3fihw8s) |
| 国内厂商 | MiniMax · 中国 | `https://api.minimax.cn/v1` | [OpenAI 兼容](https://platform.minimax.cn/docs/api-reference/text-openai-api) |
| 国内厂商 | 硅基流动 | `https://api.siliconflow.cn/v1` | [OpenAI 兼容](https://docs.siliconflow.cn/docs/api/chat-completions-post) |
| 国际厂商 | OpenAI | `https://api.openai.com/v1` | [OpenAI 兼容](https://platform.openai.com/docs/api-reference/introduction) |
| 国际厂商 | Anthropic · Claude | `https://api.anthropic.com/v1` | [Anthropic 原生](https://platform.claude.com/docs/en/api/overview) |
| 国际厂商 | Google · Gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | [OpenAI 兼容](https://ai.google.dev/gemini-api/docs/openai) |
| 国际厂商 | xAI · Grok | `https://api.x.ai/v1` | [OpenAI 兼容](https://docs.x.ai/overview) |
| 国际厂商 | OpenRouter | `https://openrouter.ai/api/v1` | [OpenAI 兼容](https://openrouter.ai/docs/quickstart) |
| 国际厂商 | Groq | `https://api.groq.com/openai/v1` | [OpenAI 兼容](https://console.groq.com/docs/openai) |
| 国际厂商 | Together AI | `https://api.together.ai/v1` | [OpenAI 兼容](https://docs.together.ai/docs/inference/openai-compatibility) |
| 国际厂商 | Fireworks AI | `https://api.fireworks.ai/inference/v1` | [OpenAI 兼容](https://docs.fireworks.ai/tools-sdks/openai-compatibility) |
| 国际厂商 | Mistral AI | `https://api.mistral.ai/v1` | [OpenAI 兼容](https://docs.mistral.ai/api) |
| 国际厂商 | NVIDIA · NIM | `https://integrate.api.nvidia.com/v1` | [OpenAI 兼容](https://docs.nvidia.com/openshell/dev/how-it-works/providers/overview) |
| 国际厂商 | Cerebras | `https://api.cerebras.ai/v1` | [OpenAI 兼容](https://inference-docs.cerebras.ai/resources/openai) |
| 本机服务 | Ollama · 本机 | `http://127.0.0.1:11434/v1` | [OpenAI 兼容](https://docs.ollama.com/api/openai-compatibility) |
| 本机服务 | LM Studio · 本机 | `http://127.0.0.1:1234/v1` | [OpenAI 兼容](https://lmstudio.ai/docs/developer/openai-compat) |

MiniMax 当前官方文档使用 `api.minimax.cn`，Together AI 使用 `api.together.ai`；以本次官方依据为准，未沿用旧地址。

## 验证边界

- 使用测试凭证的本地回归；未读取真实 Key，也未向真实厂商执行模型查询或付费推理。
- 测试、实际窗口验证与制品信息见下文。

## 实际检查与制品

- `GOTOOLCHAIN=go1.25.0 GOARCH=arm64 CGO_ENABLED=1 go test -race ./...`：25 个顶层用例通过。新增清单有效性、同厂商别名前缀一致、原有厂商前缀保留、管理接口目录及旧路由保留的回归。Darwin race 链接器既有 LC_DYSYMTAB 警告仍存在，退出码为 0。
- `go vet ./...` 与两个 JS 的 `node --check` 通过；原生构建、`codesign --verify --deep --strict`、`plutil -lint` 通过。
- macOS 实际窗口可见国内、国际、本机分组。通过键盘选择验证 Anthropic 原生协议、Gemini 兼容地址、Ollama / LM Studio 本机端口、百炼 Coding Plan 专用地址及说明；切换时连接名称与测试 Key 输入保留，测试输入随后取消，未保存或调用厂商。
- 默认个人 App 已更新并打开 v0.1.2。更新前后加密配置文件 SHA-256 完全一致，已保存连接和 Key 的保留状态通过管理接口核对。没有迁移、重命名或新增测试连接；用户未提交的自定义厂商名称也已恢复。
- `build/ModelDock.app`：7,183,885 bytes，约 6.85 MiB；ZIP：3,140,818 bytes，约 3.00 MiB。
- 制品：`dist/ModelDock-0.1.2-macos-arm64.zip`；SHA-256：`059635fe5a9bc7a48a1ee274d5bd329896d47ff0ba65fc8b7e1082dcb695eb3a`。
- 源码和文档未 commit、未 push；未进行真实厂商调用或其他架构验收。临时签名与最低系统版本的边界沿用初版记录。

## v0.1.3：Z.ai 与专属地址

用户反馈 Z.ai 缺失，并要求确认每个厂商的入口、支持专属业务空间与加速地址。于 2026-10-27 重新逐项打开原有 25 个预设对应的官方文档，核对默认域名、完整根路径和所选协议。新增 Z.ai 通用 API / Coding Plan Chat / Coding Plan Responses，以及国内智谱 Coding Plan Responses，当前共 29 个预设及自定义项。

确认范围是默认入口与协议的官方文档核对；没有逐厂商的有效凭证，也没有执行真实模型列表或付费推理。HTTP 端口能连接、文档可打开或本地模拟通过，不等于用户账号已开通对应模型。

### 地址行为

- Base URL 标明“可修改”，说明可以填专属业务空间、加速域名或代理完整根地址，不假定所有厂商都使用 `/v1`。
- 每个连接独立保存模板选择 `preset_id` 和实际 `base_url`。旧配置缺少此字段时按厂商、协议及地址识别；不迁移或修改旧文件。
- 编辑与重新打开不会用预设默认值覆盖自定义地址。切换模板时，空地址或原模板默认地址会跟随新模板；已填写的专属地址继续保留。
- 明确显示“使用自定义地址”，只有点击“使用模板地址”才恢复所选模板默认值。不会在后台重置用户地址。
- 模型列表与推理均使用该连接实际地址；百炼官方清单的既有路径适配只在识别出的同一官方域名上运行，不跨域发送 Key。
- 新增 `ui/provider-form.js` 共用选择与地址规则；没有新增前端运行库。沿用 desktop-tool 表单和原生选择器。

### 本次逐项核对表

以下 29 项均核对对应官方页面，核对日期同时记录在 `ui/providers.json` 的 `checked_at`。URL 去掉可选尾斜线；本机服务以 IPv4 回环地址对应官方 localhost 示例。

| 模板 | 默认 Base URL | 协议与依据 | 文档核对 |
| --- | --- | --- | --- |
| 百炼 · 中国内地 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | [OpenAI 兼容](https://help.aliyun.com/en/model-studio/base-url) | 2026-10-27 |
| 百炼 · 新加坡 | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` | [OpenAI 兼容](https://help.aliyun.com/en/model-studio/base-url) | 2026-10-27 |
| 百炼 · Coding Plan | `https://coding.dashscope.aliyuncs.com/v1` | [OpenAI 兼容](https://help.aliyun.com/zh/model-studio/coding-plan) | 2026-10-27 |
| DeepSeek | `https://api.deepseek.com` | [OpenAI 兼容](https://api-docs.deepseek.com/) | 2026-10-27 |
| Kimi · 月之暗面 | `https://api.moonshot.cn/v1` | [OpenAI 兼容](https://platform.kimi.com/docs/get-api-key) | 2026-10-27 |
| 智谱 GLM · 通用 API | `https://open.bigmodel.cn/api/paas/v4` | [OpenAI 兼容](https://docs.bigmodel.cn/cn/guide/develop/openai/introduction) | 2026-10-27 |
| 智谱 GLM · Coding Plan · Chat | `https://open.bigmodel.cn/api/coding/paas/v4` | [OpenAI 兼容](https://docs.bigmodel.cn/cn/coding-plan/tool/others) | 2026-10-27 |
| 智谱 GLM · Coding Plan · Responses | `https://open.bigmodel.cn/api/v1` | [OpenAI 兼容](https://docs.bigmodel.cn/cn/coding-plan/tool/others) | 2026-10-27 |
| 火山方舟 · 豆包 | `https://ark.cn-beijing.volces.com/api/v3` | [OpenAI 兼容](https://console.volcengine.com/ark/region:cn-beijing/docs/base-url-and-authentication) | 2026-10-27 |
| 腾讯混元 | `https://api.hunyuan.cloud.tencent.com/v1` | [OpenAI 兼容](https://cloud.tencent.com/document/product/1729/111007) | 2026-10-27 |
| 百度千帆 · 文心 | `https://qianfan.baidubce.com/v2` | [OpenAI 兼容](https://ai.baidu.com/ai-doc/WENXINWORKSHOP/2m3fihw8s) | 2026-10-27 |
| MiniMax · 中国 | `https://api.minimax.cn/v1` | [OpenAI 兼容](https://platform.minimax.cn/docs/api-reference/text-openai-api) | 2026-10-27 |
| 硅基流动 | `https://api.siliconflow.cn/v1` | [OpenAI 兼容](https://docs.siliconflow.cn/docs/api/chat-completions-post) | 2026-10-27 |
| Z.ai · 智谱海外 · 通用 API | `https://api.z.ai/api/paas/v4` | [OpenAI 兼容](https://docs.z.ai/guides/overview/quick-start) | 2026-10-27 |
| Z.ai · Coding Plan · Chat | `https://api.z.ai/api/coding/paas/v4` | [OpenAI 兼容](https://docs.z.ai/devpack/tool/others) | 2026-10-27 |
| Z.ai · Coding Plan · Responses | `https://api.z.ai/api/v1` | [OpenAI 兼容](https://docs.z.ai/devpack/tool/others) | 2026-10-27 |
| OpenAI | `https://api.openai.com/v1` | [OpenAI 兼容](https://developers.openai.com/api/reference/overview) | 2026-10-27 |
| Anthropic · Claude | `https://api.anthropic.com/v1` | [Anthropic 原生](https://platform.claude.com/docs/en/api/overview) | 2026-10-27 |
| Google · Gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | [OpenAI 兼容](https://ai.google.dev/gemini-api/docs/openai) | 2026-10-27 |
| xAI · Grok | `https://api.x.ai/v1` | [OpenAI 兼容](https://docs.x.ai/overview) | 2026-10-27 |
| OpenRouter | `https://openrouter.ai/api/v1` | [OpenAI 兼容](https://openrouter.ai/docs/quickstart) | 2026-10-27 |
| Groq | `https://api.groq.com/openai/v1` | [OpenAI 兼容](https://console.groq.com/docs/openai) | 2026-10-27 |
| Together AI | `https://api.together.ai/v1` | [OpenAI 兼容](https://docs.together.ai/docs/inference/openai-compatibility) | 2026-10-27 |
| Fireworks AI | `https://api.fireworks.ai/inference/v1` | [OpenAI 兼容](https://docs.fireworks.ai/tools-sdks/openai-compatibility) | 2026-10-27 |
| Mistral AI | `https://api.mistral.ai/v1` | [OpenAI 兼容](https://docs.mistral.ai/api) | 2026-10-27 |
| NVIDIA · NIM | `https://integrate.api.nvidia.com/v1` | [OpenAI 兼容](https://docs.nvidia.com/openshell/dev/how-it-works/providers/overview) | 2026-10-27 |
| Cerebras | `https://api.cerebras.ai/v1` | [OpenAI 兼容](https://inference-docs.cerebras.ai/resources/openai) | 2026-10-27 |
| Ollama · 本机 | `http://127.0.0.1:11434/v1` | [OpenAI 兼容](https://docs.ollama.com/api/openai-compatibility) | 2026-10-27 |
| LM Studio · 本机 | `http://127.0.0.1:1234/v1` | [OpenAI 兼容](https://lmstudio.ai/docs/developer/openai-compat) | 2026-10-27 |

智谱国内与 Z.ai 海外是不同域名的服务入口。二者官方 Coding Plan 文档分别列出 Chat Completions 与 Responses 的不同路径，因此按接口拆分模板；没有把 Chat 根地址套用到 Responses。Z.ai Key 类型与旧 Compatible Key 的计费差异以其 [API Key 管理说明](https://docs.z.ai/devpack/notice/api-key-management) 为准。模板选择不等于计费额度验证。

Anthropic 原模板根地址包含 `/v1`，因为本程序在根地址后拼接 `/messages`，对应官方完整路径 `/v1/messages`；不混用 SDK 的无版本根地址约定。没有新增未经确认的跨协议转换。

### 验证记录

- `go test -race ./...` 与 `go vet ./...` 通过。新增 OpenAI / Anthropic 两种协议下管理接口修改专属地址、保存后重开 Store、保留 Key / 模板 / 旧别名、实际列表请求与实际代理请求路径的回归，全部使用本地模拟服务。
- 两个 Node 测试通过：专属 URL 在切换模板时保留，默认 URL 正常跟随；自定义 URL 重新打开后保留准确模板，旧配置与已移除模板可回退识别。三个前端 JS 的语法检查通过。

- 本次共 26 个 Go 顶层用例通过，含两个专属地址协议子用例；另有 2 个 Node 测试。Darwin race 链接器既有警告未改变测试结果。
- 实际 macOS 窗口验证：Z.ai 标准 API / Coding Plan Chat / Coding Plan Responses 三个预设均能选择，分别显示对应根路径；填写 example.com 测试地址后切换模板仍保留；显式恢复默认值后再次切换，正常使用新模板默认地址。未保存测试连接、未发送外部请求。更新前原先未保存的 Kimi 模板选择已恢复。
- 已打开 v0.1.3；重启后管理接口返回 29 个有核对日期的预设，真实个人配置文件 SHA-256 与更新前完全一致。未读取真实 Key 明文，未用真实 Key 测试。

- 制品 `build/ModelDock.app`：7,200,301 bytes（6.87 MiB）；`dist/ModelDock-0.1.3-macos-arm64.zip`：3,141,607 bytes（3.00 MiB），SHA-256 `fea29eb16f085264511ba708980039f35c191565100e479de53011185c726382`。临时签名验证与 Info.plist 检查通过。未 commit、未 push。
