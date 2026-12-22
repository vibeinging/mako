---
name: modeldock
description: 使用本机 ModelDock（模型坞）查询模型，按厂商和连接选择模型，为自己的 Agent 配置或切换本地模型入口。用户要用模型坞测试 Agent、查询可用模型或了解配置、看板和主题用法时使用。
---

# ModelDock · 模型坞

## 本机入口

- App：`/Applications/ModelDock.app`
- CLI：`/Applications/ModelDock.app/Contents/MacOS/modeldock-service`
- 模型入口：`http://127.0.0.1:17321`，仅供这台 Mac 上的进程使用。远端执行环境的 `127.0.0.1` 不指向这台 Mac。

## 选择模型并接入 Agent

1. 先执行 CLI 的 `models` 读取已启用的真实模型目录。App 未运行时，使用可用的原生应用工具打开上述 App，再查询；无法操作原生 App 时说明需要先打开。解释用法、查询目录本身不需要发送推理请求。
2. 将用户指定的厂商、连接、模型与目录对应，再用 `resolve` 获取唯一配置。目录中的 `project` 是用户取的“连接名称”，不是厂商后台的项目 ID；`id` 是本地完整模型别名，`upstream_model` 是厂商模型 ID。多个候选时列出候选供用户选择；没有匹配时检查连接 / 模型是否已添加并启用，保留用户指定的模型，不猜选或换成别的模型。
3. 核对目标 Agent 项目的 `AGENTS.md`、已有改动及实际读取的模型配置。使用解析出的本地入口、完整别名和占位 Key `modeldock-local`，按该项目的配置方式最小修改。保留包含 `/` 等字符的完整别名，不把显示名称或上游模型 ID 当作本地别名。
4. 按协议接入：`protocol=openai` 使用返回的 `base_url`（含 `/v1`）；`protocol=anthropic` 使用 `anthropic_base_url`（不含 `/v1`）与 Messages。当 Anthropic 客户端（如 Claude Code）通过 `/v1/messages` 调用 `protocol=openai` 路由（含 `ModelDock Native` 本机 Metal 模型）时，ModelDock 会自动完成流式与非流式跨协议桥接（含思考流与工具调用）。Chat 与 Responses 不自动互转；所选模型是否支持目标接口、流式或工具调用仍需按实际能力验证。
5. 只有需要生成独立接入文件时使用 `connect`。它生成 `.env.modeldock` 和 `modeldock.json`，不覆盖已有文件；按目标项目的加载方式接入，运行中的 Agent 需要重新加载配置。环境变量名称是否有效由目标框架决定，不能只创建文件便宣称接入成功。
6. 用户已要求测试时，沿用该范围完成必要的实际测试，模型调用可能产生厂商费用。报告选中的厂商 / 连接 / 模型、修改位置及验证结果；区分模拟、真实模型请求与完整 Agent 任务，不把 HTTP 成功当成任务完成。

```bash
CLI=/Applications/ModelDock.app/Contents/MacOS/modeldock-service
"$CLI" models
"$CLI" resolve 百炼 项目1 deepseek
"$CLI" resolve '从目录选出的完整模型别名'
"$CLI" connect --route '从目录选出的完整模型别名' --dir '/目标/Agent项目'
```

以上是命令语法示例；厂商、连接与别名以实时目录为准。优先使用已有 CLI 或已配置的 MCP，查询与接入无需读取真实 Key、钥匙串或管理会话文件。用户配置厂商凭证时在 App 中完成；接入文件只写本地占位 Key。

## 说明 App 用法或排查接入

需要添加连接、获取厂商模型列表、使用看板 / 主题、查看协议示例或排查连接时，阅读 [使用说明](references/usage.md)。不要为普通模型选择默认加载全部说明。

MCP 可选：CLI 的 `mcp` 子命令提供 stdio `list_models`、`resolve_model`。已有工具时直接使用；用户只要求添加 skill 时，无需另行修改 MCP 客户端配置。

可直接响应的例子：

- “用模型坞里百炼项目1的 DeepSeek 测试这个 Agent。”
- “列出模型坞里能用的模型。”
- “把当前项目切换到模型坞里的 Z.ai 模型。”
- “模型坞的单价、Token 统计和明暗主题怎么用？”
