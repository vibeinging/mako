# ModelDock 全局 Skill

日期：2026-10-28。用户要求提供全局 skill 说明 ModelDock 的使用方法。

## 变更

原有全局入口 `~/.codex/skills/modeldock` 已是指向项目 `skills/modeldock` 的符号链接，并出现在本会话可用技能清单。本次沿用本机已有入口，更新同一份源文件，没有创建同名副本或修改其他全局技能 / MCP 配置。

- `SKILL.md`：补充实时目录查询、厂商 / 连接 / 上游模型 / 本地别名区分、唯一匹配、按目标项目接入、OpenAI / Anthropic 地址差异和实际测试边界。全局调用名仍为 `$modeldock`。
- `references/usage.md`：按需读取的 App 配置、模型清单、接入示例、看板 / 单价 / 未知用量、明暗主题、常见问题及可选 MCP 说明。
- `agents/openai.yaml`：增加技能显示名称和简短介绍，保留默认自动选择；MCP 不是使用本技能的前置条件。
- README 更新全局入口与调用示例。

没有读取真实厂商 Key、管理会话文件或钥匙串。没有修改 App 源码、厂商配置、单价、主题偏好、实际 Agent 项目或模型转发，也不需要重新打包 App。

## 验证

- skill-creator 的 `quick_validate.py` 通过；全局符号链接、相对引用和 UI 元数据有效。
- 从 `/tmp` 调用绝对路径 CLI：读取 3 个当前已启用模型，分别按准确别名解析成功；仅返回本地入口与占位 Key。
- 临时目录执行 `connect`，两份文件为 0600；再次执行明确拒绝覆盖，已有文件指纹保持一致。临时目录在验证后自动清理，没有使用真实 Agent 项目。
- MCP stdio 的工具清单及 `resolve_model` 精确解析通过，没有添加全局 MCP 服务。
- 本次所有运行检查只访问本地模型目录 / 解析和临时文件，真实厂商推理调用数为 0。没有提交或推送。

## 使用

在任意项目中明确调用：`$modeldock 使用百炼项目1的 DeepSeek 测试当前 Agent`。也可使用“模型坞里有哪些可用模型”“把当前项目切到模型坞里的指定模型”“模型坞的单价和主题怎么用”等描述。这里的项目 / 模型名称是示例，实际选择以实时目录为准。

本次使用 skill-creator，并核对 [OpenAI 官方 Skill 文档](https://learn.chatgpt.com/docs/build-skills) 的 SKILL.md、符号链接与可选界面元数据约定。当前会话沿用已被发现的 `~/.codex/skills` 入口；未将本机全局目录布局作为所有 Codex 环境的统一约定。技能列表的 UI 热更新未单独重启 Codex 验收。
