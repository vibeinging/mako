# 腾讯 TokenHub 连接诊断

日期：2026-10-27。用户反馈腾讯连接测试失败，后续确认“可以了”。

## 原因

使用的服务实际是腾讯 TokenHub，Base URL 为 `https://tokenhub.tencentmaas.com/v1`。原上游模型填写 `deepseek-flash`，厂商推理返回 HTTP 400、错误码 `400004`，说明该模型或服务 ID 不存在。

通过 ModelDock 本地管理接口查询厂商模型清单成功，清单含 `deepseek/deepseek-flash`，不含无前缀的 `deepseek-flash`。这是不同厂商模型 ID 不一致造成的配置问题，不能直接照搬 DeepSeek 官方平台的 ID。没有读取或导出真实 Key。

## 结果

用户自行修正后表示已可用。随后只读取本地保存配置和请求元数据，确认上游 ID 已变为 `deepseek/deepseek-flash`，本地别名保持原值，最新请求 HTTP 200 / success。没有再修改连接，也没有追加付费测试；不把这条短请求通过称为完整 Agent 验收。

本次诊断发起了一次厂商模型列表查询和一次原错误配置的短请求复现。未更改源码、模板、Base URL 或 Key，未 commit、未 push。本文不记录 Key、请求正文、回复正文或真实连接名称。

## 官方依据

- [TokenHub API 使用说明](https://cloud.tencent.com/document/product/1823/130078)：模型清单接口返回的 ID 用于推理参数。
- [TokenHub DeepSeek 调用指南](https://cloud.tencent.com/document/product/1823/132248)：原厂直供 Flash 模型的 `deepseek/deepseek-flash` ID。
