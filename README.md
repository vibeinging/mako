# ModelDock · 模型坞

**macOS 原生个人 AI 模型工作台 + 纯手写 Apple Silicon Metal 4 无损推测推理引擎**

> **Native macOS AI Model Gateway & Pure Apple Silicon Metal 4 Lossless Speculative Inference Engine** — A `~10 MB` native AppKit/WebKit + Go + C++20/Metal application that gives all your coding agents (Claude Code, Codex, Cursor, OpenAI/Anthropic SDKs, MCP) one fixed local endpoint (`127.0.0.1:17321`), macOS Keychain AES-GCM credential isolation, cross-protocol Anthropic `/v1/messages` ↔ OpenAI bridging, and a zero-dependency native Metal inference engine that reads local Ollama / LM Studio GGUF weights with zero file duplication and beats local Ollama by **+23% to +56.5%** via 100% mathematically lossless speculative decoding.

[![Platform](https://img.shields.io/badge/platform-macOS%2013%2B%20Apple%20Silicon-111111?style=flat-square)](https://developer.apple.com/metal/)
[![Engine](https://img.shields.io/badge/engine-Pure%20Metal%204%20%2F%20C%2B%2B20-0a66c2?style=flat-square)](#原生-metal-4-推理引擎核心突破)
[![Gateway](https://img.shields.io/badge/gateway-Go%20%2B%20AppKit%2FWebKit-00add8?style=flat-square)](#个人-ai-agent-统一本机网关)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea043?style=flat-square)](LICENSE)
[![Release](https://img.shields.io/badge/release-v0.4.0-111111?style=flat-square)](https://github.com/vibeinging/modeldock/releases/tag/v0.4.0)

---

## 界面预览

> 以下截图均基于本地合成演示数据渲染（不涉及任何真实用户密钥或对话记录），展示内置流式对话（`<think>` 折叠、原生 Metal 驻留状态与速度遥测）以及浅色 / 深色双主题总览看板。

![ModelDock 原生 Metal 4 对话工作台](docs/assets/chat-native.png)

<details open>
<summary>总览看板（浅色 / 深色主题随 macOS 自动切换）</summary>

| 浅色主题（Light） | 深色主题（Dark） |
| :---: | :---: |
| ![总览看板浅色主题](docs/assets/overview-light.png) | ![总览看板深色主题](docs/assets/overview-dark.png) |

</details>

---

## 为什么做 ModelDock？

日常在 Mac 上同时开发多个 AI Agent（Claude Code、Codex、Cursor、自研脚本）并运行本地大模型时，常见四个痛点：

1. **API Key 四处散落**：每个仓库都要填 `.env`，同一厂商多个项目 / 套餐（普通 API、Coding Plan、区域空间）容易串 Key 或意外泄漏进 Git / Agent 上下文。
2. **协议割裂**：Claude Code 只认 Anthropic `/v1/messages`，而大多数本地模型和国内厂商只提供 OpenAI `/v1/chat/completions`。
3. **本地大模型吃不满 Apple Silicon 带宽，且磁盘与内存浪费严重**：传统本机推理框架常需要重复导入数十 GB 权重；像 `Qwen4-35B-A3B` 这样带有 `13.11 GiB` 逐层词嵌入（PLE）的新型混合架构模型，直接塞进显存会挤垮 64 GB Mac 的日常多任务，而逐 Token 自回归又被统一内存带宽锁死。
4. **桌面套壳客户端太重**：动辄几百 MB 的 Electron + Node + Python 运行时，常驻后台吃内存。

**ModelDock 把「个人零信任模型网关」与「纯原生 Apple Silicon Metal 4 推理引擎」合二为一**，打包为单个 **`~10 MB`** 的 macOS 原生应用：

- 零 Electron、零 Node 运行时、零 Python、零 `llama.cpp`、零 `MLX` 外部依赖。
- **100% 本机回环（`127.0.0.1`）**：源码与运行态均无任何遥测或外部上报，所有凭证留在本机 macOS 钥匙串。
- 既可托管 **31 个国内外云端与本机服务模板**，也能一键零拷贝接管本机 **Ollama / LM Studio** 已有 GGUF 模型并用原生 Metal 4 加速推理。

---

## 架构总览

```mermaid
flowchart LR
    subgraph Agents["本机 Coding Agents 与客户端"]
        CC["Claude Code<br/>/v1/messages"]
        Codex["Codex / Cursor / SDK<br/>/v1/chat/completions"]
        CLI["CLI & MCP stdio<br/>models / resolve / connect"]
        UI["内置原生桌面工作台<br/>WKWebView + AppKit"]
    end

    subgraph Gateway["ModelDock 控制面与本机网关 (127.0.0.1:17321)"]
        Auth["macOS 钥匙串 AES-GCM 凭证坞<br/>仅转发瞬间注入真实 Key"]
        Bridge["双协议路由 +<br/>Anthropic ↔ OpenAI 桥接"]
        Stats["用量与费用看板 (90 天汇总)<br/>元数据审计 · 不记对话正文"]
        ChatDB["本地对话台<br/>SQLite + 多模态 + Thinking 折叠"]
    end

    subgraph Backends["推理上游"]
        Cloud["云端厂商 (30+ 预设)<br/>百炼 / DeepSeek / OpenAI / Anthropic / Z.ai ..."]
        Native["md_serve 原生 Metal 4 引擎<br/>(127.0.0.1:17322 · ~500 KB)"]
    end

    subgraph Metal["Apple Silicon Unified Memory & 磁盘"]
        GGUF["零拷贝 MAP_SHARED GGUF<br/>直读 Ollama / LM Studio 权重"]
        Spec["三级无损推测解码超栈<br/>DFlash2 M=8 · blk.40 MTP M=2 · 4-Gram"]
        PLE["PleAccelerator (0 GiB GPU PLE)<br/>192 MiB 88B 行缓存 + 双缓冲重叠"]
        Cache["Hybrid Prefix State Cache<br/>GDN 状态 + PLE 卷积 + KV 快照"]
    end

    CC --> Bridge
    Codex --> Bridge
    CLI --> Auth
    UI --> Gateway
    Bridge --> Auth
    Bridge --> Stats
    Auth --> Cloud
    Auth --> Native
    Native --> GGUF
    Native --> Spec
    Native --> PLE
    Native --> Cache
```

---

## 两大核心能力

### 1. 个人 AI Agent 统一本机网关

- **一处配置，随处调用**：所有 Agent 只需指向固定地址 `http://127.0.0.1:17321`（OpenAI 加 `/v1`）与占位 Key `modeldock-local`，通过稳定模型别名（如 `bailian/project-1/deepseek`、`native/local/qwen4:35b-a3b-q4_K_M`）切换厂商与模型。
- **macOS 钥匙串级凭证隔离**：登录钥匙串生成随机 AES-256 主密钥（`dev.modeldock.vault.v1`），每条连接 Key 使用独立随机 Nonce 的 AES-GCM 加密落盘（`0600`）。真实 Key 永不写入 Agent 项目文件，也不在管理界面明文回显。
- **31 个国内外与本机服务模板**：涵盖阿里云百炼（国内 / 国际 / Coding Plan）、DeepSeek、Kimi、智谱 GLM（通用 / Coding Plan）、火山方舟、腾讯混元、百度千帆、MiniMax、硅基流动、Z.ai、OpenAI、Anthropic、Gemini、xAI、OpenRouter、Groq、Together、Fireworks、Mistral、NVIDIA、Cerebras、Ollama、LM Studio 与 `ModelDock Native`。支持自定义专属加速域名 / 业务空间 Base URL 与模型清单自动分页导入。
- **OpenAI + Anthropic 双协议 & 跨协议桥接**：
  - OpenAI 兼容：`/v1/chat/completions`、`/v1/responses`、`/v1/embeddings`、`GET /v1/models`
  - Anthropic 原生：`/v1/messages`、`/v1/messages/count_tokens`
  - **透明桥接**：当 Claude Code 等 Anthropic 客户端通过 `/v1/messages` 调用任意 OpenAI 协议路由（含 `ModelDock Native` 本机 Metal 模型）时，自动完成流式与非流式双向转换（含 `thinking_delta`、`text_delta`、`tool_use` 与 Token 计数），原生 Anthropic 路由保持零改造直通。
- **内置轻量桌面工作台**：
  - **总览看板**：今天 / 近 7 天 / 近 30 天 Token 用量、CNY/USD 分币种预估费用、缓存命中率、成功率与流式生成速度（数据保留 90 天日汇总）。
  - **对话台**：支持 `<think>` 思考过程自动折叠与耗时统计、本地大模型冷加载 / Prefill 阶段实时心跳、剪贴板粘贴与拖拽图片、多会话 SQLite 本地持久化、按模型实时显示 `tok/s`、首字耗时与推测倍率。
  - **静默内存驻留条**：仅在本地模型占用统一内存时，在左下角与对话顶栏自动显示 `本机驻留 XX GiB · 释放`，一键释放显存，空闲时零视觉干扰。
  - **明暗主题同步**：跟随系统 / 浅色 / 深色无缝联动原生窗口与界面，关闭窗口后常驻菜单栏后台服务。

### 2. 原生 Metal 4 推理引擎核心突破

`engine/` 目录是完全从零手写的纯 C++20 / Objective-C++ / Metal 4 推理引擎（`md_serve` 二进制仅 `~500 KB`），当前已完整支持 **`qwen4exp`（Qwen4-35B-A3B 混合 Gated DeltaNet + Full Attention + 256-Expert MoE + PLE）** 与标准 **`llama` / `qwen2` / `qwen3`** 架构：

1. **零拷贝复用本机 Ollama / LM Studio 模型**：
   - 自动扫描 `~/.ollama/models`（尊重 `OLLAMA_MODELS` 环境变量）与 `~/.lmstudio/models`，直接以 `MAP_SHARED` 映射 GGUF 权重。
   - **不复制磁盘文件、不转换私有格式**；配合 `MTLBinaryArchive` 持久缓存编译后的 Metal 管线与 `MTLResidencySet` 统一内存驻留管理，热态重加载仅 **`~440 ms`**。
2. **三级 100% 数学无损推测解码超栈（3-Gear Lossless Speculative Super-Stack）**：
   - **Gear 3 (`4-Gram` Context Lookup)**：零计算开销的上下文后缀匹配预测，代码编辑与重复结构场景直接起飞。
   - **Gear 2 (`DFlash2` Block-Diffusion `M=8` 并行草稿器)**：5 层非因果双向扩散注意力一次前向并行起草 7 个候选 Token，零拷贝共享目标模型的 `Q6_K` / `Q8_0` LM Head；GPU 两阶段局部 Top-16 规约 + `<5 μs` CPU 格点选择器输出最优候选块；主干网络以 `M=8` `simdgroup_float8x8` MMA **单次权重读取并行校验 8 个位置**。
   - **Gear 1 (`blk.40` 原生 MTP `M=2`)**：未配置外部 DFlash2 草稿器时，原生利用模型内置第 40 层 Multi-Token Prediction 头 + 双行零屏障融合核（`enc_mat_m2`）与寄存器级 `K_GRP <= 4` 分组专家去重，依然实现稳定加速。
   - **100% 数学无损保证**：贪心解码（`temperature = 0`）与逐 Token 自回归 **Bit-Exact 100% 一致**；随机采样（`temperature > 0`）采用严格的 **Leviathan-Chen 拒绝采样 + 残差分布重采样**，绝不劣化模型输出质量。
3. **`13.11 GiB` PLE 的 `0 GiB` GPU 显存方案与 `PleAccelerator`**：
   - `Qwen4-35B-A3B` 的逐层词嵌入表 `per_layer_token_embd.weight` 高达 `13.11 GiB`。ModelDock 将其完全留在 CPU 侧按需映射（**GPU 显存占用 `0.00 GiB`**），并通过纯内存 **`PleAccelerator`**（`192 MiB` 4 路组相联 88 字节行级直映缓存，有效密度是 macOS `16 KiB` 虚拟内存页的 **`186×`**，零磁盘落盘）+ `F_NOCACHE` 8 线程排序 `pread` + 双缓冲 CPU/GPU 异步重叠（在 GPU 跑草稿与主干时预取下一批 PLE 行）消除外置盘与缺页抖动。
   - 结合 Mach VM 实时余量门控（`vm.swapusage` + `HOST_VM_INFO64`）与空闲期 20 秒零缺页 `mincore()` 保活，避免预热 PLE 时反过来挤出已驻留的 `22.8 GiB` GPU 权重。
4. **全混合量化零拷贝算子与单 CommandBuffer 调度**：
   - 单 Token 全 40 层前向（含 256 专家 Top-8 路由与 `M=8` 跨 Token 活跃专家去重）编码进单个 `MTLCommandBuffer`，消除层间 CPU 同步。
   - 原生支持 `Q4_K`、`Q4_32`（启动时多线程无损重排）、`Q5_K`、`Q6_K`、`Q8_0`、`BF16`、`F16`、`F32` 混合量化权重（含混合路由/共享专家与 `BF16` `ple_conv1d.weight`）。
5. **Hybrid Prefix State Cache & 毫秒级取消**：
   - 跨轮对话同时快照循环层 **Gated DeltaNet (`GDN`) 状态矩阵**、**PLE 卷积历史**与注意力层 **KV Cache**，多轮对话跳过重复前缀计算（TTFT 降低 `~64%`）。
   - 流式请求 `<20 ms` 即刻返回 SSE 响应头并持续发送 `queued / loading / prefill` 阶段心跳；客户端中断后在当前层边界 **`<5 ms`** 立即停止 GPU 计算。

---

## 真实硬件性能基准

> 遵循严格实测原则：以下数据全部为真实 35B 模型在本机硬件上的端到端实测结果，与仓库内的合成单元测试（`md_dflash2_test` / `md_serve_test` / `md_llm_test`）严格区分。完整测试方法与逐项记录见 [`docs/reports/2026-12-21_dflash2-lossless-acceleration.md`](docs/reports/2026-12-21_dflash2-lossless-acceleration.md)。

**实测环境**：Apple Mac mini（M4 Pro，12 核 CPU / 16 核 GPU，64 GB 统一内存，~273 GB/s 内存带宽，macOS，Metal 4）。

### `Qwen4-35B-A3B-Q4_K_M`（`33.60 GiB`）— ModelDock Native Metal 4 vs 本机 Ollama

| 测试场景 | 采样与无损校验 | 本机 Ollama 基线 | ModelDock Native (`MTP + DFlash2 + 4-Gram`) | 相对 Ollama 加速 |
| --- | --- | ---: | ---: | ---: |
| 数学证明生成（160 tok） | `temp=0` · **160/160 Bit-Exact 一致** | `41.4 tok/s` | **`63.6 – 64.8 tok/s`**（峰值 **`70.1 tok/s`**） | **`+53.6% ~ +56.5%`** |
| C++20 系统代码生成（160 tok） | `temp=0` · **160/160 Bit-Exact 一致** | `41.4 tok/s` | **`53.3 tok/s`** | **`+28.7%`** |
| 中文长文分析（160 tok） | `temp=0` · **160/160 Bit-Exact 一致** | `41.4 tok/s` | **`50.9 tok/s`** | **`+22.9%`** |
| 随机采样生成 | `temp=0.7` · Leviathan-Chen 严格无损 | — | **`40.4 tok/s`** | — |
| 批量 `M=8` Prefill | — | — | **`110.4 – 112.8 tok/s`** | — |
| 热态重加载耗时 | `MTLBinaryArchive` + 零拷贝 `mmap` | — | **`439.9 ms`** | — |

### 混合精度 `Qwen4-35B-A3B-Uncensored`（`35.93 GiB`，`Q8_0` + `Q5_K` + `Q4_K` + `BF16`）

| 指标 | 实测结果 | 说明 |
| --- | --- | --- |
| GPU 权重驻留 | **`22.80 GiB`** | 零拷贝 `MAP_SHARED`，`0.00 GiB` 额外重排内存 |
| PLE GPU 显存占用 | **`0.00 GiB`** | `13.11 GiB` PLE 全在 CPU 按需映射 + `192 MiB` `PleAccelerator` 行缓存 |
| State + KV + DFlash2 | **`887.6 MiB`** | 含 Hybrid Prefix State Cache 与 5 层草稿器 |
| 无损热态生成速度 | **`54.4 tok/s`**（CLI）/ **`46.1 – 50.0 tok/s`**（UI 新话题） | `96/96` & `64/64` Bit-Exact 一致 |
| 批量 Prefill | **`99.9 tok/s`** | USB3 Gen2 10 Gbps 外置盘冷启动 + 首轮完整回答仅 `39.0 s` |

---

## 快速开始

### 环境要求

- **macOS 13+**，**Apple Silicon（M1 / M2 / M3 / M4 系列）**
- 如需从源码自行构建：额外需要 **Xcode Command Line Tools** 与 **Go 1.25.0+**（`CGO_ENABLED=1`）

### 方式一：直接下载预编译安装包（推荐）

前往 [GitHub Releases (`v0.4.0`)](https://github.com/vibeinging/modeldock/releases/tag/v0.4.0) 下载 `ModelDock-0.4.0-macos-arm64.zip` 与 `ModelDock-0.4.0-macos-arm64.zip.sha256`：

```bash
# 1. 校验压缩包 SHA-256
shasum -a 256 -c ModelDock-0.4.0-macos-arm64.zip.sha256

# 2. 解压并安装到 /Applications
unzip -q ModelDock-0.4.0-macos-arm64.zip -d /Applications/

# 3. 开源构建采用本机 Ad-hoc 签名（暂未经过 Apple Developer 公证），首次打开前移除隔离属性：
xattr -dr com.apple.quarantine /Applications/ModelDock.app
open /Applications/ModelDock.app
```

### 方式二：从源码构建并安装

```bash
git clone https://github.com/vibeinging/modeldock.git
cd modeldock
./scripts/build.sh
```

构建完成后会在 `build/ModelDock.app` 生成约 `10 MB` 的完整原生应用包（内置 `ModelDock` AppKit 壳、`modeldock-service` Go 网关与 `md_serve` Metal 4 守护进程）。复制到 `/Applications` 并打开：

```bash
cp -R build/ModelDock.app /Applications/
open /Applications/ModelDock.app
```

> 开发者如需与正在使用的正式版并存调试，可运行 `./scripts/build-next.sh --install` 构建独立隔离的 `ModelDock Next.app`（独立端口 `17331/17332` 与独立数据目录 `~/Library/Application Support/ModelDockNext`）。

### 2. 使用本机大模型（零拷贝）

1. 如果本机已通过 Ollama 或 LM Studio 下载过 GGUF 模型（如 `qwen4:35b-a3b-q4_K_M`、`qwen3`、`llama3`），打开 ModelDock，在 **模型库** 或 **厂商连接** 点击 **「同步本机模型」**。
2. ModelDock 会自动零拷贝索引所有本机 GGUF 权重并生成本地别名（如 `native/local/qwen4:35b-a3b-q4_K_M`），可直接进入 **对话** 使用，或交给 Claude Code / Codex 调用。
3. **可选：开启 `DFlash2` `M=8` 无损加速**：
   - 将对应模型的 DFlash2 GGUF 草稿器放入 `~/Library/Caches/ModelDock/drafters/`（自动发现 `*DFlash2*.gguf`，或通过环境变量 `MODELDOCK_DFLASH2_PATH=/path/to/dflash2.gguf` 指定）。
   - 未提供外部 DFlash2 草稿器时，引擎会自动平滑回退到原生内置的 `blk.40 MTP (M=2)` + `4-Gram`，无需额外配置。
   - 若将 35B 模型放在外置 SSD，建议使用 **USB 3.2 Gen2（10 Gbps）或 Thunderbolt 线缆**，避免 USB 2.0 线缆拖慢冷加载与 PLE 随机读取。

### 3. 添加云端厂商连接

1. 进入 **厂商连接 → 添加连接**，从 31 个预设中选择厂商，填写连接名称、完整 Base URL（可随时改为专属加速域名或业务空间地址）与 API Key。
2. 点击 **「保存并获取模型」**，勾选需要的模型加入本地模型库；未提供列表接口的厂商支持手动添加模型 ID。
3. 在 **总览 → 设置单价** 按每百万 Token 配置输入 / 输出 / 缓存单价，即可按天追踪多项目费用。

---

## 接入你的 Coding Agents

### OpenAI 兼容客户端 / SDK

```dotenv
OPENAI_BASE_URL=http://127.0.0.1:17321/v1
OPENAI_API_KEY=modeldock-local
OPENAI_MODEL=native/local/qwen4:35b-a3b-q4_K_M
```

### Claude Code（原生 Anthropic 或桥接本机 Metal / OpenAI 模型）

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:17321 \
ANTHROPIC_API_KEY=modeldock-local \
claude --model native/local/qwen4:35b-a3b-q4_K_M
```

> `ANTHROPIC_BASE_URL` 不带 `/v1`。指向原生 Anthropic 路由时直通上游；指向本机 Metal 或 OpenAI 兼容路由时自动触发 Anthropic `/v1/messages` ↔ OpenAI 流式协议桥接（支持思考流、文本流与工具调用）。

### 命令行 CLI（查询、解析与生成独立接入文件）

```bash
CLI=/Applications/ModelDock.app/Contents/MacOS/modeldock-service

# 列出所有已启用本地模型别名（JSON，不含真实 Key）
"$CLI" models

# 按厂商 / 连接名称 / 模型关键词解析唯一配置
"$CLI" resolve 百炼 项目1 deepseek

# 为指定项目生成 .env.modeldock 与 modeldock.json（不覆盖已有文件）
"$CLI" connect --route bailian/project-1/deepseek --dir /path/to/your-agent
```

### MCP Server（stdio）

在支持 MCP 的客户端（Claude Desktop、Cursor、Codex 等）中添加：

```json
{
  "mcpServers": {
    "modeldock": {
      "command": "/Applications/ModelDock.app/Contents/MacOS/modeldock-service",
      "args": ["mcp"]
    }
  }
}
```

MCP 仅暴露只读工具 `list_models` 与 `resolve_model`，不暴露真实厂商 Key、管理接口或文件写入权限。

### Codex / Agent Skill

仓库内置 [`skills/modeldock`](skills/modeldock/SKILL.md) 技能包，可软链接到 `~/.codex/skills/modeldock`：

```bash
ln -s "$(pwd)/skills/modeldock" ~/.codex/skills/modeldock
```

随后即可直接对 Agent 说：“使用模型坞里百炼项目1的 DeepSeek 测试这个项目”或“切换到本机原生 Qwen4 模型”。

---

## 独立运行原生 Metal 4 引擎（CLI）

如果你希望绕过桌面端直接测试或调试纯 C++/Metal 4 算子，`./engine/build.sh` 会编出完整的独立工具链：

```bash
./engine/build.sh

# 1. 直接零拷贝运行本机 Ollama / GGUF 的 Qwen4-35B-A3B（自动启用 4-Gram + MTP / DFlash2）
./build/engine/md_qwen4_run qwen4:35b-a3b-q4_K_M "用简洁的数学语言证明素数有无穷多个。" --max-tokens 256 --temp 0

# 2. 运行标准 Llama / Qwen2 / Qwen3 GGUF 模型
./build/engine/md_run qwen3:8b "Explain Apple Silicon Unified Memory." --max-tokens 256

# 3. 单独启动 OpenAI 兼容原生 Metal HTTP 守护进程（默认 127.0.0.1:17322）
./build/engine/md_serve --port 17322

# 4. 零拷贝检视 GGUF 元数据与张量布局 / 运行底层 Metal 带宽与 GEMV 基准
./build/engine/md_inspect /path/to/model.gguf
./build/engine/md_bench
```

---

## 本地存储与安全边界

所有运行期数据默认存放在 `~/Library/Application Support/ModelDock/`（目录权限 `0700`，敏感文件 `0600`）：

| 文件 / 位置 | 用途与安全保障 |
| --- | --- |
| macOS 登录钥匙串 `dev.modeldock.vault.v1` | 随机 AES-256 主密钥，绝不写入源码或磁盘配置 |
| `config.json` (`0600`) | 厂商连接、模型别名与逐项独立 Nonce AES-GCM 加密后的 Key |
| `activity.jsonl` | 最近 1,000 条请求元数据（别名、状态码、耗时、Token、费用）；**绝不记录 Prompt、模型回复或 Authorization 头** |
| `statistics.json` | 按日 / 连接 / 模型聚合的 90 天历史统计 |
| `pricing.json` (`0600`) | 按连接与上游模型保存的单价配置 |
| `chats.db` | 内置对话台本地 SQLite 数据库（仅在桌面端“对话”页使用时写入，不影响外部 Agent 代理请求） |
| `runtime.json` (`0600`) | 当前进程的随机会话 Token 与 PID，正常退出时自动删除 |

**安全边界说明**：
- 仅监听 IPv4 本机回环 `127.0.0.1:17321`（及原生引擎 `127.0.0.1:17322`），不对外网暴露端口。
- 管理接口受随机 `Bearer` 会话保护；模型代理接口拒绝浏览器 `Origin` / `Sec-Fetch-*` 跨域请求并校验固定 `Host`。
- **这不是操作系统级进程身份隔离**：同机可信用户进程可以通过 `127.0.0.1:17321` 调用已启用的模型别名，请仅在本机运行你信任的 Agent。

---

## 仓库结构

```text
modeldock/
├── cmd/modeldock/        # Go 主入口（serve / models / resolve / connect / mcp / version）
├── internal/
│   ├── dock/             # 代理网关、Anthropic↔OpenAI 桥接、原生引擎进程托管、看板统计、SQLite 对话存储
│   └── vault/            # macOS Keychain 主密钥 + AES-GCM 加密存储
├── macos/                # Swift 原生 AppKit / WKWebView 桌面壳、菜单栏常驻与图标生成
├── ui/                   # 零框架原生前端（看板、模型库、厂商连接、请求记录、多模态对话、明暗主题）
├── engine/
│   ├── include/          # C++20 引擎头文件（GGUF / Tokenizer / LLM / Qwen4 / DFlash2 / Daemon）
│   ├── metal/            # 纯手写 Metal 4 算子（GEMV/GEMM MMA、MoE 路由去重、DeltaNet、DFlash2）
│   ├── src/              # Objective-C++ / C++20 引擎实现、PleAccelerator 与单元测试
│   └── build.sh          # 原生 Metal 引擎工具链构建脚本
├── scripts/              # App 打包脚本、UI 单测（Node test runner）与本地模拟端到端验收脚本
├── skills/modeldock/     # 可选 Codex / AI Agent 技能说明
└── docs/                 # 架构规格与各阶段实测验收报告
```

---

## 开发与全量验证

```bash
# 1. 构建完整应用与原生 Metal 引擎工具链
./scripts/build.sh

# 2. 运行 C++ / Metal 引擎与 HTTP 守护进程单测（DFlash2 9 项、Daemon 8 项、LLM 核）
./build/engine/md_dflash2_test
./build/engine/md_serve_test
./build/engine/md_llm_test

# 3. 运行 Go 竞态检测与静态检查（覆盖代理、桥接、鉴权隔离、统计、SQLite 对话与原生引擎控制面）
GOARCH=arm64 CGO_ENABLED=1 go test -race ./...
GOARCH=arm64 CGO_ENABLED=1 go vet ./...

# 4. 运行前端语法检查与 17 项 UI 逻辑单测（无需安装任何 npm 包）
node --check ui/app.js
node --test scripts/*.test.cjs
```

模拟端到端验收（完全隔离于个人配置目录，不调用真实付费厂商）：

```bash
# 终端 1：启动本地模拟上游
python3 scripts/mock_provider.py

# 终端 2：使用隔离数据目录运行构建好的 App 并执行验收脚本
MODELDOCK_DATA_DIR="$PWD/.local/acceptance" build/ModelDock.app/Contents/MacOS/ModelDock &
python3 scripts/acceptance.py --data-dir .local/acceptance
```

---

## 参考与致谢

- 个人模型入口交互思路参考了 [Magpie](https://github.com/yetone/magpie)（未复制其源码或资产）。
- 原生 Metal 推理与无损推测解码架构受 Apple Metal 4、GGUF 规范、DFlash 块扩散推测解码与社区 Apple Silicon 算子实践启发，由本仓库从零独立实现。
- 详细架构文档与各阶段验收证据见 [`docs/specs/`](docs/specs/) 与 [`docs/reports/`](docs/reports/)。

## License

[MIT License](LICENSE) © 2026 [vibeinging](https://github.com/vibeinging)
