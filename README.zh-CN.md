# Mako

**让有限内存的 Mac 更快跑动 MoE 大模型——35B 少占 `13.11 GiB` GPU 显存、持续生成比同机 Ollama 快 `17%`，支持外置盘无损换页与面向用户画像的自适应专家裁剪；同时内置钥匙串加密网关，把本地与云端模型统一接入 Claude Code 和 Codex。**

[English](README.md) · **简体中文** · `macOS 13+ Apple Silicon` · [**Metal 4 引擎**](#1-原生-metal-4-推理引擎) · [**Agent 网关**](#2-本机-agent-安全网关) · [**MIT License**](LICENSE) · [**Release v0.7.0**](https://github.com/vibeinging/mako/releases/tag/v0.7.0)

- **低显存更快解码与通用批处理预填充**：`Qwen4-35B` 将 `13.11 GiB` 词嵌入卸载至 CPU（`0 GiB` GPU 占用），`>= 24 GiB` Mac 自动启用 `32k` 无损 FP16 上下文，M4 Pro 持续解码宏平均 **`55.0 tok/s`**（同机 Ollama `+17.0%`）；通用 `llama` / `qwen2` / `qwen3` / `qwen3moe` / `qwen2moe` 启用 `32×32` `mma32` 批处理预填充（`B=64`，Dense `Qwen3-0.6B` 提速 **`6.49×`**、`Qwen3-MoE-2.4B` 提速 **`2.71×`**，解码速度零回退）。
- **原生 Metal `/v1/embeddings` 与 MoE Autopilot**：零拷贝运行本地 `bert`（`bge-m3:latest` 8 组异构文本含 `1,550` token 长文档与 Ollama 余弦相似度 **`0.999984–0.999994`**，热态 **`2,094 tok/s`**，支持 `float` / `base64` / `dimensions`）与 LLM 向量接口；通用 Flash-MoE 动态换页扩展至 64 层 `qwen3moe`/`qwen2moe`，`Qwen4-35B` 外置盘 `16 GiB` 预算仍保持 **`33.7–38.8 tok/s`** 无损运行。
- **Agent 钥匙串安全网关与场景化一键接入**：macOS 钥匙串 AES-GCM 托管真实 API Key，`127.0.0.1:17321` 双向流式桥接 Anthropic `/v1/messages` ↔ OpenAI 与本机 Metal，提供 `Claude Code` / `Codex CLI` / `Cursor & Cline` / `.env.mako & MCP` 四场景一键接入。
- **原生后台驻留、在线 GGUF 检索与多段并发下载**：整包 `~18 MB`（SwiftUI + AppKit，无 Electron / Python / `llama.cpp` / `MLX`），支持 `SMAppService` 开机自启与关窗常驻菜单栏；Model Hub 支持 **魔搭社区（ModelScope）** / **`hf-mirror.com`** / **HuggingFace** 免登录在线搜 GGUF、内存适配评估、官方 LFS SHA-256 与 4 路并发 HTTP `Range` 断点续传（`.part.meta`），并内置零遥测安全自升级。

---

## 界面预览

> 以下截图均基于本地合成演示数据渲染（不含任何真实密钥或对话记录），展示内置流式对话（`<think>` 折叠、显存驻留状态与速度遥测）及浅/深色总览看板。

![Mako 原生 Metal 4 对话工作台](docs/assets/chat-native.png)

<details>
<summary>展开总览看板截图（浅色 / 深色主题随 macOS 自动切换）</summary>

| 浅色主题（Light） | 深色主题（Dark） |
| :---: | :---: |
| ![总览看板浅色主题](docs/assets/overview-light.png) | ![总览看板深色主题](docs/assets/overview-dark.png) |

</details>

---

## 架构与核心能力

![Mako 架构总览](docs/assets/architecture-zh.svg)

### 1. 原生 Metal 4 推理引擎

[`engine/`](engine/) 为独立实现的 C++20 / Objective-C++ / Metal 4 推理引擎（`md_serve`），当前支持 **`qwen4exp`**（`Qwen4-35B-A3B` 混合 Gated DeltaNet + Full Attention + 256 专家 MoE + PLE）、标准 **`llama` / `qwen2` / `qwen3`**、通用 GGUF MoE **`qwen3moe` / `qwen2moe`**（支持 `mma32` 批处理预填充与 64 层动态 Flash-MoE），以及 **`bert`** 原生向量模型（`bge-m3:latest` SentencePiece Unigram + Metal Post-LN Transformer）：

1. **自适应无损推测解码与按需草稿挂载**：贪心解码（`temp=0`）默认走融合 `blk.40 MTP (M=2)`（每步约 12 个唯一专家），仅分配 2 槽状态环（`State+KV` `329.7 MiB`、`0 MiB` `DFlash2` 常驻权重）；首次遇到随机采样（`temp>0`）再按需热挂载 5 层块扩散 `DFlash2 (M=8)` + 8 槽状态环 + `4-Gram` 与 Leviathan-Chen 无损拒绝采样。
2. **`13.11 GiB` PLE 的 CPU 按需映射（`PleAccelerator`）**：将逐层词嵌入保留在 CPU 侧（`0.00 GiB` GPU 占用），通过 `192 MiB` 4 路组相联行缓存、8 线程排序 `F_NOCACHE` `pread` 与双缓冲异步预取掩盖缺页延迟。
3. **MoE Autopilot（三级排他换页 + 零文本 REAP 裁剪）**：
   - **Flash-MoE 动态换页**：协同 `L1` 统一内存 2Q 池、`L2` 内置 APFS NVMe 持久化排他 `.l2cache`（单次 `preadv`、`250 ms` 空闲门控写规避 vnode 锁竞争，以及触顶时崩溃安全 Clock 槽位原地回收）与 `L3` 外置 SSD，通过 First-Miss Trap-and-Resume 实现 100% SHA-256 无损运行。
   - **零文本 REAP 裁剪（`md_prune` / `mako prune`）**：`.eprof` 仅累计已提交 Token 的每层专家命中次数与输出范数显著度（不记录任何提示词、回复或 Token ID），支持两遍流式导出（峰值内存 `<50 MiB`）与 `--external-ple` / `--anchor-weight`。
4. **全 FP32 `B=512` 预填充、`32k` 上下文与 4 槽位 LRU 混合前缀缓存**：整合 2D 步长填充 MMA（`64×32` / `32×32`）、256 线程并行 Top-8 直方图路由 + GPU 间接派发冷/热 `mma16` MoE（全常驻 `B=512`，动态 Flash-MoE `B=128`）、4 行寄存器驻留 Gated DeltaNet 递推与单趟因果 GQA / `B=32` QSA 稀疏子批；自动按内存扩展无损 FP16 上下文至 `32,768` tokens，支持 4 槽位并发会话快照（GDN + PLE + KV + QSA）、原生 OpenAI/Anthropic Tool Calling 与层边界 `<5 ms` 取消。
5. **零拷贝加载与独立 Model Hub**：自动扫描 `~/.ollama/models`（`OLLAMA_MODELS`）、`~/.lmstudio/models`、Finder 拖拽 `.gguf` 与内置断点续传 Model Hub 下载目录（支持 **魔搭社区 `modelscope.cn`**、**`hf-mirror.com`** 与 **HuggingFace**），配合外置盘多流顺序 UBC 预热（冷加载 `-24.2%`）、`MTLBinaryArchive` 与 `MTLResidencySet` 直接加载。

### 2. 本机 Agent 安全网关

- **统一回环入口（`127.0.0.1:17321`）**：所有 Agent 使用占位 Key `mako-local` 与稳定别名（如 `native/local/qwen4:35b-a3b-q4_K_M`、`bailian/project-1/deepseek`）切换本机与云端路由。
- **macOS 钥匙串 AES-GCM 凭证坞**：登录钥匙串主密钥（`dev.mako.vault.v1`）+ 逐项独立 Nonce AES-GCM 落盘（`0600`），真实 Key 仅转发瞬间注入，不进 Agent 仓库、不明文回显。
- **Anthropic ↔ OpenAI 流式桥接**：原生支持 `/v1/messages`、`/v1/messages/count_tokens`、`/v1/chat/completions`、`/v1/responses`、`/v1/embeddings` 与 `/v1/models`，透明桥接 Claude Code 到 OpenAI 与本机 Metal 路由（含 `thinking_delta`、`text_delta`、`tool_use`）。
- **31 个厂商模板与菜单栏工作台**：内置百炼、DeepSeek、智谱 GLM、OpenAI、Anthropic、Gemini、OpenRouter、Ollama、LM Studio 与 `Mako Native` 等预设，集成 90 天 CNY/USD 费用看板、SQLite 多模态对话台与一键释放显存条。

---

## 实测基准与适用边界

> 以下全部为真实 35B 模型在本机硬件上的端到端实测（与合成单元测试严格分开）。测试环境：**Apple Mac mini（M4 Pro，12 核 CPU / 16 核 GPU，64 GB 统一内存，~273 GB/s，macOS 26.3.1，Metal 4）**，对照同机 **`Ollama v0.40.22`**（运行 Mako 前以 `keep_alive: 0` 彻底卸载 Ollama；双方均以常驻 HTTP 守护进程完成 `N=3` 反平衡交替采样）。完整报告：[`prefill-lazy-drafter-l2-eviction.md`](docs/reports/2026-12-25_prefill-lazy-drafter-l2-eviction.md)、[`long-horizon-benchmark-study.md`](docs/reports/2026-12-24_long-horizon-benchmark-study.md)、[`flash-moe-exclusive-l2-nvme.md`](docs/reports/2026-12-24_flash-moe-exclusive-l2-nvme.md)、[`moe-rigorous-ablation-study.md`](docs/reports/2026-12-24_moe-rigorous-ablation-study.md)。

### `Qwen4-35B-A3B-Q4_K_M`（`33.60 GiB`）— 长序列解码与 Prefill 对照

| 工作负载（`temp=0`，`think=off`） | 连续生成长度 | 本机 Ollama `v0.40.22` | Mako `M=1` | Mako 融合 `M=2` MTP（默认） | 相对 Ollama |
| --- | ---: | ---: | ---: | ---: | ---: |
| 数学多步证明（`D1`） | `1,024 tok` × `N=3` | `50.9 ± 2.0 tok/s` | `45.8 tok/s` | **`56.7 ± 1.9 tok/s`**（`acc=1.93`） | **`+11.4%`** |
| C++20 无锁并发代码（`D2`） | `1,024 tok` × `N=3` | `44.2 ± 2.0 tok/s` | `46.9 tok/s` | **`53.1 ± 1.7 tok/s`**（`acc=1.83`） | **`+20.1%`** |
| Go 流式网关实现（`D3`） | `1,024 tok` × `N=3` | `50.2 ± 2.6 tok/s` | `46.4 tok/s` | **`56.7 ± 1.6 tok/s`**（`acc=1.94`） | **`+12.9%`** |
| Python 图论与单测（`D4`） | `1,024 tok` × `N=3` | `47.2 ± 2.5 tok/s` | `46.3 tok/s` | **`55.3 ± 1.6 tok/s`**（`acc=1.90`） | **`+17.2%`** |
| PostgreSQL 与 JSON（`D5`） | `1,024 tok` × `N=3` | `46.0 ± 2.1 tok/s` | `45.8 tok/s` | **`55.7 ± 1.2 tok/s`**（`acc=1.92`） | **`+21.0%`** |
| 中文系统架构长文（`D6`） | `1,024 tok` × `N=3` | `43.2 ± 1.8 tok/s` | `44.2 tok/s` | **`52.2 ± 1.5 tok/s`**（`acc=1.79`） | **`+20.8%`** |
| **6 领域宏平均** | `18,432 tok` / 引擎 | **`47.0 tok/s`** | **`45.9 tok/s`** | **`55.0 tok/s`** | **`+17.0%`** |
| 超长代码（`D2`）/ 长文（`D6`） | `2,048 tok` | `44.8` / `41.5 tok/s` | `44.4` / `42.7` | **`52.5` / `49.9 tok/s`** | **`+17.1%` / `+20.1%`** |
| 随机采样（`temp=0.7`，`DFlash2`） | `96 tok` | — | — | `40.4 tok/s`（Leviathan-Chen） | — |
| 冷 Prompt `B=256` 预填充（`192` / `1,338` / `6,849` tok） | `N=3` | `376.9` / `474.3` / `397.4 tok/s` | `100.9–103.8`（旧 `B=8`） | **`350.4` / `361.2` / `344.9 tok/s`** | 达 Ollama `93.0%` / `76.2%` / `86.8%` |
| 热态重加载与默认 `State+KV`（`temp=0`） | — | — | `887.6 MiB`（旧默认） | 加载 `440–684 ms` · **`329.7 MiB`**（`-62.9%`） | 按需挂载 `DFlash2` |

> 混合精度 `Qwen4-35B-A3B-Uncensored`（`35.93 GiB`，`Q8_0`/`Q5_K`/`Q4_K`/`BF16`）：GPU 权重 `22.80 GiB`、GPU PLE `0.00 GiB`、无损解码 `54.4 tok/s`（CLI）/ `46.1–50.0 tok/s`（UI）。

### 受限内存与外置 SSD：Flash-MoE 排他 L2 & REAP 裁剪（`Qwen4-35B-A3B-Q4_K_M`）

| 方案配置（外置 USB 3.2 Gen2 SSD） | 评测规模 | GPU 权重占用 | 实测解码吞吐 | 一致性与质量核验 |
| --- | ---: | ---: | ---: | --- |
| `16 GiB` 预算 · 纯外置 SSD（`L3-Only`） | `512 tok` × `N=3` | `12.51 GiB` | `24.8 ± 0.2 tok/s`（TTFT `8,035 ms`） | `100%` SHA-256 无损 |
| **`16 GiB` 预算 · 内置 NVMe 排他热 L2（`8 GiB`）** | `512 tok` × `N=3` | `12.51 GiB` | **`33.7 ± 0.4 tok/s`**（`+35.9%`，TTFT `-42.5%`；饱和态 `38.8`） | **`100%` SHA-256 无损** |
| `12 GiB` 预算 · 内置 NVMe 排他热 L2（`8 GiB`） | `512 tok` × `N=3` | `8.51 GiB` | `17.9 ± 1.2 tok/s`（`+12.6%`，外置读 `-50.6%`） | `100%` SHA-256 无损 |
| `REAP 62.5%` 静态裁剪（`--external-ple`，`α=0.15`） | 留出集 `3,871 tok` | `13.18 GiB`（`-35.9%`） | `~52 tok/s`（全常驻速度） | 有损（同域 `KL=0.18`，跨域均值 `0.25`） |

### 已知局限

- **全 FP32 冷预填充与懒挂载边界**：`B=256` 全 FP32 预填充实测 `344.9–361.2 tok/s`（`192` / `6.8k` 上下文达 Ollama 的 `86.8%–93.0%`；`1.3k` 处为 `76.2%`，主因 Ollama 使用 `n_ubatch=512` 与部分 FP16 激活矩阵乘）。`6.8k` 超长上下文（跨 `2,048` QSA 阈值）下 `B=256` 可能相对 `B=8/128` 出现单点 ULP 分叉（严格逐比特复现可设 `MD_QWEN4_PREFILL_BATCH=128`）；动态 Flash-MoE 将预填充锁在 `B=8` 以保护 L1 2Q 工作集；会话内首次从 `temp=0` 切到 `temp>0` 会承担一次约 `~195 ms` 的 `DFlash2` 懒加载与 tap KV 重同步。
- **推测路由与 `fast-math` 边界**：256 专家 MoE 下宽草稿 `DFlash2 (M=5..7)` 扇出 30–42 个专家（`44.0–51.9 tok/s`），因此贪心默认直连融合 `M=2 MTP`，`DFlash2` 保留给 `temp>0` 采样。在 `MTLMathModeFast` 下 `M=2` 与 `M=1` 前 `230–1,621` 步逐位一致，极少数近并列 Logit 处可能出现 FP32 FMA 结合律单点翻转。
- **`12 GiB` 动态预算的 L2 工作集天花板**：`.l2cache` 在触及 `MAKO_L2_MAX_GIB` 上限时已通过崩溃安全 Clock 淘汰适配跨领域切换，但 `12 GiB` 下 `512` Token 活跃非 L1 专家仍超过 `8 GiB` L2 容量（`17.9 tok/s`），重度长生成建议配齐 `16 GiB` 或使用 REAP 裁剪版。
- **静态裁剪属有损压缩 & 适用边界**：REAP 裁剪会引入跨领域 KL 上升，建议与完整原模型并存。动态 Flash-MoE 适用于高稀疏度 MoE（64–256 专家、激活率 `<10%`）；在 4 专家 Top-2 等低稀疏度模型上压缩专家池至低于每层 `top_k` 会引发换页抖动，内存充足时应保持 `auto`/`full`。多段并发 `Range` 下载在单出口带宽打满环境下不突破物理带宽上限。完整 `v0.7.0` 真机实测报告见 [`v0.7-llm-prefill-embeddings-hub-search.md`](docs/reports/2026-12-27_v0.7-llm-prefill-embeddings-hub-search.md)。

---

## 快速开始

环境要求：**macOS 13+ Apple Silicon**（源码构建另需 Xcode CLT 与 Go 1.25+，`CGO_ENABLED=1`）。

### 安装

```bash
# 方式一：下载预编译包（v0.7.0：https://github.com/vibeinging/mako/releases/tag/v0.7.0）
shasum -a 256 -c Mako-0.7.0-macos-arm64.zip.sha256
unzip -q Mako-0.7.0-macos-arm64.zip -d /Applications/
xattr -dr com.apple.quarantine /Applications/Mako.app   # 本机 Ad-hoc 签名，首次打开移除隔离属性
open /Applications/Mako.app

# 方式二：源码构建（并行隔离调试可运行 ./scripts/build-next.sh --install）
git clone https://github.com/vibeinging/mako.git && cd mako
./scripts/build.sh && cp -R build/Mako.app /Applications/ && open /Applications/Mako.app
```

打开 Mako 点击 **「同步本机模型」** 即可零拷贝索引已有 Ollama / LM Studio GGUF，或在 **厂商连接** 添加云端 Key。贪心解码默认开箱启用 `blk.40 MTP (M=2)`；如需在 `temp>0` 下启用 `DFlash2 (M=8)`，可将 `*DFlash2*.gguf` 放入 `~/Library/Caches/Mako/drafters/`（或 `MAKO_DFLASH2_PATH`）。外置 SSD 建议使用 USB 3.2 Gen2（10 Gbps）或 Thunderbolt 线缆。

### 接入 Coding Agents 与命令行 CLI

```bash
# Claude Code（Anthropic /v1/messages，不带 /v1，自动桥接 OpenAI 与本机 Metal 模型）
ANTHROPIC_BASE_URL=http://127.0.0.1:17321 ANTHROPIC_API_KEY=mako-local \
  claude --model native/local/qwen4:35b-a3b-q4_K_M

# OpenAI 兼容 SDK / Codex / Cursor
export OPENAI_BASE_URL=http://127.0.0.1:17321/v1 OPENAI_API_KEY=mako-local

# 软链 CLI（查询、解析、生成独立接入配置与按需裁剪）
mkdir -p ~/.local/bin && ln -sf /Applications/Mako.app/Contents/MacOS/mako-service ~/.local/bin/mako
mako models
mako resolve 百炼 项目1 deepseek
mako connect --route bailian/project-1/deepseek --dir /path/to/your-agent
mako prune --model qwen4:35b-a3b-q4_K_M --keep-ratio 0.625   # 默认共享原模型词表/PLE，加 --standalone 导出独立文件
```

<details>
<summary>MCP Server（stdio）与 Codex Skill 配置</summary>

仅暴露只读工具 `list_models` 与 `resolve_model`（不暴露真实 Key 或文件写入权限）：

```json
{
  "mcpServers": {
    "mako": {
      "command": "/Applications/Mako.app/Contents/MacOS/mako-service",
      "args": ["mcp"]
    }
  }
}
```

链接内置 Agent Skill [`skills/mako/SKILL.md`](skills/mako/SKILL.md)：`ln -s "$(pwd)/skills/mako" ~/.codex/skills/mako`。

</details>

### 独立运行原生 Metal 4 引擎（CLI）

```bash
./engine/build.sh
./build/engine/md_qwen4_run qwen4:35b-a3b-q4_K_M "用简洁的数学语言证明素数有无穷多个。" --max-tokens 256 --temp 0
./build/engine/md_qwen4_run qwen4:35b-a3b-q4_K_M "用 Go 实现一个带取消语义的 SSE 代理。" --memory-mode budget --memory-budget-gib 16 --max-tokens 256 --temp 0
./build/engine/md_prune --model qwen4:35b-a3b-q4_K_M --keep-ratio 0.625 --external-ple
./build/engine/md_run qwen3:8b "Explain Apple Silicon Unified Memory." --max-tokens 256
./build/engine/md_serve --port 17322   # 同时编出 md_inspect、md_bench
```

---

## 本地存储与安全边界

运行期数据默认存放在 `~/Library/Application Support/Mako/`（目录 `0700`，敏感文件 `0600`）：

| 文件 / 位置 | 用途与安全边界 |
| --- | --- |
| 钥匙串 `dev.mako.vault.v1` | 随机 AES-256 主密钥，绝不写入源码或磁盘 |
| `config.json` (`0600`) | 厂商连接、模型别名与独立 Nonce AES-GCM 加密后的 Key |
| `activity.jsonl` / `statistics.json` / `pricing.json` | 最近 1,000 条请求元数据、90 天汇总与单价；**绝不记录 Prompt、模型回复或 Authorization 头** |
| `chats.db` | 内置对话台本地 SQLite 数据库（不影响外部 Agent 代理） |
| `profiles/<fp>.eprof` | 零文本 MoE 专家画像（`0700` 目录，仅累计命中次数与 REAP 范数显著度；**不记录 Prompt、回复或 Token ID**） |
| `~/Library/Caches/Mako/hot_experts/<fp>.l2cache` (`0600`) | 仅外置盘受限显存模式下创建的内置 NVMe 排他热专家权重切片缓存（含头部校验和，无对话数据） |
| `runtime.json` (`0600`) | 当前进程随机会话 Bearer Token 与 PID，正常退出时删除 |

仅监听 IPv4 回环 `127.0.0.1:17321` / `17322`，管理接口受随机 `Bearer` 保护，代理接口拒绝浏览器跨域请求并校验固定 `Host`。**非操作系统级进程身份隔离**：同机同用户下可信进程可调用已启用模型别名。

---

## 开发与验证

```text
mako/
├── cmd/mako/       # Go 主入口（serve [--headless] / prune / models / resolve / connect / mcp / version）
├── pkg/            # 无头可复用包：makocore（网关、Anthropic↔OpenAI 桥接、统计、SQLite）与 makovault（钥匙串 AES-GCM）
├── macos/ · ui/    # DesktopShellKit.swift + Mako.swift 原生壳；ui/kit/（通用桌面 UI 基座）与 ui/app/（工作台视图）
├── engine/         # 独立 C++20 / Obj-C++ / Metal 4 引擎（include/、metal/、src/、build.sh）
├── scripts/ · skills/mako/ · docs/   # 打包、单测与模拟验收脚本、架构解耦说明与基准报告
```

三层独立复用边界见 [`docs/architecture-decoupling.md`](docs/architecture-decoupling.md)（`engine/`、`pkg/{makocore,makovault}`、`ui/kit/` + `DesktopShellKit.swift`）。

```bash
./scripts/build.sh
./build/engine/md_expert_test && ./build/engine/md_dflash2_test && ./build/engine/md_serve_test && ./build/engine/md_llm_test
GOARCH=arm64 CGO_ENABLED=1 go test -count=1 -race ./... && GOARCH=arm64 CGO_ENABLED=1 go vet ./...
node --check ui/app/app.js && node --check ui/app/native.js && node --test scripts/*.test.cjs
# 隔离目录模拟端到端验收（不调用真实付费厂商）：
# python3 scripts/mock_provider.py  |  MAKO_DATA_DIR="$PWD/.local/acceptance" build/Mako.app/Contents/MacOS/Mako &  |  python3 scripts/acceptance.py --data-dir .local/acceptance
```

---

## 参考与许可

个人模型入口交互思路参考了 [Magpie](https://github.com/yetone/magpie)（未复制其源码或资产）；原生 Metal 4 引擎与推测/MoE 架构由本仓库从零独立实现。完整设计与验收报告见 [`docs/specs/`](docs/specs/) 与 [`docs/reports/`](docs/reports/)。

[MIT License](LICENSE) © 2026 [vibeinging](https://github.com/vibeinging)
