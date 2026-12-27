<div align="center">

<img src="docs/assets/app-icon.png" width="92" alt="Mako 图标" />

# Mako

**面向 Apple Silicon Mac 的原生大模型工作台与本机 Agent 钥匙串安全网关**

在有限统一内存的 Mac 上原生运行大型 MoE、稠密 LLM 与向量 GGUF 模型：`Qwen4-35B` 节省 `13.11 GiB` GPU 显存，持续解码较同机 Ollama 快 `17.0%`（M4 Pro 6 领域宏平均 `55.0` vs `47.0 tok/s`），支持外置移动 SSD 无损换页、自适应专家裁剪与长上下文 NVMe 分层 KV 缓存（`Flash-KV`）。  
同时在 `127.0.0.1:17321` 提供统一回环网关，将真实云端 API Key 加密托管在 macOS 系统钥匙串中，把本机 Metal 模型与 31 家云端厂商一键桥接至 Claude Code、Codex CLI 与 Cursor。

<sub>配置、会话与密钥只留本机 · macOS 钥匙串 AES-GCM 隔离 · ~18 MB 原生应用（无 Electron / Python / llama.cpp / MLX） · MIT 开源</sub>

<p>
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <b>简体中文</b> &nbsp;|&nbsp;
  <code>macOS 13+ Apple Silicon</code> &nbsp;|&nbsp;
  <a href="https://github.com/vibeinging/mako/releases/tag/v0.7.0">下载预编译版 v0.7.0</a> &nbsp;|&nbsp;
  <a href="LICENSE">MIT License</a>
</p>

[解决什么问题](#解决什么问题) · [界面预览](#界面预览) · [3 步开始使用](#3-步开始使用) · [实测基准与已知局限](#实测基准与已知局限) · [本地存储与安全边界](#本地存储与安全边界) · [常见问题](#常见问题)

</div>

---

## 解决什么问题

### 1. 内存吃紧或模型放在外置 SSD 上，跑不动 30B+ 大模型
30B+ 模型权重、词嵌入与长上下文 KV 缓存叠加容易撑爆 16 GB / 24 GB 统一内存；直接把 `.gguf` 放在 USB 移动硬盘上又会因随机缺页掉速。
- **逐层词嵌入卸载**：将 `Qwen4-35B` 的 `13.11 GiB` 逐层词嵌入（PLE）保留在 CPU 侧（`0 GiB` GPU 占用）。
- **外置盘无损换页与按需裁剪**：通过三级无损 Flash-MoE 换页（`L1` 统一内存 + `L2` 内置 NVMe `.l2cache` + `L3` 外置 SSD），在 `16 GiB` 预算下维持 **`33.7 ± 0.4 tok/s`**（`100%` SHA-256 逐位一致），也支持基于零文本画像做 REAP 静态裁剪。
- **长上下文分层 KV 缓存（`v0.8` 源码分支）**：**Flash-KV** 将冷 KV 块经硬件 AES-256-GCM 加密换页至内置 NVMe（`128K` 上下文下 GPU KV 池由 `3,256.0 MiB` 降至 **`180.81 MiB`**，`-94.4%`），并支持跨进程重启 `.mkvc` 加密前缀快照恢复。

### 2. 多个 Coding Agent 到处散落明文 `.env` Key，切换本地与云端模型繁琐
同时使用 Claude Code、Codex CLI、Cursor 时，真实 API Key 常被明文写进各项目配置；在 Anthropic `/v1/messages`、OpenAI `/v1/chat/completions` 与本地模型间切换需要反复修改环境变量。
- **钥匙串隔离注入**：真实 Key 由 macOS 登录钥匙串主密钥（`dev.mako.vault.v1`）经独立 Nonce AES-GCM 加密存储（`0600`），仅在转发瞬间注入内存。
- **统一回环入口与协议桥接**：所有 Agent 统一指向 `127.0.0.1:17321` 与占位符 `mako-local`，透明双向流式桥接 `<think>`、`thinking_delta`、原生 `tool_use` 与 `/v1/embeddings`。

### 3. 国内找 GGUF 模型、判断本机内存能否跑、大文件断流续传折腾
几十 GB 的 GGUF 权重一旦断流重下耗时较长，不同量化档位难以直观评估内存压力，且与本机已有的 Ollama / LM Studio 重复存盘浪费空间。
- **零拷贝复用已有权重**：通过 `MAP_SHARED` 直读本机已有 Ollama / LM Studio / 外置盘 GGUF，不复制磁盘文件。
- **在线检索与并发断点续传**：内置 Model Hub 免登录直连 **魔搭社区（ModelScope）**、**`hf-mirror.com`** 与 **HuggingFace** 在线检索 GGUF，自动按本机内存标注适配档位（`comfortable` / `tight` / `offload`），支持 4 路 HTTP `Range` 断点续传（`.part.meta`）与官方 LFS SHA-256 校验。

### 4. 桌面工具后台常驻占内存、闲置不释放显存
基于套壳框架的客户端与长驻本地模型在空闲时仍持续占用数百 MB 至数十 GB 统一内存。
- **原生轻量驻留**：SwiftUI + AppKit 混合原生壳整包约 `18 MB`，支持 `SMAppService` 开机自启、关闭窗口保留菜单栏、一键释放显存与空闲超时自动卸载看门狗（`idle_unload_sec`）。
- **内置本地向量引擎**：原生 Metal `bge-m3` 向量引擎热态吞吐 **`2,094 tok/s`**（与 Ollama 余弦相似度 `0.999984–0.999994`），可直接供本地检索流程复用。

---

## 界面预览

> 以下截图均基于本地合成演示数据渲染，不含任何真实密钥或对话记录。

<p align="center">
  <img src="docs/assets/chat-native.png" width="860" alt="Mako 原生 Metal 4 对话工作台" />
  <br /><sub><b>内置流式对话工作台</b>（支持 <code>&lt;think&gt;</code> 折叠、统一内存驻留状态、解码速度与前缀复用遥测）</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/overview-light.png" alt="总览看板浅色主题" />
      <br /><sub><b>总览看板 · 浅色主题</b>（请求量、延迟与费用汇总）</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/overview-dark.png" alt="总览看板深色主题" />
      <br /><sub><b>总览看板 · 深色主题</b>（外观随 macOS 系统自动切换）</sub>
    </td>
  </tr>
</table>

---

## 3 步开始使用

环境要求：**`macOS 13+ Apple Silicon`**（从源码构建另需 Xcode Command Line Tools 与 Go 1.25+，`CGO_ENABLED=1`）。

### 第 1 步：安装并启动

```bash
# 方式 A：下载预编译包（v0.7.0：https://github.com/vibeinging/mako/releases/tag/v0.7.0）
shasum -a 256 -c Mako-0.7.0-macos-arm64.zip.sha256
unzip -q Mako-0.7.0-macos-arm64.zip -d /Applications/
xattr -dr com.apple.quarantine /Applications/Mako.app   # 本机 Ad-hoc 签名，首次打开移除隔离属性
open /Applications/Mako.app

# 方式 B：从当前源码构建（包含 v0.8 Flash-KV 分层缓存；并行隔离调试可用 ./scripts/build-next.sh --install）
git clone https://github.com/vibeinging/mako.git && cd mako
./scripts/build.sh && cp -R build/Mako.app /Applications/ && open /Applications/Mako.app
```

### 第 2 步：导入本机模型或下载 GGUF

- 打开 Mako 后点击 **「同步本机模型」**，即可零拷贝索引已有 Ollama / LM Studio 的 GGUF 文件；
- 或打开 **模型中心**，从 **魔搭社区（ModelScope）** / **`hf-mirror.com`** / **HuggingFace** 搜索下载 GGUF（支持指定外置 SSD 目录，建议使用 USB 3.2 Gen2 10 Gbps 或 Thunderbolt 接口）；
- 或在 **「厂商连接」** 中添加云端厂商 API Key。

贪心解码默认开箱启用 `blk.40 MTP (M=2)`；如需在随机采样（`temp>0`）下启用 `DFlash2 (M=8)`，可将 `*DFlash2*.gguf` 放入 `~/Library/Caches/Mako/drafters/`（或通过 `MAKO_DFLASH2_PATH` 指定）。

### 第 3 步：一键接入 Coding Agent

在应用内 **「接入 Agent」** 四场景向导中选择 `Claude Code`、`Codex CLI`、`Cursor & Cline` 或 `.env.mako & MCP` 即可生成配置，也可直接使用命令行接入：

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

---

## 实测基准与已知局限

> 以下均为真实权重在本机硬件上的端到端实测（与合成单元测试严格区分）。测试环境：**Apple Mac mini（M4 Pro，12 核 CPU / 16 核 GPU，64 GB 统一内存，~273 GB/s，macOS 26.3.1，Metal 4）**，对照同机 **`Ollama v0.40.22`**（运行 Mako 前以 `keep_alive: 0` 卸载 Ollama；双方均以常驻 HTTP 守护进程完成 `N=3` 反平衡交替采样）。  
> 完整消融报告：[`2026-12-27_v0.8-flash-kv-nvme-ablation.md`](docs/reports/2026-12-27_v0.8-flash-kv-nvme-ablation.md)、[`2026-12-27_v0.7-llm-prefill-embeddings-hub-search.md`](docs/reports/2026-12-27_v0.7-llm-prefill-embeddings-hub-search.md)、[`2026-12-25_prefill-lazy-drafter-l2-eviction.md`](docs/reports/2026-12-25_prefill-lazy-drafter-l2-eviction.md)、[`2026-12-24_long-horizon-benchmark-study.md`](docs/reports/2026-12-24_long-horizon-benchmark-study.md)、[`2026-12-24_flash-moe-exclusive-l2-nvme.md`](docs/reports/2026-12-24_flash-moe-exclusive-l2-nvme.md)、[`2026-12-24_moe-rigorous-ablation-study.md`](docs/reports/2026-12-24_moe-rigorous-ablation-study.md)。

### A. `Qwen4-35B-A3B-Q4_K_M`（`33.60 GiB`）— 长序列解码与 Prefill 对照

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

### B. 受限内存与外置 SSD：Flash-MoE 排他 L2 & REAP 裁剪（`Qwen4-35B-A3B-Q4_K_M`）

| 方案配置（外置 USB 3.2 Gen2 SSD） | 评测规模 | GPU 权重占用 | 实测解码吞吐 | 一致性与质量核验 |
| --- | ---: | ---: | ---: | --- |
| `16 GiB` 预算 · 纯外置 SSD（`L3-Only`） | `512 tok` × `N=3` | `12.51 GiB` | `24.8 ± 0.2 tok/s`（TTFT `8,035 ms`） | `100%` SHA-256 无损 |
| **`16 GiB` 预算 · 内置 NVMe 排他热 L2（`8 GiB`）** | `512 tok` × `N=3` | `12.51 GiB` | **`33.7 ± 0.4 tok/s`**（`+35.9%`，TTFT `-42.5%`；饱和态 `38.8`） | **`100%` SHA-256 无损** |
| `12 GiB` 预算 · 内置 NVMe 排他热 L2（`8 GiB`） | `512 tok` × `N=3` | `8.51 GiB` | `17.9 ± 1.2 tok/s`（`+12.6%`，外置读 `-50.6%`） | `100%` SHA-256 无损 |
| `REAP 62.5%` 静态裁剪（`--external-ple`，`α=0.15`） | 留出集 `3,871 tok` | `13.18 GiB`（`-35.9%`） | `~52 tok/s`（全常驻速度） | 有损（同域 `KL=0.18`，跨域均值 `0.25`） |

- **通用 LLM 批处理预填充与向量模型（`v0.7.0` 实测）**：`mma32`（`B=64`）使 Dense `Qwen3-0.6B` 预填充提速 **`6.49×`**、`Qwen3-MoE-2.4B` 提速 **`2.71×`** 且解码速度零回退；原生 Metal `bge-m3:latest` 8 组异构文本（含 `1,550` tokens 长文档）与同机 Ollama 余弦相似度为 **`0.999984–0.999994`**，热态吞吐 **`2,094 tok/s`**。

### C. Flash-KV 分层 NVMe 缓存与加密前缀存储（`v0.8` 源码分支，`Qwen4-35B-A3B-Q4_K_M`，`--no-dflash`）

| 实验项 | 配置与规模 | 实测结果 | 对照 / 质量核验 |
| --- | --- | --- | --- |
| GPU KV 显存缩放 | `max_seq=32K / 64K / 128K`（固定物理槽 `4,160`） | `gpu_kv` **`114.3 / 136.5 / 180.8 MiB`** | 等效全量 KV `814 / 1,628 / 3,256 MiB`（`128K` 节省 **`-94.4%` / `18.01×`**） |
| 全词表无截断 KL & PPL | `6.4K` 上下文，`248,320` 维 × `256` 步（`ri=16`） | `FP16`（`tail=64`）：`PPL=1.35673`，`mean_kl=5.98e-04`，`io_wait=782 ms`<br>`Q8_0`（修复前）：`PPL=1.35412`，`nvme=47.11 MiB`（较 `FP16` `-46.8%`） | `full_fp16` `PPL=1.35206`（修复前 `1.35221`）；`FP16` `max_kl=2.77e-02`、Top-1 `95.70%`；`Q8_0` `mean_kl=1.10e-03`、`max_kl=1.40e-01` |
| `8K` / `16K` 吞吐消融（`N=3`） | `8K`（`7,582` tok）`FP16 r16`<br>`16K`（`15,079` tok）`Q8_0 r16, tail=64` | `8K`：Prefill `263.4 ± 4.3`、Decode **`47.1 ± 0.6 tok/s`**<br>`16K`：Prefill **`308.4 ± 0.5`**、Decode **`47.9 ± 0.3 tok/s`** | `8K` AES-256-GCM 加密开销仅 `-1.1%`；`16K Q8_0` 达 `full` 预填充 `96.1%`、解码 `97.8%` |
| 多深度 8-Needle 召回 | `8K`（`7,427` tok）与 `16K`（`14,560` tok），聊天模板 | `full_fp16` / `flash_fp16_r16` / `flash_q8_r16` **6 组均 8/8** | `16K` 两组首次受宿主后台负载竞争在 `240 s` 超时，放宽至 `300 s` 复测约 `91 s` 通过 |
| 跨进程 `.mkvc` 持久前缀 | `13,620` tok 严格前缀 → `13,655` tok 追问 | 全进程墙钟 **`8.17 s` vs `48.64 s`（`5.95×`）** | 明文扫描泄露 **`0`**，`disk_hits=1`，贪婪输出 **`exact_match=true`**（`restore_disk` 后 `ttft_ms` `3,184` vs `45,221 ms`） |

### 已知局限

- **全 FP32 冷预填充与懒挂载边界**：`B=256` 全 FP32 预填充实测 `344.9–361.2 tok/s`（`192` / `6.8k` 上下文达 Ollama 的 `86.8%–93.0%`；`1.3k` 处为 `76.2%`，主因 Ollama 使用 `n_ubatch=512` 与部分 FP16 激活矩阵乘）。`6.8k` 超长上下文（跨 `2,048` QSA 阈值）下 `B=256` 可能相对 `B=8/128` 出现单点 ULP 分叉（严格逐比特复现可设 `MD_QWEN4_PREFILL_BATCH=128`）；动态 Flash-MoE 将预填充锁在 `B=8` 以保护 L1 2Q 工作集；会话内首次从 `temp=0` 切到 `temp>0` 会承担一次约 `~195 ms` 的 `DFlash2` 懒加载与 tap KV 重同步。
- **推测路由与 `fast-math` 边界**：256 专家 MoE 下宽草稿 `DFlash2 (M=5..7)` 扇出 30–42 个专家（`44.0–51.9 tok/s`），因此贪心默认直连融合 `M=2 MTP`，`DFlash2` 保留给 `temp>0` 采样。在 `MTLMathModeFast` 下 `M=2` 与 `M=1` 前 `230–1,621` 步逐位一致，极少数近并列 Logit 处可能出现 FP32 FMA 结合律单点翻转。
- **`12 GiB` 动态预算的 L2 工作集上限**：`.l2cache` 在触及 `MAKO_L2_MAX_GIB` 上限时已通过崩溃安全 Clock 淘汰适配跨领域切换，但 `12 GiB` 下 `512` Token 活跃非 L1 专家仍超过 `8 GiB` L2 容量（`17.9 tok/s`），重度长生成建议配齐 `16 GiB` 或使用 REAP 裁剪版。
- **静态裁剪属有损压缩 & 适用边界**：REAP 裁剪会引入跨领域 KL 上升，建议与完整原模型并存。动态 Flash-MoE 适用于高稀疏度 MoE（64–256 专家、激活率 `<10%`）；在 4 专家 Top-2 等低稀疏度模型上压缩专家池至低于每层 `top_k` 会引发换页抖动，内存充足时应保持 `auto`/`full`。多段并发 `Range` 下载在单出口带宽打满环境下不突破物理带宽上限。
- **Flash-KV 适用阈值与负结果边界（`v0.8` 分支）**：`Qwen4` 物理池固定为 `4,160` tokens，`prompt <= 4,160` tokens 时**不节省 GPU KV 显存**（短上下文保持默认 `full` 即可）。每步刷新（`ri=1`）属于显著负结果（`8K` 解码跌至 `35.7 ± 1.2 tok/s`，`-24.1%`，`p99=59.28 ms`，默认取 `ri=16`）；`16K` 下 `FP16` 预填充均值 `237.8 ± 17.0 tok/s` 仍低于 `full_fp16`（`-25.9%`）。`.mkvc` 当前仅在 prefill 结束时保存完整序列（尚未在中间 `checkpoint_pos` 断点单独落盘）。通用 GQA/MHA 的 `Quest`（`B=16`）目前已完成合成单测（`md_llm_test` `10A`/`10B` max KL `< 7e-5`），尚待补充真实 GQA 权重长上下文实测。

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
| `~/Library/Caches/Mako/kv_cache/` (`0700` 目录，`kv_store.key` `0600`) | `Flash-KV` 运行期 ARMv8 AES-256-GCM 加密换页文件与 HMAC-SHA256 `.mkvc` 持久前缀快照（进程退出以 `memset_s` 擦除内存密钥，磁盘无明文 Token 或 KV） |
| `runtime.json` (`0600`) | 当前进程随机会话 Bearer Token 与 PID，正常退出时删除 |

仅监听 IPv4 回环 `127.0.0.1:17321` / `17322`，管理接口受随机 `Bearer` 保护，代理接口拒绝浏览器跨域请求并校验固定 `Host`。**非操作系统级进程身份隔离**：同机同用户下可信进程可调用已启用模型别名。

---

## 常见问题

<details>
<summary><b>1. Mako 和 Ollama / LM Studio 是替代关系吗？能不能共存？</b></summary>

可以共存。Mako 通过 `MAP_SHARED` 零拷贝直接读取本机 `~/.ollama/models`（`OLLAMA_MODELS`）和 `~/.lmstudio/models` 中的 GGUF 权重，不复制双份磁盘空间，同时保留独立网关与原生 Metal 推理路径。若需要在受限统一内存机器上跑重负载或复现基准测试，建议先向 Ollama 发送 `keep_alive: 0` 释放其占用的统一内存。

</details>

<details>
<summary><b>2. 16 GB / 24 GB 内存的 Mac，或者把模型放在移动硬盘上，能跑 Qwen4-35B 吗？</b></summary>

可以。Mako 会将 `13.11 GiB` 逐层词嵌入（PLE）保留在 CPU 侧；内存不足以全量常驻时，可开启无损 **Flash-MoE** `budget` 模式，配合内置 NVMe 排他热专家缓存（`.l2cache`）在 `16 GiB` 预算下保持 `33.7 ± 0.4 tok/s`（`100%` SHA-256 逐位一致）。若需要更低的常驻内存，也可运行 `mako prune` 做有损 REAP 静态裁剪。外置硬盘建议使用 USB 3.2 Gen2（10 Gbps）或 Thunderbolt 硬盘盒。

</details>

<details>
<summary><b>3. 什么时候该开启 Flash-KV 分层缓存？</b></summary>

`Qwen4` 下 `Flash-KV` 的 GPU 物理槽固定为 `4,160` tokens，**提示词不超过 `4,160` tokens 时不会节省 GPU KV 显存**，日常短对话保持默认 `full` 即可。当处理长文档/大代码库上下文，或需要跨重启复用长前缀（`.mkvc`）时再开启 `flash_kv`（推荐默认 `ri=16`，可选 `fp16` 或磁盘体积缩减 `1.88×` 的 `q8_0`）。

</details>

<details>
<summary><b>4. 云端 API Key 存在哪里？会不会上传配置或聊天内容？</b></summary>

真实 API Key 仅使用 macOS 登录钥匙串主密钥（`dev.mako.vault.v1`）经独立 Nonce AES-GCM 加密保存在本机 `config.json`（`0600`）中，仅转发请求瞬间在内存注入，不写入 Agent 项目仓库、不回显明文。Mako 没有后台遥测，`activity.jsonl` 与统计汇总只保留元数据，不记录 Prompt、模型回复或 `Authorization` 头。

</details>

<details>
<summary><b>5. 原生 Metal 4 引擎目前支持哪些模型架构与接口协议？</b></summary>

模型架构：`qwen4exp`（`Qwen4-35B-A3B`）、通用稠密 LLM（`llama` / `qwen2` / `qwen3`）、通用 GGUF MoE（`qwen3moe` / `qwen2moe`，支持最高 64 层动态 Flash-MoE）以及 `bert` 原生向量模型（如 `bge-m3:latest`）。  
接口协议：`/v1/messages`、`/v1/messages/count_tokens`、`/v1/chat/completions`、`/v1/responses`、`/v1/embeddings` 与 `/v1/models`。

</details>

---

## 架构细节与开发者文档

<details>
<summary><b>⚙️ 原生 Metal 4 引擎与本机网关底层机制（含架构图）</b></summary>

![Mako 架构总览](docs/assets/architecture-zh.svg)

### 原生 Metal 4 引擎（[`engine/`](engine/)）

1. **自适应无损推测解码与按需草稿挂载**：贪心解码（`temp=0`）默认走融合 `blk.40 MTP (M=2)`（每步约 12 个唯一专家），仅分配 2 槽状态环（`State+KV` `329.7 MiB`、`0 MiB` `DFlash2` 常驻权重）；首次遇到随机采样（`temp>0`）再按需热挂载 5 层块扩散 `DFlash2 (M=8)` + 8 槽状态环 + `4-Gram` 与 Leviathan-Chen 无损拒绝采样。
2. **`13.11 GiB` PLE 的 CPU 按需映射（`PleAccelerator`）**：通过 `192 MiB` 4 路组相联行缓存、8 线程排序 `F_NOCACHE` `pread` 与双缓冲异步预取掩盖缺页延迟。
3. **MoE Autopilot（三级排他换页 + 零文本 REAP 裁剪）**：
   - **Flash-MoE**：协同 `L1` 统一内存 2Q 池、`L2` 内置 APFS NVMe 持久化排他 `.l2cache`（单次 `preadv`、`250 ms` 空闲门控写、触顶时崩溃安全 Clock 槽位原地回收）与 `L3` 外置 SSD，通过 First-Miss Trap-and-Resume 实现 `100%` SHA-256 无损运行。
   - **REAP 裁剪（`md_prune` / `mako prune`）**：`.eprof` 仅累计已提交 Token 的每层专家命中次数与输出范数显著度，支持两遍流式导出（峰值内存 `<50 MiB`）与 `--external-ple` / `--anchor-weight`。
4. **全 FP32 `B=512` 预填充、`32k` 上下文与 4 槽位 LRU 混合前缀缓存**：整合 2D 步长填充 MMA（`64×32` / `32×32`）、256 线程并行 Top-8 直方图路由 + GPU 间接派发冷/热 `mma16` MoE（全常驻 `B=512`，动态 Flash-MoE `B=128`）、4 行寄存器驻留 Gated DeltaNet 递推与单趟因果 GQA / `B=32` QSA 稀疏子批；自动扩展无损 FP16 上下文至 `32,768` tokens，支持原生 OpenAI/Anthropic Tool Calling 与层边界 `<5 ms` 取消。
5. **Flash-KV 分层 NVMe 缓存与持久前缀（`v0.8` 源码分支）**：`QsaTieredKvManager`（`4,160` 固定物理槽 = `2,048` hot ring + `64` sinks + `2,048` working set，配合 `1,024`-token `idx_k_raw` 环与 `tail_cap=64` 避免尾批读放大）与 `QuestTieredKvManager`（`B=16` 外扩舍入 FP16 `[min_k, max_k]` 边界盒）；底层使用 ARMv8 硬件 AES-256-GCM + PMULL GHASH、`F_NOCACHE` 排序连续段合并 + `dispatch_apply` 并行读写，以及 HMAC-SHA256 原子校验与 LRU 淘汰的 `.mkvc` 持久前缀快照。
6. **零拷贝加载与独立 Model Hub**：通过 `MAP_SHARED` 直接加载本机权重，配合外置盘多流顺序 UBC 预热（冷加载 `-24.2%`）、`MTLBinaryArchive` 与 `MTLResidencySet`；内置免登录 ModelScope / `hf-mirror.com` / HuggingFace 在线搜索与 4 路并发 `Range` 下载。

### 本机 Agent 安全网关

- **统一回环入口（`127.0.0.1:17321`）**：占位 Key `mako-local` + 稳定别名（如 `native/local/qwen4:35b-a3b-q4_K_M`、`bailian/project-1/deepseek`）。
- **macOS 钥匙串 AES-GCM 凭证坞**：登录钥匙串主密钥（`dev.mako.vault.v1`）+ 逐项独立 Nonce AES-GCM 落盘（`0600`）。
- **Anthropic ↔ OpenAI 流式桥接**：透明桥接 Claude Code 到 OpenAI 与本机 Metal 路由（含 `thinking_delta`、`text_delta`、`tool_use`），内置 31 个厂商模板、90 天 CNY/USD 费用看板与零遥测安全自升级（SHA-256 + Ed25519 + 原子替换）。

</details>

<details>
<summary><b>🛠️ 目录结构、独立引擎 CLI、源码编译与测试验证</b></summary>

```text
mako/
├── cmd/mako/       # Go 主入口（serve [--headless] / prune / models / resolve / connect / mcp / version）
├── pkg/            # 无头可复用包：makocore（网关、Anthropic↔OpenAI 桥接、统计、SQLite）与 makovault（钥匙串 AES-GCM）
├── macos/ · ui/    # DesktopShellKit.swift + Mako.swift 原生壳；ui/kit/（通用桌面 UI 基座）与 ui/app/（工作台视图）
├── engine/         # 独立 C++20 / Obj-C++ / Metal 4 引擎（include/、metal/、src/、build.sh）
├── scripts/ · skills/mako/ · docs/   # 打包、单测与模拟验收脚本、架构解耦说明与基准报告
```

三层独立复用边界见 [`docs/architecture-decoupling.md`](docs/architecture-decoupling.md)（`engine/`、`pkg/{makocore,makovault}`、`ui/kit/` + `DesktopShellKit.swift`）。

### 独立运行原生 Metal 4 引擎（CLI）

```bash
./engine/build.sh
./build/engine/md_qwen4_run qwen4:35b-a3b-q4_K_M "用简洁的数学语言证明素数有无穷多个。" --max-tokens 256 --temp 0
./build/engine/md_qwen4_run qwen4:35b-a3b-q4_K_M "用 Go 实现一个带取消语义的 SSE 代理。" --memory-mode budget --memory-budget-gib 16 --max-tokens 256 --temp 0
./build/engine/md_qwen4_run qwen4:35b-a3b-q4_K_M "总结以下长文档关键约束。" --kv-mode flash_kv --kv-quant q8_0 --max-seq 32768 --max-tokens 256 --temp 0
./build/engine/md_prune --model qwen4:35b-a3b-q4_K_M --keep-ratio 0.625 --external-ple
./build/engine/md_run qwen3:8b "Explain Apple Silicon Unified Memory." --max-tokens 256
./build/engine/md_serve --port 17322   # 同时编出 md_inspect、md_bench
```

### 构建与验证

```bash
./scripts/build.sh
./build/engine/md_flash_kv_test && ./build/engine/md_expert_test && ./build/engine/md_dflash2_test && ./build/engine/md_serve_test && ./build/engine/md_llm_test
GOARCH=arm64 CGO_ENABLED=1 go test -count=1 -race ./... && GOARCH=arm64 CGO_ENABLED=1 go vet ./...
node --check ui/app/app.js && node --check ui/app/native.js && node --test scripts/*.test.cjs
# 隔离目录模拟端到端验收（不调用真实付费厂商）：
# python3 scripts/mock_provider.py  |  MAKO_DATA_DIR="$PWD/.local/acceptance" build/Mako.app/Contents/MacOS/Mako &  |  python3 scripts/acceptance.py --data-dir .local/acceptance
```

</details>

---

## 参考与许可

个人模型入口交互思路参考了 [Magpie](https://github.com/yetone/magpie)（未复制其源码或资产）；`Flash-KV` 设计借鉴了 `HorizonKV`、`Quest` / `BasinKV` 与 `oMLX` 的分页缓存思路；原生 Metal 4 引擎与推测/MoE/分层 KV 架构均由本仓库从零独立实现。完整设计与验收报告见 [`docs/specs/`](docs/specs/) 与 [`docs/reports/`](docs/reports/)。

<div align="center">
  <br />
  <sub><a href="LICENSE">MIT License</a> © 2026 <a href="https://github.com/vibeinging">vibeinging</a></sub>
</div>
