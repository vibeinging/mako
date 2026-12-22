# ModelDock v0.4.0 — 原生 Metal 推理引擎产品化与多轨并行验收报告

日期：2026-12-21 · 硬件环境：Apple M4 Pro（16 GPU Core / 64 GB 统一内存 / macOS 26.3.1 / Metal 4） · 产物形态：`ModelDock Next.app`（`9.6 MB`，零 Python、零 Electron、零 `llama.cpp`）

> 严格合规声明（依据 `AGENTS.md`）：
> 1. 本文档严格区分 **A. 本地模拟与单元测试结果** 与 **B. 真实 33.60 GiB `qwen4:35b-a3b-q4_K_M` 实机端到端验收结果**，绝不将本地模拟结果表述为真实模型通过。
> 2. 本文档仅记录架构设计、数值指标与通过/失败状态，不包含任何真实 API Key、请求正文、模型回复内容或个人信息。

---

## 1. v0.4.0 架构升级总览（3 轨并行交付）

### Track A：原生 Metal 引擎内核加速与长上下文（`engine/`）
- **批量 `M=8` 单次权重读取 Prefill + 零 CPU 同步专家去重 MoE**（[md_qwen4_kernels.metal](../../engine/metal/md_qwen4_kernels.metal)、[md_qwen4.mm](../../engine/src/md_qwen4.mm)）：
  - 新增 `q4e_gemm_q4_32_mb` / `q4e_gemm_q4k_mb` / `q4e_gemm_q6k_mb` / `q4e_gemm_bf16_mb`，4 SIMDgroup（128 线程）对最多 `B=8` 个 token 只读一次权重完成 FP32 累加。
  - 新增 GPU 端零同步专家去重批量 MoE（`q4e_moe_logits_mb` → `q4e_moe_topk_dedup_mb` → `q4e_moe_gate_up_mb` → `q4e_moe_down_reduce_{q6k,q4k}_mb`），8-token 窗口内共享专家与重复激活路由专家均仅加载一次权重。
- **混合前缀状态快照缓存（Hybrid Prefix State Cache）**：
  - 同时跟踪 Full-Attention KV、30 层 Gated DeltaNet 循环态（`gdn_state` + `gdn_conv_hist`）、Layer 1 PLE 卷积历史与 `blk.40` MTP KV。
  - 支持两种命中路径：`active_seq` 0-copy 直接续接（多轮对话连续追加）与 `~63 MiB` `HybridCheckpoint` 检查点快速恢复（重新生成 / 固定系统提示词复用）。
- **>2048 长上下文精确 QSA Block-4 稀疏索引器**：
  - 在 10 层主干全注意力与 `blk.40` 接入 `indexer.{q_proj,k_proj,q_norm,k_norm}`（`BF16`/`F32`），每 4 个 token 池化后按首 token 位置 `4*b` 执行 IMRoPE；`seq_len <= 2048` 保持零开销稠密路径，`seq_len > 2048` 启用 4-pass 基数 Top-512 块选择 + 尾部 token（`<= 2051`）稀疏 Flash Decode，默认 `max_seq_len = 8192`。
- **完整采样、防注入多轮模板与原子取消**：
  - `Tokenizer::encode_chat_messages`（[md_tokenizer.cpp](../../engine/src/md_tokenizer.cpp)）按真实 `qwen4exp` GGUF 模板编码多轮对话与 `<think>` 控制流，正文一律 `parse_special=false` 防止控制符注入。
  - 支持 `temperature` / `top_k` / `top_p` / `repeat_penalty` / `seed`，并在 `Qwen4Engine` 与 `NativeLlmEngine` 每批 Prefill / 每步 Decode 检查 `std::atomic<bool>* cancel_flag`。
- **零拷贝本地模型自动发现**（[md_gguf.cpp](../../engine/src/md_gguf.cpp)）：
  - 仅读取 GGUF 头部元数据，自动扫描 Ollama（兼容 `manifests`、`manifests-v2/ollama.com` 及 GUI PATH 安全的 `ollama list` 外置盘目录）与 LM Studio（`~/.lmstudio/models`）。

### Track B：`md_serve` 纯原生常驻守护进程与内存压力保护（`engine/src/md_serve.mm`）
- 单一 `484 KB` 原生 ARM64 二进制（[md_serve.h](../../engine/include/md_serve.h)、[md_serve.mm](../../engine/src/md_serve.mm)、[md_serve_main.cpp](../../engine/src/md_serve_main.cpp)），提供 `/health`、`/v1/engine/status`、`/v1/models`、`/v1/engine/load`、`/v1/engine/unload` 与 `/v1/chat/completions`（流式 SSE + 非流式 JSON）。
- **流式 `<think>...</think>` 状态机（`ThinkStreamSplitter`）**：按 `prompt_starts_in_think` 区分起始状态，跨任意分片边界缓冲半截标签，零泄露分离 `delta.reasoning_content` 与 `delta.content`。
- **Bundle 安全路径解析**：通过 `_NSGetExecutablePath` 自动定位 App 包内 `../Resources/metal/` 并将 `MTLBinaryArchive` 写入 `~/Library/Caches/ModelDock/metal/`（`0700`），从 `cwd="/"` 启动无报错。
- **macOS 内存压力治理 + 断连取消**：接入 `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`（`WARN` 清前缀快照，`CRITICAL` 自动释放显存）、`--parent <pid>` 看门狗、忽略 `SIGPIPE` + `SO_NOSIGPIPE`，并通过 `poll(15ms)` 实时监测客户端断开。

### Track C：Go 控制面托管、Anthropic 桥接、桌面原生引擎 UI 与并存测试 App
- **进程托管与控制面 API**（[native.go](../../internal/dock/native.go)、[server.go](../../internal/dock/server.go)）：`NativeManager` 按需唤醒/优雅退出 `md_serve`，新增 `/api/native/{status,bootstrap,load,unload}`（全部受 `Bearer <Server.Token>` 与同源校验保护）。
- **Anthropic `/v1/messages` ↔ OpenAI 协议桥接**（[anthropic_bridge.go](../../internal/dock/anthropic_bridge.go)）：对 `openai` 协议路由支持 Anthropic Messages 流式与非流式转换（含 `thinking_delta`、`text_delta`、`tool_use` 与 `count_tokens`），同时保持原生 `anthropic` 账户直通与凭证隔离不变。
- **桌面端原生引擎工作台**（[native.js](../../ui/native.js)、[native.css](../../ui/native.css)、[chat.js](../../ui/chat.js)、[providers.json](../../ui/providers.json)）：中性 `desktop-tool` 风格，提供一键导入本机模型、显存与速度遥测卡片、释放显存按钮及对话消息底栏速度标签。
- **独立并存测试 App（`ModelDock Next.app`）**（[build-next.sh](../../scripts/build-next.sh)、[ModelDock.swift](../../macos/ModelDock.swift)、[main.go](../../cmd/modeldock/main.go)）：支持独立 `CFBundleIdentifier`（`dev.modeldock.desktop.next`）、独立端口（`127.0.0.1:17331` / `17332`）与独立数据目录（`~/Library/Application Support/ModelDockNext`），与日常使用中的 `/Applications/ModelDock.app`（`17321`）完全隔离并存。

---

## 2. A. 本地模拟与自动化单元测试结果（非真实大模型）

| 套件 | 命令 | 结果 | 覆盖重点 |
| --- | --- | --- | --- |
| C++ 引擎单元测试 | `./build/engine/md_llm_test` | **4/4 PASS** | 248K BPE 往返、`encode_chat_messages` 防注入、4 层 Qwen3 CPU/GPU `Q4_K`/`Q4_32` 8/8 等价性、Prefix KV 复用、`cancel_flag`（预取消/中途取消）、`repeat_penalty`、`peek_gguf_arch` 与 `list_local_gguf_models` |
| `md_serve` 守护进程单测 | `./build/engine/md_serve_test` | **6/6 PASS** | JSON RFC 8259 + UTF-16 代理对、`ThinkStreamSplitter` 逐字节与随机分片零泄露、Bundle 路径解析、回环 HTTP/SSE、畸形 JSON 400、断连取消（模拟延迟 `0–3 ms`，无 SIGPIPE 崩溃） |
| Metal 算子微基准 | `./build/engine/md_bench` | **13/13 PASS** | `Q4_32` GEMV、融合 RMSNorm+SwiGLU、Metal 4/3 MoE、MMA M=8、Split-K Flash Decode（`D=128/256`）、零拷贝 `Q4_K`/`Q6_K` 权重校验 |
| 前端 UI / 模板测试 | `node --test scripts/*.test.cjs` | **14/14 PASS** | 主题、Markdown 渲染、厂商表单、`native-metal` 模板、`native.js` 与 `chat.js` 遥测格式化 |
| Go 网关与代理 6 维并发回归 | `CGO_ENABLED=1 go test -race ./internal/...` | **PASS（0 race）** | 针对本地 `httptest` 模拟上游验证：**1. 流式**（OpenAI SSE + Anthropic 桥接 SSE）、**2. 取消**（上下文中止与 `outcome=cancelled`）、**3. 错误**（400/500/502/畸形体）、**4. 重复与并发请求**（并发流式 + SQLite `retry`/`regenerate` 无重复）、**5. 鉴权与凭证隔离**（`/api/native/*` 401/403、`/v1/*` 拒绝 `Origin`、本机 `local` Key 与云端 Key 零串扰）、**6. 重启持久化**（`bootstrap` 写入 `config.json` 重载保留） |

---

## 3. B. 真实 33.60 GiB `qwen4:35b-a3b-q4_K_M` 实机端到端验收结果

以下全部为本机真实 33.60 GiB `qwen4:35b-a3b-q4_K_M`（外置盘 `/Volumes/ExternalSSD/ollama-models`）实测数据，由已签名安装版 App 二进制从 `cwd="/"` 启动运行（使用独立临时 `MODELDOCK_DATA_DIR` 隔离，未改动个人数据目录）：

| 实机验收项 | 实测指标 | 结论 |
| --- | --- | --- |
| **1. `B=1` vs `B=8` 批量 Prefill 等价性与热态吞吐**（100 prompt tok + 64 gen tok；42 prompt tok + 128 gen tok） | `B=8` 热态 Prefill **`76.2–76.4 tok/s`**（相对先前 `B=1` 热态 `50–58 tok/s` 提速 **+35%~+50%**）；64/64 token **`first_tok=EXACT \| full_seq=EXACT`**；热态 `blk.40` MTP Decode **`55.9 tok/s`**（相对本机 Ollama `41.4 tok/s` 提速 **`+35.0%`**，MTP 接受率 `78.9%`） | **PASS** |
| **2. 已安装 Bundle `cwd="/"` 启动 + 零拷贝加载** | 版本 `0.4.0`；自动发现并导入 2 个支持模型（跳过非对话嵌入模型）；模型加载耗时 **`1.01–1.14 s`**；GPU 占用 **`20.55 GiB`**，PLE 懒加载省去 **`13.11 GiB`**，State+KV **`329.7 MiB`**，内存压力 `normal` | **PASS** |
| **3. OpenAI `/v1/chat/completions` 流式 SSE + `<think>` 拆分** | 162 SSE chunk，63 prompt tok / 160 gen tok，MTP 接受率 **`87.1%`**，`<think>`/`</think>` 标签 **0 泄露**，正确输出 `delta.reasoning_content`、`usage` 与 `x_modeldock_native` | **PASS** |
| **4. 多轮 Hybrid Prefix State Cache 命中**（343 prompt tok） | 命中复用 **`241 / 343` token（`70.3%` 命中率）**，`x_modeldock_native.cached_prefix_tokens` 与 `usage.prompt_tokens_details.cached_tokens` 一致；独立多轮等价性测试确认 `exact_seq=EXACT` 且预填充提速 **2.12×** | **PASS** |
| **5. 客户端中途断连取消与立即恢复** | 接收 12 chunk 后断开 TCP 套接字，引擎在 **`38.9–39.5 ms`** 内回到 `busy=false`；紧接发起的恢复请求正常完成且流式输出健康 | **PASS** |
| **6. Anthropic `/v1/messages` 协议桥接实测** | 对本地别名 `native/local/qwen4:35b-a3b-q4_K_M` 发起流式请求，返回完整 Anthropic 生命周期（`message_start` → `thinking_delta` → `message_stop`，31 events） | **PASS** |
| **7. 显存释放与父子进程联动退出** | `/api/native/unload` 清空加载态；主服务 `SIGTERM` 退出后，托管的 `md_serve` 子进程自动退出无残留 | **PASS** |
| **8. `ModelDock Next.app` 与现有 `ModelDock.app` 并存验证** | `127.0.0.1:17321`（原 `ModelDock.app`）与 `127.0.0.1:17331`（新 `ModelDock Next.app`，独立数据目录 `~/Library/Application Support/ModelDockNext`）同时返回 HTTP 200，`ModelDock Next` 已预导入本地原生模型路由 | **PASS** |
