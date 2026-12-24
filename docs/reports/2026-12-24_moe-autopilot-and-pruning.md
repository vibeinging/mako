# Mako MoE Autopilot（Flash-MoE 弹性专家缓存 + 日常热点画像 + REAP 垂类裁剪）验收报告

日期：2026-12-24 · 分支：`feature/moe-autopilot` · 公共契约：[md_expert.h](../../engine/include/md_expert.h)

---

## 1. 架构与交付清单

本次基于 Antigravity 与本机 ChatGPT（`gpt-6.3-astra`）联合方案，采用 4 个互不重叠文件切片并行实现并集成以下三层「默认全自动、零配置演进」能力：

1. **统一专家布局、零文本日常画像与流式 REAP 裁剪底座**（[md_expert.h](../../engine/include/md_expert.h)、[md_expert.mm](../../engine/src/md_expert.mm)、[md_gguf.cpp](../../engine/src/md_gguf.cpp)、[md_prune_main.cpp](../../engine/src/md_prune_main.cpp)、[md_expert_test.cpp](../../engine/src/md_expert_test.cpp)）
   - `inspect_qwen4_expert_layout`：自动解析每层可变专家数（`8..256`）、量化格式分桶（如 `Q4_K/Q4_K`、`Q4_K/Q6_K`、`Q5_K/Q6_K`）、外部 PLE 元数据（`mako.ple.external_*`）以及 `WarmPlan` 非动态预热区间。
   - `ExpertProfile`（`.eprof` v1，`168,144` 字节，`0600` 权限，FNV-1a 校验）：仅累计每层专家的命中次数与 REAP 显著度（零 Prompt、零回复、零 Token ID），自动评估日常分布收敛度（`evaluate_slim_readiness`）。
   - `ExpertCacheManager`：按量化格式组合分桶分配 `MTLResourceStorageModeShared` 槽池 + `int32_t[40 * 256]` GPU 页表；支持单层最多 64 个活跃专家锁定防互踢（`pin_count`）、`F_NOCACHE` 8 线程并行 `pread`、内存压力下 `trim_under_pressure()` 实机释放显存段，以及外置盘模型在内置盘剩余空间 `> 28 GiB` 时的异步热专家内置 NVMe 镜像。
   - `prune_qwen4_gguf`：基于归一化显著度 + 浅层保护系数与单位字节增益贪心分配每层保留专家数（8 的倍数），两遍流式 GGUF 重写（不解量化，支持独立包与 `--external-ple` 内置盘精简包），输出自动落入 `~/Library/Application Support/Mako/models/` 并被 `list_local_gguf_models()` 自动发现。
2. **Qwen4 Metal 4 可变专家数内核与 Flash-MoE 精确陷阱续跑**（[md_qwen4.h](../../engine/include/md_qwen4.h)、[md_qwen4.mm](../../engine/src/md_qwen4.mm)、[md_qwen4_kernels.metal](../../engine/metal/md_qwen4_kernels.metal)、[md_qwen4_run.cpp](../../engine/src/md_qwen4_run.cpp)）
   - 全路径 Router / Top-K 支持每层独立 `n_experts`（`8..256`）与物理槽表映射。
   - `Prologue → 自适应窗口 Trunk（First-Miss Trap & Resume，保护 b_cur / b_res_hc / b_hc_lo / GDN / KV / QSA Indexer）→ Epilogue（DFlash2 注入 + MTP KV + LM Head）`，保持 `blk.40` MTP 常驻，并与全量模式保持 100% 逐位一致。
   - 两阶段防污染统计：GPU 写入步级观测，CPU 仅将最终接受的 `commit_A` 个 Token 合并进 `.eprof`，彻底杜绝被拒绝推测草稿分支污染裁剪画像。
3. **原生引擎守护进程、Go 控制面与极简桌面端交互**（[md_serve.h](../../engine/include/md_serve.h)、[md_serve.mm](../../engine/src/md_serve.mm)、[cmd/mako/main.go](../../cmd/mako/main.go)、[internal/dock/native.go](../../internal/dock/native.go)、[ui/native.js](../../ui/native.js)、[ui/native.css](../../ui/native.css)、[ui/app.js](../../ui/app.js)）
   - `md_serve` 持久化内存模式（`auto` / `full` / `budget`）覆盖显式加载与对话自动唤醒；动态模式下 `WarmPlan` 跳过 18.65 GiB 路由专家区避免无效读盘；`DISPATCH_MEMORYPRESSURE_WARN` 自动调用 `trim_expert_cache(0.60)`。
   - 新增 `/v1/engine/autopilot` 与异步 `/v1/engine/prune`（Go 控制面经 `/api/native/{autopilot,prune}` 鉴权代理，导出完成后幂等导入本地路由）；新增 `mako prune` CLI；前端以中性克制交互提供内存档位切换、实时专家命中率显示、成熟度自动提示与一键生成精简版弹窗。

---

## 2. 合成与单元测试结果（非真实模型实测）

| 测试项 | 命令 | 结果 |
| --- | --- | --- |
| 全量构建与签名 | `./scripts/build.sh` | PASS（10 个原生 C++/Metal 工具 + `11 MB` `Mako.app`，零编译警告） |
| 专家布局 / 画像 / 缓存 / 裁剪单测 | `./build/engine/md_expert_test` | PASS（含 64 专家锁定、缩容、独立与外部 PLE 裁剪逐字节校验） |
| DFlash2 算子单测 | `./build/engine/md_dflash2_test` | PASS（9/9，含真草稿 GGUF `8.18 ms`） |
| 守护进程 HTTP / Autopilot / 裁剪生命周期 | `./build/engine/md_serve_test` | PASS（10/10，含断连 `3 ms` 取消、重载继承与异步裁剪取消） |
| 通用 LLM / 分词器 / 本地模型发现单测 | `./build/engine/md_llm_test` | PASS（4/4） |
| Go 竞态检测与静态检查（非缓存） | `GOARCH=arm64 CGO_ENABLED=1 go test -count=1 -race ./... && go vet ./...` | PASS（含鉴权隔离、并发导入、遗留钥匙串 AAD 兼容） |
| 前端语法与 UI 逻辑单测 | `node --check ui/app.js && node --check ui/native.js && node --test scripts/*.test.cjs` | PASS（20/20） |

---

## 3. 真实 35B 硬件端到端实测（Apple M4 Pro，64 GB 统一内存）

> 以下结果均在真实 `33.60 GiB` `qwen4:35b-a3b-q4_K_M` 上运行（使用隔离临时 `MAKO_DATA_DIR`，未触碰个人数据目录，不记录任何提示词或回复正文）。

### 3.1 Full 模式 vs `10 GiB` 动态 Flash-MoE 逐位一致性对比（64 tok 贪心，`temp=0`）

| 指标 | Full 模式（全量常驻） | Flash-MoE（`10 GiB` 预算，强制动态） | 说明 |
| --- | ---: | ---: | --- |
| 稠密权重 GPU 占用 | `19.80 GiB`（含全部专家） | **`1.64 GiB`** | 动态模式不映射 40 层路由专家 |
| Repacked Q4_32 + 专家槽池 | `0.75 GiB` + `0` | `0.75 GiB` + **`6.51 GiB`** | 含 2 个格式分桶槽池 |
| State + KV + DFlash2 | `887.6 MiB` | `887.6 MiB` | 含 `blk.40` MTP 与 5 层 DFlash2 |
| **总 GPU 内存占用** | **`21.42 GiB`** | **`9.77 GiB`** | **节省 `11.65 GiB`（`-54.4%`）** |
| CPU PLE 占用 | `0 GiB` GPU（`13.11 GiB` CPU mmap） | `0 GiB` GPU（`13.11 GiB` CPU mmap） | 一致 |
| 推测解码统计 | `mean_accept_len=2.37` (`dflash 23/52`, `mtp 13/15`) | `mean_accept_len=2.37` (`dflash 23/52`, `mtp 13/15`) | **连推测接受序列都完全一致** |
| 输出字节 SHA-256 | `c6b8d493…5a75b53` (`253 B`) | `c6b8d493…5a75b53` (`253 B`) | **100% Bit-Exact 一致** |
| 解码吞吐（冷池外置盘实测） | `50.0 tok/s` | `16.0 tok/s`（`82.08%` 命中，`2043` traps） | 首次冷池外置盘兜底；内置盘/长会话热池后命中率更高 |

### 3.2 日常画像 `.eprof` 与真实 35B 分层自适应 REAP 裁剪（`--external-ple`，`keep-ratio=0.50`）

- **`.eprof` 持久化**：自动生成于隔离数据目录 `profiles/*.eprof`，权限严格为 **`0600`**，大小 **`168,144` 字节（`164.2 KiB`）**。
- **流式裁剪性能**：
  - 源模型：`33.60 GiB`（`256` 专家/层） → 精简模型（`--external-ple`，平均保留 **`128` 专家/层**，校准显著度覆盖率 **`99.26%`**）；
  - 输出文件体积：**`11.36 GiB`**（`12,199,851,648` 字节，比原文件缩小 **`66.2%`**，可直接放入 Mac 内置 NVMe SSD）；
  - 导出总耗时：**`11.58 s`**；
  - 进程峰值常驻内存（`maximum resident set size`）：**`45.8 MiB`**（远低于 `512 MiB` 目标上限）。
- **精简后变宽 + 外部 PLE GGUF 真实推理实测**：
  - GPU 权重占用：**`10.68 GiB` ZeroCopy + `0.75 GiB` Repacked = `11.43 GiB`**（对比原模型 `20.55 GiB` 降低 **`44.4%`**），PLE 保持 `0 GiB` GPU 显存；
  - 实测速度（`DFlash2 + MTP` 自动生效）：Prefill **`108.1 tok/s`**，Decode **`48.9 tok/s`**（`mean_accept_len = 2.00`，`mtp_acc = 20/23`）。
