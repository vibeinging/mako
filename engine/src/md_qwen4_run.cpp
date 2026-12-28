#include <algorithm>
#include <chrono>
#include <cmath>
#include <charconv>
#include <cstring>
#include <sstream>
#include <fstream>
#include <iterator>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace mdock { class ExpertProfile; }
#include "md_qwen4.h"

namespace {
bool positive_uint(const char* value, uint32_t limit, uint32_t& result) {
  auto end = value + std::strlen(value);
  const auto parsed = std::from_chars(value, end, result);
  return parsed.ec == std::errc{} && parsed.ptr == end && result && result <= limit;
}

// Accept decimal whitespace-separated IDs and native little-endian int32 arrays.
bool read_ids(const std::string& bytes, std::vector<int32_t>& ids) {
  if (bytes.empty()) return false;
  if (bytes.find(char(0)) != std::string::npos) {
    if (bytes.size() % sizeof(int32_t)) return false;
    ids.resize(bytes.size() / sizeof(int32_t));
    std::memcpy(ids.data(), bytes.data(), bytes.size());
    return std::all_of(ids.begin(), ids.end(), [](int32_t id) { return id >= 0; });
  }
  std::istringstream input(bytes);
  for (std::string word; input >> word;) {
    int32_t id = 0;
    const char* end = word.data() + word.size();
    auto parsed = std::from_chars(word.data(), end, id);
    if (parsed.ec != std::errc{} || parsed.ptr != end || id < 0) return false;
    ids.push_back(id);
  }
  return !ids.empty();
}
} // namespace

int main(int argc, char** argv) {
  const bool has_model = argc > 1 && argv[1][0] != '-';
  std::string model = has_model ? argv[1] : "qwen4:35b-a3b-q4_K_M";
  std::string prompt = "用中文简要列举 5 条 Apple Silicon 统一内存架构对本地大模型推理的核心优势。";
  uint32_t max_tokens = 128;
  int runs = 2;
  bool raw = false;
  bool debug = false;
  bool no_think = false;
  bool multi_turn_test = false;
  bool compare_prefill = false;
  bool compare_dflash = false;
  bool bench_dflash_suite = false;
  float temperature = 0.0f;
  mdock::Qwen4LoadOptions opts;

  std::string prompt_file, ids_file, eval_path;
  std::vector<int32_t> input_ids;
  uint32_t eval_tokens = 0;
  auto& kv = opts.kv_config;
  mdock::apply_flash_kv_env_overrides(kv);
  std::string calibration_file;
  for (int i = has_model ? 2 : 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--kv-no-encrypt") kv.encrypt_spill = false;
    else if (a == "--kv-no-persist") kv.persist_prefix_disk = false;
    else if (a == "--kv-sync-prefetch") kv.async_prefetch = false;
    else if (a == "--kv-prefill-exact") kv.prefill_exact_all = true;
    else if (a == "--kv-mode" || a == "--kv-quant" || a == "--kv-refresh" ||
             a == "--kv-cache-dir" || a == "--eval-kl-out" || a == "--eval-tokens" ||
             a == "--prompt-file" || a == "--token-ids-file" || a == "--max-seq") {
      if (++i >= argc || !argv[i][0]) {
        std::fprintf(stderr, "Missing value for %s\n", a.c_str());
        return 2;
      }
      bool ok = true;
      if (a == "--kv-mode") ok = mdock::parse_flash_kv_mode(argv[i], kv.mode);
      else if (a == "--kv-quant") ok = mdock::parse_flash_kv_quant(argv[i], kv.quant);
      else if (a == "--kv-refresh") ok = positive_uint(argv[i], 128u, kv.refresh_interval);
      else if (a == "--max-seq") {
        if (std::strcmp(argv[i], "0") == 0) opts.max_seq_len = 0;
        else ok = positive_uint(argv[i], UINT32_MAX, opts.max_seq_len);
      }
      else if (a == "--eval-tokens") ok = positive_uint(argv[i], 262143u, eval_tokens);
      else if (a == "--kv-cache-dir") kv.cache_dir = argv[i];
      else if (a == "--prompt-file") prompt_file = argv[i];
      else if (a == "--token-ids-file") ids_file = argv[i];
      else eval_path = argv[i];
      if (!ok) { std::fprintf(stderr, "Invalid value for %s\n", a.c_str()); return 2; }
    }
    else if (a == "--force-dynamic-moe") opts.force_dynamic_moe = true;
    else if (a == "--soft-moe-policy" || a == "--soft-moe-seed" || a == "--prefill-prec") {
      if (++i >= argc || !argv[i][0]) {
        std::fprintf(stderr, "Missing value for %s\n", a.c_str());
        return 2;
      }
      bool ok;
      if (a == "--soft-moe-policy") {
        ok = mdock::parse_soft_moe_policy(argv[i], opts.soft_moe_policy);
      } else if (a == "--prefill-prec") {
        ok = mdock::parse_qwen4_prefill_precision(argv[i], opts.prefill_precision);
      } else {
        const char* end = argv[i] + std::strlen(argv[i]);
        const auto result = std::from_chars(argv[i], end, opts.soft_moe_seed);
        ok = result.ec == std::errc{} && result.ptr == end;
      }
      if (!ok) {
        std::fprintf(stderr, "Invalid value for %s\n", a.c_str());
        return 2;
      }
    }
    else if (a == "--memory-mode" || a == "--memory-budget-gib" || a == "--calibrate") {
      if (++i >= argc || !argv[i][0]) {
        std::fprintf(stderr, "Missing value for %s\n", a.c_str());
        return 2;
      }
      if (a == "--memory-mode") {
        const std::string mode = argv[i];
        if (mode != "auto" && mode != "full" && mode != "budget" && mode != "soft_moe") {
          std::fprintf(stderr, "Expected --memory-mode auto|full|budget|soft_moe\n");
          return 2;
        }
        opts.memory_mode = mdock::parse_expert_memory_mode(mode);
      } else if (a == "--memory-budget-gib") {
        char* end = nullptr;
        const double bytes = std::strtod(argv[i], &end) * 1073741824.0;
        if (*end || !std::isfinite(bytes) || bytes < 1 || bytes >= 0x1p64) {
          std::fprintf(stderr, "Invalid memory budget in GiB\n");
          return 2;
        }
        opts.memory_budget_bytes = static_cast<uint64_t>(bytes);
      } else {
        calibration_file = argv[i];
      }
    }
    else if (a == "--max-tokens" && i + 1 < argc) max_tokens = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--runs" && i + 1 < argc) runs = std::atoi(argv[++i]);
    else if ((a == "--ctx" || a == "--max-seq-len") && i + 1 < argc) opts.max_seq_len = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--temp" && i + 1 < argc) temperature = static_cast<float>(std::atof(argv[++i]));
    else if (a == "--no-repack") opts.repack_q4k_dense = false;
    else if (a == "--no-mtp") opts.enable_mtp = false;
    else if (a == "--no-dflash") opts.enable_dflash = false;
    else if (a == "--no-ngram") opts.enable_ngram = false;
    else if (a == "--dflash" && i + 1 < argc) opts.dflash_path = argv[++i];
    else if (a == "--max-draft" && i + 1 < argc) {
      int v = std::atoi(argv[++i]);
      opts.dflash_max_draft = static_cast<uint32_t>(std::clamp(v, 1, 7));
    }
    else if (a == "--no-think") no_think = true;
    else if (a == "--multi-turn-test") multi_turn_test = true;
    else if (a == "--compare-prefill") compare_prefill = true;
    else if (a == "--compare-dflash") compare_dflash = true;
    else if (a == "--bench-dflash-suite") bench_dflash_suite = true;
    else if (a == "--raw") raw = true;
    else if (a == "--debug") debug = true;
    else if (a[0] != '-') prompt = a;
  }

  if (!prompt_file.empty() && !ids_file.empty()) {
    std::fprintf(stderr, "Choose one input file\n");
    return 2;
  }
  if (!prompt_file.empty() || !ids_file.empty()) {
    std::ifstream file(ids_file.empty() ? prompt_file : ids_file, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(file)), {});
    if (file.bad() || bytes.empty() || (!ids_file.empty() && !read_ids(bytes, input_ids))) {
      std::fprintf(stderr, "Cannot read input or invalid token IDs\n");
      return 2;
    }
    if (ids_file.empty()) prompt = std::move(bytes);
  }
  std::vector<std::string> calibration;
  if (!calibration_file.empty()) {
    std::ifstream input(calibration_file);
    if (!input || input.peek() == std::ifstream::traits_type::eof()) {
      std::fprintf(stderr, "Cannot read calibration data or file is empty\n");
      return 2;
    }
    calibration.emplace_back(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    opts.enable_mtp = opts.enable_dflash = false;
  }
  auto engine = std::make_unique<mdock::Qwen4Engine>();
  std::string err;
  if (!engine->load(model, opts, err)) {
    std::fprintf(stderr, "Qwen4 load failed: %s\n", err.c_str());
    return 1;
  }
  const auto& st0 = engine->stats();
  std::fprintf(stderr, "[Prefill] precision=%s mpp_active=%d\n",
               st0.prefill_precision.c_str(), st0.mpp_active);
  const auto& soft = st0.soft_moe;
  if (soft.active) {
    std::fprintf(stderr, "[SoftMoE] policy=%s seed=%u total=%u native=%u q2=%u native_bytes=%llu "
                 "q2_bytes=%llu cache_hit=%d transcode_ms=%.2f retained_qerr_fraction=%.6f\n",
                 soft.policy.c_str(), opts.soft_moe_seed, soft.total_experts, soft.hot_native_experts,
                 soft.cold_q2_experts, (unsigned long long)soft.hot_native_bytes,
                 (unsigned long long)soft.cold_q2_bytes, soft.q2cache_hit, soft.transcode_ms,
                 soft.retained_qerr_fraction);
  }
  std::fprintf(stderr,
               "[Mako Native Qwen4-35B-A3B] load=%.1f ms (shader=%.1f ms hit=%s, repack=%.1f ms, dflash=%s, mtp=%s)\n"
               "  GPU ZeroCopy=%.2f GiB | Repacked Q4_32=%.2f GiB | CPU PLE mmap=%.2f GiB (0 GPU RAM!) | State+KV=%.1f MiB\n",
               st0.load_ms, st0.shader_ms, st0.binary_archive_hit ? "yes" : "no", st0.repack_ms,
               st0.dflash_enabled ? "on" : "off", st0.mtp_enabled ? "on" : "off",
               st0.gpu_zerocopy_bytes / 1073741824.0, st0.gpu_repacked_bytes / 1073741824.0,
               st0.cpu_ple_mmap_bytes / 1073741824.0, st0.state_kv_bytes / 1048576.0);

  struct CacheReport {
    const mdock::Qwen4Engine& engine;
    ~CacheReport() {
      const auto fk = engine.flash_kv_stats();
      if (fk.active || fk.disk_prefix_hits || fk.disk_prefix_saves) {
        std::fprintf(stderr,
                     "[FlashKV] active=%d mode=%s quant=%s enc=%d async=%d max_seq=%u phys_tok=%u ri=%u "
                     "gpu_kv_mib=%.2f full_equiv_mib=%.2f nvme_kv_mib=%.2f wr_mib=%.2f rd_mib=%.2f "
                     "refreshes=%llu async_hits=%llu io_wait_ms=%.2f "
                     "disk_hits=%llu disk_saves=%llu disk_mib=%.2f\n",
                     fk.active ? 1 : 0, fk.mode.c_str(), fk.quant.c_str(),
                     fk.encrypted ? 1 : 0, fk.async_prefetch ? 1 : 0,
                     fk.max_seq_len, fk.phys_gpu_tokens, fk.refresh_interval,
                     fk.gpu_kv_bytes / 1048576.0, fk.full_equiv_kv_bytes / 1048576.0,
                     fk.nvme_kv_bytes / 1048576.0, fk.nvme_write_bytes / 1048576.0,
                     fk.nvme_read_bytes / 1048576.0,
                     static_cast<unsigned long long>(fk.refreshes),
                     static_cast<unsigned long long>(fk.async_prefetch_hits),
                     fk.io_wait_ms,
                     static_cast<unsigned long long>(fk.disk_prefix_hits),
                     static_cast<unsigned long long>(fk.disk_prefix_saves),
                     fk.disk_prefix_bytes / 1048576.0);
      }
      const auto c = engine.expert_cache_stats();
      if (!c.active) return;
      std::fprintf(stderr,
                   "Expert cache %.2f/%.2f GiB | expert hits %.2f%% | layer hits %.2f%% | "
                   "traps %llu | SSD %.1f MiB | mirror %.1f MiB | "
                   "l2_hits %llu (%.1f%% of misses, %.1f MiB read, %.1f MiB wr) | l3_ext %.1f MiB | I/O %.1f ms\n",
                   c.resident_bytes / 1073741824.0, c.capacity_bytes / 1073741824.0,
                   c.expert_hit_rate() * 100, c.layer_hit_rate() * 100,
                   static_cast<unsigned long long>(c.layer_traps), c.ssd_read_bytes / 1048576.0,
                   c.nvme_mirror_bytes / 1048576.0,
                   static_cast<unsigned long long>(c.l2_nvme_hits),
                   c.l2_hit_rate_of_misses() * 100.0,
                   c.l2_nvme_read_bytes / 1048576.0,
                   c.l2_written_bytes / 1048576.0,
                   c.l3_external_read_bytes / 1048576.0,
                   c.io_wait_ms);
    }
  } report{*engine};
  if (!calibration.empty()) {
    if (!engine->calibrate_texts(calibration, nullptr, err)) {
      std::fprintf(stderr, "Calibration failed: %s\n", err.c_str());
      return 1;
    }
    std::fprintf(stderr, "Calibration complete, profile tokens=%llu\n",
                 static_cast<unsigned long long>(engine->expert_profile().observed_tokens()));
    return 0;
  }

  auto build_single_prompt = [&](const std::string& p) -> mdock::FormattedChatPrompt {
    if (raw) {
      mdock::FormattedChatPrompt fp;
      fp.token_ids = engine->tokenizer().encode(p, false, true);
      return fp;
    }
    mdock::ChatFormatOptions cf;
    cf.arch = "qwen4exp";
    cf.enable_thinking = !no_think;
    cf.reasoning_effort = no_think ? "off" : "high";
    cf.add_generation_prompt = true;
    return engine->tokenizer().encode_chat_messages({{"user", p, ""}}, cf);
  };

  mdock::FormattedChatPrompt formatted;
  if (input_ids.empty()) formatted = build_single_prompt(prompt);
  else {
    const auto vocab = engine->tokenizer().vocab_size();
    for (auto id : input_ids) {
      if (uint32_t(id) >= vocab) { std::fprintf(stderr, "Token ID outside vocabulary\n"); return 2; }
    }
    formatted.token_ids = std::move(input_ids);
  }
  if (eval_tokens || !eval_path.empty()) {
    const auto& ids = formatted.token_ids;
    if (ids.size() < 2 || ids.size() > 262144u || eval_tokens >= ids.size()) {
      std::fprintf(stderr, "Evaluation requires one more input token than predicted tokens\n");
      return 2;
    }
    if (!eval_tokens) eval_tokens = uint32_t(ids.size() - 1);
    const uint32_t offset = uint32_t(ids.size() - 1) - eval_tokens;
    std::ofstream out;
    if (!eval_path.empty()) {
      out.open(eval_path, std::ios::binary);
      if (!out) { std::fprintf(stderr, "Cannot open logits output\n"); return 1; }
    }
    double nll = 0;
    uint32_t rows = 0, width = 0;
    auto collect = [&](uint32_t step, const float* logits, uint32_t vocab) {
      // Headerless row-major FP32, one complete vocabulary per prediction.
      if (out.is_open()) out.write(reinterpret_cast<const char*>(logits), vocab * sizeof(float));
      const double peak = *std::max_element(logits, logits + vocab);
      double sum = 0;
      for (uint32_t i = 0; i < vocab; ++i) sum += std::exp(double(logits[i]) - peak);
      nll += std::log(sum) + peak - logits[ids[offset + step + 1u]];
      ++rows;
      width = vocab;
    };
    const bool ok = engine->eval_logprobs(ids, offset, collect, err);
    if (out.is_open()) out.close();
    if (!ok || !out || rows != eval_tokens || !std::isfinite(nll)) {
      std::fprintf(stderr, "Evaluation or logits write failed: %s\n", err.c_str());
      return 1;
    }
    std::fprintf(stderr, "offset=%u rows=%u vocab=%u mean_nll=%.10g ppl=%.10g\n",
                 offset, rows, width, nll / rows, std::exp(nll / rows));
    return 0;
  }
  if (debug) {
    if (formatted.token_ids.empty() ||
        !engine->debug_trace(static_cast<uint32_t>(formatted.token_ids[0]), err)) {
      std::fprintf(stderr, "Debug trace failed: %s\n", err.c_str());
      return 1;
    }
    return 0;
  }

  if (compare_dflash) {
    if (!engine->stats().dflash_enabled && !engine->stats().mtp_enabled) {
      std::fprintf(stderr, "ERROR: --compare-dflash requires speculative decoding (dflash or mtp).\n");
      return 1;
    }
    std::fprintf(stderr, "\n=== Compare DFlash2 vs Baseline M=1 Greedy (%zu prompt tok, max_tokens=%u) ===\n",
                 formatted.token_ids.size(), max_tokens);
    // Warmup pass so Unified Memory pages are hot before timing both legs in-process
    {
      mdock::Qwen4GenerateParams wp;
      wp.max_tokens = 16;
      wp.temperature = 0.0f;
      wp.reuse_prefix_cache = false;
      mdock::Qwen4Stats st_w;
      engine->reset_state();
      if (!engine->generate(formatted.token_ids, wp, nullptr, st_w, err)) {
        std::fprintf(stderr, "Warmup run failed: %s\n", err.c_str());
        return 2;
      }
    }

    mdock::Qwen4GenerateParams gp;
    gp.max_tokens = max_tokens;
    gp.temperature = 0.0f;
    gp.reuse_prefix_cache = false;

    std::vector<int32_t> df_ids, base_ids;
    mdock::Qwen4Stats st_df, st_base;

    gp.disable_speculative = false;
    engine->reset_state();
    if (!engine->generate(formatted.token_ids, gp, [&](int32_t id, const std::string&) {
          df_ids.push_back(id);
          return true;
        }, st_df, err)) {
      std::fprintf(stderr, "DFlash2 run failed: %s\n", err.c_str());
      return 2;
    }

    gp.disable_speculative = true;
    engine->reset_state();
    if (!engine->generate(formatted.token_ids, gp, [&](int32_t id, const std::string&) {
          base_ids.push_back(id);
          return true;
        }, st_base, err)) {
      std::fprintf(stderr, "Baseline M=1 run failed: %s\n", err.c_str());
      return 2;
    }

    bool exact = (df_ids == base_ids);
    size_t first_diff = std::min(df_ids.size(), base_ids.size());
    for (size_t i = 0; i < first_diff; ++i) {
      if (df_ids[i] != base_ids[i]) { first_diff = i; break; }
    }
    double speedup = (st_base.decode_tps() > 0.0) ? (st_df.decode_tps() / st_base.decode_tps()) : 0.0;
    std::fprintf(stderr,
                 "  Baseline M=1 : %u tok | %.1f ms | %.1f tok/s | prefill=%.1f ms (%.1f tok/s)\n"
                 "  DFlash2+NGram: %u tok | %.1f ms | %.1f tok/s | prefill=%.1f ms (%.1f tok/s) | speedup=%.2fx\n"
                 "  Spec Stats   : mean_accept_len=%.2f | cycles=%u | dflash_acc=%u/%u | mtp_acc=%u/%u | ngram_acc=%u/%u | total=%.1f%%\n",
                 st_base.generated_tokens, st_base.decode_ms, st_base.decode_tps(), st_base.prefill_ms, st_base.prefill_tps(),
                 st_df.generated_tokens, st_df.decode_ms, st_df.decode_tps(), st_df.prefill_ms, st_df.prefill_tps(), speedup,
                 st_df.mean_accept_len(), st_df.spec_cycles,
                 st_df.dflash_accepted, st_df.dflash_drafted,
                 st_df.mtp_accepted, st_df.mtp_drafted,
                 st_df.ngram_accepted, st_df.ngram_drafted,
                 st_df.draft_accept_rate());
    if (exact) {
      std::fprintf(stderr, "  Token Parity : EXACT MATCH (%zu/%zu tokens identical)\n",
                   df_ids.size(), base_ids.size());
      return 0;
    } else {
      std::fprintf(stderr, "  Token Parity : DIFF at index %zu (len %zu vs %zu)\n",
                   first_diff, df_ids.size(), base_ids.size());
      return 5;
    }
  }

  if (bench_dflash_suite) {
    if (!engine->stats().dflash_enabled) {
      std::fprintf(stderr, "ERROR: --bench-dflash-suite requires DFlash2 drafter to be loaded (dflash=off).\n");
      return 1;
    }
    struct BenchCase {
      const char* name;
      const char* prompt;
      uint32_t max_toks;
    };
    const BenchCase cases[] = {
        {"Workload1_Coding_CPP20",
         "Write a complete, production-ready C++20 thread-safe LRU cache class with O(1) get and put using std::list and std::unordered_map, including unit test examples.",
         160},
        {"Workload2_Math_Derivation",
         "Solve step by step: Find all positive integer solutions (x, y) to x^2 - y^2 = 84, and verify each solution algebraically.",
         160},
        {"Workload3_ZH_TechProse",
         "用中文简要列举 5 条 Apple Silicon 统一内存架构对本地大模型推理的核心优势。",
         160},
    };

    // Single warmup pass to ensure pages are resident in Unified Memory
    {
      auto wf = build_single_prompt(cases[0].prompt);
      mdock::Qwen4GenerateParams wp;
      wp.max_tokens = 24;
      wp.temperature = 0.0f;
      wp.reuse_prefix_cache = false;
      mdock::Qwen4Stats st_w;
      engine->reset_state();
      if (!engine->generate(wf.token_ids, wp, nullptr, st_w, err)) {
        std::fprintf(stderr, "Suite warmup failed: %s\n", err.c_str());
        return 2;
      }
      std::fprintf(stderr, "[Suite Warmup] prefill=%.1f ms | decode=%.1f ms | mean_accept_len=%.2f\n",
                   st_w.prefill_ms, st_w.decode_ms, st_w.mean_accept_len());
    }

    bool all_exact = true;
    for (const auto& bc : cases) {
      auto bf = build_single_prompt(bc.prompt);
      mdock::Qwen4GenerateParams gp;
      gp.max_tokens = bc.max_toks;
      gp.temperature = 0.0f;
      gp.reuse_prefix_cache = false;

      // Full per-workload untimed warmup so all PLE rows & MoE experts are hot in Unified Memory
      // before timing both DFlash2+NGram and Baseline M=1 fairly!
      {
        mdock::Qwen4Stats st_warm;
        gp.disable_speculative = false;
        engine->reset_state();
        if (!engine->generate(bf.token_ids, gp, nullptr, st_warm, err)) {
          std::fprintf(stderr, "[%s] Warmup failed: %s\n", bc.name, err.c_str());
          return 2;
        }
      }

      std::vector<int32_t> df_ids, base_ids;
      mdock::Qwen4Stats st_df, st_base;

      gp.disable_speculative = false;
      engine->reset_state();
      if (!engine->generate(bf.token_ids, gp, [&](int32_t id, const std::string&) {
            df_ids.push_back(id);
            return true;
          }, st_df, err)) {
        std::fprintf(stderr, "[%s] DFlash2 failed: %s\n", bc.name, err.c_str());
        return 2;
      }

      gp.disable_speculative = true;
      engine->reset_state();
      if (!engine->generate(bf.token_ids, gp, [&](int32_t id, const std::string&) {
            base_ids.push_back(id);
            return true;
          }, st_base, err)) {
        std::fprintf(stderr, "[%s] Baseline M=1 failed: %s\n", bc.name, err.c_str());
        return 2;
      }

      bool exact = (df_ids == base_ids);
      size_t first_diff = std::min(df_ids.size(), base_ids.size());
      for (size_t i = 0; i < first_diff; ++i) {
        if (df_ids[i] != base_ids[i]) { first_diff = i; break; }
      }
      double speedup = (st_base.decode_tps() > 0.0) ? (st_df.decode_tps() / st_base.decode_tps()) : 0.0;
      std::fprintf(stderr,
                   "\n=== [%s] (%zu prompt tok, max=%u) ===\n"
                   "  Baseline M=1 : %u tok | %.1f ms | %.1f tok/s | prefill=%.1f ms (%.1f tok/s)\n"
                   "  DFlash2+NGram: %u tok | %.1f ms | %.1f tok/s | prefill=%.1f ms (%.1f tok/s) | speedup=%.2fx\n"
                   "  Spec Stats   : mean_accept_len=%.2f | cycles=%u | dflash_acc=%u/%u | mtp_acc=%u/%u | ngram_acc=%u/%u | total=%.1f%%\n",
                   bc.name, bf.token_ids.size(), bc.max_toks,
                   st_base.generated_tokens, st_base.decode_ms, st_base.decode_tps(), st_base.prefill_ms, st_base.prefill_tps(),
                   st_df.generated_tokens, st_df.decode_ms, st_df.decode_tps(), st_df.prefill_ms, st_df.prefill_tps(), speedup,
                   st_df.mean_accept_len(), st_df.spec_cycles,
                   st_df.dflash_accepted, st_df.dflash_drafted,
                   st_df.mtp_accepted, st_df.mtp_drafted,
                   st_df.ngram_accepted, st_df.ngram_drafted,
                   st_df.draft_accept_rate());
      if (exact) {
        std::fprintf(stderr, "  Token Parity : EXACT MATCH (%zu/%zu tokens identical)\n",
                     df_ids.size(), base_ids.size());
      } else {
        all_exact = false;
        std::fprintf(stderr, "  Token Parity : DIFF at index %zu (len %zu vs %zu)\n",
                     first_diff, df_ids.size(), base_ids.size());
      }
    }

    // Sampling Check (temperature = 0.7, lossless Leviathan-Chen rejection sampling)
    {
      auto sf = build_single_prompt(cases[2].prompt);
      mdock::Qwen4GenerateParams gp;
      gp.max_tokens = 96;
      gp.temperature = 0.7f;
      gp.seed = 42;
      gp.reuse_prefix_cache = false;
      // Warmup PLE pages for sampled trajectory so timing reflects Unified Memory rather than cold USB reads
      {
        mdock::Qwen4Stats st_sw;
        engine->reset_state();
        if (!engine->generate(sf.token_ids, gp, nullptr, st_sw, err)) {
          std::fprintf(stderr, "[Sampling temp=0.7 warmup] failed: %s\n", err.c_str());
          return 2;
        }
      }
      mdock::Qwen4Stats st_s;
      engine->reset_state();
      if (!engine->generate(sf.token_ids, gp, nullptr, st_s, err)) {
        std::fprintf(stderr, "[Sampling temp=0.7] failed: %s\n", err.c_str());
        return 2;
      }
      std::fprintf(stderr,
                   "\n=== [Sampling_Temp0.7] (%u tok) ===\n"
                   "  DFlash2+NGram: %u tok | %.1f ms | %.1f tok/s | mean_accept_len=%.2f | dflash_acc=%u/%u | ngram_acc=%u/%u\n",
                   st_s.generated_tokens, st_s.generated_tokens, st_s.decode_ms, st_s.decode_tps(),
                   st_s.mean_accept_len(), st_s.dflash_accepted, st_s.dflash_drafted,
                   st_s.ngram_accepted, st_s.ngram_drafted);
    }

    // Multi-Turn Hybrid Prefix State Cache + DFlash2 KV Sync Check
    {
      mdock::ChatFormatOptions cf;
      cf.arch = "qwen4exp";
      cf.enable_thinking = !no_think;
      cf.reasoning_effort = no_think ? "off" : "high";
      cf.add_generation_prompt = true;

      std::vector<mdock::ChatTurn> turns = {
          {"system", "You are a concise assistant.", ""},
          {"user", "Remember this exact secret code: 739241. Just reply OK.", ""},
      };
      auto f1 = engine->tokenizer().encode_chat_messages(turns, cf);
      mdock::Qwen4GenerateParams gp1;
      gp1.max_tokens = 32;
      gp1.temperature = 0.0f;
      gp1.reuse_prefix_cache = false;
      gp1.checkpoint_pos = f1.prefix_checkpoint_pos;
      std::string raw_reply1;
      mdock::Qwen4Stats st1;
      engine->reset_state();
      if (!engine->generate(f1.token_ids, gp1, [&](int32_t, const std::string& piece) {
            raw_reply1 += piece;
            return true;
          }, st1, err)) {
        std::fprintf(stderr, "[MultiTurn] Turn 1 failed: %s\n", err.c_str());
        return 2;
      }
      std::string reply_reasoning;
      std::string reply_content = raw_reply1;
      if (size_t close_pos = raw_reply1.find("</think>"); close_pos != std::string::npos) {
        reply_reasoning = raw_reply1.substr(0, close_pos);
        if (reply_reasoning.rfind("<think>", 0) == 0) {
          reply_reasoning.erase(0, 7);
        }
        reply_content = raw_reply1.substr(close_pos + 8);
      }
      turns.push_back({"assistant", reply_content, reply_reasoning});
      turns.push_back({"user", "What secret code did I ask you to remember? Output digits only.", ""});
      auto f2 = engine->tokenizer().encode_chat_messages(turns, cf);

      mdock::Qwen4GenerateParams gp2_cached;
      gp2_cached.max_tokens = 64;
      gp2_cached.temperature = 0.0f;
      gp2_cached.reuse_prefix_cache = true;
      gp2_cached.checkpoint_pos = f2.prefix_checkpoint_pos;
      std::vector<int32_t> cached_ids, fresh_m1_ids;
      mdock::Qwen4Stats st2_cached, st2_fresh;
      if (!engine->generate(f2.token_ids, gp2_cached, [&](int32_t id, const std::string&) {
            cached_ids.push_back(id);
            return true;
          }, st2_cached, err)) {
        std::fprintf(stderr, "[MultiTurn] Turn 2 cached failed: %s\n", err.c_str());
        return 2;
      }

      mdock::Qwen4GenerateParams gp2_fresh = gp2_cached;
      gp2_fresh.reuse_prefix_cache = false;
      gp2_fresh.disable_speculative = true;
      engine->reset_state();
      if (!engine->generate(f2.token_ids, gp2_fresh, [&](int32_t id, const std::string&) {
            fresh_m1_ids.push_back(id);
            return true;
          }, st2_fresh, err)) {
        std::fprintf(stderr, "[MultiTurn] Turn 2 fresh M=1 failed: %s\n", err.c_str());
        return 2;
      }

      bool hit = (st2_cached.cached_prefix_tokens > 0u);
      bool mt_exact = (cached_ids == fresh_m1_ids);
      std::fprintf(stderr,
                   "\n=== [MultiTurn_PrefixCache_DFlash2] ===\n"
                   "  Turn 2 (cached DFlash2): prompt=%u | reused=%u | prefill=%.1f ms | decode=%.1f tok/s | mean_accept_len=%.2f\n"
                   "  Turn 2 (fresh M=1)     : prompt=%u | reused=%u | prefill=%.1f ms | decode=%.1f tok/s\n"
                   "  Cache Parity           : hit=%s | exact_seq=%s (%zu/%zu)\n",
                   st2_cached.prompt_tokens, st2_cached.cached_prefix_tokens, st2_cached.prefill_ms,
                   st2_cached.decode_tps(), st2_cached.mean_accept_len(),
                   st2_fresh.prompt_tokens, st2_fresh.cached_prefix_tokens, st2_fresh.prefill_ms,
                   st2_fresh.decode_tps(), hit ? "YES" : "NO", mt_exact ? "EXACT" : "DIFF",
                   cached_ids.size(), fresh_m1_ids.size());
      if (!hit || !mt_exact) all_exact = false;
    }

    return all_exact ? 0 : 5;
  }

  if (compare_prefill) {
    std::fprintf(stderr, "\n=== Compare Prefill: B=1 Sequential vs B=8 Batched (%zu prompt tok, max_tokens=%u) ===\n",
                 formatted.token_ids.size(), max_tokens);
    mdock::Qwen4GenerateParams gp;
    gp.max_tokens = max_tokens;
    gp.temperature = 0.0f;
    gp.reuse_prefix_cache = false;

    std::vector<int32_t> b1_ids, b8_ids;
    mdock::Qwen4Stats st1, st8;

    setenv("MD_QWEN4_PREFILL_BATCH", "1", 1);
    engine->reset_state();
    if (!engine->generate(formatted.token_ids, gp, [&](int32_t id, const std::string&) {
          b1_ids.push_back(id);
          return true;
        }, st1, err)) {
      std::fprintf(stderr, "B=1 prefill run failed: %s\n", err.c_str());
      return 2;
    }

    setenv("MD_QWEN4_PREFILL_BATCH", "8", 1);
    engine->reset_state();
    if (!engine->generate(formatted.token_ids, gp, [&](int32_t id, const std::string&) {
          b8_ids.push_back(id);
          return true;
        }, st8, err)) {
      std::fprintf(stderr, "B=8 prefill run failed: %s\n", err.c_str());
      return 2;
    }
    unsetenv("MD_QWEN4_PREFILL_BATCH");

    bool first_match = !b1_ids.empty() && !b8_ids.empty() && b1_ids[0] == b8_ids[0];
    bool exact_match = (b1_ids == b8_ids);
    double speedup = (st8.prefill_ms > 0.0) ? (st1.prefill_ms / st8.prefill_ms) : 0.0;
    std::fprintf(stderr,
                 "  B=1 prefill: %.1f ms (%.1f tok/s) | gen=%zu\n"
                 "  B=8 prefill: %.1f ms (%.1f tok/s) | gen=%zu | speedup=%.2fx\n"
                 "  Parity: first_tok=%s | full_seq=%s\n",
                 st1.prefill_ms, st1.prefill_tps(), b1_ids.size(),
                 st8.prefill_ms, st8.prefill_tps(), b8_ids.size(),
                 speedup, first_match ? "EXACT" : "DIFF", exact_match ? "EXACT" : "DIFF");
    if (!first_match) return 3;
  }

  if (multi_turn_test) {
    std::fprintf(stderr, "\n=== Multi-Turn Hybrid Prefix Cache Parity Test ===\n");
    mdock::ChatFormatOptions cf;
    cf.arch = "qwen4exp";
    cf.enable_thinking = !no_think;
    cf.reasoning_effort = no_think ? "off" : "high";
    cf.add_generation_prompt = true;

    std::vector<mdock::ChatTurn> turns = {
        {"user", "Remember the secret code 73921. Reply with OK only.", ""},
    };
    auto f1 = engine->tokenizer().encode_chat_messages(turns, cf);
    mdock::Qwen4GenerateParams gp1;
    gp1.max_tokens = max_tokens;
    gp1.temperature = 0.0f;
    gp1.reuse_prefix_cache = true;
    gp1.checkpoint_pos = f1.prefix_checkpoint_pos;

    std::string raw_reply1;
    mdock::Qwen4Stats st1;
    engine->reset_state();
    if (!engine->generate(f1.token_ids, gp1, [&](int32_t id, const std::string&) {
          raw_reply1 += engine->tokenizer().decode_token(id, false);
          return true;
        }, st1, err)) {
      std::fprintf(stderr, "Turn 1 failed: %s\n", err.c_str());
      return 2;
    }

    std::string r1_reason, r1_content = raw_reply1;
    if (f1.prompt_starts_in_think) {
      size_t end_think = raw_reply1.find("</think>");
      if (end_think != std::string::npos) {
        r1_reason = raw_reply1.substr(0, end_think);
        r1_content = raw_reply1.substr(end_think + 8);
      } else {
        r1_reason = raw_reply1;
        r1_content.clear();
      }
    }
    turns.push_back({"assistant", r1_content, r1_reason});
    turns.push_back({"user", "What secret code did I ask you to remember? Output digits only.", ""});
    auto f2 = engine->tokenizer().encode_chat_messages(turns, cf);

    mdock::Qwen4GenerateParams gp2_cached;
    gp2_cached.max_tokens = max_tokens;
    gp2_cached.temperature = 0.0f;
    gp2_cached.reuse_prefix_cache = true;
    gp2_cached.checkpoint_pos = f2.prefix_checkpoint_pos;

    std::vector<int32_t> cached_ids, fresh_ids;
    mdock::Qwen4Stats st2_cached, st2_fresh;
    if (!engine->generate(f2.token_ids, gp2_cached, [&](int32_t id, const std::string&) {
          cached_ids.push_back(id);
          return true;
        }, st2_cached, err)) {
      std::fprintf(stderr, "Turn 2 (cached) failed: %s\n", err.c_str());
      return 2;
    }

    mdock::Qwen4GenerateParams gp2_fresh = gp2_cached;
    gp2_fresh.reuse_prefix_cache = false;
    engine->reset_state();
    if (!engine->generate(f2.token_ids, gp2_fresh, [&](int32_t id, const std::string&) {
          fresh_ids.push_back(id);
          return true;
        }, st2_fresh, err)) {
      std::fprintf(stderr, "Turn 2 (fresh) failed: %s\n", err.c_str());
      return 2;
    }

    bool cache_hit = (st2_cached.cached_prefix_tokens > 0u);
    bool exact_match = (cached_ids == fresh_ids);
    std::fprintf(stderr,
                 "  Turn 1: prompt=%u tok (%.1f ms) | gen=%u tok\n"
                 "  Turn 2 (cached): prompt=%u tok | reused=%u tok | prefill=%.1f ms | gen=%zu tok\n"
                 "  Turn 2 (fresh) : prompt=%u tok | reused=%u tok | prefill=%.1f ms | gen=%zu tok\n"
                 "  Multi-Turn Cache Parity: hit=%s | exact_seq=%s\n",
                 st1.prompt_tokens, st1.prefill_ms, st1.generated_tokens,
                 st2_cached.prompt_tokens, st2_cached.cached_prefix_tokens, st2_cached.prefill_ms,
                 cached_ids.size(),
                 st2_fresh.prompt_tokens, st2_fresh.cached_prefix_tokens, st2_fresh.prefill_ms,
                 fresh_ids.size(), cache_hit ? "YES" : "NO", exact_match ? "EXACT" : "DIFF");
    if (!cache_hit || !exact_match) return 4;
  }

  if (compare_prefill || multi_turn_test) return 0;

  mdock::Qwen4GenerateParams gp;
  gp.max_tokens = max_tokens;
  gp.temperature = temperature;
  gp.reuse_prefix_cache = engine->flash_kv_stats().active && kv.persist_prefix_disk;
  gp.checkpoint_pos = formatted.prefix_checkpoint_pos;

  for (int r = 1; r <= runs; ++r) {
    if (!gp.reuse_prefix_cache) engine->reset_state();
    mdock::Qwen4Stats st;
    if (r == 1) std::fprintf(stderr, "\n--- Run %d (streaming output, temp=%.2f, think=%s) ---\n",
                             r, temperature, no_think ? "off" : "on");
    std::vector<double> step_ms;
    auto last_t = std::chrono::steady_clock::now();
    bool saw_first = false;
    bool ok = engine->generate(
        formatted.token_ids, gp,
        [&](int32_t /*id*/, const std::string& piece) {
          auto now = std::chrono::steady_clock::now();
          if (saw_first) {
            double dt = std::chrono::duration<double, std::milli>(now - last_t).count();
            if (dt > 0.5) step_ms.push_back(dt);
          }
          saw_first = true;
          last_t = now;
          if (r == 1) {
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
          }
          return true;
        },
        st, err);
    if (r == 1) std::printf("\n");
    if (!ok) {
      std::fprintf(stderr, "Run %d failed: %s\n", r, err.c_str());
      return 2;
    }
    double p50 = 0.0, p95 = 0.0, p99 = 0.0;
    if (!step_ms.empty()) {
      std::sort(step_ms.begin(), step_ms.end());
      auto pct = [&](double q) {
        size_t idx = std::min(step_ms.size() - 1, size_t(q * double(step_ms.size() - 1)));
        return step_ms[idx];
      };
      p50 = pct(0.50);
      p95 = pct(0.95);
      p99 = pct(0.99);
    }
    std::fprintf(stderr, "[StepLat %d] cycles=%zu p50=%.2f ms p95=%.2f ms p99=%.2f ms\n",
                 r, step_ms.size(), p50, p95, p99);
    if (st.dflash_enabled) {
      std::fprintf(stderr,
                   "[Run %d] Prompt=%u tok (cached=%u, %.1f ms, %.1f tok/s) | Decode=%u tok (%.1f ms, %.1f tok/s) | dflash=on mean_accept_len=%.2f dflash_acc=%u/%u mtp_acc=%u/%u ngram_acc=%u/%u | TTFT=%.1f ms\n",
                   r, st.prompt_tokens, st.cached_prefix_tokens, st.prefill_ms, st.prefill_tps(),
                   st.generated_tokens, st.decode_ms, st.decode_tps(),
                   st.mean_accept_len(), st.dflash_accepted, st.dflash_drafted,
                   st.mtp_accepted, st.mtp_drafted,
                   st.ngram_accepted, st.ngram_drafted, st.ttft_ms);
    } else if (st.mtp_enabled && temperature <= 1e-5f) {
      std::fprintf(stderr,
                   "[Run %d] Prompt=%u tok (cached=%u, %.1f ms, %.1f tok/s) | Decode=%u tok (%.1f ms, %.1f tok/s) | dflash=off MTP mean_accept_len=%.2f mtp_acc=%u/%u (%.1f%%) | TTFT=%.1f ms\n",
                   r, st.prompt_tokens, st.cached_prefix_tokens, st.prefill_ms, st.prefill_tps(),
                   st.generated_tokens, st.decode_ms, st.decode_tps(),
                   st.mean_accept_len(), st.mtp_accepted, st.mtp_drafted, st.mtp_accept_rate(), st.ttft_ms);
    } else {
      std::fprintf(stderr,
                   "[Run %d] Prompt=%u tok (cached=%u, %.1f ms, %.1f tok/s) | Decode=%u tok (%.1f ms, %.1f tok/s) | dflash=off | TTFT=%.1f ms\n",
                   r, st.prompt_tokens, st.cached_prefix_tokens, st.prefill_ms, st.prefill_tps(),
                   st.generated_tokens, st.decode_ms, st.decode_tps(), st.ttft_ms);
    }
  }
  return 0;
}
