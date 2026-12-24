#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "md_expert.h"
#include "md_tokenizer.h"

namespace mdock {

struct Qwen4LoadOptions {
  uint32_t max_seq_len = 8192;
  bool repack_q4k_dense = true; // Lossless Q4_K -> Swizzled Q4_32 on hot dense matrices
  bool enable_mtp = true;       // Native blk.40 MTP speculative decoding fallback (100% lossless greedy!)
  bool enable_dflash = true;    // Auto-attach DFlash2 block-diffusion drafter if available
  bool enable_ngram = true;     // Zero-cost 4-gram context lookup super-stack before DFlash2
  uint32_t dflash_max_draft = 6; // Max parallel draft tokens per step (1..7, adaptive 2..max)
  std::string dflash_path = "";        // Auto-resolved via find_default_dflash2_gguf() if empty
  std::string dflash_shader_path = ""; // Defaults to sibling md_dflash2_kernels.metal next to shader_path
  std::string dflash_cache_path = "";  // Defaults to sibling md_dflash2_kernels.binarchive next to cache_path
  std::string shader_path = "engine/metal/md_qwen4_kernels.metal";
  std::string cache_path = "build/engine/md_qwen4_kernels.binarchive";
  ExpertMemoryMode memory_mode = ExpertMemoryMode::AUTO;
  uint64_t memory_budget_bytes = 0;
  bool enable_expert_profile = true;
  std::string profile_path = "";
  bool force_dynamic_moe = false;
};

struct Qwen4GenerateParams {
  uint32_t max_tokens = 512;
  float temperature = 0.0f;      // <= 1e-5f uses lossless blk.40 MTP M=2 greedy!
  uint32_t top_k = 20;
  float top_p = 0.95f;
  float repeat_penalty = 1.0f;
  uint32_t repeat_last_n = 64;
  uint32_t seed = 42;
  uint32_t checkpoint_pos = 0;   // optional token index to snapshot prompt_ckpt
  bool reuse_prefix_cache = true;
  bool disable_speculative = false; // Force pure M=1 decode (used for zero-reload parity benchmarks)
  const std::atomic<bool>* cancel_flag = nullptr;
};

struct Qwen4Stats {
  double load_ms = 0.0;
  double repack_ms = 0.0;
  double shader_ms = 0.0;
  bool binary_archive_hit = false;
  bool mtp_enabled = false;
  bool dflash_enabled = false;
  uint64_t gpu_zerocopy_bytes = 0;
  uint64_t gpu_repacked_bytes = 0;
  uint64_t cpu_ple_mmap_bytes = 0;
  uint64_t cpu_ple_file_offset = 0;
  uint64_t state_kv_bytes = 0;

  uint32_t prompt_tokens = 0;
  uint32_t cached_prefix_tokens = 0;
  uint32_t generated_tokens = 0;
  uint32_t mtp_drafted = 0;
  uint32_t mtp_accepted = 0;
  uint32_t spec_cycles = 0;
  uint32_t dflash_drafted = 0;
  uint32_t dflash_accepted = 0;
  uint32_t ngram_drafted = 0;
  uint32_t ngram_accepted = 0;
  bool cancelled = false;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double ttft_ms = 0.0;

  std::string memory_mode = "auto";
  uint64_t memory_budget_bytes = 0;
  uint64_t model_fingerprint = 0;
  ExpertCacheStats expert_cache;
  SlimReadiness slim_readiness;
  std::vector<std::pair<uint64_t, uint64_t>> non_dynamic_warm_ranges;

  double prefill_tps() const {
    uint32_t eff = (prompt_tokens > cached_prefix_tokens) ? (prompt_tokens - cached_prefix_tokens) : prompt_tokens;
    return prefill_ms > 0.0 ? (eff * 1000.0 / prefill_ms) : 0.0;
  }
  double decode_tps() const { return decode_ms > 0.0 ? (generated_tokens * 1000.0 / decode_ms) : 0.0; }
  double mtp_accept_rate() const { return mtp_drafted > 0 ? (100.0 * mtp_accepted / mtp_drafted) : 0.0; }
  double draft_accept_rate() const {
    uint32_t td = dflash_drafted + ngram_drafted + mtp_drafted;
    uint32_t ta = dflash_accepted + ngram_accepted + mtp_accepted;
    return td > 0 ? (100.0 * ta / td) : 0.0;
  }
  double mean_accept_len() const {
    return spec_cycles > 0 ? (static_cast<double>(generated_tokens) / spec_cycles) : 1.0;
  }
};

struct alignas(4) Qwen4TokenDistRecord {
  int32_t target_id = 0;
  int32_t top1_id = 0;
  float nll = 0.0f;
  uint32_t top_ids[64] = {};
  float top_probs[64] = {};
};
static_assert(sizeof(Qwen4TokenDistRecord) == 524, "Qwen4TokenDistRecord ABI");

struct Qwen4EvalMetrics {
  uint64_t total_docs = 0u;
  uint64_t predicted_tokens = 0u;
  double mean_nll = 0.0;
  double ppl = 0.0;
  double top1_target_acc = 0.0;
  bool has_teacher = false;
  double mean_kl = 0.0;
  double se_kl = 0.0;
  double p95_kl = 0.0;
  double delta_nll = 0.0;
  double top1_teacher_agree = 0.0;
  double eval_ms = 0.0;
};

class Qwen4Engine {
 public:
  Qwen4Engine();
  ~Qwen4Engine();
  Qwen4Engine(const Qwen4Engine&) = delete;
  Qwen4Engine& operator=(const Qwen4Engine&) = delete;

  bool load(const std::string& model_or_path, const Qwen4LoadOptions& opts, std::string& err);
  uint64_t trim_expert_cache(double keep_fraction = 0.60);
  void flush_expert_profile(bool force = false);
  ExpertCacheStats expert_cache_stats() const;
  SlimReadiness slim_readiness() const;
  uint64_t model_fingerprint() const;
  const ExpertModelLayout& expert_layout() const;
  const ExpertProfile& expert_profile() const;
  bool calibrate_texts(const std::vector<std::string>& texts, const std::atomic<bool>* cancel_flag,
                       std::string& err);
  bool ensure_anchor_profile(const std::atomic<bool>* cancel_flag, std::string& err);
  bool evaluate_documents(const std::vector<std::vector<int32_t>>& docs,
                          const std::vector<Qwen4TokenDistRecord>* teacher_in,
                          std::vector<Qwen4TokenDistRecord>* records_out,
                          Qwen4EvalMetrics& out_metrics,
                          std::string& err);
  void reset_state();
  void clear_prefix_cache(); // drops saved ~63 MiB checkpoint on macOS memory pressure WARN

  const Tokenizer& tokenizer() const;
  const Qwen4Stats& stats() const;
  const uint8_t* mapped_base() const;
  uint64_t mapped_size() const;

  bool debug_trace(uint32_t token_id, std::string& err);

  bool generate(const std::vector<int32_t>& prompt_ids,
                uint32_t max_tokens,
                std::function<bool(int32_t token_id, const std::string& text)> on_token,
                Qwen4Stats& out_stats,
                std::string& err);

  bool generate(const std::vector<int32_t>& prompt_ids,
                const Qwen4GenerateParams& params,
                std::function<bool(int32_t token_id, const std::string& text)> on_token,
                Qwen4Stats& out_stats,
                std::string& err);

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace mdock
