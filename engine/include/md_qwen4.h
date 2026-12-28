#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "md_expert.h"
#include "md_flash_kv.h"
#include "md_tokenizer.h"

namespace mdock {

// Hardware-aware lossless context recommendation (checks MAKO_MAX_SEQ_LEN first,
// clamped to 262144 for Flash-KV; else hw.memsize bounded by optional memory_budget_bytes:
// >=24 GiB -> 32768, >=16 GiB -> 16384, <16 GiB -> 8192).
uint32_t recommended_qwen4_max_seq_len(uint64_t memory_budget_bytes = 0);

enum class Qwen4PrefillPrecision : uint32_t {
  FP32      = 0u, // Full-FP32 smem W & X + FP32 simdgroup_float8x8 accum (baseline)
  FP16_ACT  = 1u, // FP16-rounded activation X + FP32 smem W + FP32 accum (single-variable activation ablation)
  FP16_SMEM = 2u, // FP16 smem W & X (half threadgroup memory) + simdgroup_half8x8 -> FP32 accum
  MPP       = 3u, // Metal 4 (MSL 4.0) MPP matmul2d FP16 tiles -> FP32 cooperative tensor accum
};

inline const char* qwen4_prefill_precision_name(Qwen4PrefillPrecision p) {
  switch (p) {
    case Qwen4PrefillPrecision::FP16_ACT: return "fp16_act";
    case Qwen4PrefillPrecision::FP16_SMEM: return "fp16_smem";
    case Qwen4PrefillPrecision::MPP: return "mpp";
    case Qwen4PrefillPrecision::FP32:
    default: return "fp32";
  }
}

inline bool parse_qwen4_prefill_precision(const std::string& s, Qwen4PrefillPrecision& out) {
  if (s == "fp32" || s == "FP32") { out = Qwen4PrefillPrecision::FP32; return true; }
  if (s == "fp16_act" || s == "FP16_ACT") { out = Qwen4PrefillPrecision::FP16_ACT; return true; }
  if (s == "fp16_smem" || s == "FP16_SMEM" || s == "fp16") { out = Qwen4PrefillPrecision::FP16_SMEM; return true; }
  if (s == "mpp" || s == "MPP") { out = Qwen4PrefillPrecision::MPP; return true; }
  return false;
}

struct Qwen4LoadOptions {
  uint32_t max_seq_len = 0; // 0 = auto via recommended_qwen4_max_seq_len(), clamped to model ctx & 262144 (65536 in full KV)
  FlashKvConfig kv_config;  // Tiered NVMe Flash-KV & encrypted persistent hybrid prefix cache settings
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
  SoftMoePolicy soft_moe_policy = SoftMoePolicy::HYBRID;
  uint32_t soft_moe_seed = 42u;
  Qwen4PrefillPrecision prefill_precision = Qwen4PrefillPrecision::FP32;
  bool enable_expert_profile = true;
  std::string profile_path = "";
  bool force_dynamic_moe = false;
  bool prewarm_cold_weights = true;
  uint32_t prewarm_threads = 4;
  const std::atomic<bool>* cancel_flag = nullptr;
  std::function<void(uint64_t done_bytes, uint64_t total_bytes, uint64_t read_bps, bool external_vol)>
      progress_cb;
  std::function<void(const char* subphase, uint32_t done_layers, uint32_t total_layers)> stage_cb;
};

struct Qwen4VisionSpan {
  uint32_t start_token_pos = 0; // index of first <|image_pad|> (248056) in prompt_ids
  uint32_t nx = 0;              // merged width tokens
  uint32_t ny = 0;              // merged height tokens (num_tokens = nx * ny)
  uint64_t image_hash = 0;      // non-zero content hash for collision-free prefix cache matching
  const float* embeddings = nullptr; // [nx * ny * 2048] FP32 (row-major ty, tx)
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
  std::vector<Qwen4VisionSpan> vision_spans;
  bool force_1d_rope = false;    // Single-variable ablation flag: force 1D sequential positions even with images
  const std::atomic<bool>* cancel_flag = nullptr;
  std::function<void(uint32_t done_tokens, uint32_t total_tokens, uint32_t cached_tokens)> prefill_cb;
};

struct Qwen4Stats {
  double load_ms = 0.0;
  double repack_ms = 0.0;
  double shader_ms = 0.0;
  double prewarm_ms = 0.0;
  bool binary_archive_hit = false;
  bool external_volume = false;
  bool mtp_enabled = false;
  bool dflash_enabled = false;
  uint64_t prewarm_target_bytes = 0;
  uint64_t prewarm_read_bytes = 0;
  double prewarm_read_bps = 0.0;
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
  std::string prefill_precision = "fp32";
  bool mpp_active = false;
  uint64_t model_fingerprint = 0;
  ExpertCacheStats expert_cache;
  SoftMoeStats soft_moe;
  FlashKvStats flash_kv;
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
  SoftMoeStats soft_moe_stats() const;
  FlashKvStats flash_kv_stats() const;
  SlimReadiness slim_readiness() const;
  uint64_t model_fingerprint() const;
  const ExpertModelLayout& expert_layout() const;
  const ExpertProfile& expert_profile() const;
  bool calibrate_texts(const std::vector<std::string>& texts, const std::atomic<bool>* cancel_flag,
                       std::string& err);
  bool ensure_anchor_profile(const std::atomic<bool>* cancel_flag, std::string& err);
  void reset_state();
  void clear_prefix_cache(); // drops saved multi-slot hybrid state + KV prefix cache on memory pressure WARN

  const Tokenizer& tokenizer() const;
  const Qwen4Stats& stats() const;
  uint32_t hidden_dim() const;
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

  // Teacher-forced full-vocabulary logits evaluation for truncation-free PPL and KL divergence.
  // Prefills seq[0..eval_offset) normally, then steps token-by-token over [eval_offset .. seq.size()-1)
  // invoking on_step_logits(step_idx, logits_f32, vocab_size) after each forward pass (predicting seq[pos + 1]).
  bool eval_logprobs(const std::vector<int32_t>& seq,
                     uint32_t eval_offset,
                     const std::function<void(uint32_t step_idx, const float* logits_f32, uint32_t vocab_size)>& on_step_logits,
                     std::string& err,
                     const std::vector<Qwen4VisionSpan>& vision_spans = {},
                     bool force_1d_rope = false);

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace mdock
