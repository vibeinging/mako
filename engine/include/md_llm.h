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

struct LlmConfig {
  std::string arch;
  std::string name;
  uint32_t vocab_size = 0;
  uint32_t n_layers = 0;
  uint32_t hidden_size = 0;
  uint32_t inter_size = 0;
  uint32_t n_heads = 0;
  uint32_t n_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t rope_dim = 0;
  uint32_t context_length = 4096;
  uint32_t max_seq_len = 4096;
  float rope_freq_base = 10000.0f;
  float rms_norm_eps = 1e-6f;
  bool neox_rope = true;
  bool has_qk_norm = false;
  bool tie_word_embeddings = false;
  uint32_t expert_count = 0;
  uint32_t expert_used_count = 0;
  uint32_t expert_inter_size = 0;
  uint32_t shared_inter_size = 0;
  bool norm_top_k_prob = false;
};

struct LlmLoadOptions {
  uint32_t max_seq_len = 0;  // 0 = auto (32768 >= 24GiB, 16384 >= 16GiB, 8192 < 16GiB; clamped to context_length)
  bool repack_q4k = true;  // Lossless Q4_K -> Apple SIMD Swizzled Q4_32 (~1.8x faster)
  std::string shader_path = "engine/metal/md_llm_kernels.metal";
  std::string cache_path = "build/engine/md_llm_kernels.binarchive";
  bool prewarm_cold_weights = true;
  uint32_t prewarm_threads = 4;
  const std::atomic<bool>* cancel_flag = nullptr;
  std::function<void(uint64_t done_bytes, uint64_t total_bytes, uint64_t read_bps, bool external_vol)>
      progress_cb;
  std::function<void(const char* subphase, uint32_t done_layers, uint32_t total_layers)> stage_cb;
  std::string memory_mode;            // "" / "auto" / "full" / "budget"
  uint64_t memory_budget_bytes = 0;   // Explicit total budget when memory_mode == "budget"
  FlashKvConfig kv_config;            // Tiered Quest B=16 NVMe Flash-KV settings
};

struct LlmGenerateParams {
  uint32_t max_tokens = 256;
  float temperature = 0.0f;  // 0.0 = pure GPU greedy argmax
  uint32_t top_k = 40;
  float top_p = 0.9f;
  float repeat_penalty = 1.0f;
  uint32_t repeat_last_n = 64;
  uint32_t seed = 42;
  const std::atomic<bool>* cancel_flag = nullptr;
  std::function<void(uint32_t done_tokens, uint32_t total_tokens, uint32_t cached_tokens)> prefill_cb;
};

struct LlmStats {
  double load_ms = 0.0;
  double repack_ms = 0.0;
  double shader_ms = 0.0;
  double prewarm_ms = 0.0;
  bool binary_archive_hit = false;
  bool external_volume = false;
  uint64_t prewarm_target_bytes = 0;
  uint64_t prewarm_read_bytes = 0;
  double prewarm_read_bps = 0.0;
  uint64_t zerocopy_bytes = 0;
  uint64_t repacked_bytes = 0;
  uint64_t kv_cache_bytes = 0;
  FlashKvStats flash_kv;
  uint32_t prompt_tokens = 0;
  uint32_t cached_prefix_tokens = 0;
  uint32_t generated_tokens = 0;
  bool cancelled = false;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double ttft_ms = 0.0;

  double prefill_tps() const {
    uint32_t eff = (prompt_tokens > cached_prefix_tokens) ? (prompt_tokens - cached_prefix_tokens) : prompt_tokens;
    return prefill_ms > 0.0 ? (eff * 1000.0 / prefill_ms) : 0.0;
  }
  double decode_tps() const { return decode_ms > 0.0 ? (generated_tokens * 1000.0 / decode_ms) : 0.0; }
};

class NativeLlmEngine {
 public:
  NativeLlmEngine();
  ~NativeLlmEngine();
  NativeLlmEngine(const NativeLlmEngine&) = delete;
  NativeLlmEngine& operator=(const NativeLlmEngine&) = delete;

  bool load(const std::string& model_or_path, const LlmLoadOptions& opts, std::string& err);
  void reset_kv_cache();

  const LlmConfig& config() const;
  const Tokenizer& tokenizer() const;
  const LlmStats& stats() const;
  const uint8_t* mapped_base() const;
  uint64_t mapped_size() const;

  // Single-token forward step returning full FP32 logits (for exact CPU-vs-GPU verification)
  bool forward_logits(uint32_t token_id, uint32_t pos, std::vector<float>& out_logits, std::string& err);

  // Full end-to-end streaming generation (prefill + decode)
  bool generate(const std::vector<int32_t>& prompt_ids,
                const LlmGenerateParams& params,
                std::function<bool(int32_t token_id, const std::string& text)> on_token,
                LlmStats& out_stats,
                std::string& err);

  // Dynamic Flash-MoE expert cache management (for qwen3moe / qwen2moe)
  ExpertCacheStats expert_cache_stats() const;
  FlashKvStats flash_kv_stats() const;
  uint32_t trim_expert_cache(double target_fraction = 0.60); // Returns total L1 expert slots freed
  bool is_flash_moe_active() const;

  // Extract last-token post-out_norm hidden embedding (optionally L2-normalized)
  bool embed(const std::string& text,
             std::vector<float>* out_vec,
             int32_t* out_prompt_tokens = nullptr,
             std::string* err = nullptr,
             bool normalize = true);

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace mdock
