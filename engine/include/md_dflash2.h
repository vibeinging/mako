#pragma once
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "md_gguf.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace mdock {

struct DFlash2Config {
  uint32_t n_layers = 5;
  uint32_t hidden_size = 2048;
  uint32_t inter_size = 6144;
  uint32_t n_heads = 16;
  uint32_t n_kv_heads = 2;
  uint32_t head_dim = 128;
  uint32_t rope_dim = 128;
  float rope_freq_base = 1e7f;
  float rms_eps = 1e-6f;
  uint32_t sliding_window = 2048;
  uint32_t block_size = 8;        // max 1 anchor + 7 drafts
  uint32_t mask_token_id = 248077; // <|MASK|>
  uint32_t conv_kernel = 2;
  uint32_t conv_group_size = 16;  // n_groups = 128, proj = 512
  uint32_t selector_rank = 256;
  uint32_t selector_top_k = 16;
  uint32_t vocab_size = 248320;
  bool tap_hc_mixed = false;           // true when dflash.target_feature == "hc_mixed" (or attn_input)
  std::vector<uint32_t> target_layers; // [20, 24, 28, 32, 36]
};

struct DFlash2CandidateDist {
  // Sparse distribution q over selector_top_k candidates for lossless rejection sampling when temp > 0
  uint32_t ids[16];
  float probs[16];
  uint32_t count = 0;

  float prob_of(int32_t tok) const {
    for (uint32_t i = 0; i < count; ++i) {
      if (static_cast<int32_t>(ids[i]) == tok) return probs[i];
    }
    return 0.0f;
  }
};

struct DFlash2LoadOptions {
  uint32_t max_seq_len = 8192;
  std::string shader_path = "engine/metal/md_dflash2_kernels.metal";
  std::string cache_path = "build/engine/md_dflash2_kernels.binarchive";
};

class DFlash2Drafter {
 public:
  DFlash2Drafter();
  ~DFlash2Drafter();
  DFlash2Drafter(const DFlash2Drafter&) = delete;
  DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

#ifdef __OBJC__
  // Shares Metal device/queue & target tok_embd (Q4_K/Q5_K/Q6_K/Q8_0/F16/BF16/F32),
  // and zero-copies Q6_K/Q8_0 target_lm_head (or repacks Q4_K -> Q4_32).
  bool load(const std::string& gguf_path,
            const DFlash2LoadOptions& opts,
            id<MTLDevice> device,
            id<MTLCommandQueue> queue,
            id<MTLBuffer> target_tok_embd_buf,
            NSUInteger target_tok_embd_off,
            const uint8_t* target_lm_head_ptr,
            GgmlType target_lm_head_type,
            uint32_t vocab_size,
            int32_t mask_token_id_override,
            std::string& err,
            GgmlType target_tok_embd_type = GgmlType::Q4_K);

  // Encodes KV injection for `count` committed target tokens [start_pos .. start_pos + count - 1]
  // from concatenated target taps buffer [count, n_target_layers * 2048] FP32.
  void encode_inject(id<MTLComputeCommandEncoder> enc,
                     id<MTLBuffer> taps_buf,
                     NSUInteger taps_byte_off,
                     uint32_t start_pos,
                     uint32_t count);

  // Fuses optional pending KV injection (`inject_count` committed tokens at `inject_start_pos`)
  // + 1-pass Block-Diffusion drafting of `n_draft` (1..block_size-1) tokens in ONE command buffer,
  // followed by CPU selector lattice walk (<5 us).
  bool draft(id<MTLBuffer> pending_taps_buf,
             NSUInteger pending_taps_off,
             uint32_t inject_start_pos,
             uint32_t inject_count,
             int32_t anchor_token_id,
             uint32_t anchor_pos,
             uint32_t n_draft,
             float temperature,
             std::mt19937* rng,
             std::vector<int32_t>& out_draft_ids,
             std::vector<DFlash2CandidateDist>* out_q,
             std::string& err);
#endif

  void reset_cache();
  const DFlash2Config& config() const;
  uint64_t gpu_bytes() const;

 private:
  struct Impl;
  Impl* impl_;
};

// Auto-discovers ~/Library/Caches/ModelDock/drafters/*DFlash2*.gguf if present
std::string find_default_dflash2_gguf();

}  // namespace mdock
