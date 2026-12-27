#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

#include "md_gguf.h"
#include "md_llm.h"

namespace mdock {

namespace {

using f16 = _Float16;

struct half2_host {
  f16 x;
  f16 y;
};

struct LlmGemvParams {
  uint32_t N;
  uint32_t K;
  uint32_t flags;
  uint32_t _pad;
};

struct LlmNormParams {
  uint32_t dim;
  float eps;
};

struct LlmRopeKvParams {
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t rope_dim;
  uint32_t pos;
  uint32_t max_seq;
  uint32_t flags;
  float freq_base;
  float norm_eps;
};

struct LlmAttnParams {
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t seq_len;
  uint32_t max_seq;
  uint32_t split_k;
  float scale;
};

struct LlmArgmaxParams {
  uint32_t vocab_size;
  uint32_t num_groups;
};

struct LlmMoeRouteParams {
  uint32_t hidden_size;
  uint32_t n_experts;
  uint32_t top_k;
  uint32_t norm_top_k_prob;
};

struct LlmMoeGateUpParams {
  uint32_t N;
  uint32_t K;
  uint32_t top_k;
  uint32_t gate_fmt;
  uint32_t up_fmt;
  uint32_t _pad;
  uint64_t gate_expert_stride;
  uint64_t up_expert_stride;
};

struct LlmMoeDownParams {
  uint32_t N;
  uint32_t K;
  uint32_t top_k;
  uint32_t down_fmt;
  uint64_t down_expert_stride;
};

struct LlmGemmParams {
  uint32_t N;
  uint32_t K;
  uint32_t B;
  uint32_t flags;
};

struct LlmEmbedMbParams {
  uint32_t dim;
  uint32_t B;
  uint32_t fmt;
  uint32_t _pad;
};

struct LlmPrefillAttnParams {
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t start_pos;
  uint32_t B;
  uint32_t max_seq;
  float scale;
  uint32_t n_prefix_active;
};

struct LlmMoeTrapCheckParams {
  uint32_t layer;
  uint32_t B;
  uint32_t top_k;
  uint32_t n_experts;
};

inline uint32_t read_prefill_batch_env() {
  uint32_t b = 64u;
  if (const char* ev = std::getenv("MD_LLM_PREFILL_BATCH"); ev && *ev) {
    char* endp = nullptr;
    unsigned long v = std::strtoul(ev, &endp, 10);
    if (endp && endp != ev) {
      b = static_cast<uint32_t>(std::clamp<unsigned long>(v, 1ul, 128ul));
    }
  }
  return b;
}

std::string fnv1a_64_hex(const std::string& a, const std::string& b) {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](const std::string& s) {
    for (unsigned char c : s) {
      h ^= uint64_t(c);
      h *= 1099511628211ULL;
    }
    h ^= 0xFFULL;
    h *= 1099511628211ULL;
  };
  mix(a);
  mix(b);
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
  return std::string(buf);
}

inline void get_scale_min_k4_host(uint32_t j, const uint8_t* q, float& sc, float& m) {
  if (j < 4u) {
    sc = float(q[j] & 63u);
    m = float(q[j + 4u] & 63u);
  } else {
    sc = float((q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4));
    m = float((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
  }
}

inline float bf16_to_f32_host(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

enum class WeightFormat {
  NONE,
  SWIZZLED_Q4_32,
  Q4_K,
  Q5_K,
  Q6_K,
  Q8_0,
  Q4_0,
  Q5_0,
  F16,
  BF16,
  F32,
};

inline uint32_t moe_fmt_id(WeightFormat fmt) {
  switch (fmt) {
    case WeightFormat::Q4_K: return 0u;
    case WeightFormat::Q5_K: return 1u;
    case WeightFormat::Q6_K: return 2u;
    case WeightFormat::Q8_0: return 3u;
    case WeightFormat::F16:  return 4u;
    case WeightFormat::BF16: return 5u;
    case WeightFormat::F32:  return 6u;
    case WeightFormat::Q4_0: return 7u;
    case WeightFormat::Q5_0: return 8u;
    default: return 6u;
  }
}

struct MetalWeight {
  WeightFormat fmt = WeightFormat::NONE;
  uint32_t N = 0;
  uint32_t K = 0;
  id<MTLBuffer> buf = nil;
  NSUInteger offset = 0;
  // Used when fmt == SWIZZLED_Q4_32
  id<MTLBuffer> buf_qs = nil;
  id<MTLBuffer> buf_pr = nil;
};

struct MetalExpertWeight3D {
  WeightFormat fmt = WeightFormat::NONE;
  uint32_t N = 0;
  uint32_t K = 0;
  uint32_t n_experts = 0;
  uint64_t expert_stride_bytes = 0;
  id<MTLBuffer> buf = nil;
  NSUInteger offset = 0;
};

struct MetalVecF32 {
  id<MTLBuffer> buf = nil;
  NSUInteger offset = 0;
  uint32_t len = 0;
};

struct PrefixCacheSlot {
  uint64_t id = 0;
  std::vector<int32_t> tokens;
  // Packed FP16 KV slices: [n_layers][2 (K=0, V=1)][n_kv_heads][tokens.size() * head_dim]
  std::vector<uint8_t> kv_data;
  uint64_t lru_tick = 0;
};

struct LayerWeights {
  MetalVecF32 attn_norm;
  MetalWeight wq, wk, wv, wo;
  MetalVecF32 bq, bk, bv;        // optional Qwen2 QKV biases
  MetalVecF32 q_norm, k_norm;    // optional Qwen3 per-head QK-Norm
  MetalVecF32 ffn_norm;
  // Dense FFN (used when !is_moe)
  MetalWeight w_gate, w_up, w_down;
  // MoE FFN (used when is_moe)
  bool is_moe = false;
  uint32_t moe_bucket_id = 0u;
  MetalVecF32 moe_router;        // [n_experts * hidden_size] F32
  MetalExpertWeight3D w_gate_exps, w_up_exps, w_down_exps;
  // Optional shared expert (e.g. qwen2moe)
  bool has_shared_expert = false;
  MetalWeight w_gate_shexp, w_up_shexp, w_down_shexp;
  MetalVecF32 sh_gate_w;         // optional 1D [hidden_size] F32 sigmoid gate
  // Per-layer KV cache: [n_kv_heads, max_seq, head_dim] in FP16
  id<MTLBuffer> k_cache = nil;
  id<MTLBuffer> v_cache = nil;
};

inline uint32_t common_prefix_len(const std::vector<int32_t>& a,
                                  const std::vector<int32_t>& b,
                                  uint32_t max_len) {
  const uint32_t lim = std::min<uint32_t>(max_len, static_cast<uint32_t>(std::min(a.size(), b.size())));
  uint32_t i = 0;
  while (i < lim && a[i] == b[i]) ++i;
  return i;
}

}  // namespace

struct NativeLlmEngine::Impl {
  GgufFile gguf;
  LlmConfig cfg;
  Tokenizer tok;
  LlmStats stats;

  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLBinaryArchive> archive = nil;
  id<MTLResidencySet> res_set API_AVAILABLE(macos(15.0)) = nil;

  // PSOs
  id<MTLComputePipelineState> pso_embed_q4k = nil;
  id<MTLComputePipelineState> pso_embed_q5k = nil;
  id<MTLComputePipelineState> pso_embed_q6k = nil;
  id<MTLComputePipelineState> pso_embed_q80 = nil;
  id<MTLComputePipelineState> pso_embed_q40 = nil;
  id<MTLComputePipelineState> pso_embed_q50 = nil;
  id<MTLComputePipelineState> pso_embed_f16 = nil;
  id<MTLComputePipelineState> pso_embed_bf16 = nil;
  id<MTLComputePipelineState> pso_embed_f32 = nil;
  id<MTLComputePipelineState> pso_rmsnorm = nil;
  id<MTLComputePipelineState> pso_swiglu = nil;
  id<MTLComputePipelineState> pso_gemv_q4_32 = nil;
  id<MTLComputePipelineState> pso_gate_up_q4_32 = nil;
  id<MTLComputePipelineState> pso_gemv_q4k = nil;
  id<MTLComputePipelineState> pso_gate_up_q4k = nil;
  id<MTLComputePipelineState> pso_gemv_q5k = nil;
  id<MTLComputePipelineState> pso_gemv_q6k = nil;
  id<MTLComputePipelineState> pso_gemv_q80 = nil;
  id<MTLComputePipelineState> pso_gemv_q40 = nil;
  id<MTLComputePipelineState> pso_gemv_q50 = nil;
  id<MTLComputePipelineState> pso_gemv_f16 = nil;
  id<MTLComputePipelineState> pso_gemv_bf16 = nil;
  id<MTLComputePipelineState> pso_gemv_f32 = nil;
  id<MTLComputePipelineState> pso_rope_kv = nil;
  id<MTLComputePipelineState> pso_flash_d64 = nil;
  id<MTLComputePipelineState> pso_flash_d128 = nil;
  id<MTLComputePipelineState> pso_flash_d256 = nil;
  id<MTLComputePipelineState> pso_flash_reduce = nil;
  id<MTLComputePipelineState> pso_argmax1 = nil;
  id<MTLComputePipelineState> pso_argmax2 = nil;
  id<MTLComputePipelineState> pso_moe_route_topk = nil;
  id<MTLComputePipelineState> pso_moe_gate_up_swiglu = nil;
  id<MTLComputePipelineState> pso_moe_down_accum = nil;
  id<MTLComputePipelineState> pso_sigmoid_gate_add = nil;

  // Batched MMA32 prefill & Dynamic Flash-MoE PSOs
  id<MTLComputePipelineState> pso_embed_mb = nil;
  id<MTLComputePipelineState> pso_rmsnorm_mb = nil;
  id<MTLComputePipelineState> pso_gemm_q4_32 = nil;
  id<MTLComputePipelineState> pso_gate_up_q4_32_mb = nil;
  id<MTLComputePipelineState> pso_gemm_q4k = nil;
  id<MTLComputePipelineState> pso_gemm_q5k = nil;
  id<MTLComputePipelineState> pso_gemm_q6k = nil;
  id<MTLComputePipelineState> pso_gemm_q80 = nil;
  id<MTLComputePipelineState> pso_gemm_q40 = nil;
  id<MTLComputePipelineState> pso_gemm_q50 = nil;
  id<MTLComputePipelineState> pso_gemm_f16 = nil;
  id<MTLComputePipelineState> pso_gemm_bf16 = nil;
  id<MTLComputePipelineState> pso_gemm_f32 = nil;
  id<MTLComputePipelineState> pso_rope_kv_mb = nil;
  id<MTLComputePipelineState> pso_prefill_d64 = nil;
  id<MTLComputePipelineState> pso_prefill_d128 = nil;
  id<MTLComputePipelineState> pso_prefill_d256 = nil;
  id<MTLComputePipelineState> pso_moe_route_mb = nil;
  id<MTLComputePipelineState> pso_moe_check_trap = nil;
  id<MTLComputePipelineState> pso_moe_gate_up_mb = nil;
  id<MTLComputePipelineState> pso_moe_down_mb = nil;
  id<MTLComputePipelineState> pso_sigmoid_gate_add_mb = nil;

  using Quest = QuestTieredKvManager;
  std::unique_ptr<Quest> quest;
  id<MTLBuffer> b_quest_phys_pos = nil;
  id<MTLBuffer> b_quest_q_snap = nil;
  std::vector<uint32_t> quest_counts;
  uint32_t quest_len = 0;
  uint32_t decode_step = 0;

  // Dynamic Flash-MoE expert cache state
  bool flash_moe_active = false;
  ExpertModelLayout expert_layout;
  ExpertCacheManager expert_cache;
  id<MTLBuffer> b_trap = nil;  // sizeof(ExpertTrapState), bound at buffer(30)

  // Batched prefill scratch buffers (lazily allocated up to B <= 128)
  uint32_t max_ffn_inter_dim = 0u;
  bool has_any_moe = false;
  bool has_any_sh_gate = false;
  uint32_t mb_cap = 0u;
  id<MTLBuffer> mb_toks = nil;
  id<MTLBuffer> mb_hidden = nil;
  id<MTLBuffer> mb_norm = nil;
  id<MTLBuffer> mb_q = nil;
  id<MTLBuffer> mb_k = nil;
  id<MTLBuffer> mb_v = nil;
  id<MTLBuffer> mb_attn_out = nil;
  id<MTLBuffer> mb_ffn_a = nil;
  id<MTLBuffer> mb_ffn_b = nil;
  id<MTLBuffer> mb_moe_ids = nil;
  id<MTLBuffer> mb_moe_weights = nil;
  id<MTLBuffer> mb_moe_act = nil;
  id<MTLBuffer> mb_sh_out = nil;

  // Model weights
  MetalWeight tok_embd;
  MetalVecF32 out_norm;
  MetalWeight lm_head;
  std::vector<LayerWeights> layers;

  // Activation scratch buffers (single-token decode / sequential prefill)
  id<MTLBuffer> b_hidden = nil;     // [hidden] f16
  id<MTLBuffer> b_norm = nil;       // [hidden] f16
  id<MTLBuffer> b_q = nil;          // [n_heads * head_dim] f16
  id<MTLBuffer> b_k = nil;          // [n_kv_heads * head_dim] f16
  id<MTLBuffer> b_v = nil;          // [n_kv_heads * head_dim] f16
  id<MTLBuffer> b_attn_out = nil;   // [n_heads * head_dim] f16
  id<MTLBuffer> b_partial_o = nil;  // [n_heads * max_split_k * head_dim] f32
  id<MTLBuffer> b_partial_ml = nil; // [n_heads * max_split_k * 2] f32
  id<MTLBuffer> b_ffn_a = nil;       // [max(inter, shared_inter)] f16
  id<MTLBuffer> b_ffn_b = nil;       // [max(inter, shared_inter)] f16
  id<MTLBuffer> b_moe_ids = nil;     // [top_k] u32
  id<MTLBuffer> b_moe_weights = nil; // [top_k] f32
  id<MTLBuffer> b_moe_act = nil;     // [top_k * expert_inter] f32
  id<MTLBuffer> b_sh_out = nil;      // [hidden] f16 (for sigmoid-gated shared expert)
  id<MTLBuffer> b_logits = nil;      // [vocab] f16
  id<MTLBuffer> b_argmax_v = nil;    // [64] f32
  id<MTLBuffer> b_argmax_i = nil;    // [64] u32
  id<MTLBuffer> b_argmax_out = nil;  // [1] u32
  id<MTLBuffer> b_dummy = nil;       // [4] f32 (safe placeholder when bias/qknorm unused)

  std::vector<id<MTLAllocation>> residency_allocs;
  std::vector<int32_t> cached_tokens;  // Tokens currently resident in GPU KV cache

  // 4-Slot Longest-Prefix-Match LRU KV Cache (host RAM snapshots of compacted [0..len) KV slices)
  static constexpr size_t kMaxPrefixSlots = 4;
  std::vector<PrefixCacheSlot> prefix_slots;
  uint64_t prefix_cache_max_bytes = 512ULL * 1024ULL * 1024ULL;
  uint64_t prefix_cache_used_bytes = 0;
  uint64_t lru_clock = 0;
  uint64_t next_slot_id = 1;

  ~Impl() {
    if (@available(macOS 15.0, *)) {
      if (res_set && queue) {
        [queue removeResidencySet:res_set];
        [res_set endResidency];
      }
    }
  }

  id<MTLComputePipelineState> make_pso(NSString* fn_name, std::string& err) {
    id<MTLFunction> fn = [library newFunctionWithName:fn_name];
    if (!fn) {
      err = std::string("Missing LLM Metal function: ") + [fn_name UTF8String];
      return nil;
    }
    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    if (archive) desc.binaryArchives = @[ archive ];
    NSError* nsErr = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithDescriptor:desc
                                                                            options:MTLPipelineOptionNone
                                                                         reflection:nil
                                                                              error:&nsErr];
    if (!pso) {
      err = std::string("LLM PSO compile failed for ") + [fn_name UTF8String] + ": " +
            (nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
      return nil;
    }
    if (archive) [archive addComputePipelineFunctionsWithDescriptor:desc error:nil];
    return pso;
  }

  bool init_metal(const LlmLoadOptions& opts, std::string& err) {
    auto t0 = std::chrono::steady_clock::now();
    device = MTLCreateSystemDefaultDevice();
    if (!device) { err = "No Metal GPU device available"; return false; }
    queue = [device newCommandQueue];
    if (!queue) { err = "Failed to create MTLCommandQueue"; return false; }

    std::ifstream ifs(opts.shader_path);
    if (!ifs) { err = "Cannot open LLM Metal shader: " + opts.shader_path; return false; }
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string shader_src = ss.str();

    MTLCompileOptions* copts = [[MTLCompileOptions alloc] init];
    copts.mathMode = MTLMathModeFast;
    NSError* nsErr = nil;
    library = [device newLibraryWithSource:[NSString stringWithUTF8String:shader_src.c_str()]
                                   options:copts
                                     error:&nsErr];
    if (!library) {
      err = std::string("LLM Metal shader compile error: ") +
            (nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
      return false;
    }

    std::string dev_name = [[device name] UTF8String];
    std::string versioned_cache;
    if (!opts.cache_path.empty()) {
      versioned_cache = opts.cache_path + "." + fnv1a_64_hex(shader_src, dev_name);
      NSString* nsPath = [NSString stringWithUTF8String:versioned_cache.c_str()];
      NSURL* url = [NSURL fileURLWithPath:nsPath];
      MTLBinaryArchiveDescriptor* ad = [[MTLBinaryArchiveDescriptor alloc] init];
      if ([[NSFileManager defaultManager] fileExistsAtPath:nsPath]) {
        ad.url = url;
        archive = [device newBinaryArchiveWithDescriptor:ad error:nil];
        if (archive) stats.binary_archive_hit = true;
      }
      if (!archive) {
        ad.url = nil;
        archive = [device newBinaryArchiveWithDescriptor:ad error:nil];
      }
    }

    #define LOAD_PSO(field, name) do { field = make_pso(@name, err); if (!field) return false; } while (0)
    LOAD_PSO(pso_embed_q4k, "llm_embed_q4_k");
    LOAD_PSO(pso_embed_q5k, "llm_embed_q5_k");
    LOAD_PSO(pso_embed_q6k, "llm_embed_q6_k");
    LOAD_PSO(pso_embed_q80, "llm_embed_q8_0");
    LOAD_PSO(pso_embed_q40, "llm_embed_q4_0");
    LOAD_PSO(pso_embed_q50, "llm_embed_q5_0");
    LOAD_PSO(pso_embed_f16, "llm_embed_f16");
    LOAD_PSO(pso_embed_bf16, "llm_embed_bf16");
    LOAD_PSO(pso_embed_f32, "llm_embed_f32");
    LOAD_PSO(pso_rmsnorm, "llm_rmsnorm_f32");
    LOAD_PSO(pso_swiglu, "llm_swiglu_f16");
    LOAD_PSO(pso_gemv_q4_32, "llm_gemv_q4_32");
    LOAD_PSO(pso_gate_up_q4_32, "llm_gate_up_swiglu_q4_32");
    LOAD_PSO(pso_gemv_q4k, "llm_gemv_q4_k");
    LOAD_PSO(pso_gate_up_q4k, "llm_gate_up_swiglu_q4_k");
    LOAD_PSO(pso_gemv_q5k, "llm_gemv_q5_k");
    LOAD_PSO(pso_gemv_q6k, "llm_gemv_q6_k");
    LOAD_PSO(pso_gemv_q80, "llm_gemv_q8_0");
    LOAD_PSO(pso_gemv_q40, "llm_gemv_q4_0");
    LOAD_PSO(pso_gemv_q50, "llm_gemv_q5_0");
    LOAD_PSO(pso_gemv_f16, "llm_gemv_f16");
    LOAD_PSO(pso_gemv_bf16, "llm_gemv_bf16");
    LOAD_PSO(pso_gemv_f32, "llm_gemv_f32");
    LOAD_PSO(pso_rope_kv, "llm_qk_norm_rope_kv_write");
    if (quest) LOAD_PSO(pso_flash_d64, "llm_flash_decode_f16_paged_d64");
    else LOAD_PSO(pso_flash_d64, "llm_flash_decode_f16_d64");
    if (quest) LOAD_PSO(pso_flash_d128, "llm_flash_decode_f16_paged_d128");
    else LOAD_PSO(pso_flash_d128, "llm_flash_decode_f16_d128");
    if (quest) LOAD_PSO(pso_flash_d256, "llm_flash_decode_f16_paged_d256");
    else LOAD_PSO(pso_flash_d256, "llm_flash_decode_f16_d256");
    LOAD_PSO(pso_flash_reduce, "llm_flash_decode_f16_reduce");
    LOAD_PSO(pso_argmax1, "llm_argmax_stage1");
    LOAD_PSO(pso_argmax2, "llm_argmax_stage2");
    LOAD_PSO(pso_moe_route_topk, "llm_moe_route_topk");
    LOAD_PSO(pso_moe_gate_up_swiglu, "llm_moe_gate_up_swiglu");
    LOAD_PSO(pso_moe_down_accum, "llm_moe_down_accum");
    LOAD_PSO(pso_sigmoid_gate_add, "llm_sigmoid_gate_add");
    LOAD_PSO(pso_embed_mb, "llm_embed_mb");
    LOAD_PSO(pso_rmsnorm_mb, "llm_rmsnorm_f32_mb");
    LOAD_PSO(pso_gemm_q4_32, "llm_gemm_q4_32_mma32_mb");
    LOAD_PSO(pso_gate_up_q4_32_mb, "llm_gate_up_swiglu_q4_32_mma32_mb");
    LOAD_PSO(pso_gemm_q4k, "llm_gemm_q4_k_mma32_mb");
    LOAD_PSO(pso_gemm_q5k, "llm_gemm_q5_k_mma32_mb");
    LOAD_PSO(pso_gemm_q6k, "llm_gemm_q6_k_mma32_mb");
    LOAD_PSO(pso_gemm_q80, "llm_gemm_q8_0_mma32_mb");
    LOAD_PSO(pso_gemm_q40, "llm_gemm_q4_0_mma32_mb");
    LOAD_PSO(pso_gemm_q50, "llm_gemm_q5_0_mma32_mb");
    LOAD_PSO(pso_gemm_f16, "llm_gemm_f16_mma32_mb");
    LOAD_PSO(pso_gemm_bf16, "llm_gemm_bf16_mma32_mb");
    LOAD_PSO(pso_gemm_f32, "llm_gemm_f32_mma32_mb");
    LOAD_PSO(pso_rope_kv_mb, "llm_qk_norm_rope_kv_write_mb");
    if (quest) LOAD_PSO(pso_prefill_d64, "llm_flash_prefill_f16_paged_d64");
    else LOAD_PSO(pso_prefill_d64, "llm_flash_prefill_f16_d64");
    if (quest) LOAD_PSO(pso_prefill_d128, "llm_flash_prefill_f16_paged_d128");
    else LOAD_PSO(pso_prefill_d128, "llm_flash_prefill_f16_d128");
    if (quest) LOAD_PSO(pso_prefill_d256, "llm_flash_prefill_f16_paged_d256");
    else LOAD_PSO(pso_prefill_d256, "llm_flash_prefill_f16_d256");
    LOAD_PSO(pso_moe_route_mb, "llm_moe_route_topk_mb");
    LOAD_PSO(pso_moe_check_trap, "llm_moe_check_trap");
    LOAD_PSO(pso_moe_gate_up_mb, "llm_moe_gate_up_swiglu_mb");
    LOAD_PSO(pso_moe_down_mb, "llm_moe_down_accum_mb");
    LOAD_PSO(pso_sigmoid_gate_add_mb, "llm_sigmoid_gate_add_mb");
    #undef LOAD_PSO

    if (archive && !versioned_cache.empty() && !stats.binary_archive_hit) {
      NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:versioned_cache.c_str()]];
      [archive serializeToURL:url error:nil];
    }
    auto t1 = std::chrono::steady_clock::now();
    stats.shader_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
  }

  bool map_zerocopy(const GgufTensorInfo& t, __strong id<MTLBuffer>& out_buf, NSUInteger& out_off) {
    const uint64_t page_sz = static_cast<uint64_t>(getpagesize());
    const uint64_t aligned_off = (t.file_offset / page_sz) * page_sz;
    const uint64_t delta = t.file_offset - aligned_off;
    const uint64_t map_len = ((delta + t.n_bytes + page_sz - 1) / page_sz) * page_sz;
    const uint64_t mapped_end = ((gguf.file_size() + page_sz - 1) / page_sz) * page_sz;

    if ((delta % 4u) == 0 && aligned_off + map_len <= mapped_end) {
      void* ptr = const_cast<uint8_t*>(gguf.mapped_base() + aligned_off);
      id<MTLBuffer> b = [device newBufferWithBytesNoCopy:ptr
                                                  length:static_cast<NSUInteger>(map_len)
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
      if (b) {
        out_buf = b;
        out_off = static_cast<NSUInteger>(delta);
        residency_allocs.push_back(b);
        stats.zerocopy_bytes += t.n_bytes;
        return true;
      }
    }
    // Safe fallback copy if alignment prevents zero-copy
    id<MTLBuffer> b = [device newBufferWithBytes:gguf.tensor_data(t)
                                          length:static_cast<NSUInteger>(t.n_bytes)
                                         options:MTLResourceStorageModeShared];
    if (!b) return false;
    out_buf = b;
    out_off = 0;
    residency_allocs.push_back(b);
    return true;
  }

  bool load_vec_f32(const std::string& name, bool required, MetalVecF32& out, std::string& err) {
    const GgufTensorInfo* t = gguf.find_tensor(name);
    if (!t) {
      if (required) { err = "Missing required 1D tensor: " + name; return false; }
      out = {};
      return true;
    }
    out.len = static_cast<uint32_t>(t->n_elements);
    if (t->type == GgmlType::F32) {
      if (!map_zerocopy(*t, out.buf, out.offset)) {
        err = "Failed mapping F32 tensor: " + name;
        return false;
      }
      return true;
    }
    // Convert F16/BF16 1D norm/bias to F32
    std::vector<float> tmp(out.len);
    const uint8_t* raw = gguf.tensor_data(*t);
    if (t->type == GgmlType::F16) {
      const f16* p = reinterpret_cast<const f16*>(raw);
      for (uint32_t i = 0; i < out.len; ++i) tmp[i] = static_cast<float>(p[i]);
    } else if (t->type == GgmlType::BF16) {
      const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
      for (uint32_t i = 0; i < out.len; ++i) tmp[i] = bf16_to_f32_host(p[i]);
    } else {
      err = "Unsupported 1D tensor type for " + name + ": " + ggml_type_name(t->type);
      return false;
    }
    out.buf = [device newBufferWithBytes:tmp.data() length:tmp.size() * sizeof(float) options:MTLResourceStorageModeShared];
    out.offset = 0;
    residency_allocs.push_back(out.buf);
    return out.buf != nil;
  }

  bool load_weight(const std::string& name, bool allow_repack, MetalWeight& out, std::string& err) {
    const GgufTensorInfo* t = gguf.find_tensor(name);
    if (!t) { err = "Missing required weight tensor: " + name; return false; }
    if (t->n_dims != 2) { err = "Expected 2D weight tensor: " + name; return false; }
    out.K = static_cast<uint32_t>(t->dims[0]);
    out.N = static_cast<uint32_t>(t->dims[1]);

    // Lossless parallel Q4_K -> Apple SIMD Swizzled Q4_32 repacking!
    if (allow_repack && t->type == GgmlType::Q4_K && (out.K % 256u) == 0) {
      auto tr0 = std::chrono::steady_clock::now();
      const uint32_t n_blocks = out.K / 256u;
      const uint32_t k_words = out.K / 8u;
      const uint32_t k_groups = out.K / 32u;
      const uint64_t qs_bytes = uint64_t(out.N) * k_words * sizeof(uint32_t);
      const uint64_t pr_bytes = uint64_t(out.N) * k_groups * sizeof(half2_host);

      out.buf_qs = [device newBufferWithLength:static_cast<NSUInteger>(qs_bytes) options:MTLResourceStorageModeShared];
      out.buf_pr = [device newBufferWithLength:static_cast<NSUInteger>(pr_bytes) options:MTLResourceStorageModeShared];
      if (!out.buf_qs || !out.buf_pr) { err = "OOM allocating repacked Q4_32 for " + name; return false; }

      const uint8_t* src_base = gguf.tensor_data(*t);
      uint32_t* dst_qs = static_cast<uint32_t*>(out.buf_qs.contents);
      half2_host* dst_pr = static_cast<half2_host*>(out.buf_pr.contents);
      const uint64_t row_stride = uint64_t(n_blocks) * 144u;

      dispatch_apply(out.N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
        const uint8_t* row_src = src_base + uint64_t(r) * row_stride;
        uint32_t* rq = dst_qs + uint64_t(r) * k_words;
        half2_host* rp = dst_pr + uint64_t(r) * k_groups;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
          const uint8_t* blk = row_src + uint64_t(bi) * 144u;
          f16 d_h, dm_h;
          std::memcpy(&d_h, blk, 2);
          std::memcpy(&dm_h, blk + 2, 2);
          float d = static_cast<float>(d_h);
          float dm = static_cast<float>(dm_h);
          const uint8_t* sc = blk + 4;
          const uint8_t* qs = blk + 16;

          for (uint32_t pair = 0; pair < 4u; ++pair) {
            float sc_l, m_l, sc_h, m_h;
            get_scale_min_k4_host(pair * 2u, sc, sc_l, m_l);
            get_scale_min_k4_host(pair * 2u + 1u, sc, sc_h, m_h);
            uint32_t g_lo = bi * 8u + pair * 2u;
            uint32_t g_hi = g_lo + 1u;
            rp[g_lo] = half2_host{static_cast<f16>(d * sc_l), static_cast<f16>(-(dm * m_l))};
            rp[g_hi] = half2_host{static_cast<f16>(d * sc_h), static_cast<f16>(-(dm * m_h))};

            for (uint32_t w = 0; w < 4u; ++w) {
              uint32_t wl = 0, wh = 0;
              const uint8_t* q8 = qs + pair * 32u + w * 8u;
              for (uint32_t b = 0; b < 8u; ++b) {
                wl |= uint32_t(q8[b] & 0xFu) << (b * 4u);
                wh |= uint32_t(q8[b] >> 4) << (b * 4u);
              }
              rq[bi * 32u + (pair * 2u) * 4u + w] = wl;
              rq[bi * 32u + (pair * 2u + 1u) * 4u + w] = wh;
            }
          }
        }
      });

      out.fmt = WeightFormat::SWIZZLED_Q4_32;
      residency_allocs.push_back(out.buf_qs);
      residency_allocs.push_back(out.buf_pr);
      stats.repacked_bytes += qs_bytes + pr_bytes;
      auto tr1 = std::chrono::steady_clock::now();
      stats.repack_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();
      return true;
    }

    // Zero-copy raw GGML format
    switch (t->type) {
      case GgmlType::Q4_K: out.fmt = WeightFormat::Q4_K; break;
      case GgmlType::Q5_K: out.fmt = WeightFormat::Q5_K; break;
      case GgmlType::Q6_K: out.fmt = WeightFormat::Q6_K; break;
      case GgmlType::Q8_0: out.fmt = WeightFormat::Q8_0; break;
      case GgmlType::Q4_0: out.fmt = WeightFormat::Q4_0; break;
      case GgmlType::Q5_0: out.fmt = WeightFormat::Q5_0; break;
      case GgmlType::F16:  out.fmt = WeightFormat::F16;  break;
      case GgmlType::BF16: out.fmt = WeightFormat::BF16; break;
      case GgmlType::F32:  out.fmt = WeightFormat::F32;  break;
      default:
        err = "Unsupported weight quant type for " + name + ": " + ggml_type_name(t->type);
        return false;
    }
    if ((out.fmt == WeightFormat::Q4_K || out.fmt == WeightFormat::Q5_K || out.fmt == WeightFormat::Q6_K) &&
        (out.K % 256u) != 0) {
      err = "Weight K must be multiple of 256 for K-quant: " + name;
      return false;
    }
    if ((out.fmt == WeightFormat::Q8_0 || out.fmt == WeightFormat::Q4_0 || out.fmt == WeightFormat::Q5_0) &&
        (out.K % 32u) != 0) {
      err = "Weight K must be multiple of 32 for 32-element block quant: " + name;
      return false;
    }
    if (!map_zerocopy(*t, out.buf, out.offset)) {
      err = "Failed mapping weight tensor: " + name;
      return false;
    }
    return true;
  }

  bool load_router_f32(const std::string& name, uint32_t expected_K, uint32_t expected_N,
                       MetalVecF32& out, std::string& err) {
    const GgufTensorInfo* t = gguf.find_tensor(name);
    if (!t) { err = "Missing required MoE router tensor: " + name; return false; }
    if (t->n_dims != 2 || t->dims[0] != expected_K || t->dims[1] != expected_N) {
      err = "Unexpected MoE router dimensions for " + name;
      return false;
    }
    const uint64_t total_elems = uint64_t(expected_N) * expected_K;
    out.len = static_cast<uint32_t>(total_elems);
    if (t->type == GgmlType::F32) {
      if (!map_zerocopy(*t, out.buf, out.offset)) {
        err = "Failed mapping F32 MoE router tensor: " + name;
        return false;
      }
      return true;
    }
    std::vector<float> tmp(total_elems);
    const uint8_t* raw = gguf.tensor_data(*t);
    if (t->type == GgmlType::F16) {
      const f16* p = reinterpret_cast<const f16*>(raw);
      for (uint64_t i = 0; i < total_elems; ++i) tmp[i] = static_cast<float>(p[i]);
    } else if (t->type == GgmlType::BF16) {
      const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
      for (uint64_t i = 0; i < total_elems; ++i) tmp[i] = bf16_to_f32_host(p[i]);
    } else if (t->type == GgmlType::Q8_0) {
      if ((expected_K % 32u) != 0) {
        err = "Q8_0 MoE router K must be multiple of 32: " + name;
        return false;
      }
      const uint64_t n_blocks = total_elems / 32u;
      for (uint64_t bi = 0; bi < n_blocks; ++bi) {
        const uint8_t* blk = raw + bi * 34u;
        f16 d_h;
        std::memcpy(&d_h, blk, 2);
        const float d = static_cast<float>(d_h);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (uint32_t l = 0; l < 32u; ++l) tmp[bi * 32u + l] = d * float(qs[l]);
      }
    } else {
      err = "Unsupported MoE router tensor type for " + name + ": " + ggml_type_name(t->type);
      return false;
    }
    out.buf = [device newBufferWithBytes:tmp.data()
                                  length:static_cast<NSUInteger>(tmp.size() * sizeof(float))
                                 options:MTLResourceStorageModeShared];
    out.offset = 0;
    if (!out.buf) { err = "OOM allocating MoE router buffer: " + name; return false; }
    residency_allocs.push_back(out.buf);
    return true;
  }

  bool load_expert_weight_3d(const std::string& name, uint32_t expected_K, uint32_t expected_N,
                             uint32_t expected_E, MetalExpertWeight3D& out, std::string& err) {
    const GgufTensorInfo* t = gguf.find_tensor(name);
    if (!t) { err = "Missing required 3D MoE tensor: " + name; return false; }
    if (t->n_dims != 3) { err = "Expected 3D MoE expert tensor: " + name; return false; }
    out.K = static_cast<uint32_t>(t->dims[0]);
    out.N = static_cast<uint32_t>(t->dims[1]);
    out.n_experts = static_cast<uint32_t>(t->dims[2]);
    if (out.K != expected_K || (expected_N != 0u && out.N != expected_N) || out.n_experts != expected_E) {
      err = "Unexpected 3D MoE dimensions for " + name;
      return false;
    }

    switch (t->type) {
      case GgmlType::Q4_K: out.fmt = WeightFormat::Q4_K; break;
      case GgmlType::Q5_K: out.fmt = WeightFormat::Q5_K; break;
      case GgmlType::Q6_K: out.fmt = WeightFormat::Q6_K; break;
      case GgmlType::Q8_0: out.fmt = WeightFormat::Q8_0; break;
      case GgmlType::Q4_0: out.fmt = WeightFormat::Q4_0; break;
      case GgmlType::Q5_0: out.fmt = WeightFormat::Q5_0; break;
      case GgmlType::F16:  out.fmt = WeightFormat::F16;  break;
      case GgmlType::BF16: out.fmt = WeightFormat::BF16; break;
      case GgmlType::F32:  out.fmt = WeightFormat::F32;  break;
      default:
        err = "Unsupported 3D MoE expert quant type for " + name + ": " + ggml_type_name(t->type);
        return false;
    }
    const size_t blk_sz = ggml_type_block_size(t->type);
    const size_t blk_bytes = ggml_type_byte_size(t->type);
    if (blk_sz == 0 || (out.K % blk_sz) != 0) {
      err = "3D MoE tensor K not aligned to block size for " + name;
      return false;
    }
    const uint64_t row_bytes = uint64_t(out.K / blk_sz) * uint64_t(blk_bytes);
    const uint64_t expected_expert_bytes = uint64_t(out.N) * row_bytes;
    const uint64_t expected_total_bytes = expected_expert_bytes * uint64_t(out.n_experts);
    if (t->n_bytes != expected_total_bytes || (t->n_bytes % out.n_experts) != 0) {
      err = "3D MoE tensor byte size mismatch for " + name;
      return false;
    }
    out.expert_stride_bytes = t->n_bytes / uint64_t(out.n_experts);
    if (out.expert_stride_bytes != expected_expert_bytes) {
      err = "3D MoE expert stride mismatch for " + name;
      return false;
    }
    if (!map_zerocopy(*t, out.buf, out.offset)) {
      err = "Failed mapping 3D MoE tensor: " + name;
      return false;
    }
    return true;
  }

  // ---- 4-Slot Longest-Prefix-Match LRU KV Cache Helpers ----
  int find_lru_victim(uint64_t protect_a, uint64_t protect_b) const {
    int victim = -1;
    uint64_t min_tick = UINT64_MAX;
    for (size_t i = 0; i < prefix_slots.size(); ++i) {
      const auto& s = prefix_slots[i];
      if (s.id == protect_a || s.id == protect_b) continue;
      if (s.lru_tick < min_tick) {
        min_tick = s.lru_tick;
        victim = static_cast<int>(i);
      }
    }
    return victim;
  }

  bool copy_live_kv_to_slot(PrefixCacheSlot& dst, uint64_t total_bytes,
                            uint64_t head_bytes, uint64_t layer_kv_bytes) {
    dst.tokens = cached_tokens;
    dst.kv_data.resize(static_cast<size_t>(total_bytes));
    dst.lru_tick = ++lru_clock;
    const uint64_t gpu_head_stride = uint64_t(cfg.max_seq_len) * cfg.head_dim * sizeof(f16);
    uint8_t* out_base = dst.kv_data.data();
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
      const uint8_t* k_src = static_cast<const uint8_t*>(layers[l].k_cache.contents);
      const uint8_t* v_src = static_cast<const uint8_t*>(layers[l].v_cache.contents);
      uint8_t* k_dst_layer = out_base + (uint64_t(l) * 2ULL + 0ULL) * layer_kv_bytes;
      uint8_t* v_dst_layer = out_base + (uint64_t(l) * 2ULL + 1ULL) * layer_kv_bytes;
      if (quest) {
        std::string err;
        if (!quest->export_layer_kv(l, uint32_t(dst.tokens.size()), gpu_k(l), gpu_v(l),
                                    k_dst_layer, v_dst_layer, head_bytes, err)) return false;
        continue;
      }
      for (uint32_t kh = 0; kh < cfg.n_kv_heads; ++kh) {
        std::memcpy(k_dst_layer + uint64_t(kh) * head_bytes,
                    k_src + uint64_t(kh) * gpu_head_stride,
                    static_cast<size_t>(head_bytes));
        std::memcpy(v_dst_layer + uint64_t(kh) * head_bytes,
                    v_src + uint64_t(kh) * gpu_head_stride,
                    static_cast<size_t>(head_bytes));
      }
    }
    return true;
  }

  void snapshot_live_to_slot(uint64_t protected_slot_id) {
    if (cached_tokens.empty() || prefix_cache_max_bytes == 0u) return;
    const uint64_t len = cached_tokens.size();
    const uint64_t head_bytes = len * cfg.head_dim * sizeof(f16);
    const uint64_t layer_kv_bytes = uint64_t(cfg.n_kv_heads) * head_bytes;
    const uint64_t total_bytes = uint64_t(cfg.n_layers) * 2ULL * layer_kv_bytes;
    if (total_bytes > prefix_cache_max_bytes) return;

    // 1. Already equal to or a prefix of an existing slot -> just refresh LRU
    for (auto& s : prefix_slots) {
      if (s.tokens.size() >= cached_tokens.size() &&
          std::equal(cached_tokens.begin(), cached_tokens.end(), s.tokens.begin())) {
        s.lru_tick = ++lru_clock;
        return;
      }
    }

    // 2. Existing non-protected slot is a strict prefix of live cached_tokens -> upgrade in place
    int upgrade_idx = -1;
    for (size_t i = 0; i < prefix_slots.size(); ++i) {
      const auto& s = prefix_slots[i];
      if (s.id == protected_slot_id) continue;
      if (s.tokens.size() < cached_tokens.size() &&
          std::equal(s.tokens.begin(), s.tokens.end(), cached_tokens.begin())) {
        if (upgrade_idx < 0 || s.tokens.size() > prefix_slots[upgrade_idx].tokens.size()) {
          upgrade_idx = static_cast<int>(i);
        }
      }
    }

    if (upgrade_idx >= 0) {
      const uint64_t old_bytes = prefix_slots[upgrade_idx].kv_data.size();
      const uint64_t extra_needed = (total_bytes > old_bytes) ? (total_bytes - old_bytes) : 0ULL;
      while (prefix_cache_used_bytes + extra_needed > prefix_cache_max_bytes) {
        int victim = find_lru_victim(protected_slot_id, prefix_slots[upgrade_idx].id);
        if (victim < 0) return;
        prefix_cache_used_bytes -= prefix_slots[victim].kv_data.size();
        prefix_slots.erase(prefix_slots.begin() + victim);
        if (victim < upgrade_idx) --upgrade_idx;
      }
      PrefixCacheSlot& dst = prefix_slots[upgrade_idx];
      prefix_cache_used_bytes -= dst.kv_data.size();
      if (!copy_live_kv_to_slot(dst, total_bytes, head_bytes, layer_kv_bytes)) {
        prefix_slots.erase(prefix_slots.begin() + upgrade_idx);
        return;
      }
      prefix_cache_used_bytes += dst.kv_data.size();
      return;
    }

    // 3. Insert new slot, enforcing max 4 slots and max host RAM budget
    while (prefix_slots.size() >= kMaxPrefixSlots ||
           prefix_cache_used_bytes + total_bytes > prefix_cache_max_bytes) {
      int victim = find_lru_victim(protected_slot_id, 0u);
      if (victim < 0) return;
      prefix_cache_used_bytes -= prefix_slots[victim].kv_data.size();
      prefix_slots.erase(prefix_slots.begin() + victim);
    }

    PrefixCacheSlot slot;
    slot.id = next_slot_id++;
    if (!copy_live_kv_to_slot(slot, total_bytes, head_bytes, layer_kv_bytes)) return;
    prefix_cache_used_bytes += slot.kv_data.size();
    prefix_slots.push_back(std::move(slot));
  }

  bool restore_slot_prefix(uint64_t slot_id, uint32_t restore_len) {
    for (auto& s : prefix_slots) {
      if (s.id != slot_id) continue;
      if (restore_len > s.tokens.size()) return false;
      const uint64_t slot_len = s.tokens.size();
      const uint64_t slot_head_stride = slot_len * cfg.head_dim * sizeof(f16);
      const uint64_t slot_layer_kv = uint64_t(cfg.n_kv_heads) * slot_head_stride;
      const uint64_t copy_bytes = uint64_t(restore_len) * cfg.head_dim * sizeof(f16);
      const uint64_t gpu_head_stride = uint64_t(cfg.max_seq_len) * cfg.head_dim * sizeof(f16);
      const uint8_t* src_base = s.kv_data.data();
      if (quest) reset_quest();

      for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        uint8_t* k_dst = static_cast<uint8_t*>(layers[l].k_cache.contents);
        uint8_t* v_dst = static_cast<uint8_t*>(layers[l].v_cache.contents);
        const uint8_t* k_src_layer = src_base + (uint64_t(l) * 2ULL + 0ULL) * slot_layer_kv;
        const uint8_t* v_src_layer = src_base + (uint64_t(l) * 2ULL + 1ULL) * slot_layer_kv;
        if (quest) {
          std::string err;
          if (!quest->import_layer_kv(l, restore_len, k_src_layer, v_src_layer, slot_head_stride,
                                      gpu_k(l), gpu_v(l), err)) {
            reset_quest();
            return false;
          }
          continue;
        }
        for (uint32_t kh = 0; kh < cfg.n_kv_heads; ++kh) {
          std::memcpy(k_dst + uint64_t(kh) * gpu_head_stride,
                      k_src_layer + uint64_t(kh) * slot_head_stride,
                      static_cast<size_t>(copy_bytes));
          std::memcpy(v_dst + uint64_t(kh) * gpu_head_stride,
                      v_src_layer + uint64_t(kh) * slot_head_stride,
                      static_cast<size_t>(copy_bytes));
        }
      }
      if (quest) quest_len = restore_len;
      s.lru_tick = ++lru_clock;
      return true;
    }
    return false;
  }

  void encode_gemv(id<MTLComputeCommandEncoder> enc, const MetalWeight& w,
                   id<MTLBuffer> bx, id<MTLBuffer> by,
                   const MetalVecF32* bias, bool add_residual) {
    uint32_t flags = (add_residual ? 1u : 0u) | ((bias && bias->buf) ? 2u : 0u);
    LlmGemvParams gp{w.N, w.K, flags, 0u};
    id<MTLBuffer> bb = (bias && bias->buf) ? bias->buf : b_dummy;
    NSUInteger bo = (bias && bias->buf) ? bias->offset : 0;

    if (w.fmt == WeightFormat::SWIZZLED_Q4_32) {
      [enc setComputePipelineState:pso_gemv_q4_32];
      [enc setBuffer:w.buf_qs offset:0 atIndex:0];
      [enc setBuffer:w.buf_pr offset:0 atIndex:1];
      [enc setBuffer:bx offset:0 atIndex:2];
      [enc setBuffer:by offset:0 atIndex:3];
      [enc setBuffer:bb offset:bo atIndex:4];
      [enc setBytes:&gp length:sizeof(gp) atIndex:5];
    } else {
      id<MTLComputePipelineState> pso = nil;
      switch (w.fmt) {
        case WeightFormat::Q4_K: pso = pso_gemv_q4k; break;
        case WeightFormat::Q5_K: pso = pso_gemv_q5k; break;
        case WeightFormat::Q6_K: pso = pso_gemv_q6k; break;
        case WeightFormat::Q8_0: pso = pso_gemv_q80; break;
        case WeightFormat::Q4_0: pso = pso_gemv_q40; break;
        case WeightFormat::Q5_0: pso = pso_gemv_q50; break;
        case WeightFormat::F16:  pso = pso_gemv_f16; break;
        case WeightFormat::BF16: pso = pso_gemv_bf16; break;
        case WeightFormat::F32:  pso = pso_gemv_f32; break;
        default: return;
      }
      [enc setComputePipelineState:pso];
      [enc setBuffer:w.buf offset:w.offset atIndex:0];
      [enc setBuffer:bx offset:0 atIndex:1];
      [enc setBuffer:by offset:0 atIndex:2];
      [enc setBuffer:bb offset:bo atIndex:3];
      [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    }
    // 2 SGs (64 threads) -> 8 rows per TG
    [enc dispatchThreadgroups:MTLSizeMake((w.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  }

  bool ensure_mb_scratch(uint32_t B) {
    if (B <= mb_cap && mb_hidden != nil) return true;
    const uint32_t new_cap = std::min<uint32_t>(128u, std::max<uint32_t>(B, 64u));
    auto alloc = [&](size_t bytes) -> id<MTLBuffer> {
      return [device newBufferWithLength:std::max<size_t>(bytes, 16u) options:MTLResourceStorageModeShared];
    };
    const uint32_t q_dim = cfg.n_heads * cfg.head_dim;
    const uint32_t kv_dim = cfg.n_kv_heads * cfg.head_dim;
    mb_toks     = alloc(size_t(new_cap) * sizeof(uint32_t));
    mb_hidden   = alloc(size_t(new_cap) * cfg.hidden_size * sizeof(f16));
    mb_norm     = alloc(size_t(new_cap) * cfg.hidden_size * sizeof(f16));
    mb_q        = alloc(size_t(new_cap) * q_dim * sizeof(f16));
    mb_k        = alloc(size_t(new_cap) * kv_dim * sizeof(f16));
    mb_v        = alloc(size_t(new_cap) * kv_dim * sizeof(f16));
    mb_attn_out = alloc(size_t(new_cap) * q_dim * sizeof(f16));
    mb_ffn_a    = alloc(size_t(new_cap) * std::max<uint32_t>(max_ffn_inter_dim, 1u) * sizeof(f16));
    mb_ffn_b    = alloc(size_t(new_cap) * std::max<uint32_t>(max_ffn_inter_dim, 1u) * sizeof(f16));
    if (has_any_moe) {
      mb_moe_ids     = alloc(size_t(new_cap) * cfg.expert_used_count * sizeof(uint32_t));
      mb_moe_weights = alloc(size_t(new_cap) * cfg.expert_used_count * sizeof(float));
      mb_moe_act     = alloc(size_t(new_cap) * cfg.expert_used_count * cfg.expert_inter_size * sizeof(float));
    }
    if (has_any_sh_gate) {
      mb_sh_out = alloc(size_t(new_cap) * cfg.hidden_size * sizeof(f16));
    }
    if (!mb_toks || !mb_hidden || !mb_norm || !mb_q || !mb_k || !mb_v || !mb_attn_out || !mb_ffn_a || !mb_ffn_b ||
        (has_any_moe && (!mb_moe_ids || !mb_moe_weights || !mb_moe_act)) ||
        (has_any_sh_gate && !mb_sh_out)) {
      mb_cap = 0u;
      return false;
    }
    mb_cap = new_cap;
    return true;
  }

  void resolve_moe_buffers(const LayerWeights& lw,
                           __strong id<MTLBuffer>& g_buf, NSUInteger& g_off, uint64_t& g_stride,
                           __strong id<MTLBuffer>& u_buf, NSUInteger& u_off, uint64_t& u_stride,
                           __strong id<MTLBuffer>& d_buf, NSUInteger& d_off, uint64_t& d_stride) const {
    if (flash_moe_active) {
      const uint32_t bid = lw.moe_bucket_id;
      g_buf = (__bridge id<MTLBuffer>)expert_cache.bucket_gate_buf(bid);
      u_buf = (__bridge id<MTLBuffer>)expert_cache.bucket_up_buf(bid);
      d_buf = (__bridge id<MTLBuffer>)expert_cache.bucket_down_buf(bid);
      g_off = u_off = d_off = 0u;
      g_stride = expert_layout.buckets[bid].gate_exp_bytes;
      u_stride = expert_layout.buckets[bid].up_exp_bytes;
      d_stride = expert_layout.buckets[bid].down_exp_bytes;
    } else {
      g_buf = lw.w_gate_exps.buf; g_off = lw.w_gate_exps.offset; g_stride = lw.w_gate_exps.expert_stride_bytes;
      u_buf = lw.w_up_exps.buf;   u_off = lw.w_up_exps.offset;   u_stride = lw.w_up_exps.expert_stride_bytes;
      d_buf = lw.w_down_exps.buf; d_off = lw.w_down_exps.offset; d_stride = lw.w_down_exps.expert_stride_bytes;
    }
  }

  void encode_gemm(id<MTLComputeCommandEncoder> enc, const MetalWeight& w,
                   id<MTLBuffer> bx, id<MTLBuffer> by, uint32_t B,
                   const MetalVecF32* bias, bool add_residual) {
    uint32_t flags = (add_residual ? 1u : 0u) | ((bias && bias->buf) ? 2u : 0u);
    LlmGemmParams gp{w.N, w.K, B, flags};
    id<MTLBuffer> bb = (bias && bias->buf) ? bias->buf : b_dummy;
    NSUInteger bo = (bias && bias->buf) ? bias->offset : 0;

    if (w.fmt == WeightFormat::SWIZZLED_Q4_32) {
      [enc setComputePipelineState:pso_gemm_q4_32];
      [enc setBuffer:w.buf_qs offset:0 atIndex:0];
      [enc setBuffer:w.buf_pr offset:0 atIndex:1];
      [enc setBuffer:bx offset:0 atIndex:2];
      [enc setBuffer:by offset:0 atIndex:3];
      [enc setBuffer:bb offset:bo atIndex:4];
      [enc setBytes:&gp length:sizeof(gp) atIndex:5];
    } else {
      id<MTLComputePipelineState> pso = nil;
      switch (w.fmt) {
        case WeightFormat::Q4_K: pso = pso_gemm_q4k; break;
        case WeightFormat::Q5_K: pso = pso_gemm_q5k; break;
        case WeightFormat::Q6_K: pso = pso_gemm_q6k; break;
        case WeightFormat::Q8_0: pso = pso_gemm_q80; break;
        case WeightFormat::Q4_0: pso = pso_gemm_q40; break;
        case WeightFormat::Q5_0: pso = pso_gemm_q50; break;
        case WeightFormat::F16:  pso = pso_gemm_f16; break;
        case WeightFormat::BF16: pso = pso_gemm_bf16; break;
        case WeightFormat::F32:  pso = pso_gemm_f32; break;
        default: return;
      }
      [enc setComputePipelineState:pso];
      [enc setBuffer:w.buf offset:w.offset atIndex:0];
      [enc setBuffer:bx offset:0 atIndex:1];
      [enc setBuffer:by offset:0 atIndex:2];
      [enc setBuffer:bb offset:bo atIndex:3];
      [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    }
    [enc dispatchThreadgroups:MTLSizeMake((w.N + 31u) / 32u, (B + 31u) / 32u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  static constexpr size_t pos_stride() { return Quest::kMaxSelectedTokens * sizeof(uint32_t); }
  size_t query_stride() const { return size_t(cfg.n_heads) * cfg.head_dim * sizeof(f16); }
  uint16_t* gpu_k(uint32_t l) { return static_cast<uint16_t*>(layers[l].k_cache.contents); }
  uint16_t* gpu_v(uint32_t l) { return static_cast<uint16_t*>(layers[l].v_cache.contents); }

  void reset_quest() {
    quest->reset_session();
    quest_len = decode_step = 0;
  }

  void build_positions(uint32_t l, uint32_t pos, bool single) {
    auto* positions = static_cast<uint32_t*>(b_quest_phys_pos.contents) +
                      size_t(l) * Quest::kMaxSelectedTokens;
    uint32_t count = quest->build_active_positions(l, pos, positions);
    // The new token is not committed yet. Its hot slot was reserved by prepare_write_range.
    if (single) positions[count++] = pos & (Quest::kHotTokens - 1u);
    quest_counts[l] = count;
  }

  // Prepare once before the first CB. A trap resumes at the expert dispatch, so
  // both completed layers and the tripped layer retain their original mappings.
  bool prepare_quest(uint32_t pos, uint32_t batch, uint32_t prompt_end,
                     bool& exact, std::string& err) {
    if (!quest) return true;
    if (pos == 0) {
      reset_quest();
      cached_tokens.clear();
    }
    if (pos != quest_len) {
      err = "Quest requires a contiguous KV prefix";
      return false;
    }
    const auto& config = quest->config();
    const uint32_t end = pos + batch;
    // The first evictions are pinned sinks and require no cold lookup.
    exact = prompt_end && end > Quest::kHotTokens + Quest::kSinkTokens &&
            (config.prefill_exact_all || prompt_end - end < config.tail_exact_tokens);
    // On failure the next request must restore or replay, never reuse partial layers.
    quest_len = UINT32_MAX;
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
      if (!quest->apply_completed_prefetch(l, gpu_k(l), gpu_v(l), true, err) ||
          !quest->prepare_write_range(l, pos, pos, batch, gpu_k(l), gpu_v(l), err)) return false;
      if (!exact) build_positions(l, pos, batch == 1);
    }
    return true;
  }

  // Only exact prefill needs current queries before attention. Normal prefill and
  // decode keep all layers in the same CB and use disjoint position/snapshot rows.
  struct ExactPrefill {
    id<MTLCommandBuffer> __strong& cb;
    std::string& err;
    bool failed = false;
    bool trapped = false;
  };

  bool gather_quest(ExactPrefill& step, id<MTLComputeCommandEncoder> __strong& enc,
                    uint32_t l, uint32_t pos, uint32_t batch, id<MTLBuffer> queries) {
    [enc endEncoding];
    [step.cb commit];
    [step.cb waitUntilCompleted];
    if (step.cb.status == MTLCommandBufferStatusError) {
      step.err = "Metal Quest query execution error";
      step.failed = true;
      return false;
    }
    if (static_cast<ExpertTrapState*>(b_trap.contents)->tripped) {
      step.trapped = true;
      return false;
    }
    std::vector<uint32_t> wanted;
    quest->score_top_blocks(l, static_cast<const uint16_t*>(queries.contents), batch,
                            pos / Quest::kBlockTokens, wanted);
    if (!wanted.empty() && !quest->ensure_blocks_resident_sync(
            l, wanted.data(), uint32_t(wanted.size()), gpu_k(l), gpu_v(l), step.err)) {
      step.failed = true;
      return false;
    }
    build_positions(l, pos, batch == 1);
    step.cb = [queue commandBuffer];
    enc = [step.cb computeCommandEncoder];
    [enc setBuffer:b_trap offset:0 atIndex:30];
    return true;
  }

  bool finish_quest(uint32_t end, uint32_t prompt_end, std::string& err) {
    if (!quest) return true;
    const bool last_batch = prompt_end == end;
    std::vector<uint32_t> wanted;
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
      quest->commit_tokens(l, end, gpu_k(l));
      if (end <= Quest::kHotTokens + Quest::kSinkTokens) continue;
      const bool refresh = prompt_end ? last_batch : quest->should_trigger_refresh(l, decode_step, end);
      if (!refresh) continue;
      auto* q = static_cast<const uint16_t*>(b_quest_q_snap.contents) + l * (query_stride() / sizeof(f16));
      wanted.clear();
      quest->score_top_blocks(l, q, 1, end / Quest::kBlockTokens, wanted);
      if (wanted.empty()) continue;
      if (quest->config().async_prefetch) {
        quest->enqueue_async_prefetch(l, wanted.data(), uint32_t(wanted.size()));
      } else if (!quest->ensure_blocks_resident_sync(l, wanted.data(), uint32_t(wanted.size()),
                                                     gpu_k(l), gpu_v(l), err)) return false;
    }
    quest_len = end;
    decode_step = prompt_end ? 0 : decode_step + 1;
    return true;
  }

  void encode_token_step_range(id<MTLComputeCommandEncoder> __strong& enc, uint32_t token_id, uint32_t pos,
                               uint32_t start_layer, bool resume_from_moe,
                               bool compute_final_norm, bool compute_logits, bool run_argmax, ExactPrefill* exact = nullptr) {
    // 1. Token embedding -> b_hidden (only on fresh start at layer 0)
    if (start_layer == 0u && !resume_from_moe) {
      id<MTLComputePipelineState> epso = nil;
      switch (tok_embd.fmt) {
        case WeightFormat::Q4_K: epso = pso_embed_q4k; break;
        case WeightFormat::Q5_K: epso = pso_embed_q5k; break;
        case WeightFormat::Q6_K: epso = pso_embed_q6k; break;
        case WeightFormat::Q8_0: epso = pso_embed_q80; break;
        case WeightFormat::Q4_0: epso = pso_embed_q40; break;
        case WeightFormat::Q5_0: epso = pso_embed_q50; break;
        case WeightFormat::F16:  epso = pso_embed_f16; break;
        case WeightFormat::BF16: epso = pso_embed_bf16; break;
        case WeightFormat::F32:  epso = pso_embed_f32; break;
        default: return;
      }
      [enc setComputePipelineState:epso];
      [enc setBuffer:tok_embd.buf offset:tok_embd.offset atIndex:0];
      [enc setBuffer:b_hidden offset:0 atIndex:1];
      [enc setBytes:&token_id length:sizeof(token_id) atIndex:2];
      [enc setBytes:&cfg.hidden_size length:sizeof(cfg.hidden_size) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((cfg.hidden_size + 127u) / 128u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    const LlmNormParams norm_p{cfg.hidden_size, cfg.rms_norm_eps};
    const uint32_t seq_len = pos + 1u;
    const uint32_t split_k = (seq_len < 64u) ? 1u : (seq_len < 256u ? 4u : (seq_len < 1024u ? 16u : 32u));
    const uint32_t gqa = cfg.n_heads / cfg.n_kv_heads;
    const uint32_t gqa_groups = (gqa + 7u) / 8u;
    id<MTLComputePipelineState> pso_flash =
        (cfg.head_dim == 64u) ? pso_flash_d64 : (cfg.head_dim == 128u ? pso_flash_d128 : pso_flash_d256);

    // 2. Layers [start_layer .. n_layers)
    for (uint32_t l = start_layer; l < cfg.n_layers; ++l) {
      const auto& lw = layers[l];
      const bool skip_attn_and_route = (l == start_layer && resume_from_moe);

      if (!skip_attn_and_route) {
        // 2a. Pre-Attention RMSNorm
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:b_hidden offset:0 atIndex:0];
        [enc setBuffer:lw.attn_norm.buf offset:lw.attn_norm.offset atIndex:1];
        [enc setBuffer:b_norm offset:0 atIndex:2];
        [enc setBytes:&norm_p length:sizeof(norm_p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2b. Q / K / V projections (with optional Qwen2 biases)
        encode_gemv(enc, lw.wq, b_norm, b_q, &lw.bq, false);
        encode_gemv(enc, lw.wk, b_norm, b_k, &lw.bk, false);
        encode_gemv(enc, lw.wv, b_norm, b_v, &lw.bv, false);

        // 2c. Mega-Fused QK-Norm + RoPE + KV Cache Write
        {
          uint32_t rflags = ((lw.q_norm.buf && lw.k_norm.buf) ? 1u : 0u) | (cfg.neox_rope ? 2u : 0u);
          LlmRopeKvParams rp{cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.rope_dim,
                             pos, quest ? Quest::kPhysTokens : cfg.max_seq_len,
                             rflags | (quest ? 4u : 0u), cfg.rope_freq_base, cfg.rms_norm_eps};
          [enc setComputePipelineState:pso_rope_kv];
          [enc setBuffer:b_q offset:0 atIndex:0];
          [enc setBuffer:b_k offset:0 atIndex:1];
          [enc setBuffer:b_v offset:0 atIndex:2];
          [enc setBuffer:(lw.q_norm.buf ? lw.q_norm.buf : b_dummy) offset:lw.q_norm.offset atIndex:3];
          [enc setBuffer:(lw.k_norm.buf ? lw.k_norm.buf : b_dummy) offset:lw.k_norm.offset atIndex:4];
          [enc setBuffer:lw.k_cache offset:0 atIndex:5];
          [enc setBuffer:lw.v_cache offset:0 atIndex:6];
          [enc setBytes:&rp length:sizeof(rp) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(cfg.n_heads + cfg.n_kv_heads, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        if (exact && !gather_quest(*exact, enc, l, pos, 1u, b_q)) return;

        // 2d. Split-K GQA Flash Decoding
        {
          LlmAttnParams ap{cfg.n_heads, cfg.n_kv_heads, cfg.head_dim,
                           quest ? quest_counts[l] : seq_len,
                           quest ? Quest::kPhysTokens : cfg.max_seq_len, split_k, 1.0f / std::sqrt(float(cfg.head_dim))};
          [enc setComputePipelineState:pso_flash];
          [enc setBuffer:b_q offset:0 atIndex:0];
          [enc setBuffer:lw.k_cache offset:0 atIndex:1];
          [enc setBuffer:lw.v_cache offset:0 atIndex:2];
          [enc setBuffer:b_partial_o offset:0 atIndex:3];
          [enc setBuffer:b_partial_ml offset:0 atIndex:4];
          [enc setBytes:&ap length:sizeof(ap) atIndex:5];
          if (quest) {
            [enc setBuffer:b_quest_phys_pos offset:l * pos_stride() atIndex:6];
            [enc setBuffer:b_quest_q_snap offset:l * query_stride() atIndex:7];
          }
          [enc dispatchThreadgroups:MTLSizeMake(split_k, cfg.n_kv_heads, gqa_groups)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          [enc setComputePipelineState:pso_flash_reduce];
          [enc setBuffer:b_partial_o offset:0 atIndex:0];
          [enc setBuffer:b_partial_ml offset:0 atIndex:1];
          [enc setBuffer:b_attn_out offset:0 atIndex:2];
          [enc setBytes:&ap length:sizeof(ap) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(cfg.n_heads, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        // 2e. Output Projection + Fused Residual Add into b_hidden
        encode_gemv(enc, lw.wo, b_attn_out, b_hidden, nullptr, true);

        // 2f. Pre-FFN RMSNorm
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:b_hidden offset:0 atIndex:0];
        [enc setBuffer:lw.ffn_norm.buf offset:lw.ffn_norm.offset atIndex:1];
        [enc setBuffer:b_norm offset:0 atIndex:2];
        [enc setBytes:&norm_p length:sizeof(norm_p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      // 2g-2h. Dense FFN OR MoE FFN (+ optional Shared Expert)
      auto encode_gate_up_swiglu = [&](const MetalWeight& wg, const MetalWeight& wu, uint32_t inter_dim) {
        if (wg.fmt == WeightFormat::SWIZZLED_Q4_32 && wu.fmt == WeightFormat::SWIZZLED_Q4_32) {
          LlmGemvParams fp{inter_dim, cfg.hidden_size, 0u, 0u};
          [enc setComputePipelineState:pso_gate_up_q4_32];
          [enc setBuffer:wg.buf_qs offset:0 atIndex:0];
          [enc setBuffer:wg.buf_pr offset:0 atIndex:1];
          [enc setBuffer:wu.buf_qs offset:0 atIndex:2];
          [enc setBuffer:wu.buf_pr offset:0 atIndex:3];
          [enc setBuffer:b_norm offset:0 atIndex:4];
          [enc setBuffer:b_ffn_a offset:0 atIndex:5];
          [enc setBytes:&fp length:sizeof(fp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake((inter_dim + 3u) / 4u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (wg.fmt == WeightFormat::Q4_K && wu.fmt == WeightFormat::Q4_K) {
          LlmGemvParams fp{inter_dim, cfg.hidden_size, 0u, 0u};
          [enc setComputePipelineState:pso_gate_up_q4k];
          [enc setBuffer:wg.buf offset:wg.offset atIndex:0];
          [enc setBuffer:wu.buf offset:wu.offset atIndex:1];
          [enc setBuffer:b_norm offset:0 atIndex:2];
          [enc setBuffer:b_ffn_a offset:0 atIndex:3];
          [enc setBytes:&fp length:sizeof(fp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((inter_dim + 3u) / 4u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
          encode_gemv(enc, wg, b_norm, b_ffn_a, nullptr, false);
          encode_gemv(enc, wu, b_norm, b_ffn_b, nullptr, false);
          [enc setComputePipelineState:pso_swiglu];
          [enc setBuffer:b_ffn_a offset:0 atIndex:0];
          [enc setBuffer:b_ffn_b offset:0 atIndex:1];
          [enc setBuffer:b_ffn_a offset:0 atIndex:2];
          [enc setBytes:&inter_dim length:sizeof(inter_dim) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((inter_dim + 127u) / 128u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      };

      if (!lw.is_moe) {
        encode_gate_up_swiglu(lw.w_gate, lw.w_up, lw.w_gate.N);
        encode_gemv(enc, lw.w_down, b_ffn_a, b_hidden, nullptr, true);
      } else {
        // 2g-1. Router + Softmax + Top-K (skipped when resuming after trap because b_moe_ids/weights are preserved!)
        if (!skip_attn_and_route) {
          LlmMoeRouteParams mrp{cfg.hidden_size, cfg.expert_count, cfg.expert_used_count,
                                cfg.norm_top_k_prob ? 1u : 0u};
          [enc setComputePipelineState:pso_moe_route_topk];
          [enc setBuffer:b_norm offset:0 atIndex:0];
          [enc setBuffer:lw.moe_router.buf offset:lw.moe_router.offset atIndex:1];
          [enc setBuffer:b_moe_ids offset:0 atIndex:2];
          [enc setBuffer:b_moe_weights offset:0 atIndex:3];
          [enc setBytes:&mrp length:sizeof(mrp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2g-1b. Dynamic Flash-MoE Trap Check + Slot Translation
        if (flash_moe_active) {
          LlmMoeTrapCheckParams tcp{l, 1u, cfg.expert_used_count, cfg.expert_count};
          id<MTLBuffer> st_buf = (__bridge id<MTLBuffer>)expert_cache.slot_table_buf();
          [enc setComputePipelineState:pso_moe_check_trap];
          [enc setBuffer:b_moe_ids offset:0 atIndex:0];
          [enc setBuffer:st_buf offset:0 atIndex:1];
          [enc setBytes:&tcp length:sizeof(tcp) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        id<MTLBuffer> g_buf = nil, u_buf = nil, d_buf = nil;
        NSUInteger g_off = 0, u_off = 0, d_off = 0;
        uint64_t g_stride = 0, u_stride = 0, d_stride = 0;
        resolve_moe_buffers(lw, g_buf, g_off, g_stride, u_buf, u_off, u_stride, d_buf, d_off, d_stride);

        // 2g-2. Fused MoE Gate + Up + SwiGLU for Top-K experts
        {
          LlmMoeGateUpParams mgp{lw.w_gate_exps.N, lw.w_gate_exps.K, cfg.expert_used_count,
                                 moe_fmt_id(lw.w_gate_exps.fmt), moe_fmt_id(lw.w_up_exps.fmt), 0u,
                                 g_stride, u_stride};
          [enc setComputePipelineState:pso_moe_gate_up_swiglu];
          [enc setBuffer:g_buf offset:g_off atIndex:0];
          [enc setBuffer:u_buf offset:u_off atIndex:1];
          [enc setBuffer:b_norm offset:0 atIndex:2];
          [enc setBuffer:b_moe_ids offset:0 atIndex:3];
          [enc setBuffer:b_moe_act offset:0 atIndex:4];
          [enc setBytes:&mgp length:sizeof(mgp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((lw.w_gate_exps.N + 3u) / 4u, cfg.expert_used_count, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        // 2g-3. Weighted MoE Down Projection + Direct Residual Add into b_hidden
        {
          LlmMoeDownParams mdp{lw.w_down_exps.N, lw.w_down_exps.K, cfg.expert_used_count,
                               moe_fmt_id(lw.w_down_exps.fmt), d_stride};
          [enc setComputePipelineState:pso_moe_down_accum];
          [enc setBuffer:d_buf offset:d_off atIndex:0];
          [enc setBuffer:b_moe_act offset:0 atIndex:1];
          [enc setBuffer:b_moe_ids offset:0 atIndex:2];
          [enc setBuffer:b_moe_weights offset:0 atIndex:3];
          [enc setBuffer:b_hidden offset:0 atIndex:4];
          [enc setBytes:&mdp length:sizeof(mdp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((lw.w_down_exps.N + 7u) / 8u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        // 2h. Optional Shared Expert (e.g. qwen2moe)
        if (lw.has_shared_expert) {
          encode_gate_up_swiglu(lw.w_gate_shexp, lw.w_up_shexp, lw.w_gate_shexp.N);
          if (lw.sh_gate_w.buf) {
            encode_gemv(enc, lw.w_down_shexp, b_ffn_a, b_sh_out, nullptr, false);
            [enc setComputePipelineState:pso_sigmoid_gate_add];
            [enc setBuffer:b_norm offset:0 atIndex:0];
            [enc setBuffer:lw.sh_gate_w.buf offset:lw.sh_gate_w.offset atIndex:1];
            [enc setBuffer:b_sh_out offset:0 atIndex:2];
            [enc setBuffer:b_hidden offset:0 atIndex:3];
            [enc setBytes:&cfg.hidden_size length:sizeof(cfg.hidden_size) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          } else {
            encode_gemv(enc, lw.w_down_shexp, b_ffn_a, b_hidden, nullptr, true);
          }
        }
      }
    }

    if (!compute_final_norm && !compute_logits) return;

    // 3. Final RMSNorm -> b_norm
    [enc setComputePipelineState:pso_rmsnorm];
    [enc setBuffer:b_hidden offset:0 atIndex:0];
    [enc setBuffer:out_norm.buf offset:out_norm.offset atIndex:1];
    [enc setBuffer:b_norm offset:0 atIndex:2];
    [enc setBytes:&norm_p length:sizeof(norm_p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (!compute_logits) return;

    // 3b. LM Head
    encode_gemv(enc, lm_head, b_norm, b_logits, nullptr, false);

    // 4. Optional 2-Stage GPU Argmax
    if (run_argmax) {
      LlmArgmaxParams ap{cfg.vocab_size, 64u};
      [enc setComputePipelineState:pso_argmax1];
      [enc setBuffer:b_logits offset:0 atIndex:0];
      [enc setBuffer:b_argmax_v offset:0 atIndex:1];
      [enc setBuffer:b_argmax_i offset:0 atIndex:2];
      [enc setBytes:&ap length:sizeof(ap) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:pso_argmax2];
      [enc setBuffer:b_argmax_v offset:0 atIndex:0];
      [enc setBuffer:b_argmax_i offset:0 atIndex:1];
      [enc setBuffer:b_argmax_out offset:0 atIndex:2];
      [enc setBytes:&ap length:sizeof(ap) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
  }

  void encode_token_step(id<MTLComputeCommandEncoder> enc, uint32_t token_id, uint32_t pos,
                         bool compute_logits, bool run_argmax) {
    encode_token_step_range(enc, token_id, pos, 0u, false, compute_logits, compute_logits, run_argmax);
  }

  bool run_token_step(uint32_t token_id, uint32_t pos,
                      bool compute_final_norm, bool compute_logits, bool run_argmax,
                      std::string& err, uint32_t prompt_end = 0) {
    bool exact = false;
    if (!prepare_quest(pos, 1u, prompt_end, exact, err)) return false;
    auto* trap = static_cast<ExpertTrapState*>(b_trap.contents);
    uint32_t start_layer = 0u;
    bool resume_from_moe = false;
    while (true) {
      trap->tripped = 0u;
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBuffer:b_trap offset:0 atIndex:30];
      ExactPrefill step{cb, err};
      encode_token_step_range(enc, token_id, pos, start_layer, resume_from_moe,
                              compute_final_norm, compute_logits, run_argmax, exact ? &step : nullptr);
      if (step.failed) return false;
      // A previous layer may have trapped before the query fence.
      if (!step.trapped) {
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
      }
      if ([cb status] == MTLCommandBufferStatusError) {
        err = "Metal token step execution error";
        return false;
      }
      if (!flash_moe_active) break;
      if (trap->tripped == 0u) {
        uint32_t clean_layers = cfg.n_layers - start_layer;
        if (resume_from_moe && clean_layers > 0u) --clean_layers;  // resume layer already counted as trap
        if (clean_layers > 0u) {
          expert_cache.record_hit_layers(clean_layers, clean_layers * cfg.expert_used_count);
        }
        break;
      }
      const uint32_t ml = trap->miss_layer;
      if (ml > start_layer) {
        uint32_t clean = ml - start_layer;
        if (resume_from_moe && clean > 0u) --clean;
        if (clean > 0u) expert_cache.record_hit_layers(clean, clean * cfg.expert_used_count);
      }
      if (!expert_cache.ensure_layer_experts(ml, trap->required_ids, trap->required_count, err)) {
        return false;
      }
      start_layer = ml;
      resume_from_moe = true;
    }
    return finish_quest(pos + 1u, prompt_end, err);
  }

  void encode_prefill_batch_range(id<MTLComputeCommandEncoder> __strong& enc, uint32_t B, uint32_t start_pos,
                                  uint32_t start_layer, bool resume_from_moe,
                                  bool compute_final_norm, bool compute_logits, bool run_argmax, ExactPrefill* exact = nullptr) {
    // 1. Batched Embedding Lookup -> mb_hidden [B, hidden]
    if (start_layer == 0u && !resume_from_moe) {
      LlmEmbedMbParams ep{cfg.hidden_size, B, moe_fmt_id(tok_embd.fmt), 0u};
      [enc setComputePipelineState:pso_embed_mb];
      [enc setBuffer:tok_embd.buf offset:tok_embd.offset atIndex:0];
      [enc setBuffer:mb_hidden offset:0 atIndex:1];
      [enc setBuffer:mb_toks offset:0 atIndex:2];
      [enc setBytes:&ep length:sizeof(ep) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((cfg.hidden_size + 127u) / 128u, B, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    const LlmNormParams norm_p{cfg.hidden_size, cfg.rms_norm_eps};
    id<MTLComputePipelineState> pso_prefill =
        (cfg.head_dim == 64u) ? pso_prefill_d64 : (cfg.head_dim == 128u ? pso_prefill_d128 : pso_prefill_d256);

    for (uint32_t l = start_layer; l < cfg.n_layers; ++l) {
      const auto& lw = layers[l];
      const bool skip_attn_and_route = (l == start_layer && resume_from_moe);

      if (!skip_attn_and_route) {
        // 2a. Batched Pre-Attention RMSNorm
        [enc setComputePipelineState:pso_rmsnorm_mb];
        [enc setBuffer:mb_hidden offset:0 atIndex:0];
        [enc setBuffer:lw.attn_norm.buf offset:lw.attn_norm.offset atIndex:1];
        [enc setBuffer:mb_norm offset:0 atIndex:2];
        [enc setBytes:&norm_p length:sizeof(norm_p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2b. Batched Q / K / V projections via 32x32 MMA32 GEMM
        encode_gemm(enc, lw.wq, mb_norm, mb_q, B, &lw.bq, false);
        encode_gemm(enc, lw.wk, mb_norm, mb_k, B, &lw.bk, false);
        encode_gemm(enc, lw.wv, mb_norm, mb_v, B, &lw.bv, false);

        // 2c. Batched QK-Norm + RoPE + KV Cache Write
        {
          uint32_t rflags = ((lw.q_norm.buf && lw.k_norm.buf) ? 1u : 0u) | (cfg.neox_rope ? 2u : 0u);
          LlmRopeKvParams rp{cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.rope_dim,
                             start_pos, quest ? Quest::kPhysTokens : cfg.max_seq_len,
                             rflags | (quest ? 4u : 0u), cfg.rope_freq_base, cfg.rms_norm_eps};
          [enc setComputePipelineState:pso_rope_kv_mb];
          [enc setBuffer:mb_q offset:0 atIndex:0];
          [enc setBuffer:mb_k offset:0 atIndex:1];
          [enc setBuffer:mb_v offset:0 atIndex:2];
          [enc setBuffer:(lw.q_norm.buf ? lw.q_norm.buf : b_dummy) offset:lw.q_norm.offset atIndex:3];
          [enc setBuffer:(lw.k_norm.buf ? lw.k_norm.buf : b_dummy) offset:lw.k_norm.offset atIndex:4];
          [enc setBuffer:lw.k_cache offset:0 atIndex:5];
          [enc setBuffer:lw.v_cache offset:0 atIndex:6];
          [enc setBytes:&rp length:sizeof(rp) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(cfg.n_heads + cfg.n_kv_heads, B, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        if (exact && !gather_quest(*exact, enc, l, start_pos, B, mb_q)) return;

        // 2d. Batched Causal GQA Flash Prefill Attention
        {
          LlmPrefillAttnParams ap{cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, start_pos,
                                  B, quest ? Quest::kPhysTokens : cfg.max_seq_len,
                                  1.0f / std::sqrt(float(cfg.head_dim)), quest ? quest_counts[l] : 0u};
          [enc setComputePipelineState:pso_prefill];
          [enc setBuffer:mb_q offset:0 atIndex:0];
          [enc setBuffer:lw.k_cache offset:0 atIndex:1];
          [enc setBuffer:lw.v_cache offset:0 atIndex:2];
          [enc setBuffer:mb_attn_out offset:0 atIndex:3];
          [enc setBytes:&ap length:sizeof(ap) atIndex:4];
          if (quest) {
            [enc setBuffer:b_quest_phys_pos offset:l * pos_stride() atIndex:5];
            [enc setBuffer:b_quest_q_snap offset:l * query_stride() atIndex:6];
          }
          [enc dispatchThreadgroups:MTLSizeMake((B + 3u) / 4u, cfg.n_heads, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // 2e. Batched O-Proj + Fused Residual Add into mb_hidden
        encode_gemm(enc, lw.wo, mb_attn_out, mb_hidden, B, nullptr, true);

        // 2f. Batched Pre-FFN RMSNorm
        [enc setComputePipelineState:pso_rmsnorm_mb];
        [enc setBuffer:mb_hidden offset:0 atIndex:0];
        [enc setBuffer:lw.ffn_norm.buf offset:lw.ffn_norm.offset atIndex:1];
        [enc setBuffer:mb_norm offset:0 atIndex:2];
        [enc setBytes:&norm_p length:sizeof(norm_p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      auto encode_dense_ffn_mb = [&](const MetalWeight& wg, const MetalWeight& wu, uint32_t inter_dim) {
        if (wg.fmt == WeightFormat::SWIZZLED_Q4_32 && wu.fmt == WeightFormat::SWIZZLED_Q4_32) {
          LlmGemmParams fp{inter_dim, cfg.hidden_size, B, 0u};
          [enc setComputePipelineState:pso_gate_up_q4_32_mb];
          [enc setBuffer:wg.buf_qs offset:0 atIndex:0];
          [enc setBuffer:wg.buf_pr offset:0 atIndex:1];
          [enc setBuffer:wu.buf_qs offset:0 atIndex:2];
          [enc setBuffer:wu.buf_pr offset:0 atIndex:3];
          [enc setBuffer:mb_norm offset:0 atIndex:4];
          [enc setBuffer:mb_ffn_a offset:0 atIndex:5];
          [enc setBytes:&fp length:sizeof(fp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake((inter_dim + 31u) / 32u, (B + 31u) / 32u, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          encode_gemm(enc, wg, mb_norm, mb_ffn_a, B, nullptr, false);
          encode_gemm(enc, wu, mb_norm, mb_ffn_b, B, nullptr, false);
          uint32_t total_n = B * inter_dim;
          [enc setComputePipelineState:pso_swiglu];
          [enc setBuffer:mb_ffn_a offset:0 atIndex:0];
          [enc setBuffer:mb_ffn_b offset:0 atIndex:1];
          [enc setBuffer:mb_ffn_a offset:0 atIndex:2];
          [enc setBytes:&total_n length:sizeof(total_n) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((total_n + 127u) / 128u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      };

      if (!lw.is_moe) {
        encode_dense_ffn_mb(lw.w_gate, lw.w_up, lw.w_gate.N);
        encode_gemm(enc, lw.w_down, mb_ffn_a, mb_hidden, B, nullptr, true);
      } else {
        if (!skip_attn_and_route) {
          LlmMoeRouteParams mrp{cfg.hidden_size, cfg.expert_count, cfg.expert_used_count,
                                cfg.norm_top_k_prob ? 1u : 0u};
          [enc setComputePipelineState:pso_moe_route_mb];
          [enc setBuffer:mb_norm offset:0 atIndex:0];
          [enc setBuffer:lw.moe_router.buf offset:lw.moe_router.offset atIndex:1];
          [enc setBuffer:mb_moe_ids offset:0 atIndex:2];
          [enc setBuffer:mb_moe_weights offset:0 atIndex:3];
          [enc setBytes:&mrp length:sizeof(mrp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (flash_moe_active) {
          LlmMoeTrapCheckParams tcp{l, B, cfg.expert_used_count, cfg.expert_count};
          id<MTLBuffer> st_buf = (__bridge id<MTLBuffer>)expert_cache.slot_table_buf();
          [enc setComputePipelineState:pso_moe_check_trap];
          [enc setBuffer:mb_moe_ids offset:0 atIndex:0];
          [enc setBuffer:st_buf offset:0 atIndex:1];
          [enc setBytes:&tcp length:sizeof(tcp) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        id<MTLBuffer> g_buf = nil, u_buf = nil, d_buf = nil;
        NSUInteger g_off = 0, u_off = 0, d_off = 0;
        uint64_t g_stride = 0, u_stride = 0, d_stride = 0;
        resolve_moe_buffers(lw, g_buf, g_off, g_stride, u_buf, u_off, u_stride, d_buf, d_off, d_stride);

        {
          LlmMoeGateUpParams mgp{lw.w_gate_exps.N, lw.w_gate_exps.K, cfg.expert_used_count,
                                 moe_fmt_id(lw.w_gate_exps.fmt), moe_fmt_id(lw.w_up_exps.fmt), 0u,
                                 g_stride, u_stride};
          [enc setComputePipelineState:pso_moe_gate_up_mb];
          [enc setBuffer:g_buf offset:g_off atIndex:0];
          [enc setBuffer:u_buf offset:u_off atIndex:1];
          [enc setBuffer:mb_norm offset:0 atIndex:2];
          [enc setBuffer:mb_moe_ids offset:0 atIndex:3];
          [enc setBuffer:mb_moe_act offset:0 atIndex:4];
          [enc setBytes:&mgp length:sizeof(mgp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((lw.w_gate_exps.N + 3u) / 4u, cfg.expert_used_count, B)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        {
          LlmMoeDownParams mdp{lw.w_down_exps.N, lw.w_down_exps.K, cfg.expert_used_count,
                               moe_fmt_id(lw.w_down_exps.fmt), d_stride};
          [enc setComputePipelineState:pso_moe_down_mb];
          [enc setBuffer:d_buf offset:d_off atIndex:0];
          [enc setBuffer:mb_moe_act offset:0 atIndex:1];
          [enc setBuffer:mb_moe_ids offset:0 atIndex:2];
          [enc setBuffer:mb_moe_weights offset:0 atIndex:3];
          [enc setBuffer:mb_hidden offset:0 atIndex:4];
          [enc setBytes:&mdp length:sizeof(mdp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((lw.w_down_exps.N + 7u) / 8u, B, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        if (lw.has_shared_expert) {
          encode_dense_ffn_mb(lw.w_gate_shexp, lw.w_up_shexp, lw.w_gate_shexp.N);
          if (lw.sh_gate_w.buf) {
            encode_gemm(enc, lw.w_down_shexp, mb_ffn_a, mb_sh_out, B, nullptr, false);
            [enc setComputePipelineState:pso_sigmoid_gate_add_mb];
            [enc setBuffer:mb_norm offset:0 atIndex:0];
            [enc setBuffer:lw.sh_gate_w.buf offset:lw.sh_gate_w.offset atIndex:1];
            [enc setBuffer:mb_sh_out offset:0 atIndex:2];
            [enc setBuffer:mb_hidden offset:0 atIndex:3];
            [enc setBytes:&cfg.hidden_size length:sizeof(cfg.hidden_size) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          } else {
            encode_gemm(enc, lw.w_down_shexp, mb_ffn_a, mb_hidden, B, nullptr, true);
          }
        }
      }
    }

    if (!compute_final_norm && !compute_logits) return;

    // 3. Final RMSNorm on the last token of the batch -> b_norm [hidden]
    const NSUInteger last_hid_off = NSUInteger(B - 1u) * cfg.hidden_size * sizeof(f16);
    [enc setComputePipelineState:pso_rmsnorm];
    [enc setBuffer:mb_hidden offset:last_hid_off atIndex:0];
    [enc setBuffer:out_norm.buf offset:out_norm.offset atIndex:1];
    [enc setBuffer:b_norm offset:0 atIndex:2];
    [enc setBytes:&norm_p length:sizeof(norm_p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (!compute_logits) return;

    encode_gemv(enc, lm_head, b_norm, b_logits, nullptr, false);

    if (run_argmax) {
      LlmArgmaxParams ap{cfg.vocab_size, 64u};
      [enc setComputePipelineState:pso_argmax1];
      [enc setBuffer:b_logits offset:0 atIndex:0];
      [enc setBuffer:b_argmax_v offset:0 atIndex:1];
      [enc setBuffer:b_argmax_i offset:0 atIndex:2];
      [enc setBytes:&ap length:sizeof(ap) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:pso_argmax2];
      [enc setBuffer:b_argmax_v offset:0 atIndex:0];
      [enc setBuffer:b_argmax_i offset:0 atIndex:1];
      [enc setBuffer:b_argmax_out offset:0 atIndex:2];
      [enc setBytes:&ap length:sizeof(ap) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
  }

  bool run_prefill_batch(const int32_t* tok_ids, uint32_t B, uint32_t start_pos,
                         bool compute_final_norm, bool compute_logits, bool run_argmax,
                         std::string& err, uint32_t prompt_end = 0) {
    if (B == 0u) return true;
    if (B == 1u) {
      return run_token_step(static_cast<uint32_t>(tok_ids[0]), start_pos,
                            compute_final_norm, compute_logits, run_argmax, err, prompt_end);
    }
    if (!ensure_mb_scratch(B)) {
      err = "OOM allocating batched prefill Metal scratch buffers";
      return false;
    }
    uint32_t* dst_toks = static_cast<uint32_t*>(mb_toks.contents);
    for (uint32_t i = 0; i < B; ++i) dst_toks[i] = static_cast<uint32_t>(tok_ids[i]);

    bool exact = false;
    if (!prepare_quest(start_pos, B, prompt_end, exact, err)) return false;
    auto* trap = static_cast<ExpertTrapState*>(b_trap.contents);
    uint32_t start_layer = 0u;
    bool resume_from_moe = false;
    while (true) {
      trap->tripped = 0u;
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBuffer:b_trap offset:0 atIndex:30];
      ExactPrefill step{cb, err};
      encode_prefill_batch_range(enc, B, start_pos, start_layer, resume_from_moe,
                                 compute_final_norm, compute_logits, run_argmax, exact ? &step : nullptr);
      if (step.failed) return false;
      // A previous layer may have trapped before the query fence.
      if (!step.trapped) {
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
      }
      if ([cb status] == MTLCommandBufferStatusError) {
        err = "Metal batched prefill execution error";
        return false;
      }
      if (!flash_moe_active) break;
      if (trap->tripped == 0u) {
        uint32_t clean_layers = cfg.n_layers - start_layer;
        if (resume_from_moe && clean_layers > 0u) --clean_layers;
        if (clean_layers > 0u) {
          expert_cache.record_hit_layers(clean_layers, clean_layers * cfg.expert_used_count * B);
        }
        break;
      }
      const uint32_t ml = trap->miss_layer;
      if (ml > start_layer) {
        uint32_t clean = ml - start_layer;
        if (resume_from_moe && clean > 0u) --clean;
        if (clean > 0u) expert_cache.record_hit_layers(clean, clean * cfg.expert_used_count * B);
      }
      if (!expert_cache.ensure_layer_experts(ml, trap->required_ids, trap->required_count, err)) {
        return false;
      }
      start_layer = ml;
      resume_from_moe = true;
    }
    return finish_quest(start_pos + B, prompt_end, err);
  }
};

NativeLlmEngine::NativeLlmEngine() : impl_(new Impl()) {}
NativeLlmEngine::~NativeLlmEngine() { delete impl_; }

bool NativeLlmEngine::load(const std::string& model_or_path, const LlmLoadOptions& opts, std::string& err) {
  @autoreleasepool {
    auto t_start = std::chrono::steady_clock::now();
    impl_->quest.reset();
    impl_->b_quest_phys_pos = nil;
    impl_->b_quest_q_snap = nil;
    impl_->quest_len = impl_->decode_step = 0;
    impl_->stats = {};
    impl_->cfg = {};
    impl_->residency_allocs.clear();
    impl_->cached_tokens.clear();
    impl_->prefix_slots.clear();
    impl_->prefix_cache_used_bytes = 0;
    impl_->lru_clock = 0;
    impl_->next_slot_id = 1;

    const uint64_t sys_ram = static_cast<uint64_t>([[NSProcessInfo processInfo] physicalMemory]);
    impl_->prefix_cache_max_bytes =
        (sys_ram >= 24ULL * 1024ULL * 1024ULL * 1024ULL)
            ? (1024ULL * 1024ULL * 1024ULL)
            : (512ULL * 1024ULL * 1024ULL);
    if (const char* env_mib = std::getenv("MAKO_PREFIX_CACHE_MIB")) {
      char* endp = nullptr;
      unsigned long long mib = std::strtoull(env_mib, &endp, 10);
      if (endp && endp != env_mib) {
        impl_->prefix_cache_max_bytes = mib * 1024ULL * 1024ULL;
      }
    }

    std::vector<std::string> blobs;
    if (!resolve_ollama_model_blobs(model_or_path, blobs, err)) return false;
    if (!impl_->gguf.open(blobs[0], err)) return false;

    const auto& g = impl_->gguf;
    auto& c = impl_->cfg;
    c.arch = g.get_string("general.architecture", "llama");
    c.name = g.get_string("general.name", model_or_path);

    if (c.arch != "llama" && c.arch != "qwen2" && c.arch != "qwen3" &&
        c.arch != "qwen3moe" && c.arch != "qwen2moe") {
      err = "Architecture '" + c.arch +
            "' is not supported in NativeLlmEngine (supported: llama, qwen2, qwen3, qwen2moe, qwen3moe)";
      return false;
    }

    auto arch_u32 = [&](const std::string& suffix, uint32_t fb) -> uint32_t {
      return static_cast<uint32_t>(g.get_u64(c.arch + "." + suffix, fb));
    };
    auto arch_f32 = [&](const std::string& suffix, float fb) -> float {
      return static_cast<float>(g.get_f64(c.arch + "." + suffix, fb));
    };
    auto read_meta_bool = [&](const std::string& key, bool& out) -> bool {
      auto it = g.metadata().find(key);
      if (it == g.metadata().end()) return false;
      if (it->second.kind == GgufValue::BOOL) { out = it->second.b; return true; }
      if (it->second.kind == GgufValue::UINT) { out = (it->second.u64 != 0); return true; }
      if (it->second.kind == GgufValue::INT)  { out = (it->second.i64 != 0); return true; }
      return false;
    };

    if (!impl_->tok.load_from_gguf(g, err)) return false;

    c.n_layers = arch_u32("block_count", 0);
    c.hidden_size = arch_u32("embedding_length", 0);
    c.inter_size = arch_u32("feed_forward_length", 0);
    c.n_heads = arch_u32("attention.head_count", 0);
    c.n_kv_heads = arch_u32("attention.head_count_kv", c.n_heads);
    c.head_dim = arch_u32("attention.key_length", (c.n_heads > 0 ? c.hidden_size / c.n_heads : 0));
    c.rope_dim = arch_u32("rope.dimension_count", c.head_dim);
    c.context_length = arch_u32("context_length", 4096);

    // Hardware-aware max_seq_len: 0 = auto (32768 >= 24GiB, 16384 >= 16GiB, 8192 < 16GiB)
    uint32_t target_seq = opts.max_seq_len;
    if (target_seq == 0u) {
      const uint64_t ram_bytes = static_cast<uint64_t>([[NSProcessInfo processInfo] physicalMemory]);
      const uint64_t gib = 1024ULL * 1024ULL * 1024ULL;
      if (ram_bytes >= 24ULL * gib) {
        target_seq = 32768u;
      } else if (ram_bytes >= 16ULL * gib) {
        target_seq = 16384u;
      } else {
        target_seq = 8192u;
      }
      if (const char* env_seq = std::getenv("MAKO_MAX_SEQ_LEN")) {
        char* endp = nullptr;
        unsigned long long v = std::strtoull(env_seq, &endp, 10);
        if (endp && endp != env_seq && v > 0ULL) {
          target_seq = static_cast<uint32_t>(std::min<unsigned long long>(v, 1048576ULL));
        }
      }
    }
    c.max_seq_len = std::max<uint32_t>(1u, std::min(target_seq, c.context_length));

    c.rope_freq_base = arch_f32("rope.freq_base", (c.arch == "llama" ? 500000.0f : 1000000.0f));
    c.rms_norm_eps = arch_f32("attention.layer_norm_rms_epsilon", 1e-6f);
    c.neox_rope = (c.arch == "qwen2" || c.arch == "qwen3" ||
                   c.arch == "qwen3moe" || c.arch == "qwen2moe");

    // MoE metadata (some qwen2moe GGUFs omit expert_feed_forward_length and set feed_forward_length to shared expert dim)
    c.expert_count = arch_u32("expert_count", 0);
    c.expert_used_count = arch_u32("expert_used_count", 0);
    c.expert_inter_size = arch_u32("expert_feed_forward_length", 0);
    if (c.expert_count > 0u && c.expert_inter_size == 0u) {
      for (uint32_t l = 0; l < c.n_layers; ++l) {
        const GgufTensorInfo* gt = g.find_tensor("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
        if (gt && gt->n_dims == 3) {
          c.expert_inter_size = static_cast<uint32_t>(gt->dims[1]);
          break;
        }
      }
      if (c.expert_inter_size == 0u) {
        c.expert_inter_size = c.inter_size;
      }
    }
    c.shared_inter_size = arch_u32("expert_shared_feed_forward_length", 0);
    c.norm_top_k_prob = (c.arch == "qwen3moe");
    if (!read_meta_bool(c.arch + ".norm_top_k_prob", c.norm_top_k_prob)) {
      if (!read_meta_bool(c.arch + ".expert_weights_norm", c.norm_top_k_prob)) {
        if (!read_meta_bool("norm_top_k_prob", c.norm_top_k_prob)) {
          read_meta_bool("expert_weights_norm", c.norm_top_k_prob);
        }
      }
    }

    const GgufTensorInfo* emb_t = g.find_tensor("token_embd.weight");
    if (!emb_t) { err = "Missing token_embd.weight"; return false; }
    c.vocab_size = static_cast<uint32_t>(emb_t->dims[1]);

    const bool has_moe_cfg = (c.expert_count > 0u && c.expert_inter_size > 0u);
    if (c.n_layers == 0 || c.hidden_size == 0 || (c.inter_size == 0 && !has_moe_cfg) ||
        c.n_heads == 0 || c.n_kv_heads == 0 || (c.n_heads % c.n_kv_heads) != 0) {
      err = "Invalid Transformer dimensions in GGUF metadata";
      return false;
    }
    if (c.expert_count > 0u) {
      if (c.expert_count > 256u || c.expert_used_count == 0u ||
          c.expert_used_count > 16u || c.expert_used_count > c.expert_count ||
          c.expert_inter_size == 0u) {
        err = "Invalid MoE configuration in GGUF metadata (expert_count=" + std::to_string(c.expert_count) +
              ", expert_used_count=" + std::to_string(c.expert_used_count) +
              ", expert_inter_size=" + std::to_string(c.expert_inter_size) + ")";
        return false;
      }
    }
    if (c.head_dim != 64u && c.head_dim != 128u && c.head_dim != 256u) {
      err = "Unsupported head_dim=" + std::to_string(c.head_dim) + " (supported: 64, 128, 256)";
      return false;
    }

    if (opts.stage_cb) opts.stage_cb("gguf_meta", 0u, 0u);
    impl_->flash_moe_active = false;
    impl_->expert_cache.shutdown();
    impl_->expert_layout = {};
    impl_->mb_cap = 0u;

    uint64_t kv_layer_bytes = uint64_t(c.n_kv_heads) * c.max_seq_len * c.head_dim * sizeof(f16);
    const uint64_t kv_total_bytes = uint64_t(c.n_layers) * 2u * kv_layer_bytes;

    // Decide whether to activate Dynamic Flash-MoE expert paging for qwen3moe / qwen2moe
    bool use_flash_moe = false;
    uint64_t flash_moe_pool_bytes = 0u;
    if ((c.arch == "qwen3moe" || c.arch == "qwen2moe") && c.expert_count > 0u) {
      ExpertMemoryMode mem_mode =
          opts.memory_mode.empty() ? ExpertMemoryMode::AUTO : parse_expert_memory_mode(opts.memory_mode);
      if (mem_mode != ExpertMemoryMode::FULL) {
        std::string layout_err;
        if (inspect_general_moe_expert_layout(g, impl_->expert_layout, layout_err)) {
          flash_moe_pool_bytes = compute_autopilot_expert_budget(
              impl_->expert_layout, kv_total_bytes, mem_mode, opts.memory_budget_bytes, use_flash_moe);
          if (mem_mode == ExpertMemoryMode::BUDGET) {
            use_flash_moe = true;
          }
        } else if (mem_mode == ExpertMemoryMode::BUDGET) {
          err = "Dynamic Flash-MoE requested but layout inspection failed: " + layout_err;
          return false;
        }
      }
    }

    FlashKvConfig kv = opts.kv_config;
    using Quest = QuestTieredKvManager;
    if (Quest::should_activate(kv, c.max_seq_len, use_flash_moe, opts.memory_budget_bytes)) {
      impl_->quest = std::make_unique<Quest>();
    }
    if (!impl_->init_metal(opts, err)) return false;
    if (impl_->quest) {
      if (!impl_->quest->init(kv, c.n_layers, c.n_heads, c.n_kv_heads, c.head_dim,
                              c.max_seq_len, (__bridge void*)impl_->device, err)) return false;
      kv_layer_bytes = uint64_t(c.n_kv_heads) * Quest::kPhysTokens * c.head_dim * sizeof(f16);
      impl_->quest_counts.resize(c.n_layers);
      impl_->b_quest_phys_pos = [impl_->device
          newBufferWithLength:c.n_layers * impl_->pos_stride() options:MTLResourceStorageModeShared];
      impl_->b_quest_q_snap = [impl_->device
          newBufferWithLength:c.n_layers * impl_->query_stride() options:MTLResourceStorageModeShared];
      if (!impl_->b_quest_phys_pos || !impl_->b_quest_q_snap) {
        err = "OOM allocating Quest position and query buffers";
        return false;
      }
      impl_->residency_allocs.push_back(impl_->b_quest_phys_pos);
      impl_->residency_allocs.push_back(impl_->b_quest_q_snap);
      if (use_flash_moe) {
        bool enabled = true;
        const auto mode = opts.memory_mode.empty() ? ExpertMemoryMode::AUTO
                                                  : parse_expert_memory_mode(opts.memory_mode);
        const uint64_t reserved = c.n_layers * (2 * kv_layer_bytes + impl_->pos_stride() + impl_->query_stride());
        const auto budget = compute_autopilot_expert_budget(impl_->expert_layout, reserved, mode,
                                                           opts.memory_budget_bytes, enabled);
        if (enabled || mode == ExpertMemoryMode::BUDGET) flash_moe_pool_bytes = budget;
      }
      impl_->stats.flash_kv = flash_kv_stats();
    }

    const bool is_ext = is_external_volume_path(blobs[0]);
    impl_->stats.external_volume = is_ext;
    if (opts.prewarm_cold_weights && g.file_size() > g.data_offset()) {
      if (opts.stage_cb) opts.stage_cb("prewarm", 0u, c.n_layers);
      UbcPrewarmStats pw{};
      std::vector<std::pair<uint64_t, uint64_t>> ranges;
      if (use_flash_moe && !impl_->expert_layout.non_dynamic_warm_ranges.empty()) {
        ranges = impl_->expert_layout.non_dynamic_warm_ranges;
      } else {
        ranges = {{g.data_offset(), g.file_size() - g.data_offset()}};
      }
      if (!prewarm_file_ranges_to_ubc(
              blobs[0], g.mapped_base(), g.file_size(), ranges, opts.prewarm_threads,
              opts.cancel_flag,
              [&](uint64_t done, uint64_t total, uint64_t bps) {
                if (opts.progress_cb) opts.progress_cb(done, total, bps, is_ext);
              },
              pw)) {
        err = "model load cancelled";
        return false;
      }
      impl_->stats.prewarm_ms = pw.elapsed_ms;
      impl_->stats.prewarm_target_bytes = pw.target_bytes;
      impl_->stats.prewarm_read_bytes = pw.read_bytes;
      impl_->stats.prewarm_read_bps = pw.read_bps;
    }

    if (opts.cancel_flag && opts.cancel_flag->load(std::memory_order_acquire)) {
      err = "model load cancelled";
      return false;
    }

    if (use_flash_moe) {
      if (!impl_->expert_cache.init((__bridge void*)impl_->device, blobs[0], impl_->expert_layout,
                                    flash_moe_pool_bytes, nullptr, err)) {
        return false;
      }
      impl_->flash_moe_active = true;
    }

    // Load global weights
    if (opts.stage_cb) opts.stage_cb("metal_bind", 0u, c.n_layers);
    if (!impl_->load_weight("token_embd.weight", false, impl_->tok_embd, err)) return false;
    if (!impl_->load_vec_f32("output_norm.weight", true, impl_->out_norm, err)) return false;
    if (g.find_tensor("output.weight")) {
      c.tie_word_embeddings = false;
      if (!impl_->load_weight("output.weight", opts.repack_q4k, impl_->lm_head, err)) return false;
    } else {
      c.tie_word_embeddings = true;
      // Repack tied lm_head if Q4_K so LM head also runs at 230 GB/s!
      if (!impl_->load_weight("token_embd.weight", opts.repack_q4k, impl_->lm_head, err)) return false;
    }

    auto ggml_to_wfmt = [](GgmlType t) -> WeightFormat {
      switch (t) {
        case GgmlType::Q4_K: return WeightFormat::Q4_K;
        case GgmlType::Q5_K: return WeightFormat::Q5_K;
        case GgmlType::Q6_K: return WeightFormat::Q6_K;
        case GgmlType::Q8_0: return WeightFormat::Q8_0;
        case GgmlType::Q4_0: return WeightFormat::Q4_0;
        case GgmlType::Q5_0: return WeightFormat::Q5_0;
        case GgmlType::F16:  return WeightFormat::F16;
        case GgmlType::BF16: return WeightFormat::BF16;
        case GgmlType::F32:  return WeightFormat::F32;
        default:             return WeightFormat::NONE;
      }
    };

    // Load all layers + allocate FP16 KV caches
    impl_->layers.clear();
    impl_->layers.resize(c.n_layers);
    uint32_t max_ffn_inter = c.inter_size;
    bool has_any_moe = false;
    bool has_any_sh_gate = false;

    for (uint32_t l = 0; l < c.n_layers; ++l) {
      if (opts.cancel_flag && opts.cancel_flag->load(std::memory_order_acquire)) {
        err = "model load cancelled";
        return false;
      }
      std::string pfx = "blk." + std::to_string(l) + ".";
      auto& lw = impl_->layers[l];
      if (!impl_->load_vec_f32(pfx + "attn_norm.weight", true, lw.attn_norm, err)) return false;
      if (!impl_->load_weight(pfx + "attn_q.weight", opts.repack_q4k, lw.wq, err)) return false;
      if (!impl_->load_weight(pfx + "attn_k.weight", opts.repack_q4k, lw.wk, err)) return false;
      if (!impl_->load_weight(pfx + "attn_v.weight", opts.repack_q4k, lw.wv, err)) return false;
      if (!impl_->load_weight(pfx + "attn_output.weight", opts.repack_q4k, lw.wo, err)) return false;
      if (!impl_->load_vec_f32(pfx + "attn_q.bias", false, lw.bq, err)) return false;
      if (!impl_->load_vec_f32(pfx + "attn_k.bias", false, lw.bk, err)) return false;
      if (!impl_->load_vec_f32(pfx + "attn_v.bias", false, lw.bv, err)) return false;
      if (!impl_->load_vec_f32(pfx + "attn_q_norm.weight", false, lw.q_norm, err)) return false;
      if (!impl_->load_vec_f32(pfx + "attn_k_norm.weight", false, lw.k_norm, err)) return false;
      if (lw.q_norm.buf && lw.k_norm.buf) c.has_qk_norm = true;

      if (!impl_->load_vec_f32(pfx + "ffn_norm.weight", true, lw.ffn_norm, err)) return false;

      const bool layer_is_moe = (g.find_tensor(pfx + "ffn_gate_inp.weight") != nullptr &&
                                 g.find_tensor(pfx + "ffn_gate_exps.weight") != nullptr);
      if (layer_is_moe) {
        if (c.expert_count == 0u || c.expert_used_count == 0u) {
          err = "MoE tensors found at " + pfx + " but expert_count/expert_used_count missing in GGUF metadata";
          return false;
        }
        lw.is_moe = true;
        has_any_moe = true;
        if (!impl_->load_router_f32(pfx + "ffn_gate_inp.weight", c.hidden_size, c.expert_count,
                                    lw.moe_router, err)) return false;
        if (impl_->flash_moe_active) {
          const auto& el = impl_->expert_layout.layers[l];
          lw.moe_bucket_id = el.bucket_id;
          lw.w_gate_exps.fmt = ggml_to_wfmt(el.gu_type);
          lw.w_gate_exps.K = c.hidden_size;
          lw.w_gate_exps.N = c.expert_inter_size;
          lw.w_gate_exps.n_experts = el.n_experts;
          lw.w_gate_exps.expert_stride_bytes = el.gate_exp_bytes;
          lw.w_up_exps.fmt = ggml_to_wfmt(el.up_type);
          lw.w_up_exps.K = c.hidden_size;
          lw.w_up_exps.N = c.expert_inter_size;
          lw.w_up_exps.n_experts = el.n_experts;
          lw.w_up_exps.expert_stride_bytes = el.up_exp_bytes;
          lw.w_down_exps.fmt = ggml_to_wfmt(el.down_type);
          lw.w_down_exps.K = c.expert_inter_size;
          lw.w_down_exps.N = c.hidden_size;
          lw.w_down_exps.n_experts = el.n_experts;
          lw.w_down_exps.expert_stride_bytes = el.down_exp_bytes;
        } else {
          if (!impl_->load_expert_weight_3d(pfx + "ffn_gate_exps.weight", c.hidden_size, c.expert_inter_size,
                                            c.expert_count, lw.w_gate_exps, err)) return false;
          if (c.expert_inter_size == 0u) c.expert_inter_size = lw.w_gate_exps.N;
          if (!impl_->load_expert_weight_3d(pfx + "ffn_up_exps.weight", c.hidden_size, c.expert_inter_size,
                                            c.expert_count, lw.w_up_exps, err)) return false;
          if (!impl_->load_expert_weight_3d(pfx + "ffn_down_exps.weight", c.expert_inter_size, c.hidden_size,
                                            c.expert_count, lw.w_down_exps, err)) return false;
        }

        if (g.find_tensor(pfx + "ffn_gate_shexp.weight") != nullptr) {
          lw.has_shared_expert = true;
          if (!impl_->load_weight(pfx + "ffn_gate_shexp.weight", opts.repack_q4k, lw.w_gate_shexp, err)) return false;
          if (!impl_->load_weight(pfx + "ffn_up_shexp.weight", opts.repack_q4k, lw.w_up_shexp, err)) return false;
          if (!impl_->load_weight(pfx + "ffn_down_shexp.weight", opts.repack_q4k, lw.w_down_shexp, err)) return false;
          if (c.shared_inter_size == 0u) c.shared_inter_size = lw.w_gate_shexp.N;
          max_ffn_inter = std::max(max_ffn_inter, lw.w_gate_shexp.N);
          if (!impl_->load_vec_f32(pfx + "ffn_gate_inp_shexp.weight", false, lw.sh_gate_w, err)) return false;
          if (lw.sh_gate_w.buf) {
            if (lw.sh_gate_w.len != c.hidden_size) {
              err = "Unexpected length for " + pfx + "ffn_gate_inp_shexp.weight";
              return false;
            }
            has_any_sh_gate = true;
          }
        }
      } else {
        lw.is_moe = false;
        if (!impl_->load_weight(pfx + "ffn_gate.weight", opts.repack_q4k, lw.w_gate, err)) return false;
        if (!impl_->load_weight(pfx + "ffn_up.weight", opts.repack_q4k, lw.w_up, err)) return false;
        if (!impl_->load_weight(pfx + "ffn_down.weight", opts.repack_q4k, lw.w_down, err)) return false;
        max_ffn_inter = std::max(max_ffn_inter, lw.w_gate.N);
        if (c.inter_size == 0u) c.inter_size = lw.w_gate.N;
      }

      lw.k_cache = [impl_->device newBufferWithLength:static_cast<NSUInteger>(kv_layer_bytes) options:MTLResourceStorageModeShared];
      lw.v_cache = [impl_->device newBufferWithLength:static_cast<NSUInteger>(kv_layer_bytes) options:MTLResourceStorageModeShared];
      if (!lw.k_cache || !lw.v_cache) { err = "OOM allocating KV cache"; return false; }
      impl_->residency_allocs.push_back(lw.k_cache);
      impl_->residency_allocs.push_back(lw.v_cache);
      impl_->stats.kv_cache_bytes += kv_layer_bytes * 2u;
      if (opts.stage_cb) opts.stage_cb("metal_bind", l + 1u, c.n_layers);
    }

    impl_->max_ffn_inter_dim = max_ffn_inter;
    impl_->has_any_moe = has_any_moe;
    impl_->has_any_sh_gate = has_any_sh_gate;

    // Allocate activation scratch buffers
    auto alloc_buf = [&](size_t bytes) -> id<MTLBuffer> {
      id<MTLBuffer> b = [impl_->device newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
      if (b) impl_->residency_allocs.push_back(b);
      return b;
    };
    const uint32_t q_dim = c.n_heads * c.head_dim;
    const uint32_t kv_dim = c.n_kv_heads * c.head_dim;
    impl_->b_hidden      = alloc_buf(c.hidden_size * sizeof(f16));
    impl_->b_norm        = alloc_buf(c.hidden_size * sizeof(f16));
    impl_->b_q           = alloc_buf(q_dim * sizeof(f16));
    impl_->b_k           = alloc_buf(kv_dim * sizeof(f16));
    impl_->b_v           = alloc_buf(kv_dim * sizeof(f16));
    impl_->b_attn_out    = alloc_buf(q_dim * sizeof(f16));
    impl_->b_partial_o   = alloc_buf(uint64_t(c.n_heads) * 32u * c.head_dim * sizeof(float));
    impl_->b_partial_ml  = alloc_buf(uint64_t(c.n_heads) * 32u * 2u * sizeof(float));
    impl_->b_ffn_a       = alloc_buf(uint64_t(max_ffn_inter) * sizeof(f16));
    impl_->b_ffn_b       = alloc_buf(uint64_t(max_ffn_inter) * sizeof(f16));
    if (has_any_moe) {
      impl_->b_moe_ids     = alloc_buf(uint64_t(c.expert_used_count) * sizeof(uint32_t));
      impl_->b_moe_weights = alloc_buf(uint64_t(c.expert_used_count) * sizeof(float));
      impl_->b_moe_act     = alloc_buf(uint64_t(c.expert_used_count) * c.expert_inter_size * sizeof(float));
    }
    if (has_any_sh_gate) {
      impl_->b_sh_out      = alloc_buf(c.hidden_size * sizeof(f16));
    }
    impl_->b_logits      = alloc_buf(c.vocab_size * sizeof(f16));
    impl_->b_argmax_v    = alloc_buf(64u * sizeof(float));
    impl_->b_argmax_i    = alloc_buf(64u * sizeof(uint32_t));
    impl_->b_argmax_out  = alloc_buf(sizeof(uint32_t));
    impl_->b_dummy       = alloc_buf(16u);
    std::memset(impl_->b_dummy.contents, 0, 16u);
    impl_->b_trap        = alloc_buf(sizeof(ExpertTrapState));
    std::memset(impl_->b_trap.contents, 0, sizeof(ExpertTrapState));

    // Attach explicit MTLResidencySet to queue so Metal skips per-dispatch residency checks!
    if (@available(macOS 15.0, *)) {
      MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
      rsd.initialCapacity = impl_->residency_allocs.size();
      impl_->res_set = [impl_->device newResidencySetWithDescriptor:rsd error:nil];
      if (impl_->res_set) {
        [impl_->res_set addAllocations:impl_->residency_allocs.data() count:impl_->residency_allocs.size()];
        [impl_->res_set commit];
        [impl_->res_set requestResidency];
        [impl_->queue addResidencySet:impl_->res_set];
      }
    }

    auto t_end = std::chrono::steady_clock::now();
    impl_->stats.load_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return true;
  }
}

FlashKvStats NativeLlmEngine::flash_kv_stats() const {
  if (!impl_ || !impl_->quest) return {};
  const auto& c = impl_->cfg;
  return impl_->quest->stats(uint64_t(c.n_layers) * 2 * c.n_kv_heads * c.max_seq_len *
                             c.head_dim * sizeof(f16));
}

void NativeLlmEngine::reset_kv_cache() {
  if (impl_->quest) impl_->reset_quest();
  impl_->cached_tokens.clear();
  impl_->prefix_slots.clear();
  impl_->prefix_cache_used_bytes = 0;
  for (auto& lw : impl_->layers) {
    if (lw.k_cache) std::memset(lw.k_cache.contents, 0, lw.k_cache.length);
    if (lw.v_cache) std::memset(lw.v_cache.contents, 0, lw.v_cache.length);
  }
}

const LlmConfig& NativeLlmEngine::config() const { return impl_->cfg; }
const Tokenizer& NativeLlmEngine::tokenizer() const { return impl_->tok; }
const LlmStats& NativeLlmEngine::stats() const { return impl_->stats; }

bool NativeLlmEngine::forward_logits(uint32_t token_id, uint32_t pos, std::vector<float>& out_logits, std::string& err) {
  @autoreleasepool {
    if (token_id >= impl_->cfg.vocab_size || pos >= impl_->cfg.max_seq_len) {
      err = "token_id or pos out of range";
      return false;
    }
    if (!impl_->run_token_step(token_id, pos, true, true, false, err)) {
      return false;
    }
    out_logits.resize(impl_->cfg.vocab_size);
    const f16* lg = static_cast<const f16*>(impl_->b_logits.contents);
    for (uint32_t i = 0; i < impl_->cfg.vocab_size; ++i) out_logits[i] = static_cast<float>(lg[i]);
    return true;
  }
}

static int32_t sample_logits_f16(const f16* logits, uint32_t vocab,
                                 const LlmGenerateParams& params,
                                 const std::vector<int32_t>& recent_tokens,
                                 std::vector<float>& work,
                                 std::vector<std::pair<float, uint32_t>>& cand,
                                 std::mt19937& rng) {
  work.resize(vocab);
  for (uint32_t i = 0; i < vocab; ++i) work[i] = static_cast<float>(logits[i]);

  if (params.repeat_penalty != 1.0f && params.repeat_last_n > 0u && !recent_tokens.empty()) {
    const size_t n_rec = recent_tokens.size();
    const size_t start = (n_rec > params.repeat_last_n) ? (n_rec - params.repeat_last_n) : 0u;
    std::vector<int32_t> uniq(recent_tokens.begin() + static_cast<ptrdiff_t>(start), recent_tokens.end());
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    for (int32_t id : uniq) {
      if (id >= 0 && static_cast<uint32_t>(id) < vocab) {
        float& v = work[static_cast<uint32_t>(id)];
        v = (v > 0.0f) ? (v / params.repeat_penalty) : (v * params.repeat_penalty);
      }
    }
  }

  if (params.temperature <= 1e-5f) {
    uint32_t best = 0u;
    float best_v = work[0];
    for (uint32_t i = 1u; i < vocab; ++i) {
      if (work[i] > best_v) { best_v = work[i]; best = i; }
    }
    return static_cast<int32_t>(best);
  }

  cand.clear();
  cand.reserve(vocab);
  for (uint32_t i = 0; i < vocab; ++i) cand.emplace_back(work[i], i);

  auto cmp_desc = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
    return a.first > b.first;
  };
  uint32_t k = (params.top_k > 0u) ? std::min<uint32_t>(vocab, params.top_k) : vocab;
  if (k < vocab) {
    std::nth_element(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(k), cand.end(), cmp_desc);
    cand.resize(k);
  }
  std::sort(cand.begin(), cand.end(), cmp_desc);

  const float max_v = cand[0].first;
  float sum = 0.0f;
  for (auto& c : cand) {
    c.first = std::exp((c.first - max_v) / params.temperature);
    sum += c.first;
  }
  const float inv_sum = 1.0f / std::max(sum, 1e-12f);
  for (auto& c : cand) c.first *= inv_sum;

  float cum = 0.0f;
  size_t cut = cand.size();
  const float top_p = (params.top_p > 0.0f && params.top_p < 1.0f) ? params.top_p : 1.0f;
  for (size_t i = 0; i < cand.size(); ++i) {
    cum += cand[i].first;
    if (cum >= top_p) { cut = i + 1; break; }
  }
  cand.resize(cut);
  std::uniform_real_distribution<float> dist(0.0f, cum);
  const float r = dist(rng);
  float acc = 0.0f;
  for (const auto& c : cand) {
    acc += c.first;
    if (r <= acc) return static_cast<int32_t>(c.second);
  }
  return static_cast<int32_t>(cand.back().second);
}

bool NativeLlmEngine::generate(const std::vector<int32_t>& prompt_ids,
                               const LlmGenerateParams& params,
                               std::function<bool(int32_t, const std::string&)> on_token,
                               LlmStats& out_stats,
                               std::string& err) {
  @autoreleasepool {
    if (prompt_ids.empty()) { err = "Empty prompt_ids"; return false; }
    if (prompt_ids.size() >= impl_->cfg.max_seq_len) {
      err = "Prompt length exceeds max_seq_len (" + std::to_string(impl_->cfg.max_seq_len) + ")";
      return false;
    }

    auto is_cancelled = [&]() -> bool {
      return params.cancel_flag && params.cancel_flag->load(std::memory_order_relaxed);
    };

    out_stats = impl_->stats;
    out_stats.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
    out_stats.cached_prefix_tokens = 0;
    out_stats.generated_tokens = 0;
    out_stats.cancelled = false;
    out_stats.prefill_ms = 0.0;
    out_stats.decode_ms = 0.0;
    out_stats.ttft_ms = 0.0;

    if (is_cancelled()) {
      out_stats.cancelled = true;
      return true;
    }

    const bool fast_gpu_greedy = (params.temperature <= 1e-5f && params.repeat_penalty == 1.0f);
    std::mt19937 rng(params.seed);
    std::vector<float> sample_work;
    std::vector<std::pair<float, uint32_t>> sample_cand;
    std::vector<int32_t> recent_tokens;
    if (params.repeat_penalty != 1.0f && params.repeat_last_n > 0u) {
      size_t start_rec = (prompt_ids.size() > params.repeat_last_n)
                             ? (prompt_ids.size() - params.repeat_last_n)
                             : 0u;
      recent_tokens.assign(prompt_ids.begin() + static_cast<ptrdiff_t>(start_rec), prompt_ids.end());
    }

    // ---- 1. Prefill Phase with 4-Slot Longest-Prefix-Match LRU KV Cache ----
    // Always recompute at least the final prompt token so b_logits / b_argmax_out are freshly populated.
    const uint32_t max_reuse = (prompt_ids.size() > 1) ? static_cast<uint32_t>(prompt_ids.size() - 1) : 0u;
    uint32_t live_common = common_prefix_len(impl_->cached_tokens, prompt_ids, max_reuse);
    // A shortened logical prefix may already have lost its hot ring to newer writes.
    // Restore from a canonical slot or replay it instead of truncating the mapping.
    if (impl_->quest && live_common != impl_->quest_len) live_common = 0;

    uint64_t best_slot_id = 0u;
    uint32_t best_slot_common = 0u;
    uint64_t best_slot_tick = 0u;
    for (const auto& s : impl_->prefix_slots) {
      const uint32_t c = common_prefix_len(s.tokens, prompt_ids, max_reuse);
      if (c > best_slot_common || (c == best_slot_common && c > 0u && s.lru_tick > best_slot_tick)) {
        best_slot_common = c;
        best_slot_id = s.id;
        best_slot_tick = s.lru_tick;
      }
    }

    uint32_t common = live_common;
    if (best_slot_common > live_common && best_slot_id != 0u &&
        impl_->restore_slot_prefix(best_slot_id, best_slot_common)) {
      impl_->cached_tokens.assign(prompt_ids.begin(),
                                  prompt_ids.begin() + static_cast<ptrdiff_t>(best_slot_common));
      common = best_slot_common;
    } else {
      if (impl_->quest && impl_->quest_len != live_common) live_common = 0;
      impl_->cached_tokens.resize(live_common);
      common = live_common;
    }
    out_stats.cached_prefix_tokens = common;

    auto t_prefill0 = std::chrono::steady_clock::now();
    const uint32_t n_prompt = static_cast<uint32_t>(prompt_ids.size());
    if (params.prefill_cb) {
      params.prefill_cb(common, n_prompt, common);
    }
    const uint32_t prefill_batch = read_prefill_batch_env();
    if (prefill_batch == 1u) {
      // Exact legacy single-token GEMV prefill path (ablation baseline!)
      const uint32_t chunk_sz = params.cancel_flag ? 8u : 32u;
      for (uint32_t start = common; start < n_prompt; start += chunk_sz) {
        if (is_cancelled()) {
          out_stats.cancelled = true;
          auto t_now = std::chrono::steady_clock::now();
          out_stats.prefill_ms = std::chrono::duration<double, std::milli>(t_now - t_prefill0).count();
          out_stats.ttft_ms = out_stats.prefill_ms;
          return true;
        }
        uint32_t end = std::min(start + chunk_sz, n_prompt);
        if (!impl_->flash_moe_active && !impl_->quest) {
          id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setBuffer:impl_->b_trap offset:0 atIndex:30];
          for (uint32_t p = start; p < end; ++p) {
            bool is_last = (p + 1u == n_prompt);
            impl_->encode_token_step(enc, static_cast<uint32_t>(prompt_ids[p]), p, is_last,
                                     is_last && fast_gpu_greedy);
          }
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          if ([cb status] == MTLCommandBufferStatusError) {
            err = "Metal prefill execution error";
            return false;
          }
        } else {
          for (uint32_t p = start; p < end; ++p) {
            bool is_last = (p + 1u == n_prompt);
            if (!impl_->run_token_step(static_cast<uint32_t>(prompt_ids[p]), p, is_last, is_last,
                                       is_last && fast_gpu_greedy, err, n_prompt)) {
              return false;
            }
          }
        }
        impl_->cached_tokens.insert(impl_->cached_tokens.end(),
                                    prompt_ids.begin() + static_cast<ptrdiff_t>(start),
                                    prompt_ids.begin() + static_cast<ptrdiff_t>(end));
        if (params.prefill_cb) {
          params.prefill_cb(end, n_prompt, common);
        }
      }
    } else {
      // Batched MMA32 prefill in chunks of B = min(remaining, prefill_batch)
      const uint32_t chunk_sz = params.cancel_flag ? std::min<uint32_t>(prefill_batch, 32u) : prefill_batch;
      for (uint32_t start = common; start < n_prompt; start += chunk_sz) {
        if (is_cancelled()) {
          out_stats.cancelled = true;
          auto t_now = std::chrono::steady_clock::now();
          out_stats.prefill_ms = std::chrono::duration<double, std::milli>(t_now - t_prefill0).count();
          out_stats.ttft_ms = out_stats.prefill_ms;
          return true;
        }
        const uint32_t end = std::min(start + chunk_sz, n_prompt);
        const uint32_t B = end - start;
        const bool is_last_chunk = (end == n_prompt);
        if (!impl_->run_prefill_batch(prompt_ids.data() + start, B, start,
                                      is_last_chunk, is_last_chunk, is_last_chunk && fast_gpu_greedy, err, n_prompt)) {
          return false;
        }
        impl_->cached_tokens.insert(impl_->cached_tokens.end(),
                                    prompt_ids.begin() + static_cast<ptrdiff_t>(start),
                                    prompt_ids.begin() + static_cast<ptrdiff_t>(end));
        if (params.prefill_cb) {
          params.prefill_cb(end, n_prompt, common);
        }
      }
    }
    auto t_prefill1 = std::chrono::steady_clock::now();
    out_stats.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
    out_stats.ttft_ms = out_stats.prefill_ms;

    // Preserve canonical prompt-boundary KV snapshot so multi-turn alternating sessions upgrade their slot in place.
    if (impl_->cached_tokens.size() == n_prompt) {
      impl_->snapshot_live_to_slot(0u);
    }

    if (is_cancelled()) {
      out_stats.cancelled = true;
      return true;
    }

    // Sample first token
    int32_t next_tok = fast_gpu_greedy
                           ? static_cast<int32_t>(*static_cast<const uint32_t*>(impl_->b_argmax_out.contents))
                           : sample_logits_f16(static_cast<const f16*>(impl_->b_logits.contents),
                                               impl_->cfg.vocab_size, params, recent_tokens,
                                               sample_work, sample_cand, rng);

    // ---- 2. Decode Phase (1 single command buffer per token, zero CPU sync across all L layers!) ----
    auto t_dec0 = std::chrono::steady_clock::now();
    uint32_t pos = n_prompt;
    for (uint32_t step = 0; step < params.max_tokens; ++step) {
      if (is_cancelled()) {
        out_stats.cancelled = true;
        break;
      }
      if (impl_->tok.is_eos(next_tok)) break;
      out_stats.generated_tokens++;
      if (params.repeat_penalty != 1.0f && params.repeat_last_n > 0u) {
        recent_tokens.push_back(next_tok);
      }
      std::string piece = impl_->tok.decode_token(next_tok, true);
      if (on_token && !on_token(next_tok, piece)) break;

      if (step + 1u >= params.max_tokens || pos >= impl_->cfg.max_seq_len) break;
      if (is_cancelled()) {
        out_stats.cancelled = true;
        break;
      }

      if (!impl_->run_token_step(static_cast<uint32_t>(next_tok), pos, true, true, fast_gpu_greedy, err)) {
        return false;
      }
      impl_->cached_tokens.push_back(next_tok);
      pos++;
      next_tok = fast_gpu_greedy
                     ? static_cast<int32_t>(*static_cast<const uint32_t*>(impl_->b_argmax_out.contents))
                     : sample_logits_f16(static_cast<const f16*>(impl_->b_logits.contents),
                                         impl_->cfg.vocab_size, params, recent_tokens,
                                         sample_work, sample_cand, rng);
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    if (impl_->quest) out_stats.flash_kv = flash_kv_stats();
    out_stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    return true;
  }
}

ExpertCacheStats NativeLlmEngine::expert_cache_stats() const {
  return (impl_ && impl_->flash_moe_active) ? impl_->expert_cache.stats() : ExpertCacheStats{};
}

uint32_t NativeLlmEngine::trim_expert_cache(double target_fraction) {
  if (!impl_ || !impl_->flash_moe_active) return 0u;
  uint32_t before_slots = 0u;
  for (uint32_t b = 0u; b < impl_->expert_layout.buckets.size(); ++b) {
    before_slots += impl_->expert_cache.bucket_capacity_slots(b);
  }
  (void)impl_->expert_cache.trim_under_pressure(target_fraction);
  uint32_t after_slots = 0u;
  for (uint32_t b = 0u; b < impl_->expert_layout.buckets.size(); ++b) {
    after_slots += impl_->expert_cache.bucket_capacity_slots(b);
  }
  return (before_slots > after_slots) ? (before_slots - after_slots) : 0u;
}

bool NativeLlmEngine::is_flash_moe_active() const {
  return impl_ && impl_->flash_moe_active;
}

bool NativeLlmEngine::embed(const std::string& text,
                            std::vector<float>* out_vec,
                            int32_t* out_prompt_tokens,
                            std::string* err,
                            bool normalize) {
  @autoreleasepool {
    auto fail_emb = [&](const std::string& msg) {
      if (err) *err = msg;
      return false;
    };
    if (!out_vec) return fail_emb("Null out_vec pointer");
    if (!impl_ || impl_->layers.empty()) return fail_emb("NativeLlmEngine is not loaded");

    auto tokens = impl_->tok.encode_for_embedding(text);
    if (tokens.empty()) return fail_emb("Input text produced 0 tokens");
    if (tokens.size() > impl_->cfg.max_seq_len) {
      tokens.resize(impl_->cfg.max_seq_len);
    }

    const uint32_t n_toks = static_cast<uint32_t>(tokens.size());
    const uint32_t batch_sz = read_prefill_batch_env();
    impl_->cached_tokens.clear();

    std::string run_err;
    for (uint32_t start = 0u; start < n_toks; start += batch_sz) {
      const uint32_t end = std::min(start + batch_sz, n_toks);
      const uint32_t B = end - start;
      const bool is_last = (end == n_toks);
      if (!impl_->run_prefill_batch(tokens.data() + start, B, start, is_last, false, false, run_err, n_toks)) {
        return fail_emb(run_err);
      }
      impl_->cached_tokens.insert(impl_->cached_tokens.end(),
                                  tokens.begin() + static_cast<ptrdiff_t>(start),
                                  tokens.begin() + static_cast<ptrdiff_t>(end));
    }

    const uint32_t H = impl_->cfg.hidden_size;
    out_vec->resize(H);
    const f16* src = static_cast<const f16*>(impl_->b_norm.contents);
    double ss = 0.0;
    for (uint32_t i = 0; i < H; ++i) {
      float v = static_cast<float>(src[i]);
      (*out_vec)[i] = v;
      ss += double(v) * double(v);
    }
    if (normalize) {
      const float inv = 1.0f / static_cast<float>(std::max(std::sqrt(ss), 1e-12));
      for (uint32_t i = 0; i < H; ++i) (*out_vec)[i] *= inv;
    }
    if (out_prompt_tokens) *out_prompt_tokens = static_cast<int32_t>(n_toks);
    return true;
  }
}

const uint8_t* NativeLlmEngine::mapped_base() const {
  return impl_ ? impl_->gguf.mapped_base() : nullptr;
}

uint64_t NativeLlmEngine::mapped_size() const {
  return impl_ ? impl_->gguf.file_size() : 0u;
}

}  // namespace mdock
