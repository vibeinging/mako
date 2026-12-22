#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <unordered_map>
#include <vector>

#include "md_dflash2.h"
#include "md_gguf.h"

namespace mdock {

namespace {

using f16 = _Float16;

struct half2_host {
  f16 x;
  f16 y;
};

constexpr uint32_t kMaxInjectChunk = 64u;
constexpr uint32_t kMaxTopKGroups  = 128u;
constexpr uint32_t kMaxBlockSize   = 16u;

struct Df2EmbedParams {
  uint32_t B;
  uint32_t hidden;
  float scale;
  uint32_t emb_fmt;
  uint32_t token_ids[16];
};

struct Df2NormParams {
  uint32_t B;
  uint32_t D;
  float eps;
  uint32_t _pad;
};

struct Df2FcNormParams {
  uint32_t B;
  uint32_t hidden;
  uint32_t n_target_layers;
  float eps;
};

struct Df2GemmParams {
  uint32_t N;
  uint32_t K;
  uint32_t B;
  uint32_t flags;
  float logit_scale;
  float softcap;
};

struct Df2ConvParams {
  uint32_t B;
  uint32_t H;
  uint32_t kernel_size;
  uint32_t group_size;
  uint32_t side;
  uint32_t add_residual;
};

struct Df2InjectKvParams {
  uint32_t count;
  uint32_t start_pos;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t rope_dim;
  uint32_t cache_cap;
  uint32_t cache_mask;
  float freq_base;
  float eps;
  uint32_t has_k_norm;
};

struct Df2BlockQkvParams {
  uint32_t B;
  uint32_t anchor_pos;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t rope_dim;
  float freq_base;
  float eps;
  uint32_t has_q_norm;
  uint32_t has_k_norm;
};

struct Df2AttnParams {
  uint32_t B;
  uint32_t anchor_pos;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t sliding_window;
  uint32_t causal;
  uint32_t cache_cap;
  uint32_t cache_mask;
  float scale;
};

struct Df2TopKParams {
  uint32_t vocab_size;
  uint32_t num_groups;
  uint32_t top_k;
  uint32_t n_rows;
};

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

uint32_t next_pow2_u32(uint32_t v) {
  if (v <= 1u) return 1u;
  uint32_t p = 1u;
  while (p < v && p < (1u << 30)) p <<= 1u;
  return p;
}

inline void get_scale_min_k4_host(uint32_t j, const uint8_t* q, float& sc, float& m) {
  if (j < 4u) {
    sc = float(q[j] & 63u);
    m  = float(q[j + 4u] & 63u);
  } else {
    sc = float((q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4));
    m  = float((q[j + 4u] >> 4)   | ((q[j]      >> 6) << 4));
  }
}

inline float bf16_to_f32_host(uint16_t raw) {
  uint32_t u = uint32_t(raw) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

uint64_t row_byte_size(GgmlType type, uint32_t n_cols) {
  size_t bs = ggml_type_block_size(type);
  size_t bsz = ggml_type_byte_size(type);
  if (bs == 0 || bsz == 0) return 0;
  return (uint64_t(n_cols) / bs) * bsz;
}

bool dequant_row_cpu(const uint8_t* src, GgmlType type, uint32_t n_cols, float* dst) {
  switch (type) {
    case GgmlType::F32:
      std::memcpy(dst, src, size_t(n_cols) * sizeof(float));
      return true;
    case GgmlType::F16: {
      const f16* p = reinterpret_cast<const f16*>(src);
      for (uint32_t i = 0; i < n_cols; ++i) dst[i] = static_cast<float>(p[i]);
      return true;
    }
    case GgmlType::BF16: {
      const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
      for (uint32_t i = 0; i < n_cols; ++i) dst[i] = bf16_to_f32_host(p[i]);
      return true;
    }
    case GgmlType::Q8_0: {
      const uint32_t nb = n_cols / 32u;
      for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + uint64_t(b) * 34u;
        f16 dh;
        std::memcpy(&dh, blk, 2);
        const float d = static_cast<float>(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float* out = dst + uint64_t(b) * 32u;
        for (uint32_t i = 0; i < 32u; ++i) out[i] = d * float(qs[i]);
      }
      return true;
    }
    case GgmlType::Q4_K: {
      const uint32_t nb = n_cols / 256u;
      for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + uint64_t(b) * 144u;
        f16 dh, dmh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d  = static_cast<float>(dh);
        const float dm = static_cast<float>(dmh);
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;
        float* out = dst + uint64_t(b) * 256u;
        for (uint32_t pair = 0; pair < 4u; ++pair) {
          float sl, ml, sh, mh;
          get_scale_min_k4_host(pair * 2u, sc, sl, ml);
          get_scale_min_k4_host(pair * 2u + 1u, sc, sh, mh);
          const float d1 = d * sl, m1 = dm * ml;
          const float d2 = d * sh, m2 = dm * mh;
          const uint8_t* qp = qs + pair * 32u;
          float* op = out + pair * 64u;
          for (uint32_t l = 0; l < 32u; ++l) {
            op[l]       = d1 * float(qp[l] & 0xFu) - m1;
            op[l + 32u] = d2 * float(qp[l] >> 4)   - m2;
          }
        }
      }
      return true;
    }
    case GgmlType::Q5_K: {
      const uint32_t nb = n_cols / 256u;
      for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + uint64_t(b) * 176u;
        f16 dh, dmh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d  = static_cast<float>(dh);
        const float dm = static_cast<float>(dmh);
        const uint8_t* sc = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        float* out = dst + uint64_t(b) * 256u;
        for (uint32_t pair = 0; pair < 4u; ++pair) {
          float sl, ml, sh, mh;
          get_scale_min_k4_host(pair * 2u, sc, sl, ml);
          get_scale_min_k4_host(pair * 2u + 1u, sc, sh, mh);
          const float d1 = d * sl, m1 = dm * ml;
          const float d2 = d * sh, m2 = dm * mh;
          const uint8_t* qp = qs + pair * 32u;
          float* op = out + pair * 64u;
          const uint8_t u1 = uint8_t(1u << (pair * 2u));
          const uint8_t u2 = uint8_t(2u << (pair * 2u));
          for (uint32_t l = 0; l < 32u; ++l) {
            op[l]       = d1 * float((qp[l] & 0xFu) + ((qh[l] & u1) ? 16u : 0u)) - m1;
            op[l + 32u] = d2 * float((qp[l] >> 4)   + ((qh[l] & u2) ? 16u : 0u)) - m2;
          }
        }
      }
      return true;
    }
    case GgmlType::Q6_K: {
      const uint32_t nb = n_cols / 256u;
      for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + uint64_t(b) * 210u;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
        f16 dh;
        std::memcpy(&dh, blk + 208, 2);
        const float d = static_cast<float>(dh);
        float* out = dst + uint64_t(b) * 256u;
        for (uint32_t half_idx = 0; half_idx < 2u; ++half_idx) {
          const uint8_t* qlp = ql + half_idx * 64u;
          const uint8_t* qhp = qh + half_idx * 32u;
          const int8_t*  scp = sc + half_idx * 8u;
          float* op = out + half_idx * 128u;
          for (uint32_t l = 0; l < 32u; ++l) {
            const uint32_t is = l / 16u;
            const int q1 = int((qlp[l]       & 0xFu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = int((qlp[l + 32u] & 0xFu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = int((qlp[l]       >> 4)   | (((qhp[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = int((qlp[l + 32u] >> 4)   | (((qhp[l] >> 6) & 3u) << 4)) - 32;
            op[l +  0u] = d * float(scp[is + 0u]) * float(q1);
            op[l + 32u] = d * float(scp[is + 2u]) * float(q2);
            op[l + 64u] = d * float(scp[is + 4u]) * float(q3);
            op[l + 96u] = d * float(scp[is + 6u]) * float(q4);
          }
        }
      }
      return true;
    }
    default:
      return false;
  }
}

void repack_q4k_row_to_q4_32(const uint8_t* src_row, uint32_t K,
                             uint32_t* dst_qs, half2_host* dst_pr) {
  const uint32_t nb = K / 256u;
  for (uint32_t bi = 0; bi < nb; ++bi) {
    const uint8_t* blk = src_row + uint64_t(bi) * 144u;
    f16 dh, dmh;
    std::memcpy(&dh, blk, 2);
    std::memcpy(&dmh, blk + 2, 2);
    const float d  = static_cast<float>(dh);
    const float dm = static_cast<float>(dmh);
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    for (uint32_t pair = 0; pair < 4u; ++pair) {
      float sl, ml, sh, mh;
      get_scale_min_k4_host(pair * 2u, sc, sl, ml);
      get_scale_min_k4_host(pair * 2u + 1u, sc, sh, mh);
      dst_pr[bi * 8u + pair * 2u]      = half2_host{static_cast<f16>(d * sl), static_cast<f16>(-(dm * ml))};
      dst_pr[bi * 8u + pair * 2u + 1u] = half2_host{static_cast<f16>(d * sh), static_cast<f16>(-(dm * mh))};
      for (uint32_t w = 0; w < 4u; ++w) {
        uint32_t wl = 0, wh = 0;
        const uint8_t* q8 = qs + pair * 32u + w * 8u;
        for (uint32_t b = 0; b < 8u; ++b) {
          wl |= uint32_t(q8[b] & 0xFu) << (b * 4u);
          wh |= uint32_t(q8[b] >> 4)   << (b * 4u);
        }
        dst_qs[bi * 32u + (pair * 2u) * 4u + w]      = wl;
        dst_qs[bi * 32u + (pair * 2u + 1u) * 4u + w] = wh;
      }
    }
  }
}

void quantize_f32_row_to_q4_32(const float* row, uint32_t K,
                               uint32_t* dst_qs, half2_host* dst_pr) {
  const uint32_t k_groups = K / 32u;
  for (uint32_t g = 0; g < k_groups; ++g) {
    const float* gp = row + uint64_t(g) * 32u;
    float mn = gp[0], mx = gp[0];
    for (uint32_t i = 1; i < 32u; ++i) {
      if (gp[i] < mn) mn = gp[i];
      if (gp[i] > mx) mx = gp[i];
    }
    const float range = mx - mn;
    const float scale = (range > 1e-12f) ? (range / 15.0f) : 0.0f;
    const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    dst_pr[g] = half2_host{static_cast<f16>(scale), static_cast<f16>(mn)};
    for (uint32_t w = 0; w < 4u; ++w) {
      uint32_t word = 0u;
      for (uint32_t b = 0; b < 8u; ++b) {
        float qf = std::round((gp[w * 8u + b] - mn) * inv_s);
        uint32_t qi = static_cast<uint32_t>(std::clamp(qf, 0.0f, 15.0f));
        word |= (qi << (b * 4u));
      }
      dst_qs[g * 4u + w] = word;
    }
  }
}

struct BufSlice {
  id<MTLBuffer> buf = nil;
  NSUInteger off = 0;
};

enum class Df2MatFmt { NONE, Q4_32, Q4_K, Q6_K, Q8_0, F16, BF16, F32 };

struct Df2Mat {
  Df2MatFmt fmt = Df2MatFmt::NONE;
  uint32_t N = 0;
  uint32_t K = 0;
  BufSlice raw;
  id<MTLBuffer> qs = nil;
  id<MTLBuffer> pr = nil;
};

struct Df2CpuTable {
  const uint8_t* ptr = nullptr;
  GgmlType type = GgmlType::F32;
  uint32_t n_cols = 0;
  uint32_t n_rows = 0;
  uint64_t row_bytes = 0;
};

struct Df2Layer {
  BufSlice attn_norm;
  BufSlice attn_conv_base;
  Df2Mat attn_conv_proj;
  Df2Mat attn_q;
  Df2Mat attn_k;
  Df2Mat attn_v;
  BufSlice attn_q_norm;
  BufSlice attn_k_norm;
  bool has_q_norm = false;
  bool has_k_norm = false;
  Df2Mat attn_output;

  BufSlice ffn_norm;
  BufSlice ffn_conv_base;
  Df2Mat ffn_conv_proj;
  Df2Mat ffn_gate;
  Df2Mat ffn_up;
  Df2Mat ffn_down;

  id<MTLBuffer> k_cache = nil; // [n_kv_heads, cache_cap, head_dim] FP16
  id<MTLBuffer> v_cache = nil; // [n_kv_heads, cache_cap, head_dim] FP16
};

inline bool df2_embd_quant_fmt(GgmlType t, uint32_t& out_fmt) {
  switch (t) {
    case GgmlType::Q4_K: out_fmt = 0u; return true;
    case GgmlType::Q5_K: out_fmt = 1u; return true;
    case GgmlType::Q6_K: out_fmt = 2u; return true;
    case GgmlType::Q8_0: out_fmt = 3u; return true;
    case GgmlType::F16:  out_fmt = 4u; return true;
    case GgmlType::BF16: out_fmt = 5u; return true;
    case GgmlType::F32:  out_fmt = 6u; return true;
    default: return false;
  }
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

}  // namespace

struct DFlash2Drafter::Impl {
  GgufFile gguf;
  DFlash2Config cfg;
  bool loaded = false;

  // Extra metadata flags from GGUF
  bool causal_attn = false;
  float f_embedding_scale = 0.0f;
  float f_attention_scale = 0.0f;
  float f_logit_scale = 0.0f;
  float f_final_logit_softcapping = 0.0f;
  bool softcap_post = false;

  uint32_t enc_in_dim = 0;   // target_layers.size() * hidden_size
  uint32_t conv_proj_dim = 0; // 2 * conv_kernel * (hidden_size / conv_group_size)
  uint32_t cache_cap = 0;
  uint32_t cache_mask = 0;
  uint64_t total_gpu_bytes = 0;

  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLBinaryArchive> archive = nil;
  id<MTLResidencySet> res_set API_AVAILABLE(macos(15.0)) = nil;

  // Shared target token embedding buffer (Q4_K/Q5_K/Q6_K/Q8_0/F16/BF16/F32)
  BufSlice target_tok_embd;
  uint32_t target_tok_embd_fmt = 0u;

  // PSOs
  id<MTLComputePipelineState> pso_embed_q4k = nil;
  id<MTLComputePipelineState> pso_rms_norm = nil;
  id<MTLComputePipelineState> pso_fc_norm = nil;
  id<MTLComputePipelineState> pso_gemm_q4_32 = nil;
  id<MTLComputePipelineState> pso_gemm_q4_32_sg = nil;
  id<MTLComputePipelineState> pso_gemm_q4k = nil;
  id<MTLComputePipelineState> pso_gemm_q4k_sg = nil;
  id<MTLComputePipelineState> pso_gemm_q6k = nil;
  id<MTLComputePipelineState> pso_gemm_q6k_sg = nil;
  id<MTLComputePipelineState> pso_gemm_q8_0 = nil;
  id<MTLComputePipelineState> pso_gemm_q8_0_sg = nil;
  id<MTLComputePipelineState> pso_gemm_f16 = nil;
  id<MTLComputePipelineState> pso_gemm_bf16 = nil;
  id<MTLComputePipelineState> pso_gemm_f32 = nil;
  id<MTLComputePipelineState> pso_conv = nil;
  id<MTLComputePipelineState> pso_inject_kv = nil;
  id<MTLComputePipelineState> pso_block_qkv = nil;
  id<MTLComputePipelineState> pso_block_attn = nil;
  id<MTLComputePipelineState> pso_silu_mul = nil;
  id<MTLComputePipelineState> pso_topk_s1 = nil;
  id<MTLComputePipelineState> pso_topk_s2 = nil;

  // Global weights
  Df2Mat fc_mat;
  BufSlice fc_norm;
  bool has_fc_norm = false;
  BufSlice enc_output_norm;
  BufSlice output_norm;
  Df2Mat selector_hidden;
  Df2Mat draft_lm_head; // draft-only Q4_32 copy of target LM head

  // CPU zero-copy mmap selector tables (0 GPU bytes!)
  Df2CpuTable sel_pred;
  Df2CpuTable sel_succ;

  std::vector<Df2Layer> layers;

  // Scratch buffers
  id<MTLBuffer> b_dummy_norm = nil; // tiny 4-byte placeholder when optional norm absent
  id<MTLBuffer> b_inject_taps_norm = nil;
  id<MTLBuffer> b_inject_fc = nil;
  id<MTLBuffer> b_inject_g = nil;
  id<MTLBuffer> b_x = nil;
  id<MTLBuffer> b_norm = nil;
  id<MTLBuffer> b_conv_dyn = nil;
  id<MTLBuffer> b_conv_out = nil;
  id<MTLBuffer> b_q = nil;
  id<MTLBuffer> b_k = nil;
  id<MTLBuffer> b_v = nil;
  id<MTLBuffer> b_q_blk = nil;
  id<MTLBuffer> b_k_blk = nil;
  id<MTLBuffer> b_v_blk = nil;
  id<MTLBuffer> b_attn_out = nil;
  id<MTLBuffer> b_attn_proj = nil;
  id<MTLBuffer> b_ffn_gate = nil;
  id<MTLBuffer> b_ffn_up = nil;
  id<MTLBuffer> b_final_h = nil;
  id<MTLBuffer> b_sel_gate = nil;
  id<MTLBuffer> b_logits = nil;
  id<MTLBuffer> b_topk_s1_v = nil;
  id<MTLBuffer> b_topk_s1_i = nil;
  id<MTLBuffer> b_topk_out_v = nil;
  id<MTLBuffer> b_topk_out_i = nil;

  std::vector<id<MTLAllocation>> residency_allocs;

  // CPU scratch buffers for selector walk
  std::vector<float> cpu_pred;
  std::vector<float> cpu_succ;
  std::vector<float> cpu_cond;

  ~Impl() {
    if (@available(macOS 15.0, *)) {
      if (res_set && queue) {
        [queue removeResidencySet:res_set];
        [res_set endResidency];
      }
    }
  }

  id<MTLBuffer> alloc_shared(uint64_t bytes, const char* tag, std::string& err) {
    uint64_t sz = std::max<uint64_t>(bytes, 16ULL);
    id<MTLBuffer> b = [device newBufferWithLength:static_cast<NSUInteger>(sz)
                                          options:MTLResourceStorageModeShared];
    if (!b) {
      err = std::string("DFlash2 OOM allocating buffer: ") + tag;
      return nil;
    }
    residency_allocs.push_back(b);
    total_gpu_bytes += sz;
    return b;
  }

  id<MTLComputePipelineState> make_pso(NSString* name, std::string& err) {
    id<MTLFunction> fn = [library newFunctionWithName:name];
    if (!fn) {
      err = std::string("Missing DFlash2 Metal fn: ") + [name UTF8String];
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
      err = std::string("DFlash2 PSO failed for ") + [name UTF8String] + ": " +
            (nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
      return nil;
    }
    if (archive) [archive addComputePipelineFunctionsWithDescriptor:desc error:nil];
    return pso;
  }

  bool init_metal(const DFlash2LoadOptions& opts, std::string& err) {
    std::ifstream ifs(opts.shader_path);
    if (!ifs) {
      err = "Cannot open DFlash2 shader: " + opts.shader_path;
      return false;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string src = ss.str();

    MTLCompileOptions* copts = [[MTLCompileOptions alloc] init];
    copts.mathMode = MTLMathModeFast;
    NSError* nsErr = nil;
    library = [device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                   options:copts
                                     error:&nsErr];
    if (!library) {
      err = std::string("DFlash2 shader compile error: ") +
            (nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
      return false;
    }

    std::string dev_name = [[device name] UTF8String];
    std::string vcache;
    bool archive_hit = false;
    if (!opts.cache_path.empty()) {
      vcache = opts.cache_path + "." + fnv1a_64_hex(src, dev_name);
      NSString* nsPath = [NSString stringWithUTF8String:vcache.c_str()];
      NSURL* url = [NSURL fileURLWithPath:nsPath];
      MTLBinaryArchiveDescriptor* ad = [[MTLBinaryArchiveDescriptor alloc] init];
      if ([[NSFileManager defaultManager] fileExistsAtPath:nsPath]) {
        ad.url = url;
        archive = [device newBinaryArchiveWithDescriptor:ad error:nil];
        if (archive) archive_hit = true;
      }
      if (!archive) {
        ad.url = nil;
        archive = [device newBinaryArchiveWithDescriptor:ad error:nil];
      }
    }

#define LP(f, n) do { f = make_pso(@n, err); if (!f) return false; } while (0)
    LP(pso_embed_q4k,  "df2_embed_batch_q4k");
    LP(pso_rms_norm,   "df2_rms_norm_batch");
    LP(pso_fc_norm,    "df2_fc_norm_batch");
    LP(pso_gemm_q4_32,    "df2_gemm_q4_32");
    LP(pso_gemm_q4_32_sg, "df2_gemm_q4_32_sg");
    LP(pso_gemm_q4k,      "df2_gemm_q4k");
    LP(pso_gemm_q4k_sg,   "df2_gemm_q4k_sg");
    LP(pso_gemm_q6k,      "df2_gemm_q6k");
    LP(pso_gemm_q6k_sg,   "df2_gemm_q6k_sg");
    LP(pso_gemm_q8_0,     "df2_gemm_q8_0");
    LP(pso_gemm_q8_0_sg,  "df2_gemm_q8_0_sg");
    LP(pso_gemm_f16,   "df2_gemm_f16");
    LP(pso_gemm_bf16,  "df2_gemm_bf16");
    LP(pso_gemm_f32,   "df2_gemm_f32");
    LP(pso_conv,       "df2_conv");
    LP(pso_inject_kv,  "df2_inject_kv_norm_rope");
    LP(pso_block_qkv,  "df2_block_qkv_norm_rope");
    LP(pso_block_attn, "df2_block_attn");
    LP(pso_silu_mul,   "df2_silu_mul");
    LP(pso_topk_s1,    "df2_topk_stage1");
    LP(pso_topk_s2,    "df2_topk_stage2");
#undef LP

    if (archive && !vcache.empty() && !archive_hit) {
      std::error_code ec;
      std::filesystem::path p(vcache);
      if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
      }
      [archive serializeToURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:vcache.c_str()]]
                        error:nil];
    }
    return true;
  }

  bool map_tensor_raw(const GgufTensorInfo& t, BufSlice& out, std::string& err) {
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
        out.buf = b;
        out.off = static_cast<NSUInteger>(delta);
        residency_allocs.push_back(b);
        total_gpu_bytes += t.n_bytes;
        return true;
      }
    }
    id<MTLBuffer> b = [device newBufferWithBytes:gguf.tensor_data(t)
                                          length:static_cast<NSUInteger>(t.n_bytes)
                                         options:MTLResourceStorageModeShared];
    if (!b) {
      err = "DFlash2 failed mapping tensor: " + t.name;
      return false;
    }
    out.buf = b;
    out.off = 0;
    residency_allocs.push_back(b);
    total_gpu_bytes += t.n_bytes;
    return true;
  }

  bool load_f32_tensor(const std::string& name, const std::string& alt_name,
                       bool required, BufSlice& out, bool* found_out, std::string& err) {
    const GgufTensorInfo* t = gguf.find_tensor(name);
    if (!t && !alt_name.empty()) t = gguf.find_tensor(alt_name);
    if (!t) {
      if (found_out) *found_out = false;
      if (required) {
        err = "Missing DFlash2 tensor: " + name;
        return false;
      }
      return true;
    }
    if (found_out) *found_out = true;
    if (t->type == GgmlType::F32) {
      return map_tensor_raw(*t, out, err);
    }
    // Convert F16 / BF16 small norm or conv_base tensors into FP32
    if (t->type == GgmlType::F16 || t->type == GgmlType::BF16) {
      uint64_t bytes = t->n_elements * sizeof(float);
      id<MTLBuffer> b = alloc_shared(bytes, t->name.c_str(), err);
      if (!b) return false;
      float* dst = static_cast<float*>(b.contents);
      if (!dequant_row_cpu(gguf.tensor_data(*t), t->type, static_cast<uint32_t>(t->n_elements), dst)) {
        err = "Unsupported float tensor type for " + t->name;
        return false;
      }
      out.buf = b;
      out.off = 0;
      return true;
    }
    err = "Unsupported tensor type for " + t->name + ": " + ggml_type_name(t->type);
    return false;
  }

  bool load_mat(const std::string& name, bool repack_q4k, Df2Mat& out, std::string& err) {
    const GgufTensorInfo* t = gguf.find_tensor(name);
    if (!t) {
      err = "Missing DFlash2 matrix: " + name;
      return false;
    }
    if (t->n_dims < 2) {
      err = "Expected 2D matrix for " + name;
      return false;
    }
    out.K = static_cast<uint32_t>(t->dims[0]);
    out.N = static_cast<uint32_t>(t->dims[1]);

    if (repack_q4k && t->type == GgmlType::Q4_K && (out.K % 256u) == 0u) {
      const uint32_t nb       = out.K / 256u;
      const uint32_t k_words  = out.K / 8u;
      const uint32_t k_groups = out.K / 32u;
      const uint64_t qs_b = uint64_t(out.N) * k_words * sizeof(uint32_t);
      const uint64_t pr_b = uint64_t(out.N) * k_groups * sizeof(half2_host);
      out.qs = alloc_shared(qs_b, (name + ".qs").c_str(), err);
      if (!out.qs) return false;
      out.pr = alloc_shared(pr_b, (name + ".pr").c_str(), err);
      if (!out.pr) return false;

      const uint8_t* src = gguf.tensor_data(*t);
      uint32_t* dqs = static_cast<uint32_t*>(out.qs.contents);
      half2_host* dpr = static_cast<half2_host*>(out.pr.contents);
      const uint64_t rstride = uint64_t(nb) * 144u;
      const uint32_t K = out.K;

      dispatch_apply(out.N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
        repack_q4k_row_to_q4_32(src + uint64_t(r) * rstride, K,
                                dqs + uint64_t(r) * k_words,
                                dpr + uint64_t(r) * k_groups);
      });
      out.fmt = Df2MatFmt::Q4_32;
      return true;
    }

    switch (t->type) {
      case GgmlType::Q4_K:
        if ((out.K % 256u) != 0u) { err = "Q4_K K must be multiple of 256: " + name; return false; }
        out.fmt = Df2MatFmt::Q4_K;
        break;
      case GgmlType::Q6_K:
        if ((out.K % 256u) != 0u) { err = "Q6_K K must be multiple of 256: " + name; return false; }
        out.fmt = Df2MatFmt::Q6_K;
        break;
      case GgmlType::Q8_0:
        if ((out.K % 32u) != 0u) { err = "Q8_0 K must be multiple of 32: " + name; return false; }
        out.fmt = Df2MatFmt::Q8_0;
        break;
      case GgmlType::F16:  out.fmt = Df2MatFmt::F16;  break;
      case GgmlType::BF16: out.fmt = Df2MatFmt::BF16; break;
      case GgmlType::F32:  out.fmt = Df2MatFmt::F32;  break;
      default:
        err = "Unsupported matrix type for " + name + ": " + ggml_type_name(t->type);
        return false;
    }
    return map_tensor_raw(*t, out.raw, err);
  }

  bool build_draft_lm_head(const uint8_t* ptr, GgmlType type, uint32_t vocab_size,
                           uint32_t hidden_size, std::string& err) {
    if (!ptr) {
      err = "DFlash2 requires non-null target_lm_head_ptr (or output.weight in GGUF)";
      return false;
    }
    if ((hidden_size % 256u) != 0u) {
      err = "DFlash2 draft_lm_head requires hidden_size % 256 == 0";
      return false;
    }
    const uint64_t rstride = row_byte_size(type, hidden_size);
    if (rstride == 0) {
      err = std::string("Unsupported target_lm_head_type: ") + ggml_type_name(type);
      return false;
    }

    draft_lm_head.N = vocab_size;
    draft_lm_head.K = hidden_size;

    // Zero-copy shared Q6_K or Q8_0 target LM head: saves ~318 MiB GPU RAM, ~260-350 ms load time,
    // and delivers exact target unary logits (zero 4-bit re-quantization noise!) to the selector lattice!
    if (type == GgmlType::Q6_K || type == GgmlType::Q8_0) {
      const Df2MatFmt target_fmt = (type == GgmlType::Q6_K) ? Df2MatFmt::Q6_K : Df2MatFmt::Q8_0;
      const uint64_t total_bytes = uint64_t(vocab_size) * rstride;
      const uint64_t page_sz = static_cast<uint64_t>(getpagesize());
      const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
      const uintptr_t aligned = (addr / page_sz) * page_sz;
      const uint64_t delta = static_cast<uint64_t>(addr - aligned);
      const uint64_t map_len = ((delta + total_bytes + page_sz - 1ULL) / page_sz) * page_sz;
      id<MTLBuffer> b = nil;
      if ((delta % 4u) == 0u) {
        b = [device newBufferWithBytesNoCopy:reinterpret_cast<void*>(aligned)
                                      length:static_cast<NSUInteger>(map_len)
                                     options:MTLResourceStorageModeShared
                                 deallocator:nil];
      }
      if (b) {
        draft_lm_head.raw = {b, static_cast<NSUInteger>(delta)};
        draft_lm_head.fmt = target_fmt;
        residency_allocs.push_back(b);
        return true;
      }
      // Fallback copy (e.g. unaligned heap buffer in synthetic unit tests)
      b = [device newBufferWithBytes:ptr
                              length:static_cast<NSUInteger>(total_bytes)
                             options:MTLResourceStorageModeShared];
      if (!b) {
        err = "DFlash2 OOM copying target draft_lm_head";
        return false;
      }
      draft_lm_head.raw = {b, 0};
      draft_lm_head.fmt = target_fmt;
      residency_allocs.push_back(b);
      total_gpu_bytes += total_bytes;
      return true;
    }

    const uint32_t k_words  = hidden_size / 8u;
    const uint32_t k_groups = hidden_size / 32u;
    const uint64_t qs_b = uint64_t(vocab_size) * k_words * sizeof(uint32_t);
    const uint64_t pr_b = uint64_t(vocab_size) * k_groups * sizeof(half2_host);

    draft_lm_head.qs = alloc_shared(qs_b, "draft_lm_head.qs", err);
    if (!draft_lm_head.qs) return false;
    draft_lm_head.pr = alloc_shared(pr_b, "draft_lm_head.pr", err);
    if (!draft_lm_head.pr) return false;

    uint32_t* dqs = static_cast<uint32_t*>(draft_lm_head.qs.contents);
    half2_host* dpr = static_cast<half2_host*>(draft_lm_head.pr.contents);

    if (type == GgmlType::Q4_K) {
      dispatch_apply(vocab_size, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
        repack_q4k_row_to_q4_32(ptr + uint64_t(r) * rstride, hidden_size,
                                dqs + uint64_t(r) * k_words,
                                dpr + uint64_t(r) * k_groups);
      });
    } else {
      if (type != GgmlType::Q6_K && type != GgmlType::Q8_0 &&
          type != GgmlType::F16  && type != GgmlType::BF16 &&
          type != GgmlType::F32) {
        err = std::string("Unsupported target_lm_head_type for Q4_32 quant: ") + ggml_type_name(type);
        return false;
      }
      dispatch_apply(vocab_size, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
        std::vector<float> row_f32(hidden_size);
        dequant_row_cpu(ptr + uint64_t(r) * rstride, type, hidden_size, row_f32.data());
        quantize_f32_row_to_q4_32(row_f32.data(), hidden_size,
                                  dqs + uint64_t(r) * k_words,
                                  dpr + uint64_t(r) * k_groups);
      });
    }
    draft_lm_head.fmt = Df2MatFmt::Q4_32;
    return true;
  }

  void enc_rms_norm(id<MTLComputeCommandEncoder> enc,
                    id<MTLBuffer> bx, NSUInteger xoff,
                    const BufSlice& w,
                    id<MTLBuffer> by, NSUInteger yoff,
                    uint32_t B, uint32_t D) {
    Df2NormParams np{B, D, cfg.rms_eps, 0u};
    [enc setComputePipelineState:pso_rms_norm];
    [enc setBuffer:bx offset:xoff atIndex:0];
    [enc setBuffer:w.buf offset:w.off atIndex:1];
    [enc setBuffer:by offset:yoff atIndex:2];
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void enc_gemm(id<MTLComputeCommandEncoder> enc, const Df2Mat& m,
                id<MTLBuffer> bx, NSUInteger xoff,
                id<MTLBuffer> by, NSUInteger yoff,
                uint32_t B, uint32_t flags = 0u,
                float logit_scale = 0.0f, float softcap = 0.0f) {
    Df2GemmParams gp{m.N, m.K, B, flags, logit_scale, softcap};
    const uint32_t gy = (B + 7u) / 8u;
    const bool use_sg = (B >= 2u && m.N >= 2048u && (m.K % 256u) == 0u);
    if (m.fmt == Df2MatFmt::Q4_32) {
      [enc setComputePipelineState:(use_sg ? pso_gemm_q4_32_sg : pso_gemm_q4_32)];
      [enc setBuffer:m.qs offset:0 atIndex:0];
      [enc setBuffer:m.pr offset:0 atIndex:1];
      [enc setBuffer:bx offset:xoff atIndex:2];
      [enc setBuffer:by offset:yoff atIndex:3];
      [enc setBytes:&gp length:sizeof(gp) atIndex:4];
      const uint32_t gx = use_sg ? ((m.N + 31u) / 32u) : ((m.N + 3u) / 4u);
      [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }
    if (use_sg && (m.fmt == Df2MatFmt::Q4_K || m.fmt == Df2MatFmt::Q6_K || m.fmt == Df2MatFmt::Q8_0)) {
      id<MTLComputePipelineState> sg_pso = (m.fmt == Df2MatFmt::Q4_K) ? pso_gemm_q4k_sg
                                         : (m.fmt == Df2MatFmt::Q6_K) ? pso_gemm_q6k_sg
                                                                      : pso_gemm_q8_0_sg;
      [enc setComputePipelineState:sg_pso];
      [enc setBuffer:m.raw.buf offset:m.raw.off atIndex:0];
      [enc setBuffer:bx offset:xoff atIndex:1];
      [enc setBuffer:by offset:yoff atIndex:2];
      [enc setBytes:&gp length:sizeof(gp) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((m.N + 31u) / 32u, gy, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }
    id<MTLComputePipelineState> pso = nil;
    switch (m.fmt) {
      case Df2MatFmt::Q4_K: pso = pso_gemm_q4k;  break;
      case Df2MatFmt::Q6_K: pso = pso_gemm_q6k;  break;
      case Df2MatFmt::Q8_0: pso = pso_gemm_q8_0; break;
      case Df2MatFmt::F16:  pso = pso_gemm_f16;  break;
      case Df2MatFmt::BF16: pso = pso_gemm_bf16; break;
      case Df2MatFmt::F32:  pso = pso_gemm_f32;  break;
      default: return;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:m.raw.buf offset:m.raw.off atIndex:0];
    [enc setBuffer:bx offset:xoff atIndex:1];
    [enc setBuffer:by offset:yoff atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    const uint32_t gx = (m.N + 3u) / 4u;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  void enc_conv(id<MTLComputeCommandEncoder> enc,
                id<MTLBuffer> in_buf, id<MTLBuffer> dyn_buf,
                const BufSlice& base_buf, id<MTLBuffer> out_buf,
                uint32_t B, uint32_t side, uint32_t add_residual) {
    Df2ConvParams cp{B, cfg.hidden_size, cfg.conv_kernel, cfg.conv_group_size, side, add_residual};
    [enc setComputePipelineState:pso_conv];
    [enc setBuffer:in_buf offset:0 atIndex:0];
    [enc setBuffer:dyn_buf offset:0 atIndex:1];
    [enc setBuffer:base_buf.buf offset:base_buf.off atIndex:2];
    [enc setBuffer:out_buf offset:0 atIndex:3];
    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((cfg.hidden_size + 127u) / 128u, B, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }
};

namespace {
struct DebugView {
  id<MTLBuffer> b_topk_out_i = nil;
  id<MTLBuffer> b_topk_out_v = nil;
  id<MTLBuffer> b_sel_gate = nil;
  id<MTLBuffer> lm_qs = nil;
  id<MTLBuffer> lm_pr = nil;
  id<MTLBuffer> lm_raw_buf = nil;
  NSUInteger lm_raw_off = 0;
  Df2MatFmt lm_fmt = Df2MatFmt::NONE;
  uint32_t lm_N = 0;
  uint32_t lm_K = 0;
  uint32_t top_k = 0;
  uint32_t rank = 0;
};

std::unordered_map<const DFlash2Drafter*, DebugView>& debug_registry() {
  static std::unordered_map<const DFlash2Drafter*, DebugView> reg;
  return reg;
}
}  // namespace

DFlash2Drafter::DFlash2Drafter() : impl_(new Impl()) {}
DFlash2Drafter::~DFlash2Drafter() {
  debug_registry().erase(this);
  delete impl_;
}

bool DFlash2Drafter::load(const std::string& gguf_path,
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
                          GgmlType target_tok_embd_type) {
  if (!device || !queue) {
    err = "DFlash2::load requires valid Metal device and command queue";
    return false;
  }
  if (!impl_->gguf.open(gguf_path, err)) {
    return false;
  }

  const auto& g = impl_->gguf;
  const std::string arch = g.get_string("general.architecture", "");
  if (arch != "dflash") {
    err = "Expected general.architecture == 'dflash', got '" + arch + "'";
    return false;
  }

  auto& c = impl_->cfg;
  c.n_layers       = static_cast<uint32_t>(g.get_u64("dflash.block_count", 5));
  c.hidden_size    = static_cast<uint32_t>(g.get_u64("dflash.embedding_length", 2048));
  c.inter_size     = static_cast<uint32_t>(g.get_u64("dflash.feed_forward_length", 6144));
  c.n_heads        = static_cast<uint32_t>(g.get_u64("dflash.attention.head_count", 16));
  c.n_kv_heads     = static_cast<uint32_t>(g.get_u64("dflash.attention.head_count_kv", 2));
  c.head_dim       = static_cast<uint32_t>(g.get_u64("dflash.attention.key_length",
                                                     c.n_heads ? (c.hidden_size / c.n_heads) : 128));
  c.rope_dim       = static_cast<uint32_t>(g.get_u64("dflash.rope.dimension_count", c.head_dim));
  c.rope_freq_base = static_cast<float>(g.get_f64("dflash.rope.freq_base", 1e7));
  c.rms_eps        = static_cast<float>(g.get_f64("dflash.attention.layer_norm_rms_epsilon", 1e-6));
  if (g.metadata().count("dflash.attention.sliding_window")) {
    c.sliding_window = static_cast<uint32_t>(g.get_u64("dflash.attention.sliding_window", 2048));
  } else {
    c.sliding_window = 0u;
  }
  c.block_size      = static_cast<uint32_t>(g.get_u64("dflash.block_size", 8));
  c.conv_kernel     = static_cast<uint32_t>(g.get_u64("dflash.conv_kernel_size", 2));
  c.conv_group_size = static_cast<uint32_t>(g.get_u64("dflash.conv_group_size", 16));
  c.selector_rank   = static_cast<uint32_t>(g.get_u64("dflash.selector_rank", 256));
  c.selector_top_k  = static_cast<uint32_t>(g.get_u64("dflash.selector_top_k", 16));

  impl_->causal_attn               = g.get_bool("dflash.attention.causal", false);
  const std::string target_feat    = g.get_string("dflash.target_feature", "");
  const std::string target_tap     = g.get_string("dflash.target_feature_tap", "");
  c.tap_hc_mixed                   = (target_feat == "hc_mixed" || target_tap == "attn_input");
  impl_->f_embedding_scale         = static_cast<float>(g.get_f64("dflash.embedding_scale", 0.0));
  impl_->f_attention_scale         = static_cast<float>(g.get_f64("dflash.attention.scale", 0.0));
  impl_->f_logit_scale             = static_cast<float>(g.get_f64("dflash.logit_scale", 0.0));
  impl_->f_final_logit_softcapping = static_cast<float>(g.get_f64("dflash.final_logit_softcapping", 0.0));
  impl_->softcap_post              = g.get_bool("dflash.selector_softcap_after_correction", false);

  if (mask_token_id_override >= 0) {
    c.mask_token_id = static_cast<uint32_t>(mask_token_id_override);
  } else if (g.metadata().count("dflash.mask_token_id")) {
    c.mask_token_id = static_cast<uint32_t>(g.get_u64("dflash.mask_token_id", 248077));
  } else if (g.metadata().count("tokenizer.ggml.mask_token_id")) {
    c.mask_token_id = static_cast<uint32_t>(g.get_u64("tokenizer.ggml.mask_token_id", 248077));
  } else {
    c.mask_token_id = 248077u;
  }

  // Target layers array
  c.target_layers.clear();
  std::vector<int32_t> tl_i32;
  std::vector<uint64_t> tl_u64;
  if (g.get_i32_array("dflash.target_layers", tl_i32)) {
    for (int32_t v : tl_i32) {
      if (v < 0) {
        err = "Negative entry in dflash.target_layers";
        return false;
      }
      c.target_layers.push_back(static_cast<uint32_t>(v));
    }
  } else if (g.get_u64_array("dflash.target_layers", tl_u64)) {
    for (uint64_t v : tl_u64) c.target_layers.push_back(static_cast<uint32_t>(v));
  } else {
    err = "Missing dflash.target_layers metadata in GGUF";
    return false;
  }

  // Validate core dimensions
  if (c.n_layers == 0 || c.hidden_size == 0 || c.inter_size == 0 ||
      c.n_heads == 0 || c.n_kv_heads == 0 || (c.n_heads % c.n_kv_heads) != 0 ||
      c.head_dim == 0 || (c.head_dim % 32u) != 0 || c.head_dim > 256u ||
      c.rope_dim == 0 || (c.rope_dim % 2u) != 0 || c.rope_dim > c.head_dim ||
      c.block_size < 2 || c.block_size > kMaxBlockSize ||
      c.conv_kernel == 0 || c.conv_group_size == 0 || (c.hidden_size % c.conv_group_size) != 0 ||
      c.selector_rank == 0 || c.selector_top_k == 0 || c.selector_top_k > 16u ||
      c.target_layers.empty()) {
    err = "Invalid DFlash2 model hyperparameters";
    return false;
  }

  // CPU zero-copy selector tables (0 GPU bytes!)
  const GgufTensorInfo* t_pred = g.find_tensor("selector_predecessor.weight");
  const GgufTensorInfo* t_succ = g.find_tensor("selector_successor.weight");
  if (!t_pred || !t_succ) {
    err = "Missing selector_predecessor.weight or selector_successor.weight";
    return false;
  }
  if (t_pred->n_dims < 2 || t_succ->n_dims < 2 ||
      t_pred->dims[0] != c.selector_rank || t_succ->dims[0] != c.selector_rank) {
    err = "Selector predecessor/successor dims mismatch selector_rank";
    return false;
  }
  c.vocab_size = (vocab_size > 0u) ? vocab_size : static_cast<uint32_t>(t_pred->dims[1]);
  if (t_pred->dims[1] < c.vocab_size || t_succ->dims[1] < c.vocab_size) {
    err = "Selector vocab rows smaller than vocab_size";
    return false;
  }
  impl_->sel_pred = {
      g.tensor_data(*t_pred), t_pred->type, c.selector_rank,
      static_cast<uint32_t>(t_pred->dims[1]), row_byte_size(t_pred->type, c.selector_rank)
  };
  impl_->sel_succ = {
      g.tensor_data(*t_succ), t_succ->type, c.selector_rank,
      static_cast<uint32_t>(t_succ->dims[1]), row_byte_size(t_succ->type, c.selector_rank)
  };
  if (impl_->sel_pred.row_bytes == 0 || impl_->sel_succ.row_bytes == 0) {
    err = "Unsupported selector predecessor/successor quantization type";
    return false;
  }

  impl_->enc_in_dim    = static_cast<uint32_t>(c.target_layers.size()) * c.hidden_size;
  impl_->conv_proj_dim = 2u * c.conv_kernel * (c.hidden_size / c.conv_group_size);
  impl_->device = device;
  impl_->queue  = queue;
  impl_->target_tok_embd = {target_tok_embd_buf, target_tok_embd_off};
  GgmlType emb_type = target_tok_embd_type;

  if (!impl_->target_tok_embd.buf) {
    // Optional fallback if the GGUF itself bundles token_embd.weight
    const GgufTensorInfo* emb = g.find_tensor("token_embd.weight");
    if (!emb || !df2_embd_quant_fmt(emb->type, impl_->target_tok_embd_fmt)) {
      err = "DFlash2 requires valid target_tok_embd_buf";
      return false;
    }
    emb_type = emb->type;
    if (!impl_->map_tensor_raw(*emb, impl_->target_tok_embd, err)) return false;
  }
  if (!df2_embd_quant_fmt(emb_type, impl_->target_tok_embd_fmt)) {
    err = std::string("Unsupported target_tok_embd_type for DFlash2: ") + ggml_type_name(emb_type);
    return false;
  }

  if (!impl_->init_metal(opts, err)) return false;

  // Load global weights (keep Q4_K zero-copy: full FP32 d*sc precision + simdgroup_matrix MMA!)
  if (!impl_->load_mat("fc.weight", false, impl_->fc_mat, err)) return false;
  if (impl_->fc_mat.K != impl_->enc_in_dim || impl_->fc_mat.N != c.hidden_size) {
    err = "fc.weight dimensions mismatch [target_layers * hidden, hidden]";
    return false;
  }
  if (!impl_->load_f32_tensor("fc_norm.weight", "", false, impl_->fc_norm, &impl_->has_fc_norm, err)) {
    return false;
  }
  if (!impl_->load_f32_tensor("enc.output_norm.weight", "", true, impl_->enc_output_norm, nullptr, err)) {
    return false;
  }
  if (!impl_->load_f32_tensor("output_norm.weight", "", true, impl_->output_norm, nullptr, err)) {
    return false;
  }
  if (!impl_->load_mat("selector_hidden.weight", false, impl_->selector_hidden, err)) return false;
  if (impl_->selector_hidden.K != c.hidden_size || impl_->selector_hidden.N != c.selector_rank) {
    err = "selector_hidden.weight dimensions mismatch [hidden, selector_rank]";
    return false;
  }

  // Draft-only Q4_32 LM head (leaves target Q6_K output.weight untouched!)
  const uint8_t* lm_ptr = target_lm_head_ptr;
  GgmlType lm_type = target_lm_head_type;
  if (!lm_ptr) {
    const GgufTensorInfo* out_t = g.find_tensor("output.weight");
    if (out_t) {
      lm_ptr = g.tensor_data(*out_t);
      lm_type = out_t->type;
    }
  }
  if (!impl_->build_draft_lm_head(lm_ptr, lm_type, c.vocab_size, c.hidden_size, err)) {
    return false;
  }

  // KV cache capacity: power-of-2 ring buffer when sliding_window > 0 and max_seq_len > sliding_window
  if (c.sliding_window > 0u && opts.max_seq_len > c.sliding_window) {
    impl_->cache_cap = next_pow2_u32(c.sliding_window + std::max<uint32_t>(64u, c.block_size * 4u));
    impl_->cache_mask = impl_->cache_cap - 1u;
  } else {
    impl_->cache_cap = std::max<uint32_t>(opts.max_seq_len, c.block_size + 16u);
    impl_->cache_mask = 0u;
  }

  // Load per-layer weights + allocate FP16 KV caches
  impl_->layers.resize(c.n_layers);
  const uint64_t kv_bytes = uint64_t(c.n_kv_heads) * impl_->cache_cap * c.head_dim * sizeof(f16);
  for (uint32_t il = 0; il < c.n_layers; ++il) {
    auto& lw = impl_->layers[il];
    const std::string pfx = "blk." + std::to_string(il) + ".";

    if (!impl_->load_f32_tensor(pfx + "attn_norm.weight", "", true, lw.attn_norm, nullptr, err)) return false;
    if (!impl_->load_f32_tensor(pfx + "attn_conv_base", pfx + "attn_conv_base.weight", true, lw.attn_conv_base, nullptr, err)) return false;
    if (!impl_->load_mat(pfx + "attn_conv_proj.weight", false, lw.attn_conv_proj, err)) return false;
    if (!impl_->load_mat(pfx + "attn_q.weight", false, lw.attn_q, err)) return false;
    if (!impl_->load_mat(pfx + "attn_k.weight", false, lw.attn_k, err)) return false;
    if (!impl_->load_mat(pfx + "attn_v.weight", false, lw.attn_v, err)) return false;
    if (!impl_->load_f32_tensor(pfx + "attn_q_norm.weight", "", false, lw.attn_q_norm, &lw.has_q_norm, err)) return false;
    if (!impl_->load_f32_tensor(pfx + "attn_k_norm.weight", "", false, lw.attn_k_norm, &lw.has_k_norm, err)) return false;
    if (!impl_->load_mat(pfx + "attn_output.weight", false, lw.attn_output, err)) return false;

    if (!impl_->load_f32_tensor(pfx + "ffn_norm.weight", "", true, lw.ffn_norm, nullptr, err)) return false;
    if (!impl_->load_f32_tensor(pfx + "ffn_conv_base", pfx + "ffn_conv_base.weight", true, lw.ffn_conv_base, nullptr, err)) return false;
    if (!impl_->load_mat(pfx + "ffn_conv_proj.weight", false, lw.ffn_conv_proj, err)) return false;
    if (!impl_->load_mat(pfx + "ffn_gate.weight", false, lw.ffn_gate, err)) return false;
    if (!impl_->load_mat(pfx + "ffn_up.weight", false, lw.ffn_up, err)) return false;
    if (!impl_->load_mat(pfx + "ffn_down.weight", false, lw.ffn_down, err)) return false;

    lw.k_cache = impl_->alloc_shared(kv_bytes, (pfx + "k_cache").c_str(), err);
    if (!lw.k_cache) return false;
    lw.v_cache = impl_->alloc_shared(kv_bytes, (pfx + "v_cache").c_str(), err);
    if (!lw.v_cache) return false;
    std::memset(lw.k_cache.contents, 0, static_cast<size_t>(kv_bytes));
    std::memset(lw.v_cache.contents, 0, static_cast<size_t>(kv_bytes));
  }

  // Allocate scratch buffers
  const uint32_t max_B = c.block_size;
  const uint32_t max_draft = c.block_size - 1u;
  const uint32_t kv_rows = std::max(kMaxInjectChunk, max_B);

#define ALLOC(f, bytes) do { impl_->f = impl_->alloc_shared((bytes), #f, err); if (!impl_->f) return false; } while (0)
  ALLOC(b_dummy_norm, 64u);
  if (impl_->has_fc_norm) {
    ALLOC(b_inject_taps_norm, uint64_t(kMaxInjectChunk) * impl_->enc_in_dim * sizeof(float));
  }
  ALLOC(b_inject_fc,  uint64_t(kMaxInjectChunk) * c.hidden_size * sizeof(float));
  ALLOC(b_inject_g,   uint64_t(kMaxInjectChunk) * c.hidden_size * sizeof(float));
  ALLOC(b_x,          uint64_t(max_B) * c.hidden_size * sizeof(float));
  ALLOC(b_norm,       uint64_t(max_B) * c.hidden_size * sizeof(float));
  ALLOC(b_conv_dyn,   uint64_t(max_B) * impl_->conv_proj_dim * sizeof(float));
  ALLOC(b_conv_out,   uint64_t(max_B) * c.hidden_size * sizeof(float));
  ALLOC(b_q,          uint64_t(max_B) * c.n_heads * c.head_dim * sizeof(float));
  ALLOC(b_k,          uint64_t(kv_rows) * c.n_kv_heads * c.head_dim * sizeof(float));
  ALLOC(b_v,          uint64_t(kv_rows) * c.n_kv_heads * c.head_dim * sizeof(float));
  ALLOC(b_q_blk,      uint64_t(max_B) * c.n_heads * c.head_dim * sizeof(f16));
  ALLOC(b_k_blk,      uint64_t(max_B) * c.n_kv_heads * c.head_dim * sizeof(f16));
  ALLOC(b_v_blk,      uint64_t(max_B) * c.n_kv_heads * c.head_dim * sizeof(f16));
  ALLOC(b_attn_out,   uint64_t(max_B) * c.n_heads * c.head_dim * sizeof(float));
  ALLOC(b_attn_proj,  uint64_t(max_B) * c.hidden_size * sizeof(float));
  ALLOC(b_ffn_gate,   uint64_t(max_B) * c.inter_size * sizeof(float));
  ALLOC(b_ffn_up,     uint64_t(max_B) * c.inter_size * sizeof(float));
  ALLOC(b_final_h,    uint64_t(max_draft) * c.hidden_size * sizeof(float));
  ALLOC(b_sel_gate,   uint64_t(max_draft) * c.selector_rank * sizeof(float));
  ALLOC(b_logits,     uint64_t(max_draft) * c.vocab_size * sizeof(float));
  ALLOC(b_topk_s1_v,  uint64_t(max_draft) * kMaxTopKGroups * c.selector_top_k * sizeof(float));
  ALLOC(b_topk_s1_i,  uint64_t(max_draft) * kMaxTopKGroups * c.selector_top_k * sizeof(uint32_t));
  ALLOC(b_topk_out_v, uint64_t(max_draft) * c.selector_top_k * sizeof(float));
  ALLOC(b_topk_out_i, uint64_t(max_draft) * c.selector_top_k * sizeof(uint32_t));
#undef ALLOC

  impl_->cpu_pred.resize(c.selector_rank);
  impl_->cpu_succ.resize(c.selector_rank);
  impl_->cpu_cond.resize(c.selector_rank);

  if (@available(macOS 15.0, *)) {
    MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
    rdesc.initialCapacity = impl_->residency_allocs.size() + 4;
    NSError* rerr = nil;
    impl_->res_set = [device newResidencySetWithDescriptor:rdesc error:&rerr];
    if (impl_->res_set) {
      for (id<MTLAllocation> a : impl_->residency_allocs) {
        [impl_->res_set addAllocation:a];
      }
      if (impl_->target_tok_embd.buf) {
        [impl_->res_set addAllocation:impl_->target_tok_embd.buf];
      }
      [impl_->res_set commit];
      [impl_->res_set requestResidency];
      [queue addResidencySet:impl_->res_set];
    }
  }

  impl_->loaded = true;
  debug_registry()[this] = DebugView{
      impl_->b_topk_out_i,
      impl_->b_topk_out_v,
      impl_->b_sel_gate,
      impl_->draft_lm_head.qs,
      impl_->draft_lm_head.pr,
      impl_->draft_lm_head.raw.buf,
      impl_->draft_lm_head.raw.off,
      impl_->draft_lm_head.fmt,
      impl_->draft_lm_head.N,
      impl_->draft_lm_head.K,
      c.selector_top_k,
      c.selector_rank
  };
  return true;
}

void DFlash2Drafter::encode_inject(id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> taps_buf,
                                   NSUInteger taps_byte_off,
                                   uint32_t start_pos,
                                   uint32_t count) {
  if (!impl_->loaded || !enc || !taps_buf || count == 0u) return;

  const auto& c = impl_->cfg;
  const uint32_t n_tl = static_cast<uint32_t>(c.target_layers.size());

  for (uint32_t off = 0u; off < count; off += kMaxInjectChunk) {
    const uint32_t chunk = std::min(kMaxInjectChunk, count - off);
    const NSUInteger chunk_taps_off =
        taps_byte_off + NSUInteger(off) * impl_->enc_in_dim * sizeof(float);

    id<MTLBuffer> fc_in_buf = taps_buf;
    NSUInteger fc_in_off = chunk_taps_off;

    if (impl_->has_fc_norm) {
      Df2FcNormParams fp{chunk, c.hidden_size, n_tl, c.rms_eps};
      [enc setComputePipelineState:impl_->pso_fc_norm];
      [enc setBuffer:taps_buf offset:chunk_taps_off atIndex:0];
      [enc setBuffer:impl_->fc_norm.buf offset:impl_->fc_norm.off atIndex:1];
      [enc setBuffer:impl_->b_inject_taps_norm offset:0 atIndex:2];
      [enc setBytes:&fp length:sizeof(fp) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(n_tl, chunk, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      fc_in_buf = impl_->b_inject_taps_norm;
      fc_in_off = 0;
    }

    // fc_out = fc.weight * taps -> [chunk, hidden]
    impl_->enc_gemm(enc, impl_->fc_mat, fc_in_buf, fc_in_off, impl_->b_inject_fc, 0, chunk);
    // g = rms_norm(fc_out) * enc.output_norm -> [chunk, hidden]
    impl_->enc_rms_norm(enc, impl_->b_inject_fc, 0, impl_->enc_output_norm,
                        impl_->b_inject_g, 0, chunk, c.hidden_size);

    for (uint32_t il = 0; il < c.n_layers; ++il) {
      const auto& lw = impl_->layers[il];
      impl_->enc_gemm(enc, lw.attn_k, impl_->b_inject_g, 0, impl_->b_k, 0, chunk);
      impl_->enc_gemm(enc, lw.attn_v, impl_->b_inject_g, 0, impl_->b_v, 0, chunk);

      Df2InjectKvParams ip{
          chunk,
          start_pos + off,
          c.n_kv_heads,
          c.head_dim,
          c.rope_dim,
          impl_->cache_cap,
          impl_->cache_mask,
          c.rope_freq_base,
          c.rms_eps,
          lw.has_k_norm ? 1u : 0u
      };
      [enc setComputePipelineState:impl_->pso_inject_kv];
      [enc setBuffer:impl_->b_k offset:0 atIndex:0];
      [enc setBuffer:impl_->b_v offset:0 atIndex:1];
      [enc setBuffer:(lw.has_k_norm ? lw.attn_k_norm.buf : impl_->b_dummy_norm)
              offset:(lw.has_k_norm ? lw.attn_k_norm.off : 0)
             atIndex:2];
      [enc setBuffer:lw.k_cache offset:0 atIndex:3];
      [enc setBuffer:lw.v_cache offset:0 atIndex:4];
      [enc setBytes:&ip length:sizeof(ip) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(c.n_kv_heads, chunk, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
  }
}

bool DFlash2Drafter::draft(id<MTLBuffer> pending_taps_buf,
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
                           std::string& err) {
  out_draft_ids.clear();
  if (out_q) out_q->clear();

  if (!impl_->loaded) {
    err = "DFlash2Drafter is not loaded";
    return false;
  }
  const auto& c = impl_->cfg;
  if (n_draft == 0u) return true;
  if (n_draft > c.block_size - 1u) {
    n_draft = c.block_size - 1u;
  }
  if (anchor_token_id < 0 || static_cast<uint32_t>(anchor_token_id) >= c.vocab_size) {
    err = "Invalid anchor_token_id for DFlash2::draft";
    return false;
  }
  if (impl_->cache_mask == 0u && anchor_pos > impl_->cache_cap) {
    err = "DFlash2 anchor_pos exceeds non-ring KV cache capacity";
    return false;
  }

  const uint32_t B = 1u + n_draft;

  @autoreleasepool {
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    if (!cb) {
      err = "DFlash2 failed creating MTLCommandBuffer";
      return false;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) {
      err = "DFlash2 failed creating MTLComputeCommandEncoder";
      return false;
    }

    // 1. Optional fused KV cache injection of committed target taps
    if (inject_count > 0u && pending_taps_buf != nil) {
      encode_inject(enc, pending_taps_buf, pending_taps_off, inject_start_pos, inject_count);
    }

    // 2. Embed noise block [anchor_token_id, mask_token_id, ..., mask_token_id]
    Df2EmbedParams ep{};
    ep.B = B;
    ep.hidden = c.hidden_size;
    ep.scale = impl_->f_embedding_scale;
    ep.emb_fmt = impl_->target_tok_embd_fmt;
    ep.token_ids[0] = static_cast<uint32_t>(anchor_token_id);
    for (uint32_t b = 1u; b < B; ++b) {
      ep.token_ids[b] = c.mask_token_id;
    }
    [enc setComputePipelineState:impl_->pso_embed_q4k];
    [enc setBuffer:impl_->target_tok_embd.buf offset:impl_->target_tok_embd.off atIndex:0];
    [enc setBuffer:impl_->b_x offset:0 atIndex:1];
    [enc setBytes:&ep length:sizeof(ep) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((c.hidden_size + 127u) / 128u, B, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // 3. Transformer + Dynamic Block Conv layers
    const float attn_scale = (impl_->f_attention_scale != 0.0f)
                                 ? impl_->f_attention_scale
                                 : (1.0f / std::sqrt(float(c.head_dim)));

    for (uint32_t il = 0; il < c.n_layers; ++il) {
      const auto& lw = impl_->layers[il];

      // Pre-Attention RMSNorm -> Dynamic Conv Proj -> Pre-Attn Conv (side 0)
      impl_->enc_rms_norm(enc, impl_->b_x, 0, lw.attn_norm, impl_->b_norm, 0, B, c.hidden_size);
      impl_->enc_gemm(enc, lw.attn_conv_proj, impl_->b_norm, 0, impl_->b_conv_dyn, 0, B);
      impl_->enc_conv(enc, impl_->b_norm, impl_->b_conv_dyn, lw.attn_conv_base, impl_->b_conv_out,
                      B, /*side=*/0u, /*add_residual=*/0u);

      // Q, K, V projections
      impl_->enc_gemm(enc, lw.attn_q, impl_->b_conv_out, 0, impl_->b_q, 0, B);
      impl_->enc_gemm(enc, lw.attn_k, impl_->b_conv_out, 0, impl_->b_k, 0, B);
      impl_->enc_gemm(enc, lw.attn_v, impl_->b_conv_out, 0, impl_->b_v, 0, B);

      // Q/K RMSNorm + Full NeoX RoPE -> transient FP16 block KV
      Df2BlockQkvParams qp{
          B, anchor_pos, c.n_heads, c.n_kv_heads, c.head_dim, c.rope_dim,
          c.rope_freq_base, c.rms_eps,
          lw.has_q_norm ? 1u : 0u,
          lw.has_k_norm ? 1u : 0u
      };
      [enc setComputePipelineState:impl_->pso_block_qkv];
      [enc setBuffer:impl_->b_q offset:0 atIndex:0];
      [enc setBuffer:impl_->b_k offset:0 atIndex:1];
      [enc setBuffer:impl_->b_v offset:0 atIndex:2];
      [enc setBuffer:(lw.has_q_norm ? lw.attn_q_norm.buf : impl_->b_dummy_norm)
              offset:(lw.has_q_norm ? lw.attn_q_norm.off : 0)
             atIndex:3];
      [enc setBuffer:(lw.has_k_norm ? lw.attn_k_norm.buf : impl_->b_dummy_norm)
              offset:(lw.has_k_norm ? lw.attn_k_norm.off : 0)
             atIndex:4];
      [enc setBuffer:impl_->b_q_blk offset:0 atIndex:5];
      [enc setBuffer:impl_->b_k_blk offset:0 atIndex:6];
      [enc setBuffer:impl_->b_v_blk offset:0 atIndex:7];
      [enc setBytes:&qp length:sizeof(qp) atIndex:8];
      [enc dispatchThreadgroups:MTLSizeMake(c.n_heads + c.n_kv_heads, B, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

      // Sliding-Window GQA Attention (cached context + transient block KV)
      Df2AttnParams ap{
          B, anchor_pos, c.n_heads, c.n_kv_heads, c.head_dim,
          c.sliding_window,
          impl_->causal_attn ? 1u : 0u,
          impl_->cache_cap, impl_->cache_mask,
          attn_scale
      };
      [enc setComputePipelineState:impl_->pso_block_attn];
      [enc setBuffer:impl_->b_q_blk offset:0 atIndex:0];
      [enc setBuffer:lw.k_cache offset:0 atIndex:1];
      [enc setBuffer:lw.v_cache offset:0 atIndex:2];
      [enc setBuffer:impl_->b_k_blk offset:0 atIndex:3];
      [enc setBuffer:impl_->b_v_blk offset:0 atIndex:4];
      [enc setBuffer:impl_->b_attn_out offset:0 atIndex:5];
      [enc setBytes:&ap length:sizeof(ap) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(c.n_heads, B, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // Output projection -> Post-Attn Conv (side 1) + residual into b_x
      impl_->enc_gemm(enc, lw.attn_output, impl_->b_attn_out, 0, impl_->b_attn_proj, 0, B);
      impl_->enc_conv(enc, impl_->b_attn_proj, impl_->b_conv_dyn, lw.attn_conv_base, impl_->b_x,
                      B, /*side=*/1u, /*add_residual=*/1u);

      // Pre-FFN RMSNorm -> Dynamic Conv Proj -> Pre-FFN Conv (side 0)
      impl_->enc_rms_norm(enc, impl_->b_x, 0, lw.ffn_norm, impl_->b_norm, 0, B, c.hidden_size);
      impl_->enc_gemm(enc, lw.ffn_conv_proj, impl_->b_norm, 0, impl_->b_conv_dyn, 0, B);
      impl_->enc_conv(enc, impl_->b_norm, impl_->b_conv_dyn, lw.ffn_conv_base, impl_->b_conv_out,
                      B, /*side=*/0u, /*add_residual=*/0u);

      // SwiGLU FFN: silu(gate) * up -> down
      impl_->enc_gemm(enc, lw.ffn_gate, impl_->b_conv_out, 0, impl_->b_ffn_gate, 0, B);
      impl_->enc_gemm(enc, lw.ffn_up,   impl_->b_conv_out, 0, impl_->b_ffn_up,   0, B);

      const uint32_t ffn_elems = B * c.inter_size;
      [enc setComputePipelineState:impl_->pso_silu_mul];
      [enc setBuffer:impl_->b_ffn_gate offset:0 atIndex:0];
      [enc setBuffer:impl_->b_ffn_up offset:0 atIndex:1];
      [enc setBytes:&ffn_elems length:sizeof(ffn_elems) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake((ffn_elems + 255u) / 256u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      impl_->enc_gemm(enc, lw.ffn_down, impl_->b_ffn_gate, 0, impl_->b_attn_proj, 0, B);

      // Post-FFN Conv (side 1) + residual into b_x
      impl_->enc_conv(enc, impl_->b_attn_proj, impl_->b_conv_dyn, lw.ffn_conv_base, impl_->b_x,
                      B, /*side=*/1u, /*add_residual=*/1u);
    }

    // 4. Final Head + Top-K on draft rows b = 1 .. n_draft (skip anchor row 0!)
    const NSUInteger draft_x_off = NSUInteger(c.hidden_size) * sizeof(float);
    impl_->enc_rms_norm(enc, impl_->b_x, draft_x_off, impl_->output_norm,
                        impl_->b_final_h, 0, n_draft, c.hidden_size);

    // selector_hidden * h_final -> [n_draft, selector_rank]
    impl_->enc_gemm(enc, impl_->selector_hidden, impl_->b_final_h, 0, impl_->b_sel_gate, 0, n_draft);

    // draft_lm_head * h_final -> [n_draft, vocab_size]
    const bool apply_pre_logit_xform =
        (impl_->f_logit_scale != 0.0f) ||
        (impl_->f_final_logit_softcapping > 0.0f && !impl_->softcap_post);
    impl_->enc_gemm(enc, impl_->draft_lm_head, impl_->b_final_h, 0, impl_->b_logits, 0, n_draft,
                    apply_pre_logit_xform ? 1u : 0u,
                    impl_->f_logit_scale,
                    (!impl_->softcap_post ? impl_->f_final_logit_softcapping : 0.0f));

    // Exact 2-stage GPU Top-K (K = selector_top_k <= 16)
    const uint32_t num_groups = std::min(kMaxTopKGroups, (c.vocab_size + 255u) / 256u);
    Df2TopKParams tp{c.vocab_size, num_groups, c.selector_top_k, n_draft};
    [enc setComputePipelineState:impl_->pso_topk_s1];
    [enc setBuffer:impl_->b_logits offset:0 atIndex:0];
    [enc setBuffer:impl_->b_topk_s1_v offset:0 atIndex:1];
    [enc setBuffer:impl_->b_topk_s1_i offset:0 atIndex:2];
    [enc setBytes:&tp length:sizeof(tp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(num_groups, n_draft, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:impl_->pso_topk_s2];
    [enc setBuffer:impl_->b_topk_s1_v offset:0 atIndex:0];
    [enc setBuffer:impl_->b_topk_s1_i offset:0 atIndex:1];
    [enc setBuffer:impl_->b_topk_out_v offset:0 atIndex:2];
    [enc setBuffer:impl_->b_topk_out_i offset:0 atIndex:3];
    [enc setBytes:&tp length:sizeof(tp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n_draft, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    if ([cb status] != MTLCommandBufferStatusCompleted) {
      err = std::string("DFlash2 Metal command buffer failed: ") +
            (cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
      return false;
    }
  }

  // 5. CPU Selector Chain Walk (< 5 us, zero-copy mmap predecessor/successor lookup)
  const float* gate_all      = static_cast<const float*>(impl_->b_sel_gate.contents);
  const float* topk_vals_all = static_cast<const float*>(impl_->b_topk_out_v.contents);
  const uint32_t* topk_ids_all = static_cast<const uint32_t*>(impl_->b_topk_out_i.contents);

  const uint32_t rank  = c.selector_rank;
  const uint32_t top_k = c.selector_top_k;
  float* pred = impl_->cpu_pred.data();
  float* succ = impl_->cpu_succ.data();
  float* cond = impl_->cpu_cond.data();

  out_draft_ids.reserve(n_draft);
  if (out_q) out_q->reserve(n_draft);

  int32_t prev_tok = anchor_token_id;
  for (uint32_t i = 0; i < n_draft; ++i) {
    if (prev_tok < 0 || static_cast<uint32_t>(prev_tok) >= impl_->sel_pred.n_rows) {
      err = "DFlash2 selector predecessor token out of bounds";
      return false;
    }
    dequant_row_cpu(impl_->sel_pred.ptr + uint64_t(prev_tok) * impl_->sel_pred.row_bytes,
                    impl_->sel_pred.type, rank, pred);

    const float* gi = gate_all + uint64_t(i) * rank;
    for (uint32_t r = 0; r < rank; ++r) {
      cond[r] = pred[r] * gi[r];
    }

    const uint32_t* row_ids  = topk_ids_all  + uint64_t(i) * top_k;
    const float*    row_vals = topk_vals_all + uint64_t(i) * top_k;

    float scores[16];
    uint32_t valid_k = 0u;
    for (uint32_t k = 0; k < top_k; ++k) {
      const uint32_t tok_k = row_ids[k];
      if (tok_k >= impl_->sel_succ.n_rows) break;
      dequant_row_cpu(impl_->sel_succ.ptr + uint64_t(tok_k) * impl_->sel_succ.row_bytes,
                      impl_->sel_succ.type, rank, succ);
      float dot_v = 0.0f;
      for (uint32_t r = 0; r < rank; ++r) {
        dot_v += succ[r] * cond[r];
      }
      float s = row_vals[k] + dot_v;
      if (impl_->softcap_post && impl_->f_final_logit_softcapping > 0.0f) {
        const float cap = impl_->f_final_logit_softcapping;
        s = cap * std::tanh(s / cap);
      }
      scores[valid_k++] = s;
    }

    if (valid_k == 0u) {
      err = "DFlash2 top-k returned zero valid candidates";
      return false;
    }

    uint32_t best_k = 0u;
    for (uint32_t k = 1u; k < valid_k; ++k) {
      if (scores[k] > scores[best_k] ||
          (scores[k] == scores[best_k] && row_ids[k] < row_ids[best_k])) {
        best_k = k;
      }
    }

    uint32_t chosen_k = best_k;
    if (temperature > 1e-5f) {
      float probs[16];
      float sum = 0.0f;
      const float max_s = scores[best_k];
      for (uint32_t k = 0; k < valid_k; ++k) {
        probs[k] = std::exp((scores[k] - max_s) / temperature);
        sum += probs[k];
      }
      const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
      for (uint32_t k = 0; k < valid_k; ++k) {
        probs[k] *= inv_sum;
      }

      if (rng != nullptr) {
        // Walk sorted by token id for seed-stable sampling (matching llama.cpp dflash2)
        uint32_t order[16];
        for (uint32_t k = 0; k < valid_k; ++k) order[k] = k;
        std::sort(order, order + valid_k, [row_ids](uint32_t a, uint32_t b) {
          return row_ids[a] < row_ids[b];
        });
        double u = std::uniform_real_distribution<double>(0.0, 1.0)(*rng);
        for (uint32_t idx = 0; idx < valid_k; ++idx) {
          const uint32_t k = order[idx];
          u -= static_cast<double>(probs[k]);
          if (u < 0.0) {
            chosen_k = k;
            break;
          }
        }
      }

      if (out_q) {
        DFlash2CandidateDist dist{};
        dist.count = valid_k;
        for (uint32_t k = 0; k < valid_k; ++k) {
          dist.ids[k]   = row_ids[k];
          dist.probs[k] = probs[k];
        }
        out_q->push_back(dist);
      }
    } else if (out_q) {
      DFlash2CandidateDist dist{};
      dist.count = 1u;
      dist.ids[0]   = row_ids[best_k];
      dist.probs[0] = 1.0f;
      out_q->push_back(dist);
    }

    const int32_t chosen_tok = static_cast<int32_t>(row_ids[chosen_k]);
    out_draft_ids.push_back(chosen_tok);
    prev_tok = chosen_tok;
  }

  return true;
}

void DFlash2Drafter::reset_cache() {
  if (!impl_->loaded) return;
  for (auto& lw : impl_->layers) {
    if (lw.k_cache) std::memset(lw.k_cache.contents, 0, lw.k_cache.length);
    if (lw.v_cache) std::memset(lw.v_cache.contents, 0, lw.v_cache.length);
  }
}

const DFlash2Config& DFlash2Drafter::config() const { return impl_->cfg; }

uint64_t DFlash2Drafter::gpu_bytes() const { return impl_->total_gpu_bytes; }

std::string find_default_dflash2_gguf() {
  namespace fs = std::filesystem;
  std::error_code ec;

  for (const char* env_name : {"MAKO_DFLASH2_PATH", "MODELDOCK_DFLASH2_PATH"}) {
    if (const char* env_p = std::getenv(env_name); env_p && env_p[0] != '\0') {
      fs::path p(env_p);
      if (fs::is_regular_file(p, ec)) {
        return p.string();
      }
    }
  }

  const char* home = std::getenv("HOME");
  if (!home || home[0] == '\0') return "";

  for (const char* app_dir : {"Mako", "ModelDock"}) {
    fs::path dir = fs::path(home) / "Library" / "Caches" / app_dir / "drafters";
    if (!fs::is_directory(dir, ec)) continue;

    fs::path preferred = dir / "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf";
    if (fs::is_regular_file(preferred, ec)) {
      return preferred.string();
    }

    std::vector<std::string> matches;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
      if (!entry.is_regular_file(ec)) continue;
      const std::string fname = entry.path().filename().string();
      const std::string lower = to_lower_ascii(fname);
      if (lower.size() >= 5 && lower.compare(lower.size() - 5, 5, ".part") == 0) continue;
      if (lower.size() < 5 || lower.compare(lower.size() - 5, 5, ".gguf") != 0) continue;
      if (lower.find("dflash2") != std::string::npos) {
        matches.push_back(entry.path().string());
      }
    }
    if (!matches.empty()) {
      std::sort(matches.begin(), matches.end());
      return matches.front();
    }
  }
  return "";
}

// Pure-C++ bridge helpers used by md_dflash2_test.cpp (allows compiling test as -x c++)
namespace dflash2_test_bridge {

struct MetalCtx {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
};

struct BufHandle {
  id<MTLBuffer> buf = nil;
};

MetalCtx* create_metal_ctx(std::string& err) {
  auto* ctx = new MetalCtx();
  ctx->device = MTLCreateSystemDefaultDevice();
  if (!ctx->device) {
    err = "No Metal device";
    delete ctx;
    return nullptr;
  }
  ctx->queue = [ctx->device newCommandQueue];
  if (!ctx->queue) {
    err = "Failed creating MTLCommandQueue";
    delete ctx;
    return nullptr;
  }
  return ctx;
}

void destroy_metal_ctx(MetalCtx* ctx) { delete ctx; }

BufHandle* create_shared_buf(MetalCtx* ctx, const void* data, size_t bytes) {
  if (!ctx || !ctx->device) return nullptr;
  auto* h = new BufHandle();
  size_t sz = std::max<size_t>(bytes, 16u);
  h->buf = [ctx->device newBufferWithLength:sz options:MTLResourceStorageModeShared];
  if (h->buf && data && bytes > 0) {
    std::memcpy(h->buf.contents, data, bytes);
  }
  return h;
}

void destroy_buf(BufHandle* h) { delete h; }

bool load_drafter(DFlash2Drafter& d,
                  const std::string& gguf_path,
                  const DFlash2LoadOptions& opts,
                  MetalCtx* ctx,
                  BufHandle* tok_embd_buf,
                  size_t tok_embd_off,
                  const uint8_t* lm_head_ptr,
                  GgmlType lm_head_type,
                  uint32_t vocab_size,
                  int32_t mask_token_id_override,
                  std::string& err,
                  GgmlType tok_embd_type = GgmlType::Q4_K) {
  return d.load(gguf_path, opts, ctx->device, ctx->queue,
                tok_embd_buf ? tok_embd_buf->buf : nil,
                static_cast<NSUInteger>(tok_embd_off),
                lm_head_ptr, lm_head_type, vocab_size, mask_token_id_override, err, tok_embd_type);
}

bool run_inject_only(DFlash2Drafter& d,
                     MetalCtx* ctx,
                     BufHandle* taps_buf,
                     size_t taps_off,
                     uint32_t start_pos,
                     uint32_t count,
                     std::string& err) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    d.encode_inject(enc, taps_buf ? taps_buf->buf : nil,
                    static_cast<NSUInteger>(taps_off), start_pos, count);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
      err = "encode_inject command buffer failed";
      return false;
    }
  }
  return true;
}

bool run_draft(DFlash2Drafter& d,
               BufHandle* pending_taps_buf,
               size_t pending_taps_off,
               uint32_t inject_start_pos,
               uint32_t inject_count,
               int32_t anchor_token_id,
               uint32_t anchor_pos,
               uint32_t n_draft,
               float temperature,
               std::mt19937* rng,
               std::vector<int32_t>& out_draft_ids,
               std::vector<DFlash2CandidateDist>* out_q,
               std::string& err) {
  return d.draft(pending_taps_buf ? pending_taps_buf->buf : nil,
                 static_cast<NSUInteger>(pending_taps_off),
                 inject_start_pos, inject_count,
                 anchor_token_id, anchor_pos, n_draft,
                 temperature, rng, out_draft_ids, out_q, err);
}

bool get_last_topk_and_gate(const DFlash2Drafter& d,
                            uint32_t n_draft,
                            std::vector<uint32_t>& out_ids,
                            std::vector<float>& out_vals,
                            std::vector<float>& out_gate) {
  auto it = debug_registry().find(&d);
  if (it == debug_registry().end() || !it->second.b_topk_out_i) return false;
  const auto& dv = it->second;
  out_ids.resize(size_t(n_draft) * dv.top_k);
  out_vals.resize(size_t(n_draft) * dv.top_k);
  out_gate.resize(size_t(n_draft) * dv.rank);
  std::memcpy(out_ids.data(),  dv.b_topk_out_i.contents, out_ids.size() * sizeof(uint32_t));
  std::memcpy(out_vals.data(), dv.b_topk_out_v.contents, out_vals.size() * sizeof(float));
  std::memcpy(out_gate.data(), dv.b_sel_gate.contents,   out_gate.size() * sizeof(float));
  return true;
}

bool get_draft_lm_head_f32(const DFlash2Drafter& d, std::vector<float>& out_w) {
  auto it = debug_registry().find(&d);
  if (it == debug_registry().end()) return false;
  const auto& dv = it->second;
  const uint32_t N = dv.lm_N;
  const uint32_t K = dv.lm_K;
  out_w.resize(size_t(N) * K);
  if ((dv.lm_fmt == Df2MatFmt::Q6_K || dv.lm_fmt == Df2MatFmt::Q8_0) && dv.lm_raw_buf) {
    const GgmlType gtype = (dv.lm_fmt == Df2MatFmt::Q6_K) ? GgmlType::Q6_K : GgmlType::Q8_0;
    const uint8_t* base = static_cast<const uint8_t*>(dv.lm_raw_buf.contents) + dv.lm_raw_off;
    const uint64_t rbytes = row_byte_size(gtype, K);
    for (uint32_t r = 0; r < N; ++r) {
      if (!dequant_row_cpu(base + uint64_t(r) * rbytes, gtype, K, out_w.data() + size_t(r) * K)) {
        return false;
      }
    }
    return true;
  }
  if (!dv.lm_qs || !dv.lm_pr) return false;
  const uint32_t k_words  = K / 8u;
  const uint32_t k_groups = K / 32u;
  const uint32_t* qs = static_cast<const uint32_t*>(dv.lm_qs.contents);
  const half2_host* pr = static_cast<const half2_host*>(dv.lm_pr.contents);
  for (uint32_t r = 0; r < N; ++r) {
    for (uint32_t g = 0; g < k_groups; ++g) {
      const float s = static_cast<float>(pr[size_t(r) * k_groups + g].x);
      const float b = static_cast<float>(pr[size_t(r) * k_groups + g].y);
      for (uint32_t w = 0; w < 4u; ++w) {
        const uint32_t word = qs[size_t(r) * k_words + g * 4u + w];
        for (uint32_t i = 0; i < 8u; ++i) {
          uint32_t q = (word >> (i * 4u)) & 0xFu;
          out_w[size_t(r) * K + g * 32u + w * 8u + i] = s * float(q) + b;
        }
      }
    }
  }
  return true;
}

}  // namespace dflash2_test_bridge

}  // namespace mdock
