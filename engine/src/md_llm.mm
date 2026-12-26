#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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
  Q6_K,
  Q8_0,
  F16,
  BF16,
  F32,
};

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

struct MetalVecF32 {
  id<MTLBuffer> buf = nil;
  NSUInteger offset = 0;
  uint32_t len = 0;
};

struct LayerWeights {
  MetalVecF32 attn_norm;
  MetalWeight wq, wk, wv, wo;
  MetalVecF32 bq, bk, bv;        // optional Qwen2 QKV biases
  MetalVecF32 q_norm, k_norm;    // optional Qwen3 per-head QK-Norm
  MetalVecF32 ffn_norm;
  MetalWeight w_gate, w_up, w_down;
  // Per-layer KV cache: [n_kv_heads, max_seq, head_dim] in FP16
  id<MTLBuffer> k_cache = nil;
  id<MTLBuffer> v_cache = nil;
};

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
  id<MTLComputePipelineState> pso_embed_q6k = nil;
  id<MTLComputePipelineState> pso_embed_q80 = nil;
  id<MTLComputePipelineState> pso_embed_f16 = nil;
  id<MTLComputePipelineState> pso_embed_bf16 = nil;
  id<MTLComputePipelineState> pso_embed_f32 = nil;
  id<MTLComputePipelineState> pso_rmsnorm = nil;
  id<MTLComputePipelineState> pso_swiglu = nil;
  id<MTLComputePipelineState> pso_gemv_q4_32 = nil;
  id<MTLComputePipelineState> pso_gate_up_q4_32 = nil;
  id<MTLComputePipelineState> pso_gemv_q4k = nil;
  id<MTLComputePipelineState> pso_gate_up_q4k = nil;
  id<MTLComputePipelineState> pso_gemv_q6k = nil;
  id<MTLComputePipelineState> pso_gemv_q80 = nil;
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
  id<MTLBuffer> b_ffn_a = nil;      // [inter] f16
  id<MTLBuffer> b_ffn_b = nil;      // [inter] f16
  id<MTLBuffer> b_logits = nil;     // [vocab] f16
  id<MTLBuffer> b_argmax_v = nil;   // [64] f32
  id<MTLBuffer> b_argmax_i = nil;   // [64] u32
  id<MTLBuffer> b_argmax_out = nil; // [1] u32
  id<MTLBuffer> b_dummy = nil;      // [4] f32 (safe placeholder when bias/qknorm unused)

  std::vector<id<MTLAllocation>> residency_allocs;
  std::vector<int32_t> cached_tokens;  // Tokens currently resident in GPU KV cache (for prefix reuse!)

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
    LOAD_PSO(pso_embed_q6k, "llm_embed_q6_k");
    LOAD_PSO(pso_embed_q80, "llm_embed_q8_0");
    LOAD_PSO(pso_embed_f16, "llm_embed_f16");
    LOAD_PSO(pso_embed_bf16, "llm_embed_bf16");
    LOAD_PSO(pso_embed_f32, "llm_embed_f32");
    LOAD_PSO(pso_rmsnorm, "llm_rmsnorm_f32");
    LOAD_PSO(pso_swiglu, "llm_swiglu_f16");
    LOAD_PSO(pso_gemv_q4_32, "llm_gemv_q4_32");
    LOAD_PSO(pso_gate_up_q4_32, "llm_gate_up_swiglu_q4_32");
    LOAD_PSO(pso_gemv_q4k, "llm_gemv_q4_k");
    LOAD_PSO(pso_gate_up_q4k, "llm_gate_up_swiglu_q4_k");
    LOAD_PSO(pso_gemv_q6k, "llm_gemv_q6_k");
    LOAD_PSO(pso_gemv_q80, "llm_gemv_q8_0");
    LOAD_PSO(pso_gemv_f16, "llm_gemv_f16");
    LOAD_PSO(pso_gemv_bf16, "llm_gemv_bf16");
    LOAD_PSO(pso_gemv_f32, "llm_gemv_f32");
    LOAD_PSO(pso_rope_kv, "llm_qk_norm_rope_kv_write");
    LOAD_PSO(pso_flash_d64, "llm_flash_decode_f16_d64");
    LOAD_PSO(pso_flash_d128, "llm_flash_decode_f16_d128");
    LOAD_PSO(pso_flash_d256, "llm_flash_decode_f16_d256");
    LOAD_PSO(pso_flash_reduce, "llm_flash_decode_f16_reduce");
    LOAD_PSO(pso_argmax1, "llm_argmax_stage1");
    LOAD_PSO(pso_argmax2, "llm_argmax_stage2");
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
      case GgmlType::Q6_K: out.fmt = WeightFormat::Q6_K; break;
      case GgmlType::Q8_0: out.fmt = WeightFormat::Q8_0; break;
      case GgmlType::F16:  out.fmt = WeightFormat::F16;  break;
      case GgmlType::BF16: out.fmt = WeightFormat::BF16; break;
      case GgmlType::F32:  out.fmt = WeightFormat::F32;  break;
      default:
        err = "Unsupported weight quant type for " + name + ": " + ggml_type_name(t->type);
        return false;
    }
    if ((out.fmt == WeightFormat::Q4_K || out.fmt == WeightFormat::Q6_K) && (out.K % 256u) != 0) {
      err = "Weight K must be multiple of 256 for K-quant: " + name;
      return false;
    }
    if (out.fmt == WeightFormat::Q8_0 && (out.K % 32u) != 0) {
      err = "Weight K must be multiple of 32 for Q8_0: " + name;
      return false;
    }
    if (!map_zerocopy(*t, out.buf, out.offset)) {
      err = "Failed mapping weight tensor: " + name;
      return false;
    }
    return true;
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
        case WeightFormat::Q6_K: pso = pso_gemv_q6k; break;
        case WeightFormat::Q8_0: pso = pso_gemv_q80; break;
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

  void encode_token_step(id<MTLComputeCommandEncoder> enc, uint32_t token_id, uint32_t pos,
                         bool compute_logits, bool run_argmax) {
    // 1. Token embedding -> b_hidden
    {
      id<MTLComputePipelineState> epso = nil;
      switch (tok_embd.fmt) {
        case WeightFormat::Q4_K: epso = pso_embed_q4k; break;
        case WeightFormat::Q6_K: epso = pso_embed_q6k; break;
        case WeightFormat::Q8_0: epso = pso_embed_q80; break;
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

    // 2. All L Transformer Layers (ZERO CPU-GPU sync!)
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
      const auto& lw = layers[l];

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
                           pos, cfg.max_seq_len, rflags, cfg.rope_freq_base, cfg.rms_norm_eps};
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

      // 2d. Split-K GQA Flash Decoding
      {
        LlmAttnParams ap{cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, seq_len,
                         cfg.max_seq_len, split_k, 1.0f / std::sqrt(float(cfg.head_dim))};
        [enc setComputePipelineState:pso_flash];
        [enc setBuffer:b_q offset:0 atIndex:0];
        [enc setBuffer:lw.k_cache offset:0 atIndex:1];
        [enc setBuffer:lw.v_cache offset:0 atIndex:2];
        [enc setBuffer:b_partial_o offset:0 atIndex:3];
        [enc setBuffer:b_partial_ml offset:0 atIndex:4];
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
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

      // 2g. Fused Gate + Up + SwiGLU (1 dispatch for Q4_32 or Q4_K, else fallback 3 dispatches)
      if (lw.w_gate.fmt == WeightFormat::SWIZZLED_Q4_32 && lw.w_up.fmt == WeightFormat::SWIZZLED_Q4_32) {
        LlmGemvParams fp{cfg.inter_size, cfg.hidden_size, 0u, 0u};
        [enc setComputePipelineState:pso_gate_up_q4_32];
        [enc setBuffer:lw.w_gate.buf_qs offset:0 atIndex:0];
        [enc setBuffer:lw.w_gate.buf_pr offset:0 atIndex:1];
        [enc setBuffer:lw.w_up.buf_qs offset:0 atIndex:2];
        [enc setBuffer:lw.w_up.buf_pr offset:0 atIndex:3];
        [enc setBuffer:b_norm offset:0 atIndex:4];
        [enc setBuffer:b_ffn_a offset:0 atIndex:5];
        [enc setBytes:&fp length:sizeof(fp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((cfg.inter_size + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      } else if (lw.w_gate.fmt == WeightFormat::Q4_K && lw.w_up.fmt == WeightFormat::Q4_K) {
        LlmGemvParams fp{cfg.inter_size, cfg.hidden_size, 0u, 0u};
        [enc setComputePipelineState:pso_gate_up_q4k];
        [enc setBuffer:lw.w_gate.buf offset:lw.w_gate.offset atIndex:0];
        [enc setBuffer:lw.w_up.buf offset:lw.w_up.offset atIndex:1];
        [enc setBuffer:b_norm offset:0 atIndex:2];
        [enc setBuffer:b_ffn_a offset:0 atIndex:3];
        [enc setBytes:&fp length:sizeof(fp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((cfg.inter_size + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      } else {
        encode_gemv(enc, lw.w_gate, b_norm, b_ffn_a, nullptr, false);
        encode_gemv(enc, lw.w_up, b_norm, b_ffn_b, nullptr, false);
        [enc setComputePipelineState:pso_swiglu];
        [enc setBuffer:b_ffn_a offset:0 atIndex:0];
        [enc setBuffer:b_ffn_b offset:0 atIndex:1];
        [enc setBuffer:b_ffn_a offset:0 atIndex:2];
        [enc setBytes:&cfg.inter_size length:sizeof(cfg.inter_size) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((cfg.inter_size + 127u) / 128u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }

      // 2h. Down Projection + Fused Residual Add into b_hidden
      encode_gemv(enc, lw.w_down, b_ffn_a, b_hidden, nullptr, true);
    }

    if (!compute_logits) return;

    // 3. Final RMSNorm + LM Head
    [enc setComputePipelineState:pso_rmsnorm];
    [enc setBuffer:b_hidden offset:0 atIndex:0];
    [enc setBuffer:out_norm.buf offset:out_norm.offset atIndex:1];
    [enc setBuffer:b_norm offset:0 atIndex:2];
    [enc setBytes:&norm_p length:sizeof(norm_p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    encode_gemv(enc, lm_head, b_norm, b_logits, nullptr, false);

    // 4. Optional 2-Stage GPU Argmax (for greedy decode with 4-byte GPU->CPU readback)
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
};

NativeLlmEngine::NativeLlmEngine() : impl_(new Impl()) {}
NativeLlmEngine::~NativeLlmEngine() { delete impl_; }

bool NativeLlmEngine::load(const std::string& model_or_path, const LlmLoadOptions& opts, std::string& err) {
  @autoreleasepool {
    auto t_start = std::chrono::steady_clock::now();
    impl_->stats = {};
    impl_->residency_allocs.clear();

    std::vector<std::string> blobs;
    if (!resolve_ollama_model_blobs(model_or_path, blobs, err)) return false;
    if (!impl_->gguf.open(blobs[0], err)) return false;

    const auto& g = impl_->gguf;
    auto& c = impl_->cfg;
    c.arch = g.get_string("general.architecture", "llama");
    c.name = g.get_string("general.name", model_or_path);

    if (c.arch != "llama" && c.arch != "qwen2" && c.arch != "qwen3") {
      err = "Architecture '" + c.arch + "' is not yet wired in Phase 2 NativeLlmEngine (supported: llama, qwen2, qwen3)";
      return false;
    }

    auto arch_u32 = [&](const std::string& suffix, uint32_t fb) -> uint32_t {
      return static_cast<uint32_t>(g.get_u64(c.arch + "." + suffix, fb));
    };
    auto arch_f32 = [&](const std::string& suffix, float fb) -> float {
      return static_cast<float>(g.get_f64(c.arch + "." + suffix, fb));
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
    c.max_seq_len = std::min(opts.max_seq_len, c.context_length);
    c.rope_freq_base = arch_f32("rope.freq_base", (c.arch == "llama" ? 500000.0f : 1000000.0f));
    c.rms_norm_eps = arch_f32("attention.layer_norm_rms_epsilon", 1e-6f);
    c.neox_rope = (c.arch == "qwen2" || c.arch == "qwen3");

    const GgufTensorInfo* emb_t = g.find_tensor("token_embd.weight");
    if (!emb_t) { err = "Missing token_embd.weight"; return false; }
    c.vocab_size = static_cast<uint32_t>(emb_t->dims[1]);

    if (c.n_layers == 0 || c.hidden_size == 0 || c.inter_size == 0 || c.n_heads == 0 ||
        c.n_kv_heads == 0 || (c.n_heads % c.n_kv_heads) != 0) {
      err = "Invalid Transformer dimensions in GGUF metadata";
      return false;
    }
    if (c.head_dim != 64u && c.head_dim != 128u && c.head_dim != 256u) {
      err = "Unsupported head_dim=" + std::to_string(c.head_dim) + " (supported: 64, 128, 256)";
      return false;
    }

    if (opts.stage_cb) opts.stage_cb("gguf_meta", 0u, 0u);
    if (!impl_->init_metal(opts, err)) return false;

    const bool is_ext = is_external_volume_path(blobs[0]);
    impl_->stats.external_volume = is_ext;
    if (opts.prewarm_cold_weights && g.file_size() > g.data_offset()) {
      if (opts.stage_cb) opts.stage_cb("prewarm", 0u, c.n_layers);
      UbcPrewarmStats pw{};
      std::vector<std::pair<uint64_t, uint64_t>> ranges = {
          {g.data_offset(), g.file_size() - g.data_offset()},
      };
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

    // Load all layers + allocate FP16 KV caches
    impl_->layers.clear();
    impl_->layers.resize(c.n_layers);
    const uint64_t kv_layer_bytes = uint64_t(c.n_kv_heads) * c.max_seq_len * c.head_dim * sizeof(f16);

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
      if (!impl_->load_weight(pfx + "ffn_gate.weight", opts.repack_q4k, lw.w_gate, err)) return false;
      if (!impl_->load_weight(pfx + "ffn_up.weight", opts.repack_q4k, lw.w_up, err)) return false;
      if (!impl_->load_weight(pfx + "ffn_down.weight", opts.repack_q4k, lw.w_down, err)) return false;

      lw.k_cache = [impl_->device newBufferWithLength:static_cast<NSUInteger>(kv_layer_bytes) options:MTLResourceStorageModeShared];
      lw.v_cache = [impl_->device newBufferWithLength:static_cast<NSUInteger>(kv_layer_bytes) options:MTLResourceStorageModeShared];
      if (!lw.k_cache || !lw.v_cache) { err = "OOM allocating KV cache"; return false; }
      impl_->residency_allocs.push_back(lw.k_cache);
      impl_->residency_allocs.push_back(lw.v_cache);
      impl_->stats.kv_cache_bytes += kv_layer_bytes * 2u;
      if (opts.stage_cb) opts.stage_cb("metal_bind", l + 1u, c.n_layers);
    }

    // Allocate activation scratch buffers
    auto alloc_buf = [&](size_t bytes) -> id<MTLBuffer> {
      id<MTLBuffer> b = [impl_->device newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
      if (b) impl_->residency_allocs.push_back(b);
      return b;
    };
    const uint32_t q_dim = c.n_heads * c.head_dim;
    const uint32_t kv_dim = c.n_kv_heads * c.head_dim;
    impl_->b_hidden     = alloc_buf(c.hidden_size * sizeof(f16));
    impl_->b_norm       = alloc_buf(c.hidden_size * sizeof(f16));
    impl_->b_q          = alloc_buf(q_dim * sizeof(f16));
    impl_->b_k          = alloc_buf(kv_dim * sizeof(f16));
    impl_->b_v          = alloc_buf(kv_dim * sizeof(f16));
    impl_->b_attn_out   = alloc_buf(q_dim * sizeof(f16));
    impl_->b_partial_o  = alloc_buf(uint64_t(c.n_heads) * 32u * c.head_dim * sizeof(float));
    impl_->b_partial_ml = alloc_buf(uint64_t(c.n_heads) * 32u * 2u * sizeof(float));
    impl_->b_ffn_a      = alloc_buf(c.inter_size * sizeof(f16));
    impl_->b_ffn_b      = alloc_buf(c.inter_size * sizeof(f16));
    impl_->b_logits     = alloc_buf(c.vocab_size * sizeof(f16));
    impl_->b_argmax_v   = alloc_buf(64u * sizeof(float));
    impl_->b_argmax_i   = alloc_buf(64u * sizeof(uint32_t));
    impl_->b_argmax_out = alloc_buf(sizeof(uint32_t));
    impl_->b_dummy      = alloc_buf(16u);
    std::memset(impl_->b_dummy.contents, 0, 16u);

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

void NativeLlmEngine::reset_kv_cache() {
  impl_->cached_tokens.clear();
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
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    impl_->encode_token_step(enc, token_id, pos, true, false);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] == MTLCommandBufferStatusError) {
      err = "Metal forward_logits execution error";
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

    // ---- 1. Prefill Phase with Automatic Prefix KV Cache Reuse! ----
    // Find longest common prefix with cached_tokens; always recompute at least the final prompt token
    // so b_logits / b_argmax_out are freshly populated for sampling.
    uint32_t common = 0;
    const uint32_t max_reuse = (prompt_ids.size() > 1) ? static_cast<uint32_t>(prompt_ids.size() - 1) : 0u;
    const uint32_t limit = std::min<uint32_t>(max_reuse, static_cast<uint32_t>(impl_->cached_tokens.size()));
    while (common < limit && impl_->cached_tokens[common] == prompt_ids[common]) {
      ++common;
    }
    impl_->cached_tokens.resize(common);
    out_stats.cached_prefix_tokens = common;

    auto t_prefill0 = std::chrono::steady_clock::now();
    const uint32_t n_prompt = static_cast<uint32_t>(prompt_ids.size());
    if (params.prefill_cb) {
      params.prefill_cb(common, n_prompt, common);
    }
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
      id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      for (uint32_t p = start; p < end; ++p) {
        bool is_last = (p + 1u == n_prompt);
        impl_->encode_token_step(enc, static_cast<uint32_t>(prompt_ids[p]), p, is_last, is_last && fast_gpu_greedy);
      }
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] == MTLCommandBufferStatusError) {
        err = "Metal prefill execution error";
        return false;
      }
      impl_->cached_tokens.insert(impl_->cached_tokens.end(),
                                  prompt_ids.begin() + static_cast<ptrdiff_t>(start),
                                  prompt_ids.begin() + static_cast<ptrdiff_t>(end));
      if (params.prefill_cb) {
        params.prefill_cb(end, n_prompt, common);
      }
    }
    auto t_prefill1 = std::chrono::steady_clock::now();
    out_stats.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
    out_stats.ttft_ms = out_stats.prefill_ms;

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

      id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      impl_->encode_token_step(enc, static_cast<uint32_t>(next_tok), pos, true, fast_gpu_greedy);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] == MTLCommandBufferStatusError) {
        err = "Metal decode execution error";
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
    out_stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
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
