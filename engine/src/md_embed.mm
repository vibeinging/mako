#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <vector>

#include "md_embed.h"
#include "md_tokenizer.h"

namespace mdock {

namespace {

using f16 = _Float16;

struct EmbedLookupParams {
  uint32_t S;
  uint32_t H;
  uint32_t tok_fmt;
  uint32_t pos_fmt;
  uint32_t has_tok_type;
  uint32_t pos_max;
  uint32_t vocab_size;
  uint32_t _pad;
};

struct EmbedLayerNormParams {
  uint32_t S;
  uint32_t H;
  float eps;
  uint32_t flags;
};

struct EmbedGemmParams {
  uint32_t N;
  uint32_t K;
  uint32_t S;
  uint32_t flags;
};

struct EmbedAttnParams {
  uint32_t S;
  uint32_t n_heads;
  uint32_t head_dim;
  uint32_t causal;
  uint32_t q_stride;
  uint32_t k_stride;
  uint32_t v_stride;
  float scale;
};

struct EmbedPoolParams {
  uint32_t S;
  uint32_t H;
  uint32_t pool_type;
  uint32_t normalize;
};

inline float bf16_to_f32_host(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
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

std::string resolve_embed_shader_path() {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (const char* p = std::getenv("MAKO_EMBED_SHADER_PATH"); p && *p) {
    if (fs::is_regular_file(p, ec)) return std::string(p);
  }
  if (const char* dir = std::getenv("MAKO_SHADER_DIR"); dir && *dir) {
    fs::path cand = fs::path(dir) / "md_embed_kernels.metal";
    if (fs::is_regular_file(cand, ec)) return cand.string();
  }
  const std::vector<fs::path> rel_cands = {
      "engine/metal/md_embed_kernels.metal",
      "md_embed_kernels.metal",
      "../engine/metal/md_embed_kernels.metal",
  };
  for (const auto& c : rel_cands) {
    if (fs::is_regular_file(c, ec)) return c.string();
  }
  uint32_t sz = 0;
  _NSGetExecutablePath(nullptr, &sz);
  if (sz > 0) {
    std::string exe(sz, '\0');
    if (_NSGetExecutablePath(exe.data(), &sz) == 0) {
      fs::path exe_dir = fs::path(exe.c_str()).parent_path();
      const std::vector<fs::path> exe_cands = {
          exe_dir / "md_embed_kernels.metal",
          exe_dir / "metal/md_embed_kernels.metal",
          exe_dir / "../Resources/md_embed_kernels.metal",
          exe_dir / "../Resources/metal/md_embed_kernels.metal",
          exe_dir / "../../engine/metal/md_embed_kernels.metal",
          exe_dir / "../../../engine/metal/md_embed_kernels.metal",
      };
      for (const auto& c : exe_cands) {
        if (fs::is_regular_file(c, ec)) return c.string();
      }
    }
  }
  return "engine/metal/md_embed_kernels.metal";
}

enum class EmbedWeightFmt : uint32_t {
  F16 = 0,
  F32 = 1,
  BF16 = 2,
  Q8_0 = 3,
  Q4_K = 4,
};

bool ggml_to_embed_fmt(GgmlType t, EmbedWeightFmt& out) {
  switch (t) {
    case GgmlType::F16:  out = EmbedWeightFmt::F16;  return true;
    case GgmlType::F32:  out = EmbedWeightFmt::F32;  return true;
    case GgmlType::BF16: out = EmbedWeightFmt::BF16; return true;
    case GgmlType::Q8_0: out = EmbedWeightFmt::Q8_0; return true;
    case GgmlType::Q4_K: out = EmbedWeightFmt::Q4_K; return true;
    default: return false;
  }
}

struct EmbedMatrix {
  EmbedWeightFmt fmt = EmbedWeightFmt::F16;
  uint32_t N = 0;
  uint32_t K = 0;
  id<MTLBuffer> buf = nil;
  NSUInteger offset = 0;
};

struct EmbedVecF32 {
  id<MTLBuffer> buf = nil;
  NSUInteger offset = 0;
  uint32_t len = 0;
};

struct BertLayerWeights {
  bool fused_qkv = false;
  EmbedMatrix w_qkv, w_q, w_k, w_v, w_o;
  EmbedVecF32 b_qkv, b_q, b_k, b_v, b_o;
  EmbedVecF32 attn_norm_w, attn_norm_b;
  EmbedMatrix w_ffn_up, w_ffn_down;
  EmbedVecF32 b_ffn_up, b_ffn_down;
  EmbedVecF32 ffn_norm_w, ffn_norm_b;
};

}  // namespace

struct NativeEmbedEngine::Impl {
  GgufFile owned_gguf;
  Tokenizer tok;
  bool loaded = false;

  std::string arch;
  uint32_t n_layers = 0;
  uint32_t hidden_size = 0;
  uint32_t inter_size = 0;
  uint32_t n_heads = 0;
  uint32_t head_dim = 0;
  uint32_t max_context = 512;
  uint32_t vocab_size = 0;
  uint32_t pos_max = 0;
  float ln_eps = 1e-5f;
  bool causal = false;
  EmbedPooling pooling = EmbedPooling::CLS;
  uint64_t resident_bytes = 0;

  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLBinaryArchive> archive = nil;

  id<MTLComputePipelineState> pso_lookup = nil;
  id<MTLComputePipelineState> pso_layernorm = nil;
  id<MTLComputePipelineState> pso_gemm_f16 = nil;
  id<MTLComputePipelineState> pso_gemm_f32 = nil;
  id<MTLComputePipelineState> pso_gemm_bf16 = nil;
  id<MTLComputePipelineState> pso_gemm_q8_0 = nil;
  id<MTLComputePipelineState> pso_gemm_q4_k = nil;
  id<MTLComputePipelineState> pso_mha_d64 = nil;
  id<MTLComputePipelineState> pso_mha_d128 = nil;
  id<MTLComputePipelineState> pso_mha_generic = nil;
  id<MTLComputePipelineState> pso_pool_l2 = nil;

  EmbedMatrix tok_embd;
  EmbedMatrix pos_embd;
  EmbedVecF32 tok_type0;
  EmbedVecF32 embd_norm_w, embd_norm_b;
  std::vector<BertLayerWeights> layers;

  mutable std::mutex infer_mu;
  mutable uint32_t scratch_seq_cap = 0;
  mutable id<MTLBuffer> b_tokens = nil;
  mutable id<MTLBuffer> b_x = nil;
  mutable id<MTLBuffer> b_q = nil;
  mutable id<MTLBuffer> b_k = nil;
  mutable id<MTLBuffer> b_v = nil;
  mutable id<MTLBuffer> b_qkv = nil;
  mutable id<MTLBuffer> b_attn_out = nil;
  mutable id<MTLBuffer> b_proj = nil;
  mutable id<MTLBuffer> b_ffn = nil;
  mutable id<MTLBuffer> b_out_vec = nil;
  id<MTLBuffer> b_dummy = nil;

  id<MTLComputePipelineState> make_pso(NSString* fn_name, std::string& err) {
    id<MTLFunction> fn = [library newFunctionWithName:fn_name];
    if (!fn) {
      err = std::string("Missing Embed Metal function: ") + [fn_name UTF8String];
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
      err = std::string("Embed PSO compile failed for ") + [fn_name UTF8String] + ": " +
            (nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
      return nil;
    }
    if (archive) [archive addComputePipelineFunctionsWithDescriptor:desc error:nil];
    return pso;
  }

  bool init_metal(std::string& err) {
    device = MTLCreateSystemDefaultDevice();
    if (!device) { err = "No Metal GPU device available"; return false; }
    queue = [device newCommandQueue];
    if (!queue) { err = "Failed to create Metal command queue"; return false; }

    std::string shader_path = resolve_embed_shader_path();
    std::ifstream ifs(shader_path);
    if (!ifs) {
      err = "Cannot open Embed Metal shader: " + shader_path;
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
      err = std::string("Embed Metal shader compile error: ") +
            (nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
      return false;
    }

    std::string dev_name = [[device name] UTF8String];
    std::string cache_base;
    if (std::filesystem::is_directory("build/engine")) {
      cache_base = "build/engine/md_embed_kernels.binarchive";
    } else {
      cache_base = std::string([NSTemporaryDirectory() UTF8String]) + "md_embed_kernels.binarchive";
    }
    std::string versioned_cache = cache_base + "." + fnv1a_64_hex(src, dev_name);
    NSString* nsPath = [NSString stringWithUTF8String:versioned_cache.c_str()];
    MTLBinaryArchiveDescriptor* ad = [[MTLBinaryArchiveDescriptor alloc] init];
    bool archive_hit = false;
    if ([[NSFileManager defaultManager] fileExistsAtPath:nsPath]) {
      ad.url = [NSURL fileURLWithPath:nsPath];
      archive = [device newBinaryArchiveWithDescriptor:ad error:nil];
      if (archive) archive_hit = true;
    }
    if (!archive) {
      ad.url = nil;
      archive = [device newBinaryArchiveWithDescriptor:ad error:nil];
    }

    #define LOAD_EPSO(field, name) do { field = make_pso(@name, err); if (!field) return false; } while (0)
    LOAD_EPSO(pso_lookup, "embed_lookup_f32");
    LOAD_EPSO(pso_layernorm, "embed_layernorm_f32");
    LOAD_EPSO(pso_gemm_f16, "embed_gemm_f16_mma32");
    LOAD_EPSO(pso_gemm_f32, "embed_gemm_f32_mma32");
    LOAD_EPSO(pso_gemm_bf16, "embed_gemm_bf16_mma32");
    LOAD_EPSO(pso_gemm_q8_0, "embed_gemm_q8_0_mma32");
    LOAD_EPSO(pso_gemm_q4_k, "embed_gemm_q4_k_mma32");
    LOAD_EPSO(pso_mha_d64, "embed_mha_f32_d64");
    LOAD_EPSO(pso_mha_d128, "embed_mha_f32_d128");
    LOAD_EPSO(pso_mha_generic, "embed_mha_f32_generic");
    LOAD_EPSO(pso_pool_l2, "embed_pool_l2norm_f32");
    #undef LOAD_EPSO

    if (archive && !archive_hit) {
      [archive serializeToURL:[NSURL fileURLWithPath:nsPath] error:nil];
    }
    return true;
  }

  bool map_zerocopy(const GgufFile& g, const GgufTensorInfo& t,
                    __strong id<MTLBuffer>& out_buf, NSUInteger& out_off) {
    const uint64_t page_sz = static_cast<uint64_t>(getpagesize());
    const uint64_t aligned_off = (t.file_offset / page_sz) * page_sz;
    const uint64_t delta = t.file_offset - aligned_off;
    const uint64_t map_len = ((delta + t.n_bytes + page_sz - 1) / page_sz) * page_sz;
    const uint64_t mapped_end = ((g.file_size() + page_sz - 1) / page_sz) * page_sz;

    if ((delta % 4u) == 0 && aligned_off + map_len <= mapped_end) {
      void* ptr = const_cast<uint8_t*>(g.mapped_base() + aligned_off);
      id<MTLBuffer> b = [device newBufferWithBytesNoCopy:ptr
                                                  length:static_cast<NSUInteger>(map_len)
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
      if (b) {
        out_buf = b;
        out_off = static_cast<NSUInteger>(delta);
        resident_bytes += t.n_bytes;
        return true;
      }
    }
    id<MTLBuffer> b = [device newBufferWithBytes:g.tensor_data(t)
                                          length:static_cast<NSUInteger>(t.n_bytes)
                                         options:MTLResourceStorageModeShared];
    if (!b) return false;
    out_buf = b;
    out_off = 0;
    resident_bytes += t.n_bytes;
    return true;
  }

  bool load_vec_f32(const GgufFile& g, const std::string& name, bool required,
                    EmbedVecF32& out, std::string& err, uint32_t slice_len = 0) {
    const GgufTensorInfo* t = g.find_tensor(name);
    if (!t) {
      if (required) { err = "Missing required BERT tensor: " + name; return false; }
      out = {};
      return true;
    }
    const uint32_t len = (slice_len > 0 && slice_len <= t->n_elements)
                             ? slice_len
                             : static_cast<uint32_t>(t->n_elements);
    out.len = len;
    if (t->type == GgmlType::F32 && len == t->n_elements) {
      if (!map_zerocopy(g, *t, out.buf, out.offset)) {
        err = "Failed mapping F32 tensor: " + name;
        return false;
      }
      return true;
    }
    std::vector<float> tmp(len);
    const uint8_t* raw = g.tensor_data(*t);
    if (t->type == GgmlType::F32) {
      std::memcpy(tmp.data(), raw, len * sizeof(float));
    } else if (t->type == GgmlType::F16) {
      const f16* p = reinterpret_cast<const f16*>(raw);
      for (uint32_t i = 0; i < len; ++i) tmp[i] = static_cast<float>(p[i]);
    } else if (t->type == GgmlType::BF16) {
      const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
      for (uint32_t i = 0; i < len; ++i) tmp[i] = bf16_to_f32_host(p[i]);
    } else {
      err = "Unsupported 1D tensor type for " + name + ": " + ggml_type_name(t->type);
      return false;
    }
    out.buf = [device newBufferWithBytes:tmp.data()
                                  length:len * sizeof(float)
                                 options:MTLResourceStorageModeShared];
    out.offset = 0;
    if (!out.buf) { err = "OOM allocating vector: " + name; return false; }
    resident_bytes += len * sizeof(float);
    return true;
  }

  bool load_matrix(const GgufFile& g, const std::string& name, bool required,
                   EmbedMatrix& out, std::string& err) {
    const GgufTensorInfo* t = g.find_tensor(name);
    if (!t) {
      if (required) { err = "Missing required BERT matrix: " + name; return false; }
      out = {};
      return true;
    }
    if (t->n_dims != 2) { err = "Expected 2D matrix tensor: " + name; return false; }
    if (!ggml_to_embed_fmt(t->type, out.fmt)) {
      err = "Unsupported BERT weight quant type for " + name + ": " + ggml_type_name(t->type);
      return false;
    }
    out.K = static_cast<uint32_t>(t->dims[0]);
    out.N = static_cast<uint32_t>(t->dims[1]);
    if (out.fmt == EmbedWeightFmt::Q8_0 && (out.K % 32u) != 0) {
      err = "Q8_0 matrix K must be multiple of 32: " + name;
      return false;
    }
    if (out.fmt == EmbedWeightFmt::Q4_K && (out.K % 256u) != 0) {
      err = "Q4_K matrix K must be multiple of 256: " + name;
      return false;
    }
    if (!map_zerocopy(g, *t, out.buf, out.offset)) {
      err = "Failed mapping matrix: " + name;
      return false;
    }
    return true;
  }

  bool ensure_scratch_locked(uint32_t seq_len, bool any_fused_qkv) const {
    if (seq_len <= scratch_seq_cap && b_x != nil) return true;
    uint32_t new_cap = std::max<uint32_t>(seq_len, std::min<uint32_t>(max_context, 512u));
    // Round up to next multiple of 64, clamped to max_context
    new_cap = std::min<uint32_t>(max_context, ((new_cap + 63u) / 64u) * 64u);
    if (new_cap < seq_len) new_cap = seq_len;

    auto alloc = [&](size_t bytes) -> id<MTLBuffer> {
      return [device newBufferWithLength:std::max<size_t>(bytes, 16u) options:MTLResourceStorageModeShared];
    };
    const size_t x_bytes = size_t(new_cap) * hidden_size * sizeof(float);
    const size_t ffn_bytes = size_t(new_cap) * inter_size * sizeof(float);
    b_tokens   = alloc(size_t(new_cap) * sizeof(int32_t));
    b_x        = alloc(x_bytes);
    b_q        = alloc(x_bytes);
    b_k        = alloc(x_bytes);
    b_v        = alloc(x_bytes);
    if (any_fused_qkv) b_qkv = alloc(x_bytes * 3u);
    b_attn_out = alloc(x_bytes);
    b_proj     = alloc(x_bytes);
    b_ffn      = alloc(ffn_bytes);
    if (!b_out_vec) b_out_vec = alloc(size_t(hidden_size) * sizeof(float));

    if (!b_tokens || !b_x || !b_q || !b_k || !b_v || !b_attn_out || !b_proj || !b_ffn || !b_out_vec ||
        (any_fused_qkv && !b_qkv)) {
      scratch_seq_cap = 0;
      return false;
    }
    scratch_seq_cap = new_cap;
    return true;
  }

  void encode_gemm(id<MTLComputeCommandEncoder> enc, const EmbedMatrix& w,
                   id<MTLBuffer> bx, id<MTLBuffer> by,
                   const EmbedVecF32* bias, uint32_t S, bool do_gelu) const {
    id<MTLComputePipelineState> pso = nil;
    switch (w.fmt) {
      case EmbedWeightFmt::F16:  pso = pso_gemm_f16;  break;
      case EmbedWeightFmt::F32:  pso = pso_gemm_f32;  break;
      case EmbedWeightFmt::BF16: pso = pso_gemm_bf16; break;
      case EmbedWeightFmt::Q8_0: pso = pso_gemm_q8_0; break;
      case EmbedWeightFmt::Q4_K: pso = pso_gemm_q4_k; break;
    }
    const bool has_bias = (bias != nullptr && bias->buf != nil);
    const uint32_t flags = (has_bias ? 1u : 0u) | (do_gelu ? 2u : 0u);
    EmbedGemmParams gp{w.N, w.K, S, flags};
    [enc setComputePipelineState:pso];
    [enc setBuffer:w.buf offset:w.offset atIndex:0];
    [enc setBuffer:bx offset:0 atIndex:1];
    [enc setBuffer:by offset:0 atIndex:2];
    [enc setBuffer:(has_bias ? bias->buf : b_dummy) offset:(has_bias ? bias->offset : 0) atIndex:3];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((w.N + 31u) / 32u, (S + 31u) / 32u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  void encode_layernorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> bx, id<MTLBuffer> bres,
                        const EmbedVecF32& gamma, const EmbedVecF32& beta,
                        uint32_t S, bool add_res) const {
    const bool has_bias = (beta.buf != nil);
    EmbedLayerNormParams lp{S, hidden_size, ln_eps, (add_res ? 1u : 0u) | (has_bias ? 2u : 0u)};
    [enc setComputePipelineState:pso_layernorm];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:(bres ? bres : b_dummy) offset:0 atIndex:1];
    [enc setBuffer:gamma.buf offset:gamma.offset atIndex:2];
    [enc setBuffer:(has_bias ? beta.buf : b_dummy) offset:(has_bias ? beta.offset : 0) atIndex:3];
    [enc setBytes:&lp length:sizeof(lp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
};

NativeEmbedEngine::NativeEmbedEngine() : impl_(std::make_unique<Impl>()) {}
NativeEmbedEngine::~NativeEmbedEngine() = default;

bool NativeEmbedEngine::is_supported_embed_arch(const std::string& arch) {
  return arch == "bert";
}

bool NativeEmbedEngine::load(const GgufFile& gguf, std::string* err) {
  @autoreleasepool {
    auto set_err = [&](const std::string& msg) {
      if (err) *err = msg;
      return false;
    };
    unload();

    const std::string arch = gguf.get_string("general.architecture", "");
    if (!is_supported_embed_arch(arch)) {
      return set_err("Unsupported embedding architecture: '" + arch + "' (expected 'bert')");
    }

    // Re-open read-only mmap independently so zero-copy MTLBuffers remain valid even if caller closes `gguf`
    std::string open_err;
    const GgufFile* gptr = &gguf;
    if (!gguf.path().empty()) {
      if (impl_->owned_gguf.open(gguf.path(), open_err)) {
        gptr = &impl_->owned_gguf;
      }
    }
    const GgufFile& g = *gptr;
    if (!g.mapped_base()) {
      return set_err("GGUF file is not open/mapped");
    }

    std::string tok_err;
    if (!impl_->tok.load_from_gguf(g, tok_err)) {
      return set_err("Failed loading tokenizer: " + tok_err);
    }

    impl_->arch = arch;
    impl_->n_layers = static_cast<uint32_t>(g.get_u64("bert.block_count", 0));
    impl_->hidden_size = static_cast<uint32_t>(g.get_u64("bert.embedding_length", 0));
    impl_->inter_size = static_cast<uint32_t>(g.get_u64("bert.feed_forward_length", 0));
    impl_->n_heads = static_cast<uint32_t>(g.get_u64("bert.attention.head_count", 0));
    impl_->max_context = static_cast<uint32_t>(g.get_u64("bert.context_length", 512));
    impl_->ln_eps = static_cast<float>(g.get_f64("bert.attention.layer_norm_epsilon", 1e-5));
    impl_->causal = g.get_bool("bert.attention.causal", false);

    uint64_t pool_raw = g.get_u64("bert.pooling_type", 2);
    switch (pool_raw) {
      case 0: impl_->pooling = EmbedPooling::NONE; break;
      case 1: impl_->pooling = EmbedPooling::MEAN; break;
      case 2: impl_->pooling = EmbedPooling::CLS;  break;
      case 3: impl_->pooling = EmbedPooling::LAST; break;
      default: impl_->pooling = EmbedPooling::CLS; break;
    }

    if (impl_->n_layers == 0 || impl_->hidden_size == 0 || impl_->inter_size == 0 ||
        impl_->n_heads == 0 || (impl_->hidden_size % impl_->n_heads) != 0) {
      return set_err("Invalid BERT hyperparameters in GGUF metadata");
    }
    impl_->head_dim = impl_->hidden_size / impl_->n_heads;

    std::string m_err;
    if (!impl_->init_metal(m_err)) {
      return set_err(m_err);
    }

    impl_->b_dummy = [impl_->device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    std::memset(impl_->b_dummy.contents, 0, 64);

    if (!impl_->load_matrix(g, "token_embd.weight", true, impl_->tok_embd, m_err)) return set_err(m_err);
    impl_->vocab_size = impl_->tok_embd.N;
    if (!impl_->load_matrix(g, "position_embd.weight", true, impl_->pos_embd, m_err)) return set_err(m_err);
    impl_->pos_max = impl_->pos_embd.N;
    if (impl_->pos_embd.fmt != EmbedWeightFmt::F16 &&
        impl_->pos_embd.fmt != EmbedWeightFmt::F32 &&
        impl_->pos_embd.fmt != EmbedWeightFmt::BF16) {
      return set_err("Unsupported position_embd.weight format (expected F32/F16/BF16)");
    }
    if (!impl_->load_vec_f32(g, "token_types.weight", false, impl_->tok_type0, m_err, impl_->hidden_size)) {
      return set_err(m_err);
    }
    if (!impl_->load_vec_f32(g, "token_embd_norm.weight", true, impl_->embd_norm_w, m_err)) return set_err(m_err);
    if (!impl_->load_vec_f32(g, "token_embd_norm.bias", false, impl_->embd_norm_b, m_err)) return set_err(m_err);

    impl_->layers.clear();
    impl_->layers.resize(impl_->n_layers);
    bool any_fused_qkv = false;
    for (uint32_t l = 0; l < impl_->n_layers; ++l) {
      auto& lw = impl_->layers[l];
      const std::string pfx = "blk." + std::to_string(l) + ".";
      if (g.find_tensor(pfx + "attn_q.weight") != nullptr) {
        lw.fused_qkv = false;
        if (!impl_->load_matrix(g, pfx + "attn_q.weight", true, lw.w_q, m_err)) return set_err(m_err);
        if (!impl_->load_matrix(g, pfx + "attn_k.weight", true, lw.w_k, m_err)) return set_err(m_err);
        if (!impl_->load_matrix(g, pfx + "attn_v.weight", true, lw.w_v, m_err)) return set_err(m_err);
        if (!impl_->load_vec_f32(g, pfx + "attn_q.bias", false, lw.b_q, m_err)) return set_err(m_err);
        if (!impl_->load_vec_f32(g, pfx + "attn_k.bias", false, lw.b_k, m_err)) return set_err(m_err);
        if (!impl_->load_vec_f32(g, pfx + "attn_v.bias", false, lw.b_v, m_err)) return set_err(m_err);
      } else if (g.find_tensor(pfx + "attn_qkv.weight") != nullptr) {
        lw.fused_qkv = true;
        any_fused_qkv = true;
        if (!impl_->load_matrix(g, pfx + "attn_qkv.weight", true, lw.w_qkv, m_err)) return set_err(m_err);
        if (!impl_->load_vec_f32(g, pfx + "attn_qkv.bias", false, lw.b_qkv, m_err)) return set_err(m_err);
      } else {
        return set_err("Missing attention Q/K/V weights at " + pfx);
      }
      if (!impl_->load_matrix(g, pfx + "attn_output.weight", true, lw.w_o, m_err)) return set_err(m_err);
      if (!impl_->load_vec_f32(g, pfx + "attn_output.bias", false, lw.b_o, m_err)) return set_err(m_err);
      if (!impl_->load_vec_f32(g, pfx + "attn_output_norm.weight", true, lw.attn_norm_w, m_err)) return set_err(m_err);
      if (!impl_->load_vec_f32(g, pfx + "attn_output_norm.bias", false, lw.attn_norm_b, m_err)) return set_err(m_err);
      if (!impl_->load_matrix(g, pfx + "ffn_up.weight", true, lw.w_ffn_up, m_err)) return set_err(m_err);
      if (!impl_->load_vec_f32(g, pfx + "ffn_up.bias", false, lw.b_ffn_up, m_err)) return set_err(m_err);
      if (!impl_->load_matrix(g, pfx + "ffn_down.weight", true, lw.w_ffn_down, m_err)) return set_err(m_err);
      if (!impl_->load_vec_f32(g, pfx + "ffn_down.bias", false, lw.b_ffn_down, m_err)) return set_err(m_err);
      if (!impl_->load_vec_f32(g, pfx + "layer_output_norm.weight", true, lw.ffn_norm_w, m_err)) return set_err(m_err);
      if (!impl_->load_vec_f32(g, pfx + "layer_output_norm.bias", false, lw.ffn_norm_b, m_err)) return set_err(m_err);
    }

    // Pre-allocate initial scratch for up to min(max_context, 512) tokens
    {
      std::lock_guard<std::mutex> lk(impl_->infer_mu);
      if (!impl_->ensure_scratch_locked(std::min<uint32_t>(impl_->max_context, 512u), any_fused_qkv)) {
        return set_err("OOM allocating BERT Metal scratch buffers");
      }
    }

    impl_->loaded = true;
    return true;
  }
}

void NativeEmbedEngine::unload() {
  if (!impl_) return;
  std::lock_guard<std::mutex> lk(impl_->infer_mu);
  impl_->loaded = false;
  impl_->layers.clear();
  impl_->tok_embd = {};
  impl_->pos_embd = {};
  impl_->tok_type0 = {};
  impl_->embd_norm_w = {};
  impl_->embd_norm_b = {};
  impl_->b_tokens = nil;
  impl_->b_x = nil;
  impl_->b_q = nil;
  impl_->b_k = nil;
  impl_->b_v = nil;
  impl_->b_qkv = nil;
  impl_->b_attn_out = nil;
  impl_->b_proj = nil;
  impl_->b_ffn = nil;
  impl_->b_out_vec = nil;
  impl_->b_dummy = nil;
  impl_->scratch_seq_cap = 0;
  impl_->resident_bytes = 0;
  impl_->owned_gguf.close();
}

bool NativeEmbedEngine::is_loaded() const { return impl_ && impl_->loaded; }
uint32_t NativeEmbedEngine::embedding_dim() const { return impl_ ? impl_->hidden_size : 0u; }
uint32_t NativeEmbedEngine::max_context() const { return impl_ ? impl_->max_context : 0u; }
std::string NativeEmbedEngine::arch() const { return impl_ ? impl_->arch : std::string(); }
EmbedPooling NativeEmbedEngine::pooling_type() const { return impl_ ? impl_->pooling : EmbedPooling::CLS; }
uint64_t NativeEmbedEngine::resident_bytes() const { return impl_ ? impl_->resident_bytes : 0u; }

EmbedResult NativeEmbedEngine::embed(const std::string& text, bool normalize) const {
  EmbedResult res;
  if (!is_loaded()) {
    res.error = "NativeEmbedEngine is not loaded";
    return res;
  }
  auto tokens = impl_->tok.encode_for_embedding(text);
  if (tokens.empty()) {
    res.error = "Input text produced 0 tokens";
    return res;
  }
  if (tokens.size() > impl_->max_context) {
    // Truncate preserving trailing EOS/SEP token if present
    int32_t tail = tokens.back();
    tokens.resize(impl_->max_context);
    if (impl_->tok.add_eos() && (impl_->tok.eos_id() >= 0 || impl_->tok.sep_id() >= 0)) {
      tokens.back() = tail;
    }
  }
  return embed_tokens(tokens, normalize);
}

EmbedResult NativeEmbedEngine::embed_tokens(const std::vector<int32_t>& tokens, bool normalize) const {
  @autoreleasepool {
    EmbedResult res;
    if (!is_loaded()) {
      res.error = "NativeEmbedEngine is not loaded";
      return res;
    }
    if (tokens.empty()) {
      res.error = "Empty token sequence";
      return res;
    }
    const uint32_t S = static_cast<uint32_t>(std::min<size_t>(tokens.size(), impl_->max_context));
    auto t0 = std::chrono::steady_clock::now();

    std::lock_guard<std::mutex> lk(impl_->infer_mu);
    bool any_fused = false;
    for (const auto& lw : impl_->layers) {
      if (lw.fused_qkv) { any_fused = true; break; }
    }
    if (!impl_->ensure_scratch_locked(S, any_fused)) {
      res.error = "OOM resizing BERT scratch buffers for seq_len=" + std::to_string(S);
      return res;
    }

    std::memcpy(impl_->b_tokens.contents, tokens.data(), S * sizeof(int32_t));

    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // 1. Token + Position + TokenType embedding lookup -> b_x [S, H]
    {
      EmbedLookupParams lp{
          S,
          impl_->hidden_size,
          static_cast<uint32_t>(impl_->tok_embd.fmt),
          static_cast<uint32_t>(impl_->pos_embd.fmt),
          (impl_->tok_type0.buf != nil) ? 1u : 0u,
          impl_->pos_max,
          impl_->vocab_size,
          0u,
      };
      [enc setComputePipelineState:impl_->pso_lookup];
      [enc setBuffer:impl_->tok_embd.buf offset:impl_->tok_embd.offset atIndex:0];
      [enc setBuffer:impl_->pos_embd.buf offset:impl_->pos_embd.offset atIndex:1];
      [enc setBuffer:(impl_->tok_type0.buf ? impl_->tok_type0.buf : impl_->b_dummy)
              offset:(impl_->tok_type0.buf ? impl_->tok_type0.offset : 0)
             atIndex:2];
      [enc setBuffer:impl_->b_tokens offset:0 atIndex:3];
      [enc setBuffer:impl_->b_x offset:0 atIndex:4];
      [enc setBytes:&lp length:sizeof(lp) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((impl_->hidden_size + 127u) / 128u, S, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // 2. Initial embedding LayerNorm
    impl_->encode_layernorm(enc, impl_->b_x, nil, impl_->embd_norm_w, impl_->embd_norm_b, S, false);

    // 3. All L BERT Encoder Layers (Post-LN)
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(impl_->head_dim));
    for (uint32_t l = 0; l < impl_->n_layers; ++l) {
      const auto& lw = impl_->layers[l];

      // 3a. Q, K, V projections
      if (!lw.fused_qkv) {
        impl_->encode_gemm(enc, lw.w_q, impl_->b_x, impl_->b_q, &lw.b_q, S, false);
        impl_->encode_gemm(enc, lw.w_k, impl_->b_x, impl_->b_k, &lw.b_k, S, false);
        impl_->encode_gemm(enc, lw.w_v, impl_->b_x, impl_->b_v, &lw.b_v, S, false);
      } else {
        impl_->encode_gemm(enc, lw.w_qkv, impl_->b_x, impl_->b_qkv, &lw.b_qkv, S, false);
      }

      // 3b. Bidirectional (or causal) multi-head self-attention
      {
        const uint32_t stride = lw.fused_qkv ? (3u * impl_->hidden_size) : impl_->hidden_size;
        EmbedAttnParams ap{
            S,
            impl_->n_heads,
            impl_->head_dim,
            impl_->causal ? 1u : 0u,
            stride,
            stride,
            stride,
            attn_scale,
        };
        id<MTLBuffer> q_buf = lw.fused_qkv ? impl_->b_qkv : impl_->b_q;
        id<MTLBuffer> k_buf = lw.fused_qkv ? impl_->b_qkv : impl_->b_k;
        id<MTLBuffer> v_buf = lw.fused_qkv ? impl_->b_qkv : impl_->b_v;
        NSUInteger q_off = 0;
        NSUInteger k_off = lw.fused_qkv ? (impl_->hidden_size * sizeof(float)) : 0;
        NSUInteger v_off = lw.fused_qkv ? (2u * impl_->hidden_size * sizeof(float)) : 0;

        if (impl_->head_dim == 64u || impl_->head_dim == 128u) {
          [enc setComputePipelineState:(impl_->head_dim == 64u ? impl_->pso_mha_d64 : impl_->pso_mha_d128)];
          [enc setBuffer:q_buf offset:q_off atIndex:0];
          [enc setBuffer:k_buf offset:k_off atIndex:1];
          [enc setBuffer:v_buf offset:v_off atIndex:2];
          [enc setBuffer:impl_->b_attn_out offset:0 atIndex:3];
          [enc setBytes:&ap length:sizeof(ap) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((S + 3u) / 4u, impl_->n_heads, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc setComputePipelineState:impl_->pso_mha_generic];
          [enc setBuffer:q_buf offset:q_off atIndex:0];
          [enc setBuffer:k_buf offset:k_off atIndex:1];
          [enc setBuffer:v_buf offset:v_off atIndex:2];
          [enc setBuffer:impl_->b_attn_out offset:0 atIndex:3];
          [enc setBytes:&ap length:sizeof(ap) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(S, impl_->n_heads, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
      }

      // 3c. Attention output projection + Post-LN residual
      impl_->encode_gemm(enc, lw.w_o, impl_->b_attn_out, impl_->b_proj, &lw.b_o, S, false);
      impl_->encode_layernorm(enc, impl_->b_x, impl_->b_proj, lw.attn_norm_w, lw.attn_norm_b, S, true);

      // 3d. FFN up + exact GELU -> b_ffn [S, I]
      impl_->encode_gemm(enc, lw.w_ffn_up, impl_->b_x, impl_->b_ffn, &lw.b_ffn_up, S, true);

      // 3e. FFN down + Post-LN residual
      impl_->encode_gemm(enc, lw.w_ffn_down, impl_->b_ffn, impl_->b_proj, &lw.b_ffn_down, S, false);
      impl_->encode_layernorm(enc, impl_->b_x, impl_->b_proj, lw.ffn_norm_w, lw.ffn_norm_b, S, true);
    }

    // 4. Pooling + optional L2 normalization
    {
      EmbedPoolParams pp{
          S,
          impl_->hidden_size,
          static_cast<uint32_t>(impl_->pooling),
          normalize ? 1u : 0u,
      };
      [enc setComputePipelineState:impl_->pso_pool_l2];
      [enc setBuffer:impl_->b_x offset:0 atIndex:0];
      [enc setBuffer:impl_->b_out_vec offset:0 atIndex:1];
      [enc setBytes:&pp length:sizeof(pp) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] == MTLCommandBufferStatusError) {
      res.error = "Metal BERT embedding execution error";
      return res;
    }

    res.embedding.resize(impl_->hidden_size);
    std::memcpy(res.embedding.data(), impl_->b_out_vec.contents, impl_->hidden_size * sizeof(float));
    res.prompt_tokens = static_cast<int32_t>(S);
    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
  }
}

}  // namespace mdock
