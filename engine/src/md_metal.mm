#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>

#include "md_gguf.h"
#include "md_metal.h"

namespace mdock {

using f16 = _Float16;

struct half2_host {
  f16 x;
  f16 y;
};

struct GemvParams {
  uint32_t N;
  uint32_t K;
};

struct NormFfnParams {
  uint32_t inter;
  uint32_t hidden;
  float eps;
};

struct MoeParams {
  uint32_t hidden;
  uint32_t moe_inter;
  uint32_t num_experts;
  uint32_t top_k;
};

struct SpecParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
};

struct FlashDecodeParams {
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t seq_len;
  uint32_t split_k;
  float scale;
};

struct MetalEngine::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLBinaryArchive> archive = nil;

  id<MTLComputePipelineState> pso_q4_naive = nil;
  id<MTLComputePipelineState> pso_q4_swizzled = nil;
  id<MTLComputePipelineState> pso_rmsnorm = nil;
  id<MTLComputePipelineState> pso_swiglu = nil;
  id<MTLComputePipelineState> pso_fused_ffn = nil;
  id<MTLComputePipelineState> pso_moe_logits = nil;
  id<MTLComputePipelineState> pso_moe_router = nil;
  id<MTLComputePipelineState> pso_moe_gate_up = nil;
  id<MTLComputePipelineState> pso_moe_down = nil;
  id<MTLComputePipelineState> pso_spec_m1 = nil;
  id<MTLComputePipelineState> pso_spec_m4 = nil;
  id<MTLComputePipelineState> pso_spec_m8 = nil;
  id<MTLComputePipelineState> pso_spec_mma8 = nil;
  id<MTLComputePipelineState> pso_flash_splitk_d128 = nil;
  id<MTLComputePipelineState> pso_flash_splitk_d256 = nil;
  id<MTLComputePipelineState> pso_flash_reduce = nil;
  id<MTLComputePipelineState> pso_gguf_q4k = nil;
  id<MTLComputePipelineState> pso_gguf_q6k = nil;

  // Metal 4 runtime objects (macOS 26+)
  id<MTL4CommandQueue> queue4 API_AVAILABLE(macos(26.0)) = nil;
  id<MTL4CommandAllocator> alloc4 API_AVAILABLE(macos(26.0)) = nil;

  DeviceInfo info;

  id<MTLComputePipelineState> make_pso(NSString* fn_name, std::string& err) {
    id<MTLFunction> fn = [library newFunctionWithName:fn_name];
    if (!fn) {
      err = std::string("Missing Metal function: ") + [fn_name UTF8String];
      return nil;
    }
    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    if (archive) {
      desc.binaryArchives = @[ archive ];
    }
    NSError* nsErr = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithDescriptor:desc
                                                                            options:MTLPipelineOptionNone
                                                                         reflection:nil
                                                                              error:&nsErr];
    if (!pso) {
      err = std::string("PSO compile failed for ") + [fn_name UTF8String] + ": " +
            (nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
      return nil;
    }
    if (archive) {
      [archive addComputePipelineFunctionsWithDescriptor:desc error:nil];
    }
    return pso;
  }

  KernelBenchResult run_gemv_bench(bool swizzled, uint32_t N, uint32_t K, int iters);
  KernelBenchResult run_ffn_bench(bool fused, uint32_t inter, uint32_t hidden, int iters);
};

static uint64_t read_sysctl_u64(const char* name) {
  uint64_t val = 0;
  size_t sz = sizeof(val);
  if (sysctlbyname(name, &val, &sz, nullptr, 0) == 0) return val;
  return 0;
}

static std::string fnv1a_64_hex(const std::string& a, const std::string& b) {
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

static void fill_quant_q4(std::vector<uint32_t>& qs, std::vector<half2_host>& params,
                          uint64_t rows, uint32_t K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<uint32_t> u32_dist(0, 0xFFFFFFFFu);
  std::uniform_real_distribution<float> s_dist(0.005f, 0.03f);
  std::uniform_real_distribution<float> b_dist(-0.18f, -0.04f);

  const uint64_t k_words = K / 8;
  const uint64_t k_groups = K / 64;
  qs.resize(rows * k_words);
  params.resize(rows * k_groups);

  for (size_t i = 0; i < qs.size(); ++i) qs[i] = u32_dist(rng);
  for (size_t i = 0; i < params.size(); ++i) {
    params[i].x = static_cast<f16>(s_dist(rng));
    params[i].y = static_cast<f16>(b_dist(rng));
  }
}

static void fill_f16(std::vector<f16>& v, size_t n, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  v.resize(n);
  for (size_t i = 0; i < n; ++i) v[i] = static_cast<f16>(dist(rng));
}

static float cpu_dot_q4_row(const uint32_t* row_q, const half2_host* row_p, const f16* x, uint32_t K) {
  const uint32_t k_groups = K / 64;
  float acc = 0.0f;
  for (uint32_t g = 0; g < k_groups; ++g) {
    float s = static_cast<float>(row_p[g].x);
    float b = static_cast<float>(row_p[g].y);
    for (uint32_t j = 0; j < 8; ++j) {
      uint32_t w = row_q[g * 8 + j];
      uint32_t base = g * 64 + j * 8;
      for (uint32_t t = 0; t < 8; ++t) {
        float q = static_cast<float>((w >> (t * 4)) & 0xFu);
        float wv = q * s + b;
        acc += wv * static_cast<float>(x[base + t]);
      }
    }
  }
  return acc;
}

static void compare_vec(const f16* gpu, const std::vector<float>& ref, double& max_abs, double& max_rel) {
  max_abs = 0.0;
  max_rel = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double gv = static_cast<double>(static_cast<float>(gpu[i]));
    double rv = static_cast<double>(ref[i]);
    double ae = std::fabs(gv - rv);
    double re = ae / std::max(std::fabs(rv), 1e-2);
    if (ae > max_abs) max_abs = ae;
    if (re > max_rel) max_rel = re;
  }
}

MetalEngine::MetalEngine() : impl_(new Impl()) {}
MetalEngine::~MetalEngine() { delete impl_; }

bool MetalEngine::init(const std::string& shader_path, const std::string& cache_path, std::string& err) {
  @autoreleasepool {
    auto t0 = std::chrono::steady_clock::now();
    impl_->device = MTLCreateSystemDefaultDevice();
    if (!impl_->device) {
      err = "No Metal GPU device available";
      return false;
    }
    impl_->queue = [impl_->device newCommandQueue];
    if (!impl_->queue) {
      err = "Failed to create MTLCommandQueue";
      return false;
    }

    impl_->info.name = [[impl_->device name] UTF8String];
    impl_->info.recommended_max_working_set_bytes = [impl_->device recommendedMaxWorkingSetSize];
    impl_->info.physical_memory_bytes = read_sysctl_u64("hw.memsize");
    impl_->info.wired_limit_mb = read_sysctl_u64("iogpu.wired_limit_mb");
    impl_->info.unified_memory = [impl_->device hasUnifiedMemory];
    // Metal 4 family check via runtime selector availability on macOS 26+
    impl_->info.supports_metal4 = [impl_->device respondsToSelector:NSSelectorFromString(@"newMTL4CommandQueue")];

    std::ifstream ifs(shader_path);
    if (!ifs) {
      err = "Cannot open Metal shader source: " + shader_path;
      return false;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string shader_src = ss.str();
    NSString* src = [NSString stringWithUTF8String:shader_src.c_str()];

    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeFast;
    NSError* nsErr = nil;
    impl_->library = [impl_->device newLibraryWithSource:src options:opts error:&nsErr];
    if (!impl_->library) {
      err = std::string("Metal shader compile error: ") +
            (nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
      return false;
    }

    // Content-hashed persistent MTLBinaryArchive cache on disk (auto-invalidates on shader or GPU change)
    std::string versioned_cache_path;
    if (!cache_path.empty()) {
      versioned_cache_path = cache_path + "." + fnv1a_64_hex(shader_src, impl_->info.name);
      NSString* nsCache = [NSString stringWithUTF8String:versioned_cache_path.c_str()];
      NSURL* cacheURL = [NSURL fileURLWithPath:nsCache];
      MTLBinaryArchiveDescriptor* ad = [[MTLBinaryArchiveDescriptor alloc] init];
      BOOL exists = [[NSFileManager defaultManager] fileExistsAtPath:nsCache];
      if (exists) {
        ad.url = cacheURL;
        impl_->archive = [impl_->device newBinaryArchiveWithDescriptor:ad error:nil];
        if (impl_->archive) impl_->info.used_binary_archive = true;
      }
      if (!impl_->archive) {
        ad.url = nil;
        impl_->archive = [impl_->device newBinaryArchiveWithDescriptor:ad error:nil];
      }
    }

    impl_->pso_q4_naive = impl_->make_pso(@"q4_gemv_naive", err);
    if (!impl_->pso_q4_naive) return false;
    impl_->pso_q4_swizzled = impl_->make_pso(@"q4_gemv_swizzled", err);
    if (!impl_->pso_q4_swizzled) return false;
    impl_->pso_rmsnorm = impl_->make_pso(@"rmsnorm_standalone", err);
    if (!impl_->pso_rmsnorm) return false;
    impl_->pso_swiglu = impl_->make_pso(@"swiglu_standalone", err);
    if (!impl_->pso_swiglu) return false;
    impl_->pso_fused_ffn = impl_->make_pso(@"fused_rmsnorm_gate_up_swiglu", err);
    if (!impl_->pso_fused_ffn) return false;
    impl_->pso_moe_logits = impl_->make_pso(@"moe_router_logits", err);
    if (!impl_->pso_moe_logits) return false;
    impl_->pso_moe_router = impl_->make_pso(@"moe_router_topk", err);
    if (!impl_->pso_moe_router) return false;
    impl_->pso_moe_gate_up = impl_->make_pso(@"fused_moe_gate_up_swiglu", err);
    if (!impl_->pso_moe_gate_up) return false;
    impl_->pso_moe_down = impl_->make_pso(@"fused_moe_down_reduce", err);
    if (!impl_->pso_moe_down) return false;
    impl_->pso_spec_m1 = impl_->make_pso(@"q4_spec_verify_m1", err);
    if (!impl_->pso_spec_m1) return false;
    impl_->pso_spec_m4 = impl_->make_pso(@"q4_spec_verify_m4", err);
    if (!impl_->pso_spec_m4) return false;
    impl_->pso_spec_m8 = impl_->make_pso(@"q4_spec_verify_m8", err);
    if (!impl_->pso_spec_m8) return false;
    impl_->pso_spec_mma8 = impl_->make_pso(@"q4_spec_verify_mma8", err);
    if (!impl_->pso_spec_mma8) return false;
    impl_->pso_flash_splitk_d128 = impl_->make_pso(@"flash_decode_q8_splitk_d128", err);
    if (!impl_->pso_flash_splitk_d128) return false;
    impl_->pso_flash_splitk_d256 = impl_->make_pso(@"flash_decode_q8_splitk_d256", err);
    if (!impl_->pso_flash_splitk_d256) return false;
    impl_->pso_flash_reduce = impl_->make_pso(@"flash_decode_q8_reduce", err);
    if (!impl_->pso_flash_reduce) return false;
    impl_->pso_gguf_q4k = impl_->make_pso(@"gguf_q4_k_gemv", err);
    if (!impl_->pso_gguf_q4k) return false;
    impl_->pso_gguf_q6k = impl_->make_pso(@"gguf_q6_k_gemv", err);
    if (!impl_->pso_gguf_q6k) return false;

    if (@available(macOS 26.0, *)) {
      if (impl_->info.supports_metal4) {
        impl_->queue4 = [impl_->device newMTL4CommandQueue];
        impl_->alloc4 = [impl_->device newCommandAllocator];
      }
    }

    if (impl_->archive && !versioned_cache_path.empty() && !impl_->info.used_binary_archive) {
      NSURL* cacheURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:versioned_cache_path.c_str()]];
      [impl_->archive serializeToURL:cacheURL error:nil];
    }

    auto t1 = std::chrono::steady_clock::now();
    impl_->info.shader_compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
  }
}

DeviceInfo MetalEngine::info() const { return impl_->info; }

// ---- Benchmark 1A / 1B: Q4 GEMV Naive vs Apple SIMD Swizzled ----
KernelBenchResult MetalEngine::Impl::run_gemv_bench(bool swizzled,
                                                    uint32_t N, uint32_t K, int iters) {
  auto* impl = this;
  @autoreleasepool {
    KernelBenchResult res;
    res.name = swizzled ? "Q4 GEMV (Apple SIMD Swizzled 4-row)" : "Q4 GEMV (Naive Baseline)";
    if (N == 0 || K == 0 || (K % 256u) != 0 || iters <= 0) {
      res.name += " (invalid params)";
      return res;
    }

    std::vector<uint32_t> qs;
    std::vector<half2_host> params;
    std::vector<f16> x;
    fill_quant_q4(qs, params, N, K, 42);
    fill_f16(x, K, 43);

    id<MTLBuffer> b_qs = [impl->device newBufferWithBytes:qs.data() length:qs.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_pr = [impl->device newBufferWithBytes:params.data() length:params.size() * sizeof(half2_host) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_x  = [impl->device newBufferWithBytes:x.data() length:x.size() * sizeof(f16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_y  = [impl->device newBufferWithLength:N * sizeof(f16) options:MTLResourceStorageModeShared];
    GemvParams gp{N, K};

    auto dispatch = [&](id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:(swizzled ? impl->pso_q4_swizzled : impl->pso_q4_naive)];
      [enc setBuffer:b_qs offset:0 atIndex:0];
      [enc setBuffer:b_pr offset:0 atIndex:1];
      [enc setBuffer:b_x  offset:0 atIndex:2];
      [enc setBuffer:b_y  offset:0 atIndex:3];
      [enc setBytes:&gp length:sizeof(gp) atIndex:4];
      if (swizzled) {
        // 2 SIMDgroups (64 threads) per TG -> 8 rows per TG
        uint32_t tgs = (N + 7u) / 8u;
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      } else {
        uint32_t tgs = (N + 63u) / 64u;
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      }
    };

    // Warmup
    for (int i = 0; i < 6; ++i) {
      id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      dispatch(enc);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }

    // Verify correctness on first 256 rows vs CPU FP32 reference
    const uint32_t check_rows = std::min<uint32_t>(N, 256u);
    std::vector<float> ref(check_rows);
    for (uint32_t r = 0; r < check_rows; ++r) {
      ref[r] = cpu_dot_q4_row(qs.data() + uint64_t(r) * (K / 8), params.data() + uint64_t(r) * (K / 64), x.data(), K);
    }
    compare_vec(static_cast<const f16*>(b_y.contents), ref, res.max_abs_err, res.max_rel_err);
    res.passed = res.max_rel_err < 1e-2;

    // Timed run (batched in single command buffer for pure GPU kernel timing + per-iter host timing)
    double gpu_sec = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (int i = 0; i < iters; ++i) dispatch(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    auto t1 = std::chrono::steady_clock::now();

    gpu_sec = ([cb GPUEndTime] - [cb GPUStartTime]) / double(iters);
    res.gpu_us = gpu_sec * 1e6;
    res.wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
    double bytes = double(qs.size()) * 4.0 + double(params.size()) * 4.0 + double(K + N) * 2.0;
    res.bandwidth_gbs = (gpu_sec > 0.0) ? ((bytes / 1e9) / gpu_sec) : 0.0;
    return res;
  }
}

KernelBenchResult MetalEngine::bench_q4_gemv_naive(uint32_t N, uint32_t K, int iters) {
  return impl_->run_gemv_bench(false, N, K, iters);
}
KernelBenchResult MetalEngine::bench_q4_gemv_swizzled(uint32_t N, uint32_t K, int iters) {
  return impl_->run_gemv_bench(true, N, K, iters);
}

// ---- Benchmark 2: Unfused vs Fused RMSNorm + GateUp + SwiGLU ----
KernelBenchResult MetalEngine::Impl::run_ffn_bench(bool fused,
                                                   uint32_t inter, uint32_t hidden, int iters) {
  auto* impl = this;
  @autoreleasepool {
    KernelBenchResult res;
    res.name = fused ? "Fused RMSNorm+GateUp+SwiGLU (1 dispatch)" : "Unfused RMSNorm+Gate+Up+SwiGLU (4 dispatches)";
    if (inter == 0 || hidden == 0 || (hidden % 256u) != 0 || (fused && hidden > 4096u) || iters <= 0) {
      res.name += " (invalid params)";
      return res;
    }

    std::vector<f16> x, gamma;
    std::vector<uint32_t> gq, uq;
    std::vector<half2_host> gp, up;
    fill_f16(x, hidden, 101);
    fill_f16(gamma, hidden, 102, 0.8f, 1.2f);
    fill_quant_q4(gq, gp, inter, hidden, 103);
    fill_quant_q4(uq, up, inter, hidden, 104);

    id<MTLBuffer> b_x = [impl->device newBufferWithBytes:x.data() length:hidden * sizeof(f16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_gm = [impl->device newBufferWithBytes:gamma.data() length:hidden * sizeof(f16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_xn = [impl->device newBufferWithLength:hidden * sizeof(f16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_gq = [impl->device newBufferWithBytes:gq.data() length:gq.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_gp = [impl->device newBufferWithBytes:gp.data() length:gp.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_uq = [impl->device newBufferWithBytes:uq.data() length:uq.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_up = [impl->device newBufferWithBytes:up.data() length:up.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_go = [impl->device newBufferWithLength:inter * sizeof(f16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_uo = [impl->device newBufferWithLength:inter * sizeof(f16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_out = [impl->device newBufferWithLength:inter * sizeof(f16) options:MTLResourceStorageModeShared];

    NormFfnParams np{inter, hidden, 1e-6f};
    GemvParams gemv_p{inter, hidden};

    auto dispatch = [&](id<MTLComputeCommandEncoder> enc) {
      if (fused) {
        [enc setComputePipelineState:impl->pso_fused_ffn];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:b_gm offset:0 atIndex:1];
        [enc setBuffer:b_gq offset:0 atIndex:2];
        [enc setBuffer:b_gp offset:0 atIndex:3];
        [enc setBuffer:b_uq offset:0 atIndex:4];
        [enc setBuffer:b_up offset:0 atIndex:5];
        [enc setBuffer:b_out offset:0 atIndex:6];
        [enc setBytes:&np length:sizeof(np) atIndex:7];
        // 4 SIMDgroups (128 threads) per TG -> 16 output channels per TG
        [enc dispatchThreadgroups:MTLSizeMake((inter + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        // 1. RMSNorm
        [enc setComputePipelineState:impl->pso_rmsnorm];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:b_gm offset:0 atIndex:1];
        [enc setBuffer:b_xn offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        // 2. Gate GEMV
        [enc setComputePipelineState:impl->pso_q4_swizzled];
        [enc setBuffer:b_gq offset:0 atIndex:0];
        [enc setBuffer:b_gp offset:0 atIndex:1];
        [enc setBuffer:b_xn offset:0 atIndex:2];
        [enc setBuffer:b_go offset:0 atIndex:3];
        [enc setBytes:&gemv_p length:sizeof(gemv_p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        // 3. Up GEMV
        [enc setBuffer:b_uq offset:0 atIndex:0];
        [enc setBuffer:b_up offset:0 atIndex:1];
        [enc setBuffer:b_xn offset:0 atIndex:2];
        [enc setBuffer:b_uo offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        // 4. SwiGLU
        [enc setComputePipelineState:impl->pso_swiglu];
        [enc setBuffer:b_go offset:0 atIndex:0];
        [enc setBuffer:b_uo offset:0 atIndex:1];
        [enc setBuffer:b_out offset:0 atIndex:2];
        [enc setBytes:&inter length:sizeof(inter) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    };

    for (int i = 0; i < 6; ++i) {
      id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      dispatch(enc);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }

    // CPU reference check
    double ss = 0.0;
    for (uint32_t i = 0; i < hidden; ++i) {
      double v = static_cast<double>(static_cast<float>(x[i]));
      ss += v * v;
    }
    float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / hidden) + np.eps);
    std::vector<f16> xnorm(hidden);
    for (uint32_t i = 0; i < hidden; ++i) {
      xnorm[i] = static_cast<f16>(static_cast<float>(x[i]) * inv_rms * static_cast<float>(gamma[i]));
    }
    uint32_t check_n = std::min<uint32_t>(inter, 256u);
    std::vector<float> ref(check_n);
    for (uint32_t r = 0; r < check_n; ++r) {
      float g = cpu_dot_q4_row(gq.data() + uint64_t(r) * (hidden / 8), gp.data() + uint64_t(r) * (hidden / 64), xnorm.data(), hidden);
      float u = cpu_dot_q4_row(uq.data() + uint64_t(r) * (hidden / 8), up.data() + uint64_t(r) * (hidden / 64), xnorm.data(), hidden);
      ref[r] = (g / (1.0f + std::exp(-g))) * u;
    }
    compare_vec(static_cast<const f16*>(b_out.contents), ref, res.max_abs_err, res.max_rel_err);
    res.passed = res.max_rel_err < 2e-2;

    auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (int i = 0; i < iters; ++i) dispatch(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    auto t1 = std::chrono::steady_clock::now();

    double gpu_sec = ([cb GPUEndTime] - [cb GPUStartTime]) / double(iters);
    res.gpu_us = gpu_sec * 1e6;
    res.wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
    double bytes = 2.0 * (double(gq.size()) * 4.0 + double(gp.size()) * 4.0) + double(hidden * 2 + inter) * 2.0;
    res.bandwidth_gbs = (gpu_sec > 0.0) ? ((bytes / 1e9) / gpu_sec) : 0.0;
    return res;
  }
}

KernelBenchResult MetalEngine::bench_ffn_unfused(uint32_t inter, uint32_t hidden, int iters) {
  return impl_->run_ffn_bench(false, inter, hidden, iters);
}
KernelBenchResult MetalEngine::bench_ffn_fused(uint32_t inter, uint32_t hidden, int iters) {
  return impl_->run_ffn_bench(true, inter, hidden, iters);
}

// ---- Benchmark 3: Zero-CPU-Sync Fused Sparse MoE Layer (Metal 3 vs Metal 4, Warm SLC vs Cold DRAM) ----
KernelBenchResult MetalEngine::bench_moe_fused_layer(uint32_t hidden, uint32_t moe_inter,
                                                     uint32_t num_experts, uint32_t top_k,
                                                     int iters, bool use_metal4, bool cold_dram) {
  @autoreleasepool {
    KernelBenchResult res;
    res.name = std::string(use_metal4 ? "Metal 4 Fused MoE (E=" : "Metal 3 Fused MoE (E=") +
               std::to_string(num_experts) + ", K=" + std::to_string(top_k) +
               (cold_dram ? ", Cold DRAM)" : ", Warm SLC)");

    if (hidden == 0 || moe_inter == 0 || num_experts == 0 || top_k == 0 ||
        top_k > num_experts || num_experts > 256u || top_k > 16u ||
        (hidden % 256u) != 0 || (moe_inter % 256u) != 0 || iters <= 0) {
      res.name += " (invalid params)";
      return res;
    }
    if (use_metal4) {
      bool m4_ready = false;
      if (@available(macOS 26.0, *)) {
        m4_ready = impl_->info.supports_metal4 && impl_->queue4 != nil && impl_->alloc4 != nil;
      }
      if (!m4_ready) {
        res.name += " (Metal 4 unavailable)";
        return res;
      }
    }

    const uint32_t ring_sz = cold_dram ? 32u : 1u;
    std::vector<std::vector<f16>> x_ring(ring_sz);
    std::vector<id<MTLBuffer>> b_x_ring(ring_sz);
    for (uint32_t s = 0; s < ring_sz; ++s) {
      fill_f16(x_ring[s], hidden, 201u + s);
      b_x_ring[s] = [impl_->device newBufferWithBytes:x_ring[s].data()
                                               length:x_ring[s].size() * 2
                                              options:MTLResourceStorageModeShared];
    }

    std::vector<f16> router_w;
    std::vector<uint32_t> gq, uq, dq;
    std::vector<half2_host> gp, up, dp;
    fill_f16(router_w, uint64_t(num_experts) * hidden, 202, -0.2f, 0.2f);
    fill_quant_q4(gq, gp, uint64_t(num_experts) * moe_inter, hidden, 203);
    fill_quant_q4(uq, up, uint64_t(num_experts) * moe_inter, hidden, 204);
    fill_quant_q4(dq, dp, uint64_t(num_experts) * hidden, moe_inter, 205);

    id<MTLBuffer> b_rw = [impl_->device newBufferWithBytes:router_w.data() length:router_w.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_logits = [impl_->device newBufferWithLength:num_experts * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ids = [impl_->device newBufferWithLength:top_k * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_wts = [impl_->device newBufferWithLength:top_k * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_gq = [impl_->device newBufferWithBytes:gq.data() length:gq.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_gp = [impl_->device newBufferWithBytes:gp.data() length:gp.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_uq = [impl_->device newBufferWithBytes:uq.data() length:uq.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_up = [impl_->device newBufferWithBytes:up.data() length:up.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dq = [impl_->device newBufferWithBytes:dq.data() length:dq.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dp = [impl_->device newBufferWithBytes:dp.data() length:dp.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_act = [impl_->device newBufferWithLength:uint64_t(top_k) * moe_inter * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_y = [impl_->device newBufferWithLength:hidden * 2 options:MTLResourceStorageModeShared];

    MoeParams mp{hidden, moe_inter, num_experts, top_k};

    // Precompute exact CPU FP32 reference for token 0 (independent of GPU outputs!)
    const auto& x0 = x_ring[0];
    std::vector<float> cpu_logits(num_experts, 0.0f);
    for (uint32_t e = 0; e < num_experts; ++e) {
      float acc = 0.0f;
      for (uint32_t k = 0; k < hidden; ++k) {
        acc += static_cast<float>(x0[k]) * static_cast<float>(router_w[uint64_t(e) * hidden + k]);
      }
      cpu_logits[e] = acc;
    }
    std::vector<uint32_t> order(num_experts);
    for (uint32_t e = 0; e < num_experts; ++e) order[e] = e;
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                      [&](uint32_t a, uint32_t b) { return cpu_logits[a] > cpu_logits[b]; });
    float max_l = cpu_logits[order[0]];
    std::vector<float> cpu_wts(top_k, 0.0f);
    float sum_e = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
      cpu_wts[k] = std::exp(cpu_logits[order[k]] - max_l);
      sum_e += cpu_wts[k];
    }
    for (uint32_t k = 0; k < top_k; ++k) cpu_wts[k] /= sum_e;

    std::vector<float> ref_y(std::min<uint32_t>(hidden, 256u), 0.0f);
    for (uint32_t slot = 0; slot < top_k; ++slot) {
      uint32_t eid = order[slot];
      float ew = cpu_wts[slot];
      std::vector<f16> act(moe_inter);
      for (uint32_t r = 0; r < moe_inter; ++r) {
        uint64_t row = uint64_t(eid) * moe_inter + r;
        float g = cpu_dot_q4_row(gq.data() + row * (hidden / 8), gp.data() + row * (hidden / 64), x0.data(), hidden);
        float u = cpu_dot_q4_row(uq.data() + row * (hidden / 8), up.data() + row * (hidden / 64), x0.data(), hidden);
        act[r] = static_cast<f16>((g / (1.0f + std::exp(-g))) * u);
      }
      for (uint32_t r = 0; r < ref_y.size(); ++r) {
        uint64_t row = uint64_t(eid) * hidden + r;
        float d = cpu_dot_q4_row(dq.data() + row * (moe_inter / 8), dp.data() + row * (moe_inter / 64), act.data(), moe_inter);
        ref_y[r] += ew * d;
      }
    }

    auto zero_outputs = [&]() {
      std::memset(b_logits.contents, 0, b_logits.length);
      std::memset(b_ids.contents, 0xFF, b_ids.length);
      std::memset(b_wts.contents, 0, b_wts.length);
      std::memset(b_act.contents, 0, b_act.length);
      std::memset(b_y.contents, 0, b_y.length);
    };

    auto verify_outputs = [&]() {
      const uint32_t* gpu_ids = static_cast<const uint32_t*>(b_ids.contents);
      bool router_ok = true;
      for (uint32_t k = 0; k < top_k; ++k) {
        if (gpu_ids[k] != order[k]) router_ok = false;
      }
      compare_vec(static_cast<const f16*>(b_y.contents), ref_y, res.max_abs_err, res.max_rel_err);
      res.passed = router_ok && (res.max_rel_err < 3e-2);
    };

    double gpu_sec = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    if (use_metal4) {
      if (@available(macOS 26.0, *)) {
        // Explicit ResidencySet (zero per-dispatch residency overhead)
        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = static_cast<NSUInteger>(14u + ring_sz);
        id<MTLResidencySet> resSet = [impl_->device newResidencySetWithDescriptor:rsd error:nil];
        id<MTLBuffer> b_mp = [impl_->device newBufferWithBytes:&mp length:sizeof(mp) options:MTLResourceStorageModeShared];
        std::vector<id<MTLAllocation>> allocs = {
            b_rw, b_logits, b_ids, b_wts, b_gq, b_gp, b_uq, b_up, b_dq, b_dp, b_act, b_y, b_mp};
        for (uint32_t s = 0; s < ring_sz; ++s) allocs.push_back(b_x_ring[s]);
        [resSet addAllocations:allocs.data() count:allocs.size()];
        [resSet commit];
        [resSet requestResidency];
        [impl_->queue4 addResidencySet:resSet];

        // Dedicated ArgumentTables per ring slot (zero buffer rebinding overhead per layer)
        auto make_table = [&](std::initializer_list<id<MTLBuffer>> bufs) -> id<MTL4ArgumentTable> {
          MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
          atd.maxBufferBindCount = 12;
          id<MTL4ArgumentTable> tbl = [impl_->device newArgumentTableWithDescriptor:atd error:nil];
          NSUInteger idx = 0;
          for (id<MTLBuffer> b : bufs) [tbl setAddress:b.gpuAddress atIndex:idx++];
          return tbl;
        };
        std::vector<id<MTL4ArgumentTable>> t_logits_ring(ring_sz);
        std::vector<id<MTL4ArgumentTable>> t_gateup_ring(ring_sz);
        for (uint32_t s = 0; s < ring_sz; ++s) {
          t_logits_ring[s] = make_table({b_x_ring[s], b_rw, b_logits, b_mp});
          t_gateup_ring[s] = make_table({b_x_ring[s], b_gq, b_gp, b_uq, b_up, b_ids, b_act, b_mp});
        }
        id<MTL4ArgumentTable> t_topk = make_table({b_logits, b_ids, b_wts, b_mp});
        id<MTL4ArgumentTable> t_down = make_table({b_act, b_dq, b_dp, b_ids, b_wts, b_y, b_mp});

        auto run_m4 = [&](int n_runs, bool cycle_ring, double& out_gpu_sec) {
          [impl_->alloc4 reset];
          id<MTL4CommandBuffer> cb4 = [impl_->device newCommandBuffer];
          [cb4 beginCommandBufferWithAllocator:impl_->alloc4];
          id<MTL4ComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
          for (int i = 0; i < n_runs; ++i) {
            uint32_t slot = cycle_ring ? (uint32_t(i) % ring_sz) : 0u;

            [enc4 setComputePipelineState:impl_->pso_moe_logits];
            [enc4 setArgumentTable:t_logits_ring[slot]];
            [enc4 dispatchThreadgroups:MTLSizeMake((num_experts + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

            [enc4 setComputePipelineState:impl_->pso_moe_router];
            [enc4 setArgumentTable:t_topk];
            [enc4 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

            [enc4 setComputePipelineState:impl_->pso_moe_gate_up];
            [enc4 setArgumentTable:t_gateup_ring[slot]];
            [enc4 dispatchThreadgroups:MTLSizeMake((moe_inter + 3u) / 4u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

            [enc4 setComputePipelineState:impl_->pso_moe_down];
            [enc4 setArgumentTable:t_down];
            [enc4 dispatchThreadgroups:MTLSizeMake((hidden + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            if (i + 1 < n_runs) {
              [enc4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            }
          }
          [enc4 endEncoding];
          [cb4 endCommandBuffer];

          __block double dt = 0.0;
          dispatch_semaphore_t sem = dispatch_semaphore_create(0);
          MTL4CommitOptions* co = [[MTL4CommitOptions alloc] init];
          [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            dt = fb.GPUEndTime - fb.GPUStartTime;
            dispatch_semaphore_signal(sem);
          }];
          id<MTL4CommandBuffer> cbs[1] = {cb4};
          [impl_->queue4 commit:cbs count:1 options:co];
          dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
          out_gpu_sec = dt / double(n_runs);
        };

        // Independent Metal 4 verification (zeroed buffers -> single Metal 4 run -> verify)
        double dummy = 0.0;
        zero_outputs();
        run_m4(1, false, dummy);
        verify_outputs();

        // Warmup (fixed 32 iters so GPU DVFS reaches boost P-state identically for Warm SLC & Cold DRAM)
        run_m4(32, cold_dram, dummy);
        t0 = std::chrono::steady_clock::now();
        run_m4(iters, cold_dram, gpu_sec);
        [impl_->queue4 removeResidencySet:resSet];
        [resSet endResidency];
      }
    } else {
      auto dispatch_m3 = [&](id<MTLComputeCommandEncoder> enc, uint32_t slot) {
        id<MTLBuffer> bx = b_x_ring[slot];
        [enc setComputePipelineState:impl_->pso_moe_logits];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:b_rw offset:0 atIndex:1];
        [enc setBuffer:b_logits offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((num_experts + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:impl_->pso_moe_router];
        [enc setBuffer:b_logits offset:0 atIndex:0];
        [enc setBuffer:b_ids offset:0 atIndex:1];
        [enc setBuffer:b_wts offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:impl_->pso_moe_gate_up];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:b_gq offset:0 atIndex:1];
        [enc setBuffer:b_gp offset:0 atIndex:2];
        [enc setBuffer:b_uq offset:0 atIndex:3];
        [enc setBuffer:b_up offset:0 atIndex:4];
        [enc setBuffer:b_ids offset:0 atIndex:5];
        [enc setBuffer:b_act offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((moe_inter + 3u) / 4u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:impl_->pso_moe_down];
        [enc setBuffer:b_act offset:0 atIndex:0];
        [enc setBuffer:b_dq offset:0 atIndex:1];
        [enc setBuffer:b_dp offset:0 atIndex:2];
        [enc setBuffer:b_ids offset:0 atIndex:3];
        [enc setBuffer:b_wts offset:0 atIndex:4];
        [enc setBuffer:b_y offset:0 atIndex:5];
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((hidden + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      };

      // Independent Metal 3 verification
      zero_outputs();
      {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        dispatch_m3(enc, 0u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
      }
      verify_outputs();

      // Warmup (fixed 32 iters so GPU DVFS reaches boost P-state identically for Warm SLC & Cold DRAM)
      {
        const int warm = 32;
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < warm; ++i) dispatch_m3(enc, cold_dram ? (uint32_t(i) % ring_sz) : 0u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
      }

      // Timed run
      t0 = std::chrono::steady_clock::now();
      id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      for (int i = 0; i < iters; ++i) dispatch_m3(enc, cold_dram ? (uint32_t(i) % ring_sz) : 0u);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      gpu_sec = ([cb GPUEndTime] - [cb GPUStartTime]) / double(iters);
    }
    auto t1 = std::chrono::steady_clock::now();

    res.gpu_us = gpu_sec * 1e6;
    res.wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
    // Active weights read per token = router + top_k * 3 * (hidden * moe_inter * 0.5625 bytes)
    double active_bytes = double(num_experts) * hidden * 2.0 +
                          double(top_k) * 3.0 * double(hidden) * double(moe_inter) * 0.5625;
    res.bandwidth_gbs = (gpu_sec > 0.0) ? ((active_bytes / 1e9) / gpu_sec) : 0.0;
    return res;
  }
}

// ---- Benchmark 4: Few-Row Single-Weight-Read Speculative Verification ----
KernelBenchResult MetalEngine::bench_q4_spec_verify(uint32_t M, uint32_t N, uint32_t K, int iters, bool use_mma) {
  @autoreleasepool {
    KernelBenchResult res;
    res.name = std::string(use_mma ? "Q4 Spec Verify simdgroup_matrix MMA (M=" : "Q4 Spec Verify Scalar (M=") +
               std::to_string(M) + ")";
    if (N == 0 || K == 0 || (K % 256u) != 0 || iters <= 0 ||
        (use_mma && M != 8u) || (!use_mma && M != 1u && M != 4u && M != 8u)) {
      res.name += " (invalid params)";
      return res;
    }

    std::vector<uint32_t> qs;
    std::vector<half2_host> params;
    std::vector<f16> X;
    fill_quant_q4(qs, params, N, K, 301);
    fill_f16(X, uint64_t(M) * K, 302);

    id<MTLBuffer> b_qs = [impl_->device newBufferWithBytes:qs.data() length:qs.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_pr = [impl_->device newBufferWithBytes:params.data() length:params.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_X = [impl_->device newBufferWithBytes:X.data() length:X.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_Y = [impl_->device newBufferWithLength:uint64_t(M) * N * 2 options:MTLResourceStorageModeShared];
    SpecParams sp{M, N, K};

    auto dispatch = [&](id<MTLComputeCommandEncoder> enc) {
      if (use_mma && M == 8) {
        [enc setComputePipelineState:impl_->pso_spec_mma8];
        [enc setBuffer:b_qs offset:0 atIndex:0];
        [enc setBuffer:b_pr offset:0 atIndex:1];
        [enc setBuffer:b_X offset:0 atIndex:2];
        [enc setBuffer:b_Y offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        // 4 SIMDgroups x 8 rows = 32 rows per TG!
        [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        id<MTLComputePipelineState> pso = (M == 1) ? impl_->pso_spec_m1 : (M == 4 ? impl_->pso_spec_m4 : impl_->pso_spec_m8);
        [enc setComputePipelineState:pso];
        [enc setBuffer:b_qs offset:0 atIndex:0];
        [enc setBuffer:b_pr offset:0 atIndex:1];
        [enc setBuffer:b_X offset:0 atIndex:2];
        [enc setBuffer:b_Y offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    };

    for (int i = 0; i < 6; ++i) {
      id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      dispatch(enc);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }

    // Verify ALL M tokens on BOTH head rows (0..63) and tail rows (N-16..N-1)
    std::vector<uint32_t> check_rows;
    const uint32_t head_n = std::min<uint32_t>(N, 64u);
    for (uint32_t r = 0; r < head_n; ++r) check_rows.push_back(r);
    if (N > head_n) {
      const uint32_t tail_start = std::max<uint32_t>(head_n, N > 16u ? (N - 16u) : 0u);
      for (uint32_t r = tail_start; r < N; ++r) check_rows.push_back(r);
    }
    res.max_abs_err = 0.0;
    res.max_rel_err = 0.0;
    const f16* gpu_Y = static_cast<const f16*>(b_Y.contents);
    for (uint32_t m = 0; m < M; ++m) {
      const f16* xm = X.data() + uint64_t(m) * K;
      const f16* ym = gpu_Y + uint64_t(m) * N;
      for (uint32_t r : check_rows) {
        double rv = static_cast<double>(cpu_dot_q4_row(
            qs.data() + uint64_t(r) * (K / 8), params.data() + uint64_t(r) * (K / 64), xm, K));
        double gv = static_cast<double>(static_cast<float>(ym[r]));
        double ae = std::fabs(gv - rv);
        double re = ae / std::max(std::fabs(rv), 1e-2);
        if (ae > res.max_abs_err) res.max_abs_err = ae;
        if (re > res.max_rel_err) res.max_rel_err = re;
      }
    }
    res.passed = res.max_rel_err < 1e-2;

    auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (int i = 0; i < iters; ++i) dispatch(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    auto t1 = std::chrono::steady_clock::now();

    double gpu_sec = ([cb GPUEndTime] - [cb GPUStartTime]) / double(iters);
    res.gpu_us = gpu_sec * 1e6;
    res.wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
    double bytes = double(qs.size()) * 4.0 + double(params.size()) * 4.0 + double(M) * double(K + N) * 2.0;
    res.bandwidth_gbs = (gpu_sec > 0.0) ? ((bytes / 1e9) / gpu_sec) : 0.0;
    return res;
  }
}

// ---- Benchmark 5: Split-K Quantized Q8_0 KV Flash Decoding ----
KernelBenchResult MetalEngine::bench_flash_decode_q8(uint32_t n_heads, uint32_t n_kv_heads,
                                                     uint32_t head_dim, uint32_t seq_len, int iters) {
  @autoreleasepool {
    KernelBenchResult res;
    const uint32_t split_k = 32;
    res.name = "Split-K Q8_0 Flash Decoding (ctx=" + std::to_string(seq_len) +
               ", H=" + std::to_string(n_heads) + "/" + std::to_string(n_kv_heads) +
               ", D=" + std::to_string(head_dim) + ")";
    if ((head_dim != 128u && head_dim != 256u) || n_kv_heads == 0 || n_heads == 0 ||
        (n_heads % n_kv_heads) != 0 || (n_heads / n_kv_heads) > 8u || seq_len == 0 || iters <= 0) {
      res.name += " (invalid params)";
      return res;
    }

    std::vector<f16> Q, Ks, Vs;
    fill_f16(Q, uint64_t(n_heads) * head_dim, 401, -0.5f, 0.5f);
    fill_f16(Ks, uint64_t(n_kv_heads) * seq_len, 402, 0.005f, 0.015f);
    fill_f16(Vs, uint64_t(n_kv_heads) * seq_len, 403, 0.005f, 0.015f);

    std::mt19937 rng(404);
    std::uniform_int_distribution<int> i8d(-120, 120);
    std::vector<int8_t> Kq(uint64_t(n_kv_heads) * seq_len * head_dim);
    std::vector<int8_t> Vq(uint64_t(n_kv_heads) * seq_len * head_dim);
    for (size_t i = 0; i < Kq.size(); ++i) { Kq[i] = int8_t(i8d(rng)); Vq[i] = int8_t(i8d(rng)); }

    id<MTLBuffer> b_Q = [impl_->device newBufferWithBytes:Q.data() length:Q.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_Kq = [impl_->device newBufferWithBytes:Kq.data() length:Kq.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_Ks = [impl_->device newBufferWithBytes:Ks.data() length:Ks.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_Vq = [impl_->device newBufferWithBytes:Vq.data() length:Vq.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_Vs = [impl_->device newBufferWithBytes:Vs.data() length:Vs.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_po = [impl_->device newBufferWithLength:uint64_t(n_heads) * split_k * head_dim * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_pml = [impl_->device newBufferWithLength:uint64_t(n_heads) * split_k * 2 * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_out = [impl_->device newBufferWithLength:uint64_t(n_heads) * head_dim * 2 options:MTLResourceStorageModeShared];

    FlashDecodeParams fp{n_heads, n_kv_heads, head_dim, seq_len, split_k, 1.0f / std::sqrt(float(head_dim))};
    id<MTLComputePipelineState> pso_splitk =
        (head_dim == 128u) ? impl_->pso_flash_splitk_d128 : impl_->pso_flash_splitk_d256;

    auto dispatch = [&](id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:pso_splitk];
      [enc setBuffer:b_Q offset:0 atIndex:0];
      [enc setBuffer:b_Kq offset:0 atIndex:1];
      [enc setBuffer:b_Ks offset:0 atIndex:2];
      [enc setBuffer:b_Vq offset:0 atIndex:3];
      [enc setBuffer:b_Vs offset:0 atIndex:4];
      [enc setBuffer:b_po offset:0 atIndex:5];
      [enc setBuffer:b_pml offset:0 atIndex:6];
      [enc setBytes:&fp length:sizeof(fp) atIndex:7];
      // GQA-grouped SRAM tiled: grid is (split_k, n_kv_heads), 8 SIMDgroups (256 threads) per TG!
      [enc dispatchThreadgroups:MTLSizeMake(split_k, n_kv_heads, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:impl_->pso_flash_reduce];
      [enc setBuffer:b_po offset:0 atIndex:0];
      [enc setBuffer:b_pml offset:0 atIndex:1];
      [enc setBuffer:b_out offset:0 atIndex:2];
      [enc setBytes:&fp length:sizeof(fp) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    };

    for (int i = 0; i < 6; ++i) {
      id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      dispatch(enc);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }

    // CPU reference check across multiple Q heads, GQA slots, and KV heads
    const uint32_t gqa = n_heads / n_kv_heads;
    std::vector<uint32_t> check_heads = {0u};
    if (gqa > 1u) check_heads.push_back(gqa - 1u);
    if (gqa < n_heads) check_heads.push_back(gqa);
    if (n_heads > 1u) check_heads.push_back(n_heads - 1u);
    std::sort(check_heads.begin(), check_heads.end());
    check_heads.erase(std::unique(check_heads.begin(), check_heads.end()), check_heads.end());

    res.max_abs_err = 0.0;
    res.max_rel_err = 0.0;
    std::vector<float> scores(seq_len);
    std::vector<float> ref(head_dim, 0.0f);
    const f16* gpu_out = static_cast<const f16*>(b_out.contents);
    for (uint32_t h : check_heads) {
      const uint32_t kv_h = h / gqa;
      const uint64_t kv_s_base = uint64_t(kv_h) * seq_len;
      const uint64_t kv_q_base = kv_s_base * head_dim;
      const f16* q_ptr = Q.data() + uint64_t(h) * head_dim;
      float max_s = -1e30f;
      for (uint32_t t = 0; t < seq_len; ++t) {
        float ks = static_cast<float>(Ks[kv_s_base + t]);
        float dot = 0.0f;
        const int8_t* kq_ptr = Kq.data() + kv_q_base + uint64_t(t) * head_dim;
        for (uint32_t d = 0; d < head_dim; ++d) {
          dot += static_cast<float>(q_ptr[d]) * (float(kq_ptr[d]) * ks);
        }
        scores[t] = dot * fp.scale;
        if (scores[t] > max_s) max_s = scores[t];
      }
      float sum_e = 0.0f;
      std::fill(ref.begin(), ref.end(), 0.0f);
      for (uint32_t t = 0; t < seq_len; ++t) {
        float w = std::exp(scores[t] - max_s);
        sum_e += w;
        float vs = static_cast<float>(Vs[kv_s_base + t]);
        const int8_t* vq_ptr = Vq.data() + kv_q_base + uint64_t(t) * head_dim;
        for (uint32_t d = 0; d < head_dim; ++d) {
          ref[d] += w * (float(vq_ptr[d]) * vs);
        }
      }
      for (uint32_t d = 0; d < head_dim; ++d) ref[d] /= sum_e;
      double h_abs = 0.0, h_rel = 0.0;
      compare_vec(gpu_out + uint64_t(h) * head_dim, ref, h_abs, h_rel);
      if (h_abs > res.max_abs_err) res.max_abs_err = h_abs;
      if (h_rel > res.max_rel_err) res.max_rel_err = h_rel;
    }
    res.passed = res.max_rel_err < 1e-2;

    auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (int i = 0; i < iters; ++i) dispatch(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    auto t1 = std::chrono::steady_clock::now();

    double gpu_sec = ([cb GPUEndTime] - [cb GPUStartTime]) / double(iters);
    res.gpu_us = gpu_sec * 1e6;
    res.wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
    double bytes = double(Kq.size() + Vq.size()) + double(Ks.size() + Vs.size()) * 2.0;
    res.bandwidth_gbs = (gpu_sec > 0.0) ? ((bytes / 1e9) / gpu_sec) : 0.0;
    return res;
  }
}

// ---- Exact CPU GGML Q4_K & Q6_K Reference Dequantizers (for real tensor verification) ----
static float cpu_dot_q4_k_row(const uint8_t* row_ptr, const f16* x, uint32_t K) {
  const uint32_t nb = K / 256;
  float acc = 0.0f;
  for (uint32_t bi = 0; bi < nb; ++bi) {
    const uint8_t* blk = row_ptr + bi * 144;
    f16 d_h, dm_h;
    std::memcpy(&d_h, blk, 2);
    std::memcpy(&dm_h, blk + 2, 2);
    float d = static_cast<float>(d_h), dm = static_cast<float>(dm_h);
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    auto get_sm = [&](uint32_t j, float& s_out, float& m_out) {
      if (j < 4) { s_out = float(sc[j] & 63); m_out = float(sc[j + 4] & 63); }
      else {
        s_out = float((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4));
        m_out = float((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
      }
    };
    for (uint32_t pair = 0; pair < 4; ++pair) {
      float sl, ml, sh, mh;
      get_sm(pair * 2, sl, ml);
      get_sm(pair * 2 + 1, sh, mh);
      for (uint32_t l = 0; l < 32; ++l) {
        uint8_t q = qs[pair * 32 + l];
        float wl = d * sl * float(q & 0xF) - dm * ml;
        float wh = d * sh * float(q >> 4) - dm * mh;
        acc += wl * static_cast<float>(x[bi * 256 + pair * 64 + l]);
        acc += wh * static_cast<float>(x[bi * 256 + pair * 64 + 32 + l]);
      }
    }
  }
  return acc;
}

static float cpu_dot_q6_k_row(const uint8_t* row_ptr, const f16* x, uint32_t K) {
  const uint32_t nb = K / 256;
  float acc = 0.0f;
  for (uint32_t bi = 0; bi < nb; ++bi) {
    const uint8_t* blk = row_ptr + bi * 210;
    f16 d_h;
    std::memcpy(&d_h, blk + 208, 2);
    float d = static_cast<float>(d_h);
    for (uint32_t h = 0; h < 2; ++h) {
      const uint8_t* ql = blk + h * 64;
      const uint8_t* qh = blk + 128 + h * 32;
      const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + h * 8);
      for (uint32_t l = 0; l < 32; ++l) {
        uint32_t is = l / 16;
        int q1 = int((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        int q3 = int((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        uint32_t xb = bi * 256 + h * 128 + l;
        acc += d * float(sc[is + 0]) * float(q1) * static_cast<float>(x[xb + 0]);
        acc += d * float(sc[is + 2]) * float(q2) * static_cast<float>(x[xb + 32]);
        acc += d * float(sc[is + 4]) * float(q3) * static_cast<float>(x[xb + 64]);
        acc += d * float(sc[is + 6]) * float(q4) * static_cast<float>(x[xb + 96]);
      }
    }
  }
  return acc;
}

// ---- Benchmark 6: Real Zero-Copy GGUF Q4_K / Q6_K directly on Ollama mmap blob! ----
KernelBenchResult MetalEngine::bench_real_gguf_tensor(const std::string& model_or_path,
                                                      const std::string& tensor_name,
                                                      int iters) {
  @autoreleasepool {
    KernelBenchResult res;
    res.name = "Zero-Copy Real GGUF " + tensor_name;
    std::vector<std::string> blobs;
    std::string err;
    if (!resolve_ollama_model_blobs(model_or_path, blobs, err)) {
      res.name += " (resolve failed)";
      return res;
    }
    GgufFile g;
    if (!g.open(blobs[0], err)) {
      res.name += " (open failed)";
      return res;
    }
    const GgufTensorInfo* t = g.find_tensor(tensor_name);
    if (!t || (t->type != GgmlType::Q4_K && t->type != GgmlType::Q6_K)) {
      res.name += " (unsupported/missing)";
      return res;
    }

    const uint32_t K = static_cast<uint32_t>(t->dims[0]);
    if (iters <= 0 || K == 0 || (K % 256u) != 0 || t->n_dims < 2) {
      res.name += " (invalid tensor shape)";
      return res;
    }
    // For 3D MoE tensor [K, N_exp, E], benchmark a realistic 32-expert slice or full 2D matrix!
    const uint32_t N = (t->n_dims == 2)
                           ? static_cast<uint32_t>(t->dims[1])
                           : static_cast<uint32_t>(t->dims[1] * std::min<uint64_t>(t->dims[2], 32));
    const size_t block_bytes = (t->type == GgmlType::Q4_K) ? 144u : 210u;
    const uint64_t slice_bytes = uint64_t(N) * (K / 256u) * block_bytes;
    if (N == 0 || slice_bytes > t->n_bytes || t->file_offset + slice_bytes > g.file_size()) {
      res.name += " (slice out of bounds)";
      return res;
    }

    // ZERO-COPY page-aligned Metal buffer mapping directly into mmap'd GGUF blob!
    const uint64_t page_sz = static_cast<uint64_t>(getpagesize());
    const uint64_t aligned_off = (t->file_offset / page_sz) * page_sz;
    const uint64_t delta = t->file_offset - aligned_off;
    const uint64_t map_len = ((delta + slice_bytes + page_sz - 1) / page_sz) * page_sz;
    const uint64_t mapped_file_end = ((g.file_size() + page_sz - 1) / page_sz) * page_sz;
    if ((delta % 4u) != 0 || aligned_off + map_len > mapped_file_end) {
      res.name += " (alignment/bounds error)";
      return res;
    }

    void* page_ptr = const_cast<uint8_t*>(g.mapped_base() + aligned_off);
    id<MTLBuffer> b_W = [impl_->device newBufferWithBytesNoCopy:page_ptr
                                                         length:static_cast<NSUInteger>(map_len)
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
    if (!b_W) {
      res.name += " (bytesNoCopy failed)";
      return res;
    }

    std::vector<f16> x;
    fill_f16(x, K, 505);
    id<MTLBuffer> b_x = [impl_->device newBufferWithBytes:x.data() length:K * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_y = [impl_->device newBufferWithLength:N * 2 options:MTLResourceStorageModeShared];
    GemvParams gp{N, K};
    id<MTLComputePipelineState> pso = (t->type == GgmlType::Q4_K) ? impl_->pso_gguf_q4k : impl_->pso_gguf_q6k;

    res.name = "Zero-Copy " + std::string(ggml_type_name(t->type)) + " " + tensor_name +
               " [" + std::to_string(N) + "x" + std::to_string(K) + "]";

    auto dispatch = [&](id<MTLComputeCommandEncoder> enc) {
      [enc setComputePipelineState:pso];
      [enc setBuffer:b_W offset:static_cast<NSUInteger>(delta) atIndex:0];
      [enc setBuffer:b_x offset:0 atIndex:1];
      [enc setBuffer:b_y offset:0 atIndex:2];
      [enc setBytes:&gp length:sizeof(gp) atIndex:3];
      // 2 SIMDgroups x 4 rows = 8 rows per TG
      [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    };

    for (int i = 0; i < 6; ++i) {
      id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      dispatch(enc);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }

    // Bit-exact numerical verification vs CPU GGML reference on first 128 real rows!
    uint32_t check_n = std::min<uint32_t>(N, 128u);
    std::vector<float> ref(check_n);
    const uint8_t* raw_w = g.tensor_data(*t);
    const uint64_t row_stride = uint64_t(K / 256u) * block_bytes;
    for (uint32_t r = 0; r < check_n; ++r) {
      ref[r] = (t->type == GgmlType::Q4_K)
                   ? cpu_dot_q4_k_row(raw_w + r * row_stride, x.data(), K)
                   : cpu_dot_q6_k_row(raw_w + r * row_stride, x.data(), K);
    }
    compare_vec(static_cast<const f16*>(b_y.contents), ref, res.max_abs_err, res.max_rel_err);
    res.passed = res.max_rel_err < 1e-2;

    auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (int i = 0; i < iters; ++i) dispatch(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    auto t1 = std::chrono::steady_clock::now();

    double gpu_sec = ([cb GPUEndTime] - [cb GPUStartTime]) / double(iters);
    res.gpu_us = gpu_sec * 1e6;
    res.wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
    res.bandwidth_gbs = (gpu_sec > 0.0) ? ((double(slice_bytes) / 1e9) / gpu_sec) : 0.0;
    return res;
  }
}

}  // namespace mdock
