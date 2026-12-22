#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace mdock {

struct DeviceInfo {
  std::string name;
  uint64_t recommended_max_working_set_bytes = 0;
  uint64_t physical_memory_bytes = 0;
  uint64_t wired_limit_mb = 0;
  bool unified_memory = false;
  bool supports_metal4 = false;
  bool used_binary_archive = false;
  double shader_compile_ms = 0.0;
};

struct KernelBenchResult {
  std::string name;
  double gpu_us = 0.0;       // hardware GPU execution time (us)
  double wall_us = 0.0;      // host-to-host wall time (us)
  double bandwidth_gbs = 0.0;// effective memory bandwidth (GB/s)
  double max_abs_err = 0.0;  // numerical max abs error vs CPU FP32 ref
  double max_rel_err = 0.0;  // numerical max rel error vs CPU FP32 ref
  bool passed = false;
};

class MetalEngine {
 public:
  MetalEngine();
  ~MetalEngine();
  MetalEngine(const MetalEngine&) = delete;
  MetalEngine& operator=(const MetalEngine&) = delete;

  bool init(const std::string& shader_path, const std::string& cache_path, std::string& err);
  DeviceInfo info() const;

  // 1. Naive vs Apple SIMD-Swizzled Affine-Q4 GEMV (group_size=64)
  KernelBenchResult bench_q4_gemv_naive(uint32_t N, uint32_t K, int iters);
  KernelBenchResult bench_q4_gemv_swizzled(uint32_t N, uint32_t K, int iters);

  // 2. Unfused (RMSNorm + Gate + Up + SwiGLU = 4 dispatches) vs Single-Pass Fused SRAM Kernel
  KernelBenchResult bench_ffn_unfused(uint32_t inter, uint32_t hidden, int iters);
  KernelBenchResult bench_ffn_fused(uint32_t inter, uint32_t hidden, int iters);

  // 3. Zero-CPU-Sync Fused Sparse MoE (Metal 3 vs Metal 4 explicit-barrier residency pipeline)
  //    cold_dram=true cycles 32 distinct input tokens so the router activates ~160+ unique experts (>250 MB >> SLC)
  KernelBenchResult bench_moe_fused_layer(uint32_t hidden, uint32_t moe_inter, uint32_t num_experts, uint32_t top_k, int iters, bool use_metal4 = false, bool cold_dram = false);

  // 4. Few-Row Single-Weight-Read Speculative Verification (M = 1, 4, 8 scalar + M = 8 simdgroup_matrix MMA)
  KernelBenchResult bench_q4_spec_verify(uint32_t M, uint32_t N, uint32_t K, int iters, bool use_mma = false);

  // 5. Split-K Paged Q8_0 KV Cache Flash Decoding (long-context GQA saturating all GPU cores)
  KernelBenchResult bench_flash_decode_q8(uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t seq_len, int iters);

  // 6. Real Zero-Copy GGUF Q4_K & Q6_K Kernels directly on mmap'd Ollama model tensors!
  KernelBenchResult bench_real_gguf_tensor(const std::string& model_or_path, const std::string& tensor_name, int iters);

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace mdock
