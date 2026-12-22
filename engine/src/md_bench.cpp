#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "md_metal.h"

static void print_row(const mdock::KernelBenchResult& r) {
  std::printf("%-58s | %8.1f us | %6.1f GB/s | err=%.2e | %s\n",
              r.name.c_str(), r.gpu_us, r.bandwidth_gbs, r.max_rel_err,
              r.passed ? "PASS" : "FAIL");
}

int main(int argc, char** argv) {
  std::string shader_path = argc > 1 ? argv[1] : "engine/metal/md_kernels.metal";
  std::string cache_path = argc > 2 ? argv[2] : "build/engine/md_kernels.binarchive";
  std::string gguf_target = argc > 3 ? argv[3] : "qwen4:35b-a3b-q4_K_M";

  mdock::MetalEngine engine;
  std::string err;
  if (!engine.init(shader_path, cache_path, err)) {
    std::fprintf(stderr, "Init failed: %s\n", err.c_str());
    return 1;
  }

  auto info = engine.info();
  std::printf("=== ModelDock Native Metal 4 Engine — Phase 1 Real-Silicon Benchmark ===\n");
  std::printf("GPU Device        : %s (Unified=%s, Metal4=%s)\n",
              info.name.c_str(), info.unified_memory ? "yes" : "no", info.supports_metal4 ? "yes" : "no");
  std::printf("Physical RAM      : %.1f GiB | Recommended GPU Working Set: %.1f GiB | wired_limit_mb=%llu\n",
              info.physical_memory_bytes / 1073741824.0,
              info.recommended_max_working_set_bytes / 1073741824.0,
              static_cast<unsigned long long>(info.wired_limit_mb));
  std::printf("Shader Init       : %.1f ms (BinaryArchive hit=%s)\n\n",
              info.shader_compile_ms, info.used_binary_archive ? "yes" : "no");

  std::printf("%-58s | %11s | %11s | %12s | %s\n",
              "Kernel", "GPU Time", "Eff. BW", "MaxRelErr", "Check");
  std::printf("%s\n", std::string(112, '-').c_str());

  bool all_ok = true;
  auto check = [&](const mdock::KernelBenchResult& r) {
    print_row(r);
    if (!r.passed) all_ok = false;
    return r;
  };

  // Bring Apple Silicon GPU out of idle DVFS P-state before timed measurements
  (void)engine.bench_q4_gemv_swizzled(14336, 4096, 40);

  // 1. Swizzled Q4 GEMV & Fused FFN
  check(engine.bench_q4_gemv_swizzled(14336, 4096, 80));
  check(engine.bench_ffn_fused(14336, 4096, 60));
  std::printf("\n");

  // 2. Metal 3 vs Metal 4 Fused MoE on EXACT qwen4:35b-a3b geometry (hidden=2048, moe_inter=512, E=256, topK=8)
  //    Report BOTH Warm-SLC (single token) and honest Cold-DRAM (32-token input ring thrashing >250 MB >> SLC)
  auto moe3_warm = check(engine.bench_moe_fused_layer(2048, 512, 256, 8, 80, false, false));
  auto moe4_warm = check(engine.bench_moe_fused_layer(2048, 512, 256, 8, 80, true,  false));
  auto moe3_cold = check(engine.bench_moe_fused_layer(2048, 512, 256, 8, 80, false, true));
  auto moe4_cold = check(engine.bench_moe_fused_layer(2048, 512, 256, 8, 80, true,  true));
  if (moe4_warm.gpu_us > 0.0 && moe4_cold.gpu_us > 0.0) {
    double proj41_cold = (moe4_cold.gpu_us * 41.0) / 1000.0;
    std::printf("  -> Metal 4 vs Metal 3 MoE: Warm SLC %.2fx | Cold DRAM %.2fx | 41-layer Cold MoE FFN: %.2f ms/tok (ceiling ~%.1f tok/s)\n\n",
                moe3_warm.gpu_us / moe4_warm.gpu_us,
                moe3_cold.gpu_us / moe4_cold.gpu_us,
                proj41_cold, 1000.0 / proj41_cold);
  }

  // 3. Speculative Verification: M=1 vs M=4 vs M=8 Scalar vs M=8 Hardware simdgroup_matrix MMA
  auto s1   = check(engine.bench_q4_spec_verify(1, 14336, 4096, 60, false));
  auto s4   = check(engine.bench_q4_spec_verify(4, 14336, 4096, 60, false));
  auto s8   = check(engine.bench_q4_spec_verify(8, 14336, 4096, 60, false));
  auto mma8 = check(engine.bench_q4_spec_verify(8, 14336, 4096, 60, true));
  if (mma8.gpu_us > 0.0 && s1.gpu_us > 0.0) {
    std::printf("  -> simdgroup_matrix MMA M=8 vs Scalar M=8: %.2fx faster | Cost vs M=1: %.2fx (%.2fx tok/s if 8 accepted)\n\n",
                s8.gpu_us / mma8.gpu_us, mma8.gpu_us / s1.gpu_us, 8.0 * s1.gpu_us / mma8.gpu_us);
  }

  // 4. Split-K Q8_0 Flash Decoding: standard head_dim=128 AND exact qwen4 head_dim=256
  check(engine.bench_flash_decode_q8(32, 4, 128, 32768, 40));
  check(engine.bench_flash_decode_q8(16, 2, 256, 32768, 40));
  std::printf("\n");

  // 5. Real Zero-Copy mmap'd GGUF Q4_K & Q6_K directly on user's local qwen4:35b-a3b-q4_K_M!
  if (!gguf_target.empty()) {
    check(engine.bench_real_gguf_tensor(gguf_target, "blk.0.ffn_gate_exps.weight", 60));
    check(engine.bench_real_gguf_tensor(gguf_target, "blk.0.ffn_down_exps.weight", 60));
    check(engine.bench_real_gguf_tensor(gguf_target, "output.weight", 25));
  }

  return all_ok ? 0 : 2;
}
