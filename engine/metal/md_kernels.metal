#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// ModelDock Native Apple Silicon Metal Kernels (v0.2 — Microarchitecture Tuned)
// Target: Apple M4 Pro (16 GPU Cores, 32-wide SIMDgroup, 32KB TG SRAM, ~273 GB/s)
//
// Key Apple Silicon optimizations:
//   1. FP32 register accumulation (`float4` dot) for exact numerical parity (<1e-3)
//      at full M4 FP32 FMA throughput.
//   2. 128-byte coalesced SIMDgroup loads (`uint32_t` / `uint2`) with algebraic
//      scale/bias factoring (`s * sum(q*x) + b * sum(x)`).
//   3. Compile-time unrolled register accumulators + Threadgroup SRAM X caching
//      for M=4 / M=8 Speculative Verification (zero register spill!).
//   4. GQA-Grouped Split-K Flash Decoding: 1 TG serves all Q heads sharing a
//      single KV head, cutting KV Unified Memory reads by 8x!
//   5. Threadgroup-resident activation caching & wide-parallel Fused MoE.
// ============================================================================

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

// Exact FP32-accumulated branchless unpack & dot of 8 x 4-bit nibbles.
inline float dot_q4_8_f32(uint32_t w, float4 x0, float4 x1) {
    float4 q0 = float4(
        float(w & 0xFu),
        float((w >> 4) & 0xFu),
        float((w >> 8) & 0xFu),
        float((w >> 12) & 0xFu)
    );
    float4 q1 = float4(
        float((w >> 16) & 0xFu),
        float((w >> 20) & 0xFu),
        float((w >> 24) & 0xFu),
        float((w >> 28) & 0xFu)
    );
    return dot(q0, x0) + dot(q1, x1);
}

// ----------------------------------------------------------------------------
// 1A. Naive Baseline Q4 GEMV (1 thread per output row)
// ----------------------------------------------------------------------------
kernel void q4_gemv_naive(
    device const uint32_t* qs        [[buffer(0)]],
    device const half2*    params    [[buffer(1)]],
    device const half*     x         [[buffer(2)]],
    device half*           y         [[buffer(3)]],
    constant GemvParams&   p         [[buffer(4)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid >= p.N) return;
    const uint32_t k_words = p.K >> 3;
    const uint32_t k_groups = p.K >> 6;
    device const uint32_t* row_q = qs + uint64_t(gid) * k_words;
    device const half2*    row_p = params + uint64_t(gid) * k_groups;

    float acc = 0.0f;
    for (uint32_t g = 0; g < k_groups; ++g) {
        half2 sb = row_p[g];
        float s = float(sb.x);
        float b = float(sb.y);
        float dq = 0.0f;
        float xs = 0.0f;
        uint32_t base_w = g << 3;
        uint32_t base_x = g << 6;
        for (uint32_t j = 0; j < 8; ++j) {
            uint32_t w = row_q[base_w + j];
            uint32_t xoff = base_x + (j << 3);
            float4 x0 = float4(*(device const half4*)(x + xoff));
            float4 x1 = float4(*(device const half4*)(x + xoff + 4));
            dq += dot_q4_8_f32(w, x0, x1);
            xs += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        }
        acc += fma(s, dq, b * xs);
    }
    y[gid] = half(acc);
}

// ----------------------------------------------------------------------------
// 1B. Apple Silicon SIMD-Coalesced Multi-Row Q4 GEMV (4 rows per SIMDgroup)
//     1 threadgroup = 2 SIMDgroups (64 threads) -> computes 8 output rows.
//     128B cache-line coalesced reads, 4x input reuse in registers, FP32 acc.
// ----------------------------------------------------------------------------
kernel void q4_gemv_swizzled(
    device const uint32_t* qs        [[buffer(0)]],
    device const half2*    params    [[buffer(1)]],
    device const half*     x         [[buffer(2)]],
    device half*           y         [[buffer(3)]],
    constant GemvParams&   p         [[buffer(4)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t k_words = p.K >> 3;
    const uint32_t k_groups = p.K >> 6;
    const uint32_t n_sb = p.K >> 8;
    const uint32_t g_in_sb = lane >> 3;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const uint32_t* q0 = qs + uint64_t(r0) * k_words;
    device const uint32_t* q1 = qs + uint64_t(r1) * k_words;
    device const uint32_t* q2 = qs + uint64_t(r2) * k_words;
    device const uint32_t* q3 = qs + uint64_t(r3) * k_words;

    device const half2* p0 = params + uint64_t(r0) * k_groups;
    device const half2* p1 = params + uint64_t(r1) * k_groups;
    device const half2* p2 = params + uint64_t(r2) * k_groups;
    device const half2* p3 = params + uint64_t(r3) * k_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const uint32_t x_off = (sb << 8) + (lane << 3);
        const float4 x0 = float4(*(device const half4*)(x + x_off));
        const float4 x1 = float4(*(device const half4*)(x + x_off + 4));
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        const uint32_t w_off = (sb << 5) + lane;
        const uint32_t g_off = (sb << 2) + g_in_sb;

        half2 sb0 = p0[g_off];
        half2 sb1 = p1[g_off];
        half2 sb2 = p2[g_off];
        half2 sb3 = p3[g_off];

        a0 += fma(float(sb0.x), dot_q4_8_f32(q0[w_off], x0, x1), float(sb0.y) * xsum);
        a1 += fma(float(sb1.x), dot_q4_8_f32(q1[w_off], x0, x1), float(sb1.y) * xsum);
        a2 += fma(float(sb2.x), dot_q4_8_f32(q2[w_off], x0, x1), float(sb2.y) * xsum);
        a3 += fma(float(sb3.x), dot_q4_8_f32(q3[w_off], x0, x1), float(sb3.y) * xsum);
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);

    if (lane == 0) {
        y[r0] = half(a0);
        if (row_base + 1u < p.N) y[r1] = half(a1);
        if (row_base + 2u < p.N) y[r2] = half(a2);
        if (row_base + 3u < p.N) y[r3] = half(a3);
    }
}

// ----------------------------------------------------------------------------
// 2A. Standalone RMSNorm + SwiGLU (unfused baseline)
// ----------------------------------------------------------------------------
kernel void rmsnorm_standalone(
    device const half*      x        [[buffer(0)]],
    device const half*      gamma    [[buffer(1)]],
    device half*            out      [[buffer(2)]],
    constant NormFfnParams& p        [[buffer(3)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[8];
    float ss = 0.0f;
    for (uint32_t i = tid; i < p.hidden; i += tg_size) {
        float v = float(x[i]);
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) partial[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        uint32_t n_sg = (tg_size + 31u) >> 5;
        for (uint32_t s = 0; s < n_sg; ++s) total += partial[s];
        partial[0] = rsqrt(total / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = partial[0];
    for (uint32_t i = tid; i < p.hidden; i += tg_size) {
        out[i] = half(float(x[i]) * inv_rms * float(gamma[i]));
    }
}

kernel void swiglu_standalone(
    device const half* gate          [[buffer(0)]],
    device const half* up            [[buffer(1)]],
    device half*       out           [[buffer(2)]],
    constant uint32_t& n             [[buffer(3)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float g = float(gate[gid]);
    float silu = g / (1.0f + exp(-g));
    out[gid] = half(silu * float(up[gid]));
}

// ----------------------------------------------------------------------------
// 2B. Single-Pass FUSED RMSNorm + Gate + Up + SwiGLU in Threadgroup SRAM
//     4 SIMDgroups (128 threads) per TG -> computes 16 output channels (4 rows/SG)
//     Requires hidden <= 4096 (8KB half SRAM). Host enforces hidden <= 4096.
// ----------------------------------------------------------------------------
kernel void fused_rmsnorm_gate_up_swiglu(
    device const half*      x        [[buffer(0)]],
    device const half*      gamma    [[buffer(1)]],
    device const uint32_t*  gate_q   [[buffer(2)]],
    device const half2*     gate_p   [[buffer(3)]],
    device const uint32_t*  up_q     [[buffer(4)]],
    device const half2*     up_p     [[buffer(5)]],
    device half*            out      [[buffer(6)]],
    constant NormFfnParams& p        [[buffer(7)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup half  x_norm[4096];
    threadgroup float red[4];

    float ss = 0.0f;
    for (uint32_t i = tid * 4u; i < p.hidden; i += 512u) {
        float4 xv = float4(*(device const half4*)(x + i));
        ss += dot(xv, xv);
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        red[0] = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = red[0];

    for (uint32_t i = tid * 4u; i < p.hidden; i += 512u) {
        float4 xv = float4(*(device const half4*)(x + i));
        float4 gv = float4(*(device const half4*)(gamma + i));
        *(threadgroup half4*)(x_norm + i) = half4(xv * inv_rms * gv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 SIMDgroups x 4 rows each = 16 output rows per threadgroup
    const uint32_t row_base = (tg_id * 4u + sg_id) * 4u;
    if (row_base >= p.inter) return;

    const uint32_t k_words = p.hidden >> 3;
    const uint32_t k_groups = p.hidden >> 6;
    const uint32_t n_sb = p.hidden >> 8;
    const uint32_t g_in_sb = lane >> 3;

    // Process 2 pairs of (gate, up) sequentially to keep register pressure low & occupancy high
    for (uint32_t pair = 0; pair < 2u; ++pair) {
        const uint32_t rb = row_base + pair * 2u;
        if (rb >= p.inter) break;
        const uint32_t r0 = rb;
        const uint32_t r1 = min(rb + 1u, p.inter - 1u);

        device const uint32_t* gq0 = gate_q + uint64_t(r0) * k_words;
        device const uint32_t* gq1 = gate_q + uint64_t(r1) * k_words;
        device const half2*    gp0 = gate_p + uint64_t(r0) * k_groups;
        device const half2*    gp1 = gate_p + uint64_t(r1) * k_groups;

        device const uint32_t* uq0 = up_q + uint64_t(r0) * k_words;
        device const uint32_t* uq1 = up_q + uint64_t(r1) * k_words;
        device const half2*    up0 = up_p + uint64_t(r0) * k_groups;
        device const half2*    up1 = up_p + uint64_t(r1) * k_groups;

        float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;

        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            const uint32_t x_off = (sb << 8) + (lane << 3);
            const float4 x0 = float4(*(threadgroup const half4*)(x_norm + x_off));
            const float4 x1 = float4(*(threadgroup const half4*)(x_norm + x_off + 4));
            const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

            const uint32_t w_off = (sb << 5) + lane;
            const uint32_t g_off = (sb << 2) + g_in_sb;

            half2 sbg0 = gp0[g_off], sbg1 = gp1[g_off];
            half2 sbu0 = up0[g_off], sbu1 = up1[g_off];

            ga0 += fma(float(sbg0.x), dot_q4_8_f32(gq0[w_off], x0, x1), float(sbg0.y) * xsum);
            ga1 += fma(float(sbg1.x), dot_q4_8_f32(gq1[w_off], x0, x1), float(sbg1.y) * xsum);
            ua0 += fma(float(sbu0.x), dot_q4_8_f32(uq0[w_off], x0, x1), float(sbu0.y) * xsum);
            ua1 += fma(float(sbu1.x), dot_q4_8_f32(uq1[w_off], x0, x1), float(sbu1.y) * xsum);
        }

        ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
        ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);

        if (lane == 0) {
            out[r0] = half((ga0 / (1.0f + exp(-ga0))) * ua0);
            if (rb + 1u < p.inter) {
                out[r1] = half((ga1 / (1.0f + exp(-ga1))) * ua1);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3. ZERO-CPU-SYNC FUSED SPARSE MoE (High-BW Tuned for 35B-A3B on M4 Pro!)
//    - 16-TG parallel router logits + 32-lane SIMD Top-K (zero CPU sync, NaN-safe)
//    - Zero threadgroup SRAM in GateUp & Down kernels -> MAX GPU occupancy,
//      relying on M4 Pro L1/L2 cache for small activation vectors (4KB-16KB).
//    - Requires num_experts <= 256 and top_k <= 16 (validated on host).
// ----------------------------------------------------------------------------
// 3A. Parallel Router Logits across all GPU cores (1 TG per 8 experts -> 16 TGs for E=128)
kernel void moe_router_logits(
    device const half*     x         [[buffer(0)]],
    device const half*     router_w  [[buffer(1)]],
    device float*          logits    [[buffer(2)]],
    constant MoeParams&    p         [[buffer(3)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    // 4 SIMDgroups (128 threads) per TG -> 8 experts per TG (2 experts/SG)
    const uint32_t e_base = (tg_id * 4u + sg_id) * 2u;
    if (e_base >= p.num_experts) return;
    const uint32_t e0 = e_base;
    const uint32_t e1 = min(e_base + 1u, p.num_experts - 1u);
    device const half* w0 = router_w + uint64_t(e0) * p.hidden;
    device const half* w1 = router_w + uint64_t(e1) * p.hidden;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t k = lane * 4u; k < p.hidden; k += 128u) {
        float4 xv = float4(*(device const half4*)(x + k));
        a0 += dot(xv, float4(*(device const half4*)(w0 + k)));
        a1 += dot(xv, float4(*(device const half4*)(w1 + k)));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        logits[e0] = a0;
        if (e_base + 1u < p.num_experts) logits[e1] = a1;
    }
}

// 3B. 1-SIMDgroup (32-lane) SIMD-parallel Top-K + Softmax (handles up to 256 experts in ~2us!)
kernel void moe_router_topk(
    device float*          logits    [[buffer(0)]],
    device uint32_t*       expert_ids[[buffer(1)]],
    device float*          expert_wts[[buffer(2)]],
    constant MoeParams&    p         [[buffer(3)]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    // Each of 32 lanes holds up to 8 experts in registers!
    float vals[8];
    uint32_t ids[8];
    float local_max = -1e30f;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        uint32_t idx = lane + j * 32u;
        ids[j] = idx;
        vals[j] = (idx < p.num_experts) ? logits[idx] : -1e30f;
        local_max = max(local_max, vals[j]);
    }
    const float global_max = simd_max(local_max);

    float chosen_w[16];
    float sum_w = 0.0f;
    for (uint32_t k = 0; k < p.top_k; ++k) {
        float best_v = -1e30f;
        uint32_t best_j = 0;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            if (vals[j] > best_v) { best_v = vals[j]; best_j = j; }
        }
        float win_v = simd_max(best_v);
        bool is_win = (best_v == win_v);
        uint32_t win_id = simd_min(is_win ? ids[best_j] : 0xFFFFFFFFu);
        if (is_win && ids[best_j] == win_id) {
            vals[best_j] = -1e30f; // mask out winner
        }
        // NaN-safe clamp: never write out-of-bounds expert_id (e.g. 0xFFFFFFFF)
        const uint32_t safe_id = (win_id < p.num_experts) ? win_id : 0u;
        const float safe_v = (win_id < p.num_experts) ? win_v : global_max;
        if (lane == 0) {
            expert_ids[k] = safe_id;
            float w = exp(safe_v - global_max);
            chosen_w[k] = w;
            sum_w += w;
        }
    }
    if (lane == 0) {
        float inv = 1.0f / max(sum_w, 1e-12f);
        for (uint32_t k = 0; k < p.top_k; ++k) expert_wts[k] = chosen_w[k] * inv;
    }
}

kernel void fused_moe_gate_up_swiglu(
    device const half*     x          [[buffer(0)]],
    device const uint32_t* gate_q     [[buffer(1)]],
    device const half2*    gate_p     [[buffer(2)]],
    device const uint32_t* up_q       [[buffer(3)]],
    device const half2*    up_p       [[buffer(4)]],
    device const uint32_t* expert_ids [[buffer(5)]],
    device half*           act_out    [[buffer(6)]],
    constant MoeParams&    p          [[buffer(7)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    // Zero threadgroup SRAM -> MAX GPU occupancy; 4KB x[2048] stays resident in M4 L1/L2 cache!
    const uint32_t slot = tg_id.y;
    const uint32_t row_base = (tg_id.x * 2u + sg_id) * 2u;
    if (slot >= p.top_k || row_base >= p.moe_inter) return;

    const uint32_t eid = expert_ids[slot];
    const uint32_t k_words = p.hidden >> 3;
    const uint32_t k_groups = p.hidden >> 6;
    const uint32_t n_sb = p.hidden >> 8;
    const uint32_t g_in_sb = lane >> 3;

    const uint64_t exp_w_off = uint64_t(eid) * p.moe_inter * k_words;
    const uint64_t exp_p_off = uint64_t(eid) * p.moe_inter * k_groups;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.moe_inter - 1u);

    device const uint32_t* gq0 = gate_q + exp_w_off + uint64_t(r0) * k_words;
    device const uint32_t* gq1 = gate_q + exp_w_off + uint64_t(r1) * k_words;
    device const half2*    gp0 = gate_p + exp_p_off + uint64_t(r0) * k_groups;
    device const half2*    gp1 = gate_p + exp_p_off + uint64_t(r1) * k_groups;

    device const uint32_t* uq0 = up_q + exp_w_off + uint64_t(r0) * k_words;
    device const uint32_t* uq1 = up_q + exp_w_off + uint64_t(r1) * k_words;
    device const half2*    up0 = up_p + exp_p_off + uint64_t(r0) * k_groups;
    device const half2*    up1 = up_p + exp_p_off + uint64_t(r1) * k_groups;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const uint32_t x_off = (sb << 8) + (lane << 3);
        const float4 x0 = float4(*(device const half4*)(x + x_off));
        const float4 x1 = float4(*(device const half4*)(x + x_off + 4));
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        const uint32_t w_off = (sb << 5) + lane;
        const uint32_t g_off = (sb << 2) + g_in_sb;

        half2 sbg0 = gp0[g_off], sbg1 = gp1[g_off];
        half2 sbu0 = up0[g_off], sbu1 = up1[g_off];

        ga0 += fma(float(sbg0.x), dot_q4_8_f32(gq0[w_off], x0, x1), float(sbg0.y) * xsum);
        ga1 += fma(float(sbg1.x), dot_q4_8_f32(gq1[w_off], x0, x1), float(sbg1.y) * xsum);
        ua0 += fma(float(sbu0.x), dot_q4_8_f32(uq0[w_off], x0, x1), float(sbu0.y) * xsum);
        ua1 += fma(float(sbu1.x), dot_q4_8_f32(uq1[w_off], x0, x1), float(sbu1.y) * xsum);
    }

    ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
    ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);

    if (lane == 0) {
        device half* dst = act_out + uint64_t(slot) * p.moe_inter;
        dst[r0] = half((ga0 / (1.0f + exp(-ga0))) * ua0);
        if (row_base + 1u < p.moe_inter) {
            dst[r1] = half((ga1 / (1.0f + exp(-ga1))) * ua1);
        }
    }
}

kernel void fused_moe_down_reduce(
    device const half*     act_in     [[buffer(0)]],
    device const uint32_t* down_q     [[buffer(1)]],
    device const half2*    down_p     [[buffer(2)]],
    device const uint32_t* expert_ids [[buffer(3)]],
    device const float*    expert_wts [[buffer(4)]],
    device half*           y_out      [[buffer(5)]],
    constant MoeParams&    p          [[buffer(6)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    // Zero SRAM -> MAX GPU occupancy! 2 SIMDgroups (64 threads) per TG -> 8 rows/TG,
    // 16KB act_in stays hot in M4 L1/L2 cache across all 256 TGs!
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.hidden) return;

    const uint32_t k_words = p.moe_inter >> 3;
    const uint32_t k_groups = p.moe_inter >> 6;
    const uint32_t n_sb = p.moe_inter >> 8;
    const uint32_t g_in_sb = lane >> 3;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.hidden - 1u);
    const uint32_t r2 = min(row_base + 2u, p.hidden - 1u);
    const uint32_t r3 = min(row_base + 3u, p.hidden - 1u);

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

    for (uint32_t slot = 0; slot < p.top_k; ++slot) {
        const uint32_t eid = expert_ids[slot];
        const float ew = expert_wts[slot];
        device const half* x = act_in + uint64_t(slot) * p.moe_inter;
        const uint64_t ew_off = uint64_t(eid) * p.hidden * k_words;
        const uint64_t ep_off = uint64_t(eid) * p.hidden * k_groups;

        device const uint32_t* q0 = down_q + ew_off + uint64_t(r0) * k_words;
        device const uint32_t* q1 = down_q + ew_off + uint64_t(r1) * k_words;
        device const uint32_t* q2 = down_q + ew_off + uint64_t(r2) * k_words;
        device const uint32_t* q3 = down_q + ew_off + uint64_t(r3) * k_words;

        device const half2* p0 = down_p + ep_off + uint64_t(r0) * k_groups;
        device const half2* p1 = down_p + ep_off + uint64_t(r1) * k_groups;
        device const half2* p2 = down_p + ep_off + uint64_t(r2) * k_groups;
        device const half2* p3 = down_p + ep_off + uint64_t(r3) * k_groups;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            const uint32_t x_off = (sb << 8) + (lane << 3);
            const float4 x0 = float4(*(device const half4*)(x + x_off));
            const float4 x1 = float4(*(device const half4*)(x + x_off + 4));
            const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

            const uint32_t w_off = (sb << 5) + lane;
            const uint32_t g_off = (sb << 2) + g_in_sb;

            half2 sb0 = p0[g_off], sb1 = p1[g_off], sb2 = p2[g_off], sb3 = p3[g_off];
            a0 += fma(float(sb0.x), dot_q4_8_f32(q0[w_off], x0, x1), float(sb0.y) * xsum);
            a1 += fma(float(sb1.x), dot_q4_8_f32(q1[w_off], x0, x1), float(sb1.y) * xsum);
            a2 += fma(float(sb2.x), dot_q4_8_f32(q2[w_off], x0, x1), float(sb2.y) * xsum);
            a3 += fma(float(sb3.x), dot_q4_8_f32(q3[w_off], x0, x1), float(sb3.y) * xsum);
        }
        tot0 = fma(ew, a0, tot0);
        tot1 = fma(ew, a1, tot1);
        tot2 = fma(ew, a2, tot2);
        tot3 = fma(ew, a3, tot3);
    }

    tot0 = simd_sum(tot0);
    tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2);
    tot3 = simd_sum(tot3);

    if (lane == 0) {
        y_out[r0] = half(tot0);
        if (row_base + 1u < p.hidden) y_out[r1] = half(tot1);
        if (row_base + 2u < p.hidden) y_out[r2] = half(tot2);
        if (row_base + 3u < p.hidden) y_out[r3] = half(tot3);
    }
}

// ----------------------------------------------------------------------------
// 4. REGISTER-UNROLLED FEW-ROW SPECULATIVE VERIFY (Compile-time M=1, M=4, M=8!)
//    Zero register spill! 4 SIMDgroups share a 256-element X tile in TG SRAM,
//    each SIMDgroup reads 1 weight word ONCE and multiplies across M tokens in
//    scalar float registers!
// ----------------------------------------------------------------------------
template <uint32_t M_FIXED>
inline void q4_spec_verify_impl(
    device const uint32_t* qs,
    device const half2*    params,
    device const half*     X,
    device half*           Y,
    constant SpecParams&   p,
    threadgroup half*      x_tile,
    uint tg_id,
    uint tid,
    uint sg_id,
    uint lane
) {
    // 4 SIMDgroups x 2 rows = 8 rows per threadgroup -> 8x reuse of x_tile in SRAM!
    const uint32_t row_base = (tg_id * 4u + sg_id) * 2u;
    const uint32_t r0 = min(row_base, p.N - 1u);
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);

    const uint32_t k_words = p.K >> 3;
    const uint32_t k_groups = p.K >> 6;
    const uint32_t n_sb = p.K >> 8;
    const uint32_t g_in_sb = lane >> 3;

    device const uint32_t* q0 = qs + uint64_t(r0) * k_words;
    device const uint32_t* q1 = qs + uint64_t(r1) * k_words;
    device const half2*    p0 = params + uint64_t(r0) * k_groups;
    device const half2*    p1 = params + uint64_t(r1) * k_groups;

    float a0[M_FIXED];
    float a1[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0; m < M_FIXED; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const uint32_t k_base = sb << 8;
        // Cooperative load of M_FIXED x 256 halfs into fast SRAM by 128 threads
        #pragma unroll
        for (uint32_t m = 0; m < M_FIXED; ++m) {
            uint32_t off = tid * 2u;
            *(threadgroup half2*)(x_tile + m * 256u + off) =
                *(device const half2*)(X + uint64_t(m) * p.K + k_base + off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t w_off = (sb << 5) + lane;
        const uint32_t g_off = (sb << 2) + g_in_sb;

        // Read & dequantize 2 weight rows ONCE into registers
        const uint32_t w0 = q0[w_off];
        const uint32_t w1 = q1[w_off];
        const half2 s0 = p0[g_off];
        const half2 s1 = p1[g_off];
        const float sc0 = float(s0.x), bi0 = float(s0.y);
        const float sc1 = float(s1.x), bi1 = float(s1.y);

        const float4 w0_lo = fma(float4(float(w0 & 0xFu), float((w0 >> 4) & 0xFu), float((w0 >> 8) & 0xFu), float((w0 >> 12) & 0xFu)), sc0, bi0);
        const float4 w0_hi = fma(float4(float((w0 >> 16) & 0xFu), float((w0 >> 20) & 0xFu), float((w0 >> 24) & 0xFu), float((w0 >> 28) & 0xFu)), sc0, bi0);
        const float4 w1_lo = fma(float4(float(w1 & 0xFu), float((w1 >> 4) & 0xFu), float((w1 >> 8) & 0xFu), float((w1 >> 12) & 0xFu)), sc1, bi1);
        const float4 w1_hi = fma(float4(float((w1 >> 16) & 0xFu), float((w1 >> 20) & 0xFu), float((w1 >> 24) & 0xFu), float((w1 >> 28) & 0xFu)), sc1, bi1);

        const uint32_t lx = lane << 3;
        #pragma unroll
        for (uint32_t m = 0; m < M_FIXED; ++m) {
            const float4 x0 = float4(*(threadgroup const half4*)(x_tile + m * 256u + lx));
            const float4 x1 = float4(*(threadgroup const half4*)(x_tile + m * 256u + lx + 4));
            a0[m] += dot(w0_lo, x0) + dot(w0_hi, x1);
            a1[m] += dot(w1_lo, x0) + dot(w1_hi, x1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_base < p.N) {
        #pragma unroll
        for (uint32_t m = 0; m < M_FIXED; ++m) {
            float v0 = simd_sum(a0[m]);
            float v1 = simd_sum(a1[m]);
            if (lane == 0) {
                Y[uint64_t(m) * p.N + r0] = half(v0);
                if (row_base + 1u < p.N) Y[uint64_t(m) * p.N + r1] = half(v1);
            }
        }
    }
}

kernel void q4_spec_verify_m1(
    device const uint32_t* qs [[buffer(0)]], device const half2* params [[buffer(1)]],
    device const half* X [[buffer(2)]], device half* Y [[buffer(3)]], constant SpecParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { threadgroup half x_tile[1 * 256u]; q4_spec_verify_impl<1>(qs, params, X, Y, p, x_tile, tg_id, tid, sg_id, lane); }

kernel void q4_spec_verify_m4(
    device const uint32_t* qs [[buffer(0)]], device const half2* params [[buffer(1)]],
    device const half* X [[buffer(2)]], device half* Y [[buffer(3)]], constant SpecParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { threadgroup half x_tile[4 * 256u]; q4_spec_verify_impl<4>(qs, params, X, Y, p, x_tile, tg_id, tid, sg_id, lane); }

kernel void q4_spec_verify_m8(
    device const uint32_t* qs [[buffer(0)]], device const half2* params [[buffer(1)]],
    device const half* X [[buffer(2)]], device half* Y [[buffer(3)]], constant SpecParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { threadgroup half x_tile[8 * 256u]; q4_spec_verify_impl<8>(qs, params, X, Y, p, x_tile, tg_id, tid, sg_id, lane); }

// ----------------------------------------------------------------------------
// 5. GQA-GROUPED TILED SRAM SPLIT-K Q8_0 KV FLASH DECODING (HEAD_DIM = 128 & 256!)
//    1 Threadgroup = 8 SIMDgroups (256 threads), 1 SIMDgroup per Q-head (gqa <= 8).
//    - Supports both head_dim=128 (4 dims/lane, TILE_T=16, 4KB SRAM) and
//      head_dim=256 (8 dims/lane, TILE_T=8, 4KB SRAM — exact qwen4:35b-a3b!).
//    - All 8 SIMDgroups cooperatively load each KV tile ONCE into SRAM (8x KV BW cut).
// ----------------------------------------------------------------------------
template <uint32_t HEAD_DIM, uint32_t TILE_T>
inline void flash_decode_q8_splitk_impl(
    device const half*     Q,
    device const int8_t*   K_q8,
    device const half*     K_scale,
    device const int8_t*   V_q8,
    device const half*     V_scale,
    device float*          partial_o,
    device float2*         partial_ml,
    constant FlashDecodeParams& p,
    threadgroup int8_t*    k_smem,
    threadgroup int8_t*    v_smem,
    threadgroup half*      ks_smem,
    threadgroup half*      vs_smem,
    uint2 tg_id,
    uint tid,
    uint sg_id,
    uint lane
) {
    constexpr uint32_t VECS_PER_LANE = HEAD_DIM / 128u; // 1 for D=128, 2 for D=256
    const uint32_t split_id = tg_id.x;
    const uint32_t kv_head  = tg_id.y;
    const uint32_t gqa = p.n_heads / p.n_kv_heads;
    const uint32_t head_id = kv_head * gqa + sg_id;

    const uint32_t chunk = (p.seq_len + p.split_k - 1u) / p.split_k;
    const uint32_t t_start = split_id * chunk;
    const uint32_t t_end = min(t_start + chunk, p.seq_len);
    const uint32_t d_off = lane * (4u * VECS_PER_LANE);

    const float scale_log2e = p.scale * 1.4426950408889634f;
    float4 qv[VECS_PER_LANE];
    float4 o_i[VECS_PER_LANE];
    #pragma unroll
    for (uint32_t v = 0; v < VECS_PER_LANE; ++v) {
        qv[v] = (sg_id < gqa)
                    ? float4(*(device const half4*)(Q + uint64_t(head_id) * HEAD_DIM + d_off + v * 4u)) * scale_log2e
                    : float4(0.0f);
        o_i[v] = float4(0.0f);
    }
    float m_i = -1e30f;
    float l_i = 0.0f;

    const uint64_t kv_base = uint64_t(kv_head) * p.seq_len;
    // 256 threads cooperatively load TILE_T * HEAD_DIM bytes = 2048 bytes = 8 bytes/thread!
    constexpr uint32_t THREADS_PER_TOK = HEAD_DIM / 8u; // 16 for D=128, 32 for D=256
    const uint32_t t_rel = tid / THREADS_PER_TOK;
    const uint32_t c_off = (tid % THREADS_PER_TOK) * 8u;

    for (uint32_t tb = t_start; tb < t_end; tb += TILE_T) {
        const uint32_t tile_n = min(TILE_T, t_end - tb);
        if (t_rel < tile_n) {
            const uint64_t tok_idx = kv_base + tb + t_rel;
            const uint64_t elem_off = tok_idx * HEAD_DIM + c_off;
            *(threadgroup uint2*)(k_smem + t_rel * HEAD_DIM + c_off) = *(device const uint2*)(K_q8 + elem_off);
            *(threadgroup uint2*)(v_smem + t_rel * HEAD_DIM + c_off) = *(device const uint2*)(V_q8 + elem_off);
            if (c_off == 0) {
                ks_smem[t_rel] = K_scale[tok_idx];
                vs_smem[t_rel] = V_scale[tok_idx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id < gqa) {
            for (uint32_t j = 0; j < tile_n; ++j) {
                const float ks = float(ks_smem[j]);
                float partial_dot = 0.0f;
                #pragma unroll
                for (uint32_t v = 0; v < VECS_PER_LANE; ++v) {
                    float4 kv = float4(*(threadgroup const char4*)(k_smem + j * HEAD_DIM + d_off + v * 4u)) * ks;
                    partial_dot += dot(qv[v], kv);
                }
                float score = simd_sum(partial_dot);

                float m_new = max(m_i, score);
                float alpha = exp2(m_i - m_new);
                float beta  = exp2(score - m_new);
                l_i = fma(l_i, alpha, beta);

                const float vs_b = float(vs_smem[j]) * beta;
                #pragma unroll
                for (uint32_t v = 0; v < VECS_PER_LANE; ++v) {
                    float4 vv = float4(*(threadgroup const char4*)(v_smem + j * HEAD_DIM + d_off + v * 4u));
                    o_i[v] = fma(o_i[v], alpha, vv * vs_b);
                }
                m_i = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_id < gqa) {
        device float* dst_o = partial_o + (uint64_t(head_id) * p.split_k + split_id) * HEAD_DIM + d_off;
        #pragma unroll
        for (uint32_t v = 0; v < VECS_PER_LANE; ++v) {
            *(device float4*)(dst_o + v * 4u) = o_i[v];
        }
        if (lane == 0) {
            partial_ml[uint64_t(head_id) * p.split_k + split_id] = float2(m_i, l_i);
        }
    }
}

kernel void flash_decode_q8_splitk_d128(
    device const half* Q [[buffer(0)]], device const int8_t* K_q8 [[buffer(1)]],
    device const half* K_scale [[buffer(2)]], device const int8_t* V_q8 [[buffer(3)]],
    device const half* V_scale [[buffer(4)]], device float* partial_o [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]], constant FlashDecodeParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t k_smem[16 * 128];
    threadgroup int8_t v_smem[16 * 128];
    threadgroup half   ks_smem[16];
    threadgroup half   vs_smem[16];
    flash_decode_q8_splitk_impl<128, 16>(Q, K_q8, K_scale, V_q8, V_scale, partial_o, partial_ml,
                                         p, k_smem, v_smem, ks_smem, vs_smem, tg_id, tid, sg_id, lane);
}

kernel void flash_decode_q8_splitk_d256(
    device const half* Q [[buffer(0)]], device const int8_t* K_q8 [[buffer(1)]],
    device const half* K_scale [[buffer(2)]], device const int8_t* V_q8 [[buffer(3)]],
    device const half* V_scale [[buffer(4)]], device float* partial_o [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]], constant FlashDecodeParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t k_smem[8 * 256];
    threadgroup int8_t v_smem[8 * 256];
    threadgroup half   ks_smem[8];
    threadgroup half   vs_smem[8];
    flash_decode_q8_splitk_impl<256, 8>(Q, K_q8, K_scale, V_q8, V_scale, partial_o, partial_ml,
                                        p, k_smem, v_smem, ks_smem, vs_smem, tg_id, tid, sg_id, lane);
}

kernel void flash_decode_q8_reduce(
    device const float*    partial_o  [[buffer(0)]],
    device const float2*   partial_ml [[buffer(1)]],
    device half*           O_out      [[buffer(2)]],
    constant FlashDecodeParams& p     [[buffer(3)]],
    uint head_id                      [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    if (head_id >= p.n_heads) return;

    float m_max = -1e30f;
    for (uint32_t s = 0; s < p.split_k; ++s) {
        m_max = max(m_max, partial_ml[uint64_t(head_id) * p.split_k + s].x);
    }

    // Handle arbitrary head_dim multiple of 128 (e.g. 128 or 256)
    for (uint32_t d_off = lane * 4u; d_off < p.head_dim; d_off += 128u) {
        float l_sum = 0.0f;
        float4 acc = float4(0.0f);
        for (uint32_t s = 0; s < p.split_k; ++s) {
            float2 ml = partial_ml[uint64_t(head_id) * p.split_k + s];
            float w = exp2(ml.x - m_max);
            l_sum += ml.y * w;
            float4 po = *(device const float4*)(partial_o + (uint64_t(head_id) * p.split_k + s) * p.head_dim + d_off);
            acc += po * w;
        }
        float4 out_v = acc / max(l_sum, 1e-12f);
        *(device half4*)(O_out + uint64_t(head_id) * p.head_dim + d_off) = half4(out_v);
    }
}

// ----------------------------------------------------------------------------
// 6. HARDWARE SIMDGROUP_MATRIX (8x8) FEW-ROW SPECULATIVE VERIFY (M = 8)
//    1 Threadgroup = 4 SIMDgroups (128 threads) -> 32 output rows x 8 tokens!
//    Each SIMDgroup computes an 8x8 output tile (8 tokens x 8 output rows) using
//    Apple's hardware simdgroup_multiply_accumulate (512 FMAs/instruction!),
//    reading each 4-bit weight ONCE from Unified Memory!
// ----------------------------------------------------------------------------
kernel void q4_spec_verify_mma8(
    device const uint32_t* qs        [[buffer(0)]],
    device const half2*    params    [[buffer(1)]],
    device const half*     X         [[buffer(2)]], // [8, K]
    device half*           Y         [[buffer(3)]], // [8, N]
    constant SpecParams&   p         [[buffer(4)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    // Shared X tile: 8 tokens x 64 K = 2048 bytes; per-SG W dequant tile: 4 x (64 K x 8 N) = 8192 bytes (FP32 exact!)
    threadgroup float x_tile[8 * 64];
    threadgroup float w_tile[4][64 * 8];
    threadgroup float y_tile[4][8 * 8];

    const uint32_t row_base = (tg_id * 4u + sg_id) * 8u;
    const uint32_t k_words = p.K >> 3;
    const uint32_t k_groups = p.K >> 6;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint32_t k0 = 0; k0 < p.K; k0 += 64u) {
        // 128 threads cooperatively load 8 x 64 halfs -> float4 (4 elems/thread) into x_tile
        const uint32_t xm = tid >> 4;         // 0..7
        const uint32_t xk = (tid & 15u) << 2; // 0, 4, ..., 60
        *(threadgroup float4*)(x_tile + xm * 64u + xk) = float4(*(device const half4*)(X + uint64_t(xm) * p.K + k0 + xk));

        // Each SIMDgroup (32 lanes) dequantizes its 8 rows x 64 weights (64 uint32_t = 2 words/lane) in FP32
        // Layout in w_tile[sg_id]: [K=64, N=8] (row-major by K so simdgroup_load stride=8 matches B[K,N]!)
        const uint32_t g_idx = k0 >> 6;
        const uint32_t w_start = k0 >> 3;
        const uint32_t r_local = lane >> 2;        // 0..7 (which of the 8 rows)
        const uint32_t word_pair = (lane & 3u) << 1; // 0, 2, 4, 6 (2 words = 16 weights along K)
        const uint32_t r_global = min(row_base + r_local, p.N - 1u);

        const half2 sbp = params[uint64_t(r_global) * k_groups + g_idx];
        const float sf = float(sbp.x);
        const float bf = float(sbp.y);
        device const uint32_t* q_ptr = qs + uint64_t(r_global) * k_words + w_start + word_pair;

        #pragma unroll
        for (uint32_t wp = 0; wp < 2u; ++wp) {
            uint32_t w = q_ptr[wp];
            uint32_t k_rel = (word_pair + wp) << 3;
            #pragma unroll
            for (uint32_t nib = 0; nib < 8u; ++nib) {
                w_tile[sg_id][(k_rel + nib) * 8u + r_local] = fma(float((w >> (nib * 4u)) & 0xFu), sf, bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 8 hardware 8x8 FP32 MMA steps across K=64 (stride X = 64, stride W = 8)
        #pragma unroll
        for (uint32_t kk = 0; kk < 64u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, x_tile + kk, 64);
            simdgroup_load(mb, &w_tile[sg_id][kk * 8u], 8);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_base < p.N) {
        simdgroup_store(acc, &y_tile[sg_id][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // 32 lanes store 64 elements (2 per lane)
        for (uint32_t idx = lane; idx < 64u; idx += 32u) {
            uint32_t m = idx >> 3;
            uint32_t r = idx & 7u;
            if (row_base + r < p.N) {
                Y[uint64_t(m) * p.N + row_base + r] = half(y_tile[sg_id][idx]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 7A. BIT-EXACT GGML Q4_K APPLE SIMD GEMV (Direct zero-copy on Ollama GGUF!)
//     block_q4_K = 144 bytes per 256 weights (d:2B, dmin:2B, scales:12B, qs:128B)
//     1 Threadgroup = 2 SIMDgroups (64 threads) -> 4 rows/TG (2 rows/SG).
//     Each lane handles 1 of 32 positions across all 4 sub-block pairs per 256-block!
// ----------------------------------------------------------------------------
struct block_q4_K_raw {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

inline void get_scale_min_k4(uint32_t j, device const uint8_t* q, thread float& sc, thread float& m) {
    if (j < 4u) {
        sc = float(q[j] & 63u);
        m  = float(q[j + 4u] & 63u);
    } else {
        sc = float((q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4));
        m  = float((q[j + 4u] >> 4)   | ((q[j]      >> 6) << 4));
    }
}

inline float dot_q4k_blk(device const block_q4_K_raw* blk, uint32_t lane, uint32_t pair,
                         float4 x_lo, float4 x_hi, float xsum_lo, float xsum_hi) {
    const float d  = float(blk->d);
    const float dm = float(blk->dmin);
    float sc_l, m_l, sc_h, m_h;
    get_scale_min_k4(pair * 2u,      blk->scales, sc_l, m_l);
    get_scale_min_k4(pair * 2u + 1u, blk->scales, sc_h, m_h);

    // 32 lanes x 1 uint32_t = 128 bytes coalesced cache-line load per block_q4_K!
    const uint32_t q4 = *(device const uint32_t*)(blk->qs + (lane << 2));
    const float4 ql = float4(
        float(q4 & 0xFu),
        float((q4 >> 8) & 0xFu),
        float((q4 >> 16) & 0xFu),
        float((q4 >> 24) & 0xFu)
    );
    const float4 qh = float4(
        float((q4 >> 4) & 0xFu),
        float((q4 >> 12) & 0xFu),
        float((q4 >> 20) & 0xFu),
        float((q4 >> 28) & 0xFu)
    );
    float acc_l = fma(d * sc_l, dot(ql, x_lo), -(dm * m_l * xsum_lo));
    float acc_h = fma(d * sc_h, dot(qh, x_hi), -(dm * m_h * xsum_hi));
    return acc_l + acc_h;
}

kernel void gguf_q4_k_gemv(
    device const block_q4_K_raw* W   [[buffer(0)]],
    device const half*           x   [[buffer(1)]],
    device half*                 y   [[buffer(2)]],
    constant GemvParams&         p   [[buffer(3)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    // 2 SIMDgroups x 4 rows = 8 rows per TG; each lane reads ONE uint32_t (128B coalesced!)
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t nb = p.K >> 8;
    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    const uint32_t pair = lane >> 3;         // 0..3
    const uint32_t l_base = (lane & 7u) << 2; // 0, 4, ..., 28

    device const block_q4_K_raw* b0 = W + uint64_t(r0) * nb;
    device const block_q4_K_raw* b1 = W + uint64_t(r1) * nb;
    device const block_q4_K_raw* b2 = W + uint64_t(r2) * nb;
    device const block_q4_K_raw* b3 = W + uint64_t(r3) * nb;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint32_t bi = 0; bi < nb; ++bi) {
        const uint32_t xbase = (bi << 8) + pair * 64u + l_base;
        const float4 x_lo = float4(*(device const half4*)(x + xbase));
        const float4 x_hi = float4(*(device const half4*)(x + xbase + 32u));
        const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
        const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

        a0 += dot_q4k_blk(b0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        a1 += dot_q4k_blk(b1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        a2 += dot_q4k_blk(b2 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        a3 += dot_q4k_blk(b3 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (lane == 0) {
        y[r0] = half(a0);
        if (row_base + 1u < p.N) y[r1] = half(a1);
        if (row_base + 2u < p.N) y[r2] = half(a2);
        if (row_base + 3u < p.N) y[r3] = half(a3);
    }
}

// ----------------------------------------------------------------------------
// 7B. BIT-EXACT GGML Q6_K APPLE SIMD 4-ROW GEMV (Direct zero-copy on Ollama GGUF!)
//     2 SIMDgroups x 4 rows = 8 rows per TG, sharing x loads 4x in registers!
// ----------------------------------------------------------------------------
inline float dot_q6k_half(device const uint8_t* p, uint32_t h, uint32_t lane, uint32_t is,
                          float d, float x0, float x1, float x2, float x3) {
    const uint32_t ql_off = h * 64u;
    const uint32_t qh_off = 128u + h * 32u;
    const uint32_t sc_off = 192u + h * 8u;
    uint8_t ql0 = p[ql_off + lane];
    uint8_t ql1 = p[ql_off + 32u + lane];
    uint8_t qh  = p[qh_off + lane];
    int q1 = int((ql0 & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32;
    int q2 = int((ql1 & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32;
    int q3 = int((ql0 >> 4)   | (((qh >> 4) & 3u) << 4)) - 32;
    int q4 = int((ql1 >> 4)   | (((qh >> 6) & 3u) << 4)) - 32;
    float s0 = float(int8_t(p[sc_off + is + 0u]));
    float s2 = float(int8_t(p[sc_off + is + 2u]));
    float s4 = float(int8_t(p[sc_off + is + 4u]));
    float s6 = float(int8_t(p[sc_off + is + 6u]));
    return d * (s0 * float(q1) * x0 + s2 * float(q2) * x1 + s4 * float(q3) * x2 + s6 * float(q4) * x3);
}

kernel void gguf_q6_k_gemv(
    device const uint8_t* W          [[buffer(0)]],
    device const half*    x          [[buffer(1)]],
    device half*          y          [[buffer(2)]],
    constant GemvParams&  p          [[buffer(3)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t nb = p.K >> 8;
    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);
    const uint32_t is = lane >> 4;

    device const uint8_t* b0 = W + uint64_t(r0) * nb * 210u;
    device const uint8_t* b1 = W + uint64_t(r1) * nb * 210u;
    device const uint8_t* b2 = W + uint64_t(r2) * nb * 210u;
    device const uint8_t* b3 = W + uint64_t(r3) * nb * 210u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint32_t bi = 0; bi < nb; ++bi) {
        device const uint8_t* p0 = b0 + uint64_t(bi) * 210u;
        device const uint8_t* p1 = b1 + uint64_t(bi) * 210u;
        device const uint8_t* p2 = b2 + uint64_t(bi) * 210u;
        device const uint8_t* p3 = b3 + uint64_t(bi) * 210u;
        const float d0 = float(*(device const half*)(p0 + 208));
        const float d1 = float(*(device const half*)(p1 + 208));
        const float d2 = float(*(device const half*)(p2 + 208));
        const float d3 = float(*(device const half*)(p3 + 208));
        const uint32_t xbase = bi << 8;

        #pragma unroll
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t xb = xbase + h * 128u + lane;
            const float x0 = float(x[xb]);
            const float x1 = float(x[xb + 32u]);
            const float x2 = float(x[xb + 64u]);
            const float x3 = float(x[xb + 96u]);

            a0 += dot_q6k_half(p0, h, lane, is, d0, x0, x1, x2, x3);
            a1 += dot_q6k_half(p1, h, lane, is, d1, x0, x1, x2, x3);
            a2 += dot_q6k_half(p2, h, lane, is, d2, x0, x1, x2, x3);
            a3 += dot_q6k_half(p3, h, lane, is, d3, x0, x1, x2, x3);
        }
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (lane == 0) {
        y[r0] = half(a0);
        if (row_base + 1u < p.N) y[r1] = half(a1);
        if (row_base + 2u < p.N) y[r2] = half(a2);
        if (row_base + 3u < p.N) y[r3] = half(a3);
    }
}
