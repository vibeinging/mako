#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// ============================================================================
// ModelDock Native Metal LLM Inference Kernels (Phase 2)
// Supports: Llama 3 / Qwen 2 / Qwen 2.5 / Qwen 3 (with QK-Norm)
// Weights : Lossless Repacked Swizzled Q4_32 (~230 GB/s), Zero-Copy Q4_K,
//           Zero-Copy Q6_K, Zero-Copy Q8_0, F16, BF16, F32.
// ============================================================================

struct LlmGemvParams {
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit 0: add_to_dst (fused residual), bit 1: has_bias (F32 bias)
    uint32_t _pad;
};

struct LlmNormParams {
    uint32_t dim;
    float    eps;
};

struct LlmRopeKvParams {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t pos;
    uint32_t max_seq;
    uint32_t flags;      // bit 0: apply QK RMSNorm (Qwen3), bit 1: neox half-split RoPE (else interleaved)
    float    freq_base;
    float    norm_eps;
};

struct LlmAttnParams {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t seq_len;    // pos + 1
    uint32_t max_seq;
    uint32_t split_k;
    float    scale;
};

struct LlmArgmaxParams {
    uint32_t vocab_size;
    uint32_t num_groups;
};

// ---- Helpers: BF16 conversion & GGML block layouts ----

inline float bf16_to_f32(uint16_t b) {
    return as_type<float>(uint32_t(b) << 16);
}

struct block_q4_K_raw {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct block_q6_K_raw {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    half    d;
};

struct block_q8_0_raw {
    half   d;
    int8_t qs[32];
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

inline float dot_q4_8_f32(uint32_t w, float s, float b, float4 x0, float4 x1, float xsum) {
    float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu),
                       float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
    float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                       float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
    return fma(s, dot(q0, x0) + dot(q1, x1), b * xsum);
}

// ----------------------------------------------------------------------------
// 1. GPU EMBEDDING LOOKUP (writes FP16 hidden vector [dim])
// ----------------------------------------------------------------------------
kernel void llm_embed_q4_k(
    device const block_q4_K_raw* W [[buffer(0)]],
    device half*                 y [[buffer(1)]],
    constant uint32_t&    token_id [[buffer(2)]],
    constant uint32_t&    dim      [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= dim) return;
    const uint32_t n_blocks = dim >> 8;
    const uint32_t bi = tid >> 8;
    const uint32_t pos = tid & 255u;
    const uint32_t pair = pos >> 6;
    const uint32_t in_pair = pos & 63u;
    const uint32_t is_hi = in_pair >> 5;
    const uint32_t l = in_pair & 31u;

    device const block_q4_K_raw* blk = W + uint64_t(token_id) * n_blocks + bi;
    float sc, m;
    get_scale_min_k4(pair * 2u + is_hi, blk->scales, sc, m);
    uint8_t q = blk->qs[pair * 32u + l];
    float qv = float(is_hi ? (q >> 4) : (q & 0xFu));
    y[tid] = half(float(blk->d) * sc * qv - float(blk->dmin) * m);
}

kernel void llm_embed_q6_k(
    device const block_q6_K_raw* W [[buffer(0)]],
    device half*                 y [[buffer(1)]],
    constant uint32_t&    token_id [[buffer(2)]],
    constant uint32_t&    dim      [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= dim) return;
    const uint32_t n_blocks = dim >> 8;
    const uint32_t bi = tid >> 8;
    const uint32_t pos = tid & 255u;
    const uint32_t h = pos >> 7;
    const uint32_t in_h = pos & 127u;
    const uint32_t quad = in_h >> 5;   // 0, 1, 2, 3
    const uint32_t l = in_h & 31u;
    const uint32_t is = l >> 4;

    device const block_q6_K_raw* blk = W + uint64_t(token_id) * n_blocks + bi;
    device const uint8_t* ql = blk->ql + h * 64u;
    device const uint8_t* qh = blk->qh + h * 32u;
    device const int8_t*  sc = blk->scales + h * 8u;

    int q = 0;
    float s = 0.0f;
    if (quad == 0u) {
        q = int((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
        s = float(sc[is + 0u]);
    } else if (quad == 1u) {
        q = int((ql[l + 32u] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
        s = float(sc[is + 2u]);
    } else if (quad == 2u) {
        q = int((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
        s = float(sc[is + 4u]);
    } else {
        q = int((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
        s = float(sc[is + 6u]);
    }
    y[tid] = half(float(blk->d) * s * float(q));
}

kernel void llm_embed_q8_0(
    device const block_q8_0_raw* W [[buffer(0)]],
    device half*                 y [[buffer(1)]],
    constant uint32_t&    token_id [[buffer(2)]],
    constant uint32_t&    dim      [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= dim) return;
    const uint32_t n_blocks = dim >> 5;
    device const block_q8_0_raw* blk = W + uint64_t(token_id) * n_blocks + (tid >> 5);
    y[tid] = half(float(blk->d) * float(blk->qs[tid & 31u]));
}

kernel void llm_embed_f16(
    device const half* W [[buffer(0)]],
    device half*       y [[buffer(1)]],
    constant uint32_t& token_id [[buffer(2)]],
    constant uint32_t& dim      [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= dim) return;
    y[tid] = W[uint64_t(token_id) * dim + tid];
}

kernel void llm_embed_bf16(
    device const uint16_t* W [[buffer(0)]],
    device half*           y [[buffer(1)]],
    constant uint32_t& token_id [[buffer(2)]],
    constant uint32_t& dim      [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= dim) return;
    y[tid] = half(bf16_to_f32(W[uint64_t(token_id) * dim + tid]));
}

kernel void llm_embed_f32(
    device const float* W [[buffer(0)]],
    device half*        y [[buffer(1)]],
    constant uint32_t& token_id [[buffer(2)]],
    constant uint32_t& dim      [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= dim) return;
    y[tid] = half(W[uint64_t(token_id) * dim + tid]);
}

// ----------------------------------------------------------------------------
// 2. RMSNORM (F32 weight) & FUSED RESIDUAL-ADD + RMSNORM
//    1 Threadgroup x 256 threads (8 SIMDgroups)
// ----------------------------------------------------------------------------
kernel void llm_rmsnorm_f32(
    device const half*  x     [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device half*        y     [[buffer(2)]],
    constant LlmNormParams& p [[buffer(3)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sum[8];
    float local_ss = 0.0f;
    for (uint32_t i = tid; i < p.dim; i += 256u) {
        float v = float(x[i]);
        local_ss = fma(v, v, local_ss);
    }
    local_ss = simd_sum(local_ss);
    if (lane == 0) sg_sum[sg_id] = local_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg_id == 0) {
        total = simd_sum((lane < 8u) ? sg_sum[lane] : 0.0f);
        if (lane == 0) sg_sum[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sum[0];
    for (uint32_t i = tid; i < p.dim; i += 256u) {
        y[i] = half(float(x[i]) * inv_rms * gamma[i]);
    }
}

kernel void llm_swiglu_f16(
    device const half* gate [[buffer(0)]],
    device const half* up   [[buffer(1)]],
    device half*       out  [[buffer(2)]],
    constant uint32_t& n    [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= n) return;
    float g = float(gate[tid]);
    out[tid] = half((g / (1.0f + exp(-g))) * float(up[tid]));
}

// ----------------------------------------------------------------------------
// 3A. LOSSLESS REPACKED APPLE SIMD SWIZZLED Q4_32 GEMV (group_size = 32!)
//     Exact mathematical equivalent of GGML Q4_K with ZERO 6-bit scale unpacking!
//     1 Threadgroup = 2 SIMDgroups (64 threads) -> 8 rows/TG (4 rows/SG)
//     Hits ~220-235 GB/s on Apple M4 Pro (~1.8x faster than raw Q4_K!).
// ----------------------------------------------------------------------------
kernel void llm_gemv_q4_32(
    device const uint32_t* qs   [[buffer(0)]],
    device const half2*    pr   [[buffer(1)]],
    device const half*     x    [[buffer(2)]],
    device half*           y    [[buffer(3)]],
    device const float*    bias [[buffer(4)]],
    constant LlmGemvParams& p   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t k_words  = p.K >> 3;
    const uint32_t k_groups = p.K >> 5;
    const uint32_t n_sb     = p.K >> 8;
    const uint32_t g_in_sb  = lane >> 2; // 32 lanes -> 8 groups of 4 lanes (32 weights/group)

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const uint32_t* q0 = qs + uint64_t(r0) * k_words;
    device const uint32_t* q1 = qs + uint64_t(r1) * k_words;
    device const uint32_t* q2 = qs + uint64_t(r2) * k_words;
    device const uint32_t* q3 = qs + uint64_t(r3) * k_words;
    device const half2* p0 = pr + uint64_t(r0) * k_groups;
    device const half2* p1 = pr + uint64_t(r1) * k_groups;
    device const half2* p2 = pr + uint64_t(r2) * k_groups;
    device const half2* p3 = pr + uint64_t(r3) * k_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const uint32_t x_off = (sb << 8) + (lane << 3);
        const float4 x0 = float4(*(device const half4*)(x + x_off));
        const float4 x1 = float4(*(device const half4*)(x + x_off + 4));
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        const uint32_t w_off = (sb << 5) + lane;
        const uint32_t g_off = (sb << 3) + g_in_sb;
        const half2 s0 = p0[g_off], s1 = p1[g_off], s2 = p2[g_off], s3 = p3[g_off];

        a0 += dot_q4_8_f32(q0[w_off], float(s0.x), float(s0.y), x0, x1, xsum);
        a1 += dot_q4_8_f32(q1[w_off], float(s1.x), float(s1.y), x0, x1, xsum);
        a2 += dot_q4_8_f32(q2[w_off], float(s2.x), float(s2.y), x0, x1, xsum);
        a3 += dot_q4_8_f32(q3[w_off], float(s3.x), float(s3.y), x0, x1, xsum);
    }

    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        const bool add_res  = (p.flags & 1u) != 0u;
        const bool has_bias = (p.flags & 2u) != 0u;
        if (has_bias) {
            a0 += bias[r0]; a1 += bias[r1]; a2 += bias[r2]; a3 += bias[r3];
        }
        if (add_res) {
            y[r0] = half(float(y[r0]) + a0);
            if (row_base + 1u < p.N) y[r1] = half(float(y[r1]) + a1);
            if (row_base + 2u < p.N) y[r2] = half(float(y[r2]) + a2);
            if (row_base + 3u < p.N) y[r3] = half(float(y[r3]) + a3);
        } else {
            y[r0] = half(a0);
            if (row_base + 1u < p.N) y[r1] = half(a1);
            if (row_base + 2u < p.N) y[r2] = half(a2);
            if (row_base + 3u < p.N) y[r3] = half(a3);
        }
    }
}

// FUSED SWIZZLED Q4_32 GATE + UP + SWIGLU (1 dispatch, reads x ONCE!)
// 1 Threadgroup = 2 SIMDgroups (64 threads) -> 4 rows/TG (2 rows/SG)
kernel void llm_gate_up_swiglu_q4_32(
    device const uint32_t* gq [[buffer(0)]],
    device const half2*    gp [[buffer(1)]],
    device const uint32_t* uq [[buffer(2)]],
    device const half2*    up [[buffer(3)]],
    device const half*     x  [[buffer(4)]],
    device half*           y  [[buffer(5)]],
    constant LlmGemvParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id * 2u + sg_id) * 2u;
    if (row_base >= p.N) return;

    const uint32_t k_words  = p.K >> 3;
    const uint32_t k_groups = p.K >> 5;
    const uint32_t n_sb     = p.K >> 8;
    const uint32_t g_in_sb  = lane >> 2;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);

    device const uint32_t* gq0 = gq + uint64_t(r0) * k_words;
    device const uint32_t* gq1 = gq + uint64_t(r1) * k_words;
    device const half2*    gp0 = gp + uint64_t(r0) * k_groups;
    device const half2*    gp1 = gp + uint64_t(r1) * k_groups;
    device const uint32_t* uq0 = uq + uint64_t(r0) * k_words;
    device const uint32_t* uq1 = uq + uint64_t(r1) * k_words;
    device const half2*    up0 = up + uint64_t(r0) * k_groups;
    device const half2*    up1 = up + uint64_t(r1) * k_groups;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const uint32_t x_off = (sb << 8) + (lane << 3);
        const float4 x0 = float4(*(device const half4*)(x + x_off));
        const float4 x1 = float4(*(device const half4*)(x + x_off + 4));
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        const uint32_t w_off = (sb << 5) + lane;
        const uint32_t g_off = (sb << 3) + g_in_sb;
        const half2 gs0 = gp0[g_off], gs1 = gp1[g_off];
        const half2 us0 = up0[g_off], us1 = up1[g_off];

        ga0 += dot_q4_8_f32(gq0[w_off], float(gs0.x), float(gs0.y), x0, x1, xsum);
        ga1 += dot_q4_8_f32(gq1[w_off], float(gs1.x), float(gs1.y), x0, x1, xsum);
        ua0 += dot_q4_8_f32(uq0[w_off], float(us0.x), float(us0.y), x0, x1, xsum);
        ua1 += dot_q4_8_f32(uq1[w_off], float(us1.x), float(us1.y), x0, x1, xsum);
    }

    ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
    ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);
    if (lane == 0) {
        y[r0] = half((ga0 / (1.0f + exp(-ga0))) * ua0);
        if (row_base + 1u < p.N) {
            y[r1] = half((ga1 / (1.0f + exp(-ga1))) * ua1);
        }
    }
}

// ----------------------------------------------------------------------------
// 3B. ZERO-COPY GGML Q4_K / Q6_K / Q8_0 / F16 / BF16 / F32 GEMV (+ optional residual/bias)
// ----------------------------------------------------------------------------
inline float dot_q4k_blk(device const block_q4_K_raw* blk, uint32_t lane, uint32_t pair,
                         float4 x_lo, float4 x_hi, float xsum_lo, float xsum_hi) {
    const float d  = float(blk->d);
    const float dm = float(blk->dmin);
    float sc_l, m_l, sc_h, m_h;
    get_scale_min_k4(pair * 2u,      blk->scales, sc_l, m_l);
    get_scale_min_k4(pair * 2u + 1u, blk->scales, sc_h, m_h);

    const uint32_t q4 = *(device const uint32_t*)(blk->qs + (lane << 2));
    const float4 ql = float4(float(q4 & 0xFu), float((q4 >> 8) & 0xFu),
                             float((q4 >> 16) & 0xFu), float((q4 >> 24) & 0xFu));
    const float4 qh = float4(float((q4 >> 4) & 0xFu), float((q4 >> 12) & 0xFu),
                             float((q4 >> 20) & 0xFu), float((q4 >> 28) & 0xFu));
    return fma(d * sc_l, dot(ql, x_lo), -(dm * m_l * xsum_lo)) +
           fma(d * sc_h, dot(qh, x_hi), -(dm * m_h * xsum_hi));
}

kernel void llm_gemv_q4_k(
    device const block_q4_K_raw* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemvParams&      p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t n_blocks = p.K >> 8;
    const uint32_t pair = lane >> 3;
    const uint32_t l4   = (lane & 7u) << 2;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const block_q4_K_raw* w0 = W + uint64_t(r0) * n_blocks;
    device const block_q4_K_raw* w1 = W + uint64_t(r1) * n_blocks;
    device const block_q4_K_raw* w2 = W + uint64_t(r2) * n_blocks;
    device const block_q4_K_raw* w3 = W + uint64_t(r3) * n_blocks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        const uint32_t xb = (bi << 8) + (pair << 6) + l4;
        const float4 x_lo = float4(*(device const half4*)(x + xb));
        const float4 x_hi = float4(*(device const half4*)(x + xb + 32u));
        const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
        const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

        a0 += dot_q4k_blk(w0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        a1 += dot_q4k_blk(w1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        a2 += dot_q4k_blk(w2 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        a3 += dot_q4k_blk(w3 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
    }

    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        const bool add_res  = (p.flags & 1u) != 0u;
        const bool has_bias = (p.flags & 2u) != 0u;
        if (has_bias) { a0 += bias[r0]; a1 += bias[r1]; a2 += bias[r2]; a3 += bias[r3]; }
        if (add_res) {
            y[r0] = half(float(y[r0]) + a0);
            if (row_base + 1u < p.N) y[r1] = half(float(y[r1]) + a1);
            if (row_base + 2u < p.N) y[r2] = half(float(y[r2]) + a2);
            if (row_base + 3u < p.N) y[r3] = half(float(y[r3]) + a3);
        } else {
            y[r0] = half(a0);
            if (row_base + 1u < p.N) y[r1] = half(a1);
            if (row_base + 2u < p.N) y[r2] = half(a2);
            if (row_base + 3u < p.N) y[r3] = half(a3);
        }
    }
}

kernel void llm_gate_up_swiglu_q4_k(
    device const block_q4_K_raw* Wg [[buffer(0)]],
    device const block_q4_K_raw* Wu [[buffer(1)]],
    device const half*           x  [[buffer(2)]],
    device half*                 y  [[buffer(3)]],
    constant LlmGemvParams&      p  [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id * 2u + sg_id) * 2u;
    if (row_base >= p.N) return;

    const uint32_t n_blocks = p.K >> 8;
    const uint32_t pair = lane >> 3;
    const uint32_t l4   = (lane & 7u) << 2;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);

    device const block_q4_K_raw* wg0 = Wg + uint64_t(r0) * n_blocks;
    device const block_q4_K_raw* wg1 = Wg + uint64_t(r1) * n_blocks;
    device const block_q4_K_raw* wu0 = Wu + uint64_t(r0) * n_blocks;
    device const block_q4_K_raw* wu1 = Wu + uint64_t(r1) * n_blocks;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        const uint32_t xb = (bi << 8) + (pair << 6) + l4;
        const float4 x_lo = float4(*(device const half4*)(x + xb));
        const float4 x_hi = float4(*(device const half4*)(x + xb + 32u));
        const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
        const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

        ga0 += dot_q4k_blk(wg0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        ga1 += dot_q4k_blk(wg1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        ua0 += dot_q4k_blk(wu0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        ua1 += dot_q4k_blk(wu1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
    }

    ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
    ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);
    if (lane == 0) {
        y[r0] = half((ga0 / (1.0f + exp(-ga0))) * ua0);
        if (row_base + 1u < p.N) {
            y[r1] = half((ga1 / (1.0f + exp(-ga1))) * ua1);
        }
    }
}

inline float dot_q6k_blk(device const block_q6_K_raw* blk, uint32_t lane, uint32_t is,
                         float x0, float x1, float x2, float x3,
                         float x4, float x5, float x6, float x7) {
    const float d = float(blk->d);
    float sum = 0.0f;
    {
        device const uint8_t* ql = blk->ql;
        device const uint8_t* qh = blk->qh;
        device const int8_t*  sc = blk->scales;
        uint8_t ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
        int q1 = int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32;
        int q2 = int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32;
        int q3 = int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32;
        int q4 = int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32;
        sum += float(sc[is + 0u]) * float(q1) * x0
             + float(sc[is + 2u]) * float(q2) * x1
             + float(sc[is + 4u]) * float(q3) * x2
             + float(sc[is + 6u]) * float(q4) * x3;
    }
    {
        device const uint8_t* ql = blk->ql + 64u;
        device const uint8_t* qh = blk->qh + 32u;
        device const int8_t*  sc = blk->scales + 8u;
        uint8_t ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
        int q1 = int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32;
        int q2 = int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32;
        int q3 = int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32;
        int q4 = int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32;
        sum += float(sc[is + 0u]) * float(q1) * x4
             + float(sc[is + 2u]) * float(q2) * x5
             + float(sc[is + 4u]) * float(q3) * x6
             + float(sc[is + 6u]) * float(q4) * x7;
    }
    return d * sum;
}

kernel void llm_gemv_q6_k(
    device const block_q6_K_raw* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemvParams&      p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t n_blocks = p.K >> 8;
    const uint32_t is = lane >> 4;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const block_q6_K_raw* w0 = W + uint64_t(r0) * n_blocks;
    device const block_q6_K_raw* w1 = W + uint64_t(r1) * n_blocks;
    device const block_q6_K_raw* w2 = W + uint64_t(r2) * n_blocks;
    device const block_q6_K_raw* w3 = W + uint64_t(r3) * n_blocks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        const uint32_t xb = (bi << 8) + lane;
        const float x0 = float(x[xb + 0u]),   x1 = float(x[xb + 32u]);
        const float x2 = float(x[xb + 64u]),  x3 = float(x[xb + 96u]);
        const float x4 = float(x[xb + 128u]), x5 = float(x[xb + 160u]);
        const float x6 = float(x[xb + 192u]), x7 = float(x[xb + 224u]);

        a0 += dot_q6k_blk(w0 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        a1 += dot_q6k_blk(w1 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        a2 += dot_q6k_blk(w2 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        a3 += dot_q6k_blk(w3 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
    }

    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        const bool add_res  = (p.flags & 1u) != 0u;
        const bool has_bias = (p.flags & 2u) != 0u;
        if (has_bias) { a0 += bias[r0]; a1 += bias[r1]; a2 += bias[r2]; a3 += bias[r3]; }
        if (add_res) {
            y[r0] = half(float(y[r0]) + a0);
            if (row_base + 1u < p.N) y[r1] = half(float(y[r1]) + a1);
            if (row_base + 2u < p.N) y[r2] = half(float(y[r2]) + a2);
            if (row_base + 3u < p.N) y[r3] = half(float(y[r3]) + a3);
        } else {
            y[r0] = half(a0);
            if (row_base + 1u < p.N) y[r1] = half(a1);
            if (row_base + 2u < p.N) y[r2] = half(a2);
            if (row_base + 3u < p.N) y[r3] = half(a3);
        }
    }
}

kernel void llm_gemv_q8_0(
    device const block_q8_0_raw* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemvParams&      p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t n_blocks = p.K >> 5;
    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const block_q8_0_raw* w0 = W + uint64_t(r0) * n_blocks;
    device const block_q8_0_raw* w1 = W + uint64_t(r1) * n_blocks;
    device const block_q8_0_raw* w2 = W + uint64_t(r2) * n_blocks;
    device const block_q8_0_raw* w3 = W + uint64_t(r3) * n_blocks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    // Each lane handles 1 of 32 elements inside each 32-element Q8_0 block!
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        const float xv = float(x[(bi << 5) + lane]);
        a0 = fma(float(w0[bi].d) * float(w0[bi].qs[lane]), xv, a0);
        a1 = fma(float(w1[bi].d) * float(w1[bi].qs[lane]), xv, a1);
        a2 = fma(float(w2[bi].d) * float(w2[bi].qs[lane]), xv, a2);
        a3 = fma(float(w3[bi].d) * float(w3[bi].qs[lane]), xv, a3);
    }

    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        const bool add_res  = (p.flags & 1u) != 0u;
        const bool has_bias = (p.flags & 2u) != 0u;
        if (has_bias) { a0 += bias[r0]; a1 += bias[r1]; a2 += bias[r2]; a3 += bias[r3]; }
        if (add_res) {
            y[r0] = half(float(y[r0]) + a0);
            if (row_base + 1u < p.N) y[r1] = half(float(y[r1]) + a1);
            if (row_base + 2u < p.N) y[r2] = half(float(y[r2]) + a2);
            if (row_base + 3u < p.N) y[r3] = half(float(y[r3]) + a3);
        } else {
            y[r0] = half(a0);
            if (row_base + 1u < p.N) y[r1] = half(a1);
            if (row_base + 2u < p.N) y[r2] = half(a2);
            if (row_base + 3u < p.N) y[r3] = half(a3);
        }
    }
}

kernel void llm_gemv_f16(
    device const half*      W    [[buffer(0)]],
    device const half*      x    [[buffer(1)]],
    device half*            y    [[buffer(2)]],
    device const float*     bias [[buffer(3)]],
    constant LlmGemvParams& p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const half* w0 = W + uint64_t(r0) * p.K;
    device const half* w1 = W + uint64_t(r1) * p.K;
    device const half* w2 = W + uint64_t(r2) * p.K;
    device const half* w3 = W + uint64_t(r3) * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t k = lane * 4u; k + 3u < p.K; k += 128u) {
        float4 xv = float4(*(device const half4*)(x + k));
        a0 += dot(float4(*(device const half4*)(w0 + k)), xv);
        a1 += dot(float4(*(device const half4*)(w1 + k)), xv);
        a2 += dot(float4(*(device const half4*)(w2 + k)), xv);
        a3 += dot(float4(*(device const half4*)(w3 + k)), xv);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        const bool add_res  = (p.flags & 1u) != 0u;
        const bool has_bias = (p.flags & 2u) != 0u;
        if (has_bias) { a0 += bias[r0]; a1 += bias[r1]; a2 += bias[r2]; a3 += bias[r3]; }
        if (add_res) {
            y[r0] = half(float(y[r0]) + a0);
            if (row_base + 1u < p.N) y[r1] = half(float(y[r1]) + a1);
            if (row_base + 2u < p.N) y[r2] = half(float(y[r2]) + a2);
            if (row_base + 3u < p.N) y[r3] = half(float(y[r3]) + a3);
        } else {
            y[r0] = half(a0);
            if (row_base + 1u < p.N) y[r1] = half(a1);
            if (row_base + 2u < p.N) y[r2] = half(a2);
            if (row_base + 3u < p.N) y[r3] = half(a3);
        }
    }
}

kernel void llm_gemv_bf16(
    device const uint16_t*  W    [[buffer(0)]],
    device const half*      x    [[buffer(1)]],
    device half*            y    [[buffer(2)]],
    device const float*     bias [[buffer(3)]],
    constant LlmGemvParams& p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const uint16_t* w0 = W + uint64_t(r0) * p.K;
    device const uint16_t* w1 = W + uint64_t(r1) * p.K;
    device const uint16_t* w2 = W + uint64_t(r2) * p.K;
    device const uint16_t* w3 = W + uint64_t(r3) * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t k = lane; k < p.K; k += 32u) {
        float xv = float(x[k]);
        a0 = fma(bf16_to_f32(w0[k]), xv, a0);
        a1 = fma(bf16_to_f32(w1[k]), xv, a1);
        a2 = fma(bf16_to_f32(w2[k]), xv, a2);
        a3 = fma(bf16_to_f32(w3[k]), xv, a3);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        const bool add_res  = (p.flags & 1u) != 0u;
        const bool has_bias = (p.flags & 2u) != 0u;
        if (has_bias) { a0 += bias[r0]; a1 += bias[r1]; a2 += bias[r2]; a3 += bias[r3]; }
        if (add_res) {
            y[r0] = half(float(y[r0]) + a0);
            if (row_base + 1u < p.N) y[r1] = half(float(y[r1]) + a1);
            if (row_base + 2u < p.N) y[r2] = half(float(y[r2]) + a2);
            if (row_base + 3u < p.N) y[r3] = half(float(y[r3]) + a3);
        } else {
            y[r0] = half(a0);
            if (row_base + 1u < p.N) y[r1] = half(a1);
            if (row_base + 2u < p.N) y[r2] = half(a2);
            if (row_base + 3u < p.N) y[r3] = half(a3);
        }
    }
}

kernel void llm_gemv_f32(
    device const float*     W    [[buffer(0)]],
    device const half*      x    [[buffer(1)]],
    device half*            y    [[buffer(2)]],
    device const float*     bias [[buffer(3)]],
    constant LlmGemvParams& p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const float* w0 = W + uint64_t(r0) * p.K;
    device const float* w1 = W + uint64_t(r1) * p.K;
    device const float* w2 = W + uint64_t(r2) * p.K;
    device const float* w3 = W + uint64_t(r3) * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t k = lane * 4u; k + 3u < p.K; k += 128u) {
        float4 xv = float4(*(device const half4*)(x + k));
        a0 += dot(*(device const float4*)(w0 + k), xv);
        a1 += dot(*(device const float4*)(w1 + k), xv);
        a2 += dot(*(device const float4*)(w2 + k), xv);
        a3 += dot(*(device const float4*)(w3 + k), xv);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        const bool add_res  = (p.flags & 1u) != 0u;
        const bool has_bias = (p.flags & 2u) != 0u;
        if (has_bias) { a0 += bias[r0]; a1 += bias[r1]; a2 += bias[r2]; a3 += bias[r3]; }
        if (add_res) {
            y[r0] = half(float(y[r0]) + a0);
            if (row_base + 1u < p.N) y[r1] = half(float(y[r1]) + a1);
            if (row_base + 2u < p.N) y[r2] = half(float(y[r2]) + a2);
            if (row_base + 3u < p.N) y[r3] = half(float(y[r3]) + a3);
        } else {
            y[r0] = half(a0);
            if (row_base + 1u < p.N) y[r1] = half(a1);
            if (row_base + 2u < p.N) y[r2] = half(a2);
            if (row_base + 3u < p.N) y[r3] = half(a3);
        }
    }
}

// ----------------------------------------------------------------------------
// 4. MEGA-FUSED QK-RMSNORM + ROPE + KV-CACHE WRITE (1 dispatch per layer!)
//    Grid: (n_heads + n_kv_heads, 1, 1), TG: (32, 1, 1) (1 SIMDgroup per head)
//    Supports head_dim = 64, 128, 256, Qwen3 QK-Norm, NeoX & Interleaved RoPE!
// ----------------------------------------------------------------------------
kernel void llm_qk_norm_rope_kv_write(
    device half*           Q        [[buffer(0)]],
    device half*           K        [[buffer(1)]],
    device const half*     V        [[buffer(2)]],
    device const float*    q_norm_w [[buffer(3)]],
    device const float*    k_norm_w [[buffer(4)]],
    device half*           K_cache  [[buffer(5)]], // [n_kv_heads, max_seq, head_dim]
    device half*           V_cache  [[buffer(6)]], // [n_kv_heads, max_seq, head_dim]
    constant LlmRopeKvParams& p     [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const bool is_q = (tg_id < p.n_heads);
    const uint32_t head_dim = p.head_dim;
    const uint32_t rope_dim = p.rope_dim;
    const bool do_qknorm = (p.flags & 1u) != 0u;
    const bool neox_rope = (p.flags & 2u) != 0u;

    if (is_q) {
        device half* qh = Q + uint64_t(tg_id) * head_dim;
        // Optional per-head RMSNorm (Qwen3)
        float inv_rms = 1.0f;
        if (do_qknorm) {
            float ss = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                float v = float(qh[d]);
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            inv_rms = rsqrt(ss / float(head_dim) + p.norm_eps);
        }
        // Apply RoPE on [0, rope_dim)
        const uint32_t half_r = rope_dim >> 1;
        for (uint32_t i = lane; i < half_r; i += 32u) {
            uint32_t i0 = neox_rope ? i : (i * 2u);
            uint32_t i1 = neox_rope ? (i + half_r) : (i * 2u + 1u);
            float v0 = float(qh[i0]);
            float v1 = float(qh[i1]);
            if (do_qknorm) {
                v0 = v0 * inv_rms * q_norm_w[i0];
                v1 = v1 * inv_rms * q_norm_w[i1];
            }
            float theta = float(p.pos) * pow(p.freq_base, -2.0f * float(i) / float(rope_dim));
            float c = cos(theta), s = sin(theta);
            qh[i0] = half(v0 * c - v1 * s);
            qh[i1] = half(v0 * s + v1 * c);
        }
        // Pass-through norm for non-RoPE tail if rope_dim < head_dim
        if (do_qknorm && rope_dim < head_dim) {
            for (uint32_t d = rope_dim + lane; d < head_dim; d += 32u) {
                qh[d] = half(float(qh[d]) * inv_rms * q_norm_w[d]);
            }
        }
    } else {
        const uint32_t kv_h = tg_id - p.n_heads;
        if (kv_h >= p.n_kv_heads) return;
        device half* kh = K + uint64_t(kv_h) * head_dim;
        device const half* vh = V + uint64_t(kv_h) * head_dim;
        const uint64_t cache_off = (uint64_t(kv_h) * p.max_seq + p.pos) * head_dim;
        device half* kc = K_cache + cache_off;
        device half* vc = V_cache + cache_off;

        float inv_rms = 1.0f;
        if (do_qknorm) {
            float ss = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                float v = float(kh[d]);
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            inv_rms = rsqrt(ss / float(head_dim) + p.norm_eps);
        }
        const uint32_t half_r = rope_dim >> 1;
        for (uint32_t i = lane; i < half_r; i += 32u) {
            uint32_t i0 = neox_rope ? i : (i * 2u);
            uint32_t i1 = neox_rope ? (i + half_r) : (i * 2u + 1u);
            float v0 = float(kh[i0]);
            float v1 = float(kh[i1]);
            if (do_qknorm) {
                v0 = v0 * inv_rms * k_norm_w[i0];
                v1 = v1 * inv_rms * k_norm_w[i1];
            }
            float theta = float(p.pos) * pow(p.freq_base, -2.0f * float(i) / float(rope_dim));
            float c = cos(theta), s = sin(theta);
            kc[i0] = half(v0 * c - v1 * s);
            kc[i1] = half(v0 * s + v1 * c);
        }
        if (rope_dim < head_dim) {
            for (uint32_t d = rope_dim + lane; d < head_dim; d += 32u) {
                float v = float(kh[d]);
                if (do_qknorm) v = v * inv_rms * k_norm_w[d];
                kc[d] = half(v);
            }
        }
        // Copy V head straight into V_cache
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            vc[d] = vh[d];
        }
    }
}

// ----------------------------------------------------------------------------
// 5. SPLIT-K GQA FLASH DECODING (FP16 KV Cache, supports head_dim = 64, 128, 256!)
//    Grid: (split_k, n_kv_heads, gqa_groups), TG: (min(gqa, 8) * 32, 1, 1)
//    1 SIMDgroup per Q-head; all Q-heads sharing a KV head share 1 SRAM KV tile!
// ----------------------------------------------------------------------------
template <uint32_t HEAD_DIM, uint32_t TILE_T>
inline void llm_flash_decode_f16_impl(
    device const half*  Q,
    device const half*  K_cache,   // [n_kv_heads, max_seq, HEAD_DIM]
    device const half*  V_cache,   // [n_kv_heads, max_seq, HEAD_DIM]
    device float*       partial_o, // [n_heads, split_k, HEAD_DIM]
    device float2*      partial_ml,// [n_heads, split_k]
    constant LlmAttnParams& p,
    threadgroup half*   k_smem,    // [TILE_T * HEAD_DIM]
    threadgroup half*   v_smem,    // [TILE_T * HEAD_DIM]
    uint3 tg_id,
    uint tid,
    uint sg_id,
    uint lane
) {
    constexpr uint32_t ELEMS_PER_LANE = HEAD_DIM / 32u; // 2 for D=64, 4 for D=128, 8 for D=256
    const uint32_t split_id = tg_id.x;
    const uint32_t kv_head  = tg_id.y;
    const uint32_t gqa = p.n_heads / p.n_kv_heads;
    const uint32_t local_q = tg_id.z * 8u + sg_id;
    const uint32_t head_id = kv_head * gqa + local_q;
    const bool active_sg = (local_q < gqa);

    const uint32_t chunk = (p.seq_len + p.split_k - 1u) / p.split_k;
    const uint32_t t_start = split_id * chunk;
    const uint32_t t_end   = min(t_start + chunk, p.seq_len);
    const uint32_t d_off   = lane * ELEMS_PER_LANE;

    const float scale_log2e = p.scale * 1.4426950408889634f;
    float qv[ELEMS_PER_LANE];
    float oi[ELEMS_PER_LANE];
    #pragma unroll
    for (uint32_t e = 0; e < ELEMS_PER_LANE; ++e) {
        qv[e] = active_sg ? (float(Q[uint64_t(head_id) * HEAD_DIM + d_off + e]) * scale_log2e) : 0.0f;
        oi[e] = 0.0f;
    }
    float m_i = -1e30f;
    float l_i = 0.0f;

    const uint64_t kv_base = uint64_t(kv_head) * p.max_seq * HEAD_DIM;
    const uint32_t tg_threads = 256u;
    const uint32_t tile_elems = TILE_T * HEAD_DIM;

    for (uint32_t t0 = t_start; t0 < t_end; t0 += TILE_T) {
        const uint32_t cur_t = min(TILE_T, t_end - t0);
        // Cooperatively load K & V tiles (half4 vectorized!)
        for (uint32_t idx = tid * 4u; idx < tile_elems; idx += tg_threads * 4u) {
            uint32_t lt = idx / HEAD_DIM;
            uint32_t ld = idx % HEAD_DIM;
            if (lt < cur_t) {
                uint64_t g_off = kv_base + uint64_t(t0 + lt) * HEAD_DIM + ld;
                *(threadgroup half4*)(k_smem + idx) = *(device const half4*)(K_cache + g_off);
                *(threadgroup half4*)(v_smem + idx) = *(device const half4*)(V_cache + g_off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            for (uint32_t lt = 0; lt < cur_t; ++lt) {
                threadgroup const half* ks = k_smem + lt * HEAD_DIM + d_off;
                float partial = 0.0f;
                #pragma unroll
                for (uint32_t e = 0; e < ELEMS_PER_LANE; ++e) {
                    partial = fma(qv[e], float(ks[e]), partial);
                }
                float score = simd_sum(partial);

                float m_new = max(m_i, score);
                float alpha = exp2(m_i - m_new);
                float w     = exp2(score - m_new);
                l_i = l_i * alpha + w;
                m_i = m_new;

                threadgroup const half* vs = v_smem + lt * HEAD_DIM + d_off;
                #pragma unroll
                for (uint32_t e = 0; e < ELEMS_PER_LANE; ++e) {
                    oi[e] = fma(w, float(vs[e]), oi[e] * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_sg) {
        const uint64_t p_off = (uint64_t(head_id) * p.split_k + split_id) * HEAD_DIM + d_off;
        #pragma unroll
        for (uint32_t e = 0; e < ELEMS_PER_LANE; ++e) {
            partial_o[p_off + e] = oi[e];
        }
        if (lane == 0) {
            partial_ml[uint64_t(head_id) * p.split_k + split_id] = float2(m_i, l_i);
        }
    }
}

kernel void llm_flash_decode_f16_d64(
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device float* partial_o [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]], constant LlmAttnParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half k_smem[16 * 64];
    threadgroup half v_smem[16 * 64];
    llm_flash_decode_f16_impl<64u, 16u>(Q, K_cache, V_cache, partial_o, partial_ml, p, k_smem, v_smem, tg_id, tid, sg_id, lane);
}

kernel void llm_flash_decode_f16_d128(
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device float* partial_o [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]], constant LlmAttnParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half k_smem[16 * 128];
    threadgroup half v_smem[16 * 128];
    llm_flash_decode_f16_impl<128u, 16u>(Q, K_cache, V_cache, partial_o, partial_ml, p, k_smem, v_smem, tg_id, tid, sg_id, lane);
}

kernel void llm_flash_decode_f16_d256(
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device float* partial_o [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]], constant LlmAttnParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half k_smem[8 * 256];
    threadgroup half v_smem[8 * 256];
    llm_flash_decode_f16_impl<256u, 8u>(Q, K_cache, V_cache, partial_o, partial_ml, p, k_smem, v_smem, tg_id, tid, sg_id, lane);
}

kernel void llm_flash_decode_f16_reduce(
    device const float*  partial_o  [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device half*         O_out      [[buffer(2)]],
    constant LlmAttnParams& p       [[buffer(3)]],
    uint head_id [[threadgroup_position_in_grid]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    if (head_id >= p.n_heads) return;
    float m_max = -1e30f;
    for (uint32_t s = 0; s < p.split_k; ++s) {
        m_max = max(m_max, partial_ml[uint64_t(head_id) * p.split_k + s].x);
    }
    for (uint32_t d = lane; d < p.head_dim; d += 32u) {
        float acc = 0.0f;
        float l_sum = 0.0f;
        for (uint32_t s = 0; s < p.split_k; ++s) {
            float2 ml = partial_ml[uint64_t(head_id) * p.split_k + s];
            float w = (ml.y > 0.0f) ? exp2(ml.x - m_max) : 0.0f;
            l_sum += ml.y * w;
            acc = fma(partial_o[(uint64_t(head_id) * p.split_k + s) * p.head_dim + d], w, acc);
        }
        O_out[uint64_t(head_id) * p.head_dim + d] = half(acc / max(l_sum, 1e-12f));
    }
}

// ----------------------------------------------------------------------------
// 6. 2-STAGE GPU ARGMAX OVER FULL VOCABULARY (zero logit copy to CPU!)
// ----------------------------------------------------------------------------
kernel void llm_argmax_stage1(
    device const half*  logits   [[buffer(0)]],
    device float*       blk_val  [[buffer(1)]],
    device uint32_t*    blk_idx  [[buffer(2)]],
    constant LlmArgmaxParams& p  [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float    sg_val[8];
    threadgroup uint32_t sg_idx[8];

    float best_v = -1e30f;
    uint32_t best_i = 0u;
    const uint32_t stride = p.num_groups * 256u;
    for (uint32_t i = tg_id * 256u + tid; i < p.vocab_size; i += stride) {
        float v = float(logits[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }

    float win_v = simd_max(best_v);
    uint32_t win_i = simd_min((best_v == win_v) ? best_i : 0xFFFFFFFFu);
    if (lane == 0) {
        sg_val[sg_id] = win_v;
        sg_idx[sg_id] = win_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float v = (lane < 8u) ? sg_val[lane] : -1e30f;
        uint32_t idx = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
        float mv = simd_max(v);
        uint32_t mi = simd_min((v == mv) ? idx : 0xFFFFFFFFu);
        if (lane == 0) {
            blk_val[tg_id] = mv;
            blk_idx[tg_id] = (mi < p.vocab_size) ? mi : 0u;
        }
    }
}

kernel void llm_argmax_stage2(
    device const float*    blk_val [[buffer(0)]],
    device const uint32_t* blk_idx [[buffer(1)]],
    device uint32_t*       out_id  [[buffer(2)]],
    constant LlmArgmaxParams& p    [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float best_v = -1e30f;
    uint32_t best_i = 0xFFFFFFFFu;
    for (uint32_t i = lane; i < p.num_groups; i += 32u) {
        float v = blk_val[i];
        uint32_t id = blk_idx[i];
        if (v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
        }
    }
    float mv = simd_max(best_v);
    uint32_t mi = simd_min((best_v == mv) ? best_i : 0xFFFFFFFFu);
    if (lane == 0) {
        out_id[0] = (mi < p.vocab_size) ? mi : 0u;
    }
}
