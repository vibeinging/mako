#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// ModelDock Native Metal Kernels for DFlash2 Block-Diffusion Drafter
// Exact math matching llama.cpp dflash / dflash2 reference:
//   - Feature fusion encoder (optional per-layer fc_norm -> fc -> enc.output_norm -> KV inject)
//   - Full head_dim NeoX split-half RoPE (e.g. rope_dim=128)
//   - Dynamic K-tap grouped causal block convolution (side 0 pre-op, side 1 post-op + residual)
//   - Sliding-window GQA attention over persistent FP16 KV cache + transient block KV
//   - Zero-spill register-accumulated Batched GEMM (Q4_32, Q4_K, Q6_K, Q8_0, F16, BF16, F32)
//   - Zero-spill 2-stage GPU Top-K (K <= 16) for CPU selector lattice walk
// ============================================================================

struct Df2EmbedParams {
    uint32_t B;
    uint32_t hidden;
    float    scale; // 0.0f -> disabled (1.0f)
    uint32_t emb_fmt; // 0=Q4_K, 1=Q5_K, 2=Q6_K, 3=Q8_0, 4=F16, 5=BF16, 6=F32
    uint32_t token_ids[16];
};

struct Df2NormParams {
    uint32_t B;
    uint32_t D;
    float    eps;
    uint32_t _pad;
};

struct Df2FcNormParams {
    uint32_t B;
    uint32_t hidden;
    uint32_t n_target_layers;
    float    eps;
};

struct Df2GemmParams {
    uint32_t N;
    uint32_t K;
    uint32_t B;
    uint32_t flags;       // bit 0: apply logit_scale / pre-softcap
    float    logit_scale; // if != 0.0f
    float    softcap;     // if > 0.0f
};

struct Df2ConvParams {
    uint32_t B;
    uint32_t H;
    uint32_t kernel_size;
    uint32_t group_size;
    uint32_t side;         // 0 = pre, 1 = post
    uint32_t add_residual; // 1 = accumulate into out_buf
};

struct Df2InjectKvParams {
    uint32_t count;
    uint32_t start_pos;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t cache_cap;
    uint32_t cache_mask; // non-zero iff power-of-2 ring buffer
    float    freq_base;
    float    eps;
    uint32_t has_k_norm;
};

struct Df2BlockQkvParams {
    uint32_t B;
    uint32_t anchor_pos;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    float    freq_base;
    float    eps;
    uint32_t has_q_norm;
    uint32_t has_k_norm;
};

struct Df2AttnParams {
    uint32_t B;
    uint32_t anchor_pos;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t sliding_window; // 0 = full context
    uint32_t causal;         // 1 = causal within block, 0 = bidirectional within block
    uint32_t cache_cap;
    uint32_t cache_mask;     // non-zero iff power-of-2 ring buffer
    float    scale;
};

struct Df2TopKParams {
    uint32_t vocab_size;
    uint32_t num_groups;
    uint32_t top_k;
    uint32_t n_rows;
};

// ----------------------------------------------------------------------------
// Quantized Block Layouts (matching GGML exact binary format)
// ----------------------------------------------------------------------------
struct block_q4_K_raw {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct block_q5_K_raw {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qh[32];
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

inline void df2_get_scale_min_k4(uint32_t j, device const uint8_t* q, thread float& sc, thread float& m) {
    if (j < 4u) {
        sc = float(q[j] & 63u);
        m  = float(q[j + 4u] & 63u);
    } else {
        sc = float((q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4));
        m  = float((q[j + 4u] >> 4)   | ((q[j]      >> 6) << 4));
    }
}

inline float df2_post_logit(float v, constant Df2GemmParams& p) {
    if ((p.flags & 1u) != 0u) {
        if (p.logit_scale != 0.0f) {
            v *= p.logit_scale;
        }
        if (p.softcap > 0.0f) {
            v = p.softcap * tanh(v / p.softcap);
        }
    }
    return v;
}

inline float df2_bf16_to_f32(uint16_t raw) {
    return as_type<float>(uint32_t(raw) << 16);
}

inline void df2_store_8(device float* y, uint32_t b_base, uint32_t cur_b, uint32_t n,
                        constant Df2GemmParams& p, uint32_t lane,
                        float a0, float a1, float a2, float a3,
                        float a4, float a5, float a6, float a7) {
    a0 = simd_sum(a0); if (lane == 0u) y[uint64_t(b_base + 0u) * p.N + n] = df2_post_logit(a0, p);
    if (cur_b > 1u) { a1 = simd_sum(a1); if (lane == 0u) y[uint64_t(b_base + 1u) * p.N + n] = df2_post_logit(a1, p); }
    if (cur_b > 2u) { a2 = simd_sum(a2); if (lane == 0u) y[uint64_t(b_base + 2u) * p.N + n] = df2_post_logit(a2, p); }
    if (cur_b > 3u) { a3 = simd_sum(a3); if (lane == 0u) y[uint64_t(b_base + 3u) * p.N + n] = df2_post_logit(a3, p); }
    if (cur_b > 4u) { a4 = simd_sum(a4); if (lane == 0u) y[uint64_t(b_base + 4u) * p.N + n] = df2_post_logit(a4, p); }
    if (cur_b > 5u) { a5 = simd_sum(a5); if (lane == 0u) y[uint64_t(b_base + 5u) * p.N + n] = df2_post_logit(a5, p); }
    if (cur_b > 6u) { a6 = simd_sum(a6); if (lane == 0u) y[uint64_t(b_base + 6u) * p.N + n] = df2_post_logit(a6, p); }
    if (cur_b > 7u) { a7 = simd_sum(a7); if (lane == 0u) y[uint64_t(b_base + 7u) * p.N + n] = df2_post_logit(a7, p); }
}

// ----------------------------------------------------------------------------
// 1. Batched Token Embedding Lookup (Q4_K/Q5_K/Q6_K/Q8_0/F16/BF16/F32 -> FP32 [B, hidden])
//    Grid: ((hidden + 127) / 128, B, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void df2_embed_batch_q4k(
    device const uint8_t*    W   [[buffer(0)]],
    device float*            out [[buffer(1)]],
    constant Df2EmbedParams& p   [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint32_t d = gid.x;
    const uint32_t b = gid.y;
    if (d >= p.hidden || b >= p.B) return;

    const uint32_t token_id = p.token_ids[b];
    float v = 0.0f;
    if (p.emb_fmt == 0u) { // Q4_K
        const uint32_t n_blocks = p.hidden >> 8;
        const uint32_t bi = d >> 8;
        const uint32_t pos = d & 255u;
        const uint32_t pair = pos >> 6;
        const uint32_t in_pair = pos & 63u;
        const uint32_t is_hi = in_pair >> 5;
        const uint32_t l = in_pair & 31u;
        device const block_q4_K_raw* blk = (device const block_q4_K_raw*)W + uint64_t(token_id) * n_blocks + bi;
        float sc, m;
        df2_get_scale_min_k4(pair * 2u + is_hi, blk->scales, sc, m);
        uint8_t q = blk->qs[pair * 32u + l];
        v = float(blk->d) * sc * float(is_hi ? (q >> 4) : (q & 0xFu)) - float(blk->dmin) * m;
    } else if (p.emb_fmt == 1u) { // Q5_K
        const uint32_t n_blocks = p.hidden >> 8;
        const uint32_t bi = d >> 8;
        const uint32_t pos = d & 255u;
        const uint32_t pair = pos >> 6;
        const uint32_t in_pair = pos & 63u;
        const uint32_t is_hi = in_pair >> 5;
        const uint32_t l = in_pair & 31u;
        device const block_q5_K_raw* blk = (device const block_q5_K_raw*)W + uint64_t(token_id) * n_blocks + bi;
        float sc, m;
        df2_get_scale_min_k4(pair * 2u + is_hi, blk->scales, sc, m);
        uint8_t q = blk->qs[pair * 32u + l];
        uint32_t ql = is_hi ? (q >> 4) : (q & 0xFu);
        uint32_t qh = ((blk->qh[l] >> (pair * 2u + is_hi)) & 1u) << 4;
        v = float(blk->d) * sc * float(ql | qh) - float(blk->dmin) * m;
    } else if (p.emb_fmt == 2u) { // Q6_K
        const uint32_t n_blocks = p.hidden >> 8;
        const uint32_t bi = d >> 8;
        const uint32_t pos = d & 255u;
        const uint32_t h = pos >> 7;
        const uint32_t in_h = pos & 127u;
        const uint32_t quad = in_h >> 5;
        const uint32_t l = in_h & 31u;
        const uint32_t is = l >> 4;
        device const block_q6_K_raw* blk = (device const block_q6_K_raw*)W + uint64_t(token_id) * n_blocks + bi;
        device const uint8_t* ql = blk->ql + h * 64u;
        device const uint8_t* qh = blk->qh + h * 32u;
        device const int8_t*  sc = blk->scales + h * 8u;
        int qv = 0;
        float sv = 0.0f;
        if (quad == 0u) {
            qv = int((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            sv = float(sc[is + 0u]);
        } else if (quad == 1u) {
            qv = int((ql[l + 32u] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            sv = float(sc[is + 2u]);
        } else if (quad == 2u) {
            qv = int((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            sv = float(sc[is + 4u]);
        } else {
            qv = int((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            sv = float(sc[is + 6u]);
        }
        v = float(blk->d) * sv * float(qv);
    } else if (p.emb_fmt == 3u) { // Q8_0
        const uint32_t n_blocks = p.hidden >> 5;
        device const block_q8_0_raw* blk = (device const block_q8_0_raw*)W + uint64_t(token_id) * n_blocks + (d >> 5);
        v = float(blk->d) * float(blk->qs[d & 31u]);
    } else if (p.emb_fmt == 4u) { // F16
        v = float(((device const half*)W)[uint64_t(token_id) * p.hidden + d]);
    } else if (p.emb_fmt == 5u) { // BF16
        v = df2_bf16_to_f32(((device const uint16_t*)W)[uint64_t(token_id) * p.hidden + d]);
    } else { // F32
        v = ((device const float*)W)[uint64_t(token_id) * p.hidden + d];
    }

    if (p.scale != 0.0f) {
        v *= p.scale;
    }
    out[uint64_t(b) * p.hidden + d] = v;
}

// ----------------------------------------------------------------------------
// 2. Batched RMSNorm ([B, D] FP32 -> [B, D] FP32)
//    Grid: (B, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void df2_rms_norm_batch(
    device const float*   x   [[buffer(0)]],
    device const float*   w   [[buffer(1)]],
    device float*         out [[buffer(2)]],
    constant Df2NormParams& p [[buffer(3)]],
    uint row   [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (row >= p.B) return;
    threadgroup float sg_sum[8];

    const uint64_t off = uint64_t(row) * p.D;
    float ss = 0.0f;
    for (uint32_t i = tid; i < p.D; i += 256u) {
        float v = x[off + i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sum[lane] : 0.0f);
        if (lane == 0u) sg_sum[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = sg_sum[0];
    for (uint32_t i = tid; i < p.D; i += 256u) {
        out[off + i] = x[off + i] * inv * w[i];
    }
}

// Optional per-target-layer fc_norm: taps [B, n_target_layers, hidden] * w [n_target_layers, hidden]
// Grid: (n_target_layers, B, 1), TG: (256, 1, 1)
kernel void df2_fc_norm_batch(
    device const float*     x   [[buffer(0)]],
    device const float*     w   [[buffer(1)]],
    device float*           out [[buffer(2)]],
    constant Df2FcNormParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t tl = tg_id.x;
    const uint32_t b  = tg_id.y;
    if (tl >= p.n_target_layers || b >= p.B) return;
    threadgroup float sg_sum[8];

    const uint64_t xoff = (uint64_t(b) * p.n_target_layers + tl) * p.hidden;
    const uint64_t woff = uint64_t(tl) * p.hidden;
    float ss = 0.0f;
    for (uint32_t i = tid; i < p.hidden; i += 256u) {
        float v = x[xoff + i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sum[lane] : 0.0f);
        if (lane == 0u) sg_sum[0] = rsqrt(tot / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = sg_sum[0];
    for (uint32_t i = tid; i < p.hidden; i += 256u) {
        out[xoff + i] = x[xoff + i] * inv * w[woff + i];
    }
}

// ----------------------------------------------------------------------------
// 3. Zero-Spill Register-Accumulated Batched GEMM Kernels
//    Grid: ((N + 3) / 4, (B + 7) / 8, 1), TG: (128, 1, 1) (4 SGs, 1 row/SG)
//    All 8 batch accumulators stay 100% in scalar GPU registers!
// ----------------------------------------------------------------------------

inline float df2_dot_q4_8(float4 q0, float4 q1, float fs, float fb, device const float* xb) {
    const float4 x0 = *(device const float4*)(xb);
    const float4 x1 = *(device const float4*)(xb + 4u);
    const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    return fma(fs, dot(q0, x0) + dot(q1, x1), fb * xsum);
}

// 3A. Swizzled Q4_32 GEMM (K % 256 == 0)
kernel void df2_gemm_q4_32(
    device const uint32_t* qs [[buffer(0)]],
    device const half2*    pr [[buffer(1)]],
    device const float*    x  [[buffer(2)]], // [B, K]
    device float*          y  [[buffer(3)]], // [B, N]
    constant Df2GemmParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t n = tg_id.x * 4u + sg_id;
    const uint32_t b_base = tg_id.y * 8u;
    if (n >= p.N || b_base >= p.B) return;

    const uint32_t cur_b    = min(8u, p.B - b_base);
    const uint32_t k_words  = p.K >> 3;
    const uint32_t k_groups = p.K >> 5;
    const uint32_t n_sb     = p.K >> 8;
    const uint32_t g_in_sb  = lane >> 2;

    device const uint32_t* q_row = qs + uint64_t(n) * k_words;
    device const half2*    p_row = pr + uint64_t(n) * k_groups;

    device const float* x0p = x + uint64_t(b_base + 0u) * p.K;
    device const float* x1p = x + uint64_t(b_base + min(1u, cur_b - 1u)) * p.K;
    device const float* x2p = x + uint64_t(b_base + min(2u, cur_b - 1u)) * p.K;
    device const float* x3p = x + uint64_t(b_base + min(3u, cur_b - 1u)) * p.K;
    device const float* x4p = x + uint64_t(b_base + min(4u, cur_b - 1u)) * p.K;
    device const float* x5p = x + uint64_t(b_base + min(5u, cur_b - 1u)) * p.K;
    device const float* x6p = x + uint64_t(b_base + min(6u, cur_b - 1u)) * p.K;
    device const float* x7p = x + uint64_t(b_base + min(7u, cur_b - 1u)) * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const uint32_t w = q_row[(sb << 5) + lane];
        const half2    s = p_row[(sb << 3) + g_in_sb];
        const float fs = float(s.x);
        const float fb = float(s.y);
        const float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu),
                                 float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
        const float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                                 float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
        const uint32_t x_off = (sb << 8) + (lane << 3);

        a0 += df2_dot_q4_8(q0, q1, fs, fb, x0p + x_off);
        if (cur_b > 1u) a1 += df2_dot_q4_8(q0, q1, fs, fb, x1p + x_off);
        if (cur_b > 2u) a2 += df2_dot_q4_8(q0, q1, fs, fb, x2p + x_off);
        if (cur_b > 3u) a3 += df2_dot_q4_8(q0, q1, fs, fb, x3p + x_off);
        if (cur_b > 4u) a4 += df2_dot_q4_8(q0, q1, fs, fb, x4p + x_off);
        if (cur_b > 5u) a5 += df2_dot_q4_8(q0, q1, fs, fb, x5p + x_off);
        if (cur_b > 6u) a6 += df2_dot_q4_8(q0, q1, fs, fb, x6p + x_off);
        if (cur_b > 7u) a7 += df2_dot_q4_8(q0, q1, fs, fb, x7p + x_off);
    }

    df2_store_8(y, b_base, cur_b, n, p, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}

// 3A-SG. Full-FP32 Simdgroup-Matrix Swizzled Q4_32 GEMM (K % 256 == 0, B >= 2)
// 4 SGs (128 threads) per TG, 8 rows per SG = 32 rows per TG!
// 256-K superblock-tiled FP32 x_smem[256 * 8] -> ONLY 8 TG barriers for K=2048, ZERO FP16 truncation!
// Grid: ((N + 31) / 32, (B + 7) / 8, 1), TG: (128, 1, 1)
kernel void df2_gemm_q4_32_sg(
    device const uint32_t* qs [[buffer(0)]],
    device const half2*    pr [[buffer(1)]],
    device const float*    x  [[buffer(2)]], // [B, K]
    device float*          y  [[buffer(3)]], // [B, N]
    constant Df2GemmParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id.x * 4u + sg_id) * 8u;
    const uint32_t b_base   = tg_id.y * 8u;
    if (b_base >= p.B) return;

    const uint32_t cur_b    = min(8u, p.B - b_base);
    const uint32_t k_words  = p.K >> 3;
    const uint32_t k_groups = p.K >> 5;
    const uint32_t n_sb     = p.K >> 8;

    threadgroup float x_smem[256 * 8];     // 8 KB (full 256-K superblock for 8 tokens!)
    threadgroup float w_smem[4 * 8 * 32];  // 4 KB
    threadgroup float out_smem[4 * 8 * 8]; // 1 KB

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t local_row = lane >> 2;
    const uint32_t local_w   = lane & 3u;
    const uint32_t global_r  = min(row_base + local_row, p.N - 1u);
    const bool     row_valid = (row_base + local_row) < p.N;

    device const uint32_t* q_row = qs + uint64_t(global_r) * k_words;
    device const half2*    p_row = pr + uint64_t(global_r) * k_groups;
    threadgroup float*     my_w  = w_smem + sg_id * 256u;

    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const uint32_t k_sb = sb << 8;
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            const uint32_t lk = i >> 3;
            const uint32_t lb = i & 7u;
            x_smem[i] = (lb < cur_b) ? x[uint64_t(b_base + lb) * p.K + k_sb + lk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t sg_g = 0; sg_g < 8u; ++sg_g) {
            const uint32_t g = (sb << 3) + sg_g;
            if (row_valid) {
                const uint32_t w = q_row[(g << 2) + local_w];
                const half2    s = p_row[g];
                const float fs = float(s.x);
                const float fb = float(s.y);
                float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu),
                                   float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
                float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                                   float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u)      = fma(q0, fs, fb);
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u + 4u) = fma(q1, fs, fb);
            } else {
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u)      = float4(0.0f);
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u + 4u) = float4(0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const float* x_ptr = x_smem + (sg_g << 8);
            #pragma unroll
            for (uint32_t k = 0; k < 32u; k += 8u) {
                simdgroup_float8x8 mw;
                simdgroup_float8x8 mx;
                simdgroup_load(mw, my_w + k, 32u);
                simdgroup_load(mx, x_ptr + k * 8u, 8u);
                simdgroup_multiply_accumulate(acc, mw, mx, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_base >= p.N) return;
    threadgroup float* my_out = out_smem + sg_id * 64u;
    simdgroup_store(acc, my_out, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = lane; i < 64u; i += 32u) {
        const uint32_t lr = i >> 3;
        const uint32_t lb = i & 7u;
        if (row_base + lr < p.N && lb < cur_b) {
            y[uint64_t(b_base + lb) * p.N + (row_base + lr)] = df2_post_logit(my_out[i], p);
        }
    }
}

// 3B-SG. Full-FP32 Simdgroup-Matrix Raw Q4_K GEMM (K % 256 == 0, B >= 2)
// Zero-copy mmap weights with full FP32 (d * sc) dequant + FP32 tensor-core MMA!
// Grid: ((N + 31) / 32, (B + 7) / 8, 1), TG: (128, 1, 1)
kernel void df2_gemm_q4k_sg(
    device const block_q4_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [B, K]
    device float*                y [[buffer(2)]], // [B, N]
    constant Df2GemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id.x * 4u + sg_id) * 8u;
    const uint32_t b_base   = tg_id.y * 8u;
    if (b_base >= p.B) return;

    const uint32_t cur_b    = min(8u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 8;

    threadgroup float x_smem[2][64 * 8];   // 4 KB
    threadgroup float w_smem[4 * 8 * 32];  // 4 KB
    threadgroup float out_smem[4 * 8 * 8]; // 1 KB

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t local_row = lane >> 2;
    const uint32_t local_w   = lane & 3u;
    const uint32_t global_r  = min(row_base + local_row, p.N - 1u);
    const bool     row_valid = (row_base + local_row) < p.N;

    device const block_q4_K_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup float*           my_w  = w_smem + sg_id * 256u;

    uint32_t buf = 0u;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        device const block_q4_K_raw* blk = w_row + bi;
        const float d  = row_valid ? float(blk->d)    : 0.0f;
        const float dm = row_valid ? float(blk->dmin) : 0.0f;

        #pragma unroll
        for (uint32_t pair = 0; pair < 4u; ++pair) {
            const uint32_t k_base = (bi << 8) + (pair << 6);
            #pragma unroll
            for (uint32_t i = tid; i < 512u; i += 128u) {
                const uint32_t lk = i >> 3;
                const uint32_t lb = i & 7u;
                x_smem[buf][i] = (lb < cur_b) ? x[uint64_t(b_base + lb) * p.K + k_base + lk] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sc_lo = 0.0f, m_lo = 0.0f, sc_hi = 0.0f, m_hi = 0.0f;
            uint32_t q_lo4 = 0u, q_hi4 = 0u;
            if (row_valid) {
                df2_get_scale_min_k4(pair * 2u,      blk->scales, sc_lo, m_lo);
                df2_get_scale_min_k4(pair * 2u + 1u, blk->scales, sc_hi, m_hi);
                q_lo4 = *(device const uint32_t*)(blk->qs + pair * 32u + local_w * 8u);
                q_hi4 = *(device const uint32_t*)(blk->qs + pair * 32u + local_w * 8u + 4u);
            }

            // Sub 0: low nibbles (cols 0..31)
            {
                const float dsl = d * sc_lo, dml = dm * m_lo;
                float4 ql0 = float4(float(q_lo4 & 0xFu), float((q_lo4 >> 8) & 0xFu),
                                    float((q_lo4 >> 16) & 0xFu), float((q_lo4 >> 24) & 0xFu));
                float4 ql1 = float4(float(q_hi4 & 0xFu), float((q_hi4 >> 8) & 0xFu),
                                    float((q_hi4 >> 16) & 0xFu), float((q_hi4 >> 24) & 0xFu));
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u)      = fma(ql0, dsl, -dml);
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u + 4u) = fma(ql1, dsl, -dml);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                threadgroup float* x_sub = x_smem[buf];
                #pragma unroll
                for (uint32_t k = 0; k < 32u; k += 8u) {
                    simdgroup_float8x8 mw;
                    simdgroup_float8x8 mx;
                    simdgroup_load(mw, my_w + k, 32u);
                    simdgroup_load(mx, x_sub + k * 8u, 8u);
                    simdgroup_multiply_accumulate(acc, mw, mx, acc);
                }
            }

            // Sub 1: high nibbles (cols 32..63)
            {
                const float dsh = d * sc_hi, dmh = dm * m_hi;
                float4 qh0 = float4(float((q_lo4 >> 4) & 0xFu), float((q_lo4 >> 12) & 0xFu),
                                    float((q_lo4 >> 20) & 0xFu), float((q_lo4 >> 28) & 0xFu));
                float4 qh1 = float4(float((q_hi4 >> 4) & 0xFu), float((q_hi4 >> 12) & 0xFu),
                                    float((q_hi4 >> 20) & 0xFu), float((q_hi4 >> 28) & 0xFu));
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u)      = fma(qh0, dsh, -dmh);
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u + 4u) = fma(qh1, dsh, -dmh);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                threadgroup float* x_sub = x_smem[buf] + 256u;
                #pragma unroll
                for (uint32_t k = 0; k < 32u; k += 8u) {
                    simdgroup_float8x8 mw;
                    simdgroup_float8x8 mx;
                    simdgroup_load(mw, my_w + k, 32u);
                    simdgroup_load(mx, x_sub + k * 8u, 8u);
                    simdgroup_multiply_accumulate(acc, mw, mx, acc);
                }
            }
            buf ^= 1u;
        }
    }

    if (row_base >= p.N) return;
    threadgroup float* my_out = out_smem + sg_id * 64u;
    simdgroup_store(acc, my_out, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = lane; i < 64u; i += 32u) {
        const uint32_t lr = i >> 3;
        const uint32_t lb = i & 7u;
        if (row_base + lr < p.N && lb < cur_b) {
            y[uint64_t(b_base + lb) * p.N + (row_base + lr)] = df2_post_logit(my_out[i], p);
        }
    }
}

// 3C-SG. 256-K Superblock-Tiled Full-FP32 Simdgroup-Matrix Raw Q6_K GEMM (K % 256 == 0, B >= 2)
// Zero-copy shared target Q6_K output.weight -> 0 extra GPU RAM, exact Q6_K unary logits!
// Grid: ((N + 31) / 32, (B + 7) / 8, 1), TG: (128, 1, 1)
kernel void df2_gemm_q6k_sg(
    device const block_q6_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [B, K]
    device float*                y [[buffer(2)]], // [B, N]
    constant Df2GemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id.x * 4u + sg_id) * 8u;
    const uint32_t b_base   = tg_id.y * 8u;
    if (b_base >= p.B) return;

    const uint32_t cur_b    = min(8u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 8;

    threadgroup float x_smem[256 * 8];     // 8 KB
    threadgroup float w_smem[4 * 8 * 32];  // 4 KB
    threadgroup float out_smem[4 * 8 * 8]; // 1 KB

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t local_row = lane >> 2;
    const uint32_t local_c   = lane & 3u;
    const uint32_t global_r  = min(row_base + local_row, p.N - 1u);
    const bool     row_valid = (row_base + local_row) < p.N;

    device const block_q6_K_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup float*           my_w  = w_smem + sg_id * 256u;

    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        const uint32_t k_sb = bi << 8;
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            const uint32_t lk = i >> 3;
            const uint32_t lb = i & 7u;
            x_smem[i] = (lb < cur_b) ? x[uint64_t(b_base + lb) * p.K + k_sb + lk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const block_q6_K_raw* blk = w_row + bi;
        const float d = row_valid ? float(blk->d) : 0.0f;

        #pragma unroll
        for (uint32_t half_idx = 0; half_idx < 2u; ++half_idx) {
            device const uint8_t* qlp = blk->ql + half_idx * 64u;
            device const uint8_t* qhp = blk->qh + half_idx * 32u;
            device const int8_t*  scp = blk->scales + half_idx * 8u;
            const uint32_t l_base = local_c * 8u;
            const uint32_t is_sc  = local_c >> 1;

            #pragma unroll
            for (uint32_t q = 0; q < 4u; ++q) {
                if (row_valid) {
                    const float ds = d * float(scp[is_sc + q * 2u]);
                    const uint32_t ql_off = (q & 1u) * 32u + l_base;
                    const uint32_t ql_sh  = (q >> 1) * 4u;
                    const uint32_t qh_sh  = q * 2u;
                    threadgroup float* dst = my_w + local_row * 32u + l_base;
                    #pragma unroll
                    for (uint32_t j = 0; j < 8u; ++j) {
                        uint8_t qlv = (qlp[ql_off + j] >> ql_sh) & 0xFu;
                        uint8_t qhv = (qhp[l_base + j] >> qh_sh) & 0x3u;
                        dst[j] = ds * float(int(qlv | (qhv << 4)) - 32);
                    }
                } else {
                    *(threadgroup float4*)(my_w + local_row * 32u + l_base)      = float4(0.0f);
                    *(threadgroup float4*)(my_w + local_row * 32u + l_base + 4u) = float4(0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                threadgroup const float* x_ptr = x_smem + ((half_idx * 4u + q) << 8);
                #pragma unroll
                for (uint32_t k = 0; k < 32u; k += 8u) {
                    simdgroup_float8x8 mw;
                    simdgroup_float8x8 mx;
                    simdgroup_load(mw, my_w + k, 32u);
                    simdgroup_load(mx, x_ptr + k * 8u, 8u);
                    simdgroup_multiply_accumulate(acc, mw, mx, acc);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_base >= p.N) return;
    threadgroup float* my_out = out_smem + sg_id * 64u;
    simdgroup_store(acc, my_out, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = lane; i < 64u; i += 32u) {
        const uint32_t lr = i >> 3;
        const uint32_t lb = i & 7u;
        if (row_base + lr < p.N && lb < cur_b) {
            y[uint64_t(b_base + lb) * p.N + (row_base + lr)] = df2_post_logit(my_out[i], p);
        }
    }
}

// 3D-SG. 256-K Superblock-Tiled Full-FP32 Simdgroup-Matrix Raw Q8_0 GEMM (K % 256 == 0, B >= 2)
// Zero-copy shared target Q8_0 output.weight -> 0 extra GPU RAM, exact Q8_0 unary logits!
// Grid: ((N + 31) / 32, (B + 7) / 8, 1), TG: (128, 1, 1)
kernel void df2_gemm_q8_0_sg(
    device const block_q8_0_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [B, K]
    device float*                y [[buffer(2)]], // [B, N]
    constant Df2GemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t row_base = (tg_id.x * 4u + sg_id) * 8u;
    const uint32_t b_base   = tg_id.y * 8u;
    if (b_base >= p.B) return;

    const uint32_t cur_b    = min(8u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 5;
    const uint32_t n_sb     = p.K >> 8;

    threadgroup float x_smem[256 * 8];     // 8 KB
    threadgroup float w_smem[4 * 8 * 32];  // 4 KB
    threadgroup float out_smem[4 * 8 * 8]; // 1 KB

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t local_row = lane >> 2;
    const uint32_t local_w   = lane & 3u;
    const uint32_t global_r  = min(row_base + local_row, p.N - 1u);
    const bool     row_valid = (row_base + local_row) < p.N;

    device const block_q8_0_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup float*           my_w  = w_smem + sg_id * 256u;

    for (uint32_t sb = 0u; sb < n_sb; ++sb) {
        const uint32_t k_sb = sb << 8;
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            const uint32_t lk = i >> 3;
            const uint32_t lb = i & 7u;
            x_smem[i] = (lb < cur_b) ? x[uint64_t(b_base + lb) * p.K + k_sb + lk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t sg_g = 0u; sg_g < 8u; ++sg_g) {
            const uint32_t g = (sb << 3) + sg_g;
            if (row_valid) {
                device const block_q8_0_raw* blk = w_row + g;
                const float dv = float(blk->d);
                const float4 q0 = float4(char4(*(device const packed_char4*)(blk->qs + local_w * 8u))) * dv;
                const float4 q1 = float4(char4(*(device const packed_char4*)(blk->qs + local_w * 8u + 4u))) * dv;
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u)      = q0;
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u + 4u) = q1;
            } else {
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u)      = float4(0.0f);
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u + 4u) = float4(0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const float* x_ptr = x_smem + (sg_g << 8);
            #pragma unroll
            for (uint32_t k = 0u; k < 32u; k += 8u) {
                simdgroup_float8x8 mw;
                simdgroup_float8x8 mx;
                simdgroup_load(mw, my_w + k, 32u);
                simdgroup_load(mx, x_ptr + k * 8u, 8u);
                simdgroup_multiply_accumulate(acc, mw, mx, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_base >= p.N) return;
    threadgroup float* my_out = out_smem + sg_id * 64u;
    simdgroup_store(acc, my_out, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = lane; i < 64u; i += 32u) {
        const uint32_t lr = i >> 3;
        const uint32_t lb = i & 7u;
        if (row_base + lr < p.N && lb < cur_b) {
            y[uint64_t(b_base + lb) * p.N + (row_base + lr)] = df2_post_logit(my_out[i], p);
        }
    }
}

inline float df2_dot_q4k_x(float4 ql, float4 qh, float dsl, float dml, float dsh, float dmh,
                           device const float* xb) {
    const float4 x_lo = *(device const float4*)(xb);
    const float4 x_hi = *(device const float4*)(xb + 32u);
    const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
    const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
    return fma(dsl, dot(ql, x_lo), -(dml * xsum_lo)) +
           fma(dsh, dot(qh, x_hi), -(dmh * xsum_hi));
}

// 3B. Raw Q4_K GEMM (K % 256 == 0)
kernel void df2_gemm_q4k(
    device const block_q4_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Df2GemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t n = tg_id.x * 4u + sg_id;
    const uint32_t b_base = tg_id.y * 8u;
    if (n >= p.N || b_base >= p.B) return;

    const uint32_t cur_b    = min(8u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t pair     = lane >> 3;
    const uint32_t l4       = (lane & 7u) << 2;

    device const block_q4_K_raw* w_row = W + uint64_t(n) * n_blocks;
    device const float* x0p = x + uint64_t(b_base + 0u) * p.K;
    device const float* x1p = x + uint64_t(b_base + min(1u, cur_b - 1u)) * p.K;
    device const float* x2p = x + uint64_t(b_base + min(2u, cur_b - 1u)) * p.K;
    device const float* x3p = x + uint64_t(b_base + min(3u, cur_b - 1u)) * p.K;
    device const float* x4p = x + uint64_t(b_base + min(4u, cur_b - 1u)) * p.K;
    device const float* x5p = x + uint64_t(b_base + min(5u, cur_b - 1u)) * p.K;
    device const float* x6p = x + uint64_t(b_base + min(6u, cur_b - 1u)) * p.K;
    device const float* x7p = x + uint64_t(b_base + min(7u, cur_b - 1u)) * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        device const block_q4_K_raw* blk = w_row + bi;
        const float d  = float(blk->d);
        const float dm = float(blk->dmin);
        const uint32_t sc0 = *(device const uint32_t*)(blk->scales);
        const uint32_t sc1 = *(device const uint32_t*)(blk->scales + 4);
        const uint32_t sc2 = *(device const uint32_t*)(blk->scales + 8);
        uint32_t sc_l_u, m_l_u, sc_h_u, m_h_u;
        if (pair < 2u) {
            uint32_t sh = pair << 4;
            sc_l_u = (sc0 >> sh) & 63u;
            sc_h_u = (sc0 >> (sh + 8u)) & 63u;
            m_l_u  = (sc1 >> sh) & 63u;
            m_h_u  = (sc1 >> (sh + 8u)) & 63u;
        } else {
            uint32_t sh = (pair - 2u) << 4;
            uint32_t lo_b = (sc2 >> sh) & 0xFFu;
            uint32_t hi_b = (sc2 >> (sh + 8u)) & 0xFFu;
            sc_l_u = (lo_b & 0xFu) | (((sc0 >> (sh + 6u)) & 3u) << 4);
            m_l_u  = (lo_b >> 4)   | (((sc1 >> (sh + 6u)) & 3u) << 4);
            sc_h_u = (hi_b & 0xFu) | (((sc0 >> (sh + 14u)) & 3u) << 4);
            m_h_u  = (hi_b >> 4)   | (((sc1 >> (sh + 14u)) & 3u) << 4);
        }
        const float dsl = d * float(sc_l_u), dml = dm * float(m_l_u);
        const float dsh = d * float(sc_h_u), dmh = dm * float(m_h_u);
        const uint32_t q4 = *(device const uint32_t*)(blk->qs + (lane << 2));
        const float4 ql = float4(float(q4 & 0xFu), float((q4 >> 8) & 0xFu),
                                 float((q4 >> 16) & 0xFu), float((q4 >> 24) & 0xFu));
        const float4 qh = float4(float((q4 >> 4) & 0xFu), float((q4 >> 12) & 0xFu),
                                 float((q4 >> 20) & 0xFu), float((q4 >> 28) & 0xFu));
        const uint32_t x_off = (bi << 8) + (pair << 6) + l4;

        a0 += df2_dot_q4k_x(ql, qh, dsl, dml, dsh, dmh, x0p + x_off);
        if (cur_b > 1u) a1 += df2_dot_q4k_x(ql, qh, dsl, dml, dsh, dmh, x1p + x_off);
        if (cur_b > 2u) a2 += df2_dot_q4k_x(ql, qh, dsl, dml, dsh, dmh, x2p + x_off);
        if (cur_b > 3u) a3 += df2_dot_q4k_x(ql, qh, dsl, dml, dsh, dmh, x3p + x_off);
        if (cur_b > 4u) a4 += df2_dot_q4k_x(ql, qh, dsl, dml, dsh, dmh, x4p + x_off);
        if (cur_b > 5u) a5 += df2_dot_q4k_x(ql, qh, dsl, dml, dsh, dmh, x5p + x_off);
        if (cur_b > 6u) a6 += df2_dot_q4k_x(ql, qh, dsl, dml, dsh, dmh, x6p + x_off);
        if (cur_b > 7u) a7 += df2_dot_q4k_x(ql, qh, dsl, dml, dsh, dmh, x7p + x_off);
    }

    df2_store_8(y, b_base, cur_b, n, p, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}

inline float df2_dot_q6k_x(float w0, float w1, float w2, float w3,
                           float w4, float w5, float w6, float w7,
                           device const float* xb) {
    return fma(w0, xb[0u],   fma(w1, xb[32u],
           fma(w2, xb[64u],  fma(w3, xb[96u],
           fma(w4, xb[128u], fma(w5, xb[160u],
           fma(w6, xb[192u], w7 * xb[224u])))))));
}

// 3C. Raw Q6_K GEMM (K % 256 == 0)
kernel void df2_gemm_q6k(
    device const block_q6_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Df2GemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t n = tg_id.x * 4u + sg_id;
    const uint32_t b_base = tg_id.y * 8u;
    if (n >= p.N || b_base >= p.B) return;

    const uint32_t cur_b    = min(8u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t is       = lane >> 4;

    device const block_q6_K_raw* w_row = W + uint64_t(n) * n_blocks;
    device const float* x0p = x + uint64_t(b_base + 0u) * p.K;
    device const float* x1p = x + uint64_t(b_base + min(1u, cur_b - 1u)) * p.K;
    device const float* x2p = x + uint64_t(b_base + min(2u, cur_b - 1u)) * p.K;
    device const float* x3p = x + uint64_t(b_base + min(3u, cur_b - 1u)) * p.K;
    device const float* x4p = x + uint64_t(b_base + min(4u, cur_b - 1u)) * p.K;
    device const float* x5p = x + uint64_t(b_base + min(5u, cur_b - 1u)) * p.K;
    device const float* x6p = x + uint64_t(b_base + min(6u, cur_b - 1u)) * p.K;
    device const float* x7p = x + uint64_t(b_base + min(7u, cur_b - 1u)) * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        device const block_q6_K_raw* blk = w_row + bi;
        const float d = float(blk->d);

        device const uint8_t* ql0p = blk->ql;
        device const uint8_t* qh0p = blk->qh;
        device const int8_t*  sc0p = blk->scales;
        uint8_t ql0 = ql0p[lane], ql1 = ql0p[lane + 32u], qhv = qh0p[lane];
        const float w0 = d * float(sc0p[is + 0u]) * float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
        const float w1 = d * float(sc0p[is + 2u]) * float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
        const float w2 = d * float(sc0p[is + 4u]) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
        const float w3 = d * float(sc0p[is + 6u]) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);

        device const uint8_t* ql1p = blk->ql + 64u;
        device const uint8_t* qh1p = blk->qh + 32u;
        device const int8_t*  sc1p = blk->scales + 8u;
        ql0 = ql1p[lane]; ql1 = ql1p[lane + 32u]; qhv = qh1p[lane];
        const float w4 = d * float(sc1p[is + 0u]) * float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
        const float w5 = d * float(sc1p[is + 2u]) * float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
        const float w6 = d * float(sc1p[is + 4u]) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
        const float w7 = d * float(sc1p[is + 6u]) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);

        const uint32_t xb_off = (bi << 8) + lane;
        a0 += df2_dot_q6k_x(w0, w1, w2, w3, w4, w5, w6, w7, x0p + xb_off);
        if (cur_b > 1u) a1 += df2_dot_q6k_x(w0, w1, w2, w3, w4, w5, w6, w7, x1p + xb_off);
        if (cur_b > 2u) a2 += df2_dot_q6k_x(w0, w1, w2, w3, w4, w5, w6, w7, x2p + xb_off);
        if (cur_b > 3u) a3 += df2_dot_q6k_x(w0, w1, w2, w3, w4, w5, w6, w7, x3p + xb_off);
        if (cur_b > 4u) a4 += df2_dot_q6k_x(w0, w1, w2, w3, w4, w5, w6, w7, x4p + xb_off);
        if (cur_b > 5u) a5 += df2_dot_q6k_x(w0, w1, w2, w3, w4, w5, w6, w7, x5p + xb_off);
        if (cur_b > 6u) a6 += df2_dot_q6k_x(w0, w1, w2, w3, w4, w5, w6, w7, x6p + xb_off);
        if (cur_b > 7u) a7 += df2_dot_q6k_x(w0, w1, w2, w3, w4, w5, w6, w7, x7p + xb_off);
    }

    df2_store_8(y, b_base, cur_b, n, p, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}

// 3D. Raw Q8_0 GEMM (K % 32 == 0)
kernel void df2_gemm_q8_0(
    device const block_q8_0_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Df2GemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t n = tg_id.x * 4u + sg_id;
    const uint32_t b_base = tg_id.y * 8u;
    if (n >= p.N || b_base >= p.B) return;

    const uint32_t cur_b    = min(8u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 5;
    device const block_q8_0_raw* w_row = W + uint64_t(n) * n_blocks;
    device const float* x0p = x + uint64_t(b_base + 0u) * p.K;
    device const float* x1p = x + uint64_t(b_base + min(1u, cur_b - 1u)) * p.K;
    device const float* x2p = x + uint64_t(b_base + min(2u, cur_b - 1u)) * p.K;
    device const float* x3p = x + uint64_t(b_base + min(3u, cur_b - 1u)) * p.K;
    device const float* x4p = x + uint64_t(b_base + min(4u, cur_b - 1u)) * p.K;
    device const float* x5p = x + uint64_t(b_base + min(5u, cur_b - 1u)) * p.K;
    device const float* x6p = x + uint64_t(b_base + min(6u, cur_b - 1u)) * p.K;
    device const float* x7p = x + uint64_t(b_base + min(7u, cur_b - 1u)) * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        const float wv = float(w_row[bi].d) * float(w_row[bi].qs[lane]);
        const uint32_t x_off = (bi << 5) + lane;
        a0 = fma(wv, x0p[x_off], a0);
        if (cur_b > 1u) a1 = fma(wv, x1p[x_off], a1);
        if (cur_b > 2u) a2 = fma(wv, x2p[x_off], a2);
        if (cur_b > 3u) a3 = fma(wv, x3p[x_off], a3);
        if (cur_b > 4u) a4 = fma(wv, x4p[x_off], a4);
        if (cur_b > 5u) a5 = fma(wv, x5p[x_off], a5);
        if (cur_b > 6u) a6 = fma(wv, x6p[x_off], a6);
        if (cur_b > 7u) a7 = fma(wv, x7p[x_off], a7);
    }

    df2_store_8(y, b_base, cur_b, n, p, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}

// 3E. F16 GEMM
kernel void df2_gemm_f16(
    device const half*      W [[buffer(0)]],
    device const float*     x [[buffer(1)]],
    device float*           y [[buffer(2)]],
    constant Df2GemmParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t n = tg_id.x * 4u + sg_id;
    const uint32_t b_base = tg_id.y * 8u;
    if (n >= p.N || b_base >= p.B) return;

    const uint32_t cur_b = min(8u, p.B - b_base);
    device const half* w_row = W + uint64_t(n) * p.K;
    device const float* x0p = x + uint64_t(b_base + 0u) * p.K;
    device const float* x1p = x + uint64_t(b_base + min(1u, cur_b - 1u)) * p.K;
    device const float* x2p = x + uint64_t(b_base + min(2u, cur_b - 1u)) * p.K;
    device const float* x3p = x + uint64_t(b_base + min(3u, cur_b - 1u)) * p.K;
    device const float* x4p = x + uint64_t(b_base + min(4u, cur_b - 1u)) * p.K;
    device const float* x5p = x + uint64_t(b_base + min(5u, cur_b - 1u)) * p.K;
    device const float* x6p = x + uint64_t(b_base + min(6u, cur_b - 1u)) * p.K;
    device const float* x7p = x + uint64_t(b_base + min(7u, cur_b - 1u)) * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint32_t k = lane; k < p.K; k += 32u) {
        const float wv = float(w_row[k]);
        a0 = fma(wv, x0p[k], a0);
        if (cur_b > 1u) a1 = fma(wv, x1p[k], a1);
        if (cur_b > 2u) a2 = fma(wv, x2p[k], a2);
        if (cur_b > 3u) a3 = fma(wv, x3p[k], a3);
        if (cur_b > 4u) a4 = fma(wv, x4p[k], a4);
        if (cur_b > 5u) a5 = fma(wv, x5p[k], a5);
        if (cur_b > 6u) a6 = fma(wv, x6p[k], a6);
        if (cur_b > 7u) a7 = fma(wv, x7p[k], a7);
    }
    df2_store_8(y, b_base, cur_b, n, p, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}

// 3F. BF16 GEMM
kernel void df2_gemm_bf16(
    device const uint16_t*  W [[buffer(0)]],
    device const float*     x [[buffer(1)]],
    device float*           y [[buffer(2)]],
    constant Df2GemmParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t n = tg_id.x * 4u + sg_id;
    const uint32_t b_base = tg_id.y * 8u;
    if (n >= p.N || b_base >= p.B) return;

    const uint32_t cur_b = min(8u, p.B - b_base);
    device const uint16_t* w_row = W + uint64_t(n) * p.K;
    device const float* x0p = x + uint64_t(b_base + 0u) * p.K;
    device const float* x1p = x + uint64_t(b_base + min(1u, cur_b - 1u)) * p.K;
    device const float* x2p = x + uint64_t(b_base + min(2u, cur_b - 1u)) * p.K;
    device const float* x3p = x + uint64_t(b_base + min(3u, cur_b - 1u)) * p.K;
    device const float* x4p = x + uint64_t(b_base + min(4u, cur_b - 1u)) * p.K;
    device const float* x5p = x + uint64_t(b_base + min(5u, cur_b - 1u)) * p.K;
    device const float* x6p = x + uint64_t(b_base + min(6u, cur_b - 1u)) * p.K;
    device const float* x7p = x + uint64_t(b_base + min(7u, cur_b - 1u)) * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint32_t k = lane; k < p.K; k += 32u) {
        const float wv = df2_bf16_to_f32(w_row[k]);
        a0 = fma(wv, x0p[k], a0);
        if (cur_b > 1u) a1 = fma(wv, x1p[k], a1);
        if (cur_b > 2u) a2 = fma(wv, x2p[k], a2);
        if (cur_b > 3u) a3 = fma(wv, x3p[k], a3);
        if (cur_b > 4u) a4 = fma(wv, x4p[k], a4);
        if (cur_b > 5u) a5 = fma(wv, x5p[k], a5);
        if (cur_b > 6u) a6 = fma(wv, x6p[k], a6);
        if (cur_b > 7u) a7 = fma(wv, x7p[k], a7);
    }
    df2_store_8(y, b_base, cur_b, n, p, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}

// 3G. F32 GEMM
kernel void df2_gemm_f32(
    device const float*     W [[buffer(0)]],
    device const float*     x [[buffer(1)]],
    device float*           y [[buffer(2)]],
    constant Df2GemmParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t n = tg_id.x * 4u + sg_id;
    const uint32_t b_base = tg_id.y * 8u;
    if (n >= p.N || b_base >= p.B) return;

    const uint32_t cur_b = min(8u, p.B - b_base);
    device const float* w_row = W + uint64_t(n) * p.K;
    device const float* x0p = x + uint64_t(b_base + 0u) * p.K;
    device const float* x1p = x + uint64_t(b_base + min(1u, cur_b - 1u)) * p.K;
    device const float* x2p = x + uint64_t(b_base + min(2u, cur_b - 1u)) * p.K;
    device const float* x3p = x + uint64_t(b_base + min(3u, cur_b - 1u)) * p.K;
    device const float* x4p = x + uint64_t(b_base + min(4u, cur_b - 1u)) * p.K;
    device const float* x5p = x + uint64_t(b_base + min(5u, cur_b - 1u)) * p.K;
    device const float* x6p = x + uint64_t(b_base + min(6u, cur_b - 1u)) * p.K;
    device const float* x7p = x + uint64_t(b_base + min(7u, cur_b - 1u)) * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint32_t k = lane; k < p.K; k += 32u) {
        const float wv = w_row[k];
        a0 = fma(wv, x0p[k], a0);
        if (cur_b > 1u) a1 = fma(wv, x1p[k], a1);
        if (cur_b > 2u) a2 = fma(wv, x2p[k], a2);
        if (cur_b > 3u) a3 = fma(wv, x3p[k], a3);
        if (cur_b > 4u) a4 = fma(wv, x4p[k], a4);
        if (cur_b > 5u) a5 = fma(wv, x5p[k], a5);
        if (cur_b > 6u) a6 = fma(wv, x6p[k], a6);
        if (cur_b > 7u) a7 = fma(wv, x7p[k], a7);
    }
    df2_store_8(y, b_base, cur_b, n, p, lane, a0, a1, a2, a3, a4, a5, a6, a7);
}

// ----------------------------------------------------------------------------
// 4. Dynamic Grouped Causal Block Convolution (side 0 = pre, side 1 = post + optional residual)
//    Grid: ((H + 127) / 128, B, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void df2_conv(
    device const float*   in_buf   [[buffer(0)]], // [B, H]
    device const float*   dyn_buf  [[buffer(1)]], // [B, 2 * kernel_size * n_groups]
    device const float*   base_buf [[buffer(2)]], // [2, kernel_size, H]
    device float*         out_buf  [[buffer(3)]], // [B, H]
    constant Df2ConvParams& p      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint32_t c = gid.x;
    const uint32_t b = gid.y;
    if (c >= p.H || b >= p.B) return;

    const uint32_t g        = c / p.group_size;
    const uint32_t n_groups = p.H / p.group_size;
    const uint32_t proj_dim = 2u * p.kernel_size * n_groups;
    const uint32_t max_tap  = min(p.kernel_size, b + 1u);

    float acc = 0.0f;
    for (uint32_t tap = 0; tap < max_tap; ++tap) {
        const uint32_t st = p.side * p.kernel_size + tap;
        const float w = base_buf[uint64_t(st) * p.H + c] +
                        dyn_buf[uint64_t(b) * proj_dim + uint64_t(st) * n_groups + g];
        acc = fma(w, in_buf[uint64_t(b - tap) * p.H + c], acc);
    }

    const uint64_t out_idx = uint64_t(b) * p.H + c;
    if (p.add_residual != 0u) {
        out_buf[out_idx] += acc;
    } else {
        out_buf[out_idx] = acc;
    }
}

// ----------------------------------------------------------------------------
// 5A. Mode A KV Inject: Per-Head K RMSNorm + Full NeoX RoPE -> Persistent FP16 KV Cache
//     Grid: (n_kv_heads, count, 1), TG: (32, 1, 1)
// ----------------------------------------------------------------------------
kernel void df2_inject_kv_norm_rope(
    device const float*        K_in     [[buffer(0)]], // [count, n_kv_heads * head_dim]
    device const float*        V_in     [[buffer(1)]], // [count, n_kv_heads * head_dim]
    device const float*        k_norm_w [[buffer(2)]], // [head_dim]
    device half*               K_cache  [[buffer(3)]], // [n_kv_heads, cache_cap, head_dim]
    device half*               V_cache  [[buffer(4)]], // [n_kv_heads, cache_cap, head_dim]
    constant Df2InjectKvParams& p       [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t kh = tg_id.x;
    const uint32_t t  = tg_id.y;
    if (kh >= p.n_kv_heads || t >= p.count) return;

    const uint32_t pos = p.start_pos + t;
    uint32_t slot = (p.cache_mask != 0u) ? (pos & p.cache_mask) : pos;
    if (slot >= p.cache_cap) return;

    const uint32_t D      = p.head_dim;
    const uint32_t R      = p.rope_dim;
    const uint32_t half_r = R >> 1;

    const uint64_t src_off = (uint64_t(t) * p.n_kv_heads + kh) * D;
    const uint64_t dst_off = (uint64_t(kh) * p.cache_cap + slot) * D;

    device const float* ksrc = K_in + src_off;
    device const float* vsrc = V_in + src_off;
    device half*        kc   = K_cache + dst_off;
    device half*        vc   = V_cache + dst_off;

    float inv = 1.0f;
    if (p.has_k_norm != 0u) {
        float ss = 0.0f;
        for (uint32_t d = lane; d < D; d += 32u) {
            float v = ksrc[d];
            ss = fma(v, v, ss);
        }
        inv = rsqrt(simd_sum(ss) / float(D) + p.eps);
    }

    const float pos_f = float(pos);
    for (uint32_t i = lane; i < half_r; i += 32u) {
        float w0 = (p.has_k_norm != 0u) ? k_norm_w[i] : 1.0f;
        float w1 = (p.has_k_norm != 0u) ? k_norm_w[i + half_r] : 1.0f;
        float v0 = ksrc[i]          * inv * w0;
        float v1 = ksrc[i + half_r] * inv * w1;
        float theta = pos_f * pow(p.freq_base, -2.0f * float(i) / float(R));
        float c = cos(theta), s = sin(theta);
        kc[i]          = half(v0 * c - v1 * s);
        kc[i + half_r] = half(v0 * s + v1 * c);
    }
    for (uint32_t d = R + lane; d < D; d += 32u) {
        float wd = (p.has_k_norm != 0u) ? k_norm_w[d] : 1.0f;
        kc[d] = half(ksrc[d] * inv * wd);
    }
    for (uint32_t d = lane; d < D; d += 32u) {
        vc[d] = half(vsrc[d]);
    }
}

// ----------------------------------------------------------------------------
// 5B. Mode B Block Q/K/V: Per-Head Q/K RMSNorm + Full NeoX RoPE -> Transient FP16 Block KV
//     Grid: (n_heads + n_kv_heads, B, 1), TG: (32, 1, 1)
// ----------------------------------------------------------------------------
kernel void df2_block_qkv_norm_rope(
    device const float*        Q_in     [[buffer(0)]], // [B, n_heads * head_dim]
    device const float*        K_in     [[buffer(1)]], // [B, n_kv_heads * head_dim]
    device const float*        V_in     [[buffer(2)]], // [B, n_kv_heads * head_dim]
    device const float*        q_norm_w [[buffer(3)]], // [head_dim]
    device const float*        k_norm_w [[buffer(4)]], // [head_dim]
    device half*               Q_blk    [[buffer(5)]], // [B, n_heads, head_dim]
    device half*               K_blk    [[buffer(6)]], // [B, n_kv_heads, head_dim]
    device half*               V_blk    [[buffer(7)]], // [B, n_kv_heads, head_dim]
    constant Df2BlockQkvParams& p       [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t h_idx = tg_id.x;
    const uint32_t b     = tg_id.y;
    if (b >= p.B) return;

    const uint32_t D      = p.head_dim;
    const uint32_t R      = p.rope_dim;
    const uint32_t half_r = R >> 1;
    const float    pos_f  = float(p.anchor_pos + b);

    if (h_idx < p.n_heads) {
        const uint64_t off = (uint64_t(b) * p.n_heads + h_idx) * D;
        device const float* qsrc = Q_in + off;
        device half*        qdst = Q_blk + off;

        float inv = 1.0f;
        if (p.has_q_norm != 0u) {
            float ss = 0.0f;
            for (uint32_t d = lane; d < D; d += 32u) {
                float v = qsrc[d];
                ss = fma(v, v, ss);
            }
            inv = rsqrt(simd_sum(ss) / float(D) + p.eps);
        }

        for (uint32_t i = lane; i < half_r; i += 32u) {
            float w0 = (p.has_q_norm != 0u) ? q_norm_w[i] : 1.0f;
            float w1 = (p.has_q_norm != 0u) ? q_norm_w[i + half_r] : 1.0f;
            float v0 = qsrc[i]          * inv * w0;
            float v1 = qsrc[i + half_r] * inv * w1;
            float theta = pos_f * pow(p.freq_base, -2.0f * float(i) / float(R));
            float c = cos(theta), s = sin(theta);
            qdst[i]          = half(v0 * c - v1 * s);
            qdst[i + half_r] = half(v0 * s + v1 * c);
        }
        for (uint32_t d = R + lane; d < D; d += 32u) {
            float wd = (p.has_q_norm != 0u) ? q_norm_w[d] : 1.0f;
            qdst[d] = half(qsrc[d] * inv * wd);
        }
    } else {
        const uint32_t kh = h_idx - p.n_heads;
        if (kh >= p.n_kv_heads) return;
        const uint64_t off = (uint64_t(b) * p.n_kv_heads + kh) * D;
        device const float* ksrc = K_in + off;
        device const float* vsrc = V_in + off;
        device half*        kdst = K_blk + off;
        device half*        vdst = V_blk + off;

        float inv = 1.0f;
        if (p.has_k_norm != 0u) {
            float ss = 0.0f;
            for (uint32_t d = lane; d < D; d += 32u) {
                float v = ksrc[d];
                ss = fma(v, v, ss);
            }
            inv = rsqrt(simd_sum(ss) / float(D) + p.eps);
        }

        for (uint32_t i = lane; i < half_r; i += 32u) {
            float w0 = (p.has_k_norm != 0u) ? k_norm_w[i] : 1.0f;
            float w1 = (p.has_k_norm != 0u) ? k_norm_w[i + half_r] : 1.0f;
            float v0 = ksrc[i]          * inv * w0;
            float v1 = ksrc[i + half_r] * inv * w1;
            float theta = pos_f * pow(p.freq_base, -2.0f * float(i) / float(R));
            float c = cos(theta), s = sin(theta);
            kdst[i]          = half(v0 * c - v1 * s);
            kdst[i + half_r] = half(v0 * s + v1 * c);
        }
        for (uint32_t d = R + lane; d < D; d += 32u) {
            float wd = (p.has_k_norm != 0u) ? k_norm_w[d] : 1.0f;
            kdst[d] = half(ksrc[d] * inv * wd);
        }
        for (uint32_t d = lane; d < D; d += 32u) {
            vdst[d] = half(vsrc[d]);
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Block-Diffusion Sliding-Window GQA Flash Attention
//    Supports head_dim <= 256 (multiple of 32), causal or bidirectional within block,
//    attending to cached context [ctx_start .. anchor_pos - 1] + transient block KV.
//    Grid: (n_heads, B, 1), TG: (128, 1, 1) (4 SGs split-K over positions)
// ----------------------------------------------------------------------------
kernel void df2_block_attn(
    device const half*     Q_blk    [[buffer(0)]], // [B, n_heads, head_dim]
    device const half*     K_cache  [[buffer(1)]], // [n_kv_heads, cache_cap, head_dim]
    device const half*     V_cache  [[buffer(2)]], // [n_kv_heads, cache_cap, head_dim]
    device const half*     K_blk    [[buffer(3)]], // [B, n_kv_heads, head_dim]
    device const half*     V_blk    [[buffer(4)]], // [B, n_kv_heads, head_dim]
    device float*          attn_out [[buffer(5)]], // [B, n_heads, head_dim]
    constant Df2AttnParams& p       [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t h = tg_id.x;
    const uint32_t b = tg_id.y;
    if (h >= p.n_heads || b >= p.B) return;

    const uint32_t D         = p.head_dim;
    const uint32_t elems     = D >> 5; // 2 for D=64, 4 for D=128, 8 for D=256
    const uint32_t gqa_ratio = p.n_heads / p.n_kv_heads;
    const uint32_t kv_h      = h / gqa_ratio;

    const uint32_t pos_q     = p.anchor_pos + b;
    const uint32_t win_start = (p.sliding_window > 0u && pos_q + 1u > p.sliding_window)
                               ? (pos_q + 1u - p.sliding_window)
                               : 0u;
    const uint32_t ctx_start = min(win_start, p.anchor_pos);
    const uint32_t ctx_end   = p.anchor_pos;
    const uint32_t ctx_len   = ctx_end - ctx_start;

    const uint32_t blk_start = (win_start > p.anchor_pos) ? min(win_start - p.anchor_pos, p.B) : 0u;
    const uint32_t blk_end   = (p.causal != 0u) ? (b + 1u) : p.B;
    const uint32_t blk_len   = (blk_end > blk_start) ? (blk_end - blk_start) : 0u;

    const float scale_log2e = p.scale * 1.4426950408889634f;
    device const half* q_ptr = Q_blk + (uint64_t(b) * p.n_heads + h) * D;

    float q_reg[8];
    float o_reg[8];
    for (uint32_t e = 0; e < elems; ++e) {
        q_reg[e] = float(q_ptr[lane + (e << 5)]) * scale_log2e;
        o_reg[e] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    // 1. Attend over persistent KV cache [ctx_start .. ctx_end - 1]
    const uint64_t kv_head_base = uint64_t(kv_h) * p.cache_cap * D;
    for (uint32_t idx = sg_id; idx < ctx_len; idx += 4u) {
        const uint32_t p_k  = ctx_start + idx;
        const uint32_t slot = (p.cache_mask != 0u) ? (p_k & p.cache_mask) : p_k;
        const uint64_t koff = kv_head_base + uint64_t(slot) * D;
        device const half* kp = K_cache + koff;
        device const half* vp = V_cache + koff;

        float dot_v = 0.0f;
        for (uint32_t e = 0; e < elems; ++e) {
            dot_v = fma(q_reg[e], float(kp[lane + (e << 5)]), dot_v);
        }
        const float score = simd_sum(dot_v);
        const float m_new = (l_i > 0.0f) ? max(m_i, score) : score;
        const float alpha = (l_i > 0.0f) ? exp2(m_i - m_new) : 0.0f;
        const float w     = exp2(score - m_new);
        l_i = l_i * alpha + w;
        m_i = m_new;
        for (uint32_t e = 0; e < elems; ++e) {
            o_reg[e] = fma(float(vp[lane + (e << 5)]), w, o_reg[e] * alpha);
        }
    }

    // 2. Attend over transient block KV [blk_start .. blk_end - 1]
    for (uint32_t idx = sg_id; idx < blk_len; idx += 4u) {
        const uint32_t j = blk_start + idx;
        const uint64_t boff = (uint64_t(j) * p.n_kv_heads + kv_h) * D;
        device const half* kp = K_blk + boff;
        device const half* vp = V_blk + boff;

        float dot_v = 0.0f;
        for (uint32_t e = 0; e < elems; ++e) {
            dot_v = fma(q_reg[e], float(kp[lane + (e << 5)]), dot_v);
        }
        const float score = simd_sum(dot_v);
        const float m_new = (l_i > 0.0f) ? max(m_i, score) : score;
        const float alpha = (l_i > 0.0f) ? exp2(m_i - m_new) : 0.0f;
        const float w     = exp2(score - m_new);
        l_i = l_i * alpha + w;
        m_i = m_new;
        for (uint32_t e = 0; e < elems; ++e) {
            o_reg[e] = fma(float(vp[lane + (e << 5)]), w, o_reg[e] * alpha);
        }
    }

    // 3. Merge the 4 simdgroups in threadgroup memory
    threadgroup float m_smem[4];
    threadgroup float l_smem[4];
    threadgroup float o_smem[4 * 256];

    if (lane == 0u) {
        m_smem[sg_id] = m_i;
        l_smem[sg_id] = l_i;
    }
    for (uint32_t e = 0; e < elems; ++e) {
        o_smem[sg_id * 256u + lane + (e << 5)] = o_reg[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_all = -1e30f;
        for (uint32_t s = 0; s < 4u; ++s) {
            if (l_smem[s] > 0.0f) {
                m_all = max(m_all, m_smem[s]);
            }
        }
        float w0 = (l_smem[0] > 0.0f) ? exp2(m_smem[0] - m_all) : 0.0f;
        float w1 = (l_smem[1] > 0.0f) ? exp2(m_smem[1] - m_all) : 0.0f;
        float w2 = (l_smem[2] > 0.0f) ? exp2(m_smem[2] - m_all) : 0.0f;
        float w3 = (l_smem[3] > 0.0f) ? exp2(m_smem[3] - m_all) : 0.0f;
        float l_all = l_smem[0] * w0 + l_smem[1] * w1 + l_smem[2] * w2 + l_smem[3] * w3;
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        device float* dst = attn_out + (uint64_t(b) * p.n_heads + h) * D;
        for (uint32_t e = 0; e < elems; ++e) {
            const uint32_t d = lane + (e << 5);
            float val = o_smem[0u * 256u + d] * w0 +
                        o_smem[1u * 256u + d] * w1 +
                        o_smem[2u * 256u + d] * w2 +
                        o_smem[3u * 256u + d] * w3;
            dst[d] = val * inv_l;
        }
    }
}

// ----------------------------------------------------------------------------
// 7. Fused SiLU(gate) * up (in-place into gate)
//    Grid: ((count + 255) / 256, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void df2_silu_mul(
    device float*       gate  [[buffer(0)]],
    device const float* up    [[buffer(1)]],
    constant uint32_t&  count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    float g = gate[tid];
    gate[tid] = (g / (1.0f + exp(-g))) * up[tid];
}

// ----------------------------------------------------------------------------
// 8. Zero-Spill Exact 2-Stage Batched Top-K (K <= 16, deterministic smallest-id tie-break)
//    With num_groups = 128 and TG = 256, each thread holds <= 8 items in scalar registers
//    for all vocab sizes up to 262,144 (including Qwen4 248,320)!
// ----------------------------------------------------------------------------
inline void df2_simd_argmax(thread float& v, thread uint32_t& id) {
    for (uint16_t off = 16u; off > 0u; off >>= 1u) {
        float    ov  = simd_shuffle_down(v, off);
        uint32_t oid = simd_shuffle_down(id, off);
        if (ov > v || (ov == v && oid < id)) {
            v  = ov;
            id = oid;
        }
    }
}

inline void df2_cand_max(thread float& bv, thread uint32_t& bi, float v, uint32_t id) {
    if (v > bv || (v == bv && id < bi)) {
        bv = v;
        bi = id;
    }
}

// Stage 1: Grid = (num_groups, n_rows, 1), TG = (256, 1, 1)
kernel void df2_topk_stage1(
    device const float*    logits   [[buffer(0)]], // [n_rows, vocab_size]
    device float*          out_vals [[buffer(1)]], // [n_rows, num_groups, top_k]
    device uint32_t*       out_ids  [[buffer(2)]], // [n_rows, num_groups, top_k]
    constant Df2TopKParams& p       [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint32_t grp = tg_id.x;
    const uint32_t row = tg_id.y;
    if (grp >= p.num_groups || row >= p.n_rows) return;

    const uint32_t K = min(p.top_k, 16u);
    const uint32_t chunk = (p.vocab_size + p.num_groups - 1u) / p.num_groups;
    const uint32_t start = grp * chunk;
    const uint32_t end   = min(start + chunk, p.vocab_size);

    device const float* row_logits = logits + uint64_t(row) * p.vocab_size;

    threadgroup float    sg_v[8];
    threadgroup uint32_t sg_i[8];
    const uint64_t out_base = (uint64_t(row) * p.num_groups + grp) * K;

    if (chunk <= 2048u) {
        // Fast zero-spill 8-register path (covers vocab_size <= 262,144 with 128 groups!)
        float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
        float v4 = -INFINITY, v5 = -INFINITY, v6 = -INFINITY, v7 = -INFINITY;
        uint32_t i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu, i3 = 0xFFFFFFFFu;
        uint32_t i4 = 0xFFFFFFFFu, i5 = 0xFFFFFFFFu, i6 = 0xFFFFFFFFu, i7 = 0xFFFFFFFFu;

        uint32_t idx = start + tid;
        if (idx < end) { float x = row_logits[idx]; v0 = isnan(x) ? -INFINITY : x; i0 = idx; } idx += 256u;
        if (idx < end) { float x = row_logits[idx]; v1 = isnan(x) ? -INFINITY : x; i1 = idx; } idx += 256u;
        if (idx < end) { float x = row_logits[idx]; v2 = isnan(x) ? -INFINITY : x; i2 = idx; } idx += 256u;
        if (idx < end) { float x = row_logits[idx]; v3 = isnan(x) ? -INFINITY : x; i3 = idx; } idx += 256u;
        if (idx < end) { float x = row_logits[idx]; v4 = isnan(x) ? -INFINITY : x; i4 = idx; } idx += 256u;
        if (idx < end) { float x = row_logits[idx]; v5 = isnan(x) ? -INFINITY : x; i5 = idx; } idx += 256u;
        if (idx < end) { float x = row_logits[idx]; v6 = isnan(x) ? -INFINITY : x; i6 = idx; } idx += 256u;
        if (idx < end) { float x = row_logits[idx]; v7 = isnan(x) ? -INFINITY : x; i7 = idx; }

        for (uint32_t step = 0; step < K; ++step) {
            float cv = v0; uint32_t ci = i0;
            df2_cand_max(cv, ci, v1, i1);
            df2_cand_max(cv, ci, v2, i2);
            df2_cand_max(cv, ci, v3, i3);
            df2_cand_max(cv, ci, v4, i4);
            df2_cand_max(cv, ci, v5, i5);
            df2_cand_max(cv, ci, v6, i6);
            df2_cand_max(cv, ci, v7, i7);

            df2_simd_argmax(cv, ci);
            if (lane == 0u) { sg_v[sg_id] = cv; sg_i[sg_id] = ci; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                float v2s = (lane < 8u) ? sg_v[lane] : -INFINITY;
                uint32_t i2s = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
                df2_simd_argmax(v2s, i2s);
                if (lane == 0u) { sg_v[0] = v2s; sg_i[0] = i2s; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float best_v = sg_v[0];
            const uint32_t best_id = sg_i[0];
            if (tid == 0u) {
                out_vals[out_base + step] = best_v;
                out_ids[out_base + step]  = best_id;
            }
            if (best_id != 0xFFFFFFFFu) {
                if      (i0 == best_id) { v0 = -INFINITY; i0 = 0xFFFFFFFFu; }
                else if (i1 == best_id) { v1 = -INFINITY; i1 = 0xFFFFFFFFu; }
                else if (i2 == best_id) { v2 = -INFINITY; i2 = 0xFFFFFFFFu; }
                else if (i3 == best_id) { v3 = -INFINITY; i3 = 0xFFFFFFFFu; }
                else if (i4 == best_id) { v4 = -INFINITY; i4 = 0xFFFFFFFFu; }
                else if (i5 == best_id) { v5 = -INFINITY; i5 = 0xFFFFFFFFu; }
                else if (i6 == best_id) { v6 = -INFINITY; i6 = 0xFFFFFFFFu; }
                else if (i7 == best_id) { v7 = -INFINITY; i7 = 0xFFFFFFFFu; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        // Fallback for giant vocab (> 262,144): K streaming passes with upper-bound exclusion
        float prev_v = INFINITY;
        uint32_t prev_id = 0u;
        for (uint32_t step = 0; step < K; ++step) {
            float cv = -INFINITY;
            uint32_t ci = 0xFFFFFFFFu;
            for (uint32_t idx = start + tid; idx < end; idx += 256u) {
                float x = row_logits[idx];
                if (isnan(x)) x = -INFINITY;
                if (step > 0u && (x > prev_v || (x == prev_v && idx <= prev_id))) continue;
                df2_cand_max(cv, ci, x, idx);
            }
            df2_simd_argmax(cv, ci);
            if (lane == 0u) { sg_v[sg_id] = cv; sg_i[sg_id] = ci; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                float v2s = (lane < 8u) ? sg_v[lane] : -INFINITY;
                uint32_t i2s = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
                df2_simd_argmax(v2s, i2s);
                if (lane == 0u) { sg_v[0] = v2s; sg_i[0] = i2s; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prev_v  = sg_v[0];
            prev_id = sg_i[0];
            if (tid == 0u) {
                out_vals[out_base + step] = prev_v;
                out_ids[out_base + step]  = prev_id;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Stage 2: Grid = (n_rows, 1, 1), TG = (256, 1, 1)
// total = num_groups * K <= 128 * 16 = 2048 -> always <= 8 scalar registers per thread!
kernel void df2_topk_stage2(
    device const float*    in_vals  [[buffer(0)]], // [n_rows, num_groups * top_k]
    device const uint32_t* in_ids   [[buffer(1)]], // [n_rows, num_groups * top_k]
    device float*          out_vals [[buffer(2)]], // [n_rows, top_k]
    device uint32_t*       out_ids  [[buffer(3)]], // [n_rows, top_k]
    constant Df2TopKParams& p       [[buffer(4)]],
    uint row   [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (row >= p.n_rows) return;
    const uint32_t K = min(p.top_k, 16u);
    const uint32_t total = p.num_groups * K;
    const uint64_t in_base = uint64_t(row) * total;

    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    float v4 = -INFINITY, v5 = -INFINITY, v6 = -INFINITY, v7 = -INFINITY;
    uint32_t i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu, i3 = 0xFFFFFFFFu;
    uint32_t i4 = 0xFFFFFFFFu, i5 = 0xFFFFFFFFu, i6 = 0xFFFFFFFFu, i7 = 0xFFFFFFFFu;

    uint32_t idx = tid;
    if (idx < total) { uint32_t id = in_ids[in_base + idx]; if (id != 0xFFFFFFFFu) { v0 = in_vals[in_base + idx]; i0 = id; } } idx += 256u;
    if (idx < total) { uint32_t id = in_ids[in_base + idx]; if (id != 0xFFFFFFFFu) { v1 = in_vals[in_base + idx]; i1 = id; } } idx += 256u;
    if (idx < total) { uint32_t id = in_ids[in_base + idx]; if (id != 0xFFFFFFFFu) { v2 = in_vals[in_base + idx]; i2 = id; } } idx += 256u;
    if (idx < total) { uint32_t id = in_ids[in_base + idx]; if (id != 0xFFFFFFFFu) { v3 = in_vals[in_base + idx]; i3 = id; } } idx += 256u;
    if (idx < total) { uint32_t id = in_ids[in_base + idx]; if (id != 0xFFFFFFFFu) { v4 = in_vals[in_base + idx]; i4 = id; } } idx += 256u;
    if (idx < total) { uint32_t id = in_ids[in_base + idx]; if (id != 0xFFFFFFFFu) { v5 = in_vals[in_base + idx]; i5 = id; } } idx += 256u;
    if (idx < total) { uint32_t id = in_ids[in_base + idx]; if (id != 0xFFFFFFFFu) { v6 = in_vals[in_base + idx]; i6 = id; } } idx += 256u;
    if (idx < total) { uint32_t id = in_ids[in_base + idx]; if (id != 0xFFFFFFFFu) { v7 = in_vals[in_base + idx]; i7 = id; } }

    threadgroup float    sg_v[8];
    threadgroup uint32_t sg_i[8];
    const uint64_t out_base = uint64_t(row) * K;

    for (uint32_t step = 0; step < K; ++step) {
        float cv = v0; uint32_t ci = i0;
        df2_cand_max(cv, ci, v1, i1);
        df2_cand_max(cv, ci, v2, i2);
        df2_cand_max(cv, ci, v3, i3);
        df2_cand_max(cv, ci, v4, i4);
        df2_cand_max(cv, ci, v5, i5);
        df2_cand_max(cv, ci, v6, i6);
        df2_cand_max(cv, ci, v7, i7);

        df2_simd_argmax(cv, ci);
        if (lane == 0u) { sg_v[sg_id] = cv; sg_i[sg_id] = ci; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float v2s = (lane < 8u) ? sg_v[lane] : -INFINITY;
            uint32_t i2s = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
            df2_simd_argmax(v2s, i2s);
            if (lane == 0u) { sg_v[0] = v2s; sg_i[0] = i2s; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float best_v = sg_v[0];
        const uint32_t best_id = sg_i[0];
        if (tid == 0u) {
            out_vals[out_base + step] = best_v;
            out_ids[out_base + step]  = best_id;
        }
        if (best_id != 0xFFFFFFFFu) {
            if      (i0 == best_id) { v0 = -INFINITY; i0 = 0xFFFFFFFFu; }
            else if (i1 == best_id) { v1 = -INFINITY; i1 = 0xFFFFFFFFu; }
            else if (i2 == best_id) { v2 = -INFINITY; i2 = 0xFFFFFFFFu; }
            else if (i3 == best_id) { v3 = -INFINITY; i3 = 0xFFFFFFFFu; }
            else if (i4 == best_id) { v4 = -INFINITY; i4 = 0xFFFFFFFFu; }
            else if (i5 == best_id) { v5 = -INFINITY; i5 = 0xFFFFFFFFu; }
            else if (i6 == best_id) { v6 = -INFINITY; i6 = 0xFFFFFFFFu; }
            else if (i7 == best_id) { v7 = -INFINITY; i7 = 0xFFFFFFFFu; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
