#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Mako Native Metal BERT / XLM-RoBERTa Embedding Kernels (FP32 Activations)
// Supports: bge-m3, XLM-RoBERTa, standard BERT post-LN architectures.
// Weights : F16, F32, BF16, Q8_0, Q4_K (zero-copy mmap).
// ============================================================================

struct EmbedLookupParams {
    uint32_t S;
    uint32_t H;
    uint32_t tok_fmt;      // 0=F16, 1=F32, 2=BF16, 3=Q8_0, 4=Q4_K
    uint32_t pos_fmt;      // 0=F16, 1=F32, 2=BF16
    uint32_t has_tok_type; // 0 or 1
    uint32_t pos_max;
    uint32_t vocab_size;
    uint32_t _pad;
};

struct EmbedLayerNormParams {
    uint32_t S;
    uint32_t H;
    float    eps;
    uint32_t flags; // bit 0: add residual first, bit 1: has bias
};

struct EmbedGemmParams {
    uint32_t N;
    uint32_t K;
    uint32_t S;
    uint32_t flags; // bit 0: has bias, bit 1: apply exact GELU
};

struct EmbedAttnParams {
    uint32_t S;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t causal;
    uint32_t q_stride;
    uint32_t k_stride;
    uint32_t v_stride;
    float    scale;
};

struct EmbedPoolParams {
    uint32_t S;
    uint32_t H;
    uint32_t pool_type; // 0=NONE(CLS), 1=MEAN, 2=CLS, 3=LAST
    uint32_t normalize; // 0 or 1
};

struct block_q8_0_emb {
    half   d;
    int8_t qs[32];
};

struct block_q4_K_emb {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

inline float emb_bf16_to_f32(uint16_t b) {
    return as_type<float>(uint32_t(b) << 16);
}

inline void emb_get_scale_min_k4(uint32_t j, device const uint8_t* q, thread float& sc, thread float& m) {
    if (j < 4u) {
        sc = float(q[j] & 63u);
        m  = float(q[j + 4u] & 63u);
    } else {
        sc = float((q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4));
        m  = float((q[j + 4u] >> 4)   | ((q[j]      >> 6) << 4));
    }
}

// Exact GELU via Abramowitz & Stegun 7.1.26 rational erf approximation (max err < 1.5e-7)
inline float emb_erf_approx(float x) {
    const float ax = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f +
                       t * (-1.453152027f + t * 1.061405429f))));
    const float y = 1.0f - poly * exp(-ax * ax);
    return (x >= 0.0f) ? y : -y;
}

inline float emb_gelu_exact(float x) {
    return 0.5f * x * (1.0f + emb_erf_approx(x * 0.7071067811865475f));
}

// ----------------------------------------------------------------------------
// 1. TOKEN + POSITION + OPTIONAL TOKEN_TYPE EMBEDDING LOOKUP
//    Grid: ((H + 127) / 128, S, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void embed_lookup_f32(
    device const uint8_t*     tok_embd  [[buffer(0)]],
    device const uint8_t*     pos_embd  [[buffer(1)]],
    device const float*       tok_type0 [[buffer(2)]],
    device const int32_t*     tokens    [[buffer(3)]],
    device float*             out       [[buffer(4)]],
    constant EmbedLookupParams& p       [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint32_t d = gid.x;
    const uint32_t t = gid.y;
    if (d >= p.H || t >= p.S) return;

    const uint32_t tok_id = min(uint32_t(max(tokens[t], 0)), p.vocab_size - 1u);
    const uint32_t pos_id = min(t, p.pos_max - 1u);

    float tv = 0.0f;
    if (p.tok_fmt == 0u) { // F16
        device const half* W = (device const half*)tok_embd;
        tv = float(W[uint64_t(tok_id) * p.H + d]);
    } else if (p.tok_fmt == 1u) { // F32
        device const float* W = (device const float*)tok_embd;
        tv = W[uint64_t(tok_id) * p.H + d];
    } else if (p.tok_fmt == 2u) { // BF16
        device const uint16_t* W = (device const uint16_t*)tok_embd;
        tv = emb_bf16_to_f32(W[uint64_t(tok_id) * p.H + d]);
    } else if (p.tok_fmt == 3u) { // Q8_0
        const uint32_t n_blocks = p.H >> 5;
        device const block_q8_0_emb* blk = (device const block_q8_0_emb*)tok_embd + uint64_t(tok_id) * n_blocks + (d >> 5);
        tv = float(blk->d) * float(blk->qs[d & 31u]);
    } else if (p.tok_fmt == 4u) { // Q4_K
        const uint32_t n_blocks = p.H >> 8;
        const uint32_t bi = d >> 8;
        const uint32_t pos = d & 255u;
        const uint32_t pair = pos >> 6;
        const uint32_t in_pair = pos & 63u;
        const uint32_t is_hi = in_pair >> 5;
        const uint32_t l = in_pair & 31u;
        device const block_q4_K_emb* blk = (device const block_q4_K_emb*)tok_embd + uint64_t(tok_id) * n_blocks + bi;
        float sc, m;
        emb_get_scale_min_k4(pair * 2u + is_hi, blk->scales, sc, m);
        uint8_t q = blk->qs[pair * 32u + l];
        float qv = float(is_hi ? (q >> 4) : (q & 0xFu));
        tv = float(blk->d) * sc * qv - float(blk->dmin) * m;
    }

    float pv = 0.0f;
    if (p.pos_fmt == 0u) { // F16
        device const half* P = (device const half*)pos_embd;
        pv = float(P[uint64_t(pos_id) * p.H + d]);
    } else if (p.pos_fmt == 1u) { // F32
        device const float* P = (device const float*)pos_embd;
        pv = P[uint64_t(pos_id) * p.H + d];
    } else { // BF16
        device const uint16_t* P = (device const uint16_t*)pos_embd;
        pv = emb_bf16_to_f32(P[uint64_t(pos_id) * p.H + d]);
    }

    float sum = tv + pv;
    if (p.has_tok_type != 0u) {
        sum += tok_type0[d];
    }
    out[uint64_t(t) * p.H + d] = sum;
}

// ----------------------------------------------------------------------------
// 2. LAYERNORM & FUSED RESIDUAL-ADD + LAYERNORM (FP32)
//    Grid: (S, 1, 1), TG: (256, 1, 1) (8 SIMDgroups)
// ----------------------------------------------------------------------------
kernel void embed_layernorm_f32(
    device float*                x     [[buffer(0)]], // in/out [S, H]
    device const float*          res   [[buffer(1)]], // optional residual [S, H]
    device const float*          gamma [[buffer(2)]], // [H]
    device const float*          beta  [[buffer(3)]], // [H]
    constant EmbedLayerNormParams& p   [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (tg_id >= p.S) return;
    threadgroup float sg_buf[8];
    threadgroup float tg_mean;
    threadgroup float tg_inv_std;
    const uint64_t base = uint64_t(tg_id) * p.H;
    device float* row = x + base;
    const bool add_res  = (p.flags & 1u) != 0u;
    const bool has_bias = (p.flags & 2u) != 0u;

    // Pass 1: optional residual add + mean
    float local_sum = 0.0f;
    if (add_res) {
        device const float* rrow = res + base;
        for (uint32_t i = tid; i < p.H; i += 256u) {
            float v = row[i] + rrow[i];
            row[i] = v;
            local_sum += v;
        }
    } else {
        for (uint32_t i = tid; i < p.H; i += 256u) {
            local_sum += row[i];
        }
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0u) sg_buf[sg_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) tg_mean = tot / float(p.H);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = tg_mean;

    // Pass 2: exact centered variance
    float local_var = 0.0f;
    for (uint32_t i = tid; i < p.H; i += 256u) {
        float d = row[i] - mean;
        local_var = fma(d, d, local_var);
    }
    local_var = simd_sum(local_var);
    if (lane == 0u) sg_buf[sg_id] = local_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) tg_inv_std = rsqrt(tot / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = tg_inv_std;

    // Pass 3: normalize + affine
    for (uint32_t i = tid; i < p.H; i += 256u) {
        float y = (row[i] - mean) * inv_std * gamma[i];
        if (has_bias) y += beta[i];
        row[i] = y;
    }
}

// ----------------------------------------------------------------------------
// 3. 32x32 SIMDGROUP_FLOAT8X8 TILED GEMM + OPTIONAL BIAS + OPTIONAL EXACT GELU
//    Y[S, N] = X[S, K] @ W[N, K]^T (+ bias[N]) (-> GELU)
//    Grid: ((N + 31) / 32, (S + 31) / 32, 1), TG: (128, 1, 1) (2x2 SGs)
// ----------------------------------------------------------------------------
inline void embed_gemm_store_epilogue(
    threadgroup float* w_smem,
    device float* y_tile,
    device const float* bias,
    uint32_t row_base, uint32_t N, uint32_t B, uint32_t flags, uint32_t tid
) {
    constexpr uint32_t WS = 36u;
    const bool has_bias = (flags & 1u) != 0u;
    const bool do_gelu  = (flags & 2u) != 0u;
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B && n < N) {
            float v = w_smem[lr * WS + lb];
            if (has_bias) v += bias[n];
            if (do_gelu)  v = emb_gelu_exact(v);
            y_tile[uint64_t(lb) * N + n] = v;
        }
    }
}

kernel void embed_gemm_f16_mma32(
    device const half*       W    [[buffer(0)]],
    device const float*      X    [[buffer(1)]],
    device float*            Y    [[buffer(2)]],
    device const float*      bias [[buffer(3)]],
    constant EmbedGemmParams& p   [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.S) return;
    const uint32_t B = min(32u, p.S - b_base);
    device const float* x_tile = X + uint64_t(b_base) * p.K;
    device float*       y_tile = Y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup float w_smem[32 * WS];
    threadgroup float x_smem[32 * XS];

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row = tid >> 2;
    const uint32_t u_col = (tid & 3u) << 3;
    const uint32_t global_r = min(row_base + u_row, p.N - 1u);
    const bool row_valid = (row_base + u_row) < p.N;
    device const half* w_row = W + uint64_t(global_r) * p.K;
    threadgroup float* w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t k0 = 0u; k0 < p.K; k0 += 32u) {
        if (row_valid && (k0 + u_col + 7u < p.K)) {
            *(threadgroup float4*)(w_dst + 0u) = float4(*(device const half4*)(w_row + k0 + u_col + 0u));
            *(threadgroup float4*)(w_dst + 4u) = float4(*(device const half4*)(w_row + k0 + u_col + 4u));
        } else {
            for (uint32_t j = 0u; j < 8u; ++j) {
                w_dst[j] = (row_valid && (k0 + u_col + j < p.K)) ? float(w_row[k0 + u_col + j]) : 0.0f;
            }
        }

        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B && (k0 + lk < p.K)) ? x_tile[uint64_t(lb) * p.K + k0 + lk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_sg * 16u < B) {
            const bool do_c1 = (c_sg * 16u + 8u) < B;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 x0, x1;
                simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                #pragma unroll
                for (uint32_t r = 0u; r < 2u; ++r) {
                    simdgroup_float8x8 wf;
                    simdgroup_load(wf, &w_smem[(r_sg * 16u + r * 8u) * WS + ks], WS);
                    simdgroup_multiply_accumulate(acc[r][0], wf, x0, acc[r][0]);
                    if (do_c1) simdgroup_multiply_accumulate(acc[r][1], wf, x1, acc[r][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c_sg * 16u < B) {
        const bool do_c1 = (c_sg * 16u + 8u) < B;
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t rr = r_sg * 16u + r * 8u;
            simdgroup_store(acc[r][0], &w_smem[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_smem[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    embed_gemm_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

kernel void embed_gemm_f32_mma32(
    device const float*      W    [[buffer(0)]],
    device const float*      X    [[buffer(1)]],
    device float*            Y    [[buffer(2)]],
    device const float*      bias [[buffer(3)]],
    constant EmbedGemmParams& p   [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.S) return;
    const uint32_t B = min(32u, p.S - b_base);
    device const float* x_tile = X + uint64_t(b_base) * p.K;
    device float*       y_tile = Y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup float w_smem[32 * WS];
    threadgroup float x_smem[32 * XS];

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row = tid >> 2;
    const uint32_t u_col = (tid & 3u) << 3;
    const uint32_t global_r = min(row_base + u_row, p.N - 1u);
    const bool row_valid = (row_base + u_row) < p.N;
    device const float* w_row = W + uint64_t(global_r) * p.K;
    threadgroup float* w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t k0 = 0u; k0 < p.K; k0 += 32u) {
        if (row_valid && (k0 + u_col + 7u < p.K)) {
            *(threadgroup float4*)(w_dst + 0u) = *(device const float4*)(w_row + k0 + u_col + 0u);
            *(threadgroup float4*)(w_dst + 4u) = *(device const float4*)(w_row + k0 + u_col + 4u);
        } else {
            for (uint32_t j = 0u; j < 8u; ++j) {
                w_dst[j] = (row_valid && (k0 + u_col + j < p.K)) ? w_row[k0 + u_col + j] : 0.0f;
            }
        }

        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B && (k0 + lk < p.K)) ? x_tile[uint64_t(lb) * p.K + k0 + lk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_sg * 16u < B) {
            const bool do_c1 = (c_sg * 16u + 8u) < B;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 x0, x1;
                simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                #pragma unroll
                for (uint32_t r = 0u; r < 2u; ++r) {
                    simdgroup_float8x8 wf;
                    simdgroup_load(wf, &w_smem[(r_sg * 16u + r * 8u) * WS + ks], WS);
                    simdgroup_multiply_accumulate(acc[r][0], wf, x0, acc[r][0]);
                    if (do_c1) simdgroup_multiply_accumulate(acc[r][1], wf, x1, acc[r][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c_sg * 16u < B) {
        const bool do_c1 = (c_sg * 16u + 8u) < B;
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t rr = r_sg * 16u + r * 8u;
            simdgroup_store(acc[r][0], &w_smem[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_smem[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    embed_gemm_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

kernel void embed_gemm_bf16_mma32(
    device const uint16_t*   W    [[buffer(0)]],
    device const float*      X    [[buffer(1)]],
    device float*            Y    [[buffer(2)]],
    device const float*      bias [[buffer(3)]],
    constant EmbedGemmParams& p   [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.S) return;
    const uint32_t B = min(32u, p.S - b_base);
    device const float* x_tile = X + uint64_t(b_base) * p.K;
    device float*       y_tile = Y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup float w_smem[32 * WS];
    threadgroup float x_smem[32 * XS];

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row = tid >> 2;
    const uint32_t u_col = (tid & 3u) << 3;
    const uint32_t global_r = min(row_base + u_row, p.N - 1u);
    const bool row_valid = (row_base + u_row) < p.N;
    device const uint16_t* w_row = W + uint64_t(global_r) * p.K;
    threadgroup float* w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint32_t j = 0u; j < 8u; ++j) {
            w_dst[j] = (row_valid && (k0 + u_col + j < p.K)) ? emb_bf16_to_f32(w_row[k0 + u_col + j]) : 0.0f;
        }
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B && (k0 + lk < p.K)) ? x_tile[uint64_t(lb) * p.K + k0 + lk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_sg * 16u < B) {
            const bool do_c1 = (c_sg * 16u + 8u) < B;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 x0, x1;
                simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                #pragma unroll
                for (uint32_t r = 0u; r < 2u; ++r) {
                    simdgroup_float8x8 wf;
                    simdgroup_load(wf, &w_smem[(r_sg * 16u + r * 8u) * WS + ks], WS);
                    simdgroup_multiply_accumulate(acc[r][0], wf, x0, acc[r][0]);
                    if (do_c1) simdgroup_multiply_accumulate(acc[r][1], wf, x1, acc[r][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c_sg * 16u < B) {
        const bool do_c1 = (c_sg * 16u + 8u) < B;
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t rr = r_sg * 16u + r * 8u;
            simdgroup_store(acc[r][0], &w_smem[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_smem[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    embed_gemm_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

kernel void embed_gemm_q8_0_mma32(
    device const block_q8_0_emb* W    [[buffer(0)]],
    device const float*          X    [[buffer(1)]],
    device float*                Y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant EmbedGemmParams&    p    [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.S) return;
    const uint32_t B = min(32u, p.S - b_base);
    const uint32_t n_blocks = p.K >> 5;
    device const float* x_tile = X + uint64_t(b_base) * p.K;
    device float*       y_tile = Y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup float w_smem[32 * WS];
    threadgroup float x_smem[32 * XS];

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row = tid >> 2;
    const uint32_t u_col = (tid & 3u) << 3;
    const uint32_t global_r = min(row_base + u_row, p.N - 1u);
    const bool row_valid = (row_base + u_row) < p.N;
    device const block_q8_0_emb* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup float* w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t g = 0u; g < n_blocks; ++g) {
        const uint32_t k0 = g << 5;
        if (row_valid) {
            device const block_q8_0_emb* blk = w_row + g;
            const float dv = float(blk->d);
            *(threadgroup float4*)(w_dst + 0u) = float4(char4(*(device const packed_char4*)(blk->qs + u_col))) * dv;
            *(threadgroup float4*)(w_dst + 4u) = float4(char4(*(device const packed_char4*)(blk->qs + u_col + 4u))) * dv;
        } else {
            *(threadgroup float4*)(w_dst + 0u) = float4(0.0f);
            *(threadgroup float4*)(w_dst + 4u) = float4(0.0f);
        }

        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B) ? x_tile[uint64_t(lb) * p.K + k0 + lk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_sg * 16u < B) {
            const bool do_c1 = (c_sg * 16u + 8u) < B;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 x0, x1;
                simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                #pragma unroll
                for (uint32_t r = 0u; r < 2u; ++r) {
                    simdgroup_float8x8 wf;
                    simdgroup_load(wf, &w_smem[(r_sg * 16u + r * 8u) * WS + ks], WS);
                    simdgroup_multiply_accumulate(acc[r][0], wf, x0, acc[r][0]);
                    if (do_c1) simdgroup_multiply_accumulate(acc[r][1], wf, x1, acc[r][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c_sg * 16u < B) {
        const bool do_c1 = (c_sg * 16u + 8u) < B;
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t rr = r_sg * 16u + r * 8u;
            simdgroup_store(acc[r][0], &w_smem[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_smem[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    embed_gemm_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

kernel void embed_gemm_q4_k_mma32(
    device const block_q4_K_emb* W    [[buffer(0)]],
    device const float*          X    [[buffer(1)]],
    device float*                Y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant EmbedGemmParams&    p    [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.S) return;
    const uint32_t B = min(32u, p.S - b_base);
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t k_groups = p.K >> 5;
    device const float* x_tile = X + uint64_t(b_base) * p.K;
    device float*       y_tile = Y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup float w_smem[32 * WS];
    threadgroup float x_smem[32 * XS];

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row = tid >> 2;
    const uint32_t u_col = (tid & 3u) << 3;
    const uint32_t global_r = min(row_base + u_row, p.N - 1u);
    const bool row_valid = (row_base + u_row) < p.N;
    device const block_q4_K_emb* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup float* w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t g = 0u; g < k_groups; ++g) {
        const uint32_t k0 = g << 5;
        if (row_valid) {
            const uint32_t bi = g >> 3;
            const uint32_t sub = g & 7u;
            const uint32_t pair = sub >> 1;
            const uint32_t is_hi = sub & 1u;
            device const block_q4_K_emb* blk = w_row + bi;
            float sc, m;
            emb_get_scale_min_k4(sub, blk->scales, sc, m);
            const float fs = float(blk->d) * sc;
            const float fb = -(float(blk->dmin) * m);
            device const uint8_t* qp = blk->qs + pair * 32u + u_col;
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint8_t b = qp[j];
                float qv = float(is_hi ? (b >> 4) : (b & 0xFu));
                w_dst[j] = fma(fs, qv, fb);
            }
        } else {
            *(threadgroup float4*)(w_dst + 0u) = float4(0.0f);
            *(threadgroup float4*)(w_dst + 4u) = float4(0.0f);
        }

        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B) ? x_tile[uint64_t(lb) * p.K + k0 + lk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_sg * 16u < B) {
            const bool do_c1 = (c_sg * 16u + 8u) < B;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 x0, x1;
                simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                #pragma unroll
                for (uint32_t r = 0u; r < 2u; ++r) {
                    simdgroup_float8x8 wf;
                    simdgroup_load(wf, &w_smem[(r_sg * 16u + r * 8u) * WS + ks], WS);
                    simdgroup_multiply_accumulate(acc[r][0], wf, x0, acc[r][0]);
                    if (do_c1) simdgroup_multiply_accumulate(acc[r][1], wf, x1, acc[r][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c_sg * 16u < B) {
        const bool do_c1 = (c_sg * 16u + 8u) < B;
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t rr = r_sg * 16u + r * 8u;
            simdgroup_store(acc[r][0], &w_smem[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_smem[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    embed_gemm_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

// ----------------------------------------------------------------------------
// 4. BIDIRECTIONAL (OR CAUSAL) MULTI-HEAD ATTENTION (Exact FP32 Online Softmax)
//    Grid: ((S + 3) / 4, n_heads, 1), TG: (128, 1, 1) (4 SIMDgroups -> 4 queries/TG)
// ----------------------------------------------------------------------------
template <uint32_t HEAD_DIM, uint32_t TILE_K>
inline void embed_mha_f32_tiled_impl(
    device const float* Q,
    device const float* K,
    device const float* V,
    device float*       O,
    constant EmbedAttnParams& p,
    threadgroup float* k_smem,
    threadgroup float* v_smem,
    uint2 tg_id,
    uint tid,
    uint sg_id,
    uint lane
) {
    constexpr uint32_t ELEMS_PER_LANE = HEAD_DIM / 32u;
    const uint32_t q_pos = tg_id.x * 4u + sg_id;
    const uint32_t head  = tg_id.y;
    const bool active_q = (q_pos < p.S) && (head < p.n_heads);
    const uint32_t d_off = lane * ELEMS_PER_LANE;
    const uint32_t h_off = head * HEAD_DIM;

    float qv[ELEMS_PER_LANE];
    float oi[ELEMS_PER_LANE];
    #pragma unroll
    for (uint32_t e = 0u; e < ELEMS_PER_LANE; ++e) {
        qv[e] = active_q ? (Q[uint64_t(q_pos) * p.q_stride + h_off + d_off + e] * p.scale) : 0.0f;
        oi[e] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    const uint32_t tg_max_k = (p.causal != 0u) ? min(tg_id.x * 4u + 4u, p.S) : p.S;
    const uint32_t my_k_end = (p.causal != 0u) ? min(q_pos + 1u, p.S) : p.S;
    const uint32_t tile_elems = TILE_K * HEAD_DIM;

    for (uint32_t k0 = 0u; k0 < tg_max_k; k0 += TILE_K) {
        const uint32_t cur_k = min(TILE_K, tg_max_k - k0);
        for (uint32_t idx = tid * 4u; idx < tile_elems; idx += 512u) {
            const uint32_t lt = idx / HEAD_DIM;
            const uint32_t ld = idx % HEAD_DIM;
            if (lt < cur_k) {
                const uint32_t kt = k0 + lt;
                *(threadgroup float4*)(k_smem + idx) = *(device const float4*)(K + uint64_t(kt) * p.k_stride + h_off + ld);
                *(threadgroup float4*)(v_smem + idx) = *(device const float4*)(V + uint64_t(kt) * p.v_stride + h_off + ld);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            const uint32_t lim = (k0 < my_k_end) ? min(cur_k, my_k_end - k0) : 0u;
            for (uint32_t lt = 0u; lt < lim; ++lt) {
                threadgroup const float* ks = k_smem + lt * HEAD_DIM + d_off;
                float partial = 0.0f;
                #pragma unroll
                for (uint32_t e = 0u; e < ELEMS_PER_LANE; ++e) {
                    partial = fma(qv[e], ks[e], partial);
                }
                float score = simd_sum(partial);
                float m_new = max(m_i, score);
                float alpha = exp(m_i - m_new);
                float w     = exp(score - m_new);
                l_i = l_i * alpha + w;
                m_i = m_new;

                threadgroup const float* vs = v_smem + lt * HEAD_DIM + d_off;
                #pragma unroll
                for (uint32_t e = 0u; e < ELEMS_PER_LANE; ++e) {
                    oi[e] = fma(w, vs[e], oi[e] * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_q) {
        const float inv_l = 1.0f / max(l_i, 1e-12f);
        device float* o_dst = O + uint64_t(q_pos) * (p.n_heads * HEAD_DIM) + h_off + d_off;
        #pragma unroll
        for (uint32_t e = 0u; e < ELEMS_PER_LANE; ++e) {
            o_dst[e] = oi[e] * inv_l;
        }
    }
}

kernel void embed_mha_f32_d64(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float*       O [[buffer(3)]],
    constant EmbedAttnParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float k_smem[16 * 64];
    threadgroup float v_smem[16 * 64];
    embed_mha_f32_tiled_impl<64u, 16u>(Q, K, V, O, p, k_smem, v_smem, tg_id, tid, sg_id, lane);
}

kernel void embed_mha_f32_d128(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float*       O [[buffer(3)]],
    constant EmbedAttnParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float k_smem[8 * 128];
    threadgroup float v_smem[8 * 128];
    embed_mha_f32_tiled_impl<128u, 8u>(Q, K, V, O, p, k_smem, v_smem, tg_id, tid, sg_id, lane);
}

// Generic fallback for any head_dim (e.g. 32, 48, 80, 96, 256)
// Grid: (S, n_heads, 1), TG: (32, 1, 1)
kernel void embed_mha_f32_generic(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float*       O [[buffer(3)]],
    constant EmbedAttnParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint32_t q_pos = tg_id.x;
    const uint32_t head  = tg_id.y;
    if (q_pos >= p.S || head >= p.n_heads) return;

    const uint32_t D = p.head_dim;
    const uint32_t h_off = head * D;
    const uint32_t k_end = (p.causal != 0u) ? (q_pos + 1u) : p.S;
    device const float* q_row = Q + uint64_t(q_pos) * p.q_stride + h_off;
    device float* o_row = O + uint64_t(q_pos) * (p.n_heads * D) + h_off;

    for (uint32_t d = lane; d < D; d += 32u) o_row[d] = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;

    for (uint32_t kt = 0u; kt < k_end; ++kt) {
        device const float* k_row = K + uint64_t(kt) * p.k_stride + h_off;
        float dot_acc = 0.0f;
        for (uint32_t d = lane; d < D; d += 32u) {
            dot_acc = fma(q_row[d], k_row[d], dot_acc);
        }
        float score = simd_sum(dot_acc) * p.scale;
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float w     = exp(score - m_new);
        l_i = l_i * alpha + w;
        m_i = m_new;

        device const float* v_row = V + uint64_t(kt) * p.v_stride + h_off;
        for (uint32_t d = lane; d < D; d += 32u) {
            o_row[d] = fma(w, v_row[d], o_row[d] * alpha);
        }
    }
    const float inv_l = 1.0f / max(l_i, 1e-12f);
    for (uint32_t d = lane; d < D; d += 32u) {
        o_row[d] *= inv_l;
    }
}

// ----------------------------------------------------------------------------
// 5. POOLING (CLS / MEAN / LAST) + OPTIONAL L2 NORMALIZATION
//    Grid: (1, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void embed_pool_l2norm_f32(
    device const float*      X   [[buffer(0)]], // [S, H]
    device float*            out [[buffer(1)]], // [H]
    constant EmbedPoolParams& p  [[buffer(2)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sum[8];
    threadgroup float tg_inv_norm;
    float local_ss = 0.0f;

    for (uint32_t d = tid; d < p.H; d += 256u) {
        float v = 0.0f;
        if (p.pool_type == 1u) { // MEAN
            float acc = 0.0f;
            for (uint32_t t = 0u; t < p.S; ++t) {
                acc += X[uint64_t(t) * p.H + d];
            }
            v = acc / float(max(p.S, 1u));
        } else if (p.pool_type == 3u) { // LAST
            v = X[uint64_t(p.S - 1u) * p.H + d];
        } else { // CLS (2) or NONE (0)
            v = X[d];
        }
        out[d] = v;
        local_ss = fma(v, v, local_ss);
    }

    if (p.normalize == 0u) return;

    local_ss = simd_sum(local_ss);
    if (lane == 0u) sg_sum[sg_id] = local_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sum[lane] : 0.0f);
        if (lane == 0u) tg_inv_norm = 1.0f / max(sqrt(tot), 1e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_norm = tg_inv_norm;
    for (uint32_t d = tid; d < p.H; d += 256u) {
        out[d] *= inv_norm;
    }
}
