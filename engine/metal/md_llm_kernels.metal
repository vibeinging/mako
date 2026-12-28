#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// Shared ABI with md_expert.h. Slot 30 stays bound for the entire serial encoder.
struct ExpertTrapState {
    uint32_t epoch, tripped, miss_layer, batch_size, required_count, missing_count;
    uint32_t required_ids[256], missing_ids[256];
};
static_assert(sizeof(ExpertTrapState) == 2072, "ExpertTrapState ABI mismatch");

// ============================================================================
// Mako Native Metal LLM Inference Kernels (Phase 2)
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

struct LlmMoeRouteParams {
    uint32_t hidden_size;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t norm_top_k_prob;
};

struct LlmMoeGateUpParams {
    uint32_t N;                    // expert_inter_size
    uint32_t K;                    // hidden_size
    uint32_t top_k;
    uint32_t gate_fmt;  // ExpertQuantType ID
    uint32_t up_fmt;
    uint32_t _pad;
    uint64_t gate_expert_stride;   // bytes per expert
    uint64_t up_expert_stride;     // bytes per expert
};

struct LlmGemmParams {
    uint32_t N;
    uint32_t K;
    uint32_t B;
    uint32_t flags; // bit 0: add_to_dst (fused residual), bit 1: has_bias (F32 bias)
};

struct LlmEmbedMbParams {
    uint32_t dim;
    uint32_t B;
    uint32_t fmt;  // ExpertQuantType ID
    uint32_t _pad;
};

struct LlmPrefillAttnParams {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t start_pos;
    uint32_t B;
    uint32_t max_seq;
    float    scale;
    uint32_t n_prefix_active;
};

struct LlmMoeTrapCheckParams {
    uint32_t layer;
    uint32_t B;
    uint32_t top_k;
    uint32_t n_experts;
};

struct LlmMoeDownParams {
    uint32_t N;                    // hidden_size
    uint32_t K;                    // expert_inter_size
    uint32_t top_k;
    uint32_t down_fmt;  // ExpertQuantType ID
    uint64_t down_expert_stride;   // bytes per expert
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

struct block_q4_0_raw {
    half    d;
    uint8_t qs[16];
};

struct block_q5_0_raw {
    half    d;
    uint8_t qh[4];
    uint8_t qs[16];
};

static_assert(sizeof(block_q4_0_raw) == 18, "block_q4_0_raw must be 18 bytes");
static_assert(sizeof(block_q5_0_raw) == 22, "block_q5_0_raw must be 22 bytes");

inline float dequant_q4_0_lane(device const block_q4_0_raw* blk, uint32_t lane) {
    const uint8_t b = blk->qs[lane & 15u];
    const int q = int((lane < 16u) ? (b & 0x0Fu) : (b >> 4)) - 8;
    return float(blk->d) * float(q);
}

inline float dequant_q5_0_lane(device const block_q5_0_raw* blk, uint32_t lane) {
    const uint32_t qh = uint32_t(blk->qh[0])
                      | (uint32_t(blk->qh[1]) << 8)
                      | (uint32_t(blk->qh[2]) << 16)
                      | (uint32_t(blk->qh[3]) << 24);
    const uint8_t b = blk->qs[lane & 15u];
    const uint32_t nib = (lane < 16u) ? uint32_t(b & 0x0Fu) : uint32_t(b >> 4);
    const int q = int(nib | (((qh >> lane) & 1u) << 4)) - 16;
    return float(blk->d) * float(q);
}

struct block_q4_1_raw { half d, m; uint8_t qs[16]; };
struct block_q5_1_raw { half d, m; uint8_t qh[4], qs[16]; };
struct block_q2_K_raw { uint8_t scales[16], qs[64]; half d, dmin; };
struct block_q3_K_raw { uint8_t hmask[32], qs[64], scales[12]; half d; };
struct block_iq4_nl_raw { half d; uint8_t qs[16]; };
struct block_iq4_xs_raw { half d; uint16_t scales_h; uint8_t scales_l[4], qs[128]; };
static_assert(sizeof(block_q4_1_raw) == 20, "Q4_1 layout");
static_assert(sizeof(block_q5_1_raw) == 24, "Q5_1 layout");
static_assert(sizeof(block_q2_K_raw) == 84, "Q2_K layout");
static_assert(sizeof(block_q3_K_raw) == 110 && alignof(block_q3_K_raw) == 2, "Q3_K layout");
static_assert(sizeof(block_iq4_nl_raw) == 18, "IQ4_NL layout");
static_assert(sizeof(block_iq4_xs_raw) == 136, "IQ4_XS layout");

constant int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline uint nibble32(device const uint8_t* qs, uint i) {
    return (qs[i & 15u] >> ((i & 16u) >> 2)) & 15u;
}

inline float unpack(device const block_q5_0_raw& b, uint i) {
    return dequant_q5_0_lane(&b, i);
}

inline float unpack(device const block_q4_1_raw& b, uint i) {
    return float(b.d) * float(nibble32(b.qs, i)) + float(b.m);
}

inline float unpack(device const block_q5_1_raw& b, uint i) {
    const uint high = (b.qh[i >> 3] >> (i & 7u)) & 1u;
    return float(b.d) * float(nibble32(b.qs, i) | (high << 4)) + float(b.m);
}

inline uint low2_k(device const uint8_t* qs, uint i) {
    return (qs[(i >> 7) * 32u + (i & 31u)] >> (2u * ((i >> 5) & 3u))) & 3u;
}

inline float unpack(device const block_q2_K_raw& b, uint i) {
    const uint s = b.scales[i >> 4];
    return float(b.d) * float(s & 15u) * float(low2_k(b.qs, i)) - float(b.dmin) * float(s >> 4);
}

inline float unpack(device const block_q3_K_raw& b, uint i) {
    // Odd blocks start two bytes off a word boundary. Gather the scale by byte.
    const uint sub = i >> 4;
    const uint lo = (b.scales[sub & 7u] >> (4u * (sub >> 3))) & 15u;
    const uint hi = (b.scales[8u + (sub & 3u)] >> (2u * (sub >> 2))) & 3u;
    const int q = int(low2_k(b.qs, i)) - ((b.hmask[i & 31u] & (1u << (i >> 5))) ? 0 : 4);
    return float(b.d) * float(int(lo | (hi << 4)) - 32) * float(q);
}

inline float unpack(device const block_iq4_nl_raw& b, uint i) {
    return float(b.d) * float(kvalues_iq4nl[nibble32(b.qs, i)]);
}

inline float unpack(device const block_iq4_xs_raw& b, uint i) {
    const uint sub = i >> 5;
    const uint lo = (b.scales_l[sub >> 1] >> (4u * (sub & 1u))) & 15u;
    const uint hi = (b.scales_h >> (2u * sub)) & 3u;
    const uint code = nibble32(b.qs + 16u * sub, i);
    return float(b.d) * float(int(lo | (hi << 4)) - 32) * float(kvalues_iq4nl[code]);
}

template<typename Block, uint Width>
inline float quant_value(device const Block* w, uint64_t index) {
    return unpack(w[index / Width], uint(index % Width));
}

// One SIMD lane visits the same column of each successive 32-element slice.
template<typename Block, uint Width, typename X>
inline float quant_dot(device const uint8_t* raw, uint row, uint K, device const X* x, uint lane) {
    device const Block* w = (device const Block*)raw + uint64_t(row) * (K / Width);
    float acc = 0.0f;
    for (uint k = lane; k < K; k += 32u)
        acc = fma(quant_value<Block, Width>(w, k), float(x[k]), acc);
    return acc;
}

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

kernel void llm_embed_q5_k(
    device const block_q5_K_raw* W [[buffer(0)]],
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

    device const block_q5_K_raw* blk = W + uint64_t(token_id) * n_blocks + bi;
    float sc, m;
    get_scale_min_k4(pair * 2u + is_hi, blk->scales, sc, m);
    uint8_t q = blk->qs[pair * 32u + l];
    uint32_t ql = is_hi ? (q >> 4) : (q & 0xFu);
    uint32_t qh = ((blk->qh[l] >> (pair * 2u + is_hi)) & 1u) << 4;
    y[tid] = half(float(blk->d) * sc * float(ql | qh) - float(blk->dmin) * m);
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

kernel void llm_embed_q4_0(
    device const block_q4_0_raw* W [[buffer(0)]],
    device half*                 y [[buffer(1)]],
    constant uint32_t&    token_id [[buffer(2)]],
    constant uint32_t&    dim      [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= dim) return;
    const uint32_t n_blocks = dim >> 5;
    device const block_q4_0_raw* blk = W + uint64_t(token_id) * n_blocks + (tid >> 5);
    y[tid] = half(dequant_q4_0_lane(blk, tid & 31u));
}

template<typename Block, uint Width>
kernel void llm_embed_quant(
    device const Block* W [[buffer(0)]],
    device half*                 y [[buffer(1)]],
    constant uint32_t&    token_id [[buffer(2)]],
    constant uint32_t&    dim      [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= dim) return;
    y[tid] = half(quant_value<Block, Width>(W, uint64_t(token_id) * dim + tid));
}

#define INSTANTIATE_EMBED(Name, Block, Width) \
    template [[host_name(Name)]] kernel void llm_embed_quant<Block, Width>( \
        device const Block*, device half*, \
        constant uint&, constant uint&, uint);
INSTANTIATE_EMBED("llm_embed_q5_0", block_q5_0_raw, 32)
INSTANTIATE_EMBED("llm_embed_q4_1", block_q4_1_raw, 32)
INSTANTIATE_EMBED("llm_embed_q5_1", block_q5_1_raw, 32)
INSTANTIATE_EMBED("llm_embed_q2_k", block_q2_K_raw, 256)
INSTANTIATE_EMBED("llm_embed_q3_k", block_q3_K_raw, 256)
INSTANTIATE_EMBED("llm_embed_iq4_nl", block_iq4_nl_raw, 32)
INSTANTIATE_EMBED("llm_embed_iq4_xs", block_iq4_xs_raw, 256)
#undef INSTANTIATE_EMBED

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
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*  x     [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device half*        y     [[buffer(2)]],
    constant LlmNormParams& p [[buffer(3)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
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
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half* gate [[buffer(0)]],
    device const half* up   [[buffer(1)]],
    device half*       out  [[buffer(2)]],
    constant uint32_t& n    [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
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
    device const ExpertTrapState* trap [[buffer(30)]],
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
    if (trap && trap->tripped != 0u) return;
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
    device const ExpertTrapState* trap [[buffer(30)]],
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
    if (trap && trap->tripped != 0u) return;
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

inline float dot_q5k_blk(device const block_q5_K_raw* blk, uint32_t lane, uint32_t pair, uint32_t l4,
                         float4 x_lo, float4 x_hi, float xsum_lo, float xsum_hi) {
    const float d  = float(blk->d);
    const float dm = float(blk->dmin);
    float sc_l, m_l, sc_h, m_h;
    get_scale_min_k4(pair * 2u,      blk->scales, sc_l, m_l);
    get_scale_min_k4(pair * 2u + 1u, blk->scales, sc_h, m_h);

    const uint32_t q4 = *(device const uint32_t*)(blk->qs + (lane << 2));
    const uint32_t h4 = *(device const uint32_t*)(blk->qh + l4);
    const uint32_t h_lo = (h4 >> (pair * 2u)) & 0x01010101u;
    const uint32_t h_hi = (h4 >> (pair * 2u + 1u)) & 0x01010101u;
    const uint32_t q_lo = (q4 & 0x0F0F0F0Fu) | (h_lo << 4);
    const uint32_t q_hi = ((q4 >> 4) & 0x0F0F0F0Fu) | (h_hi << 4);

    const float4 ql = float4(float(q_lo & 0x1Fu), float((q_lo >> 8) & 0x1Fu),
                             float((q_lo >> 16) & 0x1Fu), float((q_lo >> 24) & 0x1Fu));
    const float4 qh = float4(float(q_hi & 0x1Fu), float((q_hi >> 8) & 0x1Fu),
                             float((q_hi >> 16) & 0x1Fu), float((q_hi >> 24) & 0x1Fu));
    return fma(d * sc_l, dot(ql, x_lo), -(dm * m_l * xsum_lo)) +
           fma(d * sc_h, dot(qh, x_hi), -(dm * m_h * xsum_hi));
}

kernel void llm_gemv_q5_k(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q5_K_raw* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemvParams&      p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t n_blocks = p.K >> 8;
    const uint32_t pair = lane >> 3;
    const uint32_t l4   = (lane & 7u) << 2;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const block_q5_K_raw* w0 = W + uint64_t(r0) * n_blocks;
    device const block_q5_K_raw* w1 = W + uint64_t(r1) * n_blocks;
    device const block_q5_K_raw* w2 = W + uint64_t(r2) * n_blocks;
    device const block_q5_K_raw* w3 = W + uint64_t(r3) * n_blocks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        const uint32_t xb = (bi << 8) + (pair << 6) + l4;
        const float4 x_lo = float4(*(device const half4*)(x + xb));
        const float4 x_hi = float4(*(device const half4*)(x + xb + 32u));
        const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
        const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

        a0 += dot_q5k_blk(w0 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        a1 += dot_q5k_blk(w1 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        a2 += dot_q5k_blk(w2 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        a3 += dot_q5k_blk(w3 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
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

kernel void llm_gemv_q4_k(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q4_K_raw* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemvParams&      p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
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
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q4_K_raw* Wg [[buffer(0)]],
    device const block_q4_K_raw* Wu [[buffer(1)]],
    device const half*           x  [[buffer(2)]],
    device half*                 y  [[buffer(3)]],
    constant LlmGemvParams&      p  [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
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
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q6_K_raw* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemvParams&      p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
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
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q8_0_raw* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemvParams&      p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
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

kernel void llm_gemv_q4_0(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q4_0_raw* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemvParams&      p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t n_blocks = p.K >> 5;
    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const block_q4_0_raw* w0 = W + uint64_t(r0) * n_blocks;
    device const block_q4_0_raw* w1 = W + uint64_t(r1) * n_blocks;
    device const block_q4_0_raw* w2 = W + uint64_t(r2) * n_blocks;
    device const block_q4_0_raw* w3 = W + uint64_t(r3) * n_blocks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        const float xv = float(x[(bi << 5) + lane]);
        a0 = fma(dequant_q4_0_lane(w0 + bi, lane), xv, a0);
        a1 = fma(dequant_q4_0_lane(w1 + bi, lane), xv, a1);
        a2 = fma(dequant_q4_0_lane(w2 + bi, lane), xv, a2);
        a3 = fma(dequant_q4_0_lane(w3 + bi, lane), xv, a3);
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

template<typename Block, uint Width>
kernel void llm_gemv_quant(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const Block* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemvParams&      p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t n_blocks = p.K / Width;
    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const Block* w0 = W + uint64_t(r0) * n_blocks;
    device const Block* w1 = W + uint64_t(r1) * n_blocks;
    device const Block* w2 = W + uint64_t(r2) * n_blocks;
    device const Block* w3 = W + uint64_t(r3) * n_blocks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t k = lane; k < p.K; k += 32u) {
        const float xv = float(x[k]);
        a0 = fma(quant_value<Block, Width>(w0, k), xv, a0);
        a1 = fma(quant_value<Block, Width>(w1, k), xv, a1);
        a2 = fma(quant_value<Block, Width>(w2, k), xv, a2);
        a3 = fma(quant_value<Block, Width>(w3, k), xv, a3);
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

#define INSTANTIATE_GEMV(Name, Block, Width) \
    template [[host_name(Name)]] kernel void llm_gemv_quant<Block, Width>( \
        device const ExpertTrapState*, device const Block*, device const half*, device half*, device const float*, \
        constant LlmGemvParams&, uint, uint, uint);
INSTANTIATE_GEMV("llm_gemv_q5_0", block_q5_0_raw, 32)
INSTANTIATE_GEMV("llm_gemv_q4_1", block_q4_1_raw, 32)
INSTANTIATE_GEMV("llm_gemv_q5_1", block_q5_1_raw, 32)
INSTANTIATE_GEMV("llm_gemv_q2_k", block_q2_K_raw, 256)
INSTANTIATE_GEMV("llm_gemv_q3_k", block_q3_K_raw, 256)
INSTANTIATE_GEMV("llm_gemv_iq4_nl", block_iq4_nl_raw, 32)
INSTANTIATE_GEMV("llm_gemv_iq4_xs", block_iq4_xs_raw, 256)
#undef INSTANTIATE_GEMV

kernel void llm_gemv_f16(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*      W    [[buffer(0)]],
    device const half*      x    [[buffer(1)]],
    device half*            y    [[buffer(2)]],
    device const float*     bias [[buffer(3)]],
    constant LlmGemvParams& p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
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
    // Odd FFN widths leave subsequent rows unaligned for vector loads.
    if ((p.K & 3u) == 0u) {
        for (uint32_t k = lane * 4u; k + 3u < p.K; k += 128u) {
            float4 xv = float4(*(device const half4*)(x + k));
            a0 += dot(float4(*(device const half4*)(w0 + k)), xv);
            a1 += dot(float4(*(device const half4*)(w1 + k)), xv);
            a2 += dot(float4(*(device const half4*)(w2 + k)), xv);
            a3 += dot(float4(*(device const half4*)(w3 + k)), xv);
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            const float xv = float(x[k]);
            a0 = fma(float(w0[k]), xv, a0);
            a1 = fma(float(w1[k]), xv, a1);
            a2 = fma(float(w2[k]), xv, a2);
            a3 = fma(float(w3[k]), xv, a3);
        }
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
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint16_t*  W    [[buffer(0)]],
    device const half*      x    [[buffer(1)]],
    device half*            y    [[buffer(2)]],
    device const float*     bias [[buffer(3)]],
    constant LlmGemvParams& p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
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
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*     W    [[buffer(0)]],
    device const half*      x    [[buffer(1)]],
    device half*            y    [[buffer(2)]],
    device const float*     bias [[buffer(3)]],
    constant LlmGemvParams& p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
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
    // Odd FFN widths leave subsequent rows unaligned for vector loads.
    if ((p.K & 3u) == 0u) {
        for (uint32_t k = lane * 4u; k + 3u < p.K; k += 128u) {
            float4 xv = float4(*(device const half4*)(x + k));
            a0 += dot(*(device const float4*)(w0 + k), xv);
            a1 += dot(*(device const float4*)(w1 + k), xv);
            a2 += dot(*(device const float4*)(w2 + k), xv);
            a3 += dot(*(device const float4*)(w3 + k), xv);
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            const float xv = float(x[k]);
            a0 = fma(float(w0[k]), xv, a0);
            a1 = fma(float(w1[k]), xv, a1);
            a2 = fma(float(w2[k]), xv, a2);
            a3 = fma(float(w3[k]), xv, a3);
        }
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
    device const ExpertTrapState* trap [[buffer(30)]],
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
    if (trap && trap->tripped != 0u) return;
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
        const bool tiered = (p.flags & 4u) != 0u;
        const uint32_t slot = tiered ? (p.pos & 2047u) : p.pos;
        const bool mirror = tiered && p.pos < 64u;
        const uint64_t cache_off = (uint64_t(kv_h) * p.max_seq + slot) * head_dim;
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
            if (mirror) {
                kc[2048u * head_dim + i0] = kc[i0];
                kc[2048u * head_dim + i1] = kc[i1];
            }
        }
        if (rope_dim < head_dim) {
            for (uint32_t d = rope_dim + lane; d < head_dim; d += 32u) {
                float v = float(kh[d]);
                if (do_qknorm) v = v * inv_rms * k_norm_w[d];
                kc[d] = half(v);
                if (mirror) kc[2048u * head_dim + d] = half(v);
            }
        }
        // Copy V head straight into V_cache
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            vc[d] = vh[d];
            if (mirror) vc[2048u * head_dim + d] = vh[d];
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
    uint lane,
    device const uint32_t* phys_pos,
    device half* q_snap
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
        if (q_snap && active_sg && split_id == 0u) {
            const uint64_t idx = uint64_t(head_id) * HEAD_DIM + d_off + e;
            q_snap[idx] = Q[idx];
        }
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
                uint64_t g_off = kv_base + uint64_t(phys_pos ? phys_pos[t0 + lt] : t0 + lt) * HEAD_DIM + ld;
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
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device float* partial_o [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]], constant LlmAttnParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup half k_smem[16 * 64];
    threadgroup half v_smem[16 * 64];
    llm_flash_decode_f16_impl<64u, 16u>(Q, K_cache, V_cache, partial_o, partial_ml, p, k_smem, v_smem, tg_id, tid, sg_id, lane, nullptr, nullptr);
}

kernel void llm_flash_decode_f16_d128(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device float* partial_o [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]], constant LlmAttnParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup half k_smem[16 * 128];
    threadgroup half v_smem[16 * 128];
    llm_flash_decode_f16_impl<128u, 16u>(Q, K_cache, V_cache, partial_o, partial_ml, p, k_smem, v_smem, tg_id, tid, sg_id, lane, nullptr, nullptr);
}

kernel void llm_flash_decode_f16_d256(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device float* partial_o [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]], constant LlmAttnParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup half k_smem[8 * 256];
    threadgroup half v_smem[8 * 256];
    llm_flash_decode_f16_impl<256u, 8u>(Q, K_cache, V_cache, partial_o, partial_ml, p, k_smem, v_smem, tg_id, tid, sg_id, lane, nullptr, nullptr);
}

kernel void llm_flash_decode_f16_paged_d64(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device float* partial_o [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]], constant LlmAttnParams& p [[buffer(5)]],
    device const uint32_t* phys_pos [[buffer(6)]], device half* q_snap [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup half k_smem[16 * 64];
    threadgroup half v_smem[16 * 64];
    llm_flash_decode_f16_impl<64u, 16u>(Q, K_cache, V_cache, partial_o, partial_ml, p, k_smem, v_smem, tg_id, tid, sg_id, lane, phys_pos, q_snap);
}

kernel void llm_flash_decode_f16_paged_d128(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device float* partial_o [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]], constant LlmAttnParams& p [[buffer(5)]],
    device const uint32_t* phys_pos [[buffer(6)]], device half* q_snap [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup half k_smem[16 * 128];
    threadgroup half v_smem[16 * 128];
    llm_flash_decode_f16_impl<128u, 16u>(Q, K_cache, V_cache, partial_o, partial_ml, p, k_smem, v_smem, tg_id, tid, sg_id, lane, phys_pos, q_snap);
}

kernel void llm_flash_decode_f16_paged_d256(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device float* partial_o [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]], constant LlmAttnParams& p [[buffer(5)]],
    device const uint32_t* phys_pos [[buffer(6)]], device half* q_snap [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup half k_smem[8 * 256];
    threadgroup half v_smem[8 * 256];
    llm_flash_decode_f16_impl<256u, 8u>(Q, K_cache, V_cache, partial_o, partial_ml, p, k_smem, v_smem, tg_id, tid, sg_id, lane, phys_pos, q_snap);
}

kernel void llm_flash_decode_f16_reduce(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*  partial_o  [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device half*         O_out      [[buffer(2)]],
    constant LlmAttnParams& p       [[buffer(3)]],
    uint head_id [[threadgroup_position_in_grid]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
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
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*  logits   [[buffer(0)]],
    device float*       blk_val  [[buffer(1)]],
    device uint32_t*    blk_idx  [[buffer(2)]],
    constant LlmArgmaxParams& p  [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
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
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*    blk_val [[buffer(0)]],
    device const uint32_t* blk_idx [[buffer(1)]],
    device uint32_t*       out_id  [[buffer(2)]],
    constant LlmArgmaxParams& p    [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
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

// ----------------------------------------------------------------------------
// 7. STANDARD GGUF MoE KERNELS (Qwen3-MoE, Qwen2-MoE, Hybrid Dense+MoE)
//    Zero CPU round-trips per layer; 15 raw weight formats supported:
//    0=Q4_K, 1=Q5_K, 2=Q6_K, 3=Q8_0, 4=F16, 5=BF16, 6=F32, 7=Q4_0, 8=Q5_0
//    9=Q4_1, 10=Q5_1, 11=Q2_K, 12=Q3_K, 13=IQ4_NL, 14=IQ4_XS
// ----------------------------------------------------------------------------

// 7A. Single-Threadgroup Router + Softmax + Top-K (+ optional renormalization)
//     Grid: (1, 1, 1), TG: (256, 1, 1), supports n_experts <= 256, top_k <= 16
kernel void llm_moe_route_topk(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*           x           [[buffer(0)]], // [hidden_size]
    device const float*          router_w    [[buffer(1)]], // [n_experts, hidden_size]
    device uint32_t*             out_ids     [[buffer(2)]], // [top_k]
    device float*                out_weights [[buffer(3)]], // [top_k]
    constant LlmMoeRouteParams&  p           [[buffer(4)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float logits_tg[256];
    threadgroup float sg_tmp[8];
    threadgroup float tg_max_l;
    threadgroup float tg_inv_sum;

    // Phase 1: 8 SIMDgroups compute router logits in parallel
    for (uint32_t e = sg_id; e < p.n_experts; e += 8u) {
        device const float* row = router_w + uint64_t(e) * p.hidden_size;
        float acc = 0.0f;
        for (uint32_t k = lane; k < p.hidden_size; k += 32u) {
            acc = fma(row[k], float(x[k]), acc);
        }
        acc = simd_sum(acc);
        if (lane == 0) logits_tg[e] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Numerically stable softmax over [0..n_experts)
    const float v = (tid < p.n_experts) ? logits_tg[tid] : -1e30f;
    float mv = simd_max(v);
    if (lane == 0) sg_tmp[sg_id] = mv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float m = simd_max((lane < 8u) ? sg_tmp[lane] : -1e30f);
        if (lane == 0) tg_max_l = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float max_l = tg_max_l;

    const float ev = (tid < p.n_experts) ? exp(v - max_l) : 0.0f;
    float sv = simd_sum(ev);
    if (lane == 0) sg_tmp[sg_id] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float s = simd_sum((lane < 8u) ? sg_tmp[lane] : 0.0f);
        if (lane == 0) tg_inv_sum = 1.0f / max(s, 1e-30f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sum = tg_inv_sum;
    if (tid < p.n_experts) logits_tg[tid] = ev * inv_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Deterministic Top-K selection (smaller expert id wins ties)
    if (sg_id == 0) {
        float topk_sum = 0.0f;
        for (uint32_t k = 0; k < p.top_k; ++k) {
            float best_v = -1.0f;
            uint32_t best_e = 0xFFFFFFFFu;
            for (uint32_t e = lane; e < p.n_experts; e += 32u) {
                float pv = logits_tg[e];
                if (pv > best_v || (pv == best_v && e < best_e)) {
                    best_v = pv;
                    best_e = e;
                }
            }
            float win_v = simd_max(best_v);
            uint32_t win_e = simd_min((best_v == win_v) ? best_e : 0xFFFFFFFFu);
            if (lane == 0) {
                out_ids[k] = win_e;
                out_weights[k] = win_v;
                logits_tg[win_e] = -2.0f;
                topk_sum += win_v;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0 && p.norm_top_k_prob != 0u && topk_sum > 0.0f) {
            const float inv_k = 1.0f / topk_sum;
            for (uint32_t k = 0; k < p.top_k; ++k) {
                out_weights[k] *= inv_k;
            }
        }
    }
}

// Helper: 2-row SIMD dot product against FP16 x across raw weight formats
inline void moe_dot2_f16x(
    uint32_t fmt, device const uint8_t* W, uint32_t r0, uint32_t r1, uint32_t K,
    device const half* x, uint32_t lane, thread float& a0, thread float& a1
) {
    a0 = 0.0f;
    a1 = 0.0f;
    if (fmt == 0u) { // Q4_K
        const uint32_t n_blocks = K >> 8;
        const uint32_t pair = lane >> 3;
        const uint32_t l4 = (lane & 7u) << 2;
        device const block_q4_K_raw* base = (device const block_q4_K_raw*)W;
        device const block_q4_K_raw* w0 = base + uint64_t(r0) * n_blocks;
        device const block_q4_K_raw* w1 = base + uint64_t(r1) * n_blocks;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const uint32_t xb = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = float4(*(device const half4*)(x + xb));
            const float4 x_hi = float4(*(device const half4*)(x + xb + 32u));
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            a0 += dot_q4k_blk(w0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a1 += dot_q4k_blk(w1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        }
    } else if (fmt == 1u) { // Q5_K
        const uint32_t n_blocks = K >> 8;
        const uint32_t pair = lane >> 3;
        const uint32_t l4 = (lane & 7u) << 2;
        device const block_q5_K_raw* base = (device const block_q5_K_raw*)W;
        device const block_q5_K_raw* w0 = base + uint64_t(r0) * n_blocks;
        device const block_q5_K_raw* w1 = base + uint64_t(r1) * n_blocks;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const uint32_t xb = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = float4(*(device const half4*)(x + xb));
            const float4 x_hi = float4(*(device const half4*)(x + xb + 32u));
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            a0 += dot_q5k_blk(w0 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            a1 += dot_q5k_blk(w1 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        }
    } else if (fmt == 2u) { // Q6_K
        const uint32_t n_blocks = K >> 8;
        const uint32_t is = lane >> 4;
        device const block_q6_K_raw* base = (device const block_q6_K_raw*)W;
        device const block_q6_K_raw* w0 = base + uint64_t(r0) * n_blocks;
        device const block_q6_K_raw* w1 = base + uint64_t(r1) * n_blocks;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const uint32_t xb = (bi << 8) + lane;
            const float x0 = float(x[xb + 0u]),   x1 = float(x[xb + 32u]);
            const float x2 = float(x[xb + 64u]),  x3 = float(x[xb + 96u]);
            const float x4 = float(x[xb + 128u]), x5 = float(x[xb + 160u]);
            const float x6 = float(x[xb + 192u]), x7 = float(x[xb + 224u]);
            a0 += dot_q6k_blk(w0 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a1 += dot_q6k_blk(w1 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        }
    } else if (fmt == 3u) { // Q8_0
        const uint32_t n_blocks = K >> 5;
        device const block_q8_0_raw* base = (device const block_q8_0_raw*)W;
        device const block_q8_0_raw* w0 = base + uint64_t(r0) * n_blocks;
        device const block_q8_0_raw* w1 = base + uint64_t(r1) * n_blocks;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const float xv = float(x[(bi << 5) + lane]);
            a0 = fma(float(w0[bi].d) * float(w0[bi].qs[lane]), xv, a0);
            a1 = fma(float(w1[bi].d) * float(w1[bi].qs[lane]), xv, a1);
        }
    } else if (fmt == 4u) { // F16
        device const half* base = (device const half*)W;
        device const half* w0 = base + uint64_t(r0) * K;
        device const half* w1 = base + uint64_t(r1) * K;
        for (uint32_t k = lane; k < K; k += 32u) {
            const float xv = float(x[k]);
            a0 = fma(float(w0[k]), xv, a0);
            a1 = fma(float(w1[k]), xv, a1);
        }
    } else if (fmt == 5u) { // BF16
        device const uint16_t* base = (device const uint16_t*)W;
        device const uint16_t* w0 = base + uint64_t(r0) * K;
        device const uint16_t* w1 = base + uint64_t(r1) * K;
        for (uint32_t k = lane; k < K; k += 32u) {
            const float xv = float(x[k]);
            a0 = fma(bf16_to_f32(w0[k]), xv, a0);
            a1 = fma(bf16_to_f32(w1[k]), xv, a1);
        }
    } else if (fmt == 7u) { // Q4_0
        const uint32_t n_blocks = K >> 5;
        device const block_q4_0_raw* base = (device const block_q4_0_raw*)W;
        device const block_q4_0_raw* w0 = base + uint64_t(r0) * n_blocks;
        device const block_q4_0_raw* w1 = base + uint64_t(r1) * n_blocks;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const float xv = float(x[(bi << 5) + lane]);
            a0 = fma(dequant_q4_0_lane(w0 + bi, lane), xv, a0);
            a1 = fma(dequant_q4_0_lane(w1 + bi, lane), xv, a1);
        }
    } else if (fmt == 8u) { // Q5_0
        const uint32_t n_blocks = K >> 5;
        device const block_q5_0_raw* base = (device const block_q5_0_raw*)W;
        device const block_q5_0_raw* w0 = base + uint64_t(r0) * n_blocks;
        device const block_q5_0_raw* w1 = base + uint64_t(r1) * n_blocks;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const float xv = float(x[(bi << 5) + lane]);
            a0 = fma(dequant_q5_0_lane(w0 + bi, lane), xv, a0);
            a1 = fma(dequant_q5_0_lane(w1 + bi, lane), xv, a1);
        }
    } else if (fmt == 9u) {
        a0 = quant_dot<block_q4_1_raw, 32>(W, r0, K, x, lane);
        a1 = quant_dot<block_q4_1_raw, 32>(W, r1, K, x, lane);
    } else if (fmt == 10u) {
        a0 = quant_dot<block_q5_1_raw, 32>(W, r0, K, x, lane);
        a1 = quant_dot<block_q5_1_raw, 32>(W, r1, K, x, lane);
    } else if (fmt == 11u) {
        a0 = quant_dot<block_q2_K_raw, 256>(W, r0, K, x, lane);
        a1 = quant_dot<block_q2_K_raw, 256>(W, r1, K, x, lane);
    } else if (fmt == 12u) {
        a0 = quant_dot<block_q3_K_raw, 256>(W, r0, K, x, lane);
        a1 = quant_dot<block_q3_K_raw, 256>(W, r1, K, x, lane);
    } else if (fmt == 13u) {
        a0 = quant_dot<block_iq4_nl_raw, 32>(W, r0, K, x, lane);
        a1 = quant_dot<block_iq4_nl_raw, 32>(W, r1, K, x, lane);
    } else if (fmt == 14u) {
        a0 = quant_dot<block_iq4_xs_raw, 256>(W, r0, K, x, lane);
        a1 = quant_dot<block_iq4_xs_raw, 256>(W, r1, K, x, lane);
    } else if (fmt == 6u) { // F32
        device const float* base = (device const float*)W;
        device const float* w0 = base + uint64_t(r0) * K;
        device const float* w1 = base + uint64_t(r1) * K;
        for (uint32_t k = lane; k < K; k += 32u) {
            const float xv = float(x[k]);
            a0 = fma(w0[k], xv, a0);
            a1 = fma(w1[k], xv, a1);
        }
    }
}

// 7B. Fused MoE Gate + Up + SwiGLU for all selected Top-K experts
//     Grid: ((expert_inter + 3) / 4, top_k, 1), TG: (64, 1, 1) (2 SGs -> 4 rows/TG)
//     Writes FP32 activations into out[k * expert_inter + row]
kernel void llm_moe_gate_up_swiglu(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint8_t*       W_gate   [[buffer(0)]],
    device const uint8_t*       W_up     [[buffer(1)]],
    device const half*          x        [[buffer(2)]],
    device const uint32_t*      topk_ids [[buffer(3)]],
    device float*               out      [[buffer(4)]], // [top_k, expert_inter]
    constant LlmMoeGateUpParams& p       [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t k_idx = tg_id.y;
    const uint32_t row_base = (tg_id.x * 2u + sg_id) * 2u;
    if (k_idx >= p.top_k || row_base >= p.N) return;

    const uint32_t eid = topk_ids[k_idx];
    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);

    device const uint8_t* wg_e = W_gate + uint64_t(eid) * p.gate_expert_stride;
    device const uint8_t* wu_e = W_up + uint64_t(eid) * p.up_expert_stride;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    if (p.gate_fmt == p.up_fmt && p.gate_fmt == 0u) {
        // Fast single-pass Q4_K reading x once for both gate & up
        const uint32_t n_blocks = p.K >> 8;
        const uint32_t pair = lane >> 3;
        const uint32_t l4 = (lane & 7u) << 2;
        device const block_q4_K_raw* wg0 = (device const block_q4_K_raw*)wg_e + uint64_t(r0) * n_blocks;
        device const block_q4_K_raw* wg1 = (device const block_q4_K_raw*)wg_e + uint64_t(r1) * n_blocks;
        device const block_q4_K_raw* wu0 = (device const block_q4_K_raw*)wu_e + uint64_t(r0) * n_blocks;
        device const block_q4_K_raw* wu1 = (device const block_q4_K_raw*)wu_e + uint64_t(r1) * n_blocks;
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
    } else if (p.gate_fmt == p.up_fmt && p.gate_fmt == 3u) {
        // Fast single-pass Q8_0 reading x once for both gate & up
        const uint32_t n_blocks = p.K >> 5;
        device const block_q8_0_raw* wg0 = (device const block_q8_0_raw*)wg_e + uint64_t(r0) * n_blocks;
        device const block_q8_0_raw* wg1 = (device const block_q8_0_raw*)wg_e + uint64_t(r1) * n_blocks;
        device const block_q8_0_raw* wu0 = (device const block_q8_0_raw*)wu_e + uint64_t(r0) * n_blocks;
        device const block_q8_0_raw* wu1 = (device const block_q8_0_raw*)wu_e + uint64_t(r1) * n_blocks;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const float xv = float(x[(bi << 5) + lane]);
            ga0 = fma(float(wg0[bi].d) * float(wg0[bi].qs[lane]), xv, ga0);
            ga1 = fma(float(wg1[bi].d) * float(wg1[bi].qs[lane]), xv, ga1);
            ua0 = fma(float(wu0[bi].d) * float(wu0[bi].qs[lane]), xv, ua0);
            ua1 = fma(float(wu1[bi].d) * float(wu1[bi].qs[lane]), xv, ua1);
        }
    } else {
        moe_dot2_f16x(p.gate_fmt, wg_e, r0, r1, p.K, x, lane, ga0, ga1);
        moe_dot2_f16x(p.up_fmt, wu_e, r0, r1, p.K, x, lane, ua0, ua1);
    }

    ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
    ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);
    if (lane == 0) {
        device float* dst = out + uint64_t(k_idx) * p.N;
        dst[r0] = (ga0 / (1.0f + exp(-ga0))) * ua0;
        if (row_base + 1u < p.N) {
            dst[r1] = (ga1 / (1.0f + exp(-ga1))) * ua1;
        }
    }
}

// Helper: 4-row SIMD dot product against FP32 x across raw weight formats
inline void moe_dot4_f32x(
    uint32_t fmt, device const uint8_t* W,
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3, uint32_t K,
    device const float* x, uint32_t lane,
    thread float& a0, thread float& a1, thread float& a2, thread float& a3
) {
    a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
    if (fmt == 0u) { // Q4_K
        const uint32_t n_blocks = K >> 8;
        const uint32_t pair = lane >> 3;
        const uint32_t l4 = (lane & 7u) << 2;
        device const block_q4_K_raw* base = (device const block_q4_K_raw*)W;
        device const block_q4_K_raw* w0 = base + uint64_t(r0) * n_blocks;
        device const block_q4_K_raw* w1 = base + uint64_t(r1) * n_blocks;
        device const block_q4_K_raw* w2 = base + uint64_t(r2) * n_blocks;
        device const block_q4_K_raw* w3 = base + uint64_t(r3) * n_blocks;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const uint32_t xb = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = *(device const float4*)(x + xb);
            const float4 x_hi = *(device const float4*)(x + xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            a0 += dot_q4k_blk(w0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a1 += dot_q4k_blk(w1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a2 += dot_q4k_blk(w2 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a3 += dot_q4k_blk(w3 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        }
    } else if (fmt == 1u) { // Q5_K
        const uint32_t n_blocks = K >> 8;
        const uint32_t pair = lane >> 3;
        const uint32_t l4 = (lane & 7u) << 2;
        device const block_q5_K_raw* base = (device const block_q5_K_raw*)W;
        device const block_q5_K_raw* w0 = base + uint64_t(r0) * n_blocks;
        device const block_q5_K_raw* w1 = base + uint64_t(r1) * n_blocks;
        device const block_q5_K_raw* w2 = base + uint64_t(r2) * n_blocks;
        device const block_q5_K_raw* w3 = base + uint64_t(r3) * n_blocks;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const uint32_t xb = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = *(device const float4*)(x + xb);
            const float4 x_hi = *(device const float4*)(x + xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            a0 += dot_q5k_blk(w0 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            a1 += dot_q5k_blk(w1 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            a2 += dot_q5k_blk(w2 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            a3 += dot_q5k_blk(w3 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        }
    } else if (fmt == 2u) { // Q6_K
        const uint32_t n_blocks = K >> 8;
        const uint32_t is = lane >> 4;
        device const block_q6_K_raw* base = (device const block_q6_K_raw*)W;
        device const block_q6_K_raw* w0 = base + uint64_t(r0) * n_blocks;
        device const block_q6_K_raw* w1 = base + uint64_t(r1) * n_blocks;
        device const block_q6_K_raw* w2 = base + uint64_t(r2) * n_blocks;
        device const block_q6_K_raw* w3 = base + uint64_t(r3) * n_blocks;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const uint32_t xb = (bi << 8) + lane;
            const float x0 = x[xb + 0u],   x1 = x[xb + 32u];
            const float x2 = x[xb + 64u],  x3 = x[xb + 96u];
            const float x4 = x[xb + 128u], x5 = x[xb + 160u];
            const float x6 = x[xb + 192u], x7 = x[xb + 224u];
            a0 += dot_q6k_blk(w0 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a1 += dot_q6k_blk(w1 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a2 += dot_q6k_blk(w2 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a3 += dot_q6k_blk(w3 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        }
    } else if (fmt == 3u) { // Q8_0
        const uint32_t n_blocks = K >> 5;
        device const block_q8_0_raw* base = (device const block_q8_0_raw*)W;
        device const block_q8_0_raw* w0 = base + uint64_t(r0) * n_blocks;
        device const block_q8_0_raw* w1 = base + uint64_t(r1) * n_blocks;
        device const block_q8_0_raw* w2 = base + uint64_t(r2) * n_blocks;
        device const block_q8_0_raw* w3 = base + uint64_t(r3) * n_blocks;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const float xv = x[(bi << 5) + lane];
            a0 = fma(float(w0[bi].d) * float(w0[bi].qs[lane]), xv, a0);
            a1 = fma(float(w1[bi].d) * float(w1[bi].qs[lane]), xv, a1);
            a2 = fma(float(w2[bi].d) * float(w2[bi].qs[lane]), xv, a2);
            a3 = fma(float(w3[bi].d) * float(w3[bi].qs[lane]), xv, a3);
        }
    } else if (fmt == 4u) { // F16
        device const half* base = (device const half*)W;
        device const half* w0 = base + uint64_t(r0) * K;
        device const half* w1 = base + uint64_t(r1) * K;
        device const half* w2 = base + uint64_t(r2) * K;
        device const half* w3 = base + uint64_t(r3) * K;
        for (uint32_t k = lane; k < K; k += 32u) {
            const float xv = x[k];
            a0 = fma(float(w0[k]), xv, a0);
            a1 = fma(float(w1[k]), xv, a1);
            a2 = fma(float(w2[k]), xv, a2);
            a3 = fma(float(w3[k]), xv, a3);
        }
    } else if (fmt == 5u) { // BF16
        device const uint16_t* base = (device const uint16_t*)W;
        device const uint16_t* w0 = base + uint64_t(r0) * K;
        device const uint16_t* w1 = base + uint64_t(r1) * K;
        device const uint16_t* w2 = base + uint64_t(r2) * K;
        device const uint16_t* w3 = base + uint64_t(r3) * K;
        for (uint32_t k = lane; k < K; k += 32u) {
            const float xv = x[k];
            a0 = fma(bf16_to_f32(w0[k]), xv, a0);
            a1 = fma(bf16_to_f32(w1[k]), xv, a1);
            a2 = fma(bf16_to_f32(w2[k]), xv, a2);
            a3 = fma(bf16_to_f32(w3[k]), xv, a3);
        }
    } else if (fmt == 7u) { // Q4_0
        const uint32_t n_blocks = K >> 5;
        device const block_q4_0_raw* base = (device const block_q4_0_raw*)W;
        device const block_q4_0_raw* w0 = base + uint64_t(r0) * n_blocks;
        device const block_q4_0_raw* w1 = base + uint64_t(r1) * n_blocks;
        device const block_q4_0_raw* w2 = base + uint64_t(r2) * n_blocks;
        device const block_q4_0_raw* w3 = base + uint64_t(r3) * n_blocks;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const float xv = x[(bi << 5) + lane];
            a0 = fma(dequant_q4_0_lane(w0 + bi, lane), xv, a0);
            a1 = fma(dequant_q4_0_lane(w1 + bi, lane), xv, a1);
            a2 = fma(dequant_q4_0_lane(w2 + bi, lane), xv, a2);
            a3 = fma(dequant_q4_0_lane(w3 + bi, lane), xv, a3);
        }
    } else if (fmt == 8u) { // Q5_0
        const uint32_t n_blocks = K >> 5;
        device const block_q5_0_raw* base = (device const block_q5_0_raw*)W;
        device const block_q5_0_raw* w0 = base + uint64_t(r0) * n_blocks;
        device const block_q5_0_raw* w1 = base + uint64_t(r1) * n_blocks;
        device const block_q5_0_raw* w2 = base + uint64_t(r2) * n_blocks;
        device const block_q5_0_raw* w3 = base + uint64_t(r3) * n_blocks;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const float xv = x[(bi << 5) + lane];
            a0 = fma(dequant_q5_0_lane(w0 + bi, lane), xv, a0);
            a1 = fma(dequant_q5_0_lane(w1 + bi, lane), xv, a1);
            a2 = fma(dequant_q5_0_lane(w2 + bi, lane), xv, a2);
            a3 = fma(dequant_q5_0_lane(w3 + bi, lane), xv, a3);
        }
    } else if (fmt == 9u) {
        a0 = quant_dot<block_q4_1_raw, 32>(W, r0, K, x, lane);
        a1 = quant_dot<block_q4_1_raw, 32>(W, r1, K, x, lane);
        a2 = quant_dot<block_q4_1_raw, 32>(W, r2, K, x, lane);
        a3 = quant_dot<block_q4_1_raw, 32>(W, r3, K, x, lane);
    } else if (fmt == 10u) {
        a0 = quant_dot<block_q5_1_raw, 32>(W, r0, K, x, lane);
        a1 = quant_dot<block_q5_1_raw, 32>(W, r1, K, x, lane);
        a2 = quant_dot<block_q5_1_raw, 32>(W, r2, K, x, lane);
        a3 = quant_dot<block_q5_1_raw, 32>(W, r3, K, x, lane);
    } else if (fmt == 11u) {
        a0 = quant_dot<block_q2_K_raw, 256>(W, r0, K, x, lane);
        a1 = quant_dot<block_q2_K_raw, 256>(W, r1, K, x, lane);
        a2 = quant_dot<block_q2_K_raw, 256>(W, r2, K, x, lane);
        a3 = quant_dot<block_q2_K_raw, 256>(W, r3, K, x, lane);
    } else if (fmt == 12u) {
        a0 = quant_dot<block_q3_K_raw, 256>(W, r0, K, x, lane);
        a1 = quant_dot<block_q3_K_raw, 256>(W, r1, K, x, lane);
        a2 = quant_dot<block_q3_K_raw, 256>(W, r2, K, x, lane);
        a3 = quant_dot<block_q3_K_raw, 256>(W, r3, K, x, lane);
    } else if (fmt == 13u) {
        a0 = quant_dot<block_iq4_nl_raw, 32>(W, r0, K, x, lane);
        a1 = quant_dot<block_iq4_nl_raw, 32>(W, r1, K, x, lane);
        a2 = quant_dot<block_iq4_nl_raw, 32>(W, r2, K, x, lane);
        a3 = quant_dot<block_iq4_nl_raw, 32>(W, r3, K, x, lane);
    } else if (fmt == 14u) {
        a0 = quant_dot<block_iq4_xs_raw, 256>(W, r0, K, x, lane);
        a1 = quant_dot<block_iq4_xs_raw, 256>(W, r1, K, x, lane);
        a2 = quant_dot<block_iq4_xs_raw, 256>(W, r2, K, x, lane);
        a3 = quant_dot<block_iq4_xs_raw, 256>(W, r3, K, x, lane);
    } else if (fmt == 6u) { // F32
        device const float* base = (device const float*)W;
        device const float* w0 = base + uint64_t(r0) * K;
        device const float* w1 = base + uint64_t(r1) * K;
        device const float* w2 = base + uint64_t(r2) * K;
        device const float* w3 = base + uint64_t(r3) * K;
        for (uint32_t k = lane; k < K; k += 32u) {
            const float xv = x[k];
            a0 = fma(w0[k], xv, a0);
            a1 = fma(w1[k], xv, a1);
            a2 = fma(w2[k], xv, a2);
            a3 = fma(w3[k], xv, a3);
        }
    }
}

// 7C. Weighted MoE Down Projection + Direct Residual Add into b_hidden
//     Grid: ((hidden_size + 7) / 8, 1, 1), TG: (64, 1, 1) (2 SGs -> 8 rows/TG)
kernel void llm_moe_down_accum(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint8_t*      W_down       [[buffer(0)]],
    device const float*        act          [[buffer(1)]], // [top_k, expert_inter]
    device const uint32_t*     topk_ids     [[buffer(2)]], // [top_k]
    device const float*        topk_weights [[buffer(3)]], // [top_k]
    device half*               hidden       [[buffer(4)]], // [hidden_size] (residual in/out)
    constant LlmMoeDownParams& p            [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint32_t k = 0; k < p.top_k; ++k) {
        const uint32_t eid = topk_ids[k];
        const float wt = topk_weights[k];
        device const uint8_t* we = W_down + uint64_t(eid) * p.down_expert_stride;
        device const float* xk = act + uint64_t(k) * p.K;

        float a0, a1, a2, a3;
        moe_dot4_f32x(p.down_fmt, we, r0, r1, r2, r3, p.K, xk, lane, a0, a1, a2, a3);
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        a2 = simd_sum(a2);
        a3 = simd_sum(a3);
        sum0 = fma(wt, a0, sum0);
        sum1 = fma(wt, a1, sum1);
        sum2 = fma(wt, a2, sum2);
        sum3 = fma(wt, a3, sum3);
    }

    if (lane == 0) {
        hidden[r0] = half(float(hidden[r0]) + sum0);
        if (row_base + 1u < p.N) hidden[r1] = half(float(hidden[r1]) + sum1);
        if (row_base + 2u < p.N) hidden[r2] = half(float(hidden[r2]) + sum2);
        if (row_base + 3u < p.N) hidden[r3] = half(float(hidden[r3]) + sum3);
    }
}

// 7D. Optional Shared Expert Sigmoid Gate + Residual Add (qwen2moe)
//     Grid: (1, 1, 1), TG: (256, 1, 1)
//     Computes gate = sigmoid(dot(x_norm, gate_w)), hidden[i] += gate * sh_out[i]
kernel void llm_sigmoid_gate_add(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*  x_norm [[buffer(0)]],
    device const float* gate_w [[buffer(1)]],
    device const half*  sh_out [[buffer(2)]],
    device half*        hidden [[buffer(3)]],
    constant uint32_t&  dim    [[buffer(4)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float sg_sum[8];
    float local_dot = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        local_dot = fma(float(x_norm[i]), gate_w[i], local_dot);
    }
    local_dot = simd_sum(local_dot);
    if (lane == 0) sg_sum[sg_id] = local_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lane < 8u) ? sg_sum[lane] : 0.0f);
        if (lane == 0) sg_sum[0] = 1.0f / (1.0f + exp(-tot));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate_scale = sg_sum[0];
    for (uint32_t i = tid; i < dim; i += 256u) {
        hidden[i] = half(float(hidden[i]) + gate_scale * float(sh_out[i]));
    }
}


// ============================================================================
// 8. BATCHED MMA32 PREFILL & DYNAMIC FLASH-MoE TRAP-AND-RESUME KERNELS
//    Supports B = 1..128 tokens per chunk with 32x32 simdgroup_float8x8 MMA!
// ============================================================================

// 8A. Batched Embedding Lookup (all 15 formats)
//     Grid: ((dim + 127) / 128, B, 1), TG: (128, 1, 1)
kernel void llm_embed_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint8_t*       W      [[buffer(0)]],
    device half*                y      [[buffer(1)]], // [B, dim]
    device const uint32_t*      toks   [[buffer(2)]], // [B]
    constant LlmEmbedMbParams&  p      [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t d = gid.x;
    const uint32_t b = gid.y;
    if (d >= p.dim || b >= p.B) return;

    const uint32_t token_id = toks[b];
    float val = 0.0f;
    if (p.fmt == 0u) { // Q4_K
        const uint32_t n_blocks = p.dim >> 8;
        const uint32_t bi = d >> 8;
        const uint32_t pos = d & 255u;
        const uint32_t pair = pos >> 6;
        const uint32_t in_pair = pos & 63u;
        const uint32_t is_hi = in_pair >> 5;
        const uint32_t l = in_pair & 31u;
        device const block_q4_K_raw* blk = (device const block_q4_K_raw*)W + uint64_t(token_id) * n_blocks + bi;
        float sc, m;
        get_scale_min_k4(pair * 2u + is_hi, blk->scales, sc, m);
        uint8_t q = blk->qs[pair * 32u + l];
        float qv = float(is_hi ? (q >> 4) : (q & 0xFu));
        val = float(blk->d) * sc * qv - float(blk->dmin) * m;
    } else if (p.fmt == 1u) { // Q5_K
        const uint32_t n_blocks = p.dim >> 8;
        const uint32_t bi = d >> 8;
        const uint32_t pos = d & 255u;
        const uint32_t pair = pos >> 6;
        const uint32_t in_pair = pos & 63u;
        const uint32_t is_hi = in_pair >> 5;
        const uint32_t l = in_pair & 31u;
        device const block_q5_K_raw* blk = (device const block_q5_K_raw*)W + uint64_t(token_id) * n_blocks + bi;
        float sc, m;
        get_scale_min_k4(pair * 2u + is_hi, blk->scales, sc, m);
        uint8_t q = blk->qs[pair * 32u + l];
        uint32_t ql = is_hi ? (q >> 4) : (q & 0xFu);
        uint32_t qh = ((blk->qh[l] >> (pair * 2u + is_hi)) & 1u) << 4;
        val = float(blk->d) * sc * float(ql | qh) - float(blk->dmin) * m;
    } else if (p.fmt == 2u) { // Q6_K
        const uint32_t n_blocks = p.dim >> 8;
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
        int q = 0; float s = 0.0f;
        if (quad == 0u)      { q = int((ql[l] & 0xFu)      | (((qh[l] >> 0) & 3u) << 4)) - 32; s = float(sc[is + 0u]); }
        else if (quad == 1u) { q = int((ql[l + 32u] & 0xFu)| (((qh[l] >> 2) & 3u) << 4)) - 32; s = float(sc[is + 2u]); }
        else if (quad == 2u) { q = int((ql[l] >> 4)        | (((qh[l] >> 4) & 3u) << 4)) - 32; s = float(sc[is + 4u]); }
        else                 { q = int((ql[l + 32u] >> 4)  | (((qh[l] >> 6) & 3u) << 4)) - 32; s = float(sc[is + 6u]); }
        val = float(blk->d) * s * float(q);
    } else if (p.fmt == 3u) { // Q8_0
        const uint32_t n_blocks = p.dim >> 5;
        device const block_q8_0_raw* blk = (device const block_q8_0_raw*)W + uint64_t(token_id) * n_blocks + (d >> 5);
        val = float(blk->d) * float(blk->qs[d & 31u]);
    } else if (p.fmt == 4u) { // F16
        val = float(((device const half*)W)[uint64_t(token_id) * p.dim + d]);
    } else if (p.fmt == 5u) { // BF16
        val = bf16_to_f32(((device const uint16_t*)W)[uint64_t(token_id) * p.dim + d]);
    } else if (p.fmt == 7u) { // Q4_0
        const uint32_t n_blocks = p.dim >> 5;
        device const block_q4_0_raw* blk = (device const block_q4_0_raw*)W + uint64_t(token_id) * n_blocks + (d >> 5);
        val = dequant_q4_0_lane(blk, d & 31u);
    } else if (p.fmt == 8u) { // Q5_0
        const uint32_t n_blocks = p.dim >> 5;
        device const block_q5_0_raw* blk = (device const block_q5_0_raw*)W + uint64_t(token_id) * n_blocks + (d >> 5);
        val = dequant_q5_0_lane(blk, d & 31u);
    } else if (p.fmt == 9u) {
        val = quant_value<block_q4_1_raw, 32>((device const block_q4_1_raw*)W, uint64_t(token_id) * p.dim + d);
    } else if (p.fmt == 10u) {
        val = quant_value<block_q5_1_raw, 32>((device const block_q5_1_raw*)W, uint64_t(token_id) * p.dim + d);
    } else if (p.fmt == 11u) {
        val = quant_value<block_q2_K_raw, 256>((device const block_q2_K_raw*)W, uint64_t(token_id) * p.dim + d);
    } else if (p.fmt == 12u) {
        val = quant_value<block_q3_K_raw, 256>((device const block_q3_K_raw*)W, uint64_t(token_id) * p.dim + d);
    } else if (p.fmt == 13u) {
        val = quant_value<block_iq4_nl_raw, 32>((device const block_iq4_nl_raw*)W, uint64_t(token_id) * p.dim + d);
    } else if (p.fmt == 14u) {
        val = quant_value<block_iq4_xs_raw, 256>((device const block_iq4_xs_raw*)W, uint64_t(token_id) * p.dim + d);
    } else if (p.fmt == 6u) { // F32
        val = ((device const float*)W)[uint64_t(token_id) * p.dim + d];
    }
    y[uint64_t(b) * p.dim + d] = half(val);
}

// 8B. Batched RMSNorm (Grid: (B, 1, 1), TG: (256, 1, 1))
kernel void llm_rmsnorm_f32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*        x     [[buffer(0)]], // [B, dim]
    device const float*       gamma [[buffer(1)]], // [dim]
    device half*              y     [[buffer(2)]], // [B, dim]
    constant LlmNormParams&   p     [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float sg_sum[8];
    const uint64_t off = uint64_t(tg_id) * p.dim;
    device const half* xr = x + off;
    device half*       yr = y + off;

    float local_ss = 0.0f;
    for (uint32_t i = tid; i < p.dim; i += 256u) {
        float v = float(xr[i]);
        local_ss = fma(v, v, local_ss);
    }
    local_ss = simd_sum(local_ss);
    if (lane == 0u) sg_sum[sg_id] = local_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float total = simd_sum((lane < 8u) ? sg_sum[lane] : 0.0f);
        if (lane == 0u) sg_sum[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sum[0];
    for (uint32_t i = tid; i < p.dim; i += 256u) {
        yr[i] = half(float(xr[i]) * inv_rms * gamma[i]);
    }
}

// 8C. Shared Epilogue for 32x32 MMA32 GEMM (FP16 output + optional bias + optional residual)
inline void llm_mma32_store_epilogue(
    threadgroup float* w_smem,
    device half* y_tile,
    device const float* bias,
    uint32_t row_base, uint32_t N, uint32_t B, uint32_t flags, uint32_t tid
) {
    constexpr uint32_t WS = 36u;
    const bool add_res  = (flags & 1u) != 0u;
    const bool has_bias = (flags & 2u) != 0u;
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B && n < N) {
            float v = w_smem[lr * WS + lb];
            if (has_bias) v += bias[n];
            const uint64_t yo = uint64_t(lb) * N + n;
            y_tile[yo] = add_res ? half(float(y_tile[yo]) + v) : half(v);
        }
    }
}

// 8C-1. 32x32 MMA32 Swizzled Q4_32 GEMM
kernel void llm_gemm_q4_32_mma32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint32_t* qs   [[buffer(0)]],
    device const half2*    pr   [[buffer(1)]],
    device const half*     x    [[buffer(2)]], // [B, K]
    device half*           y    [[buffer(3)]], // [B, N]
    device const float*    bias [[buffer(4)]],
    constant LlmGemmParams& p   [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B = min(32u, p.B - b_base);
    const uint32_t k_words  = p.K >> 3;
    const uint32_t k_groups = p.K >> 5;
    device const half* x_tile = x + uint64_t(b_base) * p.K;
    device half*       y_tile = y + uint64_t(b_base) * p.N;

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
    const uint32_t u_sub = tid & 3u;
    const uint32_t u_col = u_sub << 3;
    const uint32_t global_r = min(row_base + u_row, p.N - 1u);
    const bool row_valid = (row_base + u_row) < p.N;
    device const uint32_t* q_row = qs + uint64_t(global_r) * k_words;
    device const half2*    p_row = pr + uint64_t(global_r) * k_groups;
    threadgroup float*     w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t g = 0u; g < k_groups; ++g) {
        const uint32_t k0 = g << 5;
        if (row_valid) {
            const uint32_t w = q_row[(g << 2) + u_sub];
            const half2    s = p_row[g];
            const float fs = float(s.x), fb = float(s.y);
            *(threadgroup float4*)(w_dst + 0u) = fma(float4(float(w & 0xFu), float((w >> 4) & 0xFu),
                                                            float((w >> 8) & 0xFu), float((w >> 12) & 0xFu)), fs, fb);
            *(threadgroup float4*)(w_dst + 4u) = fma(float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                                                            float((w >> 24) & 0xFu), float((w >> 28) & 0xFu)), fs, fb);
        } else {
            *(threadgroup float4*)(w_dst + 0u) = float4(0.0f);
            *(threadgroup float4*)(w_dst + 4u) = float4(0.0f);
        }
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B) ? float(x_tile[uint64_t(lb) * p.K + k0 + lk]) : 0.0f;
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
    llm_mma32_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

// 8C-2. 32x32 MMA32 Raw Q4_K GEMM
kernel void llm_gemm_q4_k_mma32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q4_K_raw* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemmParams&      p    [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t k_groups = p.K >> 5;
    device const half* x_tile = x + uint64_t(b_base) * p.K;
    device half*       y_tile = y + uint64_t(b_base) * p.N;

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
    device const block_q4_K_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup float* w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t g = 0u; g < k_groups; ++g) {
        const uint32_t k0 = g << 5;
        if (row_valid) {
            const uint32_t bi = g >> 3;
            const uint32_t sub = g & 7u;
            const uint32_t pair = sub >> 1;
            const uint32_t is_hi = sub & 1u;
            device const block_q4_K_raw* blk = w_row + bi;
            float sc, m;
            get_scale_min_k4(sub, blk->scales, sc, m);
            const float fs = float(blk->d) * sc;
            const float fb = -(float(blk->dmin) * m);
            device const uint8_t* qp = blk->qs + pair * 32u + u_col;
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint8_t b = qp[j];
                w_dst[j] = fma(fs, float(is_hi ? (b >> 4) : (b & 0xFu)), fb);
            }
        } else {
            *(threadgroup float4*)(w_dst + 0u) = float4(0.0f);
            *(threadgroup float4*)(w_dst + 4u) = float4(0.0f);
        }
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B) ? float(x_tile[uint64_t(lb) * p.K + k0 + lk]) : 0.0f;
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
    llm_mma32_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

// 8C-3. 32x32 MMA32 Raw Q5_K GEMM
kernel void llm_gemm_q5_k_mma32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q5_K_raw* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemmParams&      p    [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t k_groups = p.K >> 5;
    device const half* x_tile = x + uint64_t(b_base) * p.K;
    device half*       y_tile = y + uint64_t(b_base) * p.N;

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
    device const block_q5_K_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup float* w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t g = 0u; g < k_groups; ++g) {
        const uint32_t k0 = g << 5;
        if (row_valid) {
            const uint32_t bi = g >> 3;
            const uint32_t sub = g & 7u;
            const uint32_t pair = sub >> 1;
            const uint32_t is_hi = sub & 1u;
            device const block_q5_K_raw* blk = w_row + bi;
            float sc, m;
            get_scale_min_k4(sub, blk->scales, sc, m);
            const float fs = float(blk->d) * sc;
            const float fb = -(float(blk->dmin) * m);
            device const uint8_t* qp = blk->qs + pair * 32u + u_col;
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint8_t b = qp[j];
                uint32_t ql = is_hi ? (b >> 4) : (b & 0xFu);
                uint32_t qh = ((blk->qh[u_col + j] >> sub) & 1u) << 4;
                w_dst[j] = fma(fs, float(ql | qh), fb);
            }
        } else {
            *(threadgroup float4*)(w_dst + 0u) = float4(0.0f);
            *(threadgroup float4*)(w_dst + 4u) = float4(0.0f);
        }
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B) ? float(x_tile[uint64_t(lb) * p.K + k0 + lk]) : 0.0f;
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
    llm_mma32_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

// 8C-4. 32x32 MMA32 Raw Q6_K GEMM
kernel void llm_gemm_q6_k_mma32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q6_K_raw* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemmParams&      p    [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t k_groups = p.K >> 5;
    device const half* x_tile = x + uint64_t(b_base) * p.K;
    device half*       y_tile = y + uint64_t(b_base) * p.N;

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
    device const block_q6_K_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup float* w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t g = 0u; g < k_groups; ++g) {
        const uint32_t k0 = g << 5;
        if (row_valid) {
            const uint32_t bi = g >> 3;
            const uint32_t sub = g & 7u;
            const uint32_t h = sub >> 2;
            const uint32_t quad = sub & 3u;
            device const block_q6_K_raw* blk = w_row + bi;
            const float dv = float(blk->d);
            device const uint8_t* ql = blk->ql + h * 64u;
            device const uint8_t* qh = blk->qh + h * 32u;
            device const int8_t*  sc = blk->scales + h * 8u;
            const uint32_t is = u_col >> 4;  // 0 for u_col in {0,8}, 1 for u_col in {16,24}
            const float sv = dv * float(sc[is + quad * 2u]);
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t l = u_col + j;
                int q = 0;
                if (quad == 0u)      q = int((ql[l] & 0xFu)      | (((qh[l] >> 0) & 3u) << 4)) - 32;
                else if (quad == 1u) q = int((ql[l + 32u] & 0xFu)| (((qh[l] >> 2) & 3u) << 4)) - 32;
                else if (quad == 2u) q = int((ql[l] >> 4)        | (((qh[l] >> 4) & 3u) << 4)) - 32;
                else                 q = int((ql[l + 32u] >> 4)  | (((qh[l] >> 6) & 3u) << 4)) - 32;
                w_dst[j] = sv * float(q);
            }
        } else {
            *(threadgroup float4*)(w_dst + 0u) = float4(0.0f);
            *(threadgroup float4*)(w_dst + 4u) = float4(0.0f);
        }
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B) ? float(x_tile[uint64_t(lb) * p.K + k0 + lk]) : 0.0f;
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
    llm_mma32_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

// 8C-5. 32x32 MMA32 Raw Q8_0 GEMM
kernel void llm_gemm_q8_0_mma32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q8_0_raw* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemmParams&      p    [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 5;
    device const half* x_tile = x + uint64_t(b_base) * p.K;
    device half*       y_tile = y + uint64_t(b_base) * p.N;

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
    device const block_q8_0_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup float* w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t g = 0u; g < n_blocks; ++g) {
        const uint32_t k0 = g << 5;
        if (row_valid) {
            device const block_q8_0_raw* blk = w_row + g;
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
            x_smem[lk * XS + lb] = (lb < B) ? float(x_tile[uint64_t(lb) * p.K + k0 + lk]) : 0.0f;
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
    llm_mma32_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

// 8C-6. 32x32 MMA32 Raw Q4_0 GEMM
kernel void llm_gemm_q4_0_mma32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q4_0_raw* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemmParams&      p    [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 5;
    device const half* x_tile = x + uint64_t(b_base) * p.K;
    device half*       y_tile = y + uint64_t(b_base) * p.N;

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
    device const block_q4_0_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup float* w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t g = 0u; g < n_blocks; ++g) {
        const uint32_t k0 = g << 5;
        if (row_valid) {
            device const block_q4_0_raw* blk = w_row + g;
            for (uint32_t j = 0u; j < 8u; ++j) w_dst[j] = dequant_q4_0_lane(blk, u_col + j);
        } else {
            *(threadgroup float4*)(w_dst + 0u) = float4(0.0f);
            *(threadgroup float4*)(w_dst + 4u) = float4(0.0f);
        }
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B) ? float(x_tile[uint64_t(lb) * p.K + k0 + lk]) : 0.0f;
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
    llm_mma32_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

// 8C-7. 32x32 MMA32 packed quant GEMM
template<typename Block, uint Width>
kernel void llm_gemm_quant_mma32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const Block* W    [[buffer(0)]],
    device const half*           x    [[buffer(1)]],
    device half*                 y    [[buffer(2)]],
    device const float*          bias [[buffer(3)]],
    constant LlmGemmParams&      p    [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 5;
    device const half* x_tile = x + uint64_t(b_base) * p.K;
    device half*       y_tile = y + uint64_t(b_base) * p.N;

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
    device const Block* w_row = W + uint64_t(global_r) * (p.K / Width);
    threadgroup float* w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t g = 0u; g < n_blocks; ++g) {
        const uint32_t k0 = g << 5;
        if (row_valid) {
            for (uint32_t j = 0u; j < 8u; ++j) w_dst[j] = quant_value<Block, Width>(w_row, k0 + u_col + j);
        } else {
            *(threadgroup float4*)(w_dst + 0u) = float4(0.0f);
            *(threadgroup float4*)(w_dst + 4u) = float4(0.0f);
        }
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B) ? float(x_tile[uint64_t(lb) * p.K + k0 + lk]) : 0.0f;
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
    llm_mma32_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

#define INSTANTIATE_GEMM(Name, Block, Width) \
    template [[host_name(Name)]] kernel void llm_gemm_quant_mma32_mb<Block, Width>( \
        device const ExpertTrapState*, device const Block*, device const half*, device half*, device const float*, \
        constant LlmGemmParams&, uint2, uint, uint);
INSTANTIATE_GEMM("llm_gemm_q5_0_mma32_mb", block_q5_0_raw, 32)
INSTANTIATE_GEMM("llm_gemm_q4_1_mma32_mb", block_q4_1_raw, 32)
INSTANTIATE_GEMM("llm_gemm_q5_1_mma32_mb", block_q5_1_raw, 32)
INSTANTIATE_GEMM("llm_gemm_q2_k_mma32_mb", block_q2_K_raw, 256)
INSTANTIATE_GEMM("llm_gemm_q3_k_mma32_mb", block_q3_K_raw, 256)
INSTANTIATE_GEMM("llm_gemm_iq4_nl_mma32_mb", block_iq4_nl_raw, 32)
INSTANTIATE_GEMM("llm_gemm_iq4_xs_mma32_mb", block_iq4_xs_raw, 256)
#undef INSTANTIATE_GEMM

// 8C-8. 32x32 MMA32 F16 GEMM
kernel void llm_gemm_f16_mma32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*      W    [[buffer(0)]],
    device const half*      x    [[buffer(1)]],
    device half*            y    [[buffer(2)]],
    device const float*     bias [[buffer(3)]],
    constant LlmGemmParams& p    [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B = min(32u, p.B - b_base);
    device const half* x_tile = x + uint64_t(b_base) * p.K;
    device half*       y_tile = y + uint64_t(b_base) * p.N;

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
        if (row_valid && (p.K & 3u) == 0u && (k0 + u_col + 7u < p.K)) {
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
            x_smem[lk * XS + lb] = (lb < B && (k0 + lk < p.K)) ? float(x_tile[uint64_t(lb) * p.K + k0 + lk]) : 0.0f;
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
    llm_mma32_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

// 8C-9. 32x32 MMA32 BF16 GEMM
kernel void llm_gemm_bf16_mma32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint16_t*  W    [[buffer(0)]],
    device const half*      x    [[buffer(1)]],
    device half*            y    [[buffer(2)]],
    device const float*     bias [[buffer(3)]],
    constant LlmGemmParams& p    [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B = min(32u, p.B - b_base);
    device const half* x_tile = x + uint64_t(b_base) * p.K;
    device half*       y_tile = y + uint64_t(b_base) * p.N;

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
            w_dst[j] = (row_valid && (k0 + u_col + j < p.K)) ? bf16_to_f32(w_row[k0 + u_col + j]) : 0.0f;
        }
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B && (k0 + lk < p.K)) ? float(x_tile[uint64_t(lb) * p.K + k0 + lk]) : 0.0f;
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
    llm_mma32_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

// 8C-10. 32x32 MMA32 F32 GEMM
kernel void llm_gemm_f32_mma32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*     W    [[buffer(0)]],
    device const half*      x    [[buffer(1)]],
    device half*            y    [[buffer(2)]],
    device const float*     bias [[buffer(3)]],
    constant LlmGemmParams& p    [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B = min(32u, p.B - b_base);
    device const half* x_tile = x + uint64_t(b_base) * p.K;
    device half*       y_tile = y + uint64_t(b_base) * p.N;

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
        if (row_valid && (p.K & 3u) == 0u && (k0 + u_col + 7u < p.K)) {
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
            x_smem[lk * XS + lb] = (lb < B && (k0 + lk < p.K)) ? float(x_tile[uint64_t(lb) * p.K + k0 + lk]) : 0.0f;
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
    llm_mma32_store_epilogue(w_smem, y_tile, bias, row_base, p.N, B, p.flags, tid);
}

// 8D. Batched QK-Norm + RoPE + KV-Cache Write
//     Grid: (n_heads + n_kv_heads, B, 1), TG: (32, 1, 1)
kernel void llm_qk_norm_rope_kv_write_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device half*           Q        [[buffer(0)]], // [B, n_heads * head_dim]
    device half*           K        [[buffer(1)]], // [B, n_kv_heads * head_dim]
    device const half*     V        [[buffer(2)]], // [B, n_kv_heads * head_dim]
    device const float*    q_norm_w [[buffer(3)]],
    device const float*    k_norm_w [[buffer(4)]],
    device half*           K_cache  [[buffer(5)]], // [n_kv_heads, max_seq, head_dim]
    device half*           V_cache  [[buffer(6)]], // [n_kv_heads, max_seq, head_dim]
    constant LlmRopeKvParams& p     [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t h_idx = tg_id.x;
    const uint32_t b_idx = tg_id.y;
    const uint32_t pos = p.pos + b_idx;
    const bool is_q = (h_idx < p.n_heads);
    const uint32_t head_dim = p.head_dim;
    const uint32_t rope_dim = p.rope_dim;
    const bool do_qknorm = (p.flags & 1u) != 0u;
    const bool neox_rope = (p.flags & 2u) != 0u;

    if (is_q) {
        device half* qh = Q + (uint64_t(b_idx) * p.n_heads + h_idx) * head_dim;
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
            float theta = float(pos) * pow(p.freq_base, -2.0f * float(i) / float(rope_dim));
            float c = cos(theta), s = sin(theta);
            qh[i0] = half(v0 * c - v1 * s);
            qh[i1] = half(v0 * s + v1 * c);
        }
        if (do_qknorm && rope_dim < head_dim) {
            for (uint32_t d = rope_dim + lane; d < head_dim; d += 32u) {
                qh[d] = half(float(qh[d]) * inv_rms * q_norm_w[d]);
            }
        }
    } else {
        const uint32_t kv_h = h_idx - p.n_heads;
        if (kv_h >= p.n_kv_heads) return;
        device half* kh = K + (uint64_t(b_idx) * p.n_kv_heads + kv_h) * head_dim;
        device const half* vh = V + (uint64_t(b_idx) * p.n_kv_heads + kv_h) * head_dim;
        const bool tiered = (p.flags & 4u) != 0u;
        const uint32_t slot = tiered ? (pos & 2047u) : pos;
        const bool mirror = tiered && pos < 64u;
        const uint64_t cache_off = (uint64_t(kv_h) * p.max_seq + slot) * head_dim;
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
            float theta = float(pos) * pow(p.freq_base, -2.0f * float(i) / float(rope_dim));
            float c = cos(theta), s = sin(theta);
            kc[i0] = half(v0 * c - v1 * s);
            kc[i1] = half(v0 * s + v1 * c);
            if (mirror) {
                kc[2048u * head_dim + i0] = kc[i0];
                kc[2048u * head_dim + i1] = kc[i1];
            }
        }
        if (rope_dim < head_dim) {
            for (uint32_t d = rope_dim + lane; d < head_dim; d += 32u) {
                float v = float(kh[d]);
                if (do_qknorm) v = v * inv_rms * k_norm_w[d];
                kc[d] = half(v);
                if (mirror) kc[2048u * head_dim + d] = half(v);
            }
        }
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            vc[d] = vh[d];
            if (mirror) vc[2048u * head_dim + d] = vh[d];
        }
    }
}

// 8E. Batched Causal GQA Flash Prefill Attention (FP32 Online Softmax)
//     Grid: ((B + 3) / 4, n_heads, 1), TG: (128, 1, 1) (4 SIMDgroups -> 4 queries sharing K/V SRAM!)
template <uint32_t HEAD_DIM, uint32_t TILE_T>
inline void llm_flash_prefill_f16_impl(
    device const half* Q,        // [B, n_heads * HEAD_DIM]
    device const half* K_cache,  // [n_kv_heads, max_seq, HEAD_DIM]
    device const half* V_cache,  // [n_kv_heads, max_seq, HEAD_DIM]
    device half*       O_out,    // [B, n_heads * HEAD_DIM]
    constant LlmPrefillAttnParams& p,
    threadgroup half*  k_smem,
    threadgroup half*  v_smem,
    uint2 tg_id,
    uint  tid,
    uint  sg_id,
    uint  lane,
    device const uint32_t* phys_pos,
    device half* q_snap
) {
    constexpr uint32_t ELEMS_PER_LANE = HEAD_DIM / 32u;
    const uint32_t b_idx  = tg_id.x * 4u + sg_id;
    const uint32_t head   = tg_id.y;
    const bool active_q   = (b_idx < p.B) && (head < p.n_heads);
    const uint32_t gqa    = p.n_heads / p.n_kv_heads;
    const uint32_t kv_h   = head / gqa;
    const uint32_t d_off  = lane * ELEMS_PER_LANE;

    const float scale_log2e = p.scale * 1.4426950408889634f;
    float qv[ELEMS_PER_LANE];
    float oi[ELEMS_PER_LANE];
    #pragma unroll
    for (uint32_t e = 0u; e < ELEMS_PER_LANE; ++e) {
        qv[e] = active_q ? (float(Q[(uint64_t(b_idx) * p.n_heads + head) * HEAD_DIM + d_off + e]) * scale_log2e) : 0.0f;
        if (q_snap && active_q && b_idx + 1u == p.B) {
            const uint64_t idx = uint64_t(head) * HEAD_DIM + d_off + e;
            q_snap[idx] = Q[uint64_t(b_idx) * p.n_heads * HEAD_DIM + idx];
        }
        oi[e] = 0.0f;
    }
    float m_i = -1e30f;
    float l_i = 0.0f;

    const uint32_t tg_b_end = min(tg_id.x * 4u + 4u, p.B);
    const uint32_t prefix = phys_pos ? p.n_prefix_active : p.start_pos;
    const uint32_t tg_k_end = prefix + tg_b_end;
    const uint32_t my_k_end = prefix + b_idx + 1u;
    const uint64_t kv_base  = uint64_t(kv_h) * p.max_seq * HEAD_DIM;
    const uint32_t tile_elems = TILE_T * HEAD_DIM;

    for (uint32_t t0 = 0u; t0 < tg_k_end; t0 += TILE_T) {
        const uint32_t cur_t = min(TILE_T, tg_k_end - t0);
        for (uint32_t idx = tid * 4u; idx < tile_elems; idx += 512u) {
            const uint32_t lt = idx / HEAD_DIM;
            const uint32_t ld = idx % HEAD_DIM;
            if (lt < cur_t) {
                const uint32_t t = t0 + lt;
                const uint32_t slot = !phys_pos ? t : (t < prefix ? phys_pos[t]
                    : ((p.start_pos + (t - prefix)) & 2047u));
                const uint64_t go = kv_base + uint64_t(slot) * HEAD_DIM + ld;
                *(threadgroup half4*)(k_smem + idx) = *(device const half4*)(K_cache + go);
                *(threadgroup half4*)(v_smem + idx) = *(device const half4*)(V_cache + go);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q && t0 < my_k_end) {
            const uint32_t lim = min(cur_t, my_k_end - t0);
            for (uint32_t lt = 0u; lt < lim; ++lt) {
                threadgroup const half* ks = k_smem + lt * HEAD_DIM + d_off;
                float partial = 0.0f;
                #pragma unroll
                for (uint32_t e = 0u; e < ELEMS_PER_LANE; ++e) {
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
                for (uint32_t e = 0u; e < ELEMS_PER_LANE; ++e) {
                    oi[e] = fma(w, float(vs[e]), oi[e] * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_q) {
        const float inv_l = 1.0f / max(l_i, 1e-12f);
        device half* dst = O_out + (uint64_t(b_idx) * p.n_heads + head) * HEAD_DIM + d_off;
        #pragma unroll
        for (uint32_t e = 0u; e < ELEMS_PER_LANE; ++e) {
            dst[e] = half(oi[e] * inv_l);
        }
    }
}

kernel void llm_flash_prefill_f16_d64(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device half* O_out [[buffer(3)]],
    constant LlmPrefillAttnParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup half k_smem[16 * 64];
    threadgroup half v_smem[16 * 64];
    llm_flash_prefill_f16_impl<64u, 16u>(Q, K_cache, V_cache, O_out, p, k_smem, v_smem, tg_id, tid, sg_id, lane, nullptr, nullptr);
}

kernel void llm_flash_prefill_f16_d128(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device half* O_out [[buffer(3)]],
    constant LlmPrefillAttnParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup half k_smem[16 * 128];
    threadgroup half v_smem[16 * 128];
    llm_flash_prefill_f16_impl<128u, 16u>(Q, K_cache, V_cache, O_out, p, k_smem, v_smem, tg_id, tid, sg_id, lane, nullptr, nullptr);
}

kernel void llm_flash_prefill_f16_d256(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device half* O_out [[buffer(3)]],
    constant LlmPrefillAttnParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup half k_smem[8 * 256];
    threadgroup half v_smem[8 * 256];
    llm_flash_prefill_f16_impl<256u, 8u>(Q, K_cache, V_cache, O_out, p, k_smem, v_smem, tg_id, tid, sg_id, lane, nullptr, nullptr);
}

kernel void llm_flash_prefill_f16_paged_d64(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device half* O_out [[buffer(3)]],
    constant LlmPrefillAttnParams& p [[buffer(4)]],
    device const uint32_t* phys_pos [[buffer(5)]], device half* q_snap [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup half k_smem[16 * 64];
    threadgroup half v_smem[16 * 64];
    llm_flash_prefill_f16_impl<64u, 16u>(Q, K_cache, V_cache, O_out, p, k_smem, v_smem, tg_id, tid, sg_id, lane, phys_pos, q_snap);
}

kernel void llm_flash_prefill_f16_paged_d128(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device half* O_out [[buffer(3)]],
    constant LlmPrefillAttnParams& p [[buffer(4)]],
    device const uint32_t* phys_pos [[buffer(5)]], device half* q_snap [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup half k_smem[16 * 128];
    threadgroup half v_smem[16 * 128];
    llm_flash_prefill_f16_impl<128u, 16u>(Q, K_cache, V_cache, O_out, p, k_smem, v_smem, tg_id, tid, sg_id, lane, phys_pos, q_snap);
}

kernel void llm_flash_prefill_f16_paged_d256(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]], device half* O_out [[buffer(3)]],
    constant LlmPrefillAttnParams& p [[buffer(4)]],
    device const uint32_t* phys_pos [[buffer(5)]], device half* q_snap [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup half k_smem[8 * 256];
    threadgroup half v_smem[8 * 256];
    llm_flash_prefill_f16_impl<256u, 8u>(Q, K_cache, V_cache, O_out, p, k_smem, v_smem, tg_id, tid, sg_id, lane, phys_pos, q_snap);
}

// 8F. Batched MoE Router + Softmax + Top-K (Grid: (B, 1, 1), TG: (256, 1, 1))
kernel void llm_moe_route_topk_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*           x           [[buffer(0)]], // [B, hidden_size]
    device const float*          router_w    [[buffer(1)]], // [n_experts, hidden_size]
    device uint32_t*             out_ids     [[buffer(2)]], // [B, top_k]
    device float*                out_weights [[buffer(3)]], // [B, top_k]
    constant LlmMoeRouteParams&  p           [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float logits_tg[256];
    threadgroup float sg_tmp[8];
    threadgroup float tg_max_l;
    threadgroup float tg_inv_sum;
    device const half* xb = x + uint64_t(tg_id) * p.hidden_size;
    device uint32_t*   ids_b = out_ids + uint64_t(tg_id) * p.top_k;
    device float*      wts_b = out_weights + uint64_t(tg_id) * p.top_k;

    for (uint32_t e = sg_id; e < p.n_experts; e += 8u) {
        device const float* row = router_w + uint64_t(e) * p.hidden_size;
        float acc = 0.0f;
        for (uint32_t k = lane; k < p.hidden_size; k += 32u) {
            acc = fma(row[k], float(xb[k]), acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) logits_tg[e] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float v = (tid < p.n_experts) ? logits_tg[tid] : -1e30f;
    float mv = simd_max(v);
    if (lane == 0u) sg_tmp[sg_id] = mv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float m = simd_max((lane < 8u) ? sg_tmp[lane] : -1e30f);
        if (lane == 0u) tg_max_l = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float max_l = tg_max_l;

    const float ev = (tid < p.n_experts) ? exp(v - max_l) : 0.0f;
    float sv = simd_sum(ev);
    if (lane == 0u) sg_tmp[sg_id] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? sg_tmp[lane] : 0.0f);
        if (lane == 0u) tg_inv_sum = 1.0f / max(s, 1e-30f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sum = tg_inv_sum;
    if (tid < p.n_experts) logits_tg[tid] = ev * inv_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float topk_sum = 0.0f;
        for (uint32_t k = 0u; k < p.top_k; ++k) {
            float best_v = -1.0f;
            uint32_t best_e = 0xFFFFFFFFu;
            for (uint32_t e = lane; e < p.n_experts; e += 32u) {
                float pv = logits_tg[e];
                if (pv > best_v || (pv == best_v && e < best_e)) {
                    best_v = pv;
                    best_e = e;
                }
            }
            float win_v = simd_max(best_v);
            uint32_t win_e = simd_min((best_v == win_v) ? best_e : 0xFFFFFFFFu);
            if (lane == 0u) {
                ids_b[k] = win_e;
                wts_b[k] = win_v;
                logits_tg[win_e] = -2.0f;
                topk_sum += win_v;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u && p.norm_top_k_prob != 0u && topk_sum > 0.0f) {
            const float inv_k = 1.0f / topk_sum;
            for (uint32_t k = 0u; k < p.top_k; ++k) wts_b[k] *= inv_k;
        }
    }
}

// 8G. Dynamic Flash-MoE Slot-Table Lookup & Trap Check (works for BOTH B=1 and B>1!)
//     Grid: (1, 1, 1), TG: (32, 1, 1)
//     If ALL hit: translates ids[i] in-place from logical eid -> physical slot in bucket.
//     If ANY miss: leaves ids[i] logical, records deduplicated required/missing IDs, sets trap->tripped = 1.
kernel void llm_moe_check_trap(
    device ExpertTrapState*       trap       [[buffer(30)]],
    device uint32_t*              ids        [[buffer(0)]], // [B * top_k]
    device const int32_t*         slot_table [[buffer(1)]], // [64 * 256]
    constant LlmMoeTrapCheckParams& p        [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (lane != 0u || !trap || trap->tripped != 0u) return;
    device const int32_t* slots = slot_table + uint64_t(p.layer) * 256u;
    const uint32_t total = p.B * p.top_k;
    bool miss = false;
    for (uint32_t i = 0u; i < total; ++i) {
        uint32_t eid = ids[i];
        if (eid < p.n_experts && slots[eid] < 0) miss = true;
    }
    if (!miss) {
        for (uint32_t i = 0u; i < total; ++i) {
            ids[i] = uint32_t(slots[ids[i]]);
        }
        return;
    }
    uint32_t seen[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t required = 0u, missing = 0u;
    for (uint32_t i = 0u; i < total; ++i) {
        uint32_t eid = ids[i];
        if (eid >= p.n_experts) continue;
        uint32_t bit = 1u << (eid & 31u);
        if (seen[eid >> 5] & bit) continue;
        seen[eid >> 5] |= bit;
        trap->required_ids[required++] = eid;
        if (slots[eid] < 0) trap->missing_ids[missing++] = eid;
    }
    trap->miss_layer = p.layer;
    trap->batch_size = p.B;
    trap->required_count = required;
    trap->missing_count = missing;
    trap->tripped = 1u;
}

// 8H. Batched MoE Gate + Up + SwiGLU (Grid: ((expert_inter + 3)/4, top_k, B), TG: (64, 1, 1))
kernel void llm_moe_gate_up_swiglu_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint8_t*       W_gate   [[buffer(0)]],
    device const uint8_t*       W_up     [[buffer(1)]],
    device const half*          x        [[buffer(2)]], // [B, K]
    device const uint32_t*      topk_ids [[buffer(3)]], // [B, top_k]
    device float*               out      [[buffer(4)]], // [B, top_k, N]
    constant LlmMoeGateUpParams& p       [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t b_idx = tg_id.z;
    const uint32_t k_idx = tg_id.y;
    const uint32_t row_base = (tg_id.x * 2u + sg_id) * 2u;
    if (k_idx >= p.top_k || row_base >= p.N) return;

    const uint32_t slot = topk_ids[uint64_t(b_idx) * p.top_k + k_idx];
    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);

    device const uint8_t* wg_e = W_gate + uint64_t(slot) * p.gate_expert_stride;
    device const uint8_t* wu_e = W_up + uint64_t(slot) * p.up_expert_stride;
    device const half* xb = x + uint64_t(b_idx) * p.K;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    if (p.gate_fmt == p.up_fmt && p.gate_fmt == 0u) {
        const uint32_t n_blocks = p.K >> 8;
        const uint32_t pair = lane >> 3;
        const uint32_t l4 = (lane & 7u) << 2;
        device const block_q4_K_raw* wg0 = (device const block_q4_K_raw*)wg_e + uint64_t(r0) * n_blocks;
        device const block_q4_K_raw* wg1 = (device const block_q4_K_raw*)wg_e + uint64_t(r1) * n_blocks;
        device const block_q4_K_raw* wu0 = (device const block_q4_K_raw*)wu_e + uint64_t(r0) * n_blocks;
        device const block_q4_K_raw* wu1 = (device const block_q4_K_raw*)wu_e + uint64_t(r1) * n_blocks;
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
            const uint32_t xb_off = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = float4(*(device const half4*)(xb + xb_off));
            const float4 x_hi = float4(*(device const half4*)(xb + xb_off + 32u));
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            ga0 += dot_q4k_blk(wg0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            ga1 += dot_q4k_blk(wg1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            ua0 += dot_q4k_blk(wu0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            ua1 += dot_q4k_blk(wu1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        }
    } else if (p.gate_fmt == p.up_fmt && p.gate_fmt == 3u) {
        const uint32_t n_blocks = p.K >> 5;
        device const block_q8_0_raw* wg0 = (device const block_q8_0_raw*)wg_e + uint64_t(r0) * n_blocks;
        device const block_q8_0_raw* wg1 = (device const block_q8_0_raw*)wg_e + uint64_t(r1) * n_blocks;
        device const block_q8_0_raw* wu0 = (device const block_q8_0_raw*)wu_e + uint64_t(r0) * n_blocks;
        device const block_q8_0_raw* wu1 = (device const block_q8_0_raw*)wu_e + uint64_t(r1) * n_blocks;
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
            const float xv = float(xb[(bi << 5) + lane]);
            ga0 = fma(float(wg0[bi].d) * float(wg0[bi].qs[lane]), xv, ga0);
            ga1 = fma(float(wg1[bi].d) * float(wg1[bi].qs[lane]), xv, ga1);
            ua0 = fma(float(wu0[bi].d) * float(wu0[bi].qs[lane]), xv, ua0);
            ua1 = fma(float(wu1[bi].d) * float(wu1[bi].qs[lane]), xv, ua1);
        }
    } else {
        moe_dot2_f16x(p.gate_fmt, wg_e, r0, r1, p.K, xb, lane, ga0, ga1);
        moe_dot2_f16x(p.up_fmt, wu_e, r0, r1, p.K, xb, lane, ua0, ua1);
    }

    ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
    ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);
    if (lane == 0u) {
        device float* dst = out + (uint64_t(b_idx) * p.top_k + k_idx) * p.N;
        dst[r0] = (ga0 / (1.0f + exp(-ga0))) * ua0;
        if (row_base + 1u < p.N) dst[r1] = (ga1 / (1.0f + exp(-ga1))) * ua1;
    }
}

// 8I. Batched Weighted MoE Down Projection + Residual Add
//     Grid: ((hidden_size + 7)/8, B, 1), TG: (64, 1, 1)
kernel void llm_moe_down_accum_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint8_t*      W_down       [[buffer(0)]],
    device const float*        act          [[buffer(1)]], // [B, top_k, K]
    device const uint32_t*     topk_ids     [[buffer(2)]], // [B, top_k]
    device const float*        topk_weights [[buffer(3)]], // [B, top_k]
    device half*               hidden       [[buffer(4)]], // [B, N]
    constant LlmMoeDownParams& p            [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t b_idx = tg_id.y;
    const uint32_t row_base = (tg_id.x * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const uint32_t* ids_b = topk_ids + uint64_t(b_idx) * p.top_k;
    device const float*    wts_b = topk_weights + uint64_t(b_idx) * p.top_k;
    device const float*    act_b = act + uint64_t(b_idx) * p.top_k * p.K;
    device half*           hid_b = hidden + uint64_t(b_idx) * p.N;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint32_t k = 0u; k < p.top_k; ++k) {
        const uint32_t slot = ids_b[k];
        const float wt = wts_b[k];
        device const uint8_t* we = W_down + uint64_t(slot) * p.down_expert_stride;
        device const float* xk = act_b + uint64_t(k) * p.K;

        float a0, a1, a2, a3;
        moe_dot4_f32x(p.down_fmt, we, r0, r1, r2, r3, p.K, xk, lane, a0, a1, a2, a3);
        sum0 = fma(wt, simd_sum(a0), sum0);
        sum1 = fma(wt, simd_sum(a1), sum1);
        sum2 = fma(wt, simd_sum(a2), sum2);
        sum3 = fma(wt, simd_sum(a3), sum3);
    }

    if (lane == 0u) {
        hid_b[r0] = half(float(hid_b[r0]) + sum0);
        if (row_base + 1u < p.N) hid_b[r1] = half(float(hid_b[r1]) + sum1);
        if (row_base + 2u < p.N) hid_b[r2] = half(float(hid_b[r2]) + sum2);
        if (row_base + 3u < p.N) hid_b[r3] = half(float(hid_b[r3]) + sum3);
    }
}

// 8J. Batched Shared Expert Sigmoid Gate + Residual Add (Grid: (B, 1, 1), TG: (256, 1, 1))
kernel void llm_sigmoid_gate_add_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*  x_norm [[buffer(0)]], // [B, dim]
    device const float* gate_w [[buffer(1)]], // [dim]
    device const half*  sh_out [[buffer(2)]], // [B, dim]
    device half*        hidden [[buffer(3)]], // [B, dim]
    constant uint32_t&  dim    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float sg_sum[8];
    const uint64_t off = uint64_t(tg_id) * dim;
    device const half* xn = x_norm + off;
    device const half* so = sh_out + off;
    device half*       hd = hidden + off;

    float local_dot = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        local_dot = fma(float(xn[i]), gate_w[i], local_dot);
    }
    local_dot = simd_sum(local_dot);
    if (lane == 0u) sg_sum[sg_id] = local_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sum[lane] : 0.0f);
        if (lane == 0u) sg_sum[0] = 1.0f / (1.0f + exp(-tot));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate_scale = sg_sum[0];
    for (uint32_t i = tid; i < dim; i += 256u) {
        hd[i] = half(float(hd[i]) + gate_scale * float(so[i]));
    }
}

// 8K. Fused 32x32 MMA32 Swizzled Q4_32 Gate + Up + SwiGLU (reads x once, FP32 SwiGLU!)
//     Grid: ((N + 31) / 32, (B + 31) / 32, 1), TG: (128, 1, 1)
kernel void llm_gate_up_swiglu_q4_32_mma32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint32_t* gq [[buffer(0)]],
    device const half2*    gp [[buffer(1)]],
    device const uint32_t* uq [[buffer(2)]],
    device const half2*    up [[buffer(3)]],
    device const half*     x  [[buffer(4)]], // [B, K]
    device half*           y  [[buffer(5)]], // [B, N]
    constant LlmGemmParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B = min(32u, p.B - b_base);
    const uint32_t k_words  = p.K >> 3;
    const uint32_t k_groups = p.K >> 5;
    device const half* x_tile = x + uint64_t(b_base) * p.K;
    device half*       y_tile = y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup float w_smem[32 * WS];
    threadgroup float x_smem[32 * XS];

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;
    simdgroup_float8x8 acc_g[2][2], acc_u[2][2];
    acc_g[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row = tid >> 2;
    const uint32_t u_sub = tid & 3u;
    const uint32_t u_col = u_sub << 3;
    const uint32_t global_r = min(row_base + u_row, p.N - 1u);
    const bool row_valid = (row_base + u_row) < p.N;
    device const uint32_t* gq_row = gq + uint64_t(global_r) * k_words;
    device const half2*    gp_row = gp + uint64_t(global_r) * k_groups;
    device const uint32_t* uq_row = uq + uint64_t(global_r) * k_words;
    device const half2*    up_row = up + uint64_t(global_r) * k_groups;
    threadgroup float*     w_dst  = w_smem + u_row * WS + u_col;

    for (uint32_t g = 0u; g < k_groups; ++g) {
        const uint32_t k0 = g << 5;
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B) ? float(x_tile[uint64_t(lb) * p.K + k0 + lk]) : 0.0f;
        }
        // Pass 1: Gate tile
        if (row_valid) {
            const uint32_t w = gq_row[(g << 2) + u_sub];
            const half2    s = gp_row[g];
            const float fs = float(s.x), fb = float(s.y);
            *(threadgroup float4*)(w_dst + 0u) = fma(float4(float(w & 0xFu), float((w >> 4) & 0xFu),
                                                            float((w >> 8) & 0xFu), float((w >> 12) & 0xFu)), fs, fb);
            *(threadgroup float4*)(w_dst + 4u) = fma(float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                                                            float((w >> 24) & 0xFu), float((w >> 28) & 0xFu)), fs, fb);
        } else {
            *(threadgroup float4*)(w_dst + 0u) = float4(0.0f);
            *(threadgroup float4*)(w_dst + 4u) = float4(0.0f);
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
                    simdgroup_multiply_accumulate(acc_g[r][0], wf, x0, acc_g[r][0]);
                    if (do_c1) simdgroup_multiply_accumulate(acc_g[r][1], wf, x1, acc_g[r][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: Up tile (reuses x_smem already loaded!)
        if (row_valid) {
            const uint32_t w = uq_row[(g << 2) + u_sub];
            const half2    s = up_row[g];
            const float fs = float(s.x), fb = float(s.y);
            *(threadgroup float4*)(w_dst + 0u) = fma(float4(float(w & 0xFu), float((w >> 4) & 0xFu),
                                                            float((w >> 8) & 0xFu), float((w >> 12) & 0xFu)), fs, fb);
            *(threadgroup float4*)(w_dst + 4u) = fma(float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                                                            float((w >> 24) & 0xFu), float((w >> 28) & 0xFu)), fs, fb);
        } else {
            *(threadgroup float4*)(w_dst + 0u) = float4(0.0f);
            *(threadgroup float4*)(w_dst + 4u) = float4(0.0f);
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
                    simdgroup_multiply_accumulate(acc_u[r][0], wf, x0, acc_u[r][0]);
                    if (do_c1) simdgroup_multiply_accumulate(acc_u[r][1], wf, x1, acc_u[r][1]);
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
            simdgroup_store(acc_g[r][0], &w_smem[rr * WS + c_sg * 16u], WS);
            simdgroup_store(acc_u[r][0], &x_smem[rr * XS + c_sg * 16u], XS);
            if (do_c1) {
                simdgroup_store(acc_g[r][1], &w_smem[rr * WS + c_sg * 16u + 8u], WS);
                simdgroup_store(acc_u[r][1], &x_smem[rr * XS + c_sg * 16u + 8u], XS);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B && n < p.N) {
            const float gv = w_smem[lr * WS + lb];
            const float uv = x_smem[lr * XS + lb];
            y_tile[uint64_t(lb) * p.N + n] = half((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}
