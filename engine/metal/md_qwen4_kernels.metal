#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// Shared ABI with md_expert.h. Slot 30 stays bound for the entire serial encoder.
struct ExpertTrapState {
    uint32_t epoch, tripped, miss_layer, batch_size, required_count, missing_count;
    uint32_t required_ids[64], missing_ids[64];
};
struct ExpertStepSlotObs {
    uint32_t logical_eid;
    float saliency;
};
static_assert(sizeof(ExpertTrapState) == 536 && sizeof(ExpertStepSlotObs) == 8, "Expert ABI");

// Called by lane zero after selection. On a miss leave every ID logical so the
// host can rebind the schedule after eviction, including hits moved by the fill.
inline bool q4e_route_slots(device uint32_t* ids, device const float* weights,
                            device const int32_t* slots, device ExpertTrapState* trap,
                            device ExpertStepSlotObs* obs, uint layer, uint batch) {
    bool miss = false;
    for (uint i = 0; i < batch * 8u; ++i) {
        uint eid = ids[i];
        obs[i] = ExpertStepSlotObs{eid, weights[i]};
        miss |= slots[eid] < 0;
    }
    if (!miss) {
        for (uint i = 0; i < batch * 8u; ++i) ids[i] = uint(slots[ids[i]]);
        return true;
    }
    uint seen[8] = {};
    uint required = 0, missing = 0;
    for (uint i = 0; i < batch * 8u; ++i) {
        uint eid = ids[i], bit = 1u << (eid & 31u);
        if (seen[eid >> 5] & bit) continue;
        seen[eid >> 5] |= bit;
        trap->required_ids[required++] = eid;
        if (slots[eid] < 0) trap->missing_ids[missing++] = eid;
    }
    trap->miss_layer = layer;
    trap->batch_size = batch;
    trap->required_count = required;
    trap->missing_count = missing;
    return false;
}

kernel void q4e_moe_saliency(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float4* partial [[buffer(0)]],
    device ExpertStepSlotObs* obs [[buffer(1)]],
    uint i [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    uint base = ((i / 8u) * 9u + i % 8u) * 512u;
    float sum = 0.0f;
    for (uint j = lane; j < 512u; j += 32u) {
        float4 v = partial[base + j];
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0u) obs[i].saliency *= sqrt(sum);
}

// ============================================================================
// Mako Native Metal Kernels for Qwen4-35B-A3B (qwen4exp)
// 100% Exact Math:
//   - 4-stream Hyper-Connections (HC)
//   - Per-Layer N-gram Embeddings (PLE, layer 1, lazy CPU Q5_0 mmap)
//   - Gated DeltaNet Linear Attention (30 layers, 16 K-heads, 32 V-heads, D=128)
//   - Gated GQA Full Attention (10 layers, 16 Q-heads, 2 KV-heads, D=256, IMRoPE=64)
//   - Zero-CPU-Sync 256-Expert MoE (topK=8) + Gated Shared Expert
// ============================================================================

struct Q4eGemvParams {
    uint32_t N;
    uint32_t K;
    float    scale; // post-matmul scalar multiplier (e.g. 0.25 for hc_down_inject, else 1.0)
    uint32_t flags; // bit 0: apply silu to first 256 elems (for hc_down_inject!)
};

struct Q4eRopeParams {
    uint32_t n_heads;    // 16
    uint32_t n_kv_heads; // 2
    uint32_t head_dim;   // 256
    uint32_t rope_dim;   // 64
    uint32_t pos;
    uint32_t max_seq;
    float    freq_base;  // 1e7
    float    eps;        // 1e-6
};

struct Q4eAttnParams {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t seq_len;
    uint32_t max_seq;
    uint32_t split_k;
    float    scale;
};

struct Q4eMoeParams {
    uint32_t hidden;      // 2048
    uint32_t moe_inter;   // 512
    uint32_t num_experts; // 256
    uint32_t top_k;       // 8
};

struct Q4eArgmaxParams {
    uint32_t vocab_size;
    uint32_t num_groups;
};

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

inline float q4e_bf16_to_f32(uint16_t b) {
    return as_type<float>(uint32_t(b) << 16);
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

inline float dot_q4k_blk(device const block_q4_K_raw* blk, uint32_t lane, uint32_t pair,
                         float4 x_lo, float4 x_hi, float xsum_lo, float xsum_hi) {
    const float d  = float(blk->d);
    const float dm = float(blk->dmin);
    // Branchless 32-bit coalesced load of scales[12] (4-byte aligned right after d, dmin!)
    const uint32_t sc0 = *(device const uint32_t*)(blk->scales);
    const uint32_t sc1 = *(device const uint32_t*)(blk->scales + 4);
    const uint32_t sc2 = *(device const uint32_t*)(blk->scales + 8);
    uint32_t sc_l_u, m_l_u, sc_h_u, m_h_u;
    if (pair < 2u) {
        uint32_t sh = pair << 4; // 0 or 16
        sc_l_u = (sc0 >> sh) & 63u;
        sc_h_u = (sc0 >> (sh + 8u)) & 63u;
        m_l_u  = (sc1 >> sh) & 63u;
        m_h_u  = (sc1 >> (sh + 8u)) & 63u;
    } else {
        uint32_t sh = (pair - 2u) << 4; // 0 or 16
        uint32_t lo_b = (sc2 >> sh) & 0xFFu;
        uint32_t hi_b = (sc2 >> (sh + 8u)) & 0xFFu;
        sc_l_u = (lo_b & 0xFu) | (((sc0 >> (sh + 6u)) & 3u) << 4);
        m_l_u  = (lo_b >> 4)   | (((sc1 >> (sh + 6u)) & 3u) << 4);
        sc_h_u = (hi_b & 0xFu) | (((sc0 >> (sh + 14u)) & 3u) << 4);
        m_h_u  = (hi_b >> 4)   | (((sc1 >> (sh + 14u)) & 3u) << 4);
    }

    const uint32_t q4 = *(device const uint32_t*)(blk->qs + (lane << 2));
    const float4 ql = float4(float(q4 & 0xFu), float((q4 >> 8) & 0xFu),
                             float((q4 >> 16) & 0xFu), float((q4 >> 24) & 0xFu));
    const float4 qh = float4(float((q4 >> 4) & 0xFu), float((q4 >> 12) & 0xFu),
                             float((q4 >> 20) & 0xFu), float((q4 >> 28) & 0xFu));
    return fma(d * float(sc_l_u), dot(ql, x_lo), -(dm * float(m_l_u) * xsum_lo)) +
           fma(d * float(sc_h_u), dot(qh, x_hi), -(dm * float(m_h_u) * xsum_hi));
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

inline float dot_q5k_blk(device const block_q5_K_raw* blk, uint32_t lane, uint32_t pair, uint32_t l4,
                         float4 x_lo, float4 x_hi, float xsum_lo, float xsum_hi) {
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
    return fma(d * float(sc_l_u), dot(ql, x_lo), -(dm * float(m_l_u) * xsum_lo)) +
           fma(d * float(sc_h_u), dot(qh, x_hi), -(dm * float(m_h_u) * xsum_hi));
}

inline float dot_q8_0_4(device const block_q8_0_raw* blk, uint32_t e_sub, float4 xv) {
    const float4 qv = float4(char4(*(device const packed_char4*)(blk->qs + e_sub)));
    return float(blk->d) * dot(qv, xv);
}

inline float q4e_embed_elem(device const uint8_t* raw, uint32_t emb_fmt,
                            uint32_t token_id, uint32_t hidden, uint32_t d) {
    if (emb_fmt == 0u) { // Q4_K
        const uint32_t n_blocks = hidden >> 8;
        const uint32_t bi = d >> 8;
        const uint32_t pos = d & 255u;
        const uint32_t pair = pos >> 6;
        const uint32_t in_pair = pos & 63u;
        const uint32_t is_hi = in_pair >> 5;
        const uint32_t l = in_pair & 31u;
        device const block_q4_K_raw* blk = (device const block_q4_K_raw*)raw + uint64_t(token_id) * n_blocks + bi;
        float sc, m;
        get_scale_min_k4(pair * 2u + is_hi, blk->scales, sc, m);
        uint8_t q = blk->qs[pair * 32u + l];
        return float(blk->d) * sc * float(is_hi ? (q >> 4) : (q & 0xFu)) - float(blk->dmin) * m;
    }
    if (emb_fmt == 1u) { // Q5_K
        const uint32_t n_blocks = hidden >> 8;
        const uint32_t bi = d >> 8;
        const uint32_t pos = d & 255u;
        const uint32_t pair = pos >> 6;
        const uint32_t in_pair = pos & 63u;
        const uint32_t is_hi = in_pair >> 5;
        const uint32_t l = in_pair & 31u;
        device const block_q5_K_raw* blk = (device const block_q5_K_raw*)raw + uint64_t(token_id) * n_blocks + bi;
        float sc, m;
        get_scale_min_k4(pair * 2u + is_hi, blk->scales, sc, m);
        uint8_t q = blk->qs[pair * 32u + l];
        uint32_t ql = is_hi ? (q >> 4) : (q & 0xFu);
        uint32_t qh = ((blk->qh[l] >> (pair * 2u + is_hi)) & 1u) << 4;
        return float(blk->d) * sc * float(ql | qh) - float(blk->dmin) * m;
    }
    if (emb_fmt == 2u) { // Q6_K
        const uint32_t n_blocks = hidden >> 8;
        const uint32_t bi = d >> 8;
        const uint32_t pos = d & 255u;
        const uint32_t h = pos >> 7;
        const uint32_t in_h = pos & 127u;
        const uint32_t quad = in_h >> 5;
        const uint32_t l = in_h & 31u;
        const uint32_t is = l >> 4;
        device const block_q6_K_raw* blk = (device const block_q6_K_raw*)raw + uint64_t(token_id) * n_blocks + bi;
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
        return float(blk->d) * sv * float(qv);
    }
    if (emb_fmt == 3u) { // Q8_0
        const uint32_t n_blocks = hidden >> 5;
        device const block_q8_0_raw* blk = (device const block_q8_0_raw*)raw + uint64_t(token_id) * n_blocks + (d >> 5);
        return float(blk->d) * float(blk->qs[d & 31u]);
    }
    if (emb_fmt == 4u) { // F16
        return float(((device const half*)raw)[uint64_t(token_id) * hidden + d]);
    }
    if (emb_fmt == 5u) { // BF16
        return q4e_bf16_to_f32(((device const uint16_t*)raw)[uint64_t(token_id) * hidden + d]);
    }
    return ((device const float*)raw)[uint64_t(token_id) * hidden + d];
}

// ----------------------------------------------------------------------------
// 1. TOKEN EMBEDDING + 4-STREAM HC INIT (supports Q4_K/Q5_K/Q6_K/Q8_0/F16/BF16/F32 -> res_hc[4, 2048] FP32)
//    Keeping res_hc in FP32 (only 32 KB!) guarantees zero precision drift across 40 layers!
// ----------------------------------------------------------------------------
kernel void q4e_embed_hc_init_q4k(
    device const uint8_t* W        [[buffer(0)]],
    device float*         res_hc   [[buffer(1)]], // [4 * 2048]
    constant uint32_t&    token_id [[buffer(2)]],
    constant uint32_t&    hidden   [[buffer(3)]],
    constant uint32_t&    emb_fmt  [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= hidden) return;
    float v = q4e_embed_elem(W, emb_fmt, token_id, hidden, tid);
    res_hc[0u * hidden + tid] = v;
    res_hc[1u * hidden + tid] = v;
    res_hc[2u * hidden + tid] = v;
    res_hc[3u * hidden + tid] = v;
}

// ----------------------------------------------------------------------------
// 2. HYPER-CONNECTION KERNELS (4 parallel residual streams, FP32)
// ----------------------------------------------------------------------------
// 2A. Grouped per-stream RMSNorm: grid=(4,1,1), TG=(256,1,1)
kernel void q4e_hc_norm(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* res_hc [[buffer(0)]], // [4, 2048]
    device const float* w_norm [[buffer(1)]], // [4, 2048]
    device float*       xn     [[buffer(2)]], // [4, 2048]
    constant float&     eps    [[buffer(3)]],
    uint stream_id [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint sg_id     [[simdgroup_index_in_threadgroup]],
    uint lane      [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float sg_sum[8];
    const uint32_t off = stream_id * 2048u;
    float ss = 0.0f;
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float v = res_hc[off + i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) sg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lane < 8u) ? sg_sum[lane] : 0.0f);
        if (lane == 0) sg_sum[0] = rsqrt(tot / 2048.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        xn[off + i] = res_hc[off + i] * inv * w_norm[off + i];
    }
}

// 2B. Fused HC Gate & Stream Mean: cur[d] = 0.25 * sum_{s=0..3} xn[s,d] * sigmoid(gate[s,d])
//     Grid: (2048/256 = 8, 1, 1), TG: (256, 1, 1)
kernel void q4e_hc_gate_mix(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* xn   [[buffer(0)]], // [4, 2048]
    device const float* gate [[buffer(1)]], // [4, 2048]
    device float*       cur  [[buffer(2)]], // [2048]
    uint tid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    if (tid >= 2048u) return;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) {
        uint32_t idx = s * 2048u + tid;
        float g = 1.0f / (1.0f + exp(-gate[idx]));
        acc = fma(xn[idx], g, acc);
    }
    cur[tid] = acc * 0.25f;
}

// 2C. Fused HC Combine: res_hc[s, d] += block_out[d] * (2.0 * sigmoid(inject[s]))
//     Grid: (8192/256 = 32, 1, 1), TG: (256, 1, 1)
kernel void q4e_hc_combine(
    device const ExpertTrapState* trap [[buffer(30)]],
    device float*       res_hc    [[buffer(0)]], // [4, 2048]
    device const float* block_out [[buffer(1)]], // [2048]
    device const float* inject    [[buffer(2)]], // [4] (stored at lo_inject + 256)
    uint tid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    if (tid >= 8192u) return;
    const uint32_t s = tid >> 11;       // 0..3
    const uint32_t d = tid & 2047u;     // 0..2047
    const float w = 2.0f / (1.0f + exp(-inject[s]));
    res_hc[tid] = fma(block_out[d], w, res_hc[tid]);
}

// ----------------------------------------------------------------------------
// 3. GENERAL HIGH-SPEED Q4_K & Q6_K GEMV (FP32 activations -> FP32 output!)
//    Note: FP32 activations are tiny (2048-8192 floats = 8-32 KB, 100% L1 resident!)
//    and prevent FP16 overflow/underflow across 40 hybrid DeltaNet + HC layers!
// ----------------------------------------------------------------------------
kernel void q4e_gemv_q4k_f32(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q4_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Q4eGemvParams&      p [[buffer(3)]],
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
        const float4 x_lo = *(device const float4*)(x + xb);
        const float4 x_hi = *(device const float4*)(x + xb + 32u);
        const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
        const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

        a0 += dot_q4k_blk(w0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        a1 += dot_q4k_blk(w1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        a2 += dot_q4k_blk(w2 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        a3 += dot_q4k_blk(w3 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
    }

    a0 = simd_sum(a0) * p.scale;
    a1 = simd_sum(a1) * p.scale;
    a2 = simd_sum(a2) * p.scale;
    a3 = simd_sum(a3) * p.scale;
    if (lane == 0) {
        bool silu_lo = (p.flags & 1u) != 0u;
        auto post = [&](uint32_t r, float v) {
            return (silu_lo && r < 256u) ? (v / (1.0f + exp(-v))) : v;
        };
        y[r0] = post(r0, a0);
        if (row_base + 1u < p.N) y[r1] = post(r1, a1);
        if (row_base + 2u < p.N) y[r2] = post(r2, a2);
        if (row_base + 3u < p.N) y[r3] = post(r3, a3);
    }
}

// High-Speed Q5_K GEMV (FP32 activations -> FP32 output, K % 256 == 0)
kernel void q4e_gemv_q5k_f32(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q5_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Q4eGemvParams&      p [[buffer(3)]],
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
        const float4 x_lo = *(device const float4*)(x + xb);
        const float4 x_hi = *(device const float4*)(x + xb + 32u);
        const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
        const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

        a0 += dot_q5k_blk(w0 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        a1 += dot_q5k_blk(w1 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        a2 += dot_q5k_blk(w2 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        a3 += dot_q5k_blk(w3 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
    }

    a0 = simd_sum(a0) * p.scale;
    a1 = simd_sum(a1) * p.scale;
    a2 = simd_sum(a2) * p.scale;
    a3 = simd_sum(a3) * p.scale;
    if (lane == 0u) {
        bool silu_lo = (p.flags & 1u) != 0u;
        auto post = [&](uint32_t r, float v) {
            return (silu_lo && r < 256u) ? (v / (1.0f + exp(-v))) : v;
        };
        y[r0] = post(r0, a0);
        if (row_base + 1u < p.N) y[r1] = post(r1, a1);
        if (row_base + 2u < p.N) y[r2] = post(r2, a2);
        if (row_base + 3u < p.N) y[r3] = post(r3, a3);
    }
}

// High-Speed Zero-Copy Q8_0 GEMV (FP32 activations -> FP32 output, K % 32 == 0, 4-block vectorized!)
kernel void q4e_gemv_q8_0_f32(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q8_0_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Q4eGemvParams&      p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t n_blocks = p.K >> 5;
    const uint32_t n_vec    = n_blocks & ~3u;
    const uint32_t b_sub    = lane >> 3;
    const uint32_t e_sub    = (lane & 7u) << 2;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const block_q8_0_raw* w0 = W + uint64_t(r0) * n_blocks;
    device const block_q8_0_raw* w1 = W + uint64_t(r1) * n_blocks;
    device const block_q8_0_raw* w2 = W + uint64_t(r2) * n_blocks;
    device const block_q8_0_raw* w3 = W + uint64_t(r3) * n_blocks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t bi = 0u; bi < n_vec; bi += 4u) {
        const uint32_t bidx = bi + b_sub;
        const float4 xv = *(device const float4*)(x + (bidx << 5) + e_sub);
        a0 += dot_q8_0_4(w0 + bidx, e_sub, xv);
        a1 += dot_q8_0_4(w1 + bidx, e_sub, xv);
        a2 += dot_q8_0_4(w2 + bidx, e_sub, xv);
        a3 += dot_q8_0_4(w3 + bidx, e_sub, xv);
    }
    for (uint32_t bi = n_vec; bi < n_blocks; ++bi) {
        const float xv = x[(bi << 5) + lane];
        a0 = fma(float(w0[bi].d) * float(w0[bi].qs[lane]), xv, a0);
        a1 = fma(float(w1[bi].d) * float(w1[bi].qs[lane]), xv, a1);
        a2 = fma(float(w2[bi].d) * float(w2[bi].qs[lane]), xv, a2);
        a3 = fma(float(w3[bi].d) * float(w3[bi].qs[lane]), xv, a3);
    }

    a0 = simd_sum(a0) * p.scale;
    a1 = simd_sum(a1) * p.scale;
    a2 = simd_sum(a2) * p.scale;
    a3 = simd_sum(a3) * p.scale;
    if (lane == 0u) {
        bool silu_lo = (p.flags & 1u) != 0u;
        auto post = [&](uint32_t r, float v) {
            return (silu_lo && r < 256u) ? (v / (1.0f + exp(-v))) : v;
        };
        y[r0] = post(r0, a0);
        if (row_base + 1u < p.N) y[r1] = post(r1, a1);
        if (row_base + 2u < p.N) y[r2] = post(r2, a2);
        if (row_base + 3u < p.N) y[r3] = post(r3, a3);
    }
}

kernel void q4e_gemv_q6k_f32(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q6_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Q4eGemvParams&      p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    // 4 SGs (128 threads) x 2 rows/SG = 8 rows/TG -> halved register pressure, higher occupancy on M4 Pro!
    const uint32_t row_base = (tg_id * 4u + sg_id) * 2u;
    if (row_base >= p.N) return;

    const uint32_t n_blocks = p.K >> 8;
    const uint32_t is = lane >> 4;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);

    device const block_q6_K_raw* w0 = W + uint64_t(r0) * n_blocks;
    device const block_q6_K_raw* w1 = W + uint64_t(r1) * n_blocks;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        const uint32_t xb = (bi << 8) + lane;
        const float x0 = x[xb + 0u],   x1 = x[xb + 32u];
        const float x2 = x[xb + 64u],  x3 = x[xb + 96u];
        const float x4 = x[xb + 128u], x5 = x[xb + 160u];
        const float x6 = x[xb + 192u], x7 = x[xb + 224u];

        a0 += dot_q6k_blk(w0 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        a1 += dot_q6k_blk(w1 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
    }

    a0 = simd_sum(a0) * p.scale;
    a1 = simd_sum(a1) * p.scale;
    if (lane == 0u) {
        bool silu_lo = (p.flags & 1u) != 0u;
        auto post = [&](uint32_t r, float v) {
            return (silu_lo && r < 256u) ? (v / (1.0f + exp(-v))) : v;
        };
        y[r0] = post(r0, a0);
        if (row_base + 1u < p.N) y[r1] = post(r1, a1);
    }
}

// Lossless Swizzled Q4_32 GEMV (FP32 activations -> FP32 output, ~230 GB/s!)
inline float dot_q4_8_f32(uint32_t w, float s, float b, float4 x0, float4 x1, float xsum) {
    float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu),
                       float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
    float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                       float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
    return fma(s, dot(q0, x0) + dot(q1, x1), b * xsum);
}

kernel void q4e_gemv_q4_32_f32(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint32_t* qs [[buffer(0)]],
    device const half2*    pr [[buffer(1)]],
    device const float*    x  [[buffer(2)]],
    device float*          y  [[buffer(3)]],
    constant Q4eGemvParams& p [[buffer(4)]],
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
    const uint32_t g_in_sb  = lane >> 2;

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
        const float4 x0 = *(device const float4*)(x + x_off);
        const float4 x1 = *(device const float4*)(x + x_off + 4);
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        const uint32_t w_off = (sb << 5) + lane;
        const uint32_t g_off = (sb << 3) + g_in_sb;
        const half2 s0 = p0[g_off], s1 = p1[g_off], s2 = p2[g_off], s3 = p3[g_off];

        a0 += dot_q4_8_f32(q0[w_off], float(s0.x), float(s0.y), x0, x1, xsum);
        a1 += dot_q4_8_f32(q1[w_off], float(s1.x), float(s1.y), x0, x1, xsum);
        a2 += dot_q4_8_f32(q2[w_off], float(s2.x), float(s2.y), x0, x1, xsum);
        a3 += dot_q4_8_f32(q3[w_off], float(s3.x), float(s3.y), x0, x1, xsum);
    }

    a0 = simd_sum(a0) * p.scale;
    a1 = simd_sum(a1) * p.scale;
    a2 = simd_sum(a2) * p.scale;
    a3 = simd_sum(a3) * p.scale;
    if (lane == 0) {
        bool silu_lo = (p.flags & 1u) != 0u;
        auto post = [&](uint32_t r, float v) {
            return (silu_lo && r < 256u) ? (v / (1.0f + exp(-v))) : v;
        };
        y[r0] = post(r0, a0);
        if (row_base + 1u < p.N) y[r1] = post(r1, a1);
        if (row_base + 2u < p.N) y[r2] = post(r2, a2);
        if (row_base + 3u < p.N) y[r3] = post(r3, a3);
    }
}

// ----------------------------------------------------------------------------
// 4. PER-LAYER N-GRAM EMBEDDING (PLE, layer 1 only!)
//    Fuses: per-stream norm(key, query) -> signed-sqrt gate -> gated = value*gate
//           -> per-stream norm_conv -> dilated causal conv1d (k=4, d=3) -> silu -> res_hc += gated + conv
//    Grid: (4, 1, 1) (1 TG per HC stream!), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void q4e_ple_fuse(
    device const ExpertTrapState* trap [[buffer(30)]],
    device float*        res_hc      [[buffer(0)]], // [4, 2048]
    device const float*  ple_key     [[buffer(1)]], // [4, 2048]
    device const float*  ple_val     [[buffer(2)]], // [2048]
    device const float*  norm_key    [[buffer(3)]], // [4, 2048]
    device const float*  norm_query  [[buffer(4)]], // [4, 2048]
    device const float*  norm_conv   [[buffer(5)]], // [4, 2048]
    device const float*  conv_w      [[buffer(6)]], // [8192, 4] (FP32 converted from F16/BF16/F32)
    device float*        conv_hist   [[buffer(7)]], // [9, 8192] (ring history: hist[0..8], 0=oldest, 8=prev)
    constant float&      eps         [[buffer(8)]],
    uint stream_id [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint sg_id     [[simdgroup_index_in_threadgroup]],
    uint lane      [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float sg_k[8], sg_q[8], sg_dot[8], sg_c[8];
    const uint32_t off = stream_id * 2048u;

    // Step 1: RMSNorm denominators for key and query on this HC stream
    float ssk = 0.0f, ssq = 0.0f;
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float kv = ple_key[off + i];
        float qv = res_hc[off + i];
        ssk = fma(kv, kv, ssk);
        ssq = fma(qv, qv, ssq);
    }
    ssk = simd_sum(ssk); ssq = simd_sum(ssq);
    if (lane == 0) { sg_k[sg_id] = ssk; sg_q[sg_id] = ssq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tk = simd_sum((lane < 8u) ? sg_k[lane] : 0.0f);
        float tq = simd_sum((lane < 8u) ? sg_q[lane] : 0.0f);
        if (lane == 0) {
            sg_k[0] = rsqrt(tk / 2048.0f + eps);
            sg_q[0] = rsqrt(tq / 2048.0f + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_k = sg_k[0];
    const float inv_q = sg_q[0];

    // Step 2: Per-stream dot(normed_key, normed_query) / sqrt(2048) -> signed sqrt -> sigmoid gate
    float ldot = 0.0f;
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float kn = ple_key[off + i] * inv_k * norm_key[off + i];
        float qn = res_hc[off + i] * inv_q * norm_query[off + i];
        ldot = fma(kn, qn, ldot);
    }
    ldot = simd_sum(ldot);
    if (lane == 0) sg_dot[sg_id] = ldot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float td = simd_sum((lane < 8u) ? sg_dot[lane] : 0.0f);
        if (lane == 0) {
            float s = td * 0.0220970869f; // 1 / sqrt(2048)
            float mag = sqrt(max(abs(s), 1e-6f));
            float signed_mag = (s > 0.0f) ? mag : ((s < 0.0f) ? -mag : 0.0f);
            sg_dot[0] = 1.0f / (1.0f + exp(-signed_mag));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = sg_dot[0];

    // Step 3: RMSNorm denominator for gated = ple_val * gate
    float ssc = 0.0f;
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float gv = ple_val[i] * gate;
        ssc = fma(gv, gv, ssc);
    }
    ssc = simd_sum(ssc);
    if (lane == 0) sg_c[sg_id] = ssc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tc = simd_sum((lane < 8u) ? sg_c[lane] : 0.0f);
        if (lane == 0) sg_c[0] = rsqrt(tc / 2048.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_c = sg_c[0];

    // Step 4: Dilated causal conv1d (kern=4, dilation=3, hist=9: indices 0, 3, 6, cur) + silu + residual add!
    // History layout: conv_hist[slot * 8192 + c], slot 0 = t-9, slot 3 = t-6, slot 6 = t-3, slot 8 = t-1
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        const uint32_t c = off + i;
        const float gv = ple_val[i] * gate;
        const float xn = gv * inv_c * norm_conv[c];

        const float h0 = conv_hist[0u * 8192u + c]; // t-9
        const float h3 = conv_hist[3u * 8192u + c]; // t-6
        const float h6 = conv_hist[6u * 8192u + c]; // t-3

        // Shift history left by 1 and write xn at slot 8
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            conv_hist[s * 8192u + c] = conv_hist[(s + 1u) * 8192u + c];
        }
        conv_hist[8u * 8192u + c] = xn;

        device const float* wc = conv_w + c * 4u;
        float cv = wc[0] * h0 + wc[1] * h3 + wc[2] * h6 + wc[3] * xn;
        float conv_out = cv / (1.0f + exp(-cv));
        res_hc[c] += gv + conv_out;
    }
}

// ----------------------------------------------------------------------------
// 5. GATED DELTANET LINEAR ATTENTION (30 layers!)
//    5A. Conv1D (k=4, 8192 ch) + SiLU + Beta/Gate prep
//        Grid: (8192/256 = 32, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void q4e_gdn_conv_silu(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* qkv_mixed [[buffer(0)]], // [8192] (first 8192 of qkvz[12288])
    device const float* conv_w    [[buffer(1)]], // [8192, 4] (ggml ne[0]=4, ne[1]=8192)
    device float*       conv_hist [[buffer(2)]], // [3, 8192] (slot 0=t-3, 1=t-2, 2=t-1)
    device float*       qkv_conv  [[buffer(3)]], // [8192] output
    device const float* ba_in     [[buffer(4)]], // [64] (beta[0..31], alpha[32..63])
    device const float* dt_bias   [[buffer(5)]], // [32]
    device const float* ssm_a     [[buffer(6)]], // [32]
    device float*       beta_out  [[buffer(7)]], // [32]
    device float*       gate_out  [[buffer(8)]], // [32]
    uint tid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    if (tid < 8192u) {
        const float x = qkv_mixed[tid];
        const float h0 = conv_hist[0u * 8192u + tid];
        const float h1 = conv_hist[1u * 8192u + tid];
        const float h2 = conv_hist[2u * 8192u + tid];
        conv_hist[0u * 8192u + tid] = h1;
        conv_hist[1u * 8192u + tid] = h2;
        conv_hist[2u * 8192u + tid] = x;

        device const float* w = conv_w + tid * 4u;
        float cv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
        qkv_conv[tid] = cv / (1.0f + exp(-cv));
    }
    if (tid < 32u) {
        beta_out[tid] = 1.0f / (1.0f + exp(-ba_in[tid]));
        float ab = ba_in[32u + tid] + dt_bias[tid];
        // numerically stable softplus(ab) = max(ab, 0) + log(1 + exp(-|ab|))
        float sp = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
        gate_out[tid] = sp * ssm_a[tid];
    }
}

// 5B. L2 Normalize q[16, 128] and k[16, 128] in place (32 TGs x 32 threads = 1 SG/head!)
kernel void q4e_gdn_l2norm_qk(
    device const ExpertTrapState* trap [[buffer(30)]],
    device float*   qkv_conv [[buffer(0)]], // q=[0..2047], k=[2048..4095]
    constant float& eps      [[buffer(1)]],
    uint head_id [[threadgroup_position_in_grid]], // 0..31 (0..15=q, 16..31=k)
    uint lane    [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    device float* v = qkv_conv + head_id * 128u;
    float4 x = *(device const float4*)(v + lane * 4u);
    float ss = simd_sum(dot(x, x));
    float inv = rsqrt(ss + eps);
    *(device float4*)(v + lane * 4u) = x * inv;
}

// 5C. MEGA-FUSED GATED DELTANET RECURRENCE + GATED RMSNORM!
//     Grid: (32, 1, 1) (1 TG per V-head hv=0..31), TG: (128, 1, 1) (1 thread per row j=0..127 of S[128,128]!)
//     - Loads q[hv % 16], k[hv % 16] into 1 KB threadgroup SRAM ONCE!
//     - Each thread j owns 1 full contiguous row S[hv][j][0..127] (float4 vectorized!).
//     - Computes decay, pred, delta, state update, out[j], RMSNorm(out)*ssm_norm*sigmoid(z) in ONE dispatch!
kernel void q4e_gdn_step_norm(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* qkv_conv  [[buffer(0)]], // q[16,128] | k[16,128] | v[32,128]
    device const float* z_gate    [[buffer(1)]], // [32, 128] (at qkvz + 8192)
    device const float* beta_in   [[buffer(2)]], // [32]
    device const float* gate_in   [[buffer(3)]], // [32]
    device const float* ssm_norm  [[buffer(4)]], // [128]
    device float*       ssm_state [[buffer(5)]], // [32, 128, 128] (row j = S[hv][j][0..127])
    device float*       out_buf   [[buffer(6)]], // [32, 128] = [4096]
    constant float&     eps       [[buffer(7)]],
    uint hv    [[threadgroup_position_in_grid]], // 0..31
    uint j     [[thread_index_in_threadgroup]],  // 0..127
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float q_s[128];
    threadgroup float k_s[128];
    threadgroup float sg_ss[4];

    const uint32_t hk = hv & 15u; // iq1 = iv1 % 16!
    q_s[j] = qkv_conv[hk * 128u + j];
    k_s[j] = qkv_conv[2048u + hk * 128u + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = exp(gate_in[hv]);
    const float beta  = beta_in[hv];
    const float vj    = qkv_conv[4096u + hv * 128u + j];
    device float4* s_row = (device float4*)(ssm_state + (uint64_t(hv) * 128u + j) * 128u);

    // Pass 1 (READ-ONLY!): compute dot(S[j][:], k[:]) and multiply scalar by decay!
    // Eliminates redundant 60 MB/tok DRAM write of decayed S across 30 layers!
    float pred = 0.0f;
    #pragma unroll
    for (uint32_t c = 0; c < 32u; ++c) {
        float4 sv = s_row[c];
        float4 kv = *(threadgroup const float4*)(k_s + c * 4u);
        pred += dot(sv, kv);
    }
    pred *= decay;

    // Pass 2 (SINGLE WRITE!): S_new[j][:] = S[j][:] * decay + delta_j * k[:], dot with q[:] simultaneously!
    const float delta_j = (vj - pred) * beta;
    float out_j = 0.0f;
    #pragma unroll
    for (uint32_t c = 0; c < 32u; ++c) {
        float4 kv = *(threadgroup const float4*)(k_s + c * 4u);
        float4 qv = *(threadgroup const float4*)(q_s + c * 4u);
        float4 sv = fma(kv, delta_j, s_row[c] * decay);
        s_row[c] = sv;
        out_j += dot(sv, qv);
    }
    // scale = 1 / sqrt(128) = 0.08838834764831845
    out_j *= 0.08838834764831845f;

    // Pass 3: Gated RMSNorm right inside this threadgroup! (sigmoid(z), NOT silu!)
    float ss = simd_sum(out_j * out_j);
    if (lane == 0) sg_ss[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lane < 4u) ? sg_ss[lane] : 0.0f);
        if (lane == 0) sg_ss[0] = rsqrt(tot / 128.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float z = z_gate[hv * 128u + j];
    const float zg = 1.0f / (1.0f + exp(-z));
    out_buf[hv * 128u + j] = out_j * sg_ss[0] * ssm_norm[j] * zg;
}

// ----------------------------------------------------------------------------
// 6. FULL / QSA ATTENTION KERNELS (10 layers, H=16/2, D=256, IMRoPE=64)
//    6A. Extract Q from interleaved [Q(256), gate(256)], Q/K RMSNorm, IMRoPE, write FP16 KV Cache
//        Grid: (16 + 2 = 18, 1, 1), TG: (32, 1, 1)
// ----------------------------------------------------------------------------
kernel void q4e_attn_qknorm_rope_kv(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* Qfull    [[buffer(0)]], // [16, 512] interleaved [Q(256) | gate(256)]
    device const float* K_in     [[buffer(1)]], // [2, 256]
    device const float* V_in     [[buffer(2)]], // [2, 256]
    device const float* q_norm_w [[buffer(3)]], // [256]
    device const float* k_norm_w [[buffer(4)]], // [256]
    device half*        Q_out    [[buffer(5)]], // [16, 256] FP16
    device half*        K_cache  [[buffer(6)]], // [2, max_seq, 256] FP16
    device half*        V_cache  [[buffer(7)]], // [2, max_seq, 256] FP16
    constant Q4eRopeParams& p    [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t D = p.head_dim;       // 256
    const uint32_t R = p.rope_dim;       // 64
    const uint32_t half_r = R >> 1;      // 32

    if (tg_id < p.n_heads) {
        device const float* qsrc = Qfull + uint64_t(tg_id) * (D * 2u);
        device half* qdst = Q_out + uint64_t(tg_id) * D;
        float ss = 0.0f;
        for (uint32_t d = lane; d < D; d += 32u) { float v = qsrc[d]; ss = fma(v, v, ss); }
        float inv = rsqrt(simd_sum(ss) / float(D) + p.eps);

        // NeoX / IMRoPE (text: t==h==w==pos -> standard split-half on [0..63])
        if (lane < half_r) {
            float v0 = qsrc[lane]          * inv * q_norm_w[lane];
            float v1 = qsrc[lane + half_r] * inv * q_norm_w[lane + half_r];
            float theta = float(p.pos) * pow(p.freq_base, -2.0f * float(lane) / float(R));
            float c = cos(theta), s = sin(theta);
            qdst[lane]          = half(v0 * c - v1 * s);
            qdst[lane + half_r] = half(v0 * s + v1 * c);
        }
        for (uint32_t d = R + lane; d < D; d += 32u) {
            qdst[d] = half(qsrc[d] * inv * q_norm_w[d]);
        }
    } else {
        const uint32_t kh = tg_id - p.n_heads;
        if (kh >= p.n_kv_heads) return;
        device const float* ksrc = K_in + uint64_t(kh) * D;
        device const float* vsrc = V_in + uint64_t(kh) * D;
        const uint64_t coff = (uint64_t(kh) * p.max_seq + p.pos) * D;
        device half* kc = K_cache + coff;
        device half* vc = V_cache + coff;

        float ss = 0.0f;
        for (uint32_t d = lane; d < D; d += 32u) { float v = ksrc[d]; ss = fma(v, v, ss); }
        float inv = rsqrt(simd_sum(ss) / float(D) + p.eps);

        if (lane < half_r) {
            float v0 = ksrc[lane]          * inv * k_norm_w[lane];
            float v1 = ksrc[lane + half_r] * inv * k_norm_w[lane + half_r];
            float theta = float(p.pos) * pow(p.freq_base, -2.0f * float(lane) / float(R));
            float c = cos(theta), s = sin(theta);
            kc[lane]          = half(v0 * c - v1 * s);
            kc[lane + half_r] = half(v0 * s + v1 * c);
        }
        for (uint32_t d = R + lane; d < D; d += 32u) {
            kc[d] = half(ksrc[d] * inv * k_norm_w[d]);
        }
        for (uint32_t d = lane; d < D; d += 32u) {
            vc[d] = half(vsrc[d]);
        }
    }
}

// 6B. Split-K GQA Flash Decoding (D=256, H=16/2 -> gqa=8, 1 TG = 8 SGs = 256 threads)
kernel void q4e_flash_decode_d256(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*  Q          [[buffer(0)]],
    device const half*  K_cache    [[buffer(1)]],
    device const half*  V_cache    [[buffer(2)]],
    device float*       partial_o  [[buffer(3)]],
    device float2*      partial_ml [[buffer(4)]],
    constant Q4eAttnParams& p      [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    constexpr uint32_t HEAD_DIM = 256u;
    constexpr uint32_t TILE_T = 8u;
    threadgroup half k_smem[TILE_T * HEAD_DIM];
    threadgroup half v_smem[TILE_T * HEAD_DIM];

    const uint32_t split_id = tg_id.x;
    const uint32_t kv_head  = tg_id.y;
    const uint32_t head_id  = kv_head * 8u + sg_id;

    const uint32_t chunk = (p.seq_len + p.split_k - 1u) / p.split_k;
    const uint32_t t_start = split_id * chunk;
    const uint32_t t_end   = min(t_start + chunk, p.seq_len);
    const uint32_t d_off   = lane * 8u;

    const float scale_log2e = p.scale * 1.4426950408889634f;
    float4 q0 = float4(*(device const half4*)(Q + uint64_t(head_id) * HEAD_DIM + d_off)) * scale_log2e;
    float4 q1 = float4(*(device const half4*)(Q + uint64_t(head_id) * HEAD_DIM + d_off + 4u)) * scale_log2e;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_i = -1e30f, l_i = 0.0f;

    const uint64_t kv_base = uint64_t(kv_head) * p.max_seq * HEAD_DIM;
    for (uint32_t t0 = t_start; t0 < t_end; t0 += TILE_T) {
        const uint32_t cur_t = min(TILE_T, t_end - t0);
        // 256 threads x 8 halfs = 2048 halfs = full TILE_T*256 tile in 1 load!
        for (uint32_t idx = tid * 4u; idx < TILE_T * HEAD_DIM; idx += 256u * 4u) {
            uint32_t lt = idx >> 8;
            uint32_t ld = idx & 255u;
            if (lt < cur_t) {
                uint64_t goff = kv_base + uint64_t(t0 + lt) * HEAD_DIM + ld;
                *(threadgroup half4*)(k_smem + idx) = *(device const half4*)(K_cache + goff);
                *(threadgroup half4*)(v_smem + idx) = *(device const half4*)(V_cache + goff);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t lt = 0; lt < cur_t; ++lt) {
            threadgroup const half* ks = k_smem + lt * HEAD_DIM + d_off;
            float score = simd_sum(dot(q0, float4(*(threadgroup const half4*)ks)) +
                                   dot(q1, float4(*(threadgroup const half4*)(ks + 4u))));
            float m_new = max(m_i, score);
            float alpha = exp2(m_i - m_new);
            float w = exp2(score - m_new);
            l_i = l_i * alpha + w;
            m_i = m_new;

            threadgroup const half* vs = v_smem + lt * HEAD_DIM + d_off;
            o0 = fma(float4(*(threadgroup const half4*)vs), w, o0 * alpha);
            o1 = fma(float4(*(threadgroup const half4*)(vs + 4u)), w, o1 * alpha);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint64_t poff = (uint64_t(head_id) * p.split_k + split_id) * HEAD_DIM + d_off;
    *(device float4*)(partial_o + poff)      = o0;
    *(device float4*)(partial_o + poff + 4u) = o1;
    if (lane == 0) partial_ml[uint64_t(head_id) * p.split_k + split_id] = float2(m_i, l_i);
}

// 6C. Reduce + Fused Attention Output Sigmoid Gate (reads gate from Qfull[h, 256..511]!)
kernel void q4e_flash_reduce_gated(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*  partial_o  [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device const float*  Qfull      [[buffer(2)]], // [16, 512]
    device float*        O_out      [[buffer(3)]], // [16, 256] = [4096] FP32
    constant Q4eAttnParams& p       [[buffer(4)]],
    uint head_id [[threadgroup_position_in_grid]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    if (head_id >= p.n_heads) return;
    float m_max = -1e30f;
    for (uint32_t s = 0; s < p.split_k; ++s) {
        m_max = max(m_max, partial_ml[uint64_t(head_id) * p.split_k + s].x);
    }
    device const float* gate_h = Qfull + uint64_t(head_id) * 512u + 256u;
    for (uint32_t d = lane; d < 256u; d += 32u) {
        float acc = 0.0f, l_sum = 0.0f;
        for (uint32_t s = 0; s < p.split_k; ++s) {
            float2 ml = partial_ml[uint64_t(head_id) * p.split_k + s];
            float w = (ml.y > 0.0f) ? exp2(ml.x - m_max) : 0.0f;
            l_sum += ml.y * w;
            acc = fma(partial_o[(uint64_t(head_id) * p.split_k + s) * 256u + d], w, acc);
        }
        float out_v = acc / max(l_sum, 1e-12f);
        float g = 1.0f / (1.0f + exp(-gate_h[d]));
        O_out[uint64_t(head_id) * 256u + d] = out_v * g;
    }
}

// ----------------------------------------------------------------------------
// 7. ZERO-CPU-SYNC 256-EXPERT MoE + SHARED EXPERT (all 40 layers!)
//    7A. Parallel Router Logits (F32 [2048, 256]) + Shared Expert Gate (F32 [2048])!
//        Grid: (33, 1, 1) (TG 0..31 -> 256 experts; TG 32 -> shared expert sigmoid gate!)
//        TG: (128, 1, 1) (4 SIMDgroups, 2 experts/SG = 8 experts/TG)
// ----------------------------------------------------------------------------
kernel void q4e_moe_router_logits(
    device const ExpertTrapState* trap [[buffer(30)]],
    constant uint32_t& n_experts [[buffer(5)]],
    device const float* x          [[buffer(0)]], // [2048]
    device const float* router_w   [[buffer(1)]], // [256, 2048] F32
    device const float* shexp_gw   [[buffer(2)]], // [2048] F32
    device float*       logits     [[buffer(3)]], // [256]
    device float*       shexp_gate [[buffer(4)]], // [1]
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    if (tg_id == (n_experts + 7u) / 8u) {
        if (sg_id != 0u) return;
        float acc = 0.0f;
        for (uint32_t k = lane * 4u; k < 2048u; k += 128u) {
            acc += dot(*(device const float4*)(x + k), *(device const float4*)(shexp_gw + k));
        }
        acc = simd_sum(acc);
        if (lane == 0u) shexp_gate[0] = 1.0f / (1.0f + exp(-acc));
        return;
    }
    const uint32_t e0 = (tg_id * 4u + sg_id) * 2u;
    if (e0 >= n_experts) return;
    const uint32_t e1 = e0 + 1u;
    device const float* w0 = router_w + uint64_t(e0) * 2048u;
    device const float* w1 = router_w + uint64_t(min(e1, n_experts - 1u)) * 2048u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t k = lane * 4u; k < 2048u; k += 128u) {
        float4 xv = *(device const float4*)(x + k);
        a0 += dot(xv, *(device const float4*)(w0 + k));
        if (e1 < n_experts) a1 += dot(xv, *(device const float4*)(w1 + k));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) { logits[e0] = a0; if (e1 < n_experts) logits[e1] = a1; }
}

// 7B. 32-Lane SIMD Top-8 + Softmax on GPU (zero CPU readback, NaN-safe!)
kernel void q4e_moe_router_topk(
    device ExpertTrapState* trap [[buffer(30)]],
    constant uint32_t& n_experts [[buffer(5)]],
    device const int32_t* slot_table [[buffer(6)]],
    constant uint32_t& layer_idx [[buffer(7)]],
    device ExpertStepSlotObs* step_obs [[buffer(8)]],
    device const float* logits     [[buffer(0)]],
    device uint32_t*    expert_ids [[buffer(1)]],
    device float*       expert_wts [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    float vals[8];
    uint32_t ids[8];
    float local_max = -1e30f;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        uint32_t idx = lane + j * 32u;
        ids[j] = idx;
        vals[j] = idx < n_experts ? logits[idx] : -1e30f;
        local_max = max(local_max, vals[j]);
    }
    const float global_max = simd_max(local_max);

    float chosen_w[8];
    float sum_w = 0.0f;
    for (uint32_t k = 0; k < 8u; ++k) {
        float best_v = -1e30f;
        uint32_t best_j = 0;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            if (vals[j] > best_v) { best_v = vals[j]; best_j = j; }
        }
        float win_v = simd_max(best_v);
        bool is_win = (best_v == win_v);
        uint32_t win_id = simd_min(is_win ? ids[best_j] : 0xFFFFFFFFu);
        if (is_win && ids[best_j] == win_id) vals[best_j] = -1e30f;

        uint32_t safe_id = (win_id < n_experts) ? win_id : 0u;
        float safe_v = (win_id < n_experts) ? win_v : global_max;
        if (lane == 0u) {
            expert_ids[k] = safe_id;
            float w = exp(safe_v - global_max);
            chosen_w[k] = w;
            sum_w += w;
        }
    }
    if (lane == 0u) {
        float inv = 1.0f / max(sum_w, 1e-12f);
        for (uint32_t k = 0; k < 8u; ++k) expert_wts[k] = chosen_w[k] * inv;
    }
    bool hit = true;
    if (lane == 0u) {
        hit = q4e_route_slots(expert_ids, expert_wts, slot_table, trap, step_obs, layer_idx, 1u);
    }
    const uint32_t all_hit = simd_broadcast(uint(hit), 0u);
    if (!all_hit) {
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0u) trap->tripped = 1u;
    }
}

// 7C. FUSED ROUTED + SHARED EXPERT GATE+UP+SWIGLU (Q4_K / Q5_K / Q6_K / Q8_0 Zero-Copy!)
//     Grid: (512/4 = 128, 9 or 8 or 1, 1), slot = slot_base + tg_id.y (0..7 routed, 8 shared!)
//     TG: (64, 1, 1) -> 2 SGs, 2 rows/SG = 4 rows/TG!
kernel void q4e_moe_gate_up_q4k(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          x          [[buffer(0)]], // [2048]
    device const block_q4_K_raw* gate_exps  [[buffer(1)]], // [256, 512, 8 blocks]
    device const block_q4_K_raw* up_exps    [[buffer(2)]], // [256, 512, 8 blocks]
    device const block_q4_K_raw* gate_sh    [[buffer(3)]], // [512, 8 blocks]
    device const block_q4_K_raw* up_sh      [[buffer(4)]], // [512, 8 blocks]
    device const uint32_t*       expert_ids [[buffer(5)]], // [8]
    device float*                act_out    [[buffer(6)]], // [9, 512] FP32
    constant uint32_t&           slot_base  [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t slot = slot_base + tg_id.y; // 0..7 routed, 8 shared
    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 2u;
    const uint32_t r1 = r0 + 1u;
    if (r0 >= 512u) return;

    device const block_q4_K_raw* wg_base = (slot < 8u) ? (gate_exps + uint64_t(expert_ids[slot]) * 512u * 8u) : gate_sh;
    device const block_q4_K_raw* wu_base = (slot < 8u) ? (up_exps   + uint64_t(expert_ids[slot]) * 512u * 8u) : up_sh;

    device const block_q4_K_raw* wg0 = wg_base + uint64_t(r0) * 8u;
    device const block_q4_K_raw* wg1 = wg_base + uint64_t(r1) * 8u;
    device const block_q4_K_raw* wu0 = wu_base + uint64_t(r0) * 8u;
    device const block_q4_K_raw* wu1 = wu_base + uint64_t(r1) * 8u;

    const uint32_t pair = lane >> 3;
    const uint32_t l4   = (lane & 7u) << 2;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint32_t bi = 0; bi < 8u; ++bi) {
        const uint32_t xb = (bi << 8) + (pair << 6) + l4;
        const float4 x_lo = *(device const float4*)(x + xb);
        const float4 x_hi = *(device const float4*)(x + xb + 32u);
        const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
        const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

        ga0 += dot_q4k_blk(wg0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        ga1 += dot_q4k_blk(wg1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        ua0 += dot_q4k_blk(wu0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        ua1 += dot_q4k_blk(wu1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
    }

    ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
    ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);
    if (lane == 0u) {
        device float* dst = act_out + uint64_t(slot) * 512u;
        dst[r0] = (ga0 / (1.0f + exp(-ga0))) * ua0;
        dst[r1] = (ga1 / (1.0f + exp(-ga1))) * ua1;
    }
}

kernel void q4e_moe_gate_up_q5k(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          x          [[buffer(0)]],
    device const block_q5_K_raw* gate_exps  [[buffer(1)]],
    device const block_q5_K_raw* up_exps    [[buffer(2)]],
    device const block_q5_K_raw* gate_sh    [[buffer(3)]],
    device const block_q5_K_raw* up_sh      [[buffer(4)]],
    device const uint32_t*       expert_ids [[buffer(5)]],
    device float*                act_out    [[buffer(6)]],
    constant uint32_t&           slot_base  [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t slot = slot_base + tg_id.y;
    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 2u;
    const uint32_t r1 = r0 + 1u;
    if (r0 >= 512u) return;

    device const block_q5_K_raw* wg_base = (slot < 8u) ? (gate_exps + uint64_t(expert_ids[slot]) * 512u * 8u) : gate_sh;
    device const block_q5_K_raw* wu_base = (slot < 8u) ? (up_exps   + uint64_t(expert_ids[slot]) * 512u * 8u) : up_sh;

    device const block_q5_K_raw* wg0 = wg_base + uint64_t(r0) * 8u;
    device const block_q5_K_raw* wg1 = wg_base + uint64_t(r1) * 8u;
    device const block_q5_K_raw* wu0 = wu_base + uint64_t(r0) * 8u;
    device const block_q5_K_raw* wu1 = wu_base + uint64_t(r1) * 8u;

    const uint32_t pair = lane >> 3;
    const uint32_t l4   = (lane & 7u) << 2;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint32_t bi = 0; bi < 8u; ++bi) {
        const uint32_t xb = (bi << 8) + (pair << 6) + l4;
        const float4 x_lo = *(device const float4*)(x + xb);
        const float4 x_hi = *(device const float4*)(x + xb + 32u);
        const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
        const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

        ga0 += dot_q5k_blk(wg0 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        ga1 += dot_q5k_blk(wg1 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        ua0 += dot_q5k_blk(wu0 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        ua1 += dot_q5k_blk(wu1 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
    }

    ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
    ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);
    if (lane == 0u) {
        device float* dst = act_out + uint64_t(slot) * 512u;
        dst[r0] = (ga0 / (1.0f + exp(-ga0))) * ua0;
        dst[r1] = (ga1 / (1.0f + exp(-ga1))) * ua1;
    }
}

kernel void q4e_moe_gate_up_q6k(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          x          [[buffer(0)]],
    device const block_q6_K_raw* gate_exps  [[buffer(1)]],
    device const block_q6_K_raw* up_exps    [[buffer(2)]],
    device const block_q6_K_raw* gate_sh    [[buffer(3)]],
    device const block_q6_K_raw* up_sh      [[buffer(4)]],
    device const uint32_t*       expert_ids [[buffer(5)]],
    device float*                act_out    [[buffer(6)]],
    constant uint32_t&           slot_base  [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t slot = slot_base + tg_id.y;
    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 2u;
    const uint32_t r1 = r0 + 1u;
    if (r0 >= 512u) return;

    device const block_q6_K_raw* wg_base = (slot < 8u) ? (gate_exps + uint64_t(expert_ids[slot]) * 512u * 8u) : gate_sh;
    device const block_q6_K_raw* wu_base = (slot < 8u) ? (up_exps   + uint64_t(expert_ids[slot]) * 512u * 8u) : up_sh;

    device const block_q6_K_raw* wg0 = wg_base + uint64_t(r0) * 8u;
    device const block_q6_K_raw* wg1 = wg_base + uint64_t(r1) * 8u;
    device const block_q6_K_raw* wu0 = wu_base + uint64_t(r0) * 8u;
    device const block_q6_K_raw* wu1 = wu_base + uint64_t(r1) * 8u;
    const uint32_t is = lane >> 4;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint32_t bi = 0; bi < 8u; ++bi) {
        const uint32_t xb = (bi << 8) + lane;
        const float x0 = x[xb + 0u],   x1 = x[xb + 32u];
        const float x2 = x[xb + 64u],  x3 = x[xb + 96u];
        const float x4 = x[xb + 128u], x5 = x[xb + 160u];
        const float x6 = x[xb + 192u], x7 = x[xb + 224u];

        ga0 += dot_q6k_blk(wg0 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        ga1 += dot_q6k_blk(wg1 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        ua0 += dot_q6k_blk(wu0 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        ua1 += dot_q6k_blk(wu1 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
    }

    ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
    ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);
    if (lane == 0u) {
        device float* dst = act_out + uint64_t(slot) * 512u;
        dst[r0] = (ga0 / (1.0f + exp(-ga0))) * ua0;
        dst[r1] = (ga1 / (1.0f + exp(-ga1))) * ua1;
    }
}

kernel void q4e_moe_gate_up_q8_0(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          x          [[buffer(0)]],
    device const block_q8_0_raw* gate_exps  [[buffer(1)]],
    device const block_q8_0_raw* up_exps    [[buffer(2)]],
    device const block_q8_0_raw* gate_sh    [[buffer(3)]],
    device const block_q8_0_raw* up_sh      [[buffer(4)]],
    device const uint32_t*       expert_ids [[buffer(5)]],
    device float*                act_out    [[buffer(6)]],
    constant uint32_t&           slot_base  [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t slot = slot_base + tg_id.y;
    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 2u;
    const uint32_t r1 = r0 + 1u;
    if (r0 >= 512u) return;

    device const block_q8_0_raw* wg_base = (slot < 8u) ? (gate_exps + uint64_t(expert_ids[slot]) * 512u * 64u) : gate_sh;
    device const block_q8_0_raw* wu_base = (slot < 8u) ? (up_exps   + uint64_t(expert_ids[slot]) * 512u * 64u) : up_sh;

    device const block_q8_0_raw* wg0 = wg_base + uint64_t(r0) * 64u;
    device const block_q8_0_raw* wg1 = wg_base + uint64_t(r1) * 64u;
    device const block_q8_0_raw* wu0 = wu_base + uint64_t(r0) * 64u;
    device const block_q8_0_raw* wu1 = wu_base + uint64_t(r1) * 64u;

    const uint32_t b_sub = lane >> 3;
    const uint32_t e_sub = (lane & 7u) << 2;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint32_t bi = 0u; bi < 64u; bi += 4u) {
        const uint32_t bidx = bi + b_sub;
        const float4 xv = *(device const float4*)(x + (bidx << 5) + e_sub);
        ga0 += dot_q8_0_4(wg0 + bidx, e_sub, xv);
        ga1 += dot_q8_0_4(wg1 + bidx, e_sub, xv);
        ua0 += dot_q8_0_4(wu0 + bidx, e_sub, xv);
        ua1 += dot_q8_0_4(wu1 + bidx, e_sub, xv);
    }

    ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
    ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);
    if (lane == 0u) {
        device float* dst = act_out + uint64_t(slot) * 512u;
        dst[r0] = (ga0 / (1.0f + exp(-ga0))) * ua0;
        dst[r1] = (ga1 / (1.0f + exp(-ga1))) * ua1;
    }
}

// Shared-expert slot 8 epilogue helper (supports any shexp_fmt: 0=Q4_K, 1=Q5_K, 2=Q6_K, 3=Q8_0)
inline void moe_down_add_shexp_m1(
    device const uint8_t* down_sh,
    uint32_t shexp_fmt,
    device const float* x,
    uint32_t r0,
    uint32_t lane,
    float w_scale,
    thread float& tot0, thread float& tot1, thread float& tot2, thread float& tot3
) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (shexp_fmt == 0u) { // Q4_K
        device const block_q4_K_raw* dbase = (device const block_q4_K_raw*)down_sh;
        const uint32_t pair = lane >> 3;
        const uint32_t l4   = (lane & 7u) << 2;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 2u; ++bi) {
            const uint32_t xb = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = *(device const float4*)(x + xb);
            const float4 x_hi = *(device const float4*)(x + xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            a0 += dot_q4k_blk(dbase + uint64_t(r0 + 0u) * 2u + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a1 += dot_q4k_blk(dbase + uint64_t(r0 + 1u) * 2u + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a2 += dot_q4k_blk(dbase + uint64_t(r0 + 2u) * 2u + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a3 += dot_q4k_blk(dbase + uint64_t(r0 + 3u) * 2u + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        }
    } else if (shexp_fmt == 1u) { // Q5_K
        device const block_q5_K_raw* dbase = (device const block_q5_K_raw*)down_sh;
        const uint32_t pair = lane >> 3;
        const uint32_t l4   = (lane & 7u) << 2;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 2u; ++bi) {
            const uint32_t xb = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = *(device const float4*)(x + xb);
            const float4 x_hi = *(device const float4*)(x + xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            a0 += dot_q5k_blk(dbase + uint64_t(r0 + 0u) * 2u + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            a1 += dot_q5k_blk(dbase + uint64_t(r0 + 1u) * 2u + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            a2 += dot_q5k_blk(dbase + uint64_t(r0 + 2u) * 2u + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            a3 += dot_q5k_blk(dbase + uint64_t(r0 + 3u) * 2u + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        }
    } else if (shexp_fmt == 2u) { // Q6_K
        device const block_q6_K_raw* dbase = (device const block_q6_K_raw*)down_sh;
        const uint32_t is = lane >> 4;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 2u; ++bi) {
            const uint32_t xb = (bi << 8) + lane;
            const float x0 = x[xb + 0u],   x1 = x[xb + 32u];
            const float x2 = x[xb + 64u],  x3 = x[xb + 96u];
            const float x4 = x[xb + 128u], x5 = x[xb + 160u];
            const float x6 = x[xb + 192u], x7 = x[xb + 224u];
            a0 += dot_q6k_blk(dbase + uint64_t(r0 + 0u) * 2u + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a1 += dot_q6k_blk(dbase + uint64_t(r0 + 1u) * 2u + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a2 += dot_q6k_blk(dbase + uint64_t(r0 + 2u) * 2u + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a3 += dot_q6k_blk(dbase + uint64_t(r0 + 3u) * 2u + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        }
    } else { // Q8_0
        device const block_q8_0_raw* dbase = (device const block_q8_0_raw*)down_sh;
        const uint32_t b_sub = lane >> 3;
        const uint32_t e_sub = (lane & 7u) << 2;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 16u; bi += 4u) {
            const uint32_t bidx = bi + b_sub;
            const float4 xv = *(device const float4*)(x + (bidx << 5) + e_sub);
            a0 += dot_q8_0_4(dbase + uint64_t(r0 + 0u) * 16u + bidx, e_sub, xv);
            a1 += dot_q8_0_4(dbase + uint64_t(r0 + 1u) * 16u + bidx, e_sub, xv);
            a2 += dot_q8_0_4(dbase + uint64_t(r0 + 2u) * 16u + bidx, e_sub, xv);
            a3 += dot_q8_0_4(dbase + uint64_t(r0 + 3u) * 16u + bidx, e_sub, xv);
        }
    }
    tot0 = fma(w_scale, a0, tot0);
    tot1 = fma(w_scale, a1, tot1);
    tot2 = fma(w_scale, a2, tot2);
    tot3 = fma(w_scale, a3, tot3);
}

// 7D. FUSED 8-ROUTED + 1-SHARED EXPERT DOWN + WEIGHTED REDUCTION (Q6_K / Q4_K / Q5_K / Q8_0 routed + any shared!)
//     Grid: (2048/8 = 256, 1, 1), TG: (64, 1, 1) -> 2 SGs x 4 rows = 8 rows/TG!
kernel void q4e_moe_down_reduce_q6k(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act        [[buffer(0)]], // [9, 512] FP32
    device const block_q6_K_raw* down_exps  [[buffer(1)]], // [256, 2048, 2 blocks]
    device const uint8_t*        down_sh    [[buffer(2)]], // [2048, any quant]
    device const uint32_t*       expert_ids [[buffer(3)]], // [8]
    device const float*          expert_wts [[buffer(4)]], // [8]
    device const float*          shexp_gate [[buffer(5)]], // [1]
    device float*                y_out      [[buffer(6)]], // [2048] FP32
    constant uint32_t&           shexp_fmt  [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t r0 = (tg_id * 2u + sg_id) * 4u;
    if (r0 >= 2048u) return;
    const uint32_t is = lane >> 4;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

    for (uint32_t slot = 0; slot < 8u; ++slot) {
        const float w_scale = expert_wts[slot];
        device const block_q6_K_raw* dbase = down_exps + uint64_t(expert_ids[slot]) * 2048u * 2u;
        device const float* x = act + uint64_t(slot) * 512u;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (uint32_t bi = 0; bi < 2u; ++bi) {
            const uint32_t xb = (bi << 8) + lane;
            const float x0 = x[xb + 0u],   x1 = x[xb + 32u];
            const float x2 = x[xb + 64u],  x3 = x[xb + 96u];
            const float x4 = x[xb + 128u], x5 = x[xb + 160u];
            const float x6 = x[xb + 192u], x7 = x[xb + 224u];

            a0 += dot_q6k_blk(dbase + uint64_t(r0 + 0u) * 2u + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a1 += dot_q6k_blk(dbase + uint64_t(r0 + 1u) * 2u + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a2 += dot_q6k_blk(dbase + uint64_t(r0 + 2u) * 2u + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a3 += dot_q6k_blk(dbase + uint64_t(r0 + 3u) * 2u + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        }
        tot0 = fma(w_scale, a0, tot0);
        tot1 = fma(w_scale, a1, tot1);
        tot2 = fma(w_scale, a2, tot2);
        tot3 = fma(w_scale, a3, tot3);
    }
    moe_down_add_shexp_m1(down_sh, shexp_fmt, act + 8u * 512u, r0, lane, shexp_gate[0], tot0, tot1, tot2, tot3);

    tot0 = simd_sum(tot0); tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2); tot3 = simd_sum(tot3);
    if (lane == 0u) {
        y_out[r0 + 0u] = tot0;
        y_out[r0 + 1u] = tot1;
        y_out[r0 + 2u] = tot2;
        y_out[r0 + 3u] = tot3;
    }
}

kernel void q4e_moe_down_reduce_q4k(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act        [[buffer(0)]],
    device const block_q4_K_raw* down_exps  [[buffer(1)]],
    device const uint8_t*        down_sh    [[buffer(2)]],
    device const uint32_t*       expert_ids [[buffer(3)]],
    device const float*          expert_wts [[buffer(4)]],
    device const float*          shexp_gate [[buffer(5)]],
    device float*                y_out      [[buffer(6)]],
    constant uint32_t&           shexp_fmt  [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t r0 = (tg_id * 2u + sg_id) * 4u;
    if (r0 >= 2048u) return;
    const uint32_t pair = lane >> 3;
    const uint32_t l4   = (lane & 7u) << 2;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

    for (uint32_t slot = 0; slot < 8u; ++slot) {
        const float w_scale = expert_wts[slot];
        device const block_q4_K_raw* dbase = down_exps + uint64_t(expert_ids[slot]) * 2048u * 2u;
        device const float* x = act + uint64_t(slot) * 512u;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (uint32_t bi = 0; bi < 2u; ++bi) {
            const uint32_t xb = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = *(device const float4*)(x + xb);
            const float4 x_hi = *(device const float4*)(x + xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

            a0 += dot_q4k_blk(dbase + uint64_t(r0 + 0u) * 2u + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a1 += dot_q4k_blk(dbase + uint64_t(r0 + 1u) * 2u + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a2 += dot_q4k_blk(dbase + uint64_t(r0 + 2u) * 2u + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a3 += dot_q4k_blk(dbase + uint64_t(r0 + 3u) * 2u + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        }
        tot0 = fma(w_scale, a0, tot0);
        tot1 = fma(w_scale, a1, tot1);
        tot2 = fma(w_scale, a2, tot2);
        tot3 = fma(w_scale, a3, tot3);
    }
    moe_down_add_shexp_m1(down_sh, shexp_fmt, act + 8u * 512u, r0, lane, shexp_gate[0], tot0, tot1, tot2, tot3);

    tot0 = simd_sum(tot0); tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2); tot3 = simd_sum(tot3);
    if (lane == 0u) {
        y_out[r0 + 0u] = tot0;
        y_out[r0 + 1u] = tot1;
        y_out[r0 + 2u] = tot2;
        y_out[r0 + 3u] = tot3;
    }
}

kernel void q4e_moe_down_reduce_q5k(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act        [[buffer(0)]],
    device const block_q5_K_raw* down_exps  [[buffer(1)]],
    device const uint8_t*        down_sh    [[buffer(2)]],
    device const uint32_t*       expert_ids [[buffer(3)]],
    device const float*          expert_wts [[buffer(4)]],
    device const float*          shexp_gate [[buffer(5)]],
    device float*                y_out      [[buffer(6)]],
    constant uint32_t&           shexp_fmt  [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t r0 = (tg_id * 2u + sg_id) * 4u;
    if (r0 >= 2048u) return;
    const uint32_t pair = lane >> 3;
    const uint32_t l4   = (lane & 7u) << 2;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

    for (uint32_t slot = 0; slot < 8u; ++slot) {
        const float w_scale = expert_wts[slot];
        device const block_q5_K_raw* dbase = down_exps + uint64_t(expert_ids[slot]) * 2048u * 2u;
        device const float* x = act + uint64_t(slot) * 512u;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (uint32_t bi = 0; bi < 2u; ++bi) {
            const uint32_t xb = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = *(device const float4*)(x + xb);
            const float4 x_hi = *(device const float4*)(x + xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

            a0 += dot_q5k_blk(dbase + uint64_t(r0 + 0u) * 2u + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            a1 += dot_q5k_blk(dbase + uint64_t(r0 + 1u) * 2u + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            a2 += dot_q5k_blk(dbase + uint64_t(r0 + 2u) * 2u + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            a3 += dot_q5k_blk(dbase + uint64_t(r0 + 3u) * 2u + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        }
        tot0 = fma(w_scale, a0, tot0);
        tot1 = fma(w_scale, a1, tot1);
        tot2 = fma(w_scale, a2, tot2);
        tot3 = fma(w_scale, a3, tot3);
    }
    moe_down_add_shexp_m1(down_sh, shexp_fmt, act + 8u * 512u, r0, lane, shexp_gate[0], tot0, tot1, tot2, tot3);

    tot0 = simd_sum(tot0); tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2); tot3 = simd_sum(tot3);
    if (lane == 0u) {
        y_out[r0 + 0u] = tot0;
        y_out[r0 + 1u] = tot1;
        y_out[r0 + 2u] = tot2;
        y_out[r0 + 3u] = tot3;
    }
}

kernel void q4e_moe_down_reduce_q8_0(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act        [[buffer(0)]],
    device const block_q8_0_raw* down_exps  [[buffer(1)]],
    device const uint8_t*        down_sh    [[buffer(2)]],
    device const uint32_t*       expert_ids [[buffer(3)]],
    device const float*          expert_wts [[buffer(4)]],
    device const float*          shexp_gate [[buffer(5)]],
    device float*                y_out      [[buffer(6)]],
    constant uint32_t&           shexp_fmt  [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t r0 = (tg_id * 2u + sg_id) * 4u;
    if (r0 >= 2048u) return;
    const uint32_t b_sub = lane >> 3;
    const uint32_t e_sub = (lane & 7u) << 2;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

    for (uint32_t slot = 0; slot < 8u; ++slot) {
        const float w_scale = expert_wts[slot];
        device const block_q8_0_raw* dbase = down_exps + uint64_t(expert_ids[slot]) * 2048u * 16u;
        device const float* x = act + uint64_t(slot) * 512u;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 16u; bi += 4u) {
            const uint32_t bidx = bi + b_sub;
            const float4 xv = *(device const float4*)(x + (bidx << 5) + e_sub);
            a0 += dot_q8_0_4(dbase + uint64_t(r0 + 0u) * 16u + bidx, e_sub, xv);
            a1 += dot_q8_0_4(dbase + uint64_t(r0 + 1u) * 16u + bidx, e_sub, xv);
            a2 += dot_q8_0_4(dbase + uint64_t(r0 + 2u) * 16u + bidx, e_sub, xv);
            a3 += dot_q8_0_4(dbase + uint64_t(r0 + 3u) * 16u + bidx, e_sub, xv);
        }
        tot0 = fma(w_scale, a0, tot0);
        tot1 = fma(w_scale, a1, tot1);
        tot2 = fma(w_scale, a2, tot2);
        tot3 = fma(w_scale, a3, tot3);
    }
    moe_down_add_shexp_m1(down_sh, shexp_fmt, act + 8u * 512u, r0, lane, shexp_gate[0], tot0, tot1, tot2, tot3);

    tot0 = simd_sum(tot0); tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2); tot3 = simd_sum(tot3);
    if (lane == 0u) {
        y_out[r0 + 0u] = tot0;
        y_out[r0 + 1u] = tot1;
        y_out[r0 + 2u] = tot2;
        y_out[r0 + 3u] = tot3;
    }
}

// ----------------------------------------------------------------------------
// 8. 2-STAGE GPU ARGMAX OVER FP32 LOGITS (vocab = 248,320)
// ----------------------------------------------------------------------------
kernel void q4e_argmax_stage1(
    device const float*  logits  [[buffer(0)]],
    device float*        blk_val [[buffer(1)]],
    device uint32_t*     blk_idx [[buffer(2)]],
    constant Q4eArgmaxParams& p  [[buffer(3)]],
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
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    float win_v = simd_max(best_v);
    uint32_t win_i = simd_min((best_v == win_v) ? best_i : 0xFFFFFFFFu);
    if (lane == 0u) { sg_val[sg_id] = win_v; sg_idx[sg_id] = win_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float v = (lane < 8u) ? sg_val[lane] : -1e30f;
        uint32_t idx = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
        float mv = simd_max(v);
        uint32_t mi = simd_min((v == mv) ? idx : 0xFFFFFFFFu);
        if (lane == 0u) {
            blk_val[tg_id] = mv;
            blk_idx[tg_id] = (mi < p.vocab_size) ? mi : 0u;
        }
    }
}

kernel void q4e_argmax_stage2(
    device const float*    blk_val [[buffer(0)]],
    device const uint32_t* blk_idx [[buffer(1)]],
    device uint32_t*       out_id  [[buffer(2)]],
    constant Q4eArgmaxParams& p    [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float best_v = -1e30f;
    uint32_t best_i = 0xFFFFFFFFu;
    for (uint32_t i = lane; i < p.num_groups; i += 32u) {
        float v = blk_val[i];
        uint32_t id = blk_idx[i];
        if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
    }
    float mv = simd_max(best_v);
    uint32_t mi = simd_min((best_v == mv) ? best_i : 0xFFFFFFFFu);
    if (lane == 0u) out_id[0] = (mi < p.vocab_size) ? mi : 0u;
}

// ----------------------------------------------------------------------------
// 9. NATIVE MTP (blk.40) PREP + SINGLE-WEIGHT-READ M=2 DUAL-TOKEN KERNELS
//    Enables 100% mathematically lossless greedy speculative decoding!
// ----------------------------------------------------------------------------

// 9A. Fused MTP Input Prep:
//     e_norm = rmsnorm(tok_embd[tok_id]) * enorm  (RMS over 2048)
//     h_norm = rmsnorm(h_trunk[8192])    * hnorm  (ONE RMS over all 8192!)
//     eh_in[s, 0..2047] = e_norm, eh_in[s, 2048..4095] = h_norm[s, :]  (s = 0..3)
//     Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void q4e_mtp_prep(
    device const uint8_t* tok_embd [[buffer(0)]],
    device const float*   h_trunk  [[buffer(1)]], // [8192]
    device const float*   enorm_w  [[buffer(2)]], // [2048]
    device const float*   hnorm_w  [[buffer(3)]], // [8192]
    device float*         eh_in    [[buffer(4)]], // [4, 4096]
    constant uint32_t&    token_id [[buffer(5)]],
    constant float&       eps      [[buffer(6)]],
    constant uint32_t&    emb_fmt  [[buffer(7)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float e_buf[2048];
    threadgroup float sg_e[8];
    threadgroup float sg_h[8];

    // 1. Dequantize token_embd[token_id] -> e_buf[2048] + compute e RMS
    float sse = 0.0f;
    for (uint32_t d = tid; d < 2048u; d += 256u) {
        float v = q4e_embed_elem(tok_embd, emb_fmt, token_id, 2048u, d);
        e_buf[d] = v;
        sse = fma(v, v, sse);
    }

    // 2. Compute ONE global RMS over all 8192 elements of h_trunk!
    float ssh = 0.0f;
    for (uint32_t d = tid; d < 8192u; d += 256u) {
        float hv = h_trunk[d];
        ssh = fma(hv, hv, ssh);
    }
    sse = simd_sum(sse);
    ssh = simd_sum(ssh);
    if (lane == 0u) { sg_e[sg_id] = sse; sg_h[sg_id] = ssh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float te = simd_sum((lane < 8u) ? sg_e[lane] : 0.0f);
        float th = simd_sum((lane < 8u) ? sg_h[lane] : 0.0f);
        if (lane == 0u) {
            sg_e[0] = rsqrt(te / 2048.0f + eps);
            sg_h[0] = rsqrt(th / 8192.0f + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_e = sg_e[0];
    const float inv_h = sg_h[0];

    // 3. Populate eh_in[s, 0..4095] for all 4 streams
    for (uint32_t d = tid; d < 2048u; d += 256u) {
        float en = e_buf[d] * inv_e * enorm_w[d];
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            eh_in[s * 4096u + d] = en;
            eh_in[s * 4096u + 2048u + d] = h_trunk[s * 2048u + d] * inv_h * hnorm_w[s * 2048u + d];
        }
    }
}

// 9B. Single-Weight-Read Dual-Token (M=2) Q4_32 / Q4_K / Q6_K GEMV!
//     Reads every weight block ONCE from DRAM, computes y[0, N] AND y[1, N] simultaneously!
kernel void q4e_gemv_q4_32_m2(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint32_t* qs [[buffer(0)]],
    device const half2*    pr [[buffer(1)]],
    device const float*    x  [[buffer(2)]], // [2, K]
    device float*          y  [[buffer(3)]], // [2, N]
    constant Q4eGemvParams& p [[buffer(4)]],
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
    const uint32_t g_in_sb  = lane >> 2;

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

    device const float* xA = x;
    device const float* xB = x + ((p.flags & 2u) ? 260u : p.K);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const uint32_t x_off = (sb << 8) + (lane << 3);
        const float4 xa0 = *(device const float4*)(xA + x_off);
        const float4 xa1 = *(device const float4*)(xA + x_off + 4);
        const float xsa  = (xa0.x + xa0.y + xa0.z + xa0.w) + (xa1.x + xa1.y + xa1.z + xa1.w);
        const float4 xb0 = *(device const float4*)(xB + x_off);
        const float4 xb1 = *(device const float4*)(xB + x_off + 4);
        const float xsb  = (xb0.x + xb0.y + xb0.z + xb0.w) + (xb1.x + xb1.y + xb1.z + xb1.w);

        const uint32_t w_off = (sb << 5) + lane;
        const uint32_t g_off = (sb << 3) + g_in_sb;
        const uint32_t w0 = q0[w_off], w1 = q1[w_off], w2 = q2[w_off], w3 = q3[w_off];
        const half2 s0 = p0[g_off], s1 = p1[g_off], s2 = p2[g_off], s3 = p3[g_off];

        a0 += dot_q4_8_f32(w0, float(s0.x), float(s0.y), xa0, xa1, xsa);
        a1 += dot_q4_8_f32(w1, float(s1.x), float(s1.y), xa0, xa1, xsa);
        a2 += dot_q4_8_f32(w2, float(s2.x), float(s2.y), xa0, xa1, xsa);
        a3 += dot_q4_8_f32(w3, float(s3.x), float(s3.y), xa0, xa1, xsa);

        b0 += dot_q4_8_f32(w0, float(s0.x), float(s0.y), xb0, xb1, xsb);
        b1 += dot_q4_8_f32(w1, float(s1.x), float(s1.y), xb0, xb1, xsb);
        b2 += dot_q4_8_f32(w2, float(s2.x), float(s2.y), xb0, xb1, xsb);
        b3 += dot_q4_8_f32(w3, float(s3.x), float(s3.y), xb0, xb1, xsb);
    }

    a0 = simd_sum(a0) * p.scale; a1 = simd_sum(a1) * p.scale;
    a2 = simd_sum(a2) * p.scale; a3 = simd_sum(a3) * p.scale;
    b0 = simd_sum(b0) * p.scale; b1 = simd_sum(b1) * p.scale;
    b2 = simd_sum(b2) * p.scale; b3 = simd_sum(b3) * p.scale;
    if (lane == 0u) {
        bool silu_lo = (p.flags & 1u) != 0u;
        auto post = [&](uint32_t r, float v) {
            return (silu_lo && r < 256u) ? (v / (1.0f + exp(-v))) : v;
        };
        y[r0] = post(r0, a0);
        y[p.N + r0] = post(r0, b0);
        if (row_base + 1u < p.N) { y[r1] = post(r1, a1); y[p.N + r1] = post(r1, b1); }
        if (row_base + 2u < p.N) { y[r2] = post(r2, a2); y[p.N + r2] = post(r2, b2); }
        if (row_base + 3u < p.N) { y[r3] = post(r3, a3); y[p.N + r3] = post(r3, b3); }
    }
}

inline void dot_q4k_blk_m2(device const block_q4_K_raw* blk, uint32_t lane, uint32_t pair,
                           float4 xa_lo, float4 xa_hi, float xsa_lo, float xsa_hi,
                           float4 xb_lo, float4 xb_hi, float xsb_lo, float xsb_hi,
                           thread float& out_a, thread float& out_b) {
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
    out_a += fma(dsl, dot(ql, xa_lo), -(dml * xsa_lo)) + fma(dsh, dot(qh, xa_hi), -(dmh * xsa_hi));
    out_b += fma(dsl, dot(ql, xb_lo), -(dml * xsb_lo)) + fma(dsh, dot(qh, xb_hi), -(dmh * xsb_hi));
}

kernel void q4e_gemv_q4k_m2(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q4_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [2, K]
    device float*                y [[buffer(2)]], // [2, N]
    constant Q4eGemvParams&      p [[buffer(3)]],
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
    device const float* xA = x;
    device const float* xB = x + ((p.flags & 2u) ? 260u : p.K);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        const uint32_t xb = (bi << 8) + (pair << 6) + l4;
        const float4 xa_lo = *(device const float4*)(xA + xb);
        const float4 xa_hi = *(device const float4*)(xA + xb + 32u);
        const float xsa_lo = xa_lo.x + xa_lo.y + xa_lo.z + xa_lo.w;
        const float xsa_hi = xa_hi.x + xa_hi.y + xa_hi.z + xa_hi.w;
        const float4 xb_lo = *(device const float4*)(xB + xb);
        const float4 xb_hi = *(device const float4*)(xB + xb + 32u);
        const float xsb_lo = xb_lo.x + xb_lo.y + xb_lo.z + xb_lo.w;
        const float xsb_hi = xb_hi.x + xb_hi.y + xb_hi.z + xb_hi.w;

        dot_q4k_blk_m2(w0 + bi, lane, pair, xa_lo, xa_hi, xsa_lo, xsa_hi, xb_lo, xb_hi, xsb_lo, xsb_hi, a0, b0);
        dot_q4k_blk_m2(w1 + bi, lane, pair, xa_lo, xa_hi, xsa_lo, xsa_hi, xb_lo, xb_hi, xsb_lo, xsb_hi, a1, b1);
        dot_q4k_blk_m2(w2 + bi, lane, pair, xa_lo, xa_hi, xsa_lo, xsa_hi, xb_lo, xb_hi, xsb_lo, xsb_hi, a2, b2);
        dot_q4k_blk_m2(w3 + bi, lane, pair, xa_lo, xa_hi, xsa_lo, xsa_hi, xb_lo, xb_hi, xsb_lo, xsb_hi, a3, b3);
    }

    a0 = simd_sum(a0) * p.scale; a1 = simd_sum(a1) * p.scale;
    a2 = simd_sum(a2) * p.scale; a3 = simd_sum(a3) * p.scale;
    b0 = simd_sum(b0) * p.scale; b1 = simd_sum(b1) * p.scale;
    b2 = simd_sum(b2) * p.scale; b3 = simd_sum(b3) * p.scale;
    if (lane == 0u) {
        bool silu_lo = (p.flags & 1u) != 0u;
        auto post = [&](uint32_t r, float v) {
            return (silu_lo && r < 256u) ? (v / (1.0f + exp(-v))) : v;
        };
        y[r0] = post(r0, a0); y[p.N + r0] = post(r0, b0);
        if (row_base + 1u < p.N) { y[r1] = post(r1, a1); y[p.N + r1] = post(r1, b1); }
        if (row_base + 2u < p.N) { y[r2] = post(r2, a2); y[p.N + r2] = post(r2, b2); }
        if (row_base + 3u < p.N) { y[r3] = post(r3, a3); y[p.N + r3] = post(r3, b3); }
    }
}

inline void dot_q6k_blk_m2(device const block_q6_K_raw* blk, uint32_t lane, uint32_t is,
                           const thread float* xa, const thread float* xb,
                           thread float& out_a, thread float& out_b) {
    const float d = float(blk->d);
    float sa = 0.0f, sb = 0.0f;
    {
        device const uint8_t* ql = blk->ql;
        device const uint8_t* qh = blk->qh;
        device const int8_t*  sc = blk->scales;
        uint8_t ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
        float w1 = float(sc[is + 0u]) * float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
        float w2 = float(sc[is + 2u]) * float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
        float w3 = float(sc[is + 4u]) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
        float w4 = float(sc[is + 6u]) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);
        sa += w1 * xa[0] + w2 * xa[1] + w3 * xa[2] + w4 * xa[3];
        sb += w1 * xb[0] + w2 * xb[1] + w3 * xb[2] + w4 * xb[3];
    }
    {
        device const uint8_t* ql = blk->ql + 64u;
        device const uint8_t* qh = blk->qh + 32u;
        device const int8_t*  sc = blk->scales + 8u;
        uint8_t ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
        float w1 = float(sc[is + 0u]) * float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
        float w2 = float(sc[is + 2u]) * float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
        float w3 = float(sc[is + 4u]) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
        float w4 = float(sc[is + 6u]) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);
        sa += w1 * xa[4] + w2 * xa[5] + w3 * xa[6] + w4 * xa[7];
        sb += w1 * xb[4] + w2 * xb[5] + w3 * xb[6] + w4 * xb[7];
    }
    out_a += d * sa;
    out_b += d * sb;
}

kernel void q4e_gemv_q6k_m2(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q6_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [2, K]
    device float*                y [[buffer(2)]], // [2, N]
    constant Q4eGemvParams&      p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    // 4 SGs (128 threads) x 2 rows/SG = 8 rows/TG -> halved register pressure on 398 MB LM Head & attn_qkv_gate!
    const uint32_t row_base = (tg_id * 4u + sg_id) * 2u;
    if (row_base >= p.N) return;

    const uint32_t n_blocks = p.K >> 8;
    const uint32_t is = lane >> 4;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);

    device const block_q6_K_raw* w0 = W + uint64_t(r0) * n_blocks;
    device const block_q6_K_raw* w1 = W + uint64_t(r1) * n_blocks;
    device const float* xA = x;
    device const float* xB = x + ((p.flags & 2u) ? 260u : p.K);

    float a0 = 0.0f, a1 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        const uint32_t xb = (bi << 8) + lane;
        float xa[8] = { xA[xb+0u], xA[xb+32u], xA[xb+64u], xA[xb+96u], xA[xb+128u], xA[xb+160u], xA[xb+192u], xA[xb+224u] };
        float xv[8] = { xB[xb+0u], xB[xb+32u], xB[xb+64u], xB[xb+96u], xB[xb+128u], xB[xb+160u], xB[xb+192u], xB[xb+224u] };
        dot_q6k_blk_m2(w0 + bi, lane, is, xa, xv, a0, b0);
        dot_q6k_blk_m2(w1 + bi, lane, is, xa, xv, a1, b1);
    }

    a0 = simd_sum(a0) * p.scale; a1 = simd_sum(a1) * p.scale;
    b0 = simd_sum(b0) * p.scale; b1 = simd_sum(b1) * p.scale;
    if (lane == 0u) {
        bool silu_lo = (p.flags & 1u) != 0u;
        auto post = [&](uint32_t r, float v) {
            return (silu_lo && r < 256u) ? (v / (1.0f + exp(-v))) : v;
        };
        y[r0] = post(r0, a0); y[p.N + r0] = post(r0, b0);
        if (row_base + 1u < p.N) { y[r1] = post(r1, a1); y[p.N + r1] = post(r1, b1); }
    }
}

inline void dot_q5k_blk_m2(device const block_q5_K_raw* blk, uint32_t lane, uint32_t pair, uint32_t l4,
                           float4 xa_lo, float4 xa_hi, float xsa_lo, float xsa_hi,
                           float4 xb_lo, float4 xb_hi, float xsb_lo, float xsb_hi,
                           thread float& out_a, thread float& out_b) {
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
    const uint32_t h4 = *(device const uint32_t*)(blk->qh + l4);
    const uint32_t q_lo = (q4 & 0x0F0F0F0Fu) | (((h4 >> (pair * 2u)) & 0x01010101u) << 4);
    const uint32_t q_hi = ((q4 >> 4) & 0x0F0F0F0Fu) | (((h4 >> (pair * 2u + 1u)) & 0x01010101u) << 4);
    const float4 ql = float4(float(q_lo & 0x1Fu), float((q_lo >> 8) & 0x1Fu),
                             float((q_lo >> 16) & 0x1Fu), float((q_lo >> 24) & 0x1Fu));
    const float4 qh = float4(float(q_hi & 0x1Fu), float((q_hi >> 8) & 0x1Fu),
                             float((q_hi >> 16) & 0x1Fu), float((q_hi >> 24) & 0x1Fu));
    out_a += fma(dsl, dot(ql, xa_lo), -(dml * xsa_lo)) + fma(dsh, dot(qh, xa_hi), -(dmh * xsa_hi));
    out_b += fma(dsl, dot(ql, xb_lo), -(dml * xsb_lo)) + fma(dsh, dot(qh, xb_hi), -(dmh * xsb_hi));
}

kernel void q4e_gemv_q5k_m2(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q5_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [2, x_stride]
    device float*                y [[buffer(2)]], // [2, N]
    constant Q4eGemvParams&      p [[buffer(3)]],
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
    device const float* xA = x;
    device const float* xB = x + ((p.flags & 2u) ? 260u : p.K);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        const uint32_t xb = (bi << 8) + (pair << 6) + l4;
        const float4 xa_lo = *(device const float4*)(xA + xb);
        const float4 xa_hi = *(device const float4*)(xA + xb + 32u);
        const float xsa_lo = xa_lo.x + xa_lo.y + xa_lo.z + xa_lo.w;
        const float xsa_hi = xa_hi.x + xa_hi.y + xa_hi.z + xa_hi.w;
        const float4 xb_lo = *(device const float4*)(xB + xb);
        const float4 xb_hi = *(device const float4*)(xB + xb + 32u);
        const float xsb_lo = xb_lo.x + xb_lo.y + xb_lo.z + xb_lo.w;
        const float xsb_hi = xb_hi.x + xb_hi.y + xb_hi.z + xb_hi.w;

        dot_q5k_blk_m2(w0 + bi, lane, pair, l4, xa_lo, xa_hi, xsa_lo, xsa_hi, xb_lo, xb_hi, xsb_lo, xsb_hi, a0, b0);
        dot_q5k_blk_m2(w1 + bi, lane, pair, l4, xa_lo, xa_hi, xsa_lo, xsa_hi, xb_lo, xb_hi, xsb_lo, xsb_hi, a1, b1);
        dot_q5k_blk_m2(w2 + bi, lane, pair, l4, xa_lo, xa_hi, xsa_lo, xsa_hi, xb_lo, xb_hi, xsb_lo, xsb_hi, a2, b2);
        dot_q5k_blk_m2(w3 + bi, lane, pair, l4, xa_lo, xa_hi, xsa_lo, xsa_hi, xb_lo, xb_hi, xsb_lo, xsb_hi, a3, b3);
    }

    a0 = simd_sum(a0) * p.scale; a1 = simd_sum(a1) * p.scale;
    a2 = simd_sum(a2) * p.scale; a3 = simd_sum(a3) * p.scale;
    b0 = simd_sum(b0) * p.scale; b1 = simd_sum(b1) * p.scale;
    b2 = simd_sum(b2) * p.scale; b3 = simd_sum(b3) * p.scale;
    if (lane == 0u) {
        bool silu_lo = (p.flags & 1u) != 0u;
        auto post = [&](uint32_t r, float v) {
            return (silu_lo && r < 256u) ? (v / (1.0f + exp(-v))) : v;
        };
        y[r0] = post(r0, a0); y[p.N + r0] = post(r0, b0);
        if (row_base + 1u < p.N) { y[r1] = post(r1, a1); y[p.N + r1] = post(r1, b1); }
        if (row_base + 2u < p.N) { y[r2] = post(r2, a2); y[p.N + r2] = post(r2, b2); }
        if (row_base + 3u < p.N) { y[r3] = post(r3, a3); y[p.N + r3] = post(r3, b3); }
    }
}

kernel void q4e_gemv_q8_0_m2(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q8_0_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [2, x_stride]
    device float*                y [[buffer(2)]], // [2, N]
    constant Q4eGemvParams&      p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = (tg_id * 2u + sg_id) * 4u;
    if (row_base >= p.N) return;

    const uint32_t n_blocks = p.K >> 5;
    const uint32_t n_vec    = n_blocks & ~3u;
    const uint32_t b_sub    = lane >> 3;
    const uint32_t e_sub    = (lane & 7u) << 2;

    const uint32_t r0 = row_base;
    const uint32_t r1 = min(row_base + 1u, p.N - 1u);
    const uint32_t r2 = min(row_base + 2u, p.N - 1u);
    const uint32_t r3 = min(row_base + 3u, p.N - 1u);

    device const block_q8_0_raw* w0 = W + uint64_t(r0) * n_blocks;
    device const block_q8_0_raw* w1 = W + uint64_t(r1) * n_blocks;
    device const block_q8_0_raw* w2 = W + uint64_t(r2) * n_blocks;
    device const block_q8_0_raw* w3 = W + uint64_t(r3) * n_blocks;
    device const float* xA = x;
    device const float* xB = x + ((p.flags & 2u) ? 260u : p.K);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint32_t bi = 0u; bi < n_vec; bi += 4u) {
        const uint32_t bidx = bi + b_sub;
        const uint32_t xoff = (bidx << 5) + e_sub;
        const float4 xa = *(device const float4*)(xA + xoff);
        const float4 xb = *(device const float4*)(xB + xoff);

        const float4 q0 = float4(char4(*(device const packed_char4*)(w0[bidx].qs + e_sub))) * float(w0[bidx].d);
        const float4 q1 = float4(char4(*(device const packed_char4*)(w1[bidx].qs + e_sub))) * float(w1[bidx].d);
        const float4 q2 = float4(char4(*(device const packed_char4*)(w2[bidx].qs + e_sub))) * float(w2[bidx].d);
        const float4 q3 = float4(char4(*(device const packed_char4*)(w3[bidx].qs + e_sub))) * float(w3[bidx].d);

        a0 += dot(q0, xa); a1 += dot(q1, xa); a2 += dot(q2, xa); a3 += dot(q3, xa);
        b0 += dot(q0, xb); b1 += dot(q1, xb); b2 += dot(q2, xb); b3 += dot(q3, xb);
    }
    for (uint32_t bi = n_vec; bi < n_blocks; ++bi) {
        const uint32_t xoff = (bi << 5) + lane;
        const float xa = xA[xoff], xb = xB[xoff];
        const float v0 = float(w0[bi].d) * float(w0[bi].qs[lane]);
        const float v1 = float(w1[bi].d) * float(w1[bi].qs[lane]);
        const float v2 = float(w2[bi].d) * float(w2[bi].qs[lane]);
        const float v3 = float(w3[bi].d) * float(w3[bi].qs[lane]);
        a0 = fma(v0, xa, a0); a1 = fma(v1, xa, a1); a2 = fma(v2, xa, a2); a3 = fma(v3, xa, a3);
        b0 = fma(v0, xb, b0); b1 = fma(v1, xb, b1); b2 = fma(v2, xb, b2); b3 = fma(v3, xb, b3);
    }

    a0 = simd_sum(a0) * p.scale; a1 = simd_sum(a1) * p.scale;
    a2 = simd_sum(a2) * p.scale; a3 = simd_sum(a3) * p.scale;
    b0 = simd_sum(b0) * p.scale; b1 = simd_sum(b1) * p.scale;
    b2 = simd_sum(b2) * p.scale; b3 = simd_sum(b3) * p.scale;
    if (lane == 0u) {
        bool silu_lo = (p.flags & 1u) != 0u;
        auto post = [&](uint32_t r, float v) {
            return (silu_lo && r < 256u) ? (v / (1.0f + exp(-v))) : v;
        };
        y[r0] = post(r0, a0); y[p.N + r0] = post(r0, b0);
        if (row_base + 1u < p.N) { y[r1] = post(r1, a1); y[p.N + r1] = post(r1, b1); }
        if (row_base + 2u < p.N) { y[r2] = post(r2, a2); y[p.N + r2] = post(r2, b2); }
        if (row_base + 3u < p.N) { y[r3] = post(r3, a3); y[p.N + r3] = post(r3, b3); }
    }
}

// 9C. Double-Buffered O(1)-Rollback PLE & Gated DeltaNet Kernels (read from src_hist/state, write to dst_hist/state!)
kernel void q4e_ple_fuse_db(
    device const ExpertTrapState* trap [[buffer(30)]],
    device float*        res_hc         [[buffer(0)]],
    device const float*  ple_key        [[buffer(1)]],
    device const float*  ple_val        [[buffer(2)]],
    device const float*  norm_key       [[buffer(3)]],
    device const float*  norm_query     [[buffer(4)]],
    device const float*  norm_conv      [[buffer(5)]],
    device const float*  conv_w         [[buffer(6)]],
    device const float*  conv_hist_in   [[buffer(7)]],
    device float*        conv_hist_out  [[buffer(8)]],
    constant float&      eps            [[buffer(9)]],
    uint stream_id [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint sg_id     [[simdgroup_index_in_threadgroup]],
    uint lane      [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float sg_k[8], sg_q[8], sg_dot[8], sg_c[8];
    const uint32_t off = stream_id * 2048u;

    float ssk = 0.0f, ssq = 0.0f;
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float kv = ple_key[off + i], qv = res_hc[off + i];
        ssk = fma(kv, kv, ssk); ssq = fma(qv, qv, ssq);
    }
    ssk = simd_sum(ssk); ssq = simd_sum(ssq);
    if (lane == 0) { sg_k[sg_id] = ssk; sg_q[sg_id] = ssq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tk = simd_sum((lane < 8u) ? sg_k[lane] : 0.0f);
        float tq = simd_sum((lane < 8u) ? sg_q[lane] : 0.0f);
        if (lane == 0) { sg_k[0] = rsqrt(tk / 2048.0f + eps); sg_q[0] = rsqrt(tq / 2048.0f + eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_k = sg_k[0], inv_q = sg_q[0];

    float ldot = 0.0f;
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        ldot = fma(ple_key[off + i] * inv_k * norm_key[off + i], res_hc[off + i] * inv_q * norm_query[off + i], ldot);
    }
    ldot = simd_sum(ldot);
    if (lane == 0) sg_dot[sg_id] = ldot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float td = simd_sum((lane < 8u) ? sg_dot[lane] : 0.0f);
        if (lane == 0) {
            float s = td * 0.0220970869f;
            float mag = sqrt(max(abs(s), 1e-6f));
            float signed_mag = (s > 0.0f) ? mag : ((s < 0.0f) ? -mag : 0.0f);
            sg_dot[0] = 1.0f / (1.0f + exp(-signed_mag));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = sg_dot[0];

    float ssc = 0.0f;
    for (uint32_t i = tid; i < 2048u; i += 256u) { float gv = ple_val[i] * gate; ssc = fma(gv, gv, ssc); }
    ssc = simd_sum(ssc);
    if (lane == 0) sg_c[sg_id] = ssc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tc = simd_sum((lane < 8u) ? sg_c[lane] : 0.0f);
        if (lane == 0) sg_c[0] = rsqrt(tc / 2048.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_c = sg_c[0];

    for (uint32_t i = tid; i < 2048u; i += 256u) {
        const uint32_t c = off + i;
        const float gv = ple_val[i] * gate;
        const float xn = gv * inv_c * norm_conv[c];
        const float h0 = conv_hist_in[0u * 8192u + c];
        const float h3 = conv_hist_in[3u * 8192u + c];
        const float h6 = conv_hist_in[6u * 8192u + c];
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            conv_hist_out[s * 8192u + c] = conv_hist_in[(s + 1u) * 8192u + c];
        }
        conv_hist_out[8u * 8192u + c] = xn;
        device const float* wc = conv_w + c * 4u;
        float cv = wc[0] * h0 + wc[1] * h3 + wc[2] * h6 + wc[3] * xn;
        res_hc[c] += gv + (cv / (1.0f + exp(-cv)));
    }
}

kernel void q4e_gdn_conv_silu_db(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* qkv_mixed     [[buffer(0)]],
    device const float* conv_w        [[buffer(1)]],
    device const float* conv_hist_in  [[buffer(2)]],
    device float*       conv_hist_out [[buffer(3)]],
    device float*       qkv_conv      [[buffer(4)]],
    device const float* ba_in         [[buffer(5)]],
    device const float* dt_bias       [[buffer(6)]],
    device const float* ssm_a         [[buffer(7)]],
    device float*       beta_out      [[buffer(8)]],
    device float*       gate_out      [[buffer(9)]],
    uint tid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    if (tid < 8192u) {
        const float x = qkv_mixed[tid];
        const float h0 = conv_hist_in[0u * 8192u + tid];
        const float h1 = conv_hist_in[1u * 8192u + tid];
        const float h2 = conv_hist_in[2u * 8192u + tid];
        conv_hist_out[0u * 8192u + tid] = h1;
        conv_hist_out[1u * 8192u + tid] = h2;
        conv_hist_out[2u * 8192u + tid] = x;

        device const float* w = conv_w + tid * 4u;
        float cv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
        qkv_conv[tid] = cv / (1.0f + exp(-cv));
    }
    if (tid < 32u) {
        beta_out[tid] = 1.0f / (1.0f + exp(-ba_in[tid]));
        float ab = ba_in[32u + tid] + dt_bias[tid];
        float sp = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
        gate_out[tid] = sp * ssm_a[tid];
    }
}

kernel void q4e_gdn_step_norm_db(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* qkv_conv      [[buffer(0)]],
    device const float* z_gate        [[buffer(1)]],
    device const float* beta_in       [[buffer(2)]],
    device const float* gate_in       [[buffer(3)]],
    device const float* ssm_norm      [[buffer(4)]],
    device const float* ssm_state_in  [[buffer(5)]],
    device float*       ssm_state_out [[buffer(6)]],
    device float*       out_buf       [[buffer(7)]],
    constant float&     eps           [[buffer(8)]],
    uint hv    [[threadgroup_position_in_grid]],
    uint j     [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float q_s[128];
    threadgroup float k_s[128];
    threadgroup float sg_ss[4];

    const uint32_t hk = hv & 15u;
    q_s[j] = qkv_conv[hk * 128u + j];
    k_s[j] = qkv_conv[2048u + hk * 128u + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = exp(gate_in[hv]);
    const float beta  = beta_in[hv];
    const float vj    = qkv_conv[4096u + hv * 128u + j];
    const uint64_t row_off = (uint64_t(hv) * 128u + j) * 128u;
    device const float4* s_in  = (device const float4*)(ssm_state_in  + row_off);
    device float4*       s_out = (device float4*)(ssm_state_out + row_off);

    float pred = 0.0f;
    #pragma unroll
    for (uint32_t c = 0; c < 32u; ++c) {
        pred += dot(s_in[c], *(threadgroup const float4*)(k_s + c * 4u));
    }
    pred *= decay;

    const float delta_j = (vj - pred) * beta;
    float out_j = 0.0f;
    #pragma unroll
    for (uint32_t c = 0; c < 32u; ++c) {
        float4 kv = *(threadgroup const float4*)(k_s + c * 4u);
        float4 qv = *(threadgroup const float4*)(q_s + c * 4u);
        float4 sv = fma(kv, delta_j, s_in[c] * decay);
        s_out[c] = sv;
        out_j += dot(sv, qv);
    }
    out_j *= 0.08838834764831845f;

    float ss = simd_sum(out_j * out_j);
    if (lane == 0) sg_ss[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lane < 4u) ? sg_ss[lane] : 0.0f);
        if (lane == 0) sg_ss[0] = rsqrt(tot / 128.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float zg = 1.0f / (1.0f + exp(-z_gate[hv * 128u + j]));
    out_buf[hv * 128u + j] = out_j * sg_ss[0] * ssm_norm[j] * zg;
}

// ============================================================================
// 10. BATCHED M=B PREFILL KERNELS (1 <= B <= 8) + EXPERT-DEDUPLICATED BATCH MoE
//     Loads every weight block ONCE from DRAM and reuses across all B tokens!
// ============================================================================

struct Q4eGemmParams {
    uint32_t N;
    uint32_t K;
    uint32_t B;     // 1 <= B <= 8
    float    scale;
    uint32_t flags; // bit 0: SiLU on n < 256; bit 1: x_stride = 260 instead of K
};

// 10A. Batched Swizzled Q4_32 GEMM (4 SGs = 128 threads, 1 row/SG, acc[8] in registers)
kernel void q4e_gemm_q4_32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint32_t* qs [[buffer(0)]],
    device const half2*    pr [[buffer(1)]],
    device const float*    x  [[buffer(2)]], // [B, x_stride]
    device float*          y  [[buffer(3)]], // [B, N]
    constant Q4eGemmParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t n = tg_id * 4u + sg_id;
    if (n >= p.N) return;

    const uint32_t B        = p.B;
    const uint32_t k_words  = p.K >> 3;
    const uint32_t k_groups = p.K >> 5;
    const uint32_t n_sb     = p.K >> 8;
    const uint32_t g_in_sb  = lane >> 2;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;

    device const uint32_t* q_row = qs + uint64_t(n) * k_words;
    device const half2*    p_row = pr + uint64_t(n) * k_groups;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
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

        for (uint32_t b = 0; b < B; ++b) {
            device const float* xb = x + uint64_t(b) * x_stride + x_off;
            const float4 x0 = *(device const float4*)(xb);
            const float4 x1 = *(device const float4*)(xb + 4u);
            const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            acc[b] += fma(fs, dot(q0, x0) + dot(q1, x1), fb * xsum);
        }
    }

    const bool silu_lo = ((p.flags & 1u) != 0u) && (n < 256u);
    for (uint32_t b = 0; b < B; ++b) {
        float v = simd_sum(acc[b]) * p.scale;
        if (lane == 0u) {
            y[uint64_t(b) * p.N + n] = silu_lo ? (v / (1.0f + exp(-v))) : v;
        }
    }
}

// 10A-MMA. 256-K Superblock-Tiled Full-FP32 Simdgroup-Matrix Q4_32 GEMM (K % 256 == 0, B=2..8)
//          Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1) (4 SGs x 8 rows = 32 rows/TG, ONLY 8 barriers for K=2048!)
kernel void q4e_gemm_q4_32_mma_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint32_t* qs [[buffer(0)]],
    device const half2*    pr [[buffer(1)]],
    device const float*    x  [[buffer(2)]], // [B, x_stride]
    device float*          y  [[buffer(3)]], // [B, N]
    constant Q4eGemmParams& p [[buffer(4)]],
    uint  tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = (tg_id * 4u + sg_id) * 8u;
    const uint32_t B        = p.B;
    const uint32_t k_words  = p.K >> 3;
    const uint32_t k_groups = p.K >> 5;
    const uint32_t n_sb     = p.K >> 8;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;

    threadgroup float x_smem[256 * 8];     // 8 KB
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
            x_smem[i] = (lb < B) ? x[uint64_t(lb) * x_stride + k_sb + lk] : 0.0f;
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
        const uint32_t n  = row_base + lr;
        if (n < p.N && lb < B) {
            float v = my_out[i] * p.scale;
            const bool silu_lo = ((p.flags & 1u) != 0u) && (n < 256u);
            y[uint64_t(lb) * p.N + n] = silu_lo ? (v / (1.0f + exp(-v))) : v;
        }
    }
}

// 10A-2R. Zero-Barrier 2-Row/SG Swizzled Q4_32 Batched GEMM (for N < 4096: hc_down, ssm_out, attn_kv!)
//         Grid: ((N + 3) / 4, 1, 1), TG: (64, 1, 1) -> 0 bytes smem, 0 barriers, 2.6x faster on small-N!
kernel void q4e_gemm_q4_32_2row_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint32_t* qs [[buffer(0)]],
    device const half2*    pr [[buffer(1)]],
    device const float*    x  [[buffer(2)]], // [B, x_stride]
    device float*          y  [[buffer(3)]], // [B, N]
    constant Q4eGemmParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t r0 = (tg_id * 2u + sg_id) * 2u;
    if (r0 >= p.N) return;
    const uint32_t r1 = min(r0 + 1u, p.N - 1u);

    const uint32_t B        = p.B;
    const uint32_t k_words  = p.K >> 3;
    const uint32_t k_groups = p.K >> 5;
    const uint32_t n_sb     = p.K >> 8;
    const uint32_t g_in_sb  = lane >> 2;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;

    device const uint32_t* q0 = qs + uint64_t(r0) * k_words;
    device const uint32_t* q1 = qs + uint64_t(r1) * k_words;
    device const half2*    p0 = pr + uint64_t(r0) * k_groups;
    device const half2*    p1 = pr + uint64_t(r1) * k_groups;

    const bool silu0 = ((p.flags & 1u) != 0u) && (r0 < 256u);
    const bool silu1 = ((p.flags & 1u) != 0u) && (r1 < 256u);

    if (B <= 4u) {
        device const float* x0p = x;
        device const float* x1p = x + uint64_t(min(1u, B - 1u)) * x_stride;
        device const float* x2p = x + uint64_t(min(2u, B - 1u)) * x_stride;
        device const float* x3p = x + uint64_t(min(3u, B - 1u)) * x_stride;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            const uint32_t w_off = (sb << 5) + lane;
            const uint32_t g_off = (sb << 3) + g_in_sb;
            const uint32_t w0 = q0[w_off], w1 = q1[w_off];
            const half2    s0 = p0[g_off], s1 = p1[g_off];
            const float fs0 = float(s0.x), fb0 = float(s0.y);
            const float fs1 = float(s1.x), fb1 = float(s1.y);
            const uint32_t x_off = (sb << 8) + (lane << 3);
            {
                const float4 xv0 = *(device const float4*)(x0p + x_off);
                const float4 xv1 = *(device const float4*)(x0p + x_off + 4u);
                const float xs = (xv0.x + xv0.y + xv0.z + xv0.w) + (xv1.x + xv1.y + xv1.z + xv1.w);
                a0 += dot_q4_8_f32(w0, fs0, fb0, xv0, xv1, xs);
                b0 += dot_q4_8_f32(w1, fs1, fb1, xv0, xv1, xs);
            }
            if (B > 1u) {
                const float4 xv0 = *(device const float4*)(x1p + x_off);
                const float4 xv1 = *(device const float4*)(x1p + x_off + 4u);
                const float xs = (xv0.x + xv0.y + xv0.z + xv0.w) + (xv1.x + xv1.y + xv1.z + xv1.w);
                a1 += dot_q4_8_f32(w0, fs0, fb0, xv0, xv1, xs);
                b1 += dot_q4_8_f32(w1, fs1, fb1, xv0, xv1, xs);
            }
            if (B > 2u) {
                const float4 xv0 = *(device const float4*)(x2p + x_off);
                const float4 xv1 = *(device const float4*)(x2p + x_off + 4u);
                const float xs = (xv0.x + xv0.y + xv0.z + xv0.w) + (xv1.x + xv1.y + xv1.z + xv1.w);
                a2 += dot_q4_8_f32(w0, fs0, fb0, xv0, xv1, xs);
                b2 += dot_q4_8_f32(w1, fs1, fb1, xv0, xv1, xs);
            }
            if (B > 3u) {
                const float4 xv0 = *(device const float4*)(x3p + x_off);
                const float4 xv1 = *(device const float4*)(x3p + x_off + 4u);
                const float xs = (xv0.x + xv0.y + xv0.z + xv0.w) + (xv1.x + xv1.y + xv1.z + xv1.w);
                a3 += dot_q4_8_f32(w0, fs0, fb0, xv0, xv1, xs);
                b3 += dot_q4_8_f32(w1, fs1, fb1, xv0, xv1, xs);
            }
        }
        auto st = [&](uint32_t bi, float va, float vb) {
            va = simd_sum(va) * p.scale; vb = simd_sum(vb) * p.scale;
            if (lane == 0u) {
                y[uint64_t(bi) * p.N + r0] = silu0 ? (va / (1.0f + exp(-va))) : va;
                if (r0 + 1u < p.N) y[uint64_t(bi) * p.N + r1] = silu1 ? (vb / (1.0f + exp(-vb))) : vb;
            }
        };
        st(0u, a0, b0);
        if (B > 1u) st(1u, a1, b1);
        if (B > 2u) st(2u, a2, b2);
        if (B > 3u) st(3u, a3, b3);
        return;
    }

    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const uint32_t w_off = (sb << 5) + lane;
        const uint32_t g_off = (sb << 3) + g_in_sb;
        const uint32_t w0 = q0[w_off], w1 = q1[w_off];
        const half2    s0 = p0[g_off], s1 = p1[g_off];
        const float fs0 = float(s0.x), fb0 = float(s0.y);
        const float fs1 = float(s1.x), fb1 = float(s1.y);
        const uint32_t x_off = (sb << 8) + (lane << 3);
        for (uint32_t bi = 0u; bi < B; ++bi) {
            device const float* xp = x + uint64_t(bi) * x_stride + x_off;
            const float4 xv0 = *(device const float4*)(xp);
            const float4 xv1 = *(device const float4*)(xp + 4u);
            const float xs = (xv0.x + xv0.y + xv0.z + xv0.w) + (xv1.x + xv1.y + xv1.z + xv1.w);
            a[bi] += dot_q4_8_f32(w0, fs0, fb0, xv0, xv1, xs);
            b[bi] += dot_q4_8_f32(w1, fs1, fb1, xv0, xv1, xs);
        }
    }
    for (uint32_t bi = 0u; bi < B; ++bi) {
        float va = simd_sum(a[bi]) * p.scale;
        float vb = simd_sum(b[bi]) * p.scale;
        if (lane == 0u) {
            y[uint64_t(bi) * p.N + r0] = silu0 ? (va / (1.0f + exp(-va))) : va;
            if (r0 + 1u < p.N) y[uint64_t(bi) * p.N + r1] = silu1 ? (vb / (1.0f + exp(-vb))) : vb;
        }
    }
}

// 10B. Batched Raw Q4_K GEMM (4 SGs = 128 threads, 1 row/SG, acc[8] in registers)
kernel void q4e_gemm_q4k_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q4_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [B, x_stride]
    device float*                y [[buffer(2)]], // [B, N]
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t n = tg_id * 4u + sg_id;
    if (n >= p.N) return;

    const uint32_t B        = p.B;
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t pair     = lane >> 3;
    const uint32_t l4       = (lane & 7u) << 2;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;

    device const block_q4_K_raw* w_row = W + uint64_t(n) * n_blocks;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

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

        for (uint32_t b = 0; b < B; ++b) {
            device const float* xb = x + uint64_t(b) * x_stride + x_off;
            const float4 x_lo = *(device const float4*)(xb);
            const float4 x_hi = *(device const float4*)(xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            acc[b] += fma(dsl, dot(ql, x_lo), -(dml * xsum_lo)) +
                      fma(dsh, dot(qh, x_hi), -(dmh * xsum_hi));
        }
    }

    const bool silu_lo = ((p.flags & 1u) != 0u) && (n < 256u);
    for (uint32_t b = 0; b < B; ++b) {
        float v = simd_sum(acc[b]) * p.scale;
        if (lane == 0u) {
            y[uint64_t(b) * p.N + n] = silu_lo ? (v / (1.0f + exp(-v))) : v;
        }
    }
}

// 10C. Batched Raw Q6_K GEMM (4 SGs = 128 threads, 1 row/SG, acc[8] in registers)
kernel void q4e_gemm_q6k_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q6_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [B, x_stride]
    device float*                y [[buffer(2)]], // [B, N]
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t n = tg_id * 4u + sg_id;
    if (n >= p.N) return;

    const uint32_t B        = p.B;
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t is       = lane >> 4;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;

    device const block_q6_K_raw* w_row = W + uint64_t(n) * n_blocks;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        device const block_q6_K_raw* blk = w_row + bi;
        const float d = float(blk->d);
        float w0, w1, w2, w3, w4, w5, w6, w7;
        {
            device const uint8_t* ql = blk->ql;
            device const uint8_t* qh = blk->qh;
            device const int8_t*  sc = blk->scales;
            uint8_t ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
            w0 = float(sc[is + 0u]) * float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
            w1 = float(sc[is + 2u]) * float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
            w2 = float(sc[is + 4u]) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
            w3 = float(sc[is + 6u]) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);
        }
        {
            device const uint8_t* ql = blk->ql + 64u;
            device const uint8_t* qh = blk->qh + 32u;
            device const int8_t*  sc = blk->scales + 8u;
            uint8_t ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
            w4 = float(sc[is + 0u]) * float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
            w5 = float(sc[is + 2u]) * float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
            w6 = float(sc[is + 4u]) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
            w7 = float(sc[is + 6u]) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);
        }
        const uint32_t x_off = (bi << 8) + lane;
        for (uint32_t b = 0; b < B; ++b) {
            device const float* xb = x + uint64_t(b) * x_stride + x_off;
            float s = w0 * xb[0u]   + w1 * xb[32u]  + w2 * xb[64u]  + w3 * xb[96u]
                    + w4 * xb[128u] + w5 * xb[160u] + w6 * xb[192u] + w7 * xb[224u];
            acc[b] += d * s;
        }
    }

    const bool silu_lo = ((p.flags & 1u) != 0u) && (n < 256u);
    for (uint32_t b = 0; b < B; ++b) {
        float v = simd_sum(acc[b]) * p.scale;
        if (lane == 0u) {
            y[uint64_t(b) * p.N + n] = silu_lo ? (v / (1.0f + exp(-v))) : v;
        }
    }
}

// 10C-MMA. 256-K Superblock-Tiled Full-FP32 Simdgroup-Matrix Q6_K GEMM (untouched Q6_K LM Head & dense!)
//          Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1)
kernel void q4e_gemm_q6k_mma_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q6_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [B, x_stride]
    device float*                y [[buffer(2)]], // [B, N]
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint  tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = (tg_id * 4u + sg_id) * 8u;
    const uint32_t B        = p.B;
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;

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
            x_smem[i] = (lb < B) ? x[uint64_t(lb) * x_stride + k_sb + lk] : 0.0f;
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
        const uint32_t n  = row_base + lr;
        if (n < p.N && lb < B) {
            float v = my_out[i] * p.scale;
            const bool silu_lo = ((p.flags & 1u) != 0u) && (n < 256u);
            y[uint64_t(lb) * p.N + n] = silu_lo ? (v / (1.0f + exp(-v))) : v;
        }
    }
}

// 10D. Batched Q5_K, Q8_0, BF16, F16, F32 GEMM (supports B=1..8, scale, flags bit 0/1)
kernel void q4e_gemm_q5k_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q5_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [B, x_stride]
    device float*                y [[buffer(2)]], // [B, N]
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t n = tg_id * 4u + sg_id;
    if (n >= p.N) return;

    const uint32_t B        = p.B;
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t pair     = lane >> 3;
    const uint32_t l4       = (lane & 7u) << 2;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;

    device const block_q5_K_raw* w_row = W + uint64_t(n) * n_blocks;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        device const block_q5_K_raw* blk = w_row + bi;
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
        const uint32_t h4 = *(device const uint32_t*)(blk->qh + l4);
        const uint32_t q_lo = (q4 & 0x0F0F0F0Fu) | (((h4 >> (pair * 2u)) & 0x01010101u) << 4);
        const uint32_t q_hi = ((q4 >> 4) & 0x0F0F0F0Fu) | (((h4 >> (pair * 2u + 1u)) & 0x01010101u) << 4);
        const float4 ql = float4(float(q_lo & 0x1Fu), float((q_lo >> 8) & 0x1Fu),
                                 float((q_lo >> 16) & 0x1Fu), float((q_lo >> 24) & 0x1Fu));
        const float4 qh = float4(float(q_hi & 0x1Fu), float((q_hi >> 8) & 0x1Fu),
                                 float((q_hi >> 16) & 0x1Fu), float((q_hi >> 24) & 0x1Fu));
        const uint32_t x_off = (bi << 8) + (pair << 6) + l4;

        for (uint32_t b = 0; b < B; ++b) {
            device const float* xb = x + uint64_t(b) * x_stride + x_off;
            const float4 x_lo = *(device const float4*)(xb);
            const float4 x_hi = *(device const float4*)(xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            acc[b] += fma(dsl, dot(ql, x_lo), -(dml * xsum_lo)) +
                      fma(dsh, dot(qh, x_hi), -(dmh * xsum_hi));
        }
    }

    const bool silu_lo = ((p.flags & 1u) != 0u) && (n < 256u);
    for (uint32_t b = 0; b < B; ++b) {
        float v = simd_sum(acc[b]) * p.scale;
        if (lane == 0u) {
            y[uint64_t(b) * p.N + n] = silu_lo ? (v / (1.0f + exp(-v))) : v;
        }
    }
}

// 10D-Q5K-MMA. 256-K Superblock-Tiled Full-FP32 Simdgroup-Matrix Q5_K GEMM (N >= 2048, K % 256 == 0)
kernel void q4e_gemm_q5k_mma_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q5_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint  tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = (tg_id * 4u + sg_id) * 8u;
    const uint32_t B        = p.B;
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;

    threadgroup float x_smem[256 * 8];
    threadgroup float w_smem[4 * 8 * 32];
    threadgroup float out_smem[4 * 8 * 8];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t local_row = lane >> 2;
    const uint32_t local_w   = lane & 3u;
    const uint32_t global_r  = min(row_base + local_row, p.N - 1u);
    const bool     row_valid = (row_base + local_row) < p.N;

    device const block_q5_K_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup float*           my_w  = w_smem + sg_id * 256u;

    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        const uint32_t k_sb = bi << 8;
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            const uint32_t lk = i >> 3;
            const uint32_t lb = i & 7u;
            x_smem[i] = (lb < B) ? x[uint64_t(lb) * x_stride + k_sb + lk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const block_q5_K_raw* blk = w_row + bi;
        const float d  = row_valid ? float(blk->d)    : 0.0f;
        const float dm = row_valid ? float(blk->dmin) : 0.0f;
        const uint32_t h_lo4 = row_valid ? *(device const uint32_t*)(blk->qh + local_w * 8u)      : 0u;
        const uint32_t h_hi4 = row_valid ? *(device const uint32_t*)(blk->qh + local_w * 8u + 4u) : 0u;

        #pragma unroll
        for (uint32_t pair = 0; pair < 4u; ++pair) {
            float sc_lo = 0.0f, m_lo = 0.0f, sc_hi = 0.0f, m_hi = 0.0f;
            uint32_t q_lo4 = 0u, q_hi4 = 0u;
            if (row_valid) {
                get_scale_min_k4(pair * 2u,      blk->scales, sc_lo, m_lo);
                get_scale_min_k4(pair * 2u + 1u, blk->scales, sc_hi, m_hi);
                q_lo4 = *(device const uint32_t*)(blk->qs + pair * 32u + local_w * 8u);
                q_hi4 = *(device const uint32_t*)(blk->qs + pair * 32u + local_w * 8u + 4u);
            }

            {
                const float dsl = d * sc_lo, dml = dm * m_lo;
                const uint32_t u0 = (q_lo4 & 0x0F0F0F0Fu) | (((h_lo4 >> (pair * 2u)) & 0x01010101u) << 4);
                const uint32_t u1 = (q_hi4 & 0x0F0F0F0Fu) | (((h_hi4 >> (pair * 2u)) & 0x01010101u) << 4);
                float4 ql0 = float4(float(u0 & 0x1Fu), float((u0 >> 8) & 0x1Fu), float((u0 >> 16) & 0x1Fu), float((u0 >> 24) & 0x1Fu));
                float4 ql1 = float4(float(u1 & 0x1Fu), float((u1 >> 8) & 0x1Fu), float((u1 >> 16) & 0x1Fu), float((u1 >> 24) & 0x1Fu));
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u)      = row_valid ? fma(ql0, dsl, -dml) : float4(0.0f);
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u + 4u) = row_valid ? fma(ql1, dsl, -dml) : float4(0.0f);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                threadgroup const float* x_ptr = x_smem + ((pair * 2u) << 8);
                #pragma unroll
                for (uint32_t k = 0; k < 32u; k += 8u) {
                    simdgroup_float8x8 mw;
                    simdgroup_float8x8 mx;
                    simdgroup_load(mw, my_w + k, 32u);
                    simdgroup_load(mx, x_ptr + k * 8u, 8u);
                    simdgroup_multiply_accumulate(acc, mw, mx, acc);
                }
            }
            {
                const float dsh = d * sc_hi, dmh = dm * m_hi;
                const uint32_t u0 = ((q_lo4 >> 4) & 0x0F0F0F0Fu) | (((h_lo4 >> (pair * 2u + 1u)) & 0x01010101u) << 4);
                const uint32_t u1 = ((q_hi4 >> 4) & 0x0F0F0F0Fu) | (((h_hi4 >> (pair * 2u + 1u)) & 0x01010101u) << 4);
                float4 qh0 = float4(float(u0 & 0x1Fu), float((u0 >> 8) & 0x1Fu), float((u0 >> 16) & 0x1Fu), float((u0 >> 24) & 0x1Fu));
                float4 qh1 = float4(float(u1 & 0x1Fu), float((u1 >> 8) & 0x1Fu), float((u1 >> 16) & 0x1Fu), float((u1 >> 24) & 0x1Fu));
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u)      = row_valid ? fma(qh0, dsh, -dmh) : float4(0.0f);
                *(threadgroup float4*)(my_w + local_row * 32u + local_w * 8u + 4u) = row_valid ? fma(qh1, dsh, -dmh) : float4(0.0f);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                threadgroup const float* x_ptr = x_smem + ((pair * 2u + 1u) << 8);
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
        const uint32_t n  = row_base + lr;
        if (n < p.N && lb < B) {
            float v = my_out[i] * p.scale;
            const bool silu_lo = ((p.flags & 1u) != 0u) && (n < 256u);
            y[uint64_t(lb) * p.N + n] = silu_lo ? (v / (1.0f + exp(-v))) : v;
        }
    }
}

// 10D-Q8_0-2R. Zero-Barrier 2-Row/SG Batched Q8_0 GEMM (for N < 2048 or K % 256 != 0)
//              Grid: ((N + 3) / 4, 1, 1), TG: (64, 1, 1)
kernel void q4e_gemm_q8_0_2row_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q8_0_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [B, x_stride]
    device float*                y [[buffer(2)]], // [B, N]
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t r0 = (tg_id * 2u + sg_id) * 2u;
    if (r0 >= p.N) return;
    const uint32_t r1 = min(r0 + 1u, p.N - 1u);

    const uint32_t B        = p.B;
    const uint32_t n_blocks = p.K >> 5;
    const uint32_t n_vec    = n_blocks & ~3u;
    const uint32_t b_sub    = lane >> 3;
    const uint32_t e_sub    = (lane & 7u) << 2;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;

    device const block_q8_0_raw* w0 = W + uint64_t(r0) * n_blocks;
    device const block_q8_0_raw* w1 = W + uint64_t(r1) * n_blocks;

    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t bi = 0u; bi < n_vec; bi += 4u) {
        const uint32_t bidx = bi + b_sub;
        const uint32_t xoff = (bidx << 5) + e_sub;
        const float4 q0 = float4(char4(*(device const packed_char4*)(w0[bidx].qs + e_sub))) * float(w0[bidx].d);
        const float4 q1 = float4(char4(*(device const packed_char4*)(w1[bidx].qs + e_sub))) * float(w1[bidx].d);
        for (uint32_t m = 0u; m < B; ++m) {
            const float4 xv = *(device const float4*)(x + uint64_t(m) * x_stride + xoff);
            a[m] += dot(q0, xv);
            b[m] += dot(q1, xv);
        }
    }
    for (uint32_t bi = n_vec; bi < n_blocks; ++bi) {
        const uint32_t xoff = (bi << 5) + lane;
        const float v0 = float(w0[bi].d) * float(w0[bi].qs[lane]);
        const float v1 = float(w1[bi].d) * float(w1[bi].qs[lane]);
        for (uint32_t m = 0u; m < B; ++m) {
            const float xv = x[uint64_t(m) * x_stride + xoff];
            a[m] = fma(v0, xv, a[m]);
            b[m] = fma(v1, xv, b[m]);
        }
    }

    const bool silu0 = ((p.flags & 1u) != 0u) && (r0 < 256u);
    const bool silu1 = ((p.flags & 1u) != 0u) && (r1 < 256u);
    for (uint32_t m = 0u; m < B; ++m) {
        float va = simd_sum(a[m]) * p.scale;
        float vb = simd_sum(b[m]) * p.scale;
        if (lane == 0u) {
            y[uint64_t(m) * p.N + r0] = silu0 ? (va / (1.0f + exp(-va))) : va;
            if (r0 + 1u < p.N) y[uint64_t(m) * p.N + r1] = silu1 ? (vb / (1.0f + exp(-vb))) : vb;
        }
    }
}

// 10D-Q8_0-MMA. 256-K Superblock-Tiled Full-FP32 Simdgroup-Matrix Q8_0 GEMM (N >= 2048, K % 256 == 0)
//               Powers 528 MB Q8_0 output.weight LM Head & all large Q8_0 dense projections!
//               Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1)
kernel void q4e_gemm_q8_0_mma_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q8_0_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [B, x_stride]
    device float*                y [[buffer(2)]], // [B, N]
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint  tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = (tg_id * 4u + sg_id) * 8u;
    const uint32_t B        = p.B;
    const uint32_t n_blocks = p.K >> 5;
    const uint32_t n_sb     = p.K >> 8;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;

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
            x_smem[i] = (lb < B) ? x[uint64_t(lb) * x_stride + k_sb + lk] : 0.0f;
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
        const uint32_t n  = row_base + lr;
        if (n < p.N && lb < B) {
            float v = my_out[i] * p.scale;
            const bool silu_lo = ((p.flags & 1u) != 0u) && (n < 256u);
            y[uint64_t(lb) * p.N + n] = silu_lo ? (v / (1.0f + exp(-v))) : v;
        }
    }
}

// 10D-BF16/F16/F32. Batched Unquantized GEMM (supports B=1..8, scale, flags bit 0/1)
inline float bf16_to_f32_q4e(uint16_t b) {
    return as_type<float>(uint32_t(b) << 16);
}

kernel void q4e_gemm_bf16_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint16_t* W [[buffer(0)]], // [N, K] BF16
    device const float*    x [[buffer(1)]], // [B, x_stride] FP32
    device float*          y [[buffer(2)]], // [B, N] FP32
    constant Q4eGemmParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t n = tg_id * 4u + sg_id;
    if (n >= p.N) return;
    const uint32_t B = p.B;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;
    device const uint16_t* w_row = W + uint64_t(n) * p.K;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = lane * 4u; k < p.K; k += 128u) {
        ushort4 bw = *(device const ushort4*)(w_row + k);
        float4 wf = float4(bf16_to_f32_q4e(bw.x), bf16_to_f32_q4e(bw.y),
                           bf16_to_f32_q4e(bw.z), bf16_to_f32_q4e(bw.w));
        for (uint32_t b = 0; b < B; ++b) {
            float4 xv = *(device const float4*)(x + uint64_t(b) * x_stride + k);
            acc[b] += dot(wf, xv);
        }
    }
    const bool silu_lo = ((p.flags & 1u) != 0u) && (n < 256u);
    for (uint32_t b = 0; b < B; ++b) {
        float v = simd_sum(acc[b]) * p.scale;
        if (lane == 0u) y[uint64_t(b) * p.N + n] = silu_lo ? (v / (1.0f + exp(-v))) : v;
    }
}

kernel void q4e_gemm_f16_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*     W [[buffer(0)]], // [N, K] F16
    device const float*    x [[buffer(1)]], // [B, x_stride] FP32
    device float*          y [[buffer(2)]], // [B, N] FP32
    constant Q4eGemmParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t n = tg_id * 4u + sg_id;
    if (n >= p.N) return;
    const uint32_t B = p.B;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;
    device const half* w_row = W + uint64_t(n) * p.K;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = lane * 4u; k < p.K; k += 128u) {
        float4 wf = float4(*(device const half4*)(w_row + k));
        for (uint32_t b = 0; b < B; ++b) {
            float4 xv = *(device const float4*)(x + uint64_t(b) * x_stride + k);
            acc[b] += dot(wf, xv);
        }
    }
    const bool silu_lo = ((p.flags & 1u) != 0u) && (n < 256u);
    for (uint32_t b = 0; b < B; ++b) {
        float v = simd_sum(acc[b]) * p.scale;
        if (lane == 0u) y[uint64_t(b) * p.N + n] = silu_lo ? (v / (1.0f + exp(-v))) : v;
    }
}

kernel void q4e_gemm_f32_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*    W [[buffer(0)]], // [N, K] F32
    device const float*    x [[buffer(1)]], // [B, x_stride] FP32
    device float*          y [[buffer(2)]], // [B, N] FP32
    constant Q4eGemmParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t n = tg_id * 4u + sg_id;
    if (n >= p.N) return;
    const uint32_t B = p.B;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;
    device const float* w_row = W + uint64_t(n) * p.K;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = lane * 4u; k < p.K; k += 128u) {
        float4 wf = *(device const float4*)(w_row + k);
        for (uint32_t b = 0; b < B; ++b) {
            float4 xv = *(device const float4*)(x + uint64_t(b) * x_stride + k);
            acc[b] += dot(wf, xv);
        }
    }
    const bool silu_lo = ((p.flags & 1u) != 0u) && (n < 256u);
    for (uint32_t b = 0; b < B; ++b) {
        float v = simd_sum(acc[b]) * p.scale;
        if (lane == 0u) y[uint64_t(b) * p.N + n] = silu_lo ? (v / (1.0f + exp(-v))) : v;
    }
}

// ----------------------------------------------------------------------------
// 10E. ZERO-CPU-SYNC BATCHED MoE WITH EXPERT DEDUPLICATION (1 < B <= 8)
// ----------------------------------------------------------------------------

// 10E-1. Batched Router Logits [B, 256] + Shared Gate [B]
//        Grid: (33, B, 1), TG: (128, 1, 1)
kernel void q4e_moe_logits_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    constant uint32_t& n_experts [[buffer(5)]],
    device const float* x          [[buffer(0)]], // [B, 2048]
    device const float* router_w   [[buffer(1)]], // [256, 2048]
    device const float* shexp_gw   [[buffer(2)]], // [2048]
    device float*       logits     [[buffer(3)]], // [B, 256]
    device float*       shexp_gate [[buffer(4)]], // [B]
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t b = tg_id.y;
    device const float* xb = x + uint64_t(b) * 2048u;
    if (tg_id.x == (n_experts + 7u) / 8u) {
        if (sg_id != 0u) return;
        float acc = 0.0f;
        for (uint32_t k = lane * 4u; k < 2048u; k += 128u) {
            acc += dot(*(device const float4*)(xb + k), *(device const float4*)(shexp_gw + k));
        }
        acc = simd_sum(acc);
        if (lane == 0u) shexp_gate[b] = 1.0f / (1.0f + exp(-acc));
        return;
    }
    const uint32_t e0 = (tg_id.x * 4u + sg_id) * 2u;
    if (e0 >= n_experts) return;
    const uint32_t e1 = e0 + 1u;
    device const float* w0 = router_w + uint64_t(e0) * 2048u;
    device const float* w1 = router_w + uint64_t(min(e1, n_experts - 1u)) * 2048u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t k = lane * 4u; k < 2048u; k += 128u) {
        float4 xv = *(device const float4*)(xb + k);
        a0 += dot(xv, *(device const float4*)(w0 + k));
        if (e1 < n_experts) a1 += dot(xv, *(device const float4*)(w1 + k));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
        device float* lb = logits + uint64_t(b) * 256u;
        lb[e0] = a0;
        if (e1 < n_experts) lb[e1] = a1;
    }
}

// 10E-2. Per-Token Top-8 Softmax + Cross-Batch Expert Deduplication (Zero CPU Sync!)
//        Grid: (1, 1, 1), TG: (32, 1, 1)
kernel void q4e_moe_topk_dedup_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* logits         [[buffer(0)]], // [B, 256]
    device uint32_t*    unique_experts [[buffer(1)]], // [64]
    device uint32_t*    unique_count   [[buffer(2)]], // [1]
    device uint32_t*    slot_tok_mask  [[buffer(3)]], // [65] (slot 64 = shared expert)
    device float*       slot_wt        [[buffer(4)]], // [65 * 8]
    constant uint32_t&  B              [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup uint32_t tg_exps[64];
    threadgroup uint32_t tg_mask[64];
    threadgroup float    tg_wt[64 * 8];
    uint32_t ucnt = 0u;

    for (uint32_t b = 0u; b < B; ++b) {
        device const float* lb = logits + uint64_t(b) * 256u;
        float vals[8];
        uint32_t ids[8];
        float local_max = -1e30f;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            uint32_t idx = lane + j * 32u;
            ids[j] = idx;
            vals[j] = lb[idx];
            local_max = max(local_max, vals[j]);
        }
        const float global_max = simd_max(local_max);

        uint32_t chosen_id[8];
        float chosen_w[8];
        float sum_w = 0.0f;
        for (uint32_t k = 0; k < 8u; ++k) {
            float best_v = -1e30f;
            uint32_t best_j = 0;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                if (vals[j] > best_v) { best_v = vals[j]; best_j = j; }
            }
            float win_v = simd_max(best_v);
            bool is_win = (best_v == win_v);
            uint32_t win_id = simd_min(is_win ? ids[best_j] : 0xFFFFFFFFu);
            if (is_win && ids[best_j] == win_id) vals[best_j] = -1e30f;

            uint32_t safe_id = (win_id < 256u) ? win_id : 0u;
            float safe_v = (win_id < 256u) ? win_v : global_max;
            if (lane == 0u) {
                chosen_id[k] = safe_id;
                float w = exp(safe_v - global_max);
                chosen_w[k] = w;
                sum_w += w;
            }
        }
        if (lane == 0u) {
            float inv = 1.0f / max(sum_w, 1e-12f);
            for (uint32_t k = 0; k < 8u; ++k) {
                uint32_t eid = chosen_id[k];
                float wt = chosen_w[k] * inv;
                uint32_t found = ucnt;
                for (uint32_t s = 0; s < ucnt; ++s) {
                    if (tg_exps[s] == eid) { found = s; break; }
                }
                if (found == ucnt && ucnt < 64u) {
                    tg_exps[ucnt] = eid;
                    tg_mask[ucnt] = 0u;
                    for (uint32_t t = 0; t < 8u; ++t) tg_wt[ucnt * 8u + t] = 0.0f;
                    ucnt++;
                }
                if (found < 64u) {
                    tg_mask[found] |= (1u << b);
                    tg_wt[found * 8u + b] = wt;
                }
            }
        }
    }

    const uint32_t total_u = simd_broadcast(ucnt, 0u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t s = lane; s < total_u; s += 32u) {
        unique_experts[s] = tg_exps[s];
        slot_tok_mask[s]  = tg_mask[s];
    }
    for (uint32_t i = lane; i < total_u * 8u; i += 32u) {
        slot_wt[i] = tg_wt[i];
    }
    if (lane == 0u) {
        unique_count[0]   = total_u;
        slot_tok_mask[64] = (1u << B) - 1u;
    }
}

// 10E-3. Deduplicated Expert Gate+Up+SiLU (reads each unique expert ONCE across all active tokens!)
//        Grid: (128, 65, 1), TG: (128, 1, 1) -> 4 SGs x 1 row/SG = 4 rows/TG -> 512 rows!
kernel void q4e_moe_gate_up_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          x              [[buffer(0)]], // [B, 2048]
    device const block_q4_K_raw* gate_exps      [[buffer(1)]],
    device const block_q4_K_raw* up_exps        [[buffer(2)]],
    device const block_q4_K_raw* gate_sh        [[buffer(3)]],
    device const block_q4_K_raw* up_sh          [[buffer(4)]],
    device const uint32_t*       unique_experts [[buffer(5)]], // [64]
    device const uint32_t*       unique_count   [[buffer(6)]], // [1]
    device const uint32_t*       slot_tok_mask  [[buffer(7)]], // [65]
    device float*                act_out        [[buffer(8)]], // [65, 8, 512]
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t slot = tg_id.y; // 0..63 routed, 64 shared
    if (slot < 64u && slot >= unique_count[0]) return;
    const uint32_t mask = slot_tok_mask[slot];
    if (mask == 0u) return;

    const uint32_t r = tg_id.x * 4u + sg_id;
    if (r >= 512u) return;

    device const block_q4_K_raw* wg = ((slot < 64u)
        ? (gate_exps + uint64_t(unique_experts[slot]) * 512u * 8u) : gate_sh) + uint64_t(r) * 8u;
    device const block_q4_K_raw* wu = ((slot < 64u)
        ? (up_exps   + uint64_t(unique_experts[slot]) * 512u * 8u) : up_sh)   + uint64_t(r) * 8u;

    const uint32_t pair = lane >> 3;
    const uint32_t l4   = (lane & 7u) << 2;

    if ((mask & (mask - 1u)) == 0u) {
        const uint32_t b = ctz(mask);
        device const float* xb_base = x + uint64_t(b) * 2048u;
        float ga0 = 0.0f, ua0 = 0.0f;
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            const uint32_t x_off = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = *(device const float4*)(xb_base + x_off);
            const float4 x_hi = *(device const float4*)(xb_base + x_off + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            ga0 += dot_q4k_blk(wg + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            ua0 += dot_q4k_blk(wu + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        }
        float g = simd_sum(ga0);
        float u = simd_sum(ua0);
        if (lane == 0u) {
            act_out[(uint64_t(slot) * 8u + b) * 512u + r] = (g / (1.0f + exp(-g))) * u;
        }
        return;
    }

    uint32_t active_b[8];
    uint32_t n_act = 0u;
    uint32_t m = mask;
    while (m != 0u) {
        active_b[n_act++] = ctz(m);
        m &= (m - 1u);
    }

    float ga[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ua[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t bi = 0u; bi < 8u; ++bi) {
        // Unpack gate block ONCE
        device const block_q4_K_raw* bg = wg + bi;
        float gdsl, gdml, gdsh, gdmh;
        float4 gql, gqh;
        {
            const float d = float(bg->d), dm = float(bg->dmin);
            const uint32_t sc0 = *(device const uint32_t*)(bg->scales);
            const uint32_t sc1 = *(device const uint32_t*)(bg->scales + 4);
            const uint32_t sc2 = *(device const uint32_t*)(bg->scales + 8);
            uint32_t scl, ml, sch, mh;
            if (pair < 2u) {
                uint32_t sh = pair << 4;
                scl = (sc0 >> sh) & 63u; sch = (sc0 >> (sh + 8u)) & 63u;
                ml  = (sc1 >> sh) & 63u; mh  = (sc1 >> (sh + 8u)) & 63u;
            } else {
                uint32_t sh = (pair - 2u) << 4;
                uint32_t lob = (sc2 >> sh) & 0xFFu, hib = (sc2 >> (sh + 8u)) & 0xFFu;
                scl = (lob & 0xFu) | (((sc0 >> (sh + 6u)) & 3u) << 4);
                ml  = (lob >> 4)   | (((sc1 >> (sh + 6u)) & 3u) << 4);
                sch = (hib & 0xFu) | (((sc0 >> (sh + 14u)) & 3u) << 4);
                mh  = (hib >> 4)   | (((sc1 >> (sh + 14u)) & 3u) << 4);
            }
            gdsl = d * float(scl); gdml = dm * float(ml);
            gdsh = d * float(sch); gdmh = dm * float(mh);
            uint32_t q4 = *(device const uint32_t*)(bg->qs + (lane << 2));
            gql = float4(float(q4 & 0xFu), float((q4 >> 8) & 0xFu), float((q4 >> 16) & 0xFu), float((q4 >> 24) & 0xFu));
            gqh = float4(float((q4 >> 4) & 0xFu), float((q4 >> 12) & 0xFu), float((q4 >> 20) & 0xFu), float((q4 >> 28) & 0xFu));
        }

        // Unpack up block ONCE
        device const block_q4_K_raw* bu = wu + bi;
        float udsl, udml, udsh, udmh;
        float4 uql, uqh;
        {
            const float d = float(bu->d), dm = float(bu->dmin);
            const uint32_t sc0 = *(device const uint32_t*)(bu->scales);
            const uint32_t sc1 = *(device const uint32_t*)(bu->scales + 4);
            const uint32_t sc2 = *(device const uint32_t*)(bu->scales + 8);
            uint32_t scl, ml, sch, mh;
            if (pair < 2u) {
                uint32_t sh = pair << 4;
                scl = (sc0 >> sh) & 63u; sch = (sc0 >> (sh + 8u)) & 63u;
                ml  = (sc1 >> sh) & 63u; mh  = (sc1 >> (sh + 8u)) & 63u;
            } else {
                uint32_t sh = (pair - 2u) << 4;
                uint32_t lob = (sc2 >> sh) & 0xFFu, hib = (sc2 >> (sh + 8u)) & 0xFFu;
                scl = (lob & 0xFu) | (((sc0 >> (sh + 6u)) & 3u) << 4);
                ml  = (lob >> 4)   | (((sc1 >> (sh + 6u)) & 3u) << 4);
                sch = (hib & 0xFu) | (((sc0 >> (sh + 14u)) & 3u) << 4);
                mh  = (hib >> 4)   | (((sc1 >> (sh + 14u)) & 3u) << 4);
            }
            udsl = d * float(scl); udml = dm * float(ml);
            udsh = d * float(sch); udmh = dm * float(mh);
            uint32_t q4 = *(device const uint32_t*)(bu->qs + (lane << 2));
            uql = float4(float(q4 & 0xFu), float((q4 >> 8) & 0xFu), float((q4 >> 16) & 0xFu), float((q4 >> 24) & 0xFu));
            uqh = float4(float((q4 >> 4) & 0xFu), float((q4 >> 12) & 0xFu), float((q4 >> 20) & 0xFu), float((q4 >> 28) & 0xFu));
        }

        const uint32_t x_off = (bi << 8) + (pair << 6) + l4;
        for (uint32_t ai = 0u; ai < n_act; ++ai) {
            device const float* xb = x + uint64_t(active_b[ai]) * 2048u + x_off;
            const float4 x_lo = *(device const float4*)(xb);
            const float4 x_hi = *(device const float4*)(xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            ga[ai] += fma(gdsl, dot(gql, x_lo), -(gdml * xsum_lo)) + fma(gdsh, dot(gqh, x_hi), -(gdmh * xsum_hi));
            ua[ai] += fma(udsl, dot(uql, x_lo), -(udml * xsum_lo)) + fma(udsh, dot(uqh, x_hi), -(udmh * xsum_hi));
        }
    }

    for (uint32_t ai = 0u; ai < n_act; ++ai) {
        float g = simd_sum(ga[ai]);
        float u = simd_sum(ua[ai]);
        if (lane == 0u) {
            act_out[(uint64_t(slot) * 8u + active_b[ai]) * 512u + r] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

// 10E-4. 2-Pass 2D Split-Expert Low-Register Deduplicated Down-Projection (Q6_K)
//        Pass 1: Grid = (512, 4, 1), TG = (128, 1, 1) -> 4 SGs (half reg pressure, 2x occupancy!)
//        Each tg_id.y in 0..3 processes 1/4 of unique experts (strided for balanced active-token load),
//        caches unique_experts & slot_tok_mask in threadgroup memory, and writes partial_out[4, B, 2048].
kernel void q4e_moe_down_split_q6k_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act            [[buffer(0)]], // [65, 8, 512]
    device const block_q6_K_raw* down_exps      [[buffer(1)]],
    device const block_q6_K_raw* down_sh        [[buffer(2)]],
    device const uint32_t*       unique_experts [[buffer(3)]], // [64]
    device const uint32_t*       unique_count   [[buffer(4)]], // [1]
    device const uint32_t*       slot_tok_mask  [[buffer(5)]], // [65]
    device const float*          slot_wt        [[buffer(6)]], // [65 * 8]
    device const float*          shexp_gate     [[buffer(7)]], // [B]
    device float*                partial_out    [[buffer(8)]], // [4, B, 2048]
    constant uint32_t&           B              [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup uint32_t tg_uexps[64];
    threadgroup uint32_t tg_mask[65];

    const uint32_t ucnt = unique_count[0];
    if (tid < ucnt) {
        tg_uexps[tid] = unique_experts[tid];
        tg_mask[tid]  = slot_tok_mask[tid];
    }
    if (tid == 64u) {
        tg_mask[64] = slot_tok_mask[64];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t r = tg_id.x * 4u + sg_id;
    if (r >= 2048u) return;
    const uint32_t split  = tg_id.y;
    const uint32_t is     = lane >> 4;
    const uint32_t b_mask = (1u << B) - 1u;

    float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t idx = split; idx <= ucnt; idx += 4u) {
        const uint32_t slot = (idx < ucnt) ? idx : 64u;
        uint32_t m = tg_mask[slot] & b_mask;
        if (m == 0u) continue;

        device const block_q6_K_raw* drow = ((slot < 64u)
            ? (down_exps + uint64_t(tg_uexps[slot]) * 2048u * 2u) : down_sh) + uint64_t(r) * 2u;

        if ((m & (m - 1u)) == 0u) {
            const uint32_t b = ctz(m);
            const float w_s = (slot < 64u) ? slot_wt[slot * 8u + b] : shexp_gate[b];
            device const float* xbase = act + (uint64_t(slot) * 8u + b) * 512u;
            float a0 = 0.0f;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 2u; ++bi) {
                device const float* x = xbase + (bi << 8) + lane;
                a0 += dot_q6k_blk(drow + bi, lane, is,
                                  x[0u], x[32u], x[64u], x[96u],
                                  x[128u], x[160u], x[192u], x[224u]);
            }
            tot[b] = fma(w_s, a0, tot[b]);
            continue;
        }

        uint32_t active_b[8];
        float    active_w[8];
        uint32_t n_act = 0u;
        while (m != 0u) {
            uint32_t b = ctz(m);
            m &= (m - 1u);
            active_b[n_act] = b;
            active_w[n_act] = (slot < 64u) ? slot_wt[slot * 8u + b] : shexp_gate[b];
            n_act++;
        }

        float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t bi = 0u; bi < 2u; ++bi) {
            device const block_q6_K_raw* blk = drow + bi;
            const float d = float(blk->d);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            {
                device const uint8_t* ql = blk->ql;
                device const uint8_t* qh = blk->qh;
                device const int8_t*  sc = blk->scales;
                uint8_t ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
                w0 = float(sc[is + 0u]) * float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
                w1 = float(sc[is + 2u]) * float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
                w2 = float(sc[is + 4u]) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
                w3 = float(sc[is + 6u]) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);
            }
            {
                device const uint8_t* ql = blk->ql + 64u;
                device const uint8_t* qh = blk->qh + 32u;
                device const int8_t*  sc = blk->scales + 8u;
                uint8_t ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
                w4 = float(sc[is + 0u]) * float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
                w5 = float(sc[is + 2u]) * float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
                w6 = float(sc[is + 4u]) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
                w7 = float(sc[is + 6u]) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);
            }
            const uint32_t xb_off = (bi << 8) + lane;
            for (uint32_t ai = 0u; ai < n_act; ++ai) {
                device const float* x = act + (uint64_t(slot) * 8u + active_b[ai]) * 512u + xb_off;
                float s = w0 * x[0u]   + w1 * x[32u]  + w2 * x[64u]  + w3 * x[96u]
                        + w4 * x[128u] + w5 * x[160u] + w6 * x[192u] + w7 * x[224u];
                a[ai] += d * s;
            }
        }
        for (uint32_t ai = 0u; ai < n_act; ++ai) {
            uint32_t b = active_b[ai];
            tot[b] = fma(active_w[ai], a[ai], tot[b]);
        }
    }

    for (uint32_t b = 0u; b < B; ++b) {
        float v = simd_sum(tot[b]);
        if (lane == 0u) partial_out[(uint64_t(split) * B + b) * 2048u + r] = v;
    }
}

// 10E-5. 2-Pass 2D Split-Expert Low-Register Deduplicated Down-Projection (Q4_K)
//        Pass 1: Grid = (512, 4, 1), TG = (128, 1, 1) -> 4 SGs (half reg pressure, 2x occupancy!)
kernel void q4e_moe_down_split_q4k_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act            [[buffer(0)]], // [65, 8, 512]
    device const block_q4_K_raw* down_exps      [[buffer(1)]],
    device const block_q4_K_raw* down_sh        [[buffer(2)]],
    device const uint32_t*       unique_experts [[buffer(3)]], // [64]
    device const uint32_t*       unique_count   [[buffer(4)]], // [1]
    device const uint32_t*       slot_tok_mask  [[buffer(5)]], // [65]
    device const float*          slot_wt        [[buffer(6)]], // [65 * 8]
    device const float*          shexp_gate     [[buffer(7)]], // [B]
    device float*                partial_out    [[buffer(8)]], // [4, B, 2048]
    constant uint32_t&           B              [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup uint32_t tg_uexps[64];
    threadgroup uint32_t tg_mask[65];

    const uint32_t ucnt = unique_count[0];
    if (tid < ucnt) {
        tg_uexps[tid] = unique_experts[tid];
        tg_mask[tid]  = slot_tok_mask[tid];
    }
    if (tid == 64u) {
        tg_mask[64] = slot_tok_mask[64];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t r = tg_id.x * 4u + sg_id;
    if (r >= 2048u) return;
    const uint32_t split  = tg_id.y;
    const uint32_t pair   = lane >> 3;
    const uint32_t l4     = (lane & 7u) << 2;
    const uint32_t b_mask = (1u << B) - 1u;

    float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t idx = split; idx <= ucnt; idx += 4u) {
        const uint32_t slot = (idx < ucnt) ? idx : 64u;
        uint32_t m = tg_mask[slot] & b_mask;
        if (m == 0u) continue;

        device const block_q4_K_raw* drow = ((slot < 64u)
            ? (down_exps + uint64_t(tg_uexps[slot]) * 2048u * 2u) : down_sh) + uint64_t(r) * 2u;

        if ((m & (m - 1u)) == 0u) {
            const uint32_t b = ctz(m);
            const float w_s = (slot < 64u) ? slot_wt[slot * 8u + b] : shexp_gate[b];
            device const float* xbase = act + (uint64_t(slot) * 8u + b) * 512u;
            float a0 = 0.0f;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 2u; ++bi) {
                device const float* x = xbase + (bi << 8) + (pair << 6) + l4;
                const float4 x_lo = *(device const float4*)(x);
                const float4 x_hi = *(device const float4*)(x + 32u);
                const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
                const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
                a0 += dot_q4k_blk(drow + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            }
            tot[b] = fma(w_s, a0, tot[b]);
            continue;
        }

        uint32_t active_b[8];
        float    active_w[8];
        uint32_t n_act = 0u;
        while (m != 0u) {
            uint32_t b = ctz(m);
            m &= (m - 1u);
            active_b[n_act] = b;
            active_w[n_act] = (slot < 64u) ? slot_wt[slot * 8u + b] : shexp_gate[b];
            n_act++;
        }

        float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t bi = 0u; bi < 2u; ++bi) {
            device const block_q4_K_raw* blk = drow + bi;
            const float d = float(blk->d), dm = float(blk->dmin);
            const uint32_t sc0 = *(device const uint32_t*)(blk->scales);
            const uint32_t sc1 = *(device const uint32_t*)(blk->scales + 4);
            const uint32_t sc2 = *(device const uint32_t*)(blk->scales + 8);
            uint32_t scl, ml, sch, mh;
            if (pair < 2u) {
                uint32_t sh = pair << 4;
                scl = (sc0 >> sh) & 63u; sch = (sc0 >> (sh + 8u)) & 63u;
                ml  = (sc1 >> sh) & 63u; mh  = (sc1 >> (sh + 8u)) & 63u;
            } else {
                uint32_t sh = (pair - 2u) << 4;
                uint32_t lob = (sc2 >> sh) & 0xFFu, hib = (sc2 >> (sh + 8u)) & 0xFFu;
                scl = (lob & 0xFu) | (((sc0 >> (sh + 6u)) & 3u) << 4);
                ml  = (lob >> 4)   | (((sc1 >> (sh + 6u)) & 3u) << 4);
                sch = (hib & 0xFu) | (((sc0 >> (sh + 14u)) & 3u) << 4);
                mh  = (hib >> 4)   | (((sc1 >> (sh + 14u)) & 3u) << 4);
            }
            const float dsl = d * float(scl), dml = dm * float(ml);
            const float dsh = d * float(sch), dmh = dm * float(mh);
            const uint32_t q4 = *(device const uint32_t*)(blk->qs + (lane << 2));
            const float4 ql = float4(float(q4 & 0xFu), float((q4 >> 8) & 0xFu), float((q4 >> 16) & 0xFu), float((q4 >> 24) & 0xFu));
            const float4 qh = float4(float((q4 >> 4) & 0xFu), float((q4 >> 12) & 0xFu), float((q4 >> 20) & 0xFu), float((q4 >> 28) & 0xFu));
            const uint32_t xb_off = (bi << 8) + (pair << 6) + l4;

            for (uint32_t ai = 0u; ai < n_act; ++ai) {
                device const float* x = act + (uint64_t(slot) * 8u + active_b[ai]) * 512u + xb_off;
                const float4 x_lo = *(device const float4*)(x);
                const float4 x_hi = *(device const float4*)(x + 32u);
                const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
                const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
                a[ai] += fma(dsl, dot(ql, x_lo), -(dml * xsum_lo)) + fma(dsh, dot(qh, x_hi), -(dmh * xsum_hi));
            }
        }
        for (uint32_t ai = 0u; ai < n_act; ++ai) {
            uint32_t b = active_b[ai];
            tot[b] = fma(active_w[ai], a[ai], tot[b]);
        }
    }

    for (uint32_t b = 0u; b < B; ++b) {
        float v = simd_sum(tot[b]);
        if (lane == 0u) partial_out[(uint64_t(split) * B + b) * 2048u + r] = v;
    }
}

// 10E-6. Pass 2: Sum 4 Split-Expert Partials -> y_out[B, 2048]
//        Grid = (4, B, 1), TG = (128, 1, 1) (512 float4s = 2048 floats/token)
kernel void q4e_moe_down_sum4_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* partial_in [[buffer(0)]], // [4, B, 2048]
    device float*       y_out      [[buffer(1)]], // [B, 2048]
    constant uint32_t&  B          [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t c4 = gid.x; // 0..511
    const uint32_t b  = gid.y; // 0..B-1
    if (c4 >= 512u || b >= B) return;
    const uint64_t stride = uint64_t(B) * 512u;
    const uint64_t off    = uint64_t(b) * 512u + c4;
    device const float4* p4 = (device const float4*)partial_in;
    float4 s = p4[0u * stride + off]
             + p4[1u * stride + off]
             + p4[2u * stride + off]
             + p4[3u * stride + off];
    ((device float4*)y_out)[off] = s;
}

// ----------------------------------------------------------------------------
// 10F. DFLASH2 TARGET FEATURE TAP KERNEL (4-stream HC mean at trunk layer entry!)
//      taps[tok, tap_idx, 0..hidden-1] = 0.25 * sum_{s=0..3} res_hc[tok, s, c]
//      Grid: (hidden / (4 * 128) = 4, B, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
struct Q4eTapParams {
    uint32_t B;
    uint32_t tap_idx;
    uint32_t n_taps;
    uint32_t hidden;
};

kernel void q4e_tap_hc_mean_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*    res_hc [[buffer(0)]], // [B, 4, hidden]
    device float*          taps   [[buffer(1)]], // [B, n_taps, hidden]
    constant Q4eTapParams& p      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t c4  = gid.x;
    const uint32_t tok = gid.y;
    const uint32_t h4  = p.hidden >> 2;
    if (c4 >= h4 || tok >= p.B) return;
    device const float4* src = (device const float4*)(res_hc + uint64_t(tok) * (4u * p.hidden));
    float4 mean = 0.25f * (src[0u * h4 + c4] + src[1u * h4 + c4] + src[2u * h4 + c4] + src[3u * h4 + c4]);
    device float4* dst = (device float4*)(taps + (uint64_t(tok) * p.n_taps + p.tap_idx) * p.hidden);
    dst[c4] = mean;
}

// 10F-2. DFlash2 hc_mixed Target Feature Tap (b_cur right AFTER enc_hc_mix, matching dflash.target_feature = hc_mixed!)
//        Grid: (hidden / (4 * 128) = 4, B, 1), TG: (128, 1, 1)
kernel void q4e_tap_cur_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*    cur  [[buffer(0)]], // [B, hidden]
    device float*          taps [[buffer(1)]], // [B, n_taps, hidden]
    constant Q4eTapParams& p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t c4  = gid.x;
    const uint32_t tok = gid.y;
    const uint32_t h4  = p.hidden >> 2;
    if (c4 >= h4 || tok >= p.B) return;
    device const float4* src = (device const float4*)(cur + uint64_t(tok) * p.hidden);
    device float4*       dst = (device float4*)(taps + (uint64_t(tok) * p.n_taps + p.tap_idx) * p.hidden);
    dst[c4] = src[c4];
}

// ----------------------------------------------------------------------------
// 10G. ZERO-SPILL GROUPED UNIQUE-EXPERT BATCHED MoE KERNELS (K_GRP <= 4!)
//      Deduplicates Shared Expert & colliding Routed Experts across all B tokens
//      in BOTH Gate+Up and Down while preserving exact slot=0..8 FMA reduction!
// ----------------------------------------------------------------------------

inline void unpack_q4k_blk(
    device const block_q4_K_raw* blk,
    uint32_t lane,
    uint32_t pair,
    thread float& dsl, thread float& dml,
    thread float& dsh, thread float& dmh,
    thread float4& ql, thread float4& qh
) {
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
    dsl = d * float(sc_l_u);
    dml = dm * float(m_l_u);
    dsh = d * float(sc_h_u);
    dmh = dm * float(m_h_u);
    const uint32_t q4 = *(device const uint32_t*)(blk->qs + (lane << 2));
    ql = float4(float(q4 & 0xFu), float((q4 >> 8) & 0xFu),
                float((q4 >> 16) & 0xFu), float((q4 >> 24) & 0xFu));
    qh = float4(float((q4 >> 4) & 0xFu), float((q4 >> 12) & 0xFu),
                float((q4 >> 20) & 0xFu), float((q4 >> 28) & 0xFu));
}

inline float eval_q4k_unpacked(
    float dsl, float dml, float dsh, float dmh, float4 ql, float4 qh,
    device const float* xp
) {
    const float4 x_lo = *(device const float4*)(xp);
    const float4 x_hi = *(device const float4*)(xp + 32u);
    const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
    const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
    return fma(dsl, dot(ql, x_lo), -(dml * xsum_lo)) +
           fma(dsh, dot(qh, x_hi), -(dmh * xsum_hi));
}

inline void unpack_q5k_blk(
    device const block_q5_K_raw* blk,
    uint32_t lane,
    uint32_t pair,
    uint32_t l4,
    thread float& dsl, thread float& dml,
    thread float& dsh, thread float& dmh,
    thread float4& ql, thread float4& qh
) {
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
    dsl = d * float(sc_l_u);
    dml = dm * float(m_l_u);
    dsh = d * float(sc_h_u);
    dmh = dm * float(m_h_u);
    const uint32_t q4 = *(device const uint32_t*)(blk->qs + (lane << 2));
    const uint32_t h4 = *(device const uint32_t*)(blk->qh + l4);
    const uint32_t q_lo = (q4 & 0x0F0F0F0Fu) | (((h4 >> (pair * 2u)) & 0x01010101u) << 4);
    const uint32_t q_hi = ((q4 >> 4) & 0x0F0F0F0Fu) | (((h4 >> (pair * 2u + 1u)) & 0x01010101u) << 4);
    ql = float4(float(q_lo & 0x1Fu), float((q_lo >> 8) & 0x1Fu),
                float((q_lo >> 16) & 0x1Fu), float((q_lo >> 24) & 0x1Fu));
    qh = float4(float(q_hi & 0x1Fu), float((q_hi >> 8) & 0x1Fu),
                float((q_hi >> 16) & 0x1Fu), float((q_hi >> 24) & 0x1Fu));
}

inline void unpack_q6k_blk(
    device const block_q6_K_raw* blk,
    uint32_t lane,
    uint32_t is,
    thread float& d,
    thread float& w0, thread float& w1, thread float& w2, thread float& w3,
    thread float& w4, thread float& w5, thread float& w6, thread float& w7
) {
    d = float(blk->d);
    {
        device const uint8_t* ql = blk->ql;
        device const uint8_t* qh = blk->qh;
        device const int8_t*  sc = blk->scales;
        uint8_t ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
        w0 = float(sc[is + 0u]) * float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
        w1 = float(sc[is + 2u]) * float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
        w2 = float(sc[is + 4u]) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
        w3 = float(sc[is + 6u]) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);
    }
    {
        device const uint8_t* ql = blk->ql + 64u;
        device const uint8_t* qh = blk->qh + 32u;
        device const int8_t*  sc = blk->scales + 8u;
        uint8_t ql0 = ql[lane], ql1 = ql[lane + 32u], qhv = qh[lane];
        w4 = float(sc[is + 0u]) * float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
        w5 = float(sc[is + 2u]) * float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
        w6 = float(sc[is + 4u]) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
        w7 = float(sc[is + 6u]) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);
    }
}

inline float eval_q6k_unpacked(
    float d,
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    device const float* xp
) {
    float sum = (w0 * xp[0u]   + w1 * xp[32u]  + w2 * xp[64u]  + w3 * xp[96u])
              + (w4 * xp[128u] + w5 * xp[160u] + w6 * xp[192u] + w7 * xp[224u]);
    return d * sum;
}

// 10G-1. Batched Per-Token Router Top-8 Softmax + Grouped Unique-Expert Schedule (K_GRP <= 4)
//        Grid: (1, 1, 1), TG: (32, 1, 1)
//        Each gate_up_sched[g] = uint2((cnt << 16) | eid_key, ts0 | (ts1<<8) | (ts2<<16) | (ts3<<24))
//        where eid_key==0 is Shared Expert, eid_key>=1 is Routed Expert (eid_key-1), and ts = (b<<4) | slot.
kernel void q4e_moe_topk_mb(
    device ExpertTrapState* trap [[buffer(30)]],
    constant uint32_t& n_experts [[buffer(5)]],
    device const int32_t* slot_table [[buffer(6)]],
    constant uint32_t& layer_idx [[buffer(7)]],
    device ExpertStepSlotObs* step_obs [[buffer(8)]],
    device const float* logits        [[buffer(0)]], // [B, 256]
    device uint32_t*    expert_ids    [[buffer(1)]], // [B, 8]
    device float*       expert_wts    [[buffer(2)]], // [B, 8]
    device uint2*       gate_up_sched [[buffer(3)]], // [9 * B] grouped unique-expert schedule
    constant uint32_t&  B             [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup uint32_t tg_raw[72];
    threadgroup uint2    tg_grp[72];
    uint32_t sched_cnt = 0u;

    for (uint32_t b = 0u; b < B; ++b) {
        device const float* lb = logits + uint64_t(b) * 256u;
        float vals[8];
        uint32_t ids[8];
        float local_max = -1e30f;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            uint32_t idx = lane + j * 32u;
            ids[j] = idx;
            vals[j] = idx < n_experts ? lb[idx] : -1e30f;
            local_max = max(local_max, vals[j]);
        }
        const float global_max = simd_max(local_max);

        float chosen_w[8];
        float sum_w = 0.0f;
        device uint32_t* eids = expert_ids + uint64_t(b) * 8u;
        device float*    ewts = expert_wts + uint64_t(b) * 8u;
        for (uint32_t k = 0; k < 8u; ++k) {
            float best_v = -1e30f;
            uint32_t best_j = 0u;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                if (vals[j] > best_v) { best_v = vals[j]; best_j = j; }
            }
            float win_v = simd_max(best_v);
            bool is_win = (best_v == win_v);
            uint32_t win_id = simd_min(is_win ? ids[best_j] : 0xFFFFFFFFu);
            if (is_win && ids[best_j] == win_id) vals[best_j] = -1e30f;

            uint32_t safe_id = (win_id < n_experts) ? win_id : 0u;
            float safe_v = (win_id < n_experts) ? win_v : global_max;
            if (lane == 0u) {
                eids[k] = safe_id;
                float w = exp(safe_v - global_max);
                chosen_w[k] = w;
                sum_w += w;
                tg_raw[sched_cnt++] = ((safe_id + 1u) << 16) | (b << 8) | k;
            }
        }
        if (lane == 0u) {
            float inv = 1.0f / max(sum_w, 1e-12f);
            for (uint32_t k = 0; k < 8u; ++k) ewts[k] = chosen_w[k] * inv;
            tg_raw[sched_cnt++] = (b << 8) | 8u; // key_hi = 0 -> shared expert grouped first!
        }
    }

    uint32_t grp_cnt = 0u;
    if (lane == 0u) {
        // Insertion sort <= 72 entries (~1 us): groups shared expert & identical routed experts contiguously!
        for (uint32_t i = 1u; i < sched_cnt; ++i) {
            uint32_t key = tg_raw[i];
            int j = int(i) - 1;
            while (j >= 0 && tg_raw[j] > key) {
                tg_raw[j + 1] = tg_raw[j];
                j--;
            }
            tg_raw[j + 1] = key;
        }
        // Pack runs of identical eid_key into chunks of 1..4 (b, slot) pairs
        uint32_t idx = 0u;
        while (idx < sched_cnt) {
            uint32_t key_id  = tg_raw[idx] >> 16;
            uint32_t pack_ts = 0u;
            uint32_t c       = 0u;
            while (idx < sched_cnt && (tg_raw[idx] >> 16) == key_id && c < 4u) {
                uint32_t entry = tg_raw[idx++];
                uint32_t b_i   = (entry >> 8) & 0x7u;
                uint32_t s_i   = entry & 0xFu;
                pack_ts |= (((b_i << 4) | s_i) << (c * 8u));
                c++;
            }
            tg_grp[grp_cnt++] = uint2((c << 16) | key_id, pack_ts);
        }
    }
    bool hit = true;
    if (lane == 0u) {
        hit = q4e_route_slots(expert_ids, expert_wts, slot_table, trap, step_obs, layer_idx, B);
    }
    const uint32_t all_hit = simd_broadcast(uint(hit), 0u);
    const uint32_t total = simd_broadcast(sched_cnt, 0u);
    const uint32_t n_grp = simd_broadcast(grp_cnt, 0u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t i = lane; i < total; i += 32u) {
        uint2 group = (i < n_grp) ? tg_grp[i] : uint2(0u, 0u);
        uint key = group.x & 0xffffu;
        if (all_hit && key) group.x = (group.x & 0xffff0000u) | (uint(slot_table[key - 1u]) + 1u);
        gate_up_sched[i] = group;
    }
    if (!all_hit) {
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0u) trap->tripped = 1u;
    }
}

// 10G-2. Grouped Unique-Expert 2-Row/SG Gate+Up+SiLU (Q4_K / Q5_K / Q6_K / Q8_0!)
//        run_mask: bit 0 = routed (eid_key > 0), bit 1 = shared (eid_key == 0).
kernel void q4e_moe_gate_up_slc_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          x             [[buffer(0)]], // [B, 2048]
    device const block_q4_K_raw* gate_exps     [[buffer(1)]],
    device const block_q4_K_raw* up_exps       [[buffer(2)]],
    device const block_q4_K_raw* gate_sh       [[buffer(3)]],
    device const block_q4_K_raw* up_sh         [[buffer(4)]],
    device const uint2*          gate_up_sched [[buffer(5)]], // [9 * B] grouped unique-expert schedule
    device float*                act_out       [[buffer(6)]], // [B, 9, 512]
    constant uint32_t&           sched_base    [[buffer(7)]],
    constant uint32_t&           run_mask      [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint2 grp = gate_up_sched[sched_base + tg_id.y];
    const uint32_t cnt = grp.x >> 16;
    if (cnt == 0u) return;

    const uint32_t eid_key = grp.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 2u;
    const uint32_t r1 = r0 + 1u;
    if (r0 >= 512u) return;

    device const block_q4_K_raw* wg0 = ((eid_key > 0u) ? (gate_exps + uint64_t(eid_key - 1u) * 512u * 8u) : gate_sh) + uint64_t(r0) * 8u;
    device const block_q4_K_raw* wg1 = wg0 + 8u;
    device const block_q4_K_raw* wu0 = ((eid_key > 0u) ? (up_exps   + uint64_t(eid_key - 1u) * 512u * 8u) : up_sh)   + uint64_t(r0) * 8u;
    device const block_q4_K_raw* wu1 = wu0 + 8u;

    const uint32_t pair = lane >> 3;
    const uint32_t l4   = (lane & 7u) << 2;

    const uint32_t ts0 = grp.y & 0xFFu;
    const uint32_t b0  = ts0 >> 4;
    const uint32_t s0  = ts0 & 0xFu;

    if (cnt == 1u) {
        device const float* xb_ptr = x + uint64_t(b0) * 2048u;
        float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            const uint32_t xb = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = *(device const float4*)(xb_ptr + xb);
            const float4 x_hi = *(device const float4*)(xb_ptr + xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

            ga0 += dot_q4k_blk(wg0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            ga1 += dot_q4k_blk(wg1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            ua0 += dot_q4k_blk(wu0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            ua1 += dot_q4k_blk(wu1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        }
        ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
        ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);
        if (lane == 0u) {
            device float* dst = act_out + (uint64_t(b0) * 9u + s0) * 512u;
            dst[r0] = (ga0 / (1.0f + exp(-ga0))) * ua0;
            dst[r1] = (ga1 / (1.0f + exp(-ga1))) * ua1;
        }
        return;
    }

    const uint32_t ts1 = (grp.y >> 8)  & 0xFFu;
    const uint32_t ts2 = (grp.y >> 16) & 0xFFu;
    const uint32_t ts3 = (grp.y >> 24) & 0xFFu;
    const uint32_t b1 = ts1 >> 4, s1 = ts1 & 0xFu;
    const uint32_t b2 = ts2 >> 4, s2 = ts2 & 0xFu;
    const uint32_t b3 = ts3 >> 4, s3 = ts3 & 0xFu;

    device const float* x0p = x + uint64_t(b0) * 2048u;
    device const float* x1p = x + uint64_t(b1) * 2048u;
    device const float* x2p = x + uint64_t(b2) * 2048u;
    device const float* x3p = x + uint64_t(b3) * 2048u;

    float ga0_0 = 0.0f, ga0_1 = 0.0f, ga0_2 = 0.0f, ga0_3 = 0.0f;
    float ga1_0 = 0.0f, ga1_1 = 0.0f, ga1_2 = 0.0f, ga1_3 = 0.0f;
    float ua0_0 = 0.0f, ua0_1 = 0.0f, ua0_2 = 0.0f, ua0_3 = 0.0f;
    float ua1_0 = 0.0f, ua1_1 = 0.0f, ua1_2 = 0.0f, ua1_3 = 0.0f;

    for (uint32_t bi = 0u; bi < 8u; ++bi) {
        const uint32_t xb = (bi << 8) + (pair << 6) + l4;
        float dsl, dml, dsh, dmh;
        float4 ql, qh;

        unpack_q4k_blk(wg0 + bi, lane, pair, dsl, dml, dsh, dmh, ql, qh);
        ga0_0 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x0p + xb);
        ga0_1 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x1p + xb);
        if (cnt > 2u) ga0_2 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x2p + xb);
        if (cnt > 3u) ga0_3 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x3p + xb);

        unpack_q4k_blk(wg1 + bi, lane, pair, dsl, dml, dsh, dmh, ql, qh);
        ga1_0 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x0p + xb);
        ga1_1 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x1p + xb);
        if (cnt > 2u) ga1_2 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x2p + xb);
        if (cnt > 3u) ga1_3 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x3p + xb);

        unpack_q4k_blk(wu0 + bi, lane, pair, dsl, dml, dsh, dmh, ql, qh);
        ua0_0 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x0p + xb);
        ua0_1 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x1p + xb);
        if (cnt > 2u) ua0_2 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x2p + xb);
        if (cnt > 3u) ua0_3 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x3p + xb);

        unpack_q4k_blk(wu1 + bi, lane, pair, dsl, dml, dsh, dmh, ql, qh);
        ua1_0 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x0p + xb);
        ua1_1 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x1p + xb);
        if (cnt > 2u) ua1_2 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x2p + xb);
        if (cnt > 3u) ua1_3 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x3p + xb);
    }

    auto st_pair = [&](uint32_t bi_t, uint32_t si_t, float g0, float g1, float u0, float u1) {
        g0 = simd_sum(g0); g1 = simd_sum(g1);
        u0 = simd_sum(u0); u1 = simd_sum(u1);
        if (lane == 0u) {
            device float* dst = act_out + (uint64_t(bi_t) * 9u + si_t) * 512u;
            dst[r0] = (g0 / (1.0f + exp(-g0))) * u0;
            dst[r1] = (g1 / (1.0f + exp(-g1))) * u1;
        }
    };
    st_pair(b0, s0, ga0_0, ga1_0, ua0_0, ua1_0);
    st_pair(b1, s1, ga0_1, ga1_1, ua0_1, ua1_1);
    if (cnt > 2u) st_pair(b2, s2, ga0_2, ga1_2, ua0_2, ua1_2);
    if (cnt > 3u) st_pair(b3, s3, ga0_3, ga1_3, ua0_3, ua1_3);
}

kernel void q4e_moe_gate_up_q5k_slc_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          x             [[buffer(0)]],
    device const block_q5_K_raw* gate_exps     [[buffer(1)]],
    device const block_q5_K_raw* up_exps       [[buffer(2)]],
    device const block_q5_K_raw* gate_sh       [[buffer(3)]],
    device const block_q5_K_raw* up_sh         [[buffer(4)]],
    device const uint2*          gate_up_sched [[buffer(5)]],
    device float*                act_out       [[buffer(6)]],
    constant uint32_t&           sched_base    [[buffer(7)]],
    constant uint32_t&           run_mask      [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint2 grp = gate_up_sched[sched_base + tg_id.y];
    const uint32_t cnt = grp.x >> 16;
    if (cnt == 0u) return;

    const uint32_t eid_key = grp.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 2u;
    const uint32_t r1 = r0 + 1u;
    if (r0 >= 512u) return;

    device const block_q5_K_raw* wg0 = ((eid_key > 0u) ? (gate_exps + uint64_t(eid_key - 1u) * 512u * 8u) : gate_sh) + uint64_t(r0) * 8u;
    device const block_q5_K_raw* wg1 = wg0 + 8u;
    device const block_q5_K_raw* wu0 = ((eid_key > 0u) ? (up_exps   + uint64_t(eid_key - 1u) * 512u * 8u) : up_sh)   + uint64_t(r0) * 8u;
    device const block_q5_K_raw* wu1 = wu0 + 8u;

    const uint32_t pair = lane >> 3;
    const uint32_t l4   = (lane & 7u) << 2;

    const uint32_t ts0 = grp.y & 0xFFu;
    const uint32_t b0  = ts0 >> 4;
    const uint32_t s0  = ts0 & 0xFu;

    if (cnt == 1u) {
        device const float* xb_ptr = x + uint64_t(b0) * 2048u;
        float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            const uint32_t xb = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = *(device const float4*)(xb_ptr + xb);
            const float4 x_hi = *(device const float4*)(xb_ptr + xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

            ga0 += dot_q5k_blk(wg0 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            ga1 += dot_q5k_blk(wg1 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            ua0 += dot_q5k_blk(wu0 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            ua1 += dot_q5k_blk(wu1 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        }
        ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
        ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);
        if (lane == 0u) {
            device float* dst = act_out + (uint64_t(b0) * 9u + s0) * 512u;
            dst[r0] = (ga0 / (1.0f + exp(-ga0))) * ua0;
            dst[r1] = (ga1 / (1.0f + exp(-ga1))) * ua1;
        }
        return;
    }

    const uint32_t ts1 = (grp.y >> 8)  & 0xFFu;
    const uint32_t ts2 = (grp.y >> 16) & 0xFFu;
    const uint32_t ts3 = (grp.y >> 24) & 0xFFu;
    const uint32_t b1 = ts1 >> 4, s1 = ts1 & 0xFu;
    const uint32_t b2 = ts2 >> 4, s2 = ts2 & 0xFu;
    const uint32_t b3 = ts3 >> 4, s3 = ts3 & 0xFu;

    device const float* x0p = x + uint64_t(b0) * 2048u;
    device const float* x1p = x + uint64_t(b1) * 2048u;
    device const float* x2p = x + uint64_t(b2) * 2048u;
    device const float* x3p = x + uint64_t(b3) * 2048u;

    float ga0_0 = 0.0f, ga0_1 = 0.0f, ga0_2 = 0.0f, ga0_3 = 0.0f;
    float ga1_0 = 0.0f, ga1_1 = 0.0f, ga1_2 = 0.0f, ga1_3 = 0.0f;
    float ua0_0 = 0.0f, ua0_1 = 0.0f, ua0_2 = 0.0f, ua0_3 = 0.0f;
    float ua1_0 = 0.0f, ua1_1 = 0.0f, ua1_2 = 0.0f, ua1_3 = 0.0f;

    for (uint32_t bi = 0u; bi < 8u; ++bi) {
        const uint32_t xb = (bi << 8) + (pair << 6) + l4;
        float dsl, dml, dsh, dmh;
        float4 ql, qh;

        unpack_q5k_blk(wg0 + bi, lane, pair, l4, dsl, dml, dsh, dmh, ql, qh);
        ga0_0 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x0p + xb);
        ga0_1 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x1p + xb);
        if (cnt > 2u) ga0_2 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x2p + xb);
        if (cnt > 3u) ga0_3 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x3p + xb);

        unpack_q5k_blk(wg1 + bi, lane, pair, l4, dsl, dml, dsh, dmh, ql, qh);
        ga1_0 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x0p + xb);
        ga1_1 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x1p + xb);
        if (cnt > 2u) ga1_2 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x2p + xb);
        if (cnt > 3u) ga1_3 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x3p + xb);

        unpack_q5k_blk(wu0 + bi, lane, pair, l4, dsl, dml, dsh, dmh, ql, qh);
        ua0_0 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x0p + xb);
        ua0_1 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x1p + xb);
        if (cnt > 2u) ua0_2 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x2p + xb);
        if (cnt > 3u) ua0_3 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x3p + xb);

        unpack_q5k_blk(wu1 + bi, lane, pair, l4, dsl, dml, dsh, dmh, ql, qh);
        ua1_0 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x0p + xb);
        ua1_1 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x1p + xb);
        if (cnt > 2u) ua1_2 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x2p + xb);
        if (cnt > 3u) ua1_3 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x3p + xb);
    }

    auto st_pair = [&](uint32_t bi_t, uint32_t si_t, float g0, float g1, float u0, float u1) {
        g0 = simd_sum(g0); g1 = simd_sum(g1);
        u0 = simd_sum(u0); u1 = simd_sum(u1);
        if (lane == 0u) {
            device float* dst = act_out + (uint64_t(bi_t) * 9u + si_t) * 512u;
            dst[r0] = (g0 / (1.0f + exp(-g0))) * u0;
            dst[r1] = (g1 / (1.0f + exp(-g1))) * u1;
        }
    };
    st_pair(b0, s0, ga0_0, ga1_0, ua0_0, ua1_0);
    st_pair(b1, s1, ga0_1, ga1_1, ua0_1, ua1_1);
    if (cnt > 2u) st_pair(b2, s2, ga0_2, ga1_2, ua0_2, ua1_2);
    if (cnt > 3u) st_pair(b3, s3, ga0_3, ga1_3, ua0_3, ua1_3);
}

kernel void q4e_moe_gate_up_q6k_slc_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          x             [[buffer(0)]],
    device const block_q6_K_raw* gate_exps     [[buffer(1)]],
    device const block_q6_K_raw* up_exps       [[buffer(2)]],
    device const block_q6_K_raw* gate_sh       [[buffer(3)]],
    device const block_q6_K_raw* up_sh         [[buffer(4)]],
    device const uint2*          gate_up_sched [[buffer(5)]],
    device float*                act_out       [[buffer(6)]],
    constant uint32_t&           sched_base    [[buffer(7)]],
    constant uint32_t&           run_mask      [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint2 grp = gate_up_sched[sched_base + tg_id.y];
    const uint32_t cnt = grp.x >> 16;
    if (cnt == 0u) return;

    const uint32_t eid_key = grp.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 2u;
    const uint32_t r1 = r0 + 1u;
    if (r0 >= 512u) return;

    device const block_q6_K_raw* wg0 = ((eid_key > 0u) ? (gate_exps + uint64_t(eid_key - 1u) * 512u * 8u) : gate_sh) + uint64_t(r0) * 8u;
    device const block_q6_K_raw* wg1 = wg0 + 8u;
    device const block_q6_K_raw* wu0 = ((eid_key > 0u) ? (up_exps   + uint64_t(eid_key - 1u) * 512u * 8u) : up_sh)   + uint64_t(r0) * 8u;
    device const block_q6_K_raw* wu1 = wu0 + 8u;
    const uint32_t is = lane >> 4;

    const uint32_t ts0 = grp.y & 0xFFu;
    const uint32_t b0  = ts0 >> 4;
    const uint32_t s0  = ts0 & 0xFu;

    if (cnt == 1u) {
        device const float* xb_ptr = x + uint64_t(b0) * 2048u;
        float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            const uint32_t xb = (bi << 8) + lane;
            const float x0 = xb_ptr[xb + 0u],   x1 = xb_ptr[xb + 32u];
            const float x2 = xb_ptr[xb + 64u],  x3 = xb_ptr[xb + 96u];
            const float x4 = xb_ptr[xb + 128u], x5 = xb_ptr[xb + 160u];
            const float x6 = xb_ptr[xb + 192u], x7 = xb_ptr[xb + 224u];
            ga0 += dot_q6k_blk(wg0 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            ga1 += dot_q6k_blk(wg1 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            ua0 += dot_q6k_blk(wu0 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            ua1 += dot_q6k_blk(wu1 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        }
        ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
        ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);
        if (lane == 0u) {
            device float* dst = act_out + (uint64_t(b0) * 9u + s0) * 512u;
            dst[r0] = (ga0 / (1.0f + exp(-ga0))) * ua0;
            dst[r1] = (ga1 / (1.0f + exp(-ga1))) * ua1;
        }
        return;
    }

    const uint32_t ts1 = (grp.y >> 8)  & 0xFFu;
    const uint32_t ts2 = (grp.y >> 16) & 0xFFu;
    const uint32_t ts3 = (grp.y >> 24) & 0xFFu;
    const uint32_t b1 = ts1 >> 4, s1 = ts1 & 0xFu;
    const uint32_t b2 = ts2 >> 4, s2 = ts2 & 0xFu;
    const uint32_t b3 = ts3 >> 4, s3 = ts3 & 0xFu;

    device const float* x0p = x + uint64_t(b0) * 2048u;
    device const float* x1p = x + uint64_t(b1) * 2048u;
    device const float* x2p = x + uint64_t(b2) * 2048u;
    device const float* x3p = x + uint64_t(b3) * 2048u;

    float ga0_0 = 0.0f, ga0_1 = 0.0f, ga0_2 = 0.0f, ga0_3 = 0.0f;
    float ga1_0 = 0.0f, ga1_1 = 0.0f, ga1_2 = 0.0f, ga1_3 = 0.0f;
    float ua0_0 = 0.0f, ua0_1 = 0.0f, ua0_2 = 0.0f, ua0_3 = 0.0f;
    float ua1_0 = 0.0f, ua1_1 = 0.0f, ua1_2 = 0.0f, ua1_3 = 0.0f;

    for (uint32_t bi = 0u; bi < 8u; ++bi) {
        const uint32_t xb = (bi << 8) + lane;
        float dv, w0, w1, w2, w3, w4, w5, w6, w7;

        unpack_q6k_blk(wg0 + bi, lane, is, dv, w0, w1, w2, w3, w4, w5, w6, w7);
        ga0_0 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x0p + xb);
        ga0_1 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x1p + xb);
        if (cnt > 2u) ga0_2 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x2p + xb);
        if (cnt > 3u) ga0_3 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x3p + xb);

        unpack_q6k_blk(wg1 + bi, lane, is, dv, w0, w1, w2, w3, w4, w5, w6, w7);
        ga1_0 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x0p + xb);
        ga1_1 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x1p + xb);
        if (cnt > 2u) ga1_2 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x2p + xb);
        if (cnt > 3u) ga1_3 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x3p + xb);

        unpack_q6k_blk(wu0 + bi, lane, is, dv, w0, w1, w2, w3, w4, w5, w6, w7);
        ua0_0 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x0p + xb);
        ua0_1 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x1p + xb);
        if (cnt > 2u) ua0_2 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x2p + xb);
        if (cnt > 3u) ua0_3 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x3p + xb);

        unpack_q6k_blk(wu1 + bi, lane, is, dv, w0, w1, w2, w3, w4, w5, w6, w7);
        ua1_0 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x0p + xb);
        ua1_1 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x1p + xb);
        if (cnt > 2u) ua1_2 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x2p + xb);
        if (cnt > 3u) ua1_3 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x3p + xb);
    }

    auto st_pair = [&](uint32_t bi_t, uint32_t si_t, float g0, float g1, float u0, float u1) {
        g0 = simd_sum(g0); g1 = simd_sum(g1);
        u0 = simd_sum(u0); u1 = simd_sum(u1);
        if (lane == 0u) {
            device float* dst = act_out + (uint64_t(bi_t) * 9u + si_t) * 512u;
            dst[r0] = (g0 / (1.0f + exp(-g0))) * u0;
            dst[r1] = (g1 / (1.0f + exp(-g1))) * u1;
        }
    };
    st_pair(b0, s0, ga0_0, ga1_0, ua0_0, ua1_0);
    st_pair(b1, s1, ga0_1, ga1_1, ua0_1, ua1_1);
    if (cnt > 2u) st_pair(b2, s2, ga0_2, ga1_2, ua0_2, ua1_2);
    if (cnt > 3u) st_pair(b3, s3, ga0_3, ga1_3, ua0_3, ua1_3);
}

kernel void q4e_moe_gate_up_q8_0_slc_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          x             [[buffer(0)]],
    device const block_q8_0_raw* gate_exps     [[buffer(1)]],
    device const block_q8_0_raw* up_exps       [[buffer(2)]],
    device const block_q8_0_raw* gate_sh       [[buffer(3)]],
    device const block_q8_0_raw* up_sh         [[buffer(4)]],
    device const uint2*          gate_up_sched [[buffer(5)]],
    device float*                act_out       [[buffer(6)]],
    constant uint32_t&           sched_base    [[buffer(7)]],
    constant uint32_t&           run_mask      [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint2 grp = gate_up_sched[sched_base + tg_id.y];
    const uint32_t cnt = grp.x >> 16;
    if (cnt == 0u) return;

    const uint32_t eid_key = grp.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 2u;
    const uint32_t r1 = r0 + 1u;
    if (r0 >= 512u) return;

    device const block_q8_0_raw* wg0 = ((eid_key > 0u) ? (gate_exps + uint64_t(eid_key - 1u) * 512u * 64u) : gate_sh) + uint64_t(r0) * 64u;
    device const block_q8_0_raw* wg1 = wg0 + 64u;
    device const block_q8_0_raw* wu0 = ((eid_key > 0u) ? (up_exps   + uint64_t(eid_key - 1u) * 512u * 64u) : up_sh)   + uint64_t(r0) * 64u;
    device const block_q8_0_raw* wu1 = wu0 + 64u;

    const uint32_t b_sub = lane >> 3;
    const uint32_t e_sub = (lane & 7u) << 2;

    const uint32_t ts0 = grp.y & 0xFFu;
    const uint32_t b0  = ts0 >> 4;
    const uint32_t s0  = ts0 & 0xFu;

    if (cnt == 1u) {
        device const float* xb_ptr = x + uint64_t(b0) * 2048u;
        float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
        for (uint32_t bi = 0u; bi < 64u; bi += 4u) {
            const uint32_t bidx = bi + b_sub;
            const float4 xv = *(device const float4*)(xb_ptr + (bidx << 5) + e_sub);
            ga0 += dot_q8_0_4(wg0 + bidx, e_sub, xv);
            ga1 += dot_q8_0_4(wg1 + bidx, e_sub, xv);
            ua0 += dot_q8_0_4(wu0 + bidx, e_sub, xv);
            ua1 += dot_q8_0_4(wu1 + bidx, e_sub, xv);
        }
        ga0 = simd_sum(ga0); ga1 = simd_sum(ga1);
        ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);
        if (lane == 0u) {
            device float* dst = act_out + (uint64_t(b0) * 9u + s0) * 512u;
            dst[r0] = (ga0 / (1.0f + exp(-ga0))) * ua0;
            dst[r1] = (ga1 / (1.0f + exp(-ga1))) * ua1;
        }
        return;
    }

    const uint32_t ts1 = (grp.y >> 8)  & 0xFFu;
    const uint32_t ts2 = (grp.y >> 16) & 0xFFu;
    const uint32_t ts3 = (grp.y >> 24) & 0xFFu;
    const uint32_t b1 = ts1 >> 4, s1 = ts1 & 0xFu;
    const uint32_t b2 = ts2 >> 4, s2 = ts2 & 0xFu;
    const uint32_t b3 = ts3 >> 4, s3 = ts3 & 0xFu;

    device const float* x0p = x + uint64_t(b0) * 2048u;
    device const float* x1p = x + uint64_t(b1) * 2048u;
    device const float* x2p = x + uint64_t(b2) * 2048u;
    device const float* x3p = x + uint64_t(b3) * 2048u;

    float ga0_0 = 0.0f, ga0_1 = 0.0f, ga0_2 = 0.0f, ga0_3 = 0.0f;
    float ga1_0 = 0.0f, ga1_1 = 0.0f, ga1_2 = 0.0f, ga1_3 = 0.0f;
    float ua0_0 = 0.0f, ua0_1 = 0.0f, ua0_2 = 0.0f, ua0_3 = 0.0f;
    float ua1_0 = 0.0f, ua1_1 = 0.0f, ua1_2 = 0.0f, ua1_3 = 0.0f;

    for (uint32_t bi = 0u; bi < 64u; bi += 4u) {
        const uint32_t bidx = bi + b_sub;
        const uint32_t xoff = (bidx << 5) + e_sub;
        const float4 x0 = *(device const float4*)(x0p + xoff);
        const float4 x1 = *(device const float4*)(x1p + xoff);
        const float4 x2 = (cnt > 2u) ? *(device const float4*)(x2p + xoff) : float4(0.0f);
        const float4 x3 = (cnt > 3u) ? *(device const float4*)(x3p + xoff) : float4(0.0f);

        {
            const float4 wv = float4(char4(*(device const packed_char4*)(wg0[bidx].qs + e_sub))) * float(wg0[bidx].d);
            ga0_0 += dot(wv, x0); ga0_1 += dot(wv, x1);
            if (cnt > 2u) ga0_2 += dot(wv, x2);
            if (cnt > 3u) ga0_3 += dot(wv, x3);
        }
        {
            const float4 wv = float4(char4(*(device const packed_char4*)(wg1[bidx].qs + e_sub))) * float(wg1[bidx].d);
            ga1_0 += dot(wv, x0); ga1_1 += dot(wv, x1);
            if (cnt > 2u) ga1_2 += dot(wv, x2);
            if (cnt > 3u) ga1_3 += dot(wv, x3);
        }
        {
            const float4 wv = float4(char4(*(device const packed_char4*)(wu0[bidx].qs + e_sub))) * float(wu0[bidx].d);
            ua0_0 += dot(wv, x0); ua0_1 += dot(wv, x1);
            if (cnt > 2u) ua0_2 += dot(wv, x2);
            if (cnt > 3u) ua0_3 += dot(wv, x3);
        }
        {
            const float4 wv = float4(char4(*(device const packed_char4*)(wu1[bidx].qs + e_sub))) * float(wu1[bidx].d);
            ua1_0 += dot(wv, x0); ua1_1 += dot(wv, x1);
            if (cnt > 2u) ua1_2 += dot(wv, x2);
            if (cnt > 3u) ua1_3 += dot(wv, x3);
        }
    }

    auto st_pair = [&](uint32_t bi_t, uint32_t si_t, float g0, float g1, float u0, float u1) {
        g0 = simd_sum(g0); g1 = simd_sum(g1);
        u0 = simd_sum(u0); u1 = simd_sum(u1);
        if (lane == 0u) {
            device float* dst = act_out + (uint64_t(bi_t) * 9u + si_t) * 512u;
            dst[r0] = (g0 / (1.0f + exp(-g0))) * u0;
            dst[r1] = (g1 / (1.0f + exp(-g1))) * u1;
        }
    };
    st_pair(b0, s0, ga0_0, ga1_0, ua0_0, ua1_0);
    st_pair(b1, s1, ga0_1, ga1_1, ua0_1, ua1_1);
    if (cnt > 2u) st_pair(b2, s2, ga0_2, ga1_2, ua0_2, ua1_2);
    if (cnt > 3u) st_pair(b3, s3, ga0_3, ga1_3, ua0_3, ua1_3);
}

// 10G-3. Grouped Unique-Expert 2-Row/SG Down-Projection Q6_K / Q4_K / Q5_K / Q8_0
kernel void q4e_moe_down_q6k_grp_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act           [[buffer(0)]], // [B, 9, 512]
    device const block_q6_K_raw* down_exps     [[buffer(1)]],
    device const block_q6_K_raw* down_sh       [[buffer(2)]],
    device const uint2*          gate_up_sched [[buffer(3)]], // [9 * B]
    device float*                down_out      [[buffer(4)]], // [B, 9, 2048]
    constant uint32_t&           sched_base    [[buffer(5)]],
    constant uint32_t&           run_mask      [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint2 grp = gate_up_sched[sched_base + tg_id.y];
    const uint32_t cnt = grp.x >> 16;
    if (cnt == 0u) return;

    const uint32_t eid_key = grp.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 2u;
    const uint32_t r1 = r0 + 1u;
    if (r0 >= 2048u) return;

    device const block_q6_K_raw* d0 = ((eid_key > 0u) ? (down_exps + uint64_t(eid_key - 1u) * 2048u * 2u) : down_sh) + uint64_t(r0) * 2u;
    device const block_q6_K_raw* d1 = d0 + 2u;
    const uint32_t is = lane >> 4;

    const uint32_t ts0 = grp.y & 0xFFu;
    const uint32_t slot0 = (ts0 >> 4) * 9u + (ts0 & 0xFu);

    if (cnt == 1u) {
        device const float* x0p = act + uint64_t(slot0) * 512u;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 2u; ++bi) {
            const uint32_t xb = (bi << 8) + lane;
            const float x0 = x0p[xb + 0u],   x1 = x0p[xb + 32u];
            const float x2 = x0p[xb + 64u],  x3 = x0p[xb + 96u];
            const float x4 = x0p[xb + 128u], x5 = x0p[xb + 160u];
            const float x6 = x0p[xb + 192u], x7 = x0p[xb + 224u];
            a0 += dot_q6k_blk(d0 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a1 += dot_q6k_blk(d1 + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (lane == 0u) {
            device float* dst = down_out + uint64_t(slot0) * 2048u;
            dst[r0] = a0; dst[r1] = a1;
        }
        return;
    }

    const uint32_t ts1 = (grp.y >> 8)  & 0xFFu;
    const uint32_t ts2 = (grp.y >> 16) & 0xFFu;
    const uint32_t ts3 = (grp.y >> 24) & 0xFFu;
    const uint32_t slot1 = (ts1 >> 4) * 9u + (ts1 & 0xFu);
    const uint32_t slot2 = (ts2 >> 4) * 9u + (ts2 & 0xFu);
    const uint32_t slot3 = (ts3 >> 4) * 9u + (ts3 & 0xFu);

    device const float* x0p = act + uint64_t(slot0) * 512u;
    device const float* x1p = act + uint64_t(slot1) * 512u;
    device const float* x2p = act + uint64_t(slot2) * 512u;
    device const float* x3p = act + uint64_t(slot3) * 512u;

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    #pragma unroll
    for (uint32_t bi = 0u; bi < 2u; ++bi) {
        const uint32_t xb = (bi << 8) + lane;
        float dv, w0, w1, w2, w3, w4, w5, w6, w7;

        unpack_q6k_blk(d0 + bi, lane, is, dv, w0, w1, w2, w3, w4, w5, w6, w7);
        a0_0 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x0p + xb);
        a0_1 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x1p + xb);
        if (cnt > 2u) a0_2 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x2p + xb);
        if (cnt > 3u) a0_3 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x3p + xb);

        unpack_q6k_blk(d1 + bi, lane, is, dv, w0, w1, w2, w3, w4, w5, w6, w7);
        a1_0 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x0p + xb);
        a1_1 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x1p + xb);
        if (cnt > 2u) a1_2 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x2p + xb);
        if (cnt > 3u) a1_3 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x3p + xb);
    }

    auto st_down = [&](uint32_t sl, float v0, float v1) {
        v0 = simd_sum(v0); v1 = simd_sum(v1);
        if (lane == 0u) {
            device float* dst = down_out + uint64_t(sl) * 2048u;
            dst[r0] = v0; dst[r1] = v1;
        }
    };
    st_down(slot0, a0_0, a1_0);
    st_down(slot1, a0_1, a1_1);
    if (cnt > 2u) st_down(slot2, a0_2, a1_2);
    if (cnt > 3u) st_down(slot3, a0_3, a1_3);
}

kernel void q4e_moe_down_q4k_grp_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act           [[buffer(0)]],
    device const block_q4_K_raw* down_exps     [[buffer(1)]],
    device const block_q4_K_raw* down_sh       [[buffer(2)]],
    device const uint2*          gate_up_sched [[buffer(3)]],
    device float*                down_out      [[buffer(4)]],
    constant uint32_t&           sched_base    [[buffer(5)]],
    constant uint32_t&           run_mask      [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint2 grp = gate_up_sched[sched_base + tg_id.y];
    const uint32_t cnt = grp.x >> 16;
    if (cnt == 0u) return;

    const uint32_t eid_key = grp.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 2u;
    const uint32_t r1 = r0 + 1u;
    if (r0 >= 2048u) return;

    device const block_q4_K_raw* d0 = ((eid_key > 0u) ? (down_exps + uint64_t(eid_key - 1u) * 2048u * 2u) : down_sh) + uint64_t(r0) * 2u;
    device const block_q4_K_raw* d1 = d0 + 2u;
    const uint32_t pair = lane >> 3;
    const uint32_t l4   = (lane & 7u) << 2;

    const uint32_t ts0 = grp.y & 0xFFu;
    const uint32_t slot0 = (ts0 >> 4) * 9u + (ts0 & 0xFu);

    if (cnt == 1u) {
        device const float* x0p = act + uint64_t(slot0) * 512u;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 2u; ++bi) {
            const uint32_t xb = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = *(device const float4*)(x0p + xb);
            const float4 x_hi = *(device const float4*)(x0p + xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            a0 += dot_q4k_blk(d0 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a1 += dot_q4k_blk(d1 + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (lane == 0u) {
            device float* dst = down_out + uint64_t(slot0) * 2048u;
            dst[r0] = a0; dst[r1] = a1;
        }
        return;
    }

    const uint32_t ts1 = (grp.y >> 8)  & 0xFFu;
    const uint32_t ts2 = (grp.y >> 16) & 0xFFu;
    const uint32_t ts3 = (grp.y >> 24) & 0xFFu;
    const uint32_t slot1 = (ts1 >> 4) * 9u + (ts1 & 0xFu);
    const uint32_t slot2 = (ts2 >> 4) * 9u + (ts2 & 0xFu);
    const uint32_t slot3 = (ts3 >> 4) * 9u + (ts3 & 0xFu);

    device const float* x0p = act + uint64_t(slot0) * 512u;
    device const float* x1p = act + uint64_t(slot1) * 512u;
    device const float* x2p = act + uint64_t(slot2) * 512u;
    device const float* x3p = act + uint64_t(slot3) * 512u;

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    #pragma unroll
    for (uint32_t bi = 0u; bi < 2u; ++bi) {
        const uint32_t xb = (bi << 8) + (pair << 6) + l4;
        float dsl, dml, dsh, dmh;
        float4 ql, qh;

        unpack_q4k_blk(d0 + bi, lane, pair, dsl, dml, dsh, dmh, ql, qh);
        a0_0 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x0p + xb);
        a0_1 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x1p + xb);
        if (cnt > 2u) a0_2 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x2p + xb);
        if (cnt > 3u) a0_3 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x3p + xb);

        unpack_q4k_blk(d1 + bi, lane, pair, dsl, dml, dsh, dmh, ql, qh);
        a1_0 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x0p + xb);
        a1_1 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x1p + xb);
        if (cnt > 2u) a1_2 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x2p + xb);
        if (cnt > 3u) a1_3 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x3p + xb);
    }

    auto st_down = [&](uint32_t sl, float v0, float v1) {
        v0 = simd_sum(v0); v1 = simd_sum(v1);
        if (lane == 0u) {
            device float* dst = down_out + uint64_t(sl) * 2048u;
            dst[r0] = v0; dst[r1] = v1;
        }
    };
    st_down(slot0, a0_0, a1_0);
    st_down(slot1, a0_1, a1_1);
    if (cnt > 2u) st_down(slot2, a0_2, a1_2);
    if (cnt > 3u) st_down(slot3, a0_3, a1_3);
}

kernel void q4e_moe_down_q5k_grp_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act           [[buffer(0)]],
    device const block_q5_K_raw* down_exps     [[buffer(1)]],
    device const block_q5_K_raw* down_sh       [[buffer(2)]],
    device const uint2*          gate_up_sched [[buffer(3)]],
    device float*                down_out      [[buffer(4)]],
    constant uint32_t&           sched_base    [[buffer(5)]],
    constant uint32_t&           run_mask      [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint2 grp = gate_up_sched[sched_base + tg_id.y];
    const uint32_t cnt = grp.x >> 16;
    if (cnt == 0u) return;

    const uint32_t eid_key = grp.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 2u;
    const uint32_t r1 = r0 + 1u;
    if (r0 >= 2048u) return;

    device const block_q5_K_raw* d0 = ((eid_key > 0u) ? (down_exps + uint64_t(eid_key - 1u) * 2048u * 2u) : down_sh) + uint64_t(r0) * 2u;
    device const block_q5_K_raw* d1 = d0 + 2u;
    const uint32_t pair = lane >> 3;
    const uint32_t l4   = (lane & 7u) << 2;

    const uint32_t ts0 = grp.y & 0xFFu;
    const uint32_t slot0 = (ts0 >> 4) * 9u + (ts0 & 0xFu);

    if (cnt == 1u) {
        device const float* x0p = act + uint64_t(slot0) * 512u;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 2u; ++bi) {
            const uint32_t xb = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = *(device const float4*)(x0p + xb);
            const float4 x_hi = *(device const float4*)(x0p + xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            a0 += dot_q5k_blk(d0 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
            a1 += dot_q5k_blk(d1 + bi, lane, pair, l4, x_lo, x_hi, xsum_lo, xsum_hi);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (lane == 0u) {
            device float* dst = down_out + uint64_t(slot0) * 2048u;
            dst[r0] = a0; dst[r1] = a1;
        }
        return;
    }

    const uint32_t ts1 = (grp.y >> 8)  & 0xFFu;
    const uint32_t ts2 = (grp.y >> 16) & 0xFFu;
    const uint32_t ts3 = (grp.y >> 24) & 0xFFu;
    const uint32_t slot1 = (ts1 >> 4) * 9u + (ts1 & 0xFu);
    const uint32_t slot2 = (ts2 >> 4) * 9u + (ts2 & 0xFu);
    const uint32_t slot3 = (ts3 >> 4) * 9u + (ts3 & 0xFu);

    device const float* x0p = act + uint64_t(slot0) * 512u;
    device const float* x1p = act + uint64_t(slot1) * 512u;
    device const float* x2p = act + uint64_t(slot2) * 512u;
    device const float* x3p = act + uint64_t(slot3) * 512u;

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    #pragma unroll
    for (uint32_t bi = 0u; bi < 2u; ++bi) {
        const uint32_t xb = (bi << 8) + (pair << 6) + l4;
        float dsl, dml, dsh, dmh;
        float4 ql, qh;

        unpack_q5k_blk(d0 + bi, lane, pair, l4, dsl, dml, dsh, dmh, ql, qh);
        a0_0 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x0p + xb);
        a0_1 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x1p + xb);
        if (cnt > 2u) a0_2 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x2p + xb);
        if (cnt > 3u) a0_3 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x3p + xb);

        unpack_q5k_blk(d1 + bi, lane, pair, l4, dsl, dml, dsh, dmh, ql, qh);
        a1_0 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x0p + xb);
        a1_1 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x1p + xb);
        if (cnt > 2u) a1_2 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x2p + xb);
        if (cnt > 3u) a1_3 += eval_q4k_unpacked(dsl, dml, dsh, dmh, ql, qh, x3p + xb);
    }

    auto st_down = [&](uint32_t sl, float v0, float v1) {
        v0 = simd_sum(v0); v1 = simd_sum(v1);
        if (lane == 0u) {
            device float* dst = down_out + uint64_t(sl) * 2048u;
            dst[r0] = v0; dst[r1] = v1;
        }
    };
    st_down(slot0, a0_0, a1_0);
    st_down(slot1, a0_1, a1_1);
    if (cnt > 2u) st_down(slot2, a0_2, a1_2);
    if (cnt > 3u) st_down(slot3, a0_3, a1_3);
}

kernel void q4e_moe_down_q8_0_grp_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act           [[buffer(0)]],
    device const block_q8_0_raw* down_exps     [[buffer(1)]],
    device const block_q8_0_raw* down_sh       [[buffer(2)]],
    device const uint2*          gate_up_sched [[buffer(3)]],
    device float*                down_out      [[buffer(4)]],
    constant uint32_t&           sched_base    [[buffer(5)]],
    constant uint32_t&           run_mask      [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint2 grp = gate_up_sched[sched_base + tg_id.y];
    const uint32_t cnt = grp.x >> 16;
    if (cnt == 0u) return;

    const uint32_t eid_key = grp.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 2u;
    const uint32_t r1 = r0 + 1u;
    if (r0 >= 2048u) return;

    device const block_q8_0_raw* d0 = ((eid_key > 0u) ? (down_exps + uint64_t(eid_key - 1u) * 2048u * 16u) : down_sh) + uint64_t(r0) * 16u;
    device const block_q8_0_raw* d1 = d0 + 16u;
    const uint32_t b_sub = lane >> 3;
    const uint32_t e_sub = (lane & 7u) << 2;

    const uint32_t ts0 = grp.y & 0xFFu;
    const uint32_t slot0 = (ts0 >> 4) * 9u + (ts0 & 0xFu);

    if (cnt == 1u) {
        device const float* x0p = act + uint64_t(slot0) * 512u;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 16u; bi += 4u) {
            const uint32_t bidx = bi + b_sub;
            const float4 xv = *(device const float4*)(x0p + (bidx << 5) + e_sub);
            a0 += dot_q8_0_4(d0 + bidx, e_sub, xv);
            a1 += dot_q8_0_4(d1 + bidx, e_sub, xv);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (lane == 0u) {
            device float* dst = down_out + uint64_t(slot0) * 2048u;
            dst[r0] = a0; dst[r1] = a1;
        }
        return;
    }

    const uint32_t ts1 = (grp.y >> 8)  & 0xFFu;
    const uint32_t ts2 = (grp.y >> 16) & 0xFFu;
    const uint32_t ts3 = (grp.y >> 24) & 0xFFu;
    const uint32_t slot1 = (ts1 >> 4) * 9u + (ts1 & 0xFu);
    const uint32_t slot2 = (ts2 >> 4) * 9u + (ts2 & 0xFu);
    const uint32_t slot3 = (ts3 >> 4) * 9u + (ts3 & 0xFu);

    device const float* x0p = act + uint64_t(slot0) * 512u;
    device const float* x1p = act + uint64_t(slot1) * 512u;
    device const float* x2p = act + uint64_t(slot2) * 512u;
    device const float* x3p = act + uint64_t(slot3) * 512u;

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    #pragma unroll
    for (uint32_t bi = 0u; bi < 16u; bi += 4u) {
        const uint32_t bidx = bi + b_sub;
        const uint32_t xoff = (bidx << 5) + e_sub;
        const float4 x0 = *(device const float4*)(x0p + xoff);
        const float4 x1 = *(device const float4*)(x1p + xoff);
        const float4 x2 = (cnt > 2u) ? *(device const float4*)(x2p + xoff) : float4(0.0f);
        const float4 x3 = (cnt > 3u) ? *(device const float4*)(x3p + xoff) : float4(0.0f);

        {
            const float4 wv = float4(char4(*(device const packed_char4*)(d0[bidx].qs + e_sub))) * float(d0[bidx].d);
            a0_0 += dot(wv, x0); a0_1 += dot(wv, x1);
            if (cnt > 2u) a0_2 += dot(wv, x2);
            if (cnt > 3u) a0_3 += dot(wv, x3);
        }
        {
            const float4 wv = float4(char4(*(device const packed_char4*)(d1[bidx].qs + e_sub))) * float(d1[bidx].d);
            a1_0 += dot(wv, x0); a1_1 += dot(wv, x1);
            if (cnt > 2u) a1_2 += dot(wv, x2);
            if (cnt > 3u) a1_3 += dot(wv, x3);
        }
    }

    auto st_down = [&](uint32_t sl, float v0, float v1) {
        v0 = simd_sum(v0); v1 = simd_sum(v1);
        if (lane == 0u) {
            device float* dst = down_out + uint64_t(sl) * 2048u;
            dst[r0] = v0; dst[r1] = v1;
        }
    };
    st_down(slot0, a0_0, a1_0);
    st_down(slot1, a0_1, a1_1);
    if (cnt > 2u) st_down(slot2, a0_2, a1_2);
    if (cnt > 3u) st_down(slot3, a0_3, a1_3);
}

// 10G-5. Exact Slot-0..8 Weighted Reduction: down_out[B, 9, 2048] -> y_out[B, 2048]
//        Grid: (4, B, 1), TG: (128, 1, 1) (512 float4s = 2048 floats/token, hot in SLC!)
kernel void q4e_moe_down_reduce9_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* down_out   [[buffer(0)]], // [B, 9, 2048]
    device const float* expert_wts [[buffer(1)]], // [B, 8]
    device const float* shexp_gate [[buffer(2)]], // [B]
    device float*       y_out      [[buffer(3)]], // [B, 2048]
    constant uint32_t&  B          [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t c4 = gid.x; // 0..511
    const uint32_t b  = gid.y; // 0..B-1
    if (c4 >= 512u || b >= B) return;

    device const float*  ewts = expert_wts + uint64_t(b) * 8u;
    device const float4* dp   = (device const float4*)down_out + uint64_t(b) * 9u * 512u + c4;
    float4 tot = float4(0.0f);
    #pragma unroll
    for (uint32_t slot = 0u; slot < 9u; ++slot) {
        const float w = (slot < 8u) ? ewts[slot] : shexp_gate[b];
        tot = fma(float4(w), dp[slot * 512u], tot);
    }
    ((device float4*)y_out)[uint64_t(b) * 512u + c4] = tot;
}

// 10G-6. Legacy SLC-Coalesced Per-Token 4-Row/SG Down-Projection Q6_K (kept for reference/tests)
kernel void q4e_moe_down_q6k_slc_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act        [[buffer(0)]], // [B, 9, 512]
    device const block_q6_K_raw* down_exps  [[buffer(1)]],
    device const block_q6_K_raw* down_sh    [[buffer(2)]],
    device const uint32_t*       expert_ids [[buffer(3)]], // [B, 8]
    device const float*          expert_wts [[buffer(4)]], // [B, 8]
    device const float*          shexp_gate [[buffer(5)]], // [B]
    device float*                y_out      [[buffer(6)]], // [B, 2048]
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 4u;
    const uint32_t b  = tg_id.y;
    if (r0 >= 2048u) return;
    const uint32_t is = lane >> 4;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    device const uint32_t* eids = expert_ids + uint64_t(b) * 8u;
    device const float*    ewts = expert_wts + uint64_t(b) * 8u;
    device const float*    x_b  = act + uint64_t(b) * 9u * 512u;

    for (uint32_t slot = 0; slot < 9u; ++slot) {
        const float w_scale = (slot < 8u) ? ewts[slot] : shexp_gate[b];
        device const block_q6_K_raw* dbase = (slot < 8u)
            ? (down_exps + uint64_t(eids[slot]) * 2048u * 2u)
            : down_sh;
        device const float* x = x_b + uint64_t(slot) * 512u;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (uint32_t bi = 0; bi < 2u; ++bi) {
            const uint32_t xb = (bi << 8) + lane;
            const float x0 = x[xb + 0u],   x1 = x[xb + 32u];
            const float x2 = x[xb + 64u],  x3 = x[xb + 96u];
            const float x4 = x[xb + 128u], x5 = x[xb + 160u];
            const float x6 = x[xb + 192u], x7 = x[xb + 224u];

            a0 += dot_q6k_blk(dbase + uint64_t(r0 + 0u) * 2u + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a1 += dot_q6k_blk(dbase + uint64_t(r0 + 1u) * 2u + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a2 += dot_q6k_blk(dbase + uint64_t(r0 + 2u) * 2u + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
            a3 += dot_q6k_blk(dbase + uint64_t(r0 + 3u) * 2u + bi, lane, is, x0, x1, x2, x3, x4, x5, x6, x7);
        }
        tot0 = fma(w_scale, a0, tot0);
        tot1 = fma(w_scale, a1, tot1);
        tot2 = fma(w_scale, a2, tot2);
        tot3 = fma(w_scale, a3, tot3);
    }

    tot0 = simd_sum(tot0); tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2); tot3 = simd_sum(tot3);
    if (lane == 0u) {
        device float* yb = y_out + uint64_t(b) * 2048u;
        yb[r0 + 0u] = tot0;
        yb[r0 + 1u] = tot1;
        yb[r0 + 2u] = tot2;
        yb[r0 + 3u] = tot3;
    }
}

// 10G-4. SLC-Coalesced Per-Token 4-Row/SG Down-Projection Q4_K (Grid: (256, B, 1), TG: (64, 1, 1))
kernel void q4e_moe_down_q4k_slc_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act        [[buffer(0)]], // [B, 9, 512]
    device const block_q4_K_raw* down_exps  [[buffer(1)]],
    device const block_q4_K_raw* down_sh    [[buffer(2)]],
    device const uint32_t*       expert_ids [[buffer(3)]], // [B, 8]
    device const float*          expert_wts [[buffer(4)]], // [B, 8]
    device const float*          shexp_gate [[buffer(5)]], // [B]
    device float*                y_out      [[buffer(6)]], // [B, 2048]
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t r0 = (tg_id.x * 2u + sg_id) * 4u;
    const uint32_t b  = tg_id.y;
    if (r0 >= 2048u) return;
    const uint32_t pair = lane >> 3;
    const uint32_t l4   = (lane & 7u) << 2;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    device const uint32_t* eids = expert_ids + uint64_t(b) * 8u;
    device const float*    ewts = expert_wts + uint64_t(b) * 8u;
    device const float*    x_b  = act + uint64_t(b) * 9u * 512u;

    for (uint32_t slot = 0; slot < 9u; ++slot) {
        const float w_scale = (slot < 8u) ? ewts[slot] : shexp_gate[b];
        device const block_q4_K_raw* dbase = (slot < 8u)
            ? (down_exps + uint64_t(eids[slot]) * 2048u * 2u)
            : down_sh;
        device const float* x = x_b + uint64_t(slot) * 512u;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (uint32_t bi = 0; bi < 2u; ++bi) {
            const uint32_t xb = (bi << 8) + (pair << 6) + l4;
            const float4 x_lo = *(device const float4*)(x + xb);
            const float4 x_hi = *(device const float4*)(x + xb + 32u);
            const float xsum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            const float xsum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

            a0 += dot_q4k_blk(dbase + uint64_t(r0 + 0u) * 2u + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a1 += dot_q4k_blk(dbase + uint64_t(r0 + 1u) * 2u + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a2 += dot_q4k_blk(dbase + uint64_t(r0 + 2u) * 2u + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
            a3 += dot_q4k_blk(dbase + uint64_t(r0 + 3u) * 2u + bi, lane, pair, x_lo, x_hi, xsum_lo, xsum_hi);
        }
        tot0 = fma(w_scale, a0, tot0);
        tot1 = fma(w_scale, a1, tot1);
        tot2 = fma(w_scale, a2, tot2);
        tot3 = fma(w_scale, a3, tot3);
    }

    tot0 = simd_sum(tot0); tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2); tot3 = simd_sum(tot3);
    if (lane == 0u) {
        device float* yb = y_out + uint64_t(b) * 2048u;
        yb[r0 + 0u] = tot0;
        yb[r0 + 1u] = tot1;
        yb[r0 + 2u] = tot2;
        yb[r0 + 3u] = tot3;
    }
}

// ============================================================================
// 11. EXACT QSA BLOCK-4 LIGHTNING INDEXER FOR seq_len > 2048
// ============================================================================

struct Q4eIdxParams {
    uint32_t pos;
    uint32_t seq_len;
    uint32_t n_pool;
    float    freq_base;
    float    eps;
};

// 11A. Store raw indexer K at cur_pos; when (cur_pos & 3) == 3, average block [4*b .. 4*b+3],
//      apply RMSNorm (k_norm_w) + IMRoPE (rope_dim=64) at position 4*b (FIRST token of block b!)
//      Grid: (1, 1, 1), TG: (128, 1, 1)
kernel void q4e_idx_k_store_pool(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*   k_in       [[buffer(0)]], // [128]
    device const float*   k_norm_w   [[buffer(1)]], // [128]
    device half*          idx_k_raw  [[buffer(2)]], // [max_seq, 128]
    device half*          idx_k_pool [[buffer(3)]], // [max_seq / 4, 128]
    constant Q4eIdxParams& p         [[buffer(4)]],
    uint d     [[thread_index_in_threadgroup]], // 0..127
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float sg_ss[4];
    threadgroup float tmp[128];

    const half kh = half(k_in[d]);
    idx_k_raw[uint64_t(p.pos) * 128u + d] = kh;

    if ((p.pos & 3u) != 3u) return;

    const uint32_t b = p.pos >> 2;
    const uint32_t base_pos = b << 2; // 4 * b (FIRST token of block b!)
    float v0 = float(idx_k_raw[uint64_t(base_pos + 0u) * 128u + d]);
    float v1 = float(idx_k_raw[uint64_t(base_pos + 1u) * 128u + d]);
    float v2 = float(idx_k_raw[uint64_t(base_pos + 2u) * 128u + d]);
    float v3 = float(kh);
    float mean_v = (v0 + v1 + v2 + v3) * 0.25f;

    float ss = simd_sum(mean_v * mean_v);
    if (lane == 0u) sg_ss[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum((lane < 4u) ? sg_ss[lane] : 0.0f);
        if (lane == 0u) sg_ss[0] = rsqrt(tot / 128.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tmp[d] = mean_v * sg_ss[0] * k_norm_w[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* dst = idx_k_pool + uint64_t(b) * 128u;
    if (d < 32u) {
        float r0 = tmp[d];
        float r1 = tmp[d + 32u];
        float theta = float(base_pos) * pow(p.freq_base, -2.0f * float(d) / 64.0f);
        float c = cos(theta), s = sin(theta);
        dst[d]       = half(r0 * c - r1 * s);
        dst[d + 32u] = half(r0 * s + r1 * c);
    } else if (d >= 64u) {
        dst[d] = half(tmp[d]);
    }
}

// 11B. Indexer Q RMSNorm (4 heads x 128) + IMRoPE (rope_dim=64) at cur_pos
//      Grid: (4, 1, 1), TG: (128, 1, 1)
kernel void q4e_idx_q_norm_rope(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*    q_in     [[buffer(0)]], // [4, 128]
    device const float*    q_norm_w [[buffer(1)]], // [128]
    device float*          q_rot    [[buffer(2)]], // [4, 128]
    constant Q4eIdxParams& p        [[buffer(3)]],
    uint h     [[threadgroup_position_in_grid]], // 0..3
    uint d     [[thread_index_in_threadgroup]],  // 0..127
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float sg_ss[4];
    threadgroup float tmp[128];

    const float v = q_in[h * 128u + d];
    float ss = simd_sum(v * v);
    if (lane == 0u) sg_ss[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum((lane < 4u) ? sg_ss[lane] : 0.0f);
        if (lane == 0u) sg_ss[0] = rsqrt(tot / 128.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tmp[d] = v * sg_ss[0] * q_norm_w[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = q_rot + h * 128u;
    if (d < 32u) {
        float r0 = tmp[d];
        float r1 = tmp[d + 32u];
        float theta = float(p.pos) * pow(p.freq_base, -2.0f * float(d) / 64.0f);
        float c = cos(theta), s = sin(theta);
        dst[d]       = r0 * c - r1 * s;
        dst[d + 32u] = r0 * s + r1 * c;
    } else if (d >= 64u) {
        dst[d] = tmp[d];
    }
}

// 11C. Score all n_pool blocks: (1/sqrt(128)) * sum_{h=0..3} max(0, dot(q_rot[h], idx_k_pool[b]))
//      Grid: ((n_pool + 3) / 4, 1, 1), TG: (128, 1, 1) -> 4 SGs, 1 block/SG
kernel void q4e_idx_score_blocks(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*    q_rot      [[buffer(0)]], // [4, 128]
    device const half*     idx_k_pool [[buffer(1)]], // [max_seq / 4, 128]
    device float*          scores     [[buffer(2)]], // [n_pool]
    constant Q4eIdxParams& p          [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t b = tg_id * 4u + sg_id;
    if (b >= p.n_pool) return;

    const float4 kf = float4(*(device const half4*)(idx_k_pool + uint64_t(b) * 128u + lane * 4u));
    float total = 0.0f;
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        float4 qf = *(device const float4*)(q_rot + h * 128u + lane * 4u);
        float d = simd_sum(dot(qf, kf));
        total += max(0.0f, d);
    }
    if (lane == 0u) {
        scores[b] = total * 0.08838834764831845f; // 1.0 / sqrt(128.0)
    }
}

// 11D. Exact 4-Pass 256-Bin Radix Top-512 Block Selector + Tail Tokens -> sel_pos[<= 2051]
//      Grid: (1, 1, 1), TG: (256, 1, 1)
inline uint32_t f32_to_ordered_u32(float f) {
    if (isnan(f)) f = -1e30f;
    uint32_t u = as_type<uint32_t>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

kernel void q4e_idx_topk_select(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*    scores  [[buffer(0)]], // [n_pool]
    device uint32_t*       sel_pos [[buffer(1)]], // [2056]
    constant Q4eIdxParams& p       [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup atomic_uint hist[256];
    threadgroup uint32_t    tg_prefix;
    threadgroup uint32_t    tg_need;
    threadgroup atomic_uint tg_out_cnt;
    threadgroup atomic_uint tg_tie_taken;

    const uint32_t n_pool = p.n_pool;
    const uint32_t k_sel  = min(512u, n_pool);

    if (tid == 0u) {
        tg_prefix = 0u;
        tg_need   = k_sel;
        atomic_store_explicit(&tg_out_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_tie_taken, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = (3u - pass) * 8u;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t cur_prefix = tg_prefix;
        const uint32_t mask = (pass > 0u) ? ~((1u << (shift + 8u)) - 1u) : 0u;
        for (uint32_t b = tid; b < n_pool; b += 256u) {
            uint32_t key = f32_to_ordered_u32(scores[b]);
            if (pass == 0u || ((key & mask) == cur_prefix)) {
                uint32_t bin = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint32_t need = tg_need;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (c < need) {
                    need -= c;
                } else {
                    tg_prefix |= (uint32_t(bin) << shift);
                    tg_need = need;
                    break;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t thresh_key = tg_prefix;
    const uint32_t tie_quota  = tg_need;
    for (uint32_t b = tid; b < n_pool; b += 256u) {
        uint32_t key = f32_to_ordered_u32(scores[b]);
        bool take = (key > thresh_key);
        if (!take && key == thresh_key) {
            take = (atomic_fetch_add_explicit(&tg_tie_taken, 1u, memory_order_relaxed) < tie_quota);
        }
        if (take) {
            uint32_t slot = atomic_fetch_add_explicit(&tg_out_cnt, 1u, memory_order_relaxed);
            if (slot < k_sel) {
                uint32_t base = b << 2;
                sel_pos[slot * 4u + 0u] = base + 0u;
                sel_pos[slot * 4u + 1u] = base + 1u;
                sel_pos[slot * 4u + 2u] = base + 2u;
                sel_pos[slot * 4u + 3u] = base + 3u;
            }
        }
    }

    const uint32_t tail = p.seq_len & 3u;
    if (tid < tail) {
        sel_pos[k_sel * 4u + tid] = (n_pool << 2) + tid;
    }
}

// 11E. Split-K GQA Flash Decoding over QSA-Selected Token Positions (sel_pos[0..p.seq_len-1])
//      Grid: (split_k, 2, 1), TG: (256, 1, 1)
kernel void q4e_flash_decode_d256_qsa(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*     Q          [[buffer(0)]],
    device const half*     K_cache    [[buffer(1)]],
    device const half*     V_cache    [[buffer(2)]],
    device float*          partial_o  [[buffer(3)]],
    device float2*         partial_ml [[buffer(4)]],
    device const uint32_t* sel_pos    [[buffer(5)]], // [p.seq_len]
    constant Q4eAttnParams& p         [[buffer(6)]], // p.seq_len = n_sel (<= 2051)
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    constexpr uint32_t HEAD_DIM = 256u;
    constexpr uint32_t TILE_T = 8u;
    threadgroup half k_smem[TILE_T * HEAD_DIM];
    threadgroup half v_smem[TILE_T * HEAD_DIM];

    const uint32_t split_id = tg_id.x;
    const uint32_t kv_head  = tg_id.y;
    const uint32_t head_id  = kv_head * 8u + sg_id;

    const uint32_t chunk = (p.seq_len + p.split_k - 1u) / p.split_k;
    const uint32_t t_start = split_id * chunk;
    const uint32_t t_end   = min(t_start + chunk, p.seq_len);
    const uint32_t d_off   = lane * 8u;

    const float scale_log2e = p.scale * 1.4426950408889634f;
    float4 q0 = float4(*(device const half4*)(Q + uint64_t(head_id) * HEAD_DIM + d_off)) * scale_log2e;
    float4 q1 = float4(*(device const half4*)(Q + uint64_t(head_id) * HEAD_DIM + d_off + 4u)) * scale_log2e;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_i = -1e30f, l_i = 0.0f;

    const uint64_t kv_base = uint64_t(kv_head) * p.max_seq * HEAD_DIM;
    for (uint32_t t0 = t_start; t0 < t_end; t0 += TILE_T) {
        const uint32_t cur_t = min(TILE_T, t_end - t0);
        for (uint32_t idx = tid * 4u; idx < TILE_T * HEAD_DIM; idx += 256u * 4u) {
            uint32_t lt = idx >> 8;
            uint32_t ld = idx & 255u;
            if (lt < cur_t) {
                uint32_t tok_pos = sel_pos[t0 + lt];
                uint64_t goff = kv_base + uint64_t(tok_pos) * HEAD_DIM + ld;
                *(threadgroup half4*)(k_smem + idx) = *(device const half4*)(K_cache + goff);
                *(threadgroup half4*)(v_smem + idx) = *(device const half4*)(V_cache + goff);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t lt = 0; lt < cur_t; ++lt) {
            threadgroup const half* ks = k_smem + lt * HEAD_DIM + d_off;
            float score = simd_sum(dot(q0, float4(*(threadgroup const half4*)ks)) +
                                   dot(q1, float4(*(threadgroup const half4*)(ks + 4u))));
            float m_new = max(m_i, score);
            float alpha = exp2(m_i - m_new);
            float w = exp2(score - m_new);
            l_i = l_i * alpha + w;
            m_i = m_new;

            threadgroup const half* vs = v_smem + lt * HEAD_DIM + d_off;
            o0 = fma(float4(*(threadgroup const half4*)vs), w, o0 * alpha);
            o1 = fma(float4(*(threadgroup const half4*)(vs + 4u)), w, o1 * alpha);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint64_t poff = (uint64_t(head_id) * p.split_k + split_id) * HEAD_DIM + d_off;
    *(device float4*)(partial_o + poff)      = o0;
    *(device float4*)(partial_o + poff + 4u) = o1;
    if (lane == 0) partial_ml[uint64_t(head_id) * p.split_k + split_id] = float2(m_i, l_i);
}
