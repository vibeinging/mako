#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// Shared ABI with md_expert.h. Slot 30 stays bound for the entire serial encoder.
struct ExpertTrapState {
    uint32_t epoch, tripped, miss_layer, batch_size, required_count, missing_count;
    uint32_t required_ids[256], missing_ids[256];
};
struct ExpertStepSlotObs {
    uint32_t logical_eid;
    float saliency;
};
static_assert(sizeof(ExpertTrapState) == 2072 && sizeof(ExpertStepSlotObs) == 8, "Expert ABI");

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
    uint32_t tiered;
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

// GGML byte layouts. In particular consecutive Q3_K blocks are only 2-byte aligned.
struct block_q4_1_raw { half d, m; uchar qs[16]; };
struct block_q5_1_raw { half d, m; uchar qh[4], qs[16]; };
struct block_q2_K_raw { uchar scales[16], qs[64]; half d, dmin; };
struct block_q3_K_raw { uchar hmask[32], qs[64], scales[12]; half d; };
struct block_iq4_nl_raw { half d; uchar qs[16]; };
struct block_iq4_xs_raw { half d; ushort scales_h; uchar scales_l[4], qs[128]; };
static_assert(sizeof(block_q3_K_raw) == 110 && sizeof(block_q2_K_raw) == 84, "GGML K blocks");
constant short kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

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
    const ulong index = ulong(token_id) * hidden + d;
    if (emb_fmt == 6u) return ((device const float*)raw)[index];
    const uint l = d & 31u, j = l & 15u, shift = (l >> 4) * 4u;
    if (emb_fmt >= 7 && emb_fmt <= 10) {
        const bool five = emb_fmt == 8 || emb_fmt == 10;
        const bool affine = emb_fmt >= 9;
        device const uchar* b = raw + (index >> 5) * (18u + 2u * affine + 4u * five);
        device const half* h = (device const half*)b;
        device const uchar* bits = b + (affine ? 4u : 2u);
        int q = (bits[(five ? 4u : 0u) + j] >> shift) & 15;
        if (five) q |= ((bits[l >> 3] >> (l & 7)) & 1) << 4;
        return affine ? float(h[0]) * q + float(h[1]) : float(h[0]) * (q - (five ? 16 : 8));
    }
    const uint g = (d >> 5) & 7u, i = (d >> 4) & 15u;
    const uint qi = (g & 4u) * 8u + l, qs = (g & 3u) * 2u;
    if (emb_fmt == 11) {
        device const auto& b = ((device const block_q2_K_raw*)raw)[index >> 8];
        const uint sc = b.scales[i];
        return float(b.d) * (sc & 15u) * ((b.qs[qi] >> qs) & 3u) - float(b.dmin) * (sc >> 4);
    }
    if (emb_fmt == 12) {
        device const auto& b = ((device const block_q3_K_raw*)raw)[index >> 8];
        const int lo = (b.scales[i & 7] >> (4 * (i >> 3))) & 15;
        const int hi = (b.scales[8 + (i & 3)] >> (2 * (i >> 2))) & 3;
        const int q = int((b.qs[qi] >> qs) & 3) - ((b.hmask[l] & (1u << g)) ? 0 : 4);
        return float(b.d) * ((lo | (hi << 4)) - 32) * q;
    }
    if (emb_fmt == 13) {
        device const auto& b = ((device const block_iq4_nl_raw*)raw)[index >> 5];
        return float(b.d) * kvalues_iq4nl[(b.qs[j] >> shift) & 15];
    }
    if (emb_fmt == 14) {
        device const auto& b = ((device const block_iq4_xs_raw*)raw)[index >> 8];
        const int lo = (b.scales_l[g >> 1] >> (4 * (g & 1))) & 15;
        const int hi = (b.scales_h >> (2 * g)) & 3;
        return float(b.d) * ((lo | (hi << 4)) - 32) * kvalues_iq4nl[(b.qs[g * 16 + j] >> shift) & 15];
    }
    return NAN; // Unknown formats are rejected before binding.
}

// ----------------------------------------------------------------------------
// 1. TOKEN EMBEDDING + 4-STREAM HC INIT (ExpertQuantType -> res_hc[4, 2048] FP32)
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

kernel void q4e_vis_override_hc_mb(
    device const float* vis_emb [[buffer(0)]],
    device const int32_t* slot_map [[buffer(1)]],
    device float* res_hc [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const int slot = slot_map[gid.y];
    if (slot < 0) return;
    const float v = vis_emb[uint(slot) * 2048u + gid.x];
    for (uint stream = 0; stream < 4u; ++stream)
        res_hc[(gid.y * 4u + stream) * 2048u + gid.x] = v;
}

kernel void q4e_embed_hc_init_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint8_t* W         [[buffer(0)]],
    device float*         res_hc    [[buffer(1)]], // [B, 4, 2048]
    constant int32_t*     token_ids [[buffer(2)]], // [B]
    constant uint32_t&    hidden    [[buffer(3)]],
    constant uint32_t&    emb_fmt   [[buffer(4)]],
    constant uint32_t&    B         [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t d = gid.x;
    const uint32_t m = gid.y;
    if (d >= hidden || m >= B) return;
    float v = q4e_embed_elem(W, emb_fmt, uint32_t(token_ids[m]), hidden, d);
    const uint64_t base = uint64_t(m) * 4u * hidden + d;
    res_hc[base + 0u * hidden] = v;
    res_hc[base + 1u * hidden] = v;
    res_hc[base + 2u * hidden] = v;
    res_hc[base + 3u * hidden] = v;
}

// ----------------------------------------------------------------------------
// 2. HYPER-CONNECTION KERNELS (4 parallel residual streams, FP32)
// ----------------------------------------------------------------------------
// 2A. Grouped per-stream RMSNorm: grid=(4,B,1), TG=(256,1,1)
kernel void q4e_hc_norm(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* res_hc [[buffer(0)]], // [B, 4, 2048]
    device const float* w_norm [[buffer(1)]], // [4, 2048]
    device float*       xn     [[buffer(2)]], // [B, 4, 2048]
    constant float&     eps    [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float sg_sum[8];
    const uint32_t stream_id = tg_id.x;
    const uint32_t b = tg_id.y;
    const uint32_t w_off = stream_id * 2048u;
    const uint32_t off = (b * 4u + stream_id) * 2048u;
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
        xn[off + i] = res_hc[off + i] * inv * w_norm[w_off + i];
    }
}

// 2B. Fused HC Gate & Stream Mean: cur[b,d] = 0.25 * sum_{s=0..3} xn[b,s,d] * sigmoid(gate[b,s,d])
//     Grid: (8, B, 1), TG: (256, 1, 1)
kernel void q4e_hc_gate_mix(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* xn   [[buffer(0)]], // [B, 4, 2048]
    device const float* gate [[buffer(1)]], // [B, 4, 2048]
    device float*       cur  [[buffer(2)]], // [B, 2048]
    uint2 gid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t tid = gid.x;
    const uint32_t b   = gid.y;
    if (tid >= 2048u) return;
    const uint32_t base = b * 8192u + tid;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) {
        uint32_t idx = base + s * 2048u;
        float g = 1.0f / (1.0f + exp(-gate[idx]));
        acc = fma(xn[idx], g, acc);
    }
    cur[b * 2048u + tid] = acc * 0.25f;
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

// 2C-MB. Batched Fused HC Combine: Grid: (32, B, 1), TG: (256, 1, 1)
kernel void q4e_hc_combine_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device float*       res_hc    [[buffer(0)]], // [B, 4, 2048]
    device const float* block_out [[buffer(1)]], // [B, 2048]
    device const float* hc_lo     [[buffer(2)]], // [B, 260] (inject at +256)
    uint2 gid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t tid = gid.x;
    const uint32_t b   = gid.y;
    if (tid >= 8192u) return;
    const uint32_t s = tid >> 11;       // 0..3
    const uint32_t d = tid & 2047u;     // 0..2047
    const float w = 2.0f / (1.0f + exp(-hc_lo[b * 260u + 256u + s]));
    const uint32_t ridx = b * 8192u + tid;
    res_hc[ridx] = fma(block_out[b * 2048u + d], w, res_hc[ridx]);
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
// 32 rotary pairs interleaved across time, height and width (11, 11, 10).
inline float q4e_imrope_theta(uint lane, int4 p3, float freq_base) {
    return float(p3[lane % 3u]) * pow(freq_base, -2.0f * float(lane) / 64.0f);
}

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
    device const int4* pos_3d [[buffer(9)]],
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
            const int4 p3 = pos_3d ? pos_3d[p.pos] : int4(int(p.pos));
            float theta = q4e_imrope_theta(lane, p3, p.freq_base);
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
        const uint32_t dst_pos = p.tiered ? (p.pos & 2047u) : p.pos;
        const uint64_t coff = (uint64_t(kh) * p.max_seq + dst_pos) * D;
        device half* kc = K_cache + coff;
        device half* vc = V_cache + coff;

        float ss = 0.0f;
        for (uint32_t d = lane; d < D; d += 32u) { float v = ksrc[d]; ss = fma(v, v, ss); }
        float inv = rsqrt(simd_sum(ss) / float(D) + p.eps);

        if (lane < half_r) {
            float v0 = ksrc[lane]          * inv * k_norm_w[lane];
            float v1 = ksrc[lane + half_r] * inv * k_norm_w[lane + half_r];
            const int4 p3 = pos_3d ? pos_3d[p.pos] : int4(int(p.pos));
            float theta = q4e_imrope_theta(lane, p3, p.freq_base);
            float c = cos(theta), s = sin(theta);
            kc[lane]          = half(v0 * c - v1 * s);
            kc[lane + half_r] = half(v0 * s + v1 * c);
        }
        for (uint32_t d = R + lane; d < D; d += 32u) {
            kc[d] = half(ksrc[d] * inv * k_norm_w[d]);
        }
        for (uint32_t d = lane; d < D; d += 32u) {
            vc[d] = half(vsrc[d]);
            if (p.tiered && dst_pos < 64u && p.pos < 64u) {
                kc[2048u * D + d] = kc[d];
                vc[2048u * D + d] = vc[d];
            }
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

// Shared-expert slot 8 epilogue. Use the common decoder for extended formats.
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
    } else if (shexp_fmt == 3u) { // Q8_0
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
    } else {
        for (uint k = lane; k < 512; k += 32) {
            a0 += q4e_embed_elem(down_sh, shexp_fmt, r0, 512, k) * x[k];
            a1 += q4e_embed_elem(down_sh, shexp_fmt, r0+1, 512, k) * x[k];
            a2 += q4e_embed_elem(down_sh, shexp_fmt, r0+2, 512, k) * x[k];
            a3 += q4e_embed_elem(down_sh, shexp_fmt, r0+3, 512, k) * x[k];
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
    constant uint32_t&    emb_fmt  [[buffer(9)]],
    device const float* vis_emb [[buffer(7)]],
    device const int32_t* vis_slot_map [[buffer(8)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float e_buf[2048];
    threadgroup float sg_e[8];
    threadgroup float sg_h[8];

    // 1. Dequantize token_embd[token_id] -> e_buf[2048] + compute e RMS
    const int slot = (vis_emb && vis_slot_map) ? vis_slot_map[0] : -1;
    float sse = 0.0f;
    for (uint32_t d = tid; d < 2048u; d += 256u) {
        float v = slot >= 0 ? vis_emb[uint(slot) * 2048u + d]
                            : q4e_embed_elem(tok_embd, emb_fmt, token_id, 2048u, d);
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

// 9A-MB. Batched Fused MTP Input Prep: Grid=(1, M_mtp, 1), TG=(256, 1, 1)
kernel void q4e_mtp_prep_mb(
    device const uint8_t*  tok_embd     [[buffer(0)]],
    device const float*    h_trunk      [[buffer(1)]], // [M_mtp, 8192]
    device const float*    enorm_w      [[buffer(2)]], // [2048]
    device const float*    hnorm_w      [[buffer(3)]], // [8192]
    device float*          eh_in        [[buffer(4)]], // [M_mtp, 4, 4096]
    device const uint32_t* next_tok_ids [[buffer(5)]], // [M_mtp]
    constant float&        eps          [[buffer(6)]],
    constant uint32_t&     emb_fmt      [[buffer(9)]],
    device const float* vis_emb [[buffer(7)]],
    device const int32_t* vis_slot_map [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    threadgroup float e_buf[2048];
    threadgroup float sg_e[8];
    threadgroup float sg_h[8];

    const uint32_t m = tg_id.y;
    const uint32_t token_id = next_tok_ids[m];
    device const float* h_m = h_trunk + uint64_t(m) * 8192u;
    device float* eh_m = eh_in + uint64_t(m) * 16384u;

    const int slot = (vis_emb && vis_slot_map) ? vis_slot_map[m] : -1;
    float sse = 0.0f;
    for (uint32_t d = tid; d < 2048u; d += 256u) {
        float v = slot >= 0 ? vis_emb[uint(slot) * 2048u + d]
                            : q4e_embed_elem(tok_embd, emb_fmt, token_id, 2048u, d);
        e_buf[d] = v;
        sse = fma(v, v, sse);
    }

    float ssh = 0.0f;
    for (uint32_t d = tid; d < 8192u; d += 256u) {
        float hv = h_m[d];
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

    for (uint32_t d = tid; d < 2048u; d += 256u) {
        float en = e_buf[d] * inv_e * enorm_w[d];
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            eh_m[s * 4096u + d] = en;
            eh_m[s * 4096u + 2048u + d] = h_m[s * 2048u + d] * inv_h * hnorm_w[s * 2048u + d];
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
    uint32_t B;     // scalar kernels process up to 8 rows per call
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

// 10A-MMA. 2D 64x32-Tiled 2x2-SG Bank-Padded (WS=36, XS=36) Q4_32 GEMM (K % 32 == 0)
//          Grid: ((N + 63) / 64, (B + 31) / 32, 1), TG: (128, 1, 1) -> 13.8 KB smem, zero bank conflicts!
// The final K iteration ends with a threadgroup barrier. Reuse the operand
// storage for the float epilogue instead of allocating a second output tile.
template<typename T, uint W, uint X>
union Q4eTileStorage {
    struct { T weights[W], activations[X]; } input;
    float output[W];
};

// Only the operand tiles change precision. Epilogue storage and accumulators
// remain float, including when multiple SIMD groups write into the same tile.
template<typename T, bool RoundX>
inline T q4e_activation(float x) {
    return RoundX ? T(float(half(x))) : T(x);
}
#define Q4E_PRECISIONS(NAME, ...) \
    template [[host_name(#NAME "_mb")]] kernel void NAME<float, false>(__VA_ARGS__); \
    template [[host_name(#NAME "_fp16act_mb")]] kernel void NAME<float, true>(__VA_ARGS__); \
    template [[host_name(#NAME "_fp16smem_mb")]] kernel void NAME<half, true>(__VA_ARGS__);

template<typename T, bool RoundX>
kernel void q4e_gemm_q4_32_mma(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint32_t* qs [[buffer(0)]],
    device const half2*    pr [[buffer(1)]],
    device const float*    x  [[buffer(2)]], // [B, x_stride]
    device float*          y  [[buffer(3)]], // [B, N]
    constant Q4eGemmParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    (void)lane;
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 64u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B        = min(32u, p.B - b_base);
    const uint32_t k_words  = p.K >> 3;
    const uint32_t k_groups = p.K >> 5;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;
    device const float* x_tile = x + uint64_t(b_base) * x_stride;
    device float*       y_tile = y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup Q4eTileStorage<T, 64 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;

    const uint32_t r_sg = sg_id >> 1; // 0..1 (32 rows each)
    const uint32_t c_sg = sg_id & 1u; // 0..1 (16 cols each)

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        acc[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint32_t u_row     = tid >> 1;          // 0..63
    const uint32_t u_hi      = tid & 1u;          // 0..1
    const uint32_t u_half    = u_hi << 4;         // 0 or 16
    const uint32_t global_r  = min(row_base + u_row, p.N - 1u);
    const bool     row_valid = (row_base + u_row) < p.N;

    device const uint32_t* q_row = qs + uint64_t(global_r) * k_words;
    device const half2*    p_row = pr + uint64_t(global_r) * k_groups;
    threadgroup T*     w_dst = w_smem + u_row * WS + u_half;

    for (uint32_t g = 0u; g < k_groups; ++g) {
        const uint32_t k0 = g << 5;
        if (row_valid) {
            const uint32_t w_idx = (g << 2) + (u_hi << 1);
            const uint32_t w0 = q_row[w_idx];
            const uint32_t w1 = q_row[w_idx + 1u];
            const half2    s  = p_row[g];
            const float fs = float(s.x);
            const float fb = float(s.y);
            *(threadgroup vec<T,4>*)(w_dst + 0u)  = vec<T,4>(fma(float4(float(w0 & 0xFu), float((w0 >> 4) & 0xFu), float((w0 >> 8) & 0xFu), float((w0 >> 12) & 0xFu)), fs, fb));
            *(threadgroup vec<T,4>*)(w_dst + 4u)  = vec<T,4>(fma(float4(float((w0 >> 16) & 0xFu), float((w0 >> 20) & 0xFu), float((w0 >> 24) & 0xFu), float((w0 >> 28) & 0xFu)), fs, fb));
            *(threadgroup vec<T,4>*)(w_dst + 8u)  = vec<T,4>(fma(float4(float(w1 & 0xFu), float((w1 >> 4) & 0xFu), float((w1 >> 8) & 0xFu), float((w1 >> 12) & 0xFu)), fs, fb));
            *(threadgroup vec<T,4>*)(w_dst + 12u) = vec<T,4>(fma(float4(float((w1 >> 16) & 0xFu), float((w1 >> 20) & 0xFu), float((w1 >> 24) & 0xFu), float((w1 >> 28) & 0xFu)), fs, fb));
        } else {
            *(threadgroup vec<T,4>*)(w_dst + 0u)  = vec<T,4>(float4(0.0f));
            *(threadgroup vec<T,4>*)(w_dst + 4u)  = vec<T,4>(float4(0.0f));
            *(threadgroup vec<T,4>*)(w_dst + 8u)  = vec<T,4>(float4(0.0f));
            *(threadgroup vec<T,4>*)(w_dst + 12u) = vec<T,4>(float4(0.0f));
        }

        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = q4e_activation<T, RoundX>((lb < B) ? x_tile[uint64_t(lb) * x_stride + k0 + lk] : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_sg * 16u < B) {
            const bool do_c1 = (c_sg * 16u + 8u) < B;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<T, 8, 8> x0, x1;
                simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    simdgroup_matrix<T, 8, 8> wf;
                    simdgroup_load(wf, &w_smem[(r_sg * 32u + r * 8u) * WS + ks], WS);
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
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t rr = r_sg * 32u + r * 8u;
            simdgroup_store(acc[r][0], &w_out[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_out[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool silu_flag = (p.flags & 1u) != 0u;
    for (uint32_t idx = tid; idx < 2048u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B && n < p.N) {
            float v = w_out[lr * WS + lb] * p.scale;
            y_tile[uint64_t(lb) * p.N + n] = (silu_flag && n < 256u) ? (v / (1.0f + exp(-v))) : v;
        }
    }
}
Q4E_PRECISIONS(q4e_gemm_q4_32_mma, device const ExpertTrapState*, device const uint32_t*, device const half2*, device const float*, device float*, constant Q4eGemmParams&, uint2, uint, uint, uint)

// 10A-MMA32. 2D 32x32-Tiled 2x2-SG Bank-Padded Q4_32 GEMM for Small-N (N < 2048, K % 32 == 0)
template<typename T, bool RoundX>
kernel void q4e_gemm_q4_32_mma32(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const uint32_t* qs [[buffer(0)]],
    device const half2*    pr [[buffer(1)]],
    device const float*    x  [[buffer(2)]], // [B, x_stride]
    device float*          y  [[buffer(3)]], // [B, N]
    constant Q4eGemmParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    (void)lane;
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B        = min(32u, p.B - b_base);
    const uint32_t k_words  = p.K >> 3;
    const uint32_t k_groups = p.K >> 5;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;
    device const float* x_tile = x + uint64_t(b_base) * x_stride;
    device float*       y_tile = y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup Q4eTileStorage<T, 32 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;

    const uint32_t r_sg = sg_id >> 1; // 0..1 (16 rows each)
    const uint32_t c_sg = sg_id & 1u; // 0..1 (16 cols each)

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row     = tid >> 2;          // 0..31
    const uint32_t u_sub     = tid & 3u;          // 0..3
    const uint32_t u_col     = u_sub << 3;        // 0, 8, 16, 24
    const uint32_t global_r  = min(row_base + u_row, p.N - 1u);
    const bool     row_valid = (row_base + u_row) < p.N;

    device const uint32_t* q_row = qs + uint64_t(global_r) * k_words;
    device const half2*    p_row = pr + uint64_t(global_r) * k_groups;
    threadgroup T*     w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t g = 0u; g < k_groups; ++g) {
        const uint32_t k0 = g << 5;
        if (row_valid) {
            const uint32_t w = q_row[(g << 2) + u_sub];
            const half2    s = p_row[g];
            const float fs = float(s.x);
            const float fb = float(s.y);
            *(threadgroup vec<T,4>*)(w_dst + 0u) = vec<T,4>(fma(float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu)), fs, fb));
            *(threadgroup vec<T,4>*)(w_dst + 4u) = vec<T,4>(fma(float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu)), fs, fb));
        } else {
            *(threadgroup vec<T,4>*)(w_dst + 0u) = vec<T,4>(float4(0.0f));
            *(threadgroup vec<T,4>*)(w_dst + 4u) = vec<T,4>(float4(0.0f));
        }

        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = q4e_activation<T, RoundX>((lb < B) ? x_tile[uint64_t(lb) * x_stride + k0 + lk] : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_sg * 16u < B) {
            const bool do_c1 = (c_sg * 16u + 8u) < B;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<T, 8, 8> x0, x1;
                simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                #pragma unroll
                for (uint32_t r = 0u; r < 2u; ++r) {
                    simdgroup_matrix<T, 8, 8> wf;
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
            simdgroup_store(acc[r][0], &w_out[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_out[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool silu_flag = (p.flags & 1u) != 0u;
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B && n < p.N) {
            float v = w_out[lr * WS + lb] * p.scale;
            y_tile[uint64_t(lb) * p.N + n] = (silu_flag && n < 256u) ? (v / (1.0f + exp(-v))) : v;
        }
    }
}
Q4E_PRECISIONS(q4e_gemm_q4_32_mma32, device const ExpertTrapState*, device const uint32_t*, device const half2*, device const float*, device float*, constant Q4eGemmParams&, uint2, uint, uint, uint)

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

// 10B-MMA. 2D 64x32-Tiled 2x2-SG Bank-Padded (WS=36, XS=36) Raw Q4_K GEMM (K % 256 == 0)
template<typename T, bool RoundX>
kernel void q4e_gemm_q4k_mma(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q4_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    (void)lane;
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 64u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B        = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;
    device const float* x_tile = x + uint64_t(b_base) * x_stride;
    device float*       y_tile = y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup Q4eTileStorage<T, 64 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        acc[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint32_t u_row     = tid >> 1;
    const uint32_t u_half    = (tid & 1u) << 4;
    const uint32_t global_r  = min(row_base + u_row, p.N - 1u);
    const bool     row_valid = (row_base + u_row) < p.N;

    device const block_q4_K_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup T*           w_dst = w_smem + u_row * WS + u_half;

    for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
        device const block_q4_K_raw* blk = w_row + bi;
        const float d  = row_valid ? float(blk->d)    : 0.0f;
        const float dm = row_valid ? float(blk->dmin) : 0.0f;

        #pragma unroll
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t k0   = (bi << 8) + (sub << 5);
            const uint32_t pair = sub >> 1;
            const uint32_t sh   = (sub & 1u) * 4u;

            if (row_valid) {
                float sc = 0.0f, m = 0.0f;
                get_scale_min_k4(sub, blk->scales, sc, m);
                const float ds = d * sc, dmv = dm * m;
                device const uint8_t* qp = blk->qs + pair * 32u + u_half;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t q4 = (*(device const uint32_t*)(qp + j * 4u) >> sh) & 0x0F0F0F0Fu;
                    *(threadgroup vec<T,4>*)(w_dst + j * 4u) = vec<T,4>(fma(
                        float4(float(q4 & 0xFu), float((q4 >> 8) & 0xFu), float((q4 >> 16) & 0xFu), float((q4 >> 24) & 0xFu)),
                        ds, -dmv));
                }
            } else {
                *(threadgroup vec<T,4>*)(w_dst + 0u)  = vec<T,4>(float4(0.0f));
                *(threadgroup vec<T,4>*)(w_dst + 4u)  = vec<T,4>(float4(0.0f));
                *(threadgroup vec<T,4>*)(w_dst + 8u)  = vec<T,4>(float4(0.0f));
                *(threadgroup vec<T,4>*)(w_dst + 12u) = vec<T,4>(float4(0.0f));
            }

            for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
                const uint32_t lb = idx & 31u;
                const uint32_t lk = idx >> 5;
                x_smem[lk * XS + lb] = q4e_activation<T, RoundX>((lb < B) ? x_tile[uint64_t(lb) * x_stride + k0 + lk] : 0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (c_sg * 16u < B) {
                const bool do_c1 = (c_sg * 16u + 8u) < B;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<T, 8, 8> x0, x1;
                    simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                    if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                    #pragma unroll
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        simdgroup_matrix<T, 8, 8> wf;
                        simdgroup_load(wf, &w_smem[(r_sg * 32u + r * 8u) * WS + ks], WS);
                        simdgroup_multiply_accumulate(acc[r][0], wf, x0, acc[r][0]);
                        if (do_c1) simdgroup_multiply_accumulate(acc[r][1], wf, x1, acc[r][1]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (c_sg * 16u < B) {
        const bool do_c1 = (c_sg * 16u + 8u) < B;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t rr = r_sg * 32u + r * 8u;
            simdgroup_store(acc[r][0], &w_out[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_out[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool silu_flag = (p.flags & 1u) != 0u;
    for (uint32_t idx = tid; idx < 2048u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B && n < p.N) {
            float v = w_out[lr * WS + lb] * p.scale;
            y_tile[uint64_t(lb) * p.N + n] = (silu_flag && n < 256u) ? (v / (1.0f + exp(-v))) : v;
        }
    }
}
Q4E_PRECISIONS(q4e_gemm_q4k_mma, device const ExpertTrapState*, device const block_q4_K_raw*, device const float*, device float*, constant Q4eGemmParams&, uint2, uint, uint, uint)

// 10B-MMA32. 2D 32x32-Tiled 2x2-SG Bank-Padded Raw Q4_K GEMM for Small-N (N < 2048, K % 256 == 0)
template<typename T, bool RoundX>
kernel void q4e_gemm_q4k_mma32(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q4_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    (void)lane;
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B        = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;
    device const float* x_tile = x + uint64_t(b_base) * x_stride;
    device float*       y_tile = y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup Q4eTileStorage<T, 32 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row     = tid >> 2;
    const uint32_t u_col     = (tid & 3u) << 3;
    const uint32_t global_r  = min(row_base + u_row, p.N - 1u);
    const bool     row_valid = (row_base + u_row) < p.N;

    device const block_q4_K_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup T*           w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
        device const block_q4_K_raw* blk = w_row + bi;
        const float d  = row_valid ? float(blk->d)    : 0.0f;
        const float dm = row_valid ? float(blk->dmin) : 0.0f;

        #pragma unroll
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t k0   = (bi << 8) + (sub << 5);
            const uint32_t pair = sub >> 1;
            const uint32_t sh   = (sub & 1u) * 4u;

            if (row_valid) {
                float sc = 0.0f, m = 0.0f;
                get_scale_min_k4(sub, blk->scales, sc, m);
                const float ds = d * sc, dmv = dm * m;
                const uint32_t q0 = (*(device const uint32_t*)(blk->qs + pair * 32u + u_col)      >> sh) & 0x0F0F0F0Fu;
                const uint32_t q1 = (*(device const uint32_t*)(blk->qs + pair * 32u + u_col + 4u) >> sh) & 0x0F0F0F0Fu;
                *(threadgroup vec<T,4>*)(w_dst + 0u) = vec<T,4>(fma(float4(float(q0 & 0xFu), float((q0 >> 8) & 0xFu), float((q0 >> 16) & 0xFu), float((q0 >> 24) & 0xFu)), ds, -dmv));
                *(threadgroup vec<T,4>*)(w_dst + 4u) = vec<T,4>(fma(float4(float(q1 & 0xFu), float((q1 >> 8) & 0xFu), float((q1 >> 16) & 0xFu), float((q1 >> 24) & 0xFu)), ds, -dmv));
            } else {
                *(threadgroup vec<T,4>*)(w_dst + 0u) = vec<T,4>(float4(0.0f));
                *(threadgroup vec<T,4>*)(w_dst + 4u) = vec<T,4>(float4(0.0f));
            }

            for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
                const uint32_t lb = idx & 31u;
                const uint32_t lk = idx >> 5;
                x_smem[lk * XS + lb] = q4e_activation<T, RoundX>((lb < B) ? x_tile[uint64_t(lb) * x_stride + k0 + lk] : 0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (c_sg * 16u < B) {
                const bool do_c1 = (c_sg * 16u + 8u) < B;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<T, 8, 8> x0, x1;
                    simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                    if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                    #pragma unroll
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        simdgroup_matrix<T, 8, 8> wf;
                        simdgroup_load(wf, &w_smem[(r_sg * 16u + r * 8u) * WS + ks], WS);
                        simdgroup_multiply_accumulate(acc[r][0], wf, x0, acc[r][0]);
                        if (do_c1) simdgroup_multiply_accumulate(acc[r][1], wf, x1, acc[r][1]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (c_sg * 16u < B) {
        const bool do_c1 = (c_sg * 16u + 8u) < B;
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t rr = r_sg * 16u + r * 8u;
            simdgroup_store(acc[r][0], &w_out[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_out[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool silu_flag = (p.flags & 1u) != 0u;
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B && n < p.N) {
            float v = w_out[lr * WS + lb] * p.scale;
            y_tile[uint64_t(lb) * p.N + n] = (silu_flag && n < 256u) ? (v / (1.0f + exp(-v))) : v;
        }
    }
}
Q4E_PRECISIONS(q4e_gemm_q4k_mma32, device const ExpertTrapState*, device const block_q4_K_raw*, device const float*, device float*, constant Q4eGemmParams&, uint2, uint, uint, uint)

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

// 10C-MMA. 2D 64x32-Tiled 2x2-SG Bank-Padded (WS=36, XS=36) Q6_K GEMM (K % 256 == 0)
template<typename T, bool RoundX>
kernel void q4e_gemm_q6k_mma(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q6_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [B, x_stride]
    device float*                y [[buffer(2)]], // [B, N]
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    (void)lane;
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 64u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B        = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;
    device const float* x_tile = x + uint64_t(b_base) * x_stride;
    device float*       y_tile = y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup Q4eTileStorage<T, 64 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        acc[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint32_t u_row     = tid >> 1;
    const uint32_t u_hi      = tid & 1u;
    const uint32_t u_half    = u_hi << 4;
    const uint32_t global_r  = min(row_base + u_row, p.N - 1u);
    const bool     row_valid = (row_base + u_row) < p.N;

    device const block_q6_K_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup T*           w_dst = w_smem + u_row * WS + u_half;

    for (uint32_t k0 = 0u; k0 < p.K; k0 += 32u) {
        const uint32_t bi     = k0 >> 8;
        const uint32_t in_blk = k0 & 255u;
        const uint32_t idx128 = in_blk >> 7;
        const uint32_t q_grp  = (in_blk & 127u) >> 5;
        const uint32_t ql_off = idx128 * 64u + (q_grp & 1u) * 32u + u_half;
        const uint32_t qh_off = idx128 * 32u + u_half;
        const uint32_t ql_sh  = (q_grp >= 2u) ? 4u : 0u;
        const uint32_t qh_sh  = q_grp * 2u;
        const uint32_t sc_idx = idx128 * 8u + q_grp * 2u + u_hi;

        if (row_valid) {
            device const block_q6_K_raw* blk = w_row + bi;
            const float ds = float(blk->d) * float(blk->scales[sc_idx]);
            device const uint8_t* qlp = blk->ql + ql_off;
            device const uint8_t* qhp = blk->qh + qh_off;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uchar4 qlb = uchar4(*(device const packed_uchar4*)(qlp + j * 4u));
                const uchar4 qhb = uchar4(*(device const packed_uchar4*)(qhp + j * 4u));
                const float4 qf  = float4(
                    float(int(((qlb.x >> ql_sh) & 0xFu) | (((qhb.x >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((qlb.y >> ql_sh) & 0xFu) | (((qhb.y >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((qlb.z >> ql_sh) & 0xFu) | (((qhb.z >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((qlb.w >> ql_sh) & 0xFu) | (((qhb.w >> qh_sh) & 0x3u) << 4)) - 32));
                *(threadgroup vec<T,4>*)(w_dst + j * 4u) = vec<T,4>(qf * ds);
            }
        } else {
            *(threadgroup vec<T,4>*)(w_dst + 0u)  = vec<T,4>(float4(0.0f));
            *(threadgroup vec<T,4>*)(w_dst + 4u)  = vec<T,4>(float4(0.0f));
            *(threadgroup vec<T,4>*)(w_dst + 8u)  = vec<T,4>(float4(0.0f));
            *(threadgroup vec<T,4>*)(w_dst + 12u) = vec<T,4>(float4(0.0f));
        }

        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = q4e_activation<T, RoundX>((lb < B) ? x_tile[uint64_t(lb) * x_stride + k0 + lk] : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_sg * 16u < B) {
            const bool do_c1 = (c_sg * 16u + 8u) < B;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<T, 8, 8> x0, x1;
                simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    simdgroup_matrix<T, 8, 8> wf;
                    simdgroup_load(wf, &w_smem[(r_sg * 32u + r * 8u) * WS + ks], WS);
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
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t rr = r_sg * 32u + r * 8u;
            simdgroup_store(acc[r][0], &w_out[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_out[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool silu_flag = (p.flags & 1u) != 0u;
    for (uint32_t idx = tid; idx < 2048u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B && n < p.N) {
            float v = w_out[lr * WS + lb] * p.scale;
            y_tile[uint64_t(lb) * p.N + n] = (silu_flag && n < 256u) ? (v / (1.0f + exp(-v))) : v;
        }
    }
}
Q4E_PRECISIONS(q4e_gemm_q6k_mma, device const ExpertTrapState*, device const block_q6_K_raw*, device const float*, device float*, constant Q4eGemmParams&, uint2, uint, uint, uint)

// 10C-MMA32. 2D 32x32-Tiled 2x2-SG Bank-Padded Q6_K GEMM for Small-N (N < 2048, K % 256 == 0)
template<typename T, bool RoundX>
kernel void q4e_gemm_q6k_mma32(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q6_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    (void)lane;
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B        = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;
    device const float* x_tile = x + uint64_t(b_base) * x_stride;
    device float*       y_tile = y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup Q4eTileStorage<T, 32 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row     = tid >> 2;
    const uint32_t u_col     = (tid & 3u) << 3;
    const uint32_t global_r  = min(row_base + u_row, p.N - 1u);
    const bool     row_valid = (row_base + u_row) < p.N;

    device const block_q6_K_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup T*           w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t k0 = 0u; k0 < p.K; k0 += 32u) {
        const uint32_t bi     = k0 >> 8;
        const uint32_t in_blk = k0 & 255u;
        const uint32_t idx128 = in_blk >> 7;
        const uint32_t q_grp  = (in_blk & 127u) >> 5;
        const uint32_t ql_off = idx128 * 64u + (q_grp & 1u) * 32u + u_col;
        const uint32_t qh_off = idx128 * 32u + u_col;
        const uint32_t ql_sh  = (q_grp >= 2u) ? 4u : 0u;
        const uint32_t qh_sh  = q_grp * 2u;
        const uint32_t sc_idx = idx128 * 8u + q_grp * 2u + (u_col >> 4);

        if (row_valid) {
            device const block_q6_K_raw* blk = w_row + bi;
            const float ds = float(blk->d) * float(blk->scales[sc_idx]);
            const uchar4 ql0 = uchar4(*(device const packed_uchar4*)(blk->ql + ql_off));
            const uchar4 ql1 = uchar4(*(device const packed_uchar4*)(blk->ql + ql_off + 4u));
            const uchar4 qh0 = uchar4(*(device const packed_uchar4*)(blk->qh + qh_off));
            const uchar4 qh1 = uchar4(*(device const packed_uchar4*)(blk->qh + qh_off + 4u));
            *(threadgroup vec<T,4>*)(w_dst + 0u) = vec<T,4>(float4(
                float(int(((ql0.x >> ql_sh) & 0xFu) | (((qh0.x >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql0.y >> ql_sh) & 0xFu) | (((qh0.y >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql0.z >> ql_sh) & 0xFu) | (((qh0.z >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql0.w >> ql_sh) & 0xFu) | (((qh0.w >> qh_sh) & 0x3u) << 4)) - 32)) * ds);
            *(threadgroup vec<T,4>*)(w_dst + 4u) = vec<T,4>(float4(
                float(int(((ql1.x >> ql_sh) & 0xFu) | (((qh1.x >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql1.y >> ql_sh) & 0xFu) | (((qh1.y >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql1.z >> ql_sh) & 0xFu) | (((qh1.z >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql1.w >> ql_sh) & 0xFu) | (((qh1.w >> qh_sh) & 0x3u) << 4)) - 32)) * ds);
        } else {
            *(threadgroup vec<T,4>*)(w_dst + 0u) = vec<T,4>(float4(0.0f));
            *(threadgroup vec<T,4>*)(w_dst + 4u) = vec<T,4>(float4(0.0f));
        }

        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = q4e_activation<T, RoundX>((lb < B) ? x_tile[uint64_t(lb) * x_stride + k0 + lk] : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_sg * 16u < B) {
            const bool do_c1 = (c_sg * 16u + 8u) < B;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<T, 8, 8> x0, x1;
                simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                #pragma unroll
                for (uint32_t r = 0u; r < 2u; ++r) {
                    simdgroup_matrix<T, 8, 8> wf;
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
            simdgroup_store(acc[r][0], &w_out[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_out[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool silu_flag = (p.flags & 1u) != 0u;
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B && n < p.N) {
            float v = w_out[lr * WS + lb] * p.scale;
            y_tile[uint64_t(lb) * p.N + n] = (silu_flag && n < 256u) ? (v / (1.0f + exp(-v))) : v;
        }
    }
}
Q4E_PRECISIONS(q4e_gemm_q6k_mma32, device const ExpertTrapState*, device const block_q6_K_raw*, device const float*, device float*, constant Q4eGemmParams&, uint2, uint, uint, uint)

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

// 10D-Q5K-MMA. 2D 64x32-Tiled 2x2-SG Bank-Padded (WS=36, XS=36) Q5_K GEMM (K % 256 == 0)
template<typename T, bool RoundX>
kernel void q4e_gemm_q5k_mma(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q5_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    (void)lane;
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 64u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B        = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;
    device const float* x_tile = x + uint64_t(b_base) * x_stride;
    device float*       y_tile = y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup Q4eTileStorage<T, 64 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        acc[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint32_t u_row     = tid >> 1;
    const uint32_t u_half    = (tid & 1u) << 4;
    const uint32_t global_r  = min(row_base + u_row, p.N - 1u);
    const bool     row_valid = (row_base + u_row) < p.N;

    device const block_q5_K_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup T*           w_dst = w_smem + u_row * WS + u_half;

    for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
        device const block_q5_K_raw* blk = w_row + bi;
        const float d  = row_valid ? float(blk->d)    : 0.0f;
        const float dm = row_valid ? float(blk->dmin) : 0.0f;
        device const uint8_t* hp = blk->qh + u_half;

        #pragma unroll
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t k0   = (bi << 8) + (sub << 5);
            const uint32_t pair = sub >> 1;
            const uint32_t sh   = (sub & 1u) * 4u;

            if (row_valid) {
                float sc = 0.0f, m = 0.0f;
                get_scale_min_k4(sub, blk->scales, sc, m);
                const float ds = d * sc, dmv = dm * m;
                device const uint8_t* qp = blk->qs + pair * 32u + u_half;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t q4 = *(device const uint32_t*)(qp + j * 4u);
                    const uint32_t h4 = *(device const uint32_t*)(hp + j * 4u);
                    const uint32_t u4 = ((q4 >> sh) & 0x0F0F0F0Fu) | (((h4 >> sub) & 0x01010101u) << 4);
                    *(threadgroup vec<T,4>*)(w_dst + j * 4u) = vec<T,4>(fma(
                        float4(float(u4 & 0x1Fu), float((u4 >> 8) & 0x1Fu), float((u4 >> 16) & 0x1Fu), float((u4 >> 24) & 0x1Fu)),
                        ds, -dmv));
                }
            } else {
                *(threadgroup vec<T,4>*)(w_dst + 0u)  = vec<T,4>(float4(0.0f));
                *(threadgroup vec<T,4>*)(w_dst + 4u)  = vec<T,4>(float4(0.0f));
                *(threadgroup vec<T,4>*)(w_dst + 8u)  = vec<T,4>(float4(0.0f));
                *(threadgroup vec<T,4>*)(w_dst + 12u) = vec<T,4>(float4(0.0f));
            }

            for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
                const uint32_t lb = idx & 31u;
                const uint32_t lk = idx >> 5;
                x_smem[lk * XS + lb] = q4e_activation<T, RoundX>((lb < B) ? x_tile[uint64_t(lb) * x_stride + k0 + lk] : 0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (c_sg * 16u < B) {
                const bool do_c1 = (c_sg * 16u + 8u) < B;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<T, 8, 8> x0, x1;
                    simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                    if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                    #pragma unroll
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        simdgroup_matrix<T, 8, 8> wf;
                        simdgroup_load(wf, &w_smem[(r_sg * 32u + r * 8u) * WS + ks], WS);
                        simdgroup_multiply_accumulate(acc[r][0], wf, x0, acc[r][0]);
                        if (do_c1) simdgroup_multiply_accumulate(acc[r][1], wf, x1, acc[r][1]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (c_sg * 16u < B) {
        const bool do_c1 = (c_sg * 16u + 8u) < B;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t rr = r_sg * 32u + r * 8u;
            simdgroup_store(acc[r][0], &w_out[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_out[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool silu_flag = (p.flags & 1u) != 0u;
    for (uint32_t idx = tid; idx < 2048u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B && n < p.N) {
            float v = w_out[lr * WS + lb] * p.scale;
            y_tile[uint64_t(lb) * p.N + n] = (silu_flag && n < 256u) ? (v / (1.0f + exp(-v))) : v;
        }
    }
}
Q4E_PRECISIONS(q4e_gemm_q5k_mma, device const ExpertTrapState*, device const block_q5_K_raw*, device const float*, device float*, constant Q4eGemmParams&, uint2, uint, uint, uint)

// 10D-Q5K-MMA32. 2D 32x32-Tiled 2x2-SG Bank-Padded Q5_K GEMM for Small-N (N < 2048, K % 256 == 0)
template<typename T, bool RoundX>
kernel void q4e_gemm_q5k_mma32(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q5_K_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    (void)lane;
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B        = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 8;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;
    device const float* x_tile = x + uint64_t(b_base) * x_stride;
    device float*       y_tile = y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup Q4eTileStorage<T, 32 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row     = tid >> 2;
    const uint32_t u_col     = (tid & 3u) << 3;
    const uint32_t global_r  = min(row_base + u_row, p.N - 1u);
    const bool     row_valid = (row_base + u_row) < p.N;

    device const block_q5_K_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup T*           w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
        device const block_q5_K_raw* blk = w_row + bi;
        const float d  = row_valid ? float(blk->d)    : 0.0f;
        const float dm = row_valid ? float(blk->dmin) : 0.0f;
        const uint32_t h0 = row_valid ? *(device const uint32_t*)(blk->qh + u_col)      : 0u;
        const uint32_t h1 = row_valid ? *(device const uint32_t*)(blk->qh + u_col + 4u) : 0u;

        #pragma unroll
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t k0   = (bi << 8) + (sub << 5);
            const uint32_t pair = sub >> 1;
            const uint32_t sh   = (sub & 1u) * 4u;

            if (row_valid) {
                float sc = 0.0f, m = 0.0f;
                get_scale_min_k4(sub, blk->scales, sc, m);
                const float ds = d * sc, dmv = dm * m;
                const uint32_t q0 = ((*(device const uint32_t*)(blk->qs + pair * 32u + u_col)      >> sh) & 0x0F0F0F0Fu) | (((h0 >> sub) & 0x01010101u) << 4);
                const uint32_t q1 = ((*(device const uint32_t*)(blk->qs + pair * 32u + u_col + 4u) >> sh) & 0x0F0F0F0Fu) | (((h1 >> sub) & 0x01010101u) << 4);
                *(threadgroup vec<T,4>*)(w_dst + 0u) = vec<T,4>(fma(float4(float(q0 & 0x1Fu), float((q0 >> 8) & 0x1Fu), float((q0 >> 16) & 0x1Fu), float((q0 >> 24) & 0x1Fu)), ds, -dmv));
                *(threadgroup vec<T,4>*)(w_dst + 4u) = vec<T,4>(fma(float4(float(q1 & 0x1Fu), float((q1 >> 8) & 0x1Fu), float((q1 >> 16) & 0x1Fu), float((q1 >> 24) & 0x1Fu)), ds, -dmv));
            } else {
                *(threadgroup vec<T,4>*)(w_dst + 0u) = vec<T,4>(float4(0.0f));
                *(threadgroup vec<T,4>*)(w_dst + 4u) = vec<T,4>(float4(0.0f));
            }

            for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
                const uint32_t lb = idx & 31u;
                const uint32_t lk = idx >> 5;
                x_smem[lk * XS + lb] = q4e_activation<T, RoundX>((lb < B) ? x_tile[uint64_t(lb) * x_stride + k0 + lk] : 0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (c_sg * 16u < B) {
                const bool do_c1 = (c_sg * 16u + 8u) < B;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_matrix<T, 8, 8> x0, x1;
                    simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                    if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                    #pragma unroll
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        simdgroup_matrix<T, 8, 8> wf;
                        simdgroup_load(wf, &w_smem[(r_sg * 16u + r * 8u) * WS + ks], WS);
                        simdgroup_multiply_accumulate(acc[r][0], wf, x0, acc[r][0]);
                        if (do_c1) simdgroup_multiply_accumulate(acc[r][1], wf, x1, acc[r][1]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (c_sg * 16u < B) {
        const bool do_c1 = (c_sg * 16u + 8u) < B;
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t rr = r_sg * 16u + r * 8u;
            simdgroup_store(acc[r][0], &w_out[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_out[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool silu_flag = (p.flags & 1u) != 0u;
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B && n < p.N) {
            float v = w_out[lr * WS + lb] * p.scale;
            y_tile[uint64_t(lb) * p.N + n] = (silu_flag && n < 256u) ? (v / (1.0f + exp(-v))) : v;
        }
    }
}
Q4E_PRECISIONS(q4e_gemm_q5k_mma32, device const ExpertTrapState*, device const block_q5_K_raw*, device const float*, device float*, constant Q4eGemmParams&, uint2, uint, uint, uint)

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

// 10D-Q8_0-MMA. 2D 64x32-Tiled 2x2-SG Bank-Padded (WS=36, XS=36) Q8_0 GEMM (K % 32 == 0)
template<typename T, bool RoundX>
kernel void q4e_gemm_q8_0_mma(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q8_0_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]], // [B, x_stride]
    device float*                y [[buffer(2)]], // [B, N]
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    (void)lane;
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 64u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B        = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 5;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;
    device const float* x_tile = x + uint64_t(b_base) * x_stride;
    device float*       y_tile = y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup Q4eTileStorage<T, 64 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        acc[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint32_t u_row     = tid >> 1;
    const uint32_t u_half    = (tid & 1u) << 4;
    const uint32_t global_r  = min(row_base + u_row, p.N - 1u);
    const bool     row_valid = (row_base + u_row) < p.N;

    device const block_q8_0_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup T*           w_dst = w_smem + u_row * WS + u_half;

    for (uint32_t g = 0u; g < n_blocks; ++g) {
        const uint32_t k0 = g << 5;
        if (row_valid) {
            device const block_q8_0_raw* blk = w_row + g;
            const float dv = float(blk->d);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                *(threadgroup vec<T,4>*)(w_dst + j * 4u) =
                    vec<T,4>(float4(char4(*(device const packed_char4*)(blk->qs + u_half + j * 4u))) * dv);
            }
        } else {
            *(threadgroup vec<T,4>*)(w_dst + 0u)  = vec<T,4>(float4(0.0f));
            *(threadgroup vec<T,4>*)(w_dst + 4u)  = vec<T,4>(float4(0.0f));
            *(threadgroup vec<T,4>*)(w_dst + 8u)  = vec<T,4>(float4(0.0f));
            *(threadgroup vec<T,4>*)(w_dst + 12u) = vec<T,4>(float4(0.0f));
        }

        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = q4e_activation<T, RoundX>((lb < B) ? x_tile[uint64_t(lb) * x_stride + k0 + lk] : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_sg * 16u < B) {
            const bool do_c1 = (c_sg * 16u + 8u) < B;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<T, 8, 8> x0, x1;
                simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    simdgroup_matrix<T, 8, 8> wf;
                    simdgroup_load(wf, &w_smem[(r_sg * 32u + r * 8u) * WS + ks], WS);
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
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t rr = r_sg * 32u + r * 8u;
            simdgroup_store(acc[r][0], &w_out[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_out[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool silu_flag = (p.flags & 1u) != 0u;
    for (uint32_t idx = tid; idx < 2048u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B && n < p.N) {
            float v = w_out[lr * WS + lb] * p.scale;
            y_tile[uint64_t(lb) * p.N + n] = (silu_flag && n < 256u) ? (v / (1.0f + exp(-v))) : v;
        }
    }
}
Q4E_PRECISIONS(q4e_gemm_q8_0_mma, device const ExpertTrapState*, device const block_q8_0_raw*, device const float*, device float*, constant Q4eGemmParams&, uint2, uint, uint, uint)

// 10D-Q8_0-MMA32. 2D 32x32-Tiled 2x2-SG Bank-Padded Q8_0 GEMM for Small-N (N < 2048, K % 32 == 0)
template<typename T, bool RoundX>
kernel void q4e_gemm_q8_0_mma32(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const block_q8_0_raw* W [[buffer(0)]],
    device const float*          x [[buffer(1)]],
    device float*                y [[buffer(2)]],
    constant Q4eGemmParams&      p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    (void)lane;
    if (trap && trap->tripped != 0u) return;
    const uint32_t row_base = tg_id.x * 32u;
    const uint32_t b_base   = tg_id.y * 32u;
    if (row_base >= p.N || b_base >= p.B) return;
    const uint32_t B        = min(32u, p.B - b_base);
    const uint32_t n_blocks = p.K >> 5;
    const uint32_t x_stride = (p.flags & 2u) ? 260u : p.K;
    device const float* x_tile = x + uint64_t(b_base) * x_stride;
    device float*       y_tile = y + uint64_t(b_base) * p.N;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 36u;
    threadgroup Q4eTileStorage<T, 32 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;

    const uint32_t r_sg = sg_id >> 1;
    const uint32_t c_sg = sg_id & 1u;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row     = tid >> 2;
    const uint32_t u_col     = (tid & 3u) << 3;
    const uint32_t global_r  = min(row_base + u_row, p.N - 1u);
    const bool     row_valid = (row_base + u_row) < p.N;

    device const block_q8_0_raw* w_row = W + uint64_t(global_r) * n_blocks;
    threadgroup T*           w_dst = w_smem + u_row * WS + u_col;

    for (uint32_t g = 0u; g < n_blocks; ++g) {
        const uint32_t k0 = g << 5;
        if (row_valid) {
            device const block_q8_0_raw* blk = w_row + g;
            const float dv = float(blk->d);
            *(threadgroup vec<T,4>*)(w_dst + 0u) = vec<T,4>(float4(char4(*(device const packed_char4*)(blk->qs + u_col))) * dv);
            *(threadgroup vec<T,4>*)(w_dst + 4u) = vec<T,4>(float4(char4(*(device const packed_char4*)(blk->qs + u_col + 4u))) * dv);
        } else {
            *(threadgroup vec<T,4>*)(w_dst + 0u) = vec<T,4>(float4(0.0f));
            *(threadgroup vec<T,4>*)(w_dst + 4u) = vec<T,4>(float4(0.0f));
        }

        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = q4e_activation<T, RoundX>((lb < B) ? x_tile[uint64_t(lb) * x_stride + k0 + lk] : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_sg * 16u < B) {
            const bool do_c1 = (c_sg * 16u + 8u) < B;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<T, 8, 8> x0, x1;
                simdgroup_load(x0, &x_smem[ks * XS + c_sg * 16u], XS);
                if (do_c1) simdgroup_load(x1, &x_smem[ks * XS + c_sg * 16u + 8u], XS);
                #pragma unroll
                for (uint32_t r = 0u; r < 2u; ++r) {
                    simdgroup_matrix<T, 8, 8> wf;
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
            simdgroup_store(acc[r][0], &w_out[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_out[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool silu_flag = (p.flags & 1u) != 0u;
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B && n < p.N) {
            float v = w_out[lr * WS + lb] * p.scale;
            y_tile[uint64_t(lb) * p.N + n] = (silu_flag && n < 256u) ? (v / (1.0f + exp(-v))) : v;
        }
    }
}
Q4E_PRECISIONS(q4e_gemm_q8_0_mma32, device const ExpertTrapState*, device const block_q8_0_raw*, device const float*, device float*, constant Q4eGemmParams&, uint2, uint, uint, uint)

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

// 10E-1B. 2D 32x32 Full-FP32 MMA Router Logits [B, 256] + Batched Shared Gate [B] (B >= 16)
//         Grid: ((n_experts + 31) / 32 + 1, (B + 31) / 32, 1), TG: (128, 1, 1)
kernel void q4e_moe_logits_mma_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* x          [[buffer(0)]], // [B, 2048]
    device const float* router_w   [[buffer(1)]], // [n_experts, 2048]
    device const float* shexp_gw   [[buffer(2)]], // [2048]
    device float*       logits     [[buffer(3)]], // [B, 256] (stride 256!)
    device float*       shexp_gate [[buffer(4)]], // [B]
    constant uint32_t&  n_experts  [[buffer(5)]],
    constant uint32_t&  B_total    [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t b_base = tg_id.y * 32u;
    if (b_base >= B_total) return;
    const uint32_t B_tile = min(32u, B_total - b_base);
    const uint32_t n_tiles = (n_experts + 31u) >> 5;

    if (tg_id.x == n_tiles) {
        threadgroup float gw_s[2048];
        for (uint32_t k = tid * 4u; k < 2048u; k += 512u) {
            *(threadgroup float4*)(gw_s + k) = *(device const float4*)(shexp_gw + k);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t lb = sg_id; lb < B_tile; lb += 4u) {
            device const float* xb = x + uint64_t(b_base + lb) * 2048u;
            float acc = 0.0f;
            for (uint32_t k = lane * 4u; k < 2048u; k += 128u) {
                acc += dot(*(device const float4*)(xb + k), *(threadgroup const float4*)(gw_s + k));
            }
            acc = simd_sum(acc);
            if (lane == 0u) shexp_gate[b_base + lb] = 1.0f / (1.0f + exp(-acc));
        }
        return;
    }

    const uint32_t row_base = tg_id.x * 32u;
    if (row_base >= n_experts) return;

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

    const uint32_t u_row     = tid >> 2;
    const uint32_t u_col     = (tid & 3u) << 3;
    const uint32_t global_r  = min(row_base + u_row, n_experts - 1u);
    const bool     row_valid = (row_base + u_row) < n_experts;

    device const float* w_row  = router_w + uint64_t(global_r) * 2048u;
    device const float* x_tile = x + uint64_t(b_base) * 2048u;
    threadgroup float*  w_dst  = w_smem + u_row * WS + u_col;

    for (uint32_t k0 = 0u; k0 < 2048u; k0 += 32u) {
        if (row_valid) {
            *(threadgroup float4*)(w_dst + 0u) = *(device const float4*)(w_row + k0 + u_col);
            *(threadgroup float4*)(w_dst + 4u) = *(device const float4*)(w_row + k0 + u_col + 4u);
        } else {
            *(threadgroup float4*)(w_dst + 0u) = float4(0.0f);
            *(threadgroup float4*)(w_dst + 4u) = float4(0.0f);
        }

        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t lb = idx & 31u;
            const uint32_t lk = idx >> 5;
            x_smem[lk * XS + lb] = (lb < B_tile) ? x_tile[uint64_t(lb) * 2048u + k0 + lk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c_sg * 16u < B_tile) {
            const bool do_c1 = (c_sg * 16u + 8u) < B_tile;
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

    if (c_sg * 16u < B_tile) {
        const bool do_c1 = (c_sg * 16u + 8u) < B_tile;
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t rr = r_sg * 16u + r * 8u;
            simdgroup_store(acc[r][0], &w_smem[rr * WS + c_sg * 16u], WS);
            if (do_c1) simdgroup_store(acc[r][1], &w_smem[rr * WS + c_sg * 16u + 8u], WS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t lb = idx & 31u;
        const uint32_t lr = idx >> 5;
        const uint32_t n  = row_base + lr;
        if (lb < B_tile && n < n_experts) {
            logits[uint64_t(b_base + lb) * 256u + n] = w_smem[lr * WS + lb];
        }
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

inline float eval_q4k_regs(
    float dsl, float dml, float dsh, float dmh,
    float4 ql, float4 qh,
    float4 x_lo, float4 x_hi, float xsum_lo, float xsum_hi
) {
    return fma(dsl, dot(ql, x_lo), -(dml * xsum_lo)) +
           fma(dsh, dot(qh, x_hi), -(dmh * xsum_hi));
}

inline float eval_q6k_regs(
    float d,
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7
) {
    return d * ((w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3)
              + (w4 * x4 + w5 * x5 + w6 * x6 + w7 * x7));
}

// 10G-1. 256-Thread Parallel Top-8 Softmax + O(1) Per-Expert Hybrid Cold/Hot Scheduler (B <= 512)
//        Grid: (1, 1, 1), TG: (256, 1, 1) (8 SGs: 47x faster than single-TG O(N^2) insertion sort!)
//        - hot_enable == 0 (B < 16 or dynamic_moe): emits all shared (first) & routed groups into gate_up_sched[0..9*B-1]
//        - hot_enable == 1 (16 <= B <= 512, full residency):
//            * Cold routed experts (1 <= cnt < hot_thresh, hot_thresh in [1..5]) -> gate_up_sched[0..cold_cap-1]
//            * Hot routed experts (cnt >= hot_thresh) + Shared Expert -> hot_tiles[0..hot_cap-1] + hot_ts
//            * Writes 8 MTLDispatchThreadgroupsIndirectArguments slots into indirect_args[0..23]
kernel void q4e_moe_topk_mb(
    device ExpertTrapState* trap [[buffer(30)]],
    constant uint32_t& n_experts [[buffer(5)]],
    device const int32_t* slot_table [[buffer(6)]],
    constant uint32_t& layer_idx [[buffer(7)]],
    device ExpertStepSlotObs* step_obs [[buffer(8)]],
    device const float* logits        [[buffer(0)]], // [B, 256]
    device uint32_t*    expert_ids    [[buffer(1)]], // [B, 8]
    device float*       expert_wts    [[buffer(2)]], // [B, 8]
    device uint4*       gate_up_sched [[buffer(3)]], // [9 * kMaxPrefillBatch] cold schedule
    constant uint32_t&  B             [[buffer(4)]],
    device uint4*       hot_tiles     [[buffer(9)]], // [1024] hot MMA16 tiles
    device uint32_t*    hot_ts        [[buffer(10)]], // [9 * kMaxPrefillBatch] hot (b<<4)|slot
    constant uint32_t&  hot_enable    [[buffer(11)]],
    device uint32_t*    indirect_args [[buffer(12)]], // [8 * 3] u32 indirect dispatch args
    constant uint32_t&  hot_thresh    [[buffer(13)]], // [1..5]
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) {
        if (tid == 0u && indirect_args != nullptr) {
            for (uint32_t s = 0u; s < 8u; ++s) {
                indirect_args[s * 3u + 0u] = 1u;
                indirect_args[s * 3u + 1u] = 0u;
                indirect_args[s * 3u + 2u] = 1u;
            }
        }
        return;
    }

    threadgroup atomic_uint tg_cnt[256];
    threadgroup atomic_uint tg_fill[256];
    threadgroup uint32_t    tg_off[256];
    threadgroup uint16_t    tg_eids[4096];    // 512 * 8 = 4096 logical eids (avoids device-memory RAW race)
    threadgroup uint16_t    tg_flat_ts[4096]; // 512 * 8 = 4096 ((b<<4)|k < 8192 fits uint16_t)
    threadgroup uint32_t    sg_sums[8];
    threadgroup uint32_t    tg_meta[4]; // [0]=all_hit, [1]=total_cold, [2]=total_hot

    atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_fill[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: 8 simdgroups compute per-token Top-8 Softmax in parallel!
    for (uint32_t b = sg_id; b < B; b += 8u) {
        device const float* lb = logits + uint64_t(b) * 256u;
        float vals[8];
        uint32_t ids[8];
        float local_max = -1e30f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t idx = lane + j * 32u;
            ids[j] = idx;
            vals[j] = idx < n_experts ? lb[idx] : -1e30f;
            local_max = max(local_max, vals[j]);
        }
        const float global_max = simd_max(local_max);

        float chosen_w[8];
        uint32_t chosen_id[8];
        float sum_w = 0.0f;
        for (uint32_t k = 0u; k < 8u; ++k) {
            float best_v = -1e30f;
            uint32_t best_j = 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (vals[j] > best_v) { best_v = vals[j]; best_j = j; }
            }
            float win_v = simd_max(best_v);
            bool is_win = (best_v == win_v);
            uint32_t win_id = simd_min(is_win ? ids[best_j] : 0xFFFFFFFFu);
            if (is_win && ids[best_j] == win_id) vals[best_j] = -1e30f;

            uint32_t safe_id = (win_id < n_experts) ? win_id : 0u;
            float safe_v = (win_id < n_experts) ? win_v : global_max;
            if (lane == 0u) {
                chosen_id[k] = safe_id;
                float w = exp(safe_v - global_max);
                chosen_w[k] = w;
                sum_w += w;
            }
        }
        if (lane == 0u) {
            device uint32_t* eids = expert_ids + uint64_t(b) * 8u;
            device float*    ewts = expert_wts + uint64_t(b) * 8u;
            float inv = 1.0f / max(sum_w, 1e-12f);
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t eid = chosen_id[k];
                eids[k] = eid;
                ewts[k] = chosen_w[k] * inv;
                tg_eids[b * 8u + k] = uint16_t(eid);
                atomic_fetch_add_explicit(&tg_cnt[eid], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // Phase 2: Exclusive prefix sum over per-expert counts -> tg_off[0..255]
    const uint32_t my_cnt = atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed);
    {
        uint32_t p_in = simd_prefix_exclusive_sum(my_cnt);
        if (lane == 31u) sg_sums[sg_id] = p_in + my_cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint32_t s = (lane < 8u) ? sg_sums[lane] : 0u;
            uint32_t sp = simd_prefix_exclusive_sum(s);
            if (lane < 8u) sg_sums[lane] = sp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_off[tid] = sg_sums[sg_id] + p_in;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Parallel scatter of all B * 8 routed (b<<4)|k entries into contiguous expert buckets
    const uint32_t n_pairs = B * 8u;
    for (uint32_t idx = tid; idx < n_pairs; idx += 256u) {
        uint32_t eid = uint32_t(tg_eids[idx]);
        uint32_t b   = idx >> 3;
        uint32_t k   = idx & 7u;
        uint32_t pos = tg_off[eid] + atomic_fetch_add_explicit(&tg_fill[eid], 1u, memory_order_relaxed);
        tg_flat_ts[pos] = uint16_t((b << 4) | k);
    }

    // Phase 4: Parallel 256-thread Flash-MoE trap check & observation logging (1 <= B <= 512)
    {
        const bool my_req  = (my_cnt > 0u);
        const bool my_miss = my_req && (slot_table[tid] < 0);
        const bool sg_miss = simd_any(my_miss);
        if (lane == 0u) sg_sums[sg_id] = uint32_t(sg_miss);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            bool any_m = simd_any((lane < 8u) && (sg_sums[lane] != 0u));
            if (lane == 0u) tg_meta[0] = any_m ? 0u : 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t hit_flag = tg_meta[0];
        for (uint32_t idx = tid; idx < n_pairs; idx += 256u) {
            uint32_t eid = uint32_t(tg_eids[idx]);
            step_obs[idx] = ExpertStepSlotObs{eid, expert_wts[idx]};
            if (hit_flag != 0u) {
                expert_ids[idx] = uint32_t(slot_table[eid]);
            }
        }

        if (hit_flag == 0u && trap != nullptr) {
            const uint32_t r_val = my_req ? 1u : 0u;
            const uint32_t r_in  = simd_prefix_exclusive_sum(r_val);
            if (lane == 31u) sg_sums[sg_id] = r_in + r_val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                uint32_t s  = (lane < 8u) ? sg_sums[lane] : 0u;
                uint32_t sp = simd_prefix_exclusive_sum(s);
                if (lane < 8u) sg_sums[lane] = sp;
                if (lane == 7u) trap->required_count = sp + s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (my_req) {
                trap->required_ids[sg_sums[sg_id] + r_in] = tid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t m_val = my_miss ? 1u : 0u;
            const uint32_t m_in  = simd_prefix_exclusive_sum(m_val);
            if (lane == 31u) sg_sums[sg_id] = m_in + m_val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                uint32_t s  = (lane < 8u) ? sg_sums[lane] : 0u;
                uint32_t sp = simd_prefix_exclusive_sum(s);
                if (lane < 8u) sg_sums[lane] = sp;
                if (lane == 7u) trap->missing_count = sp + s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (my_miss) {
                trap->missing_ids[sg_sums[sg_id] + m_in] = tid;
            }
            if (tid == 0u) {
                trap->miss_layer = layer_idx;
                trap->batch_size = B;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint32_t all_hit = tg_meta[0];
    const uint32_t n_sh_cold = (hot_enable != 0u) ? 0u : ((B + 3u) >> 2);
    const uint32_t n_sh_hot  = (hot_enable != 0u) ? ((B + 15u) >> 4) : 0u;

    // Phase 5: Parallel cold / hot group count prefix sums across 256 experts!
    const uint32_t eff_hot_thresh = clamp(hot_thresh, 1u, 5u);
    const bool is_hot = (hot_enable != 0u) && (my_cnt >= eff_hot_thresh);
    const uint32_t my_cold = (!is_hot && my_cnt > 0u) ? ((my_cnt + 3u) >> 2) : 0u;
    const uint32_t my_hot  = is_hot ? ((my_cnt + 15u) >> 4) : 0u;

    uint32_t cold_off = 0u;
    {
        uint32_t p_in = simd_prefix_exclusive_sum(my_cold);
        if (lane == 31u) sg_sums[sg_id] = p_in + my_cold;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint32_t s = (lane < 8u) ? sg_sums[lane] : 0u;
            uint32_t sp = simd_prefix_exclusive_sum(s);
            if (lane < 8u) sg_sums[lane] = sp;
            if (lane == 7u) tg_meta[1] = n_sh_cold + sp + s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cold_off = n_sh_cold + sg_sums[sg_id] + p_in;
    }

    uint32_t hot_off = 0u;
    if (hot_enable != 0u) {
        uint32_t p_in = simd_prefix_exclusive_sum(my_hot);
        if (lane == 31u) sg_sums[sg_id] = p_in + my_hot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint32_t s = (lane < 8u) ? sg_sums[lane] : 0u;
            uint32_t sp = simd_prefix_exclusive_sum(s);
            if (lane < 8u) sg_sums[lane] = sp;
            if (lane == 7u) tg_meta[2] = n_sh_hot + sp + s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        hot_off = n_sh_hot + sg_sums[sg_id] + p_in;
    } else if (tid == 0u) {
        tg_meta[2] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 6: Emit Shared Expert (cold when !hot_enable, hot MMA16 tiles when hot_enable)
    if (hot_enable == 0u) {
        if (tid < n_sh_cold) {
            uint32_t b0 = tid * 4u;
            uint32_t c  = min(4u, B - b0);
            uint32_t ts0 = ((b0 + 0u) << 4) | 8u;
            uint32_t ts1 = (c > 1u) ? (((b0 + 1u) << 4) | 8u) : 0u;
            uint32_t ts2 = (c > 2u) ? (((b0 + 2u) << 4) | 8u) : 0u;
            uint32_t ts3 = (c > 3u) ? (((b0 + 3u) << 4) | 8u) : 0u;
            gate_up_sched[tid] = uint4(c << 16, ts0 | (ts1 << 16), ts2 | (ts3 << 16), 0u);
        }
    } else {
        for (uint32_t b = tid; b < B; b += 256u) {
            hot_ts[n_pairs + b] = (b << 4) | 8u;
        }
        if (tid < n_sh_hot) {
            uint32_t b0 = tid * 16u;
            uint32_t c  = min(16u, B - b0);
            hot_tiles[tid] = uint4(c << 16, n_pairs + b0, 0u, 0u);
        }
    }

    // Phase 7: Emit Routed Experts (each thread tid owns expert tid!)
    const uint32_t mapped_key = (my_cnt > 0u)
        ? (all_hit ? (uint32_t(slot_table[tid]) + 1u) : (tid + 1u))
        : 0u;

    if (my_cold > 0u) {
        uint32_t base = tg_off[tid];
        for (uint32_t g = 0u; g < my_cold; ++g) {
            uint32_t off = g * 4u;
            uint32_t c   = min(4u, my_cnt - off);
            uint32_t ts0 = uint32_t(tg_flat_ts[base + off + 0u]);
            uint32_t ts1 = (c > 1u) ? uint32_t(tg_flat_ts[base + off + 1u]) : 0u;
            uint32_t ts2 = (c > 2u) ? uint32_t(tg_flat_ts[base + off + 2u]) : 0u;
            uint32_t ts3 = (c > 3u) ? uint32_t(tg_flat_ts[base + off + 3u]) : 0u;
            gate_up_sched[cold_off + g] = uint4((c << 16) | mapped_key,
                                                ts0 | (ts1 << 16),
                                                ts2 | (ts3 << 16),
                                                0u);
        }
    }
    if (my_hot > 0u) {
        uint32_t base = tg_off[tid];
        for (uint32_t i = 0u; i < my_cnt; ++i) {
            hot_ts[base + i] = uint32_t(tg_flat_ts[base + i]);
        }
        for (uint32_t t = 0u; t < my_hot; ++t) {
            uint32_t off = t * 16u;
            uint32_t c   = min(16u, my_cnt - off);
            hot_tiles[hot_off + t] = uint4((c << 16) | mapped_key, base + off, 0u, 0u);
        }
    }

    // Phase 8: Zero unused tail slots in parallel + emit GPU indirect dispatch args
    const uint32_t total_cold = tg_meta[1];
    const uint32_t total_hot  = tg_meta[2];
    const uint32_t cold_cap   = (hot_enable != 0u) ? 256u : (9u * B);
    for (uint32_t i = total_cold + tid; i < cold_cap; i += 256u) {
        gate_up_sched[i] = uint4(0u);
    }
    if (hot_enable != 0u) {
        const uint32_t hot_cap = min(1024u, n_sh_hot + min(256u, n_pairs / eff_hot_thresh) + (n_pairs >> 4) + 4u);
        for (uint32_t i = total_hot + tid; i < hot_cap; i += 256u) {
            hot_tiles[i] = uint4(0u);
        }
    }

    if (tid == 0u && indirect_args != nullptr) {
        const uint32_t cy = all_hit ? total_cold : 0u;
        const uint32_t hy = all_hit ? total_hot  : 0u;
        const uint32_t sy = all_hit ? n_sh_hot   : 0u;
        const uint32_t ry = (all_hit && total_hot > n_sh_hot) ? (total_hot - n_sh_hot) : 0u;
        indirect_args[0]  = 128u; indirect_args[1]  = cy; indirect_args[2]  = 1u;
        indirect_args[3]  = 512u; indirect_args[4]  = cy; indirect_args[5]  = 1u;
        indirect_args[6]  = 16u;  indirect_args[7]  = hy; indirect_args[8]  = 1u;
        indirect_args[9]  = 32u;  indirect_args[10] = hy; indirect_args[11] = 1u;
        indirect_args[12] = 16u;  indirect_args[13] = sy; indirect_args[14] = 1u;
        indirect_args[15] = 16u;  indirect_args[16] = ry; indirect_args[17] = 1u;
        indirect_args[18] = 32u;  indirect_args[19] = sy; indirect_args[20] = 1u;
        indirect_args[21] = 32u;  indirect_args[22] = ry; indirect_args[23] = 1u;
    }

    if (!all_hit) {
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) trap->tripped = 1u;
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
    device const uint4*          gate_up_sched [[buffer(5)]], // [9 * B] grouped unique-expert schedule
    device float*                act_out       [[buffer(6)]], // [B, 9, 512]
    constant uint32_t&           sched_base    [[buffer(7)]],
    constant uint32_t&           run_mask      [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 grp = gate_up_sched[sched_base + tg_id.y];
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

    const uint32_t ts0 = grp.y & 0xFFFFu;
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

    const uint32_t ts1 = grp.y >> 16;
    const uint32_t ts2 = grp.z & 0xFFFFu;
    const uint32_t ts3 = grp.z >> 16;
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
        const float4 x0_lo = *(device const float4*)(x0p + xb);
        const float4 x0_hi = *(device const float4*)(x0p + xb + 32u);
        const float  xs0_lo = x0_lo.x + x0_lo.y + x0_lo.z + x0_lo.w;
        const float  xs0_hi = x0_hi.x + x0_hi.y + x0_hi.z + x0_hi.w;
        const float4 x1_lo = *(device const float4*)(x1p + xb);
        const float4 x1_hi = *(device const float4*)(x1p + xb + 32u);
        const float  xs1_lo = x1_lo.x + x1_lo.y + x1_lo.z + x1_lo.w;
        const float  xs1_hi = x1_hi.x + x1_hi.y + x1_hi.z + x1_hi.w;
        const float4 x2_lo = (cnt > 2u) ? *(device const float4*)(x2p + xb)       : float4(0.0f);
        const float4 x2_hi = (cnt > 2u) ? *(device const float4*)(x2p + xb + 32u) : float4(0.0f);
        const float  xs2_lo = x2_lo.x + x2_lo.y + x2_lo.z + x2_lo.w;
        const float  xs2_hi = x2_hi.x + x2_hi.y + x2_hi.z + x2_hi.w;
        const float4 x3_lo = (cnt > 3u) ? *(device const float4*)(x3p + xb)       : float4(0.0f);
        const float4 x3_hi = (cnt > 3u) ? *(device const float4*)(x3p + xb + 32u) : float4(0.0f);
        const float  xs3_lo = x3_lo.x + x3_lo.y + x3_lo.z + x3_lo.w;
        const float  xs3_hi = x3_hi.x + x3_hi.y + x3_hi.z + x3_hi.w;
        float dsl, dml, dsh, dmh;
        float4 ql, qh;

        unpack_q4k_blk(wg0 + bi, lane, pair, dsl, dml, dsh, dmh, ql, qh);
        ga0_0 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x0_lo, x0_hi, xs0_lo, xs0_hi);
        ga0_1 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x1_lo, x1_hi, xs1_lo, xs1_hi);
        if (cnt > 2u) ga0_2 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x2_lo, x2_hi, xs2_lo, xs2_hi);
        if (cnt > 3u) ga0_3 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x3_lo, x3_hi, xs3_lo, xs3_hi);

        unpack_q4k_blk(wg1 + bi, lane, pair, dsl, dml, dsh, dmh, ql, qh);
        ga1_0 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x0_lo, x0_hi, xs0_lo, xs0_hi);
        ga1_1 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x1_lo, x1_hi, xs1_lo, xs1_hi);
        if (cnt > 2u) ga1_2 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x2_lo, x2_hi, xs2_lo, xs2_hi);
        if (cnt > 3u) ga1_3 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x3_lo, x3_hi, xs3_lo, xs3_hi);

        unpack_q4k_blk(wu0 + bi, lane, pair, dsl, dml, dsh, dmh, ql, qh);
        ua0_0 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x0_lo, x0_hi, xs0_lo, xs0_hi);
        ua0_1 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x1_lo, x1_hi, xs1_lo, xs1_hi);
        if (cnt > 2u) ua0_2 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x2_lo, x2_hi, xs2_lo, xs2_hi);
        if (cnt > 3u) ua0_3 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x3_lo, x3_hi, xs3_lo, xs3_hi);

        unpack_q4k_blk(wu1 + bi, lane, pair, dsl, dml, dsh, dmh, ql, qh);
        ua1_0 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x0_lo, x0_hi, xs0_lo, xs0_hi);
        ua1_1 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x1_lo, x1_hi, xs1_lo, xs1_hi);
        if (cnt > 2u) ua1_2 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x2_lo, x2_hi, xs2_lo, xs2_hi);
        if (cnt > 3u) ua1_3 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x3_lo, x3_hi, xs3_lo, xs3_hi);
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
    device const uint4*          gate_up_sched [[buffer(5)]],
    device float*                act_out       [[buffer(6)]],
    constant uint32_t&           sched_base    [[buffer(7)]],
    constant uint32_t&           run_mask      [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 grp = gate_up_sched[sched_base + tg_id.y];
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

    const uint32_t ts0 = grp.y & 0xFFFFu;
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

    const uint32_t ts1 = grp.y >> 16;
    const uint32_t ts2 = grp.z & 0xFFFFu;
    const uint32_t ts3 = grp.z >> 16;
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
        const float4 x0_lo = *(device const float4*)(x0p + xb);
        const float4 x0_hi = *(device const float4*)(x0p + xb + 32u);
        const float  xs0_lo = x0_lo.x + x0_lo.y + x0_lo.z + x0_lo.w;
        const float  xs0_hi = x0_hi.x + x0_hi.y + x0_hi.z + x0_hi.w;
        const float4 x1_lo = *(device const float4*)(x1p + xb);
        const float4 x1_hi = *(device const float4*)(x1p + xb + 32u);
        const float  xs1_lo = x1_lo.x + x1_lo.y + x1_lo.z + x1_lo.w;
        const float  xs1_hi = x1_hi.x + x1_hi.y + x1_hi.z + x1_hi.w;
        const float4 x2_lo = (cnt > 2u) ? *(device const float4*)(x2p + xb)       : float4(0.0f);
        const float4 x2_hi = (cnt > 2u) ? *(device const float4*)(x2p + xb + 32u) : float4(0.0f);
        const float  xs2_lo = x2_lo.x + x2_lo.y + x2_lo.z + x2_lo.w;
        const float  xs2_hi = x2_hi.x + x2_hi.y + x2_hi.z + x2_hi.w;
        const float4 x3_lo = (cnt > 3u) ? *(device const float4*)(x3p + xb)       : float4(0.0f);
        const float4 x3_hi = (cnt > 3u) ? *(device const float4*)(x3p + xb + 32u) : float4(0.0f);
        const float  xs3_lo = x3_lo.x + x3_lo.y + x3_lo.z + x3_lo.w;
        const float  xs3_hi = x3_hi.x + x3_hi.y + x3_hi.z + x3_hi.w;
        float dsl, dml, dsh, dmh;
        float4 ql, qh;

        unpack_q5k_blk(wg0 + bi, lane, pair, l4, dsl, dml, dsh, dmh, ql, qh);
        ga0_0 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x0_lo, x0_hi, xs0_lo, xs0_hi);
        ga0_1 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x1_lo, x1_hi, xs1_lo, xs1_hi);
        if (cnt > 2u) ga0_2 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x2_lo, x2_hi, xs2_lo, xs2_hi);
        if (cnt > 3u) ga0_3 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x3_lo, x3_hi, xs3_lo, xs3_hi);

        unpack_q5k_blk(wg1 + bi, lane, pair, l4, dsl, dml, dsh, dmh, ql, qh);
        ga1_0 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x0_lo, x0_hi, xs0_lo, xs0_hi);
        ga1_1 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x1_lo, x1_hi, xs1_lo, xs1_hi);
        if (cnt > 2u) ga1_2 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x2_lo, x2_hi, xs2_lo, xs2_hi);
        if (cnt > 3u) ga1_3 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x3_lo, x3_hi, xs3_lo, xs3_hi);

        unpack_q5k_blk(wu0 + bi, lane, pair, l4, dsl, dml, dsh, dmh, ql, qh);
        ua0_0 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x0_lo, x0_hi, xs0_lo, xs0_hi);
        ua0_1 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x1_lo, x1_hi, xs1_lo, xs1_hi);
        if (cnt > 2u) ua0_2 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x2_lo, x2_hi, xs2_lo, xs2_hi);
        if (cnt > 3u) ua0_3 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x3_lo, x3_hi, xs3_lo, xs3_hi);

        unpack_q5k_blk(wu1 + bi, lane, pair, l4, dsl, dml, dsh, dmh, ql, qh);
        ua1_0 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x0_lo, x0_hi, xs0_lo, xs0_hi);
        ua1_1 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x1_lo, x1_hi, xs1_lo, xs1_hi);
        if (cnt > 2u) ua1_2 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x2_lo, x2_hi, xs2_lo, xs2_hi);
        if (cnt > 3u) ua1_3 += eval_q4k_regs(dsl, dml, dsh, dmh, ql, qh, x3_lo, x3_hi, xs3_lo, xs3_hi);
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
    device const uint4*          gate_up_sched [[buffer(5)]],
    device float*                act_out       [[buffer(6)]],
    constant uint32_t&           sched_base    [[buffer(7)]],
    constant uint32_t&           run_mask      [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 grp = gate_up_sched[sched_base + tg_id.y];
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

    const uint32_t ts0 = grp.y & 0xFFFFu;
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

    const uint32_t ts1 = grp.y >> 16;
    const uint32_t ts2 = grp.z & 0xFFFFu;
    const uint32_t ts3 = grp.z >> 16;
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
    device const uint4*          gate_up_sched [[buffer(5)]],
    device float*                act_out       [[buffer(6)]],
    constant uint32_t&           sched_base    [[buffer(7)]],
    constant uint32_t&           run_mask      [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 grp = gate_up_sched[sched_base + tg_id.y];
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

    const uint32_t ts0 = grp.y & 0xFFFFu;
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

    const uint32_t ts1 = grp.y >> 16;
    const uint32_t ts2 = grp.z & 0xFFFFu;
    const uint32_t ts3 = grp.z >> 16;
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
    device const uint4*          gate_up_sched [[buffer(3)]], // [9 * B]
    device float*                down_out      [[buffer(4)]], // [B, 9, 2048]
    constant uint32_t&           sched_base    [[buffer(5)]],
    constant uint32_t&           run_mask      [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 grp = gate_up_sched[sched_base + tg_id.y];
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

    const uint32_t ts0 = grp.y & 0xFFFFu;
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

    const uint32_t ts1 = grp.y >> 16;
    const uint32_t ts2 = grp.z & 0xFFFFu;
    const uint32_t ts3 = grp.z >> 16;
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
        const float x0_0 = x0p[xb + 0u],   x0_1 = x0p[xb + 32u],  x0_2 = x0p[xb + 64u],  x0_3 = x0p[xb + 96u];
        const float x0_4 = x0p[xb + 128u], x0_5 = x0p[xb + 160u], x0_6 = x0p[xb + 192u], x0_7 = x0p[xb + 224u];
        const float x1_0 = x1p[xb + 0u],   x1_1 = x1p[xb + 32u],  x1_2 = x1p[xb + 64u],  x1_3 = x1p[xb + 96u];
        const float x1_4 = x1p[xb + 128u], x1_5 = x1p[xb + 160u], x1_6 = x1p[xb + 192u], x1_7 = x1p[xb + 224u];
        float dv, w0, w1, w2, w3, w4, w5, w6, w7;

        unpack_q6k_blk(d0 + bi, lane, is, dv, w0, w1, w2, w3, w4, w5, w6, w7);
        a0_0 += eval_q6k_regs(dv, w0, w1, w2, w3, w4, w5, w6, w7, x0_0, x0_1, x0_2, x0_3, x0_4, x0_5, x0_6, x0_7);
        a0_1 += eval_q6k_regs(dv, w0, w1, w2, w3, w4, w5, w6, w7, x1_0, x1_1, x1_2, x1_3, x1_4, x1_5, x1_6, x1_7);
        if (cnt > 2u) a0_2 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x2p + xb);
        if (cnt > 3u) a0_3 += eval_q6k_unpacked(dv, w0, w1, w2, w3, w4, w5, w6, w7, x3p + xb);

        unpack_q6k_blk(d1 + bi, lane, is, dv, w0, w1, w2, w3, w4, w5, w6, w7);
        a1_0 += eval_q6k_regs(dv, w0, w1, w2, w3, w4, w5, w6, w7, x0_0, x0_1, x0_2, x0_3, x0_4, x0_5, x0_6, x0_7);
        a1_1 += eval_q6k_regs(dv, w0, w1, w2, w3, w4, w5, w6, w7, x1_0, x1_1, x1_2, x1_3, x1_4, x1_5, x1_6, x1_7);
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
    device const uint4*          gate_up_sched [[buffer(3)]],
    device float*                down_out      [[buffer(4)]],
    constant uint32_t&           sched_base    [[buffer(5)]],
    constant uint32_t&           run_mask      [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 grp = gate_up_sched[sched_base + tg_id.y];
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

    const uint32_t ts0 = grp.y & 0xFFFFu;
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

    const uint32_t ts1 = grp.y >> 16;
    const uint32_t ts2 = grp.z & 0xFFFFu;
    const uint32_t ts3 = grp.z >> 16;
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
    device const uint4*          gate_up_sched [[buffer(3)]],
    device float*                down_out      [[buffer(4)]],
    constant uint32_t&           sched_base    [[buffer(5)]],
    constant uint32_t&           run_mask      [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 grp = gate_up_sched[sched_base + tg_id.y];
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

    const uint32_t ts0 = grp.y & 0xFFFFu;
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

    const uint32_t ts1 = grp.y >> 16;
    const uint32_t ts2 = grp.z & 0xFFFFu;
    const uint32_t ts3 = grp.z >> 16;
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
    device const uint4*          gate_up_sched [[buffer(3)]],
    device float*                down_out      [[buffer(4)]],
    constant uint32_t&           sched_base    [[buffer(5)]],
    constant uint32_t&           run_mask      [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 grp = gate_up_sched[sched_base + tg_id.y];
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

    const uint32_t ts0 = grp.y & 0xFFFFu;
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

    const uint32_t ts1 = grp.y >> 16;
    const uint32_t ts2 = grp.z & 0xFFFFu;
    const uint32_t ts3 = grp.z >> 16;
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

// 10G-4. Hot-Tile Indirect MMA16 MoE Kernels (cnt >= 5 routed experts & Shared Expert!)
//        Gate+Up: 32 rows x 16 tokens, NK=32, WS=36, XS=20 (11.7 KB smem), Grid=(16, hot_y, 1), TG=(128, 1, 1)
//        Down:    64 rows x 16 tokens, NK=32, WS=36, XS=20 (11.7 KB smem), Grid=(32, hot_y, 1), TG=(128, 1, 1)
template<typename T, bool RoundX>
kernel void q4e_moe_gate_up_q4k_mma16(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          x          [[buffer(0)]],
    device const block_q4_K_raw* gate_exps  [[buffer(1)]],
    device const block_q4_K_raw* up_exps    [[buffer(2)]],
    device const block_q4_K_raw* gate_sh    [[buffer(3)]],
    device const block_q4_K_raw* up_sh      [[buffer(4)]],
    device const uint4*          hot_tiles  [[buffer(5)]],
    device const uint32_t*       hot_ts     [[buffer(6)]],
    device float*                act_out    [[buffer(7)]],
    constant uint32_t&           sched_base [[buffer(8)]],
    constant uint32_t&           run_mask   [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 tile = hot_tiles[sched_base + tg_id.y];
    const uint32_t b_cnt = tile.x >> 16;
    if (b_cnt == 0u) return;
    const uint32_t eid_key = tile.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 20u;
    threadgroup Q4eTileStorage<T, 64 * WS, 32 * XS> tile_storage;
    threadgroup T* g_smem = tile_storage.input.weights;
    threadgroup T* u_smem = g_smem + 32 * WS;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* g_out = tile_storage.output;
    threadgroup float* u_out = g_out + 32 * WS;
    threadgroup uint32_t t_ids[16];
    threadgroup uint32_t s_ids[16];

    if (tid < 16u) {
        uint32_t ts = (tid < b_cnt) ? hot_ts[tile.y + tid] : 0u;
        uint32_t b  = ts >> 4;
        t_ids[tid] = b;
        s_ids[tid] = b * 9u + (ts & 0xFu);
    }

    const uint32_t row_base = tg_id.x * 32u;
    simdgroup_float8x8 acc_g[2], acc_u[2];
    acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row = tid >> 2;
    const uint32_t u_col = (tid & 3u) << 3;
    const uint32_t lb    = tid >> 3;
    const uint32_t lk    = (tid & 7u) << 2;
    device const block_q4_K_raw* g_row = ((eid_key > 0u) ? (gate_exps + uint64_t(eid_key - 1u) * 512u * 8u) : gate_sh) + uint64_t(row_base + u_row) * 8u;
    device const block_q4_K_raw* u_row_ptr = ((eid_key > 0u) ? (up_exps + uint64_t(eid_key - 1u) * 512u * 8u) : up_sh) + uint64_t(row_base + u_row) * 8u;

    if (lb >= b_cnt) {
        x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
        x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
        x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
        x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float* x_lb = (lb < b_cnt) ? (x + uint64_t(t_ids[lb]) * 2048u + lk) : nullptr;

    for (uint32_t bi = 0u; bi < 8u; ++bi) {
        device const block_q4_K_raw* bg = g_row + bi;
        device const block_q4_K_raw* bu = u_row_ptr + bi;
        const float gd = float(bg->d), gdm = float(bg->dmin);
        const float ud = float(bu->d), udm = float(bu->dmin);

        #pragma unroll
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t k0   = (bi << 8) + (sub << 5);
            const uint32_t pair = sub >> 1;
            const uint32_t sh   = (sub & 1u) * 4u;

            float gsc, gm, usc, um;
            get_scale_min_k4(sub, bg->scales, gsc, gm);
            get_scale_min_k4(sub, bu->scales, usc, um);
            const float gds = gd * gsc, gdmv = -(gdm * gm);
            const float uds = ud * usc, udmv = -(udm * um);
            const uint32_t qg0 = (*(device const uint32_t*)(bg->qs + pair * 32u + u_col)      >> sh) & 0x0F0F0F0Fu;
            const uint32_t qg1 = (*(device const uint32_t*)(bg->qs + pair * 32u + u_col + 4u) >> sh) & 0x0F0F0F0Fu;
            const uint32_t qu0 = (*(device const uint32_t*)(bu->qs + pair * 32u + u_col)      >> sh) & 0x0F0F0F0Fu;
            const uint32_t qu1 = (*(device const uint32_t*)(bu->qs + pair * 32u + u_col + 4u) >> sh) & 0x0F0F0F0Fu;

            *(threadgroup vec<T,4>*)(&g_smem[u_row * WS + u_col + 0u]) = vec<T,4>(fma(float4(float(qg0 & 0xFu), float((qg0 >> 8) & 0xFu), float((qg0 >> 16) & 0xFu), float((qg0 >> 24) & 0xFu)), gds, gdmv));
            *(threadgroup vec<T,4>*)(&g_smem[u_row * WS + u_col + 4u]) = vec<T,4>(fma(float4(float(qg1 & 0xFu), float((qg1 >> 8) & 0xFu), float((qg1 >> 16) & 0xFu), float((qg1 >> 24) & 0xFu)), gds, gdmv));
            *(threadgroup vec<T,4>*)(&u_smem[u_row * WS + u_col + 0u]) = vec<T,4>(fma(float4(float(qu0 & 0xFu), float((qu0 >> 8) & 0xFu), float((qu0 >> 16) & 0xFu), float((qu0 >> 24) & 0xFu)), uds, udmv));
            *(threadgroup vec<T,4>*)(&u_smem[u_row * WS + u_col + 4u]) = vec<T,4>(fma(float4(float(qu1 & 0xFu), float((qu1 >> 8) & 0xFu), float((qu1 >> 16) & 0xFu), float((qu1 >> 24) & 0xFu)), uds, udmv));

            if (lb < b_cnt) {
                const float4 xv = *(device const float4*)(x_lb + k0);
                x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(xv.x);
                x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(xv.y);
                x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(xv.z);
                x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(xv.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t rr = sg_id * 8u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<T, 8, 8> x0, gf, uf;
                simdgroup_load(x0, &x_smem[ks * XS + 0u], XS);
                simdgroup_load(gf, &g_smem[rr * WS + ks], WS);
                simdgroup_load(uf, &u_smem[rr * WS + ks], WS);
                simdgroup_multiply_accumulate(acc_g[0], gf, x0, acc_g[0]);
                simdgroup_multiply_accumulate(acc_u[0], uf, x0, acc_u[0]);
                if (b_cnt > 8u) {
                    simdgroup_matrix<T, 8, 8> x1;
                    simdgroup_load(x1, &x_smem[ks * XS + 8u], XS);
                    simdgroup_multiply_accumulate(acc_g[1], gf, x1, acc_g[1]);
                    simdgroup_multiply_accumulate(acc_u[1], uf, x1, acc_u[1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint32_t rr = sg_id * 8u;
    simdgroup_store(acc_g[0], &g_out[rr * WS + 0u], WS);
    simdgroup_store(acc_u[0], &u_out[rr * WS + 0u], WS);
    if (b_cnt > 8u) {
        simdgroup_store(acc_g[1], &g_out[rr * WS + 8u], WS);
        simdgroup_store(acc_u[1], &u_out[rr * WS + 8u], WS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < 512u; idx += 128u) {
        const uint32_t lb = idx & 15u;
        const uint32_t lr = idx >> 4;
        if (lb < b_cnt) {
            const float gv = g_out[lr * WS + lb];
            const float uv = u_out[lr * WS + lb];
            act_out[uint64_t(s_ids[lb]) * 512u + row_base + lr] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}
Q4E_PRECISIONS(q4e_moe_gate_up_q4k_mma16, device const ExpertTrapState*, device const float*, device const block_q4_K_raw*, device const block_q4_K_raw*, device const block_q4_K_raw*, device const block_q4_K_raw*, device const uint4*, device const uint32_t*, device float*, constant uint32_t&, constant uint32_t&, uint2, uint, uint)

template<typename T, bool RoundX>
kernel void q4e_moe_gate_up_q5k_mma16(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          x          [[buffer(0)]],
    device const block_q5_K_raw* gate_exps  [[buffer(1)]],
    device const block_q5_K_raw* up_exps    [[buffer(2)]],
    device const block_q5_K_raw* gate_sh    [[buffer(3)]],
    device const block_q5_K_raw* up_sh      [[buffer(4)]],
    device const uint4*          hot_tiles  [[buffer(5)]],
    device const uint32_t*       hot_ts     [[buffer(6)]],
    device float*                act_out    [[buffer(7)]],
    constant uint32_t&           sched_base [[buffer(8)]],
    constant uint32_t&           run_mask   [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 tile = hot_tiles[sched_base + tg_id.y];
    const uint32_t b_cnt = tile.x >> 16;
    if (b_cnt == 0u) return;
    const uint32_t eid_key = tile.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 20u;
    threadgroup Q4eTileStorage<T, 64 * WS, 32 * XS> tile_storage;
    threadgroup T* g_smem = tile_storage.input.weights;
    threadgroup T* u_smem = g_smem + 32 * WS;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* g_out = tile_storage.output;
    threadgroup float* u_out = g_out + 32 * WS;
    threadgroup uint32_t t_ids[16];
    threadgroup uint32_t s_ids[16];

    if (tid < 16u) {
        uint32_t ts = (tid < b_cnt) ? hot_ts[tile.y + tid] : 0u;
        uint32_t b  = ts >> 4;
        t_ids[tid] = b;
        s_ids[tid] = b * 9u + (ts & 0xFu);
    }

    const uint32_t row_base = tg_id.x * 32u;
    simdgroup_float8x8 acc_g[2], acc_u[2];
    acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row = tid >> 2;
    const uint32_t u_col = (tid & 3u) << 3;
    device const block_q5_K_raw* g_row = ((eid_key > 0u) ? (gate_exps + uint64_t(eid_key - 1u) * 512u * 8u) : gate_sh) + uint64_t(row_base + u_row) * 8u;
    device const block_q5_K_raw* u_row_ptr = ((eid_key > 0u) ? (up_exps + uint64_t(eid_key - 1u) * 512u * 8u) : up_sh) + uint64_t(row_base + u_row) * 8u;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t bi = 0u; bi < 8u; ++bi) {
        device const block_q5_K_raw* bg = g_row + bi;
        device const block_q5_K_raw* bu = u_row_ptr + bi;
        const float gd = float(bg->d), gdm = float(bg->dmin);
        const float ud = float(bu->d), udm = float(bu->dmin);
        const uint32_t hg0 = *(device const uint32_t*)(bg->qh + u_col);
        const uint32_t hg1 = *(device const uint32_t*)(bg->qh + u_col + 4u);
        const uint32_t hu0 = *(device const uint32_t*)(bu->qh + u_col);
        const uint32_t hu1 = *(device const uint32_t*)(bu->qh + u_col + 4u);

        #pragma unroll
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t k0   = (bi << 8) + (sub << 5);
            const uint32_t pair = sub >> 1;
            const uint32_t sh   = (sub & 1u) * 4u;

            float gsc, gm, usc, um;
            get_scale_min_k4(sub, bg->scales, gsc, gm);
            get_scale_min_k4(sub, bu->scales, usc, um);
            const uint32_t qg0 = ((*(device const uint32_t*)(bg->qs + pair * 32u + u_col)      >> sh) & 0x0F0F0F0Fu) | (((hg0 >> sub) & 0x01010101u) << 4);
            const uint32_t qg1 = ((*(device const uint32_t*)(bg->qs + pair * 32u + u_col + 4u) >> sh) & 0x0F0F0F0Fu) | (((hg1 >> sub) & 0x01010101u) << 4);
            const uint32_t qu0 = ((*(device const uint32_t*)(bu->qs + pair * 32u + u_col)      >> sh) & 0x0F0F0F0Fu) | (((hu0 >> sub) & 0x01010101u) << 4);
            const uint32_t qu1 = ((*(device const uint32_t*)(bu->qs + pair * 32u + u_col + 4u) >> sh) & 0x0F0F0F0Fu) | (((hu1 >> sub) & 0x01010101u) << 4);

            *(threadgroup vec<T,4>*)(&g_smem[u_row * WS + u_col + 0u]) = vec<T,4>(fma(float4(float(qg0 & 0x1Fu), float((qg0 >> 8) & 0x1Fu), float((qg0 >> 16) & 0x1Fu), float((qg0 >> 24) & 0x1Fu)), gd * gsc, -(gdm * gm)));
            *(threadgroup vec<T,4>*)(&g_smem[u_row * WS + u_col + 4u]) = vec<T,4>(fma(float4(float(qg1 & 0x1Fu), float((qg1 >> 8) & 0x1Fu), float((qg1 >> 16) & 0x1Fu), float((qg1 >> 24) & 0x1Fu)), gd * gsc, -(gdm * gm)));
            *(threadgroup vec<T,4>*)(&u_smem[u_row * WS + u_col + 0u]) = vec<T,4>(fma(float4(float(qu0 & 0x1Fu), float((qu0 >> 8) & 0x1Fu), float((qu0 >> 16) & 0x1Fu), float((qu0 >> 24) & 0x1Fu)), ud * usc, -(udm * um)));
            *(threadgroup vec<T,4>*)(&u_smem[u_row * WS + u_col + 4u]) = vec<T,4>(fma(float4(float(qu1 & 0x1Fu), float((qu1 >> 8) & 0x1Fu), float((qu1 >> 16) & 0x1Fu), float((qu1 >> 24) & 0x1Fu)), ud * usc, -(udm * um)));

            {
                const uint32_t lb = tid >> 3;
                const uint32_t lk = (tid & 7u) << 2;
                if (lb < b_cnt) {
                    const float4 xv = *(device const float4*)(x + uint64_t(t_ids[lb]) * 2048u + k0 + lk);
                    x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(xv.x);
                    x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(xv.y);
                    x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(xv.z);
                    x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(xv.w);
                } else {
                    x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                    x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                    x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                    x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t rr = sg_id * 8u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<T, 8, 8> x0, gf, uf;
                simdgroup_load(x0, &x_smem[ks * XS + 0u], XS);
                simdgroup_load(gf, &g_smem[rr * WS + ks], WS);
                simdgroup_load(uf, &u_smem[rr * WS + ks], WS);
                simdgroup_multiply_accumulate(acc_g[0], gf, x0, acc_g[0]);
                simdgroup_multiply_accumulate(acc_u[0], uf, x0, acc_u[0]);
                if (b_cnt > 8u) {
                    simdgroup_matrix<T, 8, 8> x1;
                    simdgroup_load(x1, &x_smem[ks * XS + 8u], XS);
                    simdgroup_multiply_accumulate(acc_g[1], gf, x1, acc_g[1]);
                    simdgroup_multiply_accumulate(acc_u[1], uf, x1, acc_u[1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint32_t rr = sg_id * 8u;
    simdgroup_store(acc_g[0], &g_out[rr * WS + 0u], WS);
    simdgroup_store(acc_u[0], &u_out[rr * WS + 0u], WS);
    if (b_cnt > 8u) {
        simdgroup_store(acc_g[1], &g_out[rr * WS + 8u], WS);
        simdgroup_store(acc_u[1], &u_out[rr * WS + 8u], WS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < 512u; idx += 128u) {
        const uint32_t lb = idx & 15u;
        const uint32_t lr = idx >> 4;
        if (lb < b_cnt) {
            const float gv = g_out[lr * WS + lb];
            const float uv = u_out[lr * WS + lb];
            act_out[uint64_t(s_ids[lb]) * 512u + row_base + lr] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}
Q4E_PRECISIONS(q4e_moe_gate_up_q5k_mma16, device const ExpertTrapState*, device const float*, device const block_q5_K_raw*, device const block_q5_K_raw*, device const block_q5_K_raw*, device const block_q5_K_raw*, device const uint4*, device const uint32_t*, device float*, constant uint32_t&, constant uint32_t&, uint2, uint, uint)

template<typename T, bool RoundX>
kernel void q4e_moe_gate_up_q6k_mma16(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          x          [[buffer(0)]],
    device const block_q6_K_raw* gate_exps  [[buffer(1)]],
    device const block_q6_K_raw* up_exps    [[buffer(2)]],
    device const block_q6_K_raw* gate_sh    [[buffer(3)]],
    device const block_q6_K_raw* up_sh      [[buffer(4)]],
    device const uint4*          hot_tiles  [[buffer(5)]],
    device const uint32_t*       hot_ts     [[buffer(6)]],
    device float*                act_out    [[buffer(7)]],
    constant uint32_t&           sched_base [[buffer(8)]],
    constant uint32_t&           run_mask   [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 tile = hot_tiles[sched_base + tg_id.y];
    const uint32_t b_cnt = tile.x >> 16;
    if (b_cnt == 0u) return;
    const uint32_t eid_key = tile.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 20u;
    threadgroup Q4eTileStorage<T, 64 * WS, 32 * XS> tile_storage;
    threadgroup T* g_smem = tile_storage.input.weights;
    threadgroup T* u_smem = g_smem + 32 * WS;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* g_out = tile_storage.output;
    threadgroup float* u_out = g_out + 32 * WS;
    threadgroup uint32_t t_ids[16];
    threadgroup uint32_t s_ids[16];

    if (tid < 16u) {
        uint32_t ts = (tid < b_cnt) ? hot_ts[tile.y + tid] : 0u;
        uint32_t b  = ts >> 4;
        t_ids[tid] = b;
        s_ids[tid] = b * 9u + (ts & 0xFu);
    }

    const uint32_t row_base = tg_id.x * 32u;
    simdgroup_float8x8 acc_g[2], acc_u[2];
    acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row = tid >> 2;
    const uint32_t u_col = (tid & 3u) << 3;
    device const block_q6_K_raw* g_row = ((eid_key > 0u) ? (gate_exps + uint64_t(eid_key - 1u) * 512u * 8u) : gate_sh) + uint64_t(row_base + u_row) * 8u;
    device const block_q6_K_raw* u_row_ptr = ((eid_key > 0u) ? (up_exps + uint64_t(eid_key - 1u) * 512u * 8u) : up_sh) + uint64_t(row_base + u_row) * 8u;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t k0 = 0u; k0 < 2048u; k0 += 32u) {
        const uint32_t bi     = k0 >> 8;
        const uint32_t in_blk = k0 & 255u;
        const uint32_t idx128 = in_blk >> 7;
        const uint32_t q_grp  = (in_blk & 127u) >> 5;
        const uint32_t ql_off = idx128 * 64u + (q_grp & 1u) * 32u + u_col;
        const uint32_t qh_off = idx128 * 32u + u_col;
        const uint32_t ql_sh  = (q_grp >= 2u) ? 4u : 0u;
        const uint32_t qh_sh  = q_grp * 2u;
        const uint32_t sc_idx = idx128 * 8u + q_grp * 2u + (u_col >> 4);

        {
            device const block_q6_K_raw* bg = g_row + bi;
            const float gs = float(bg->d) * float(bg->scales[sc_idx]);
            const uchar4 ql0 = uchar4(*(device const packed_uchar4*)(bg->ql + ql_off));
            const uchar4 ql1 = uchar4(*(device const packed_uchar4*)(bg->ql + ql_off + 4u));
            const uchar4 qh0 = uchar4(*(device const packed_uchar4*)(bg->qh + qh_off));
            const uchar4 qh1 = uchar4(*(device const packed_uchar4*)(bg->qh + qh_off + 4u));
            *(threadgroup vec<T,4>*)(&g_smem[u_row * WS + u_col + 0u]) = vec<T,4>(float4(
                float(int(((ql0.x >> ql_sh) & 0xFu) | (((qh0.x >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql0.y >> ql_sh) & 0xFu) | (((qh0.y >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql0.z >> ql_sh) & 0xFu) | (((qh0.z >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql0.w >> ql_sh) & 0xFu) | (((qh0.w >> qh_sh) & 0x3u) << 4)) - 32)) * gs);
            *(threadgroup vec<T,4>*)(&g_smem[u_row * WS + u_col + 4u]) = vec<T,4>(float4(
                float(int(((ql1.x >> ql_sh) & 0xFu) | (((qh1.x >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql1.y >> ql_sh) & 0xFu) | (((qh1.y >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql1.z >> ql_sh) & 0xFu) | (((qh1.z >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql1.w >> ql_sh) & 0xFu) | (((qh1.w >> qh_sh) & 0x3u) << 4)) - 32)) * gs);
        }
        {
            device const block_q6_K_raw* bu = u_row_ptr + bi;
            const float us = float(bu->d) * float(bu->scales[sc_idx]);
            const uchar4 ql0 = uchar4(*(device const packed_uchar4*)(bu->ql + ql_off));
            const uchar4 ql1 = uchar4(*(device const packed_uchar4*)(bu->ql + ql_off + 4u));
            const uchar4 qh0 = uchar4(*(device const packed_uchar4*)(bu->qh + qh_off));
            const uchar4 qh1 = uchar4(*(device const packed_uchar4*)(bu->qh + qh_off + 4u));
            *(threadgroup vec<T,4>*)(&u_smem[u_row * WS + u_col + 0u]) = vec<T,4>(float4(
                float(int(((ql0.x >> ql_sh) & 0xFu) | (((qh0.x >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql0.y >> ql_sh) & 0xFu) | (((qh0.y >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql0.z >> ql_sh) & 0xFu) | (((qh0.z >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql0.w >> ql_sh) & 0xFu) | (((qh0.w >> qh_sh) & 0x3u) << 4)) - 32)) * us);
            *(threadgroup vec<T,4>*)(&u_smem[u_row * WS + u_col + 4u]) = vec<T,4>(float4(
                float(int(((ql1.x >> ql_sh) & 0xFu) | (((qh1.x >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql1.y >> ql_sh) & 0xFu) | (((qh1.y >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql1.z >> ql_sh) & 0xFu) | (((qh1.z >> qh_sh) & 0x3u) << 4)) - 32),
                float(int(((ql1.w >> ql_sh) & 0xFu) | (((qh1.w >> qh_sh) & 0x3u) << 4)) - 32)) * us);
        }
        {
            const uint32_t lb = tid >> 3;
            const uint32_t lk = (tid & 7u) << 2;
            if (lb < b_cnt) {
                const float4 xv = *(device const float4*)(x + uint64_t(t_ids[lb]) * 2048u + k0 + lk);
                x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(xv.x);
                x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(xv.y);
                x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(xv.z);
                x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(xv.w);
            } else {
                x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t rr = sg_id * 8u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<T, 8, 8> x0, gf, uf;
            simdgroup_load(x0, &x_smem[ks * XS + 0u], XS);
            simdgroup_load(gf, &g_smem[rr * WS + ks], WS);
            simdgroup_load(uf, &u_smem[rr * WS + ks], WS);
            simdgroup_multiply_accumulate(acc_g[0], gf, x0, acc_g[0]);
            simdgroup_multiply_accumulate(acc_u[0], uf, x0, acc_u[0]);
            if (b_cnt > 8u) {
                simdgroup_matrix<T, 8, 8> x1;
                simdgroup_load(x1, &x_smem[ks * XS + 8u], XS);
                simdgroup_multiply_accumulate(acc_g[1], gf, x1, acc_g[1]);
                simdgroup_multiply_accumulate(acc_u[1], uf, x1, acc_u[1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t rr = sg_id * 8u;
    simdgroup_store(acc_g[0], &g_out[rr * WS + 0u], WS);
    simdgroup_store(acc_u[0], &u_out[rr * WS + 0u], WS);
    if (b_cnt > 8u) {
        simdgroup_store(acc_g[1], &g_out[rr * WS + 8u], WS);
        simdgroup_store(acc_u[1], &u_out[rr * WS + 8u], WS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < 512u; idx += 128u) {
        const uint32_t lb = idx & 15u;
        const uint32_t lr = idx >> 4;
        if (lb < b_cnt) {
            const float gv = g_out[lr * WS + lb];
            const float uv = u_out[lr * WS + lb];
            act_out[uint64_t(s_ids[lb]) * 512u + row_base + lr] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}
Q4E_PRECISIONS(q4e_moe_gate_up_q6k_mma16, device const ExpertTrapState*, device const float*, device const block_q6_K_raw*, device const block_q6_K_raw*, device const block_q6_K_raw*, device const block_q6_K_raw*, device const uint4*, device const uint32_t*, device float*, constant uint32_t&, constant uint32_t&, uint2, uint, uint)

template<typename T, bool RoundX>
kernel void q4e_moe_gate_up_q8_0_mma16(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          x          [[buffer(0)]],
    device const block_q8_0_raw* gate_exps  [[buffer(1)]],
    device const block_q8_0_raw* up_exps    [[buffer(2)]],
    device const block_q8_0_raw* gate_sh    [[buffer(3)]],
    device const block_q8_0_raw* up_sh      [[buffer(4)]],
    device const uint4*          hot_tiles  [[buffer(5)]],
    device const uint32_t*       hot_ts     [[buffer(6)]],
    device float*                act_out    [[buffer(7)]],
    constant uint32_t&           sched_base [[buffer(8)]],
    constant uint32_t&           run_mask   [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 tile = hot_tiles[sched_base + tg_id.y];
    const uint32_t b_cnt = tile.x >> 16;
    if (b_cnt == 0u) return;
    const uint32_t eid_key = tile.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 20u;
    threadgroup Q4eTileStorage<T, 64 * WS, 32 * XS> tile_storage;
    threadgroup T* g_smem = tile_storage.input.weights;
    threadgroup T* u_smem = g_smem + 32 * WS;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* g_out = tile_storage.output;
    threadgroup float* u_out = g_out + 32 * WS;
    threadgroup uint32_t t_ids[16];
    threadgroup uint32_t s_ids[16];

    if (tid < 16u) {
        uint32_t ts = (tid < b_cnt) ? hot_ts[tile.y + tid] : 0u;
        uint32_t b  = ts >> 4;
        t_ids[tid] = b;
        s_ids[tid] = b * 9u + (ts & 0xFu);
    }

    const uint32_t row_base = tg_id.x * 32u;
    simdgroup_float8x8 acc_g[2], acc_u[2];
    acc_g[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row = tid >> 2;
    const uint32_t u_col = (tid & 3u) << 3;
    device const block_q8_0_raw* g_row = ((eid_key > 0u) ? (gate_exps + uint64_t(eid_key - 1u) * 512u * 64u) : gate_sh) + uint64_t(row_base + u_row) * 64u;
    device const block_q8_0_raw* u_row_ptr = ((eid_key > 0u) ? (up_exps + uint64_t(eid_key - 1u) * 512u * 64u) : up_sh) + uint64_t(row_base + u_row) * 64u;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t g = 0u; g < 64u; ++g) {
        const uint32_t k0 = g << 5;
        device const block_q8_0_raw* bg = g_row + g;
        device const block_q8_0_raw* bu = u_row_ptr + g;
        const float gd = float(bg->d), ud = float(bu->d);
        *(threadgroup vec<T,4>*)(&g_smem[u_row * WS + u_col + 0u]) = vec<T,4>(float4(char4(*(device const packed_char4*)(bg->qs + u_col))) * gd);
        *(threadgroup vec<T,4>*)(&g_smem[u_row * WS + u_col + 4u]) = vec<T,4>(float4(char4(*(device const packed_char4*)(bg->qs + u_col + 4u))) * gd);
        *(threadgroup vec<T,4>*)(&u_smem[u_row * WS + u_col + 0u]) = vec<T,4>(float4(char4(*(device const packed_char4*)(bu->qs + u_col))) * ud);
        *(threadgroup vec<T,4>*)(&u_smem[u_row * WS + u_col + 4u]) = vec<T,4>(float4(char4(*(device const packed_char4*)(bu->qs + u_col + 4u))) * ud);

        {
            const uint32_t lb = tid >> 3;
            const uint32_t lk = (tid & 7u) << 2;
            if (lb < b_cnt) {
                const float4 xv = *(device const float4*)(x + uint64_t(t_ids[lb]) * 2048u + k0 + lk);
                x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(xv.x);
                x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(xv.y);
                x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(xv.z);
                x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(xv.w);
            } else {
                x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t rr = sg_id * 8u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<T, 8, 8> x0, gf, uf;
            simdgroup_load(x0, &x_smem[ks * XS + 0u], XS);
            simdgroup_load(gf, &g_smem[rr * WS + ks], WS);
            simdgroup_load(uf, &u_smem[rr * WS + ks], WS);
            simdgroup_multiply_accumulate(acc_g[0], gf, x0, acc_g[0]);
            simdgroup_multiply_accumulate(acc_u[0], uf, x0, acc_u[0]);
            if (b_cnt > 8u) {
                simdgroup_matrix<T, 8, 8> x1;
                simdgroup_load(x1, &x_smem[ks * XS + 8u], XS);
                simdgroup_multiply_accumulate(acc_g[1], gf, x1, acc_g[1]);
                simdgroup_multiply_accumulate(acc_u[1], uf, x1, acc_u[1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t rr = sg_id * 8u;
    simdgroup_store(acc_g[0], &g_out[rr * WS + 0u], WS);
    simdgroup_store(acc_u[0], &u_out[rr * WS + 0u], WS);
    if (b_cnt > 8u) {
        simdgroup_store(acc_g[1], &g_out[rr * WS + 8u], WS);
        simdgroup_store(acc_u[1], &u_out[rr * WS + 8u], WS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < 512u; idx += 128u) {
        const uint32_t lb = idx & 15u;
        const uint32_t lr = idx >> 4;
        if (lb < b_cnt) {
            const float gv = g_out[lr * WS + lb];
            const float uv = u_out[lr * WS + lb];
            act_out[uint64_t(s_ids[lb]) * 512u + row_base + lr] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}
Q4E_PRECISIONS(q4e_moe_gate_up_q8_0_mma16, device const ExpertTrapState*, device const float*, device const block_q8_0_raw*, device const block_q8_0_raw*, device const block_q8_0_raw*, device const block_q8_0_raw*, device const uint4*, device const uint32_t*, device float*, constant uint32_t&, constant uint32_t&, uint2, uint, uint)

template<typename T, bool RoundX>
kernel void q4e_moe_down_q6k_mma16(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act        [[buffer(0)]],
    device const block_q6_K_raw* down_exps  [[buffer(1)]],
    device const block_q6_K_raw* down_sh    [[buffer(2)]],
    device const uint4*          hot_tiles  [[buffer(3)]],
    device const uint32_t*       hot_ts     [[buffer(4)]],
    device float*                down_out   [[buffer(5)]],
    constant uint32_t&           sched_base [[buffer(6)]],
    constant uint32_t&           run_mask   [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 tile = hot_tiles[sched_base + tg_id.y];
    const uint32_t b_cnt = tile.x >> 16;
    if (b_cnt == 0u) return;
    const uint32_t eid_key = tile.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 20u;
    threadgroup Q4eTileStorage<T, 64 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;
    threadgroup uint32_t s_ids[16];

    if (tid < 16u) {
        uint32_t ts = (tid < b_cnt) ? hot_ts[tile.y + tid] : 0u;
        s_ids[tid] = (ts >> 4) * 9u + (ts & 0xFu);
    }

    const uint32_t row_base = tg_id.x * 64u;
    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row_sub = tid >> 2;
    const uint32_t u_col     = (tid & 3u) << 3;
    const uint32_t lb        = tid >> 3;
    const uint32_t lk        = (tid & 7u) << 2;
    device const block_q6_K_raw* d_base = (eid_key > 0u) ? (down_exps + uint64_t(eid_key - 1u) * 2048u * 2u) : down_sh;
    device const block_q6_K_raw* row0_base = d_base + uint64_t(row_base + u_row_sub) * 2u;
    device const block_q6_K_raw* row1_base = row0_base + 32u * 2u;

    if (lb >= b_cnt) {
        x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
        x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
        x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
        x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float* act_lb = (lb < b_cnt) ? (act + uint64_t(s_ids[lb]) * 512u + lk) : nullptr;

    for (uint32_t bi = 0u; bi < 2u; ++bi) {
        device const block_q6_K_raw* blk0 = row0_base + bi;
        device const block_q6_K_raw* blk1 = row1_base + bi;
        const float d0 = float(blk0->d);
        const float d1 = float(blk1->d);

        #pragma unroll
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t k0     = (bi << 8) + (sub << 5);
            const uint32_t idx128 = sub >> 2;
            const uint32_t q_grp  = sub & 3u;
            const uint32_t ql_off = idx128 * 64u + (q_grp & 1u) * 32u + u_col;
            const uint32_t qh_off = idx128 * 32u + u_col;
            const uint32_t ql_sh  = (q_grp >= 2u) ? 4u : 0u;
            const uint32_t qh_sh  = q_grp * 2u;
            const uint32_t sc_idx = idx128 * 8u + q_grp * 2u + (u_col >> 4);

            {
                const float ds0 = d0 * float(blk0->scales[sc_idx]);
                const uchar4 ql0 = uchar4(*(device const packed_uchar4*)(blk0->ql + ql_off));
                const uchar4 ql1 = uchar4(*(device const packed_uchar4*)(blk0->ql + ql_off + 4u));
                const uchar4 qh0 = uchar4(*(device const packed_uchar4*)(blk0->qh + qh_off));
                const uchar4 qh1 = uchar4(*(device const packed_uchar4*)(blk0->qh + qh_off + 4u));
                *(threadgroup vec<T,4>*)(&w_smem[u_row_sub * WS + u_col + 0u]) = vec<T,4>(float4(
                    float(int(((ql0.x >> ql_sh) & 0xFu) | (((qh0.x >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((ql0.y >> ql_sh) & 0xFu) | (((qh0.y >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((ql0.z >> ql_sh) & 0xFu) | (((qh0.z >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((ql0.w >> ql_sh) & 0xFu) | (((qh0.w >> qh_sh) & 0x3u) << 4)) - 32)) * ds0);
                *(threadgroup vec<T,4>*)(&w_smem[u_row_sub * WS + u_col + 4u]) = vec<T,4>(float4(
                    float(int(((ql1.x >> ql_sh) & 0xFu) | (((qh1.x >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((ql1.y >> ql_sh) & 0xFu) | (((qh1.y >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((ql1.z >> ql_sh) & 0xFu) | (((qh1.z >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((ql1.w >> ql_sh) & 0xFu) | (((qh1.w >> qh_sh) & 0x3u) << 4)) - 32)) * ds0);
            }
            {
                const uint32_t lr1 = 32u + u_row_sub;
                const float ds1 = d1 * float(blk1->scales[sc_idx]);
                const uchar4 ql0 = uchar4(*(device const packed_uchar4*)(blk1->ql + ql_off));
                const uchar4 ql1 = uchar4(*(device const packed_uchar4*)(blk1->ql + ql_off + 4u));
                const uchar4 qh0 = uchar4(*(device const packed_uchar4*)(blk1->qh + qh_off));
                const uchar4 qh1 = uchar4(*(device const packed_uchar4*)(blk1->qh + qh_off + 4u));
                *(threadgroup vec<T,4>*)(&w_smem[lr1 * WS + u_col + 0u]) = vec<T,4>(float4(
                    float(int(((ql0.x >> ql_sh) & 0xFu) | (((qh0.x >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((ql0.y >> ql_sh) & 0xFu) | (((qh0.y >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((ql0.z >> ql_sh) & 0xFu) | (((qh0.z >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((ql0.w >> ql_sh) & 0xFu) | (((qh0.w >> qh_sh) & 0x3u) << 4)) - 32)) * ds1);
                *(threadgroup vec<T,4>*)(&w_smem[lr1 * WS + u_col + 4u]) = vec<T,4>(float4(
                    float(int(((ql1.x >> ql_sh) & 0xFu) | (((qh1.x >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((ql1.y >> ql_sh) & 0xFu) | (((qh1.y >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((ql1.z >> ql_sh) & 0xFu) | (((qh1.z >> qh_sh) & 0x3u) << 4)) - 32),
                    float(int(((ql1.w >> ql_sh) & 0xFu) | (((qh1.w >> qh_sh) & 0x3u) << 4)) - 32)) * ds1);
            }
            if (lb < b_cnt) {
                const float4 xv = *(device const float4*)(act_lb + k0);
                x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(xv.x);
                x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(xv.y);
                x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(xv.z);
                x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(xv.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t rr = sg_id * 16u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<T, 8, 8> x0, w0, w1;
                simdgroup_load(x0, &x_smem[ks * XS + 0u], XS);
                simdgroup_load(w0, &w_smem[(rr + 0u) * WS + ks], WS);
                simdgroup_load(w1, &w_smem[(rr + 8u) * WS + ks], WS);
                simdgroup_multiply_accumulate(acc[0][0], w0, x0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[1][0], w1, x0, acc[1][0]);
                if (b_cnt > 8u) {
                    simdgroup_matrix<T, 8, 8> x1;
                    simdgroup_load(x1, &x_smem[ks * XS + 8u], XS);
                    simdgroup_multiply_accumulate(acc[0][1], w0, x1, acc[0][1]);
                    simdgroup_multiply_accumulate(acc[1][1], w1, x1, acc[1][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint32_t rr = sg_id * 16u;
    simdgroup_store(acc[0][0], &w_out[(rr + 0u) * WS + 0u], WS);
    simdgroup_store(acc[1][0], &w_out[(rr + 8u) * WS + 0u], WS);
    if (b_cnt > 8u) {
        simdgroup_store(acc[0][1], &w_out[(rr + 0u) * WS + 8u], WS);
        simdgroup_store(acc[1][1], &w_out[(rr + 8u) * WS + 8u], WS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t lb = idx & 15u;
        const uint32_t lr = idx >> 4;
        if (lb < b_cnt) down_out[uint64_t(s_ids[lb]) * 2048u + row_base + lr] = w_out[lr * WS + lb];
    }
}
Q4E_PRECISIONS(q4e_moe_down_q6k_mma16, device const ExpertTrapState*, device const float*, device const block_q6_K_raw*, device const block_q6_K_raw*, device const uint4*, device const uint32_t*, device float*, constant uint32_t&, constant uint32_t&, uint2, uint, uint)

template<typename T, bool RoundX>
kernel void q4e_moe_down_q4k_mma16(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act        [[buffer(0)]],
    device const block_q4_K_raw* down_exps  [[buffer(1)]],
    device const block_q4_K_raw* down_sh    [[buffer(2)]],
    device const uint4*          hot_tiles  [[buffer(3)]],
    device const uint32_t*       hot_ts     [[buffer(4)]],
    device float*                down_out   [[buffer(5)]],
    constant uint32_t&           sched_base [[buffer(6)]],
    constant uint32_t&           run_mask   [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 tile = hot_tiles[sched_base + tg_id.y];
    const uint32_t b_cnt = tile.x >> 16;
    if (b_cnt == 0u) return;
    const uint32_t eid_key = tile.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 20u;
    threadgroup Q4eTileStorage<T, 64 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;
    threadgroup uint32_t s_ids[16];

    if (tid < 16u) {
        uint32_t ts = (tid < b_cnt) ? hot_ts[tile.y + tid] : 0u;
        s_ids[tid] = (ts >> 4) * 9u + (ts & 0xFu);
    }

    const uint32_t row_base = tg_id.x * 64u;
    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row_sub = tid >> 2;
    const uint32_t u_col     = (tid & 3u) << 3;
    const uint32_t lb        = tid >> 3;
    const uint32_t lk        = (tid & 7u) << 2;
    device const block_q4_K_raw* d_base = (eid_key > 0u) ? (down_exps + uint64_t(eid_key - 1u) * 2048u * 2u) : down_sh;
    device const block_q4_K_raw* row0_base = d_base + uint64_t(row_base + u_row_sub) * 2u;
    device const block_q4_K_raw* row1_base = row0_base + 32u * 2u;

    if (lb >= b_cnt) {
        x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
        x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
        x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
        x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float* act_lb = (lb < b_cnt) ? (act + uint64_t(s_ids[lb]) * 512u + lk) : nullptr;

    for (uint32_t bi = 0u; bi < 2u; ++bi) {
        device const block_q4_K_raw* blk0 = row0_base + bi;
        device const block_q4_K_raw* blk1 = row1_base + bi;
        const float d0 = float(blk0->d), dmin0 = float(blk0->dmin);
        const float d1 = float(blk1->d), dmin1 = float(blk1->dmin);

        #pragma unroll
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t k0   = (bi << 8) + (sub << 5);
            const uint32_t pair = sub >> 1;
            const uint32_t sh   = (sub & 1u) * 4u;

            {
                float sc, m;
                get_scale_min_k4(sub, blk0->scales, sc, m);
                const float ds = d0 * sc, ndmv = -(dmin0 * m);
                const uint32_t q0 = (*(device const uint32_t*)(blk0->qs + pair * 32u + u_col)      >> sh) & 0x0F0F0F0Fu;
                const uint32_t q1 = (*(device const uint32_t*)(blk0->qs + pair * 32u + u_col + 4u) >> sh) & 0x0F0F0F0Fu;
                *(threadgroup vec<T,4>*)(&w_smem[u_row_sub * WS + u_col + 0u]) = vec<T,4>(fma(float4(float(q0 & 0xFu), float((q0 >> 8) & 0xFu), float((q0 >> 16) & 0xFu), float((q0 >> 24) & 0xFu)), ds, ndmv));
                *(threadgroup vec<T,4>*)(&w_smem[u_row_sub * WS + u_col + 4u]) = vec<T,4>(fma(float4(float(q1 & 0xFu), float((q1 >> 8) & 0xFu), float((q1 >> 16) & 0xFu), float((q1 >> 24) & 0xFu)), ds, ndmv));
            }
            {
                const uint32_t lr1 = 32u + u_row_sub;
                float sc, m;
                get_scale_min_k4(sub, blk1->scales, sc, m);
                const float ds = d1 * sc, ndmv = -(dmin1 * m);
                const uint32_t q0 = (*(device const uint32_t*)(blk1->qs + pair * 32u + u_col)      >> sh) & 0x0F0F0F0Fu;
                const uint32_t q1 = (*(device const uint32_t*)(blk1->qs + pair * 32u + u_col + 4u) >> sh) & 0x0F0F0F0Fu;
                *(threadgroup vec<T,4>*)(&w_smem[lr1 * WS + u_col + 0u]) = vec<T,4>(fma(float4(float(q0 & 0xFu), float((q0 >> 8) & 0xFu), float((q0 >> 16) & 0xFu), float((q0 >> 24) & 0xFu)), ds, ndmv));
                *(threadgroup vec<T,4>*)(&w_smem[lr1 * WS + u_col + 4u]) = vec<T,4>(fma(float4(float(q1 & 0xFu), float((q1 >> 8) & 0xFu), float((q1 >> 16) & 0xFu), float((q1 >> 24) & 0xFu)), ds, ndmv));
            }
            if (lb < b_cnt) {
                const float4 xv = *(device const float4*)(act_lb + k0);
                x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(xv.x);
                x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(xv.y);
                x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(xv.z);
                x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(xv.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t rr = sg_id * 16u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<T, 8, 8> x0, w0, w1;
                simdgroup_load(x0, &x_smem[ks * XS + 0u], XS);
                simdgroup_load(w0, &w_smem[(rr + 0u) * WS + ks], WS);
                simdgroup_load(w1, &w_smem[(rr + 8u) * WS + ks], WS);
                simdgroup_multiply_accumulate(acc[0][0], w0, x0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[1][0], w1, x0, acc[1][0]);
                if (b_cnt > 8u) {
                    simdgroup_matrix<T, 8, 8> x1;
                    simdgroup_load(x1, &x_smem[ks * XS + 8u], XS);
                    simdgroup_multiply_accumulate(acc[0][1], w0, x1, acc[0][1]);
                    simdgroup_multiply_accumulate(acc[1][1], w1, x1, acc[1][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint32_t rr = sg_id * 16u;
    simdgroup_store(acc[0][0], &w_out[(rr + 0u) * WS + 0u], WS);
    simdgroup_store(acc[1][0], &w_out[(rr + 8u) * WS + 0u], WS);
    if (b_cnt > 8u) {
        simdgroup_store(acc[0][1], &w_out[(rr + 0u) * WS + 8u], WS);
        simdgroup_store(acc[1][1], &w_out[(rr + 8u) * WS + 8u], WS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t lb = idx & 15u;
        const uint32_t lr = idx >> 4;
        if (lb < b_cnt) down_out[uint64_t(s_ids[lb]) * 2048u + row_base + lr] = w_out[lr * WS + lb];
    }
}
Q4E_PRECISIONS(q4e_moe_down_q4k_mma16, device const ExpertTrapState*, device const float*, device const block_q4_K_raw*, device const block_q4_K_raw*, device const uint4*, device const uint32_t*, device float*, constant uint32_t&, constant uint32_t&, uint2, uint, uint)

template<typename T, bool RoundX>
kernel void q4e_moe_down_q5k_mma16(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act        [[buffer(0)]],
    device const block_q5_K_raw* down_exps  [[buffer(1)]],
    device const block_q5_K_raw* down_sh    [[buffer(2)]],
    device const uint4*          hot_tiles  [[buffer(3)]],
    device const uint32_t*       hot_ts     [[buffer(4)]],
    device float*                down_out   [[buffer(5)]],
    constant uint32_t&           sched_base [[buffer(6)]],
    constant uint32_t&           run_mask   [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 tile = hot_tiles[sched_base + tg_id.y];
    const uint32_t b_cnt = tile.x >> 16;
    if (b_cnt == 0u) return;
    const uint32_t eid_key = tile.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 20u;
    threadgroup Q4eTileStorage<T, 64 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;
    threadgroup uint32_t s_ids[16];

    if (tid < 16u) {
        uint32_t ts = (tid < b_cnt) ? hot_ts[tile.y + tid] : 0u;
        s_ids[tid] = (ts >> 4) * 9u + (ts & 0xFu);
    }

    const uint32_t row_base = tg_id.x * 64u;
    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row_sub = tid >> 2;
    const uint32_t u_col     = (tid & 3u) << 3;
    device const block_q5_K_raw* d_base = (eid_key > 0u) ? (down_exps + uint64_t(eid_key - 1u) * 2048u * 2u) : down_sh;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t k0 = 0u; k0 < 512u; k0 += 32u) {
        const uint32_t bi   = k0 >> 8;
        const uint32_t sub  = (k0 & 255u) >> 5;
        const uint32_t pair = sub >> 1;
        const uint32_t sh   = (sub & 1u) * 4u;

        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t lr = pass * 32u + u_row_sub;
            device const block_q5_K_raw* blk = d_base + uint64_t(row_base + lr) * 2u + bi;
            float sc, m;
            get_scale_min_k4(sub, blk->scales, sc, m);
            const float ds = float(blk->d) * sc, dmv = float(blk->dmin) * m;
            const uint32_t h0 = *(device const uint32_t*)(blk->qh + u_col);
            const uint32_t h1 = *(device const uint32_t*)(blk->qh + u_col + 4u);
            const uint32_t q0 = ((*(device const uint32_t*)(blk->qs + pair * 32u + u_col)      >> sh) & 0x0F0F0F0Fu) | (((h0 >> sub) & 0x01010101u) << 4);
            const uint32_t q1 = ((*(device const uint32_t*)(blk->qs + pair * 32u + u_col + 4u) >> sh) & 0x0F0F0F0Fu) | (((h1 >> sub) & 0x01010101u) << 4);
            *(threadgroup vec<T,4>*)(&w_smem[lr * WS + u_col + 0u]) = vec<T,4>(fma(float4(float(q0 & 0x1Fu), float((q0 >> 8) & 0x1Fu), float((q0 >> 16) & 0x1Fu), float((q0 >> 24) & 0x1Fu)), ds, -dmv));
            *(threadgroup vec<T,4>*)(&w_smem[lr * WS + u_col + 4u]) = vec<T,4>(fma(float4(float(q1 & 0x1Fu), float((q1 >> 8) & 0x1Fu), float((q1 >> 16) & 0x1Fu), float((q1 >> 24) & 0x1Fu)), ds, -dmv));
        }
        {
            const uint32_t lb = tid >> 3;
            const uint32_t lk = (tid & 7u) << 2;
            if (lb < b_cnt) {
                const float4 xv = *(device const float4*)(act + uint64_t(s_ids[lb]) * 512u + k0 + lk);
                x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(xv.x);
                x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(xv.y);
                x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(xv.z);
                x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(xv.w);
            } else {
                x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t rr = sg_id * 16u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<T, 8, 8> x0, w0, w1;
            simdgroup_load(x0, &x_smem[ks * XS + 0u], XS);
            simdgroup_load(w0, &w_smem[(rr + 0u) * WS + ks], WS);
            simdgroup_load(w1, &w_smem[(rr + 8u) * WS + ks], WS);
            simdgroup_multiply_accumulate(acc[0][0], w0, x0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[1][0], w1, x0, acc[1][0]);
            if (b_cnt > 8u) {
                simdgroup_matrix<T, 8, 8> x1;
                simdgroup_load(x1, &x_smem[ks * XS + 8u], XS);
                simdgroup_multiply_accumulate(acc[0][1], w0, x1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][1], w1, x1, acc[1][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t rr = sg_id * 16u;
    simdgroup_store(acc[0][0], &w_out[(rr + 0u) * WS + 0u], WS);
    simdgroup_store(acc[1][0], &w_out[(rr + 8u) * WS + 0u], WS);
    if (b_cnt > 8u) {
        simdgroup_store(acc[0][1], &w_out[(rr + 0u) * WS + 8u], WS);
        simdgroup_store(acc[1][1], &w_out[(rr + 8u) * WS + 8u], WS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t lb = idx & 15u;
        const uint32_t lr = idx >> 4;
        if (lb < b_cnt) down_out[uint64_t(s_ids[lb]) * 2048u + row_base + lr] = w_out[lr * WS + lb];
    }
}
Q4E_PRECISIONS(q4e_moe_down_q5k_mma16, device const ExpertTrapState*, device const float*, device const block_q5_K_raw*, device const block_q5_K_raw*, device const uint4*, device const uint32_t*, device float*, constant uint32_t&, constant uint32_t&, uint2, uint, uint)

template<typename T, bool RoundX>
kernel void q4e_moe_down_q8_0_mma16(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*          act        [[buffer(0)]],
    device const block_q8_0_raw* down_exps  [[buffer(1)]],
    device const block_q8_0_raw* down_sh    [[buffer(2)]],
    device const uint4*          hot_tiles  [[buffer(3)]],
    device const uint32_t*       hot_ts     [[buffer(4)]],
    device float*                down_out   [[buffer(5)]],
    constant uint32_t&           sched_base [[buffer(6)]],
    constant uint32_t&           run_mask   [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint4 tile = hot_tiles[sched_base + tg_id.y];
    const uint32_t b_cnt = tile.x >> 16;
    if (b_cnt == 0u) return;
    const uint32_t eid_key = tile.x & 0xFFFFu;
    if ((eid_key == 0u && (run_mask & 2u) == 0u) || (eid_key > 0u && (run_mask & 1u) == 0u)) return;

    constexpr uint32_t WS = 36u;
    constexpr uint32_t XS = 20u;
    threadgroup Q4eTileStorage<T, 64 * WS, 32 * XS> tile_storage;
    threadgroup T* w_smem = tile_storage.input.weights;
    threadgroup T* x_smem = tile_storage.input.activations;
    threadgroup float* w_out = tile_storage.output;
    threadgroup uint32_t s_ids[16];

    if (tid < 16u) {
        uint32_t ts = (tid < b_cnt) ? hot_ts[tile.y + tid] : 0u;
        s_ids[tid] = (ts >> 4) * 9u + (ts & 0xFu);
    }

    const uint32_t row_base = tg_id.x * 64u;
    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint32_t u_row_sub = tid >> 2;
    const uint32_t u_col     = (tid & 3u) << 3;
    device const block_q8_0_raw* d_base = (eid_key > 0u) ? (down_exps + uint64_t(eid_key - 1u) * 2048u * 16u) : down_sh;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t g = 0u; g < 16u; ++g) {
        const uint32_t k0 = g << 5;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t lr = pass * 32u + u_row_sub;
            device const block_q8_0_raw* blk = d_base + uint64_t(row_base + lr) * 16u + g;
            const float dv = float(blk->d);
            *(threadgroup vec<T,4>*)(&w_smem[lr * WS + u_col + 0u]) = vec<T,4>(float4(char4(*(device const packed_char4*)(blk->qs + u_col))) * dv);
            *(threadgroup vec<T,4>*)(&w_smem[lr * WS + u_col + 4u]) = vec<T,4>(float4(char4(*(device const packed_char4*)(blk->qs + u_col + 4u))) * dv);
        }
        {
            const uint32_t lb = tid >> 3;
            const uint32_t lk = (tid & 7u) << 2;
            if (lb < b_cnt) {
                const float4 xv = *(device const float4*)(act + uint64_t(s_ids[lb]) * 512u + k0 + lk);
                x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(xv.x);
                x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(xv.y);
                x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(xv.z);
                x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(xv.w);
            } else {
                x_smem[(lk + 0u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                x_smem[(lk + 1u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                x_smem[(lk + 2u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
                x_smem[(lk + 3u) * XS + lb] = q4e_activation<T, RoundX>(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t rr = sg_id * 16u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<T, 8, 8> x0, w0, w1;
            simdgroup_load(x0, &x_smem[ks * XS + 0u], XS);
            simdgroup_load(w0, &w_smem[(rr + 0u) * WS + ks], WS);
            simdgroup_load(w1, &w_smem[(rr + 8u) * WS + ks], WS);
            simdgroup_multiply_accumulate(acc[0][0], w0, x0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[1][0], w1, x0, acc[1][0]);
            if (b_cnt > 8u) {
                simdgroup_matrix<T, 8, 8> x1;
                simdgroup_load(x1, &x_smem[ks * XS + 8u], XS);
                simdgroup_multiply_accumulate(acc[0][1], w0, x1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][1], w1, x1, acc[1][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t rr = sg_id * 16u;
    simdgroup_store(acc[0][0], &w_out[(rr + 0u) * WS + 0u], WS);
    simdgroup_store(acc[1][0], &w_out[(rr + 8u) * WS + 0u], WS);
    if (b_cnt > 8u) {
        simdgroup_store(acc[0][1], &w_out[(rr + 0u) * WS + 8u], WS);
        simdgroup_store(acc[1][1], &w_out[(rr + 8u) * WS + 8u], WS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t lb = idx & 15u;
        const uint32_t lr = idx >> 4;
        if (lb < b_cnt) down_out[uint64_t(s_ids[lb]) * 2048u + row_base + lr] = w_out[lr * WS + lb];
    }
}
Q4E_PRECISIONS(q4e_moe_down_q8_0_mma16, device const ExpertTrapState*, device const float*, device const block_q8_0_raw*, device const block_q8_0_raw*, device const uint4*, device const uint32_t*, device float*, constant uint32_t&, constant uint32_t&, uint2, uint, uint)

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
    uint32_t raw_ring_mask, batch_start, want;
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
    device const int4* pos_3d [[buffer(5)]],
    uint d     [[thread_index_in_threadgroup]], // 0..127
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float sg_ss[4];
    threadgroup float tmp[128];

    const half kh = half(k_in[d]);
    idx_k_raw[uint64_t((p.pos) & p.raw_ring_mask) * 128u + d] = kh;

    if ((p.pos & 3u) != 3u) return;

    const uint32_t b = p.pos >> 2;
    const uint32_t base_pos = b << 2; // 4 * b (FIRST token of block b!)
    float v0 = float(idx_k_raw[uint64_t((base_pos + 0u) & p.raw_ring_mask) * 128u + d]);
    float v1 = float(idx_k_raw[uint64_t((base_pos + 1u) & p.raw_ring_mask) * 128u + d]);
    float v2 = float(idx_k_raw[uint64_t((base_pos + 2u) & p.raw_ring_mask) * 128u + d]);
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
        const int4 p3 = pos_3d ? pos_3d[base_pos] : int4(int(base_pos));
        float theta = q4e_imrope_theta(d, p3, p.freq_base);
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
    device const int4* pos_3d [[buffer(4)]],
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
        const int4 p3 = pos_3d ? pos_3d[p.pos] : int4(int(p.pos));
        float theta = q4e_imrope_theta(d, p3, p.freq_base);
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
                if (tok_pos == 0xFFFFFFFFu) continue;
                uint64_t goff = kv_base + uint64_t(tok_pos) * HEAD_DIM + ld;
                *(threadgroup half4*)(k_smem + idx) = *(device const half4*)(K_cache + goff);
                *(threadgroup half4*)(v_smem + idx) = *(device const half4*)(V_cache + goff);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t lt = 0; lt < cur_t; ++lt) {
            if (sel_pos[t0 + lt] == 0xFFFFFFFFu) continue;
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

// ============================================================================
// 12. PHASE-2 BATCHED GATED DELTANET & BATCHED GQA / QSA PREFILL KERNELS
// ============================================================================

struct Q4eGdnMbParams {
    uint32_t B;
    float    eps;
};

// 12A. Batched Causal Conv1D (k=4, 8192 ch) + SiLU + Beta/Gate prep (race-free history staging)
//      Grid: (32, B, 1), TG: (256, 1, 1)
kernel void q4e_gdn_conv_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*   qkvz          [[buffer(0)]], // [B, 12288]
    device const float*   conv_w        [[buffer(1)]], // [8192, 4]
    device const float*   conv_hist_in  [[buffer(2)]], // [3, 8192]
    device float*         conv_hist_tmp [[buffer(3)]], // [3, 8192]
    device float*         qkv_conv      [[buffer(4)]], // [B, 8192]
    device const float*   ba_in         [[buffer(5)]], // [B, 64]
    device const float*   dt_bias       [[buffer(6)]], // [32]
    device const float*   ssm_a         [[buffer(7)]], // [32]
    device float*         beta_out      [[buffer(8)]], // [B, 32]
    device float*         gate_out      [[buffer(9)]], // [B, 32]
    constant Q4eGdnMbParams& p          [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t c = gid.x;
    const uint32_t m = gid.y;
    if (m >= p.B) return;

    if (c < 8192u) {
        auto get_x = [&](int idx) -> float {
            if (idx < 0) {
                return conv_hist_in[uint32_t(idx + 3) * 8192u + c];
            }
            return qkvz[uint64_t(uint32_t(idx)) * 12288u + c];
        };
        const float h0 = get_x(int(m) - 3);
        const float h1 = get_x(int(m) - 2);
        const float h2 = get_x(int(m) - 1);
        const float x  = get_x(int(m));

        if (m + 1u == p.B) {
            conv_hist_tmp[0u * 8192u + c] = h1;
            conv_hist_tmp[1u * 8192u + c] = h2;
            conv_hist_tmp[2u * 8192u + c] = x;
        }
        device const float* w = conv_w + c * 4u;
        float cv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
        qkv_conv[uint64_t(m) * 8192u + c] = cv / (1.0f + exp(-cv));
    }
    if (c < 32u) {
        device const float* ba = ba_in + uint64_t(m) * 64u;
        beta_out[m * 32u + c] = 1.0f / (1.0f + exp(-ba[c]));
        float ab = ba[32u + c] + dt_bias[c];
        float sp = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
        gate_out[m * 32u + c] = sp * ssm_a[c];
    }
}

// 12B. Copy staged 3-step conv history [3 * 8192] into active layer history buffer
//      Grid: (96, 1, 1), TG: (256, 1, 1)
kernel void q4e_gdn_copy_hist(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (trap && trap->tripped != 0u) return;
    if (tid < 24576u) dst[tid] = src[tid];
}

// 12C. Batched L2 Normalize Q[16, 128] and K[16, 128] across all B tokens
//      Grid: (32, B, 1), TG: (32, 1, 1)
kernel void q4e_gdn_l2_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device float*            qkv_conv [[buffer(0)]], // [B, 8192]
    constant Q4eGdnMbParams& p        [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t head_id = tgid.x;
    const uint32_t m       = tgid.y;
    if (head_id >= 32u || m >= p.B) return;
    device float* v = qkv_conv + uint64_t(m) * 8192u + head_id * 128u;
    float4 x = *(device const float4*)(v + lane * 4u);
    float ss = simd_sum(dot(x, x));
    float inv = rsqrt(ss + p.eps);
    *(device float4*)(v + lane * 4u) = x * inv;
}

// 12D. Register-Resident Multi-Step GDN Recurrence (4 rows/SG, 1 DRAM read + 1 DRAM write of S per batch!)
//      Grid: (256, 1, 1) (8 TGs per V-head), TG: (128, 1, 1) (4 SGs x 4 rows = 16 rows/TG)
kernel void q4e_gdn_recur_reg_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*      qkv_conv  [[buffer(0)]], // [B, 8192]
    device const float*      beta_in   [[buffer(1)]], // [B, 32]
    device const float*      gate_in   [[buffer(2)]], // [B, 32]
    device float*            ssm_state [[buffer(3)]], // [32, 128, 128]
    device float*            raw_out   [[buffer(4)]], // [B, 4096]
    constant Q4eGdnMbParams& p         [[buffer(5)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t hv     = tgid >> 3;                        // 0..31
    const uint32_t hk     = hv & 15u;                         // 0..15
    const uint32_t j_base = ((tgid & 7u) * 4u + sg_id) * 4u;  // 0..124

    device float4* sr0 = (device float4*)(ssm_state + (uint64_t(hv) * 128u + j_base + 0u) * 128u);
    device float4* sr1 = (device float4*)(ssm_state + (uint64_t(hv) * 128u + j_base + 1u) * 128u);
    device float4* sr2 = (device float4*)(ssm_state + (uint64_t(hv) * 128u + j_base + 2u) * 128u);
    device float4* sr3 = (device float4*)(ssm_state + (uint64_t(hv) * 128u + j_base + 3u) * 128u);

    float4 s0 = sr0[lane];
    float4 s1 = sr1[lane];
    float4 s2 = sr2[lane];
    float4 s3 = sr3[lane];

    for (uint32_t m = 0u; m < p.B; ++m) {
        device const float* qkv = qkv_conv + uint64_t(m) * 8192u;
        const float4 qv = *(device const float4*)(qkv + hk * 128u + lane * 4u);
        const float4 kv = *(device const float4*)(qkv + 2048u + hk * 128u + lane * 4u);
        const float4 vv = *(device const float4*)(qkv + 4096u + hv * 128u + j_base);

        const float decay = exp(gate_in[m * 32u + hv]);
        const float beta  = beta_in[m * 32u + hv];

        const float p0 = simd_sum(dot(s0, kv)) * decay;
        const float p1 = simd_sum(dot(s1, kv)) * decay;
        const float p2 = simd_sum(dot(s2, kv)) * decay;
        const float p3 = simd_sum(dot(s3, kv)) * decay;

        const float d0 = (vv.x - p0) * beta;
        const float d1 = (vv.y - p1) * beta;
        const float d2 = (vv.z - p2) * beta;
        const float d3 = (vv.w - p3) * beta;

        s0 = fma(kv, d0, s0 * decay);
        s1 = fma(kv, d1, s1 * decay);
        s2 = fma(kv, d2, s2 * decay);
        s3 = fma(kv, d3, s3 * decay);

        const float o0 = simd_sum(dot(s0, qv)) * 0.08838834764831845f;
        const float o1 = simd_sum(dot(s1, qv)) * 0.08838834764831845f;
        const float o2 = simd_sum(dot(s2, qv)) * 0.08838834764831845f;
        const float o3 = simd_sum(dot(s3, qv)) * 0.08838834764831845f;

        if (lane == 0u) {
            *(device float4*)(raw_out + uint64_t(m) * 4096u + hv * 128u + j_base) = float4(o0, o1, o2, o3);
        }
    }

    sr0[lane] = s0;
    sr1[lane] = s1;
    sr2[lane] = s2;
    sr3[lane] = s3;
}

// 12E. Batched Gated RMSNorm on GDN output [B, 4096]
//      Grid: (32, B, 1), TG: (128, 1, 1)
kernel void q4e_gdn_norm_gate_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device float*            out_buf  [[buffer(0)]], // [B, 4096] in-place
    device const float*      qkvz     [[buffer(1)]], // [B, 12288] (z_gate at +8192)
    device const float*      ssm_norm [[buffer(2)]], // [128]
    constant Q4eGdnMbParams& p        [[buffer(3)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  j     [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t hv = tgid.x;
    const uint32_t m  = tgid.y;
    if (hv >= 32u || m >= p.B) return;

    threadgroup float sg_ss[4];
    const float out_j = out_buf[uint64_t(m) * 4096u + hv * 128u + j];
    float ss = simd_sum(out_j * out_j);
    if (lane == 0u) sg_ss[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = simd_sum((lane < 4u) ? sg_ss[lane] : 0.0f);
        if (lane == 0u) sg_ss[0] = rsqrt(tot / 128.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float z  = qkvz[uint64_t(m) * 12288u + 8192u + hv * 128u + j];
    const float zg = 1.0f / (1.0f + exp(-z));
    out_buf[uint64_t(m) * 4096u + hv * 128u + j] = out_j * sg_ss[0] * ssm_norm[j] * zg;
}

// 12F. Batched Q/K RMSNorm + IMRoPE + FP16 KV Cache Write (supports n_heads=16 trunk OR n_heads=0 MTP!)
//      Grid: (p.n_heads + p.n_kv_heads, B, 1), TG: (32, 1, 1)
kernel void q4e_attn_qknorm_rope_kv_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*    Qfull    [[buffer(0)]], // [B, 16, 512]
    device const float*    K_in     [[buffer(1)]], // [B, 2, 256]
    device const float*    V_in     [[buffer(2)]], // [B, 2, 256]
    device const float*    q_norm_w [[buffer(3)]], // [256]
    device const float*    k_norm_w [[buffer(4)]], // [256]
    device half*           Q_out    [[buffer(5)]], // [B, 16, 256] FP16
    device half*           K_cache  [[buffer(6)]], // [2, max_seq, 256] FP16
    device half*           V_cache  [[buffer(7)]], // [2, max_seq, 256] FP16
    constant Q4eRopeParams& p       [[buffer(8)]], // p.pos = start_pos
    device const int4* pos_3d [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t D       = p.head_dim;       // 256
    const uint32_t R       = p.rope_dim;       // 64
    const uint32_t half_r  = R >> 1;           // 32
    const uint32_t m       = tg_id.y;
    const uint32_t cur_pos = p.pos + m;

    if (tg_id.x < p.n_heads) {
        const uint32_t h = tg_id.x;
        device const float* qsrc = Qfull + uint64_t(m) * 8192u + uint64_t(h) * (D * 2u);
        device half*        qdst = Q_out + uint64_t(m) * 4096u + uint64_t(h) * D;
        float ss = 0.0f;
        for (uint32_t d = lane; d < D; d += 32u) { float v = qsrc[d]; ss = fma(v, v, ss); }
        float inv = rsqrt(simd_sum(ss) / float(D) + p.eps);

        if (lane < half_r) {
            float v0 = qsrc[lane]          * inv * q_norm_w[lane];
            float v1 = qsrc[lane + half_r] * inv * q_norm_w[lane + half_r];
            const int4 p3 = pos_3d ? pos_3d[cur_pos] : int4(int(cur_pos));
            float theta = q4e_imrope_theta(lane, p3, p.freq_base);
            float c = cos(theta), s = sin(theta);
            qdst[lane]          = half(v0 * c - v1 * s);
            qdst[lane + half_r] = half(v0 * s + v1 * c);
        }
        for (uint32_t d = R + lane; d < D; d += 32u) {
            qdst[d] = half(qsrc[d] * inv * q_norm_w[d]);
        }
    } else {
        const uint32_t kh = tg_id.x - p.n_heads;
        if (kh >= p.n_kv_heads) return;
        device const float* ksrc = K_in + uint64_t(m) * 512u + uint64_t(kh) * D;
        device const float* vsrc = V_in + uint64_t(m) * 512u + uint64_t(kh) * D;
        const uint32_t dst_pos = p.tiered ? (cur_pos & 2047u) : cur_pos;
        const uint64_t coff = (uint64_t(kh) * p.max_seq + dst_pos) * D;
        device half* kc = K_cache + coff;
        device half* vc = V_cache + coff;

        float ss = 0.0f;
        for (uint32_t d = lane; d < D; d += 32u) { float v = ksrc[d]; ss = fma(v, v, ss); }
        float inv = rsqrt(simd_sum(ss) / float(D) + p.eps);

        if (lane < half_r) {
            float v0 = ksrc[lane]          * inv * k_norm_w[lane];
            float v1 = ksrc[lane + half_r] * inv * k_norm_w[lane + half_r];
            const int4 p3 = pos_3d ? pos_3d[cur_pos] : int4(int(cur_pos));
            float theta = q4e_imrope_theta(lane, p3, p.freq_base);
            float c = cos(theta), s = sin(theta);
            kc[lane]          = half(v0 * c - v1 * s);
            kc[lane + half_r] = half(v0 * s + v1 * c);
        }
        for (uint32_t d = R + lane; d < D; d += 32u) {
            kc[d] = half(ksrc[d] * inv * k_norm_w[d]);
        }
        for (uint32_t d = lane; d < D; d += 32u) {
            vc[d] = half(vsrc[d]);
            if (p.tiered && dst_pos < 64u && cur_pos < 64u) {
                kc[2048u * D + d] = kc[d];
                vc[2048u * D + d] = vc[d];
            }
        }
    }
}

struct Q4eIdxMbParams {
    uint32_t start_pos;
    uint32_t B;
    uint32_t max_n_pool;
    uint32_t scores_stride;
    float    freq_base;
    float    eps;
    uint32_t raw_ring_mask, batch_start, want;
};

// 12G. Batched Indexer K Raw Store (Grid: (1, B, 1), TG: (128, 1, 1))
kernel void q4e_idx_k_store_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*      k_in      [[buffer(0)]], // [B, 128]
    device half*             idx_k_raw [[buffer(1)]], // [max_seq, 128]
    constant Q4eIdxMbParams& p         [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  d     [[thread_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t m = tg_id.y;
    if (m >= p.B || d >= 128u) return;
    idx_k_raw[uint64_t((p.start_pos + m) & p.raw_ring_mask) * 128u + d] = half(k_in[uint64_t(m) * 128u + d]);
}

// 12H. Batched Indexer Block-4 Pool + RMSNorm + IMRoPE (Grid: (n_pool_blks, 1, 1), TG: (128, 1, 1))
//      p.start_pos carries first_blk = start_pos >> 2!
kernel void q4e_idx_k_pool_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*      k_norm_w   [[buffer(0)]], // [128]
    device const half*       idx_k_raw  [[buffer(1)]], // [max_seq, 128]
    device half*             idx_k_pool [[buffer(2)]], // [max_seq / 4, 128]
    constant Q4eIdxMbParams& p          [[buffer(3)]],
    device const int4* pos_3d [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint d     [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    threadgroup float sg_ss[4];
    threadgroup float tmp[128];

    const uint32_t blk      = p.start_pos + tgid;
    const uint32_t base_pos = blk << 2;
    float v0 = float(idx_k_raw[uint64_t((base_pos + 0u) & p.raw_ring_mask) * 128u + d]);
    float v1 = float(idx_k_raw[uint64_t((base_pos + 1u) & p.raw_ring_mask) * 128u + d]);
    float v2 = float(idx_k_raw[uint64_t((base_pos + 2u) & p.raw_ring_mask) * 128u + d]);
    float v3 = float(idx_k_raw[uint64_t((base_pos + 3u) & p.raw_ring_mask) * 128u + d]);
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

    device half* dst = idx_k_pool + uint64_t(blk) * 128u;
    if (d < 32u) {
        float r0 = tmp[d];
        float r1 = tmp[d + 32u];
        const int4 p3 = pos_3d ? pos_3d[base_pos] : int4(int(base_pos));
        float theta = q4e_imrope_theta(d, p3, p.freq_base);
        float c = cos(theta), s = sin(theta);
        dst[d]       = half(r0 * c - r1 * s);
        dst[d + 32u] = half(r0 * s + r1 * c);
    } else if (d >= 64u) {
        dst[d] = half(tmp[d]);
    }
}

// 12I. Single-Pass Causal GQA Flash Prefill with Fused Sigmoid Gate (seq_len <= 2048 or !has_indexer)
//      Grid: (m_dense, 2, 1), TG: (256, 1, 1) -> 8 GQA heads share 16 KB k_smem/v_smem, zero split_k reduce!
kernel void q4e_flash_prefill_d256_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*      Q       [[buffer(0)]], // [B, 16, 256] FP16
    device const half*      K_cache [[buffer(1)]], // [2, max_seq, 256] FP16
    device const half*      V_cache [[buffer(2)]], // [2, max_seq, 256] FP16
    device const float*     Qfull   [[buffer(3)]], // [B, 16, 512] FP32 (gate at +256)
    device float*           O_out   [[buffer(4)]], // [B, 16, 256] FP32
    constant Q4eAttnParams& p       [[buffer(5)]], // p.seq_len = start_pos
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    constexpr uint32_t HEAD_DIM = 256u;
    constexpr uint32_t TILE_T   = 16u;
    threadgroup half k_smem[TILE_T * HEAD_DIM];
    threadgroup half v_smem[TILE_T * HEAD_DIM];

    const uint32_t q_idx   = tg_id.x;
    const uint32_t kv_head = tg_id.y;
    const uint32_t head_id = kv_head * 8u + sg_id;
    const uint32_t seq_len = p.seq_len + q_idx + 1u;
    const uint32_t d_off   = lane * 8u;

    const float scale_log2e = p.scale * 1.4426950408889634f;
    device const half* q_ptr = Q + uint64_t(q_idx) * 4096u + uint64_t(head_id) * HEAD_DIM + d_off;
    float4 q0 = float4(*(device const half4*)(q_ptr))      * scale_log2e;
    float4 q1 = float4(*(device const half4*)(q_ptr + 4u)) * scale_log2e;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_i = -1e30f, l_i = 0.0f;

    const uint64_t kv_base = uint64_t(kv_head) * p.max_seq * HEAD_DIM;
    for (uint32_t t0 = 0u; t0 < seq_len; t0 += TILE_T) {
        const uint32_t cur_t = min(TILE_T, seq_len - t0);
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

        for (uint32_t lt = 0u; lt < cur_t; ++lt) {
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

    const float inv_l = 1.0f / max(l_i, 1e-12f);
    device const float* g_ptr = Qfull + uint64_t(q_idx) * 8192u + uint64_t(head_id) * 512u + 256u + d_off;
    float4 g0 = 1.0f / (1.0f + exp(-(*(device const float4*)(g_ptr))));
    float4 g1 = 1.0f / (1.0f + exp(-(*(device const float4*)(g_ptr + 4u))));
    device float* o_ptr = O_out + uint64_t(q_idx) * 4096u + uint64_t(head_id) * HEAD_DIM + d_off;
    *(device float4*)(o_ptr)      = (o0 * inv_l) * g0;
    *(device float4*)(o_ptr + 4u) = (o1 * inv_l) * g1;
}

// 12J. Sub-Batched QSA Indexer Q RMSNorm + IMRoPE (Grid: (4, sub_B, 1), TG: (128, 1, 1))
kernel void q4e_idx_q_norm_rope_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*      q_in     [[buffer(0)]], // [sub_B, 4, 128]
    device const float*      q_norm_w [[buffer(1)]], // [128]
    device float*            q_rot    [[buffer(2)]], // [sub_B, 4, 128]
    constant Q4eIdxMbParams& p        [[buffer(3)]],
    device const int4* pos_3d [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  d     [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t h = tg_id.x;
    const uint32_t m = tg_id.y;
    if (h >= 4u || m >= p.B) return;

    threadgroup float sg_ss[4];
    threadgroup float tmp[128];

    const uint32_t cur_pos = p.start_pos + m;
    const float v = q_in[uint64_t(m) * 512u + h * 128u + d];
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

    device float* dst = q_rot + uint64_t(m) * 512u + h * 128u;
    if (d < 32u) {
        float r0 = tmp[d];
        float r1 = tmp[d + 32u];
        const int4 p3 = pos_3d ? pos_3d[cur_pos] : int4(int(cur_pos));
        float theta = q4e_imrope_theta(d, p3, p.freq_base);
        float c = cos(theta), s = sin(theta);
        dst[d]       = r0 * c - r1 * s;
        dst[d + 32u] = r0 * s + r1 * c;
    } else if (d >= 64u) {
        dst[d] = tmp[d];
    }
}

// 12K. Sub-Batched QSA Block-4 Scoring (Grid: ((max_n_pool + 3) / 4, sub_B, 1), TG: (128, 1, 1))
kernel void q4e_idx_score_blocks_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*      q_rot      [[buffer(0)]], // [sub_B, 4, 128]
    device const half*       idx_k_pool [[buffer(1)]], // [max_seq / 4, 128]
    device float*            scores     [[buffer(2)]], // [sub_B, scores_stride]
    constant Q4eIdxMbParams& p          [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    const uint32_t b = tg_id.x * 4u + sg_id;
    const uint32_t m = tg_id.y;
    if (m >= p.B) return;
    const uint32_t n_pool_m = (p.start_pos + m + 1u) >> 2;
    if (b >= n_pool_m) return;

    const float4 kf = float4(*(device const half4*)(idx_k_pool + uint64_t(b) * 128u + lane * 4u));
    device const float* qm = q_rot + uint64_t(m) * 512u;
    float total = 0.0f;
    #pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        float4 qf = *(device const float4*)(qm + h * 128u + lane * 4u);
        float d = simd_sum(dot(qf, kf));
        total += max(0.0f, d);
    }
    if (lane == 0u) {
        scores[uint64_t(m) * p.scores_stride + b] = total * 0.08838834764831845f;
    }
}

// 12L. Sub-Batched Exact 4-Pass 256-Bin Radix Top-512 Selector (Grid: (sub_B, 1, 1), TG: (256, 1, 1))
kernel void q4e_idx_topk_select_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float*      scores_all  [[buffer(0)]], // [sub_B, scores_stride]
    device uint32_t*         sel_pos_all [[buffer(1)]], // [sub_B, 2056]
    constant Q4eIdxMbParams& p           [[buffer(2)]],
    uint m   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    if (m >= p.B) return;

    threadgroup atomic_uint hist[256];
    threadgroup uint32_t    tg_prefix;
    threadgroup uint32_t    tg_need;
    threadgroup atomic_uint tg_out_cnt;
    threadgroup atomic_uint tg_tie_taken;

    const uint32_t seq_len = p.start_pos + m + 1u;
    const uint32_t n_pool  = seq_len >> 2;
    const uint32_t k_sel   = min(512u, n_pool);
    device const float* scores = scores_all + uint64_t(m) * p.scores_stride;
    device uint32_t*    sel_pos = sel_pos_all + uint64_t(m) * 2056u;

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

    const uint32_t tail = seq_len & 3u;
    if (tid < tail) {
        sel_pos[k_sel * 4u + tid] = (n_pool << 2) + tid;
    }
}

// 12M. Single-Pass Sub-Batched QSA Sparse GQA Prefill with Fused Sigmoid Gate (seq_len > 2048)
//      Grid: (sub_B, 2, 1), TG: (256, 1, 1) -> Q, Qfull, O_out bound at q_off byte offset!
kernel void q4e_flash_prefill_d256_qsa_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const half*      Q           [[buffer(0)]], // [sub_B, 16, 256] FP16
    device const half*      K_cache     [[buffer(1)]], // [2, max_seq, 256] FP16
    device const half*      V_cache     [[buffer(2)]], // [2, max_seq, 256] FP16
    device const float*     Qfull       [[buffer(3)]], // [sub_B, 16, 512] FP32
    device const uint32_t*  sel_pos_all [[buffer(4)]], // [sub_B, 2056]
    device float*           O_out       [[buffer(5)]], // [sub_B, 16, 256] FP32
    constant Q4eAttnParams& p           [[buffer(6)]], // p.seq_len = start_pos + q_off
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    if (trap && trap->tripped != 0u) return;
    constexpr uint32_t HEAD_DIM = 256u;
    constexpr uint32_t TILE_T   = 8u;
    threadgroup half k_smem[TILE_T * HEAD_DIM];
    threadgroup half v_smem[TILE_T * HEAD_DIM];

    const uint32_t q_idx   = tg_id.x;
    const uint32_t kv_head = tg_id.y;
    const uint32_t head_id = kv_head * 8u + sg_id;
    const uint32_t seq_len = p.seq_len + q_idx + 1u;
    const uint32_t n_sel   = 2048u + (seq_len & 3u);
    const uint32_t d_off   = lane * 8u;

    device const uint32_t* sel_pos = sel_pos_all + uint64_t(q_idx) * 2056u;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    device const half* q_ptr = Q + uint64_t(q_idx) * 4096u + uint64_t(head_id) * HEAD_DIM + d_off;
    float4 q0 = float4(*(device const half4*)(q_ptr))      * scale_log2e;
    float4 q1 = float4(*(device const half4*)(q_ptr + 4u)) * scale_log2e;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_i = -1e30f, l_i = 0.0f;

    const uint64_t kv_base = uint64_t(kv_head) * p.max_seq * HEAD_DIM;
    for (uint32_t t0 = 0u; t0 < n_sel; t0 += TILE_T) {
        const uint32_t cur_t = min(TILE_T, n_sel - t0);
        for (uint32_t idx = tid * 4u; idx < TILE_T * HEAD_DIM; idx += 256u * 4u) {
            uint32_t lt = idx >> 8;
            uint32_t ld = idx & 255u;
            if (lt < cur_t) {
                uint32_t tok_pos = sel_pos[t0 + lt];
                if (tok_pos == 0xFFFFFFFFu) continue;
                uint64_t goff = kv_base + uint64_t(tok_pos) * HEAD_DIM + ld;
                *(threadgroup half4*)(k_smem + idx) = *(device const half4*)(K_cache + goff);
                *(threadgroup half4*)(v_smem + idx) = *(device const half4*)(V_cache + goff);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t lt = 0u; lt < cur_t; ++lt) {
            if (sel_pos[t0 + lt] == 0xFFFFFFFFu) continue;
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

    const float inv_l = 1.0f / max(l_i, 1e-12f);
    device const float* g_ptr = Qfull + uint64_t(q_idx) * 8192u + uint64_t(head_id) * 512u + 256u + d_off;
    float4 g0 = 1.0f / (1.0f + exp(-(*(device const float4*)(g_ptr))));
    float4 g1 = 1.0f / (1.0f + exp(-(*(device const float4*)(g_ptr + 4u))));
    device float* o_ptr = O_out + uint64_t(q_idx) * 4096u + uint64_t(head_id) * HEAD_DIM + d_off;
    *(device float4*)(o_ptr)      = (o0 * inv_l) * g0;
    *(device float4*)(o_ptr + 4u) = (o1 * inv_l) * g1;
}

// Only completed blocks participate. A partial block spanning the batch
// boundary becomes readable from the hot ring when its fourth token arrives.
inline void q4e_tiered_select(device const float* scores, device uint32_t* sel_pos,
                              device const ushort* map, device uint32_t* want_blks,
                              uint first, uint seq_len, bool global_top, uint tid,
                              threadgroup atomic_uint* hist, threadgroup uint& tg_prefix,
                              threadgroup uint& tg_need, threadgroup atomic_uint& tg_out_cnt,
                              threadgroup atomic_uint& tg_tie_taken) {
    const uint n_pool = seq_len >> 2;
    if (tid == 0u) atomic_store_explicit(&tg_out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!global_top) {
        uint count = 0u;
        for (uint b = tid; b < n_pool; b += 256u)
            count += uint(b >= first || map[b] != 0xFFFFu);
        atomic_fetch_add_explicit(&tg_out_cnt, count, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k_sel = min(512u, global_top ? n_pool : atomic_load_explicit(&tg_out_cnt, memory_order_relaxed));
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
            if (!global_top && b < first && map[b] == 0xFFFFu) continue;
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
        if (!global_top && b < first && map[b] == 0xFFFFu) continue;
        uint32_t key = f32_to_ordered_u32(scores[b]);
        bool take = (key > thresh_key);
        if (!take && key == thresh_key) {
            take = (atomic_fetch_add_explicit(&tg_tie_taken, 1u, memory_order_relaxed) < tie_quota);
        }
        if (take) {
            uint32_t slot = atomic_fetch_add_explicit(&tg_out_cnt, 1u, memory_order_relaxed);
            if (slot < k_sel) {
                if (global_top) {
                    want_blks[slot] = b;
                    continue;
                }
                uint32_t base = (b >= first ? (b & 511u) : uint32_t(map[b])) << 2;
                sel_pos[slot * 4u + 0u] = base + 0u;
                sel_pos[slot * 4u + 1u] = base + 1u;
                sel_pos[slot * 4u + 2u] = base + 2u;
                sel_pos[slot * 4u + 3u] = base + 3u;
            }
        }
    }


    if (!global_top) {
        const uint tail = seq_len & 3u;
        if (tid < tail) sel_pos[k_sel * 4u + tid] = ((n_pool << 2) + tid) & 2047u;
        for (uint i = k_sel * 4u + tail + tid; i < 2052u; i += 256u)
            sel_pos[i] = 0xFFFFFFFFu;
    }
}

kernel void q4e_idx_topk_select_tiered(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* scores [[buffer(0)]],
    device uint* sel_pos [[buffer(1)]],
    constant Q4eIdxParams& p [[buffer(2)]],
    device const ushort* map [[buffer(3)]],
    device uint* want_blks [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (trap && trap->tripped != 0u) return;
    threadgroup atomic_uint hist[256], count, ties;
    threadgroup uint prefix, need;
    const uint seq = p.seq_len;
    (void)m;
    if (p.want != 2u)
        q4e_tiered_select(scores, sel_pos, map, want_blks, p.batch_start >> 2, seq, false,
                          tid, hist, prefix, need, count, ties);
    if (p.want) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q4e_tiered_select(scores, sel_pos, map, want_blks, p.batch_start >> 2, seq, true,
                          tid, hist, prefix, need, count, ties);
    }
}

kernel void q4e_idx_topk_select_tiered_mb(
    device const ExpertTrapState* trap [[buffer(30)]],
    device const float* scores [[buffer(0)]],
    device uint* sel_pos [[buffer(1)]],
    constant Q4eIdxMbParams& p [[buffer(2)]],
    device const ushort* map [[buffer(3)]],
    device uint* want_blks [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (trap && trap->tripped != 0u) return;
    threadgroup atomic_uint hist[256], count, ties;
    threadgroup uint prefix, need;
    const uint seq = p.start_pos + m + 1u;
    scores += m * p.scores_stride;
    sel_pos += m * 2056u;
    if (p.want == 2u) want_blks += m * 512u;
    if (p.want != 2u)
        q4e_tiered_select(scores, sel_pos, map, want_blks, p.batch_start >> 2, seq, false,
                          tid, hist, prefix, need, count, ties);
    if (p.want && (p.want == 2u || m + 1u == p.B)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q4e_tiered_select(scores, sel_pos, map, want_blks, p.batch_start >> 2, seq, true,
                          tid, hist, prefix, need, count, ties);
    }
}

#ifdef Q4E_MPP
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
using Q4eMatmul = matmul2d<matmul2d_descriptor(64, 32, 32, false, false, true,
    matmul2d_descriptor::mode::multiply_accumulate), metal::execution_simdgroups<4>>;

template<uint Fmt>
kernel void q4e_mpp(
    device const uchar* raw [[buffer(0)]], device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]], constant Q4eGemmParams& p [[buffer(3)]],
    device const half2* pr [[buffer(4)]], device const ExpertTrapState* trap [[buffer(30)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (trap && trap->tripped) return;
    threadgroup Q4eTileStorage<half, 64 * 32, 32 * 32> storage;
    threadgroup half* w_tile = storage.input.weights;
    threadgroup half* x_tile = storage.input.activations;
    threadgroup float* out = storage.output;
    tensor<threadgroup half, extents<int, 32, 64>, tensor_inline> a(w_tile, extents<int, 32, 64>());
    tensor<threadgroup half, extents<int, 32, 32>, tensor_inline> b(x_tile, extents<int, 32, 32>());
    tensor<threadgroup float, extents<int, 32, 64>, tensor_inline> c(out, extents<int, 32, 64>());
    Q4eMatmul op;
    auto acc = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.f;
    const uint stride = (p.flags & 2) ? 260 : p.K;
    // Two threads per row, each writing four consecutive half4 vectors.
    const uint row = tg.x * 64 + tid / 2, offset = (tid & 1) * 16;
    threadgroup half4* dst = (threadgroup half4*)(w_tile + tid * 16);
    const ulong base = ulong(min(row, p.N - 1)) * p.K;
    for (uint k = 0; k < p.K; k += 32) {
        if (row >= p.N) {
            dst[0] = dst[1] = dst[2] = dst[3] = half4(0);
        } else if (Fmt == 15) {
            const half2 scale = pr[(base + k) / 32];
            device const uint* words = (device const uint*)raw + (base + k + offset) / 8;
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                const uint4 bits = uint4(words[j]) >> uint4(0, 4, 8, 12);
                dst[2*j] = half4(fma(float4(bits & 15u), float(scale.x), float(scale.y)));
                dst[2*j+1] = half4(fma(float4((bits >> 16) & 15u), float(scale.x), float(scale.y)));
            }
        } else if (Fmt == 0) {
            device const auto& blk = ((device const block_q4_K_raw*)raw)[(base+k)/256];
            const uint sub = (k >> 5) & 7;
            float sc, mn;
            get_scale_min_k4(sub, blk.scales, sc, mn);
            const float ds = float(blk.d) * sc, dm = float(blk.dmin) * mn;
            device const uint* words = (device const uint*)(blk.qs + (sub >> 1)*32 + offset);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint bits = (words[j] >> (4*(sub & 1))) & 0x0f0f0f0fu;
                dst[j] = half4(fma(float4(as_type<uchar4>(bits)), ds, -dm));
            }
        } else {
            static_assert(Fmt == 0 || Fmt == 2 || Fmt == 15, "Unsupported MPP format");
            device const auto& blk = ((device const block_q6_K_raw*)raw)[(base+k)/256];
            const uint h = (k >> 7) & 1, q = (k >> 5) & 3;
            const float ds = float(blk.d) * float(blk.scales[h*8 + q*2 + (tid & 1)]);
            // 210-byte blocks require packed loads even for aligned tile offsets.
            device const packed_uchar4* lo = (device const packed_uchar4*)(blk.ql + h*64 + (q&1)*32 + offset);
            device const packed_uchar4* hi = (device const packed_uchar4*)(blk.qh + h*32 + offset);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint4 l = (uint4(uchar4(lo[j])) >> ((q >> 1)*4)) & 15u;
                const uint4 u = (uint4(uchar4(hi[j])) >> (q*2)) & 3u;
                dst[j] = half4(float4(int4(l | (u << 4)) - 32) * ds);
            }
        }
        for (uint i = tid; i < 1024; i += 128) {
            const uint m = tg.y * 32 + i % 32;
            x_tile[i] = m < p.B ? half(x[ulong(m) * stride + k + i / 32]) : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(a, b, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc.store(c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 2048; i += 128) {
        const uint n = tg.x * 64 + i / 32, m = tg.y * 32 + i % 32;
        if (n < p.N && m < p.B) {
            const float v = out[i] * p.scale;
            y[ulong(m) * p.N + n] = ((p.flags & 1) && n < 256) ? v / (1.f + exp(-v)) : v;
        }
    }
}
#define Q4E_MPP_KERNEL(FMT, NAME) \
    template [[host_name(NAME)]] kernel void q4e_mpp<FMT>(device const uchar*, device const float*, \
        device float*, constant Q4eGemmParams&, device const half2*, device const ExpertTrapState*, uint2, uint);
Q4E_MPP_KERNEL(0, "q4e_mpp_q4k")
Q4E_MPP_KERNEL(2, "q4e_mpp_q6k")
Q4E_MPP_KERNEL(15, "q4e_mpp_q4_32")
#endif

// One SIMD group per (token, output row), including partial N and B tiles.
kernel void q4e_gemm_quant_mb(
    device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]], constant Q4eGemmParams& p [[buffer(3)]],
    constant uint& fmt [[buffer(4)]], device const ExpertTrapState* trap [[buffer(30)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg.x * 4 + sg;
    if ((trap && trap->tripped) || n >= p.N || tg.y >= p.B) return;
    x += ulong(tg.y) * ((p.flags & 2) ? 260 : p.K);
    float sum = 0;
    for (uint k = lane; k < p.K; k += 32)
        sum = fma(q4e_embed_elem(w, fmt, n, p.K, k), x[k], sum);
    const float v = simd_sum(sum) * p.scale;
    if (!lane) y[ulong(tg.y) * p.N + n] = ((p.flags & 1) && n < 256) ? v / (1.f + exp(-v)) : v;
}

struct alignas(8) SoftExpertEntry {
    uint slot;
    ushort is_cold_q2;
    uchar gu_fmt, down_fmt;
};
static_assert(sizeof(SoftExpertEntry) == 8, "SoftMoE ABI");
struct Q4ePoolParams { uint dual, gu, down, shared_gu, shared_down; };

// A native-only schedule already contains physical indices. In dual mode only
// routed keys address the logical table, and key 256 represents expert 255.
inline SoftExpertEntry q4e_entry(uint key, constant Q4ePoolParams& p,
                                device const SoftExpertEntry* soft_entries) {
    if (!key) return {0, 0, uchar(p.shared_gu), uchar(p.shared_down)};
    if (p.dual) return soft_entries[key - 1];
    return {key - 1, 0, uchar(p.gu), uchar(p.down)};
}

inline uint q4e_ts(uint4 group, uint i) {
    return (group[1 + i / 2] >> (16 * (i & 1))) & 0xffffu;
}

// Q2_K maps each SIMD lane to four columns in each of two 16-column groups.
struct PoolInput {
    float4 lo, hi;
    float sum_lo, sum_hi;
};
struct PoolAffine {
    float dl, ml, dh, mh;
    float4 lo, hi;
};

inline PoolAffine unpack_q2k_blk(device const block_q2_K_raw* b, uint lane) {
    const uint h = lane >> 4, j = (lane >> 2) & 3, l4 = (lane & 3) * 4;
    const uint sc = h * 8 + j * 2;
    const uint a = b->scales[sc], c = b->scales[sc+1];
    device const uint* words = (device const uint*)(b->qs + h * 32 + l4);
    const uint4 shifts = uint4(0, 8, 16, 24) + 2*j;
    return {float(b->d) * (a & 15), float(b->dmin) * (a >> 4),
            float(b->d) * (c & 15), float(b->dmin) * (c >> 4),
            float4((uint4(words[0]) >> shifts) & 3u),
            float4((uint4(words[4]) >> shifts) & 3u)};
}

inline float eval_q2k_regs(PoolAffine w, PoolInput x) {
    return fma(w.dl, dot(w.lo, x.lo), -w.ml * x.sum_lo) +
           fma(w.dh, dot(w.hi, x.hi), -w.mh * x.sum_hi);
}

inline float dot_q2k_blk(device const block_q2_K_raw* b, uint lane, PoolInput x) {
    return eval_q2k_regs(unpack_q2k_blk(b, lane), x);
}

// Each accumulator holds one output row across up to four scheduled tokens.
// Gate rows are [gate0, gate1, up0, up1]. Decode down uses four adjacent rows.
struct PoolSums { float4 row[4]; };

template<uint F, bool Gate, bool Batch>
inline PoolSums pool_tile(device const uchar* w, device const uchar* up, uint row,
                          device const float* x, uint4 rows, uint count, uint lane) {
    constexpr uint K = Gate ? 2048 : 512;
    constexpr uint R = Gate || !Batch ? 4 : 2;
    constexpr uint M = Batch ? 4 : 1;
    const uint pair = lane >> 3, l4 = (lane & 7) * 4;
    PoolSums sums = {};
    for (uint bi = 0; bi < K/256; ++bi) {
        PoolInput inputs[M];
        #pragma unroll
        for (uint t = 0; t < M; ++t) {
            if (Batch && t >= count) continue;
            device const float* src = x + rows[t]*K + bi*256;
            if (F == 2) {
                src += lane;
                inputs[t].lo = float4(src[0], src[32], src[64], src[96]);
                inputs[t].hi = float4(src[128], src[160], src[192], src[224]);
            } else {
                const uint col = F == 11 ? (lane >> 4)*128 + ((lane >> 2)&3)*32 + (lane&3)*4
                                         : pair*(F == 3 ? 32 : 64) + l4;
                const uint gap = F == 11 ? 16 : (F == 3 ? 128 : 32);
                const float4 a = *(device const float4*)(src + col);
                const float4 b = *(device const float4*)(src + col + gap);
                inputs[t] = {a, b, a.x+a.y+a.z+a.w, b.x+b.y+b.z+b.w};
            }
        }
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            device const uchar* ptr = Gate && r >= 2 ? up : w;
            const ulong idx = ulong(row + (Gate ? r%2 : r)) * (K/256) + bi;
            device const auto* q2 = (device const block_q2_K_raw*)ptr;
            device const auto* q4 = (device const block_q4_K_raw*)ptr;
            device const auto* q5 = (device const block_q5_K_raw*)ptr;
            device const auto* q6 = (device const block_q6_K_raw*)ptr;
            if (F == 3) {
                // Eight 32-value blocks per K step, four blocks per SIMD pass.
                #pragma unroll
                for (uint j = 0; j < 2; ++j) {
                    device const auto* b = (device const block_q8_0_raw*)ptr + idx*8 + j*4 + pair;
                    if (!Batch) {
                        sums.row[r].x += dot_q8_0_4(b, l4, j ? inputs[0].hi : inputs[0].lo);
                    } else {
                        const float4 q = float4(char4(*(device const packed_char4*)(b->qs + l4)));
                        const float d = float(b->d);
                        #pragma unroll
                        for (uint t = 0; t < M; ++t)
                            if (t < count) sums.row[r][t] += d * dot(q, j ? inputs[t].hi : inputs[t].lo);
                    }
                }
            } else if (!Batch) {
                const PoolInput v = inputs[0];
                const float4 a = v.lo, b = v.hi;
                if (F == 11) sums.row[r].x += dot_q2k_blk(q2+idx, lane, v);
                if (F == 0) sums.row[r].x += dot_q4k_blk(q4+idx, lane, pair, a,b,v.sum_lo,v.sum_hi);
                if (F == 1) sums.row[r].x += dot_q5k_blk(q5+idx, lane, pair, l4, a,b,v.sum_lo,v.sum_hi);
                if (F == 2) sums.row[r].x += dot_q6k_blk(q6+idx, lane, lane>>4, a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w);
            } else if (F == 2) {
                float d,w0,w1,w2,w3,w4,w5,w6,w7;
                unpack_q6k_blk(q6+idx, lane, lane>>4, d,w0,w1,w2,w3,w4,w5,w6,w7);
                #pragma unroll
                for (uint t = 0; t < M; ++t) {
                    if (t >= count) continue;
                    const float4 a = inputs[t].lo, b = inputs[t].hi;
                    sums.row[r][t] += eval_q6k_regs(d,w0,w1,w2,w3,w4,w5,w6,w7,
                                                    a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w);
                }
            } else {
                PoolAffine v;
                if (F == 11) v = unpack_q2k_blk(q2+idx, lane);
                if (F == 0) unpack_q4k_blk(q4+idx, lane, pair, v.dl,v.ml,v.dh,v.mh,v.lo,v.hi);
                if (F == 1) unpack_q5k_blk(q5+idx, lane, pair, l4, v.dl,v.ml,v.dh,v.mh,v.lo,v.hi);
                #pragma unroll
                for (uint t = 0; t < M; ++t) {
                    if (t >= count) continue;
                    const PoolInput a = inputs[t];
                    sums.row[r][t] += F == 11 ? eval_q2k_regs(v, a) :
                        eval_q4k_regs(v.dl,v.ml,v.dh,v.mh,v.lo,v.hi,a.lo,a.hi,a.sum_lo,a.sum_hi);
                }
            }
        }
    }
    return sums;
}

template<bool Gate, bool Batch>
inline PoolSums pool_dot(uint fmt, device const uchar* w, device const uchar* up, uint row,
                         device const float* x, uint4 rows, uint count, uint lane) {
    switch (fmt) {
        case 11: return pool_tile<11,Gate,Batch>(w,up,row,x,rows,count,lane);
        case 0: return pool_tile<0,Gate,Batch>(w,up,row,x,rows,count,lane);
        case 1: return pool_tile<1,Gate,Batch>(w,up,row,x,rows,count,lane);
        case 2: return pool_tile<2,Gate,Batch>(w,up,row,x,rows,count,lane);
        case 3: return pool_tile<3,Gate,Batch>(w,up,row,x,rows,count,lane);
    }
    constexpr uint K = Gate ? 2048 : 512;
    PoolSums sums = {};
    for (uint k = lane; k < K; k += 32) {
        for (uint r = 0; r < (Gate || !Batch ? 4u : 2u); ++r) {
            const float v = q4e_embed_elem(Gate && r >= 2 ? up : w, fmt, row + (Gate ? r%2 : r), K, k);
            for (uint t = 0; t < count; ++t) sums.row[r][t] += v * x[rows[t]*K+k];
        }
    }
    return sums;
}

// Reuse each dequantized weight for up to four tokens of the same expert.
template<bool Batch>
kernel void q4e_pool_gate(
    device const float* x [[buffer(0)]], device const uchar* gate [[buffer(1)]],
    device const uchar* up [[buffer(2)]], device const uchar* shared_gate [[buffer(3)]],
    device const uchar* shared_up [[buffer(4)]], device const uint* ids [[buffer(5)]],
    device float* act [[buffer(6)]], constant Q4ePoolParams& p [[buffer(7)]],
    device const SoftExpertEntry* soft_entries [[buffer(8)]],
    device const uchar* cold_gate [[buffer(9)]], device const uchar* cold_up [[buffer(10)]],
    device const ExpertTrapState* trap [[buffer(30)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (trap && trap->tripped) return;
    const uint4 group = Batch ? ((device const uint4*)ids)[tg.y]
        : uint4(65536u | (tg.y == 8 ? 0u : ids[tg.y] + 1u), tg.y, 0, 0);
    const uint count = group.x >> 16, key = group.x & 0xffffu;
    if (!count) return;
    const auto e = q4e_entry(key, p, soft_entries);
    gate = !key ? shared_gate : (e.is_cold_q2 ? cold_gate : gate);
    up = !key ? shared_up : (e.is_cold_q2 ? cold_up : up);
    const uint row = tg.x * 4 + sg * 2;
    uint4 rows(0);
    for (uint t = 0; t < count; ++t) rows[t] = q4e_ts(group, t) >> 4;
    const auto sums = pool_dot<true,Batch>(e.gu_fmt, gate, up, e.slot*512 + row, x, rows, count, lane);
    for (uint t = 0; t < count; ++t) {
        const uint dst = (rows[t]*9 + (q4e_ts(group,t) & 15))*512 + row;
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const float a = simd_sum(sums.row[r][t]), b = simd_sum(sums.row[r+2][t]);
            if (!lane) act[dst+r] = a / (1.f + exp(-a)) * b;
        }
    }
}

template<bool Batch>
kernel void q4e_pool_down(
    device const float* act [[buffer(0)]], device const uchar* down [[buffer(1)]],
    device const uchar* shared_down [[buffer(2)]], device const uint* ids [[buffer(3)]],
    device const float* weights [[buffer(4)]], device const float* shared_weight [[buffer(5)]],
    device float* y [[buffer(6)]], constant Q4ePoolParams& p [[buffer(7)]],
    device const SoftExpertEntry* soft_entries [[buffer(8)]], device const uchar* cold_down [[buffer(9)]],
    device const ExpertTrapState* trap [[buffer(30)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (trap && trap->tripped) return;
    const uint row = (tg.x * 2 + sg) * (Batch ? 2 : 4);
    float4 result(0);
    for (uint slot = 0; slot < (Batch ? 1u : 9u); ++slot) {
        const uint4 group = Batch ? ((device const uint4*)ids)[tg.y]
            : uint4(65536u | (slot == 8 ? 0u : ids[slot] + 1u), slot, 0, 0);
        const uint count = group.x >> 16, key = group.x & 0xffffu;
        if (!count) return;
        const auto e = q4e_entry(key, p, soft_entries);
        device const uchar* w = !key ? shared_down : (e.is_cold_q2 ? cold_down : down);
        uint4 rows(0);
        for (uint i = 0; i < count; ++i) {
            const uint ts = q4e_ts(group, i);
            rows[i] = (ts >> 4) * 9 + (ts & 15);
        }
        const auto sums = pool_dot<false,Batch>(e.down_fmt, w, w, e.slot*2048 + row, act, rows, count, lane);
        if (Batch) {
            for (uint i = 0; i < count; ++i) {
                const float a = simd_sum(sums.row[0][i]), b = simd_sum(sums.row[1][i]);
                if (!lane) *(device float2*)(y + rows[i]*2048 + row) = float2(a, b);
            }
        } else {
            const float scale = key ? weights[slot] : shared_weight[0];
            result = fma(float4(scale), float4(sums.row[0].x, sums.row[1].x, sums.row[2].x, sums.row[3].x), result);
        }
    }
    if (!Batch) {
        result = simd_sum(result);
        if (!lane) *(device float4*)(y + row) = result;
    }
}
#define Q4E_POOL(BATCH, GU, DOWN) \
    template [[host_name(GU)]] kernel void q4e_pool_gate<BATCH>(device const float*, device const uchar*, \
        device const uchar*, device const uchar*, device const uchar*, device const uint*, device float*, \
        constant Q4ePoolParams&, device const SoftExpertEntry*, device const uchar*, device const uchar*, \
        device const ExpertTrapState*, uint2, uint, uint); \
    template [[host_name(DOWN)]] kernel void q4e_pool_down<BATCH>(device const float*, device const uchar*, \
        device const uchar*, device const uint*, device const float*, device const float*, device float*, \
        constant Q4ePoolParams&, device const SoftExpertEntry*, device const uchar*, \
        device const ExpertTrapState*, uint2, uint, uint);
Q4E_POOL(false, "q4e_moe_gate_up_soft", "q4e_moe_down_reduce_soft")
Q4E_POOL(true, "q4e_moe_gate_up_soft_slc_mb", "q4e_moe_down_soft_grp_mb")

// Each lane owns eight consecutive columns. Packed loads preserve the two-byte
// alignment of successive Q6_K and Q8_0 blocks.
inline void q4e_pool_unpack8(device const uchar* raw, uint fmt, uint row, uint K,
                             uint bi, uint sub, uint col, thread float4& lo, thread float4& hi) {
    const ulong block = ulong(row) * (K >> 8) + bi;
    const uint h = sub >> 2, j = sub & 3;
    const uint sc = h * 8 + 2 * j + (col >> 4);
    uchar4 a, b;
    float scale, bias;
    if (fmt == 11) {
        device const auto& w = ((device const block_q2_K_raw*)raw)[block];
        const uint s = w.scales[sc];
        scale = float(w.d) * (s & 15);
        bias = -float(w.dmin) * (s >> 4);
        device const uchar* q = w.qs + h * 32 + col;
        a = (*(device const uchar4*)q >> (2*j)) & 3;
        b = (*(device const uchar4*)(q+4) >> (2*j)) & 3;
    } else if (fmt <= 1) {
        device const uchar* base = raw + block * (fmt ? sizeof(block_q5_K_raw) : sizeof(block_q4_K_raw));
        float s, m;
        get_scale_min_k4(sub, base + 4, s, m);
        scale = float(((device const half*)base)[0]) * s;
        bias = -float(((device const half*)base)[1]) * m;
        device const uchar* q = base + 16 + (fmt ? 32 : 0) + (sub >> 1)*32 + col;
        const uint shift = 4*(sub & 1);
        a = (*(device const uchar4*)q >> shift) & 15;
        b = (*(device const uchar4*)(q+4) >> shift) & 15;
        if (fmt) {
            device const uchar* high = base + 16 + col;
            a |= ((*(device const uchar4*)high >> sub) & 1) << 4;
            b |= ((*(device const uchar4*)(high+4) >> sub) & 1) << 4;
        }
    } else if (fmt == 2) {
        device const auto& w = ((device const block_q6_K_raw*)raw)[block];
        scale = float(w.d) * float(w.scales[sc]);
        bias = -32.f * scale;
        device const uchar* q = w.ql + h*64 + (j&1)*32 + col;
        device const uchar* high = w.qh + h*32 + col;
        const uint shift = (j >> 1)*4;
        a = (uchar4(*(device const packed_uchar4*)q) >> shift) & 15;
        b = (uchar4(*(device const packed_uchar4*)(q+4)) >> shift) & 15;
        a |= ((uchar4(*(device const packed_uchar4*)high) >> (2*j)) & 3) << 4;
        b |= ((uchar4(*(device const packed_uchar4*)(high+4)) >> (2*j)) & 3) << 4;
    } else if (fmt == 3) {
        device const auto& w = ((device const block_q8_0_raw*)raw)[block*8 + sub];
        lo = float4(*(device const packed_char4*)(w.qs+col)) * float(w.d);
        hi = float4(*(device const packed_char4*)(w.qs+col+4)) * float(w.d);
        return;
    } else {
        const uint k = bi*256 + sub*32 + col;
        for (uint i = 0; i < 4; ++i) {
            lo[i] = q4e_embed_elem(raw, fmt, row, K, k+i);
            hi[i] = q4e_embed_elem(raw, fmt, row, K, k+i+4);
        }
        return;
    }
    lo = fma(float4(a), scale, bias);
    hi = fma(float4(b), scale, bias);
}

// Gate and up use the same 32 rows of two matrices. Down uses two
// consecutive 32-row halves of one matrix with the same activation tile.
template<typename T, bool RoundX, bool Gate>
inline void q4e_pool_mma16(device const float* x, device const uchar* w0, device const uchar* w1,
                            device float* out, device const uint* hot_ts, uint4 tile,
                            uint slot, uint fmt, uint2 tg, uint tid, uint sg,
                            threadgroup Q4eTileStorage<T, 64*36, 32*20>& storage,
                            threadgroup uint* ids) {
    constexpr uint K = Gate ? 2048 : 512, N = Gate ? 512 : 2048;
    constexpr uint WS = 36, XS = 20;
    const uint count = tile.x >> 16, base = tg.x * (Gate ? 32 : 64);
    if (tid < count) {
        const uint ts = hot_ts[tile.y + tid];
        ids[tid] = (ts >> 4)*9 + (ts & 15);
    }
    threadgroup T* weights = storage.input.weights;
    threadgroup T* xs = storage.input.activations;
    const uint row = tid >> 2, col = (tid & 3)*8;
    const uint r = slot*N + base + row;
    const uint lb = tid >> 3, lk = (tid & 7)*4;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint t = 0; t < 2; ++t)
            acc[i][t] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint id = lb < count ? ids[lb] : 0;
    x += ulong(Gate ? id/9 : id)*K + lk;
    for (uint bi = 0; bi < K/256; ++bi) {
        for (uint sub = 0; sub < 8; ++sub) {
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                float4 lo, hi;
                q4e_pool_unpack8(i ? w1 : w0, fmt, r + (Gate ? 0 : i*32), K, bi, sub, col, lo, hi);
                threadgroup auto* dst = (threadgroup vec<T,4>*)(weights + (row+i*32)*WS + col);
                dst[0] = vec<T,4>(lo);
                dst[1] = vec<T,4>(hi);
            }
            const float4 v = lb < count ? *(device const float4*)(x + bi*256 + sub*32) : float4(0);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) xs[(lk+i)*XS+lb] = q4e_activation<T,RoundX>(v[i]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k = 0; k < 32; k += 8) {
                simdgroup_matrix<T,8,8> w[2], xv;
                simdgroup_load(w[0], weights + sg*8*WS + k, WS);
                simdgroup_load(w[1], weights + (sg*8+32)*WS + k, WS);
                #pragma unroll
                for (uint t = 0; t < 2; ++t) {
                    if (t*8 >= count) continue;
                    simdgroup_load(xv, xs + k*XS + t*8, XS);
                    simdgroup_multiply_accumulate(acc[0][t], w[0], xv, acc[0][t]);
                    simdgroup_multiply_accumulate(acc[1][t], w[1], xv, acc[1][t]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup float* result = storage.output;
    for (uint i = 0; i < 2; ++i)
        for (uint t = 0; t*8 < count; ++t)
            simdgroup_store(acc[i][t], result + (sg*8+i*32)*WS + t*8, WS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < (Gate ? 512u : 1024u); idx += 128) {
        const uint b = idx & 15, lr = idx >> 4;
        if (b >= count) continue;
        const float a = result[lr*WS+b];
        out[ids[b]*N + base + lr] = Gate ? a/(1.f + exp(-a))*result[(lr+32)*WS+b] : a;
    }
}

template<typename T, bool RoundX>
kernel void q4e_pool_gate_mma16(
    device const float* x [[buffer(0)]], device const uchar* gate [[buffer(1)]],
    device const uchar* up [[buffer(2)]], device const uchar* shared_gate [[buffer(3)]],
    device const uchar* shared_up [[buffer(4)]], device const uint4* hot_tiles [[buffer(5)]],
    device float* act [[buffer(6)]], constant Q4ePoolParams& p [[buffer(7)]],
    device const SoftExpertEntry* soft_entries [[buffer(8)]],
    device const uchar* cold_gate [[buffer(9)]], device const uchar* cold_up [[buffer(10)]],
    device const uint* hot_ts [[buffer(11)]], device const ExpertTrapState* trap [[buffer(30)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (trap && trap->tripped) return;
    const uint4 tile = hot_tiles[tg_id.y];
    if (!(tile.x >> 16)) return;
    const uint eid_key = tile.x & 0xffffu;
    const auto e = q4e_entry(eid_key, p, soft_entries);
    gate = !eid_key ? shared_gate : (e.is_cold_q2 ? cold_gate : gate);
    up = !eid_key ? shared_up : (e.is_cold_q2 ? cold_up : up);
    threadgroup Q4eTileStorage<T,64*36,32*20> storage;
    threadgroup uint ids[16];
    q4e_pool_mma16<T,RoundX,true>(x, gate, up, act, hot_ts, tile, e.slot, e.gu_fmt,
                                  tg_id, tid, sg, storage, ids);
}

template<typename T, bool RoundX>
kernel void q4e_pool_down_mma16(
    device const float* act [[buffer(0)]], device const uchar* down [[buffer(1)]],
    device const uchar* shared_down [[buffer(2)]], device const uint4* hot_tiles [[buffer(3)]],
    device const uint* hot_ts [[buffer(4)]], device float* out [[buffer(6)]],
    constant Q4ePoolParams& p [[buffer(7)]], device const SoftExpertEntry* soft_entries [[buffer(8)]],
    device const uchar* cold_down [[buffer(9)]], device const ExpertTrapState* trap [[buffer(30)]],
    uint2 tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (trap && trap->tripped) return;
    const uint4 tile = hot_tiles[tg_id.y];
    if (!(tile.x >> 16)) return;
    const uint eid_key = tile.x & 0xffffu;
    const auto e = q4e_entry(eid_key, p, soft_entries);
    down = !eid_key ? shared_down : (e.is_cold_q2 ? cold_down : down);
    threadgroup Q4eTileStorage<T,64*36,32*20> storage;
    threadgroup uint ids[16];
    q4e_pool_mma16<T,RoundX,false>(act, down, down, out, hot_ts, tile, e.slot, e.down_fmt,
                                   tg_id, tid, sg, storage, ids);
}

#define Q4E_POOL_MMA16(T, ROUND, SUFFIX) \
    template [[host_name("q4e_moe_gate_up_soft_mma16" SUFFIX)]] kernel void q4e_pool_gate_mma16<T,ROUND>( \
        device const float*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, \
        device const uint4*, device float*, constant Q4ePoolParams&, device const SoftExpertEntry*, \
        device const uchar*, device const uchar*, device const uint*, device const ExpertTrapState*, uint2, uint, uint); \
    template [[host_name("q4e_moe_down_soft_mma16" SUFFIX)]] kernel void q4e_pool_down_mma16<T,ROUND>( \
        device const float*, device const uchar*, device const uchar*, device const uint4*, device const uint*, \
        device float*, constant Q4ePoolParams&, device const SoftExpertEntry*, device const uchar*, \
        device const ExpertTrapState*, uint2, uint, uint);
Q4E_POOL_MMA16(float, false, "_mb")
Q4E_POOL_MMA16(float, true, "_fp16act_mb")
Q4E_POOL_MMA16(half, true, "_fp16smem_mb")
#undef Q4E_POOL_MMA16
