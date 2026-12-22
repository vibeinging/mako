#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "md_dflash2.h"
#include "md_gguf.h"

namespace mdock {
namespace dflash2_test_bridge {
struct MetalCtx;
struct BufHandle;
MetalCtx* create_metal_ctx(std::string& err);
void destroy_metal_ctx(MetalCtx* ctx);
BufHandle* create_shared_buf(MetalCtx* ctx, const void* data, size_t bytes);
void destroy_buf(BufHandle* h);
bool load_drafter(DFlash2Drafter& d,
                  const std::string& gguf_path,
                  const DFlash2LoadOptions& opts,
                  MetalCtx* ctx,
                  BufHandle* tok_embd_buf,
                  size_t tok_embd_off,
                  const uint8_t* lm_head_ptr,
                  GgmlType lm_head_type,
                  uint32_t vocab_size,
                  int32_t mask_token_id_override,
                  std::string& err,
                  GgmlType tok_embd_type = GgmlType::Q4_K);
bool run_inject_only(DFlash2Drafter& d,
                     MetalCtx* ctx,
                     BufHandle* taps_buf,
                     size_t taps_off,
                     uint32_t start_pos,
                     uint32_t count,
                     std::string& err);
bool run_draft(DFlash2Drafter& d,
               BufHandle* pending_taps_buf,
               size_t pending_taps_off,
               uint32_t inject_start_pos,
               uint32_t inject_count,
               int32_t anchor_token_id,
               uint32_t anchor_pos,
               uint32_t n_draft,
               float temperature,
               std::mt19937* rng,
               std::vector<int32_t>& out_draft_ids,
               std::vector<DFlash2CandidateDist>* out_q,
               std::string& err);
bool get_last_topk_and_gate(const DFlash2Drafter& d,
                            uint32_t n_draft,
                            std::vector<uint32_t>& out_ids,
                            std::vector<float>& out_vals,
                            std::vector<float>& out_gate);
bool get_draft_lm_head_f32(const DFlash2Drafter& d, std::vector<float>& out_w);
}  // namespace dflash2_test_bridge
}  // namespace mdock

namespace {

using f16 = _Float16;
using namespace mdock;

// ============================================================================
// Minimal GGUF v3 Writer + Exact Q4_K / Q6_K Quantizers & Dequantizers
// ============================================================================
struct GgufWriter {
  std::vector<uint8_t> buf;

  template <typename T>
  void put(T v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
  }
  void put_bytes(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    buf.insert(buf.end(), b, b + n);
  }
  void put_str(const std::string& s) {
    put<uint64_t>(s.size());
    put_bytes(s.data(), s.size());
  }
  void kv_str(const std::string& k, const std::string& v) {
    put_str(k); put<uint32_t>(8); put_str(v);
  }
  void kv_u32(const std::string& k, uint32_t v) {
    put_str(k); put<uint32_t>(4); put<uint32_t>(v);
  }
  void kv_f32(const std::string& k, float v) {
    put_str(k); put<uint32_t>(6); put<float>(v);
  }
  void kv_bool(const std::string& k, bool v) {
    put_str(k); put<uint32_t>(7); put<uint8_t>(v ? 1u : 0u);
  }
  void kv_u32_arr(const std::string& k, const std::vector<uint32_t>& arr) {
    put_str(k); put<uint32_t>(9); put<uint32_t>(4); put<uint64_t>(arr.size());
    for (uint32_t v : arr) put<uint32_t>(v);
  }
  void align(size_t a) {
    while (buf.size() % a != 0) buf.push_back(0);
  }
};

struct TensorRec {
  std::string name;
  std::vector<uint64_t> dims;
  GgmlType type;
  std::vector<uint8_t> data;
};

void get_scale_min_k4_ref(uint32_t j, const uint8_t* q, float& sc, float& m) {
  if (j < 4u) {
    sc = float(q[j] & 63u);
    m  = float(q[j + 4u] & 63u);
  } else {
    sc = float((q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4));
    m  = float((q[j + 4u] >> 4)   | ((q[j]      >> 6) << 4));
  }
}

std::vector<uint8_t> quantize_q4_k(const std::vector<float>& vals) {
  const size_t n = vals.size();
  const size_t nb = n / 256u;
  std::vector<uint8_t> out(nb * 144u, 0);
  for (size_t bi = 0; bi < nb; ++bi) {
    const float* src = vals.data() + bi * 256u;
    uint8_t* blk = out.data() + bi * 144u;
    float scales[8], mins[8];
    float max_sc = 0.0f, max_min = 0.0f;
    for (uint32_t g = 0; g < 8u; ++g) {
      float mn = src[g * 32u], mx = src[g * 32u];
      for (uint32_t i = 1; i < 32u; ++i) {
        mn = std::min(mn, src[g * 32u + i]);
        mx = std::max(mx, src[g * 32u + i]);
      }
      mins[g]   = std::max(0.0f, -mn);
      scales[g] = (mx + mins[g]) / 15.0f;
      max_sc    = std::max(max_sc, scales[g]);
      max_min   = std::max(max_min, mins[g]);
    }
    const float d  = (max_sc  > 1e-12f) ? (max_sc  / 63.0f) : 0.0f;
    const float dm = (max_min > 1e-12f) ? (max_min / 63.0f) : 0.0f;
    f16 dh = static_cast<f16>(d);
    f16 dmh = static_cast<f16>(dm);
    std::memcpy(blk, &dh, 2);
    std::memcpy(blk + 2, &dmh, 2);
    const float df  = static_cast<float>(dh);
    const float dmf = static_cast<float>(dmh);

    uint8_t qsc[8], qm[8];
    for (uint32_t g = 0; g < 8u; ++g) {
      qsc[g] = (df > 0.0f)  ? uint8_t(std::clamp(std::round(scales[g] / df),  0.0f, 63.0f)) : 0u;
      qm[g]  = (dmf > 0.0f) ? uint8_t(std::clamp(std::round(mins[g]   / dmf), 0.0f, 63.0f)) : 0u;
    }
    uint8_t* sc_bytes = blk + 4;
    for (uint32_t j = 0; j < 4u; ++j) {
      sc_bytes[j]      = qsc[j] & 63u;
      sc_bytes[j + 4u] = qm[j]  & 63u;
    }
    for (uint32_t j = 4u; j < 8u; ++j) {
      sc_bytes[j + 4u]  = (qsc[j] & 0xFu) | ((qm[j] & 0xFu) << 4);
      sc_bytes[j - 4u] |= ((qsc[j] >> 4) & 3u) << 6;
      sc_bytes[j]      |= ((qm[j]  >> 4) & 3u) << 6;
    }

    uint8_t* qs = blk + 16;
    for (uint32_t pair = 0; pair < 4u; ++pair) {
      const float d1 = df * float(qsc[pair * 2u]);
      const float m1 = dmf * float(qm[pair * 2u]);
      const float d2 = df * float(qsc[pair * 2u + 1u]);
      const float m2 = dmf * float(qm[pair * 2u + 1u]);
      for (uint32_t l = 0; l < 32u; ++l) {
        uint8_t ql = (d1 > 0.0f) ? uint8_t(std::clamp(std::round((src[pair * 64u + l] + m1) / d1), 0.0f, 15.0f)) : 0u;
        uint8_t qh = (d2 > 0.0f) ? uint8_t(std::clamp(std::round((src[pair * 64u + 32u + l] + m2) / d2), 0.0f, 15.0f)) : 0u;
        qs[pair * 32u + l] = uint8_t((ql & 0xFu) | ((qh & 0xFu) << 4));
      }
    }
  }
  return out;
}

std::vector<uint8_t> quantize_q6_k(const std::vector<float>& vals) {
  const size_t n = vals.size();
  const size_t nb = n / 256u;
  std::vector<uint8_t> out(nb * 210u, 0);
  for (size_t bi = 0; bi < nb; ++bi) {
    const float* src = vals.data() + bi * 256u;
    uint8_t* blk = out.data() + bi * 210u;
    float sc_f[16];
    float max_abs_sc = 0.0f;
    for (uint32_t g = 0; g < 16u; ++g) {
      float mx = 0.0f;
      for (uint32_t i = 0; i < 16u; ++i) mx = std::max(mx, std::fabs(src[g * 16u + i]));
      sc_f[g] = mx / 31.0f;
      max_abs_sc = std::max(max_abs_sc, sc_f[g]);
    }
    const float d = (max_abs_sc > 1e-12f) ? (max_abs_sc / 127.0f) : 0.0f;
    f16 dh = static_cast<f16>(d);
    std::memcpy(blk + 208, &dh, 2);
    const float df = static_cast<float>(dh);

    int8_t* sc_i8 = reinterpret_cast<int8_t*>(blk + 192);
    for (uint32_t g = 0; g < 16u; ++g) {
      sc_i8[g] = (df > 0.0f) ? int8_t(std::clamp(std::round(sc_f[g] / df), 1.0f, 127.0f)) : 0;
    }

    uint8_t* ql = blk;
    uint8_t* qh = blk + 128;
    for (uint32_t h = 0; h < 2u; ++h) {
      uint8_t* qlp = ql + h * 64u;
      uint8_t* qhp = qh + h * 32u;
      const int8_t* scp = sc_i8 + h * 8u;
      const float* sp = src + h * 128u;
      for (uint32_t l = 0; l < 32u; ++l) {
        const uint32_t is = l / 16u;
        auto q6 = [&](float v, int8_t s) -> uint8_t {
          float step = df * float(s);
          int q = (step > 0.0f) ? int(std::round(v / step)) + 32 : 32;
          return uint8_t(std::clamp(q, 0, 63));
        };
        uint8_t q1 = q6(sp[l +  0u], scp[is + 0u]);
        uint8_t q2 = q6(sp[l + 32u], scp[is + 2u]);
        uint8_t q3 = q6(sp[l + 64u], scp[is + 4u]);
        uint8_t q4 = q6(sp[l + 96u], scp[is + 6u]);
        qlp[l]       = uint8_t((q1 & 0xFu) | ((q3 & 0xFu) << 4));
        qlp[l + 32u] = uint8_t((q2 & 0xFu) | ((q4 & 0xFu) << 4));
        qhp[l]       = uint8_t(((q1 >> 4) & 3u) |
                               (((q2 >> 4) & 3u) << 2) |
                               (((q3 >> 4) & 3u) << 4) |
                               (((q4 >> 4) & 3u) << 6));
      }
    }
  }
  return out;
}

std::vector<uint8_t> quantize_q8_0(const std::vector<float>& vals) {
  const size_t n = vals.size();
  const size_t nb = n / 32u;
  std::vector<uint8_t> out(nb * 34u, 0);
  for (size_t bi = 0; bi < nb; ++bi) {
    const float* src = vals.data() + bi * 32u;
    uint8_t* blk = out.data() + bi * 34u;
    float mx = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) mx = std::max(mx, std::fabs(src[i]));
    const float d = mx / 127.0f;
    f16 dh = static_cast<f16>(d);
    std::memcpy(blk, &dh, 2);
    const float df = static_cast<float>(dh);
    int8_t* qs = reinterpret_cast<int8_t*>(blk + 2);
    for (uint32_t i = 0; i < 32u; ++i) {
      int q = (df > 0.0f) ? int(std::round(src[i] / df)) : 0;
      qs[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
    }
  }
  return out;
}

std::vector<float> dequant_tensor_f32(const uint8_t* data, GgmlType type, size_t n_elems) {
  std::vector<float> out(n_elems, 0.0f);
  if (type == GgmlType::F32) {
    std::memcpy(out.data(), data, n_elems * sizeof(float));
  } else if (type == GgmlType::Q4_K) {
    const size_t nb = n_elems / 256u;
    for (size_t b = 0; b < nb; ++b) {
      const uint8_t* blk = data + b * 144u;
      f16 dh, dmh;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&dmh, blk + 2, 2);
      float d = static_cast<float>(dh), dm = static_cast<float>(dmh);
      const uint8_t* sc = blk + 4;
      const uint8_t* qs = blk + 16;
      for (uint32_t pair = 0; pair < 4u; ++pair) {
        float sl, ml, sh, mh;
        get_scale_min_k4_ref(pair * 2u, sc, sl, ml);
        get_scale_min_k4_ref(pair * 2u + 1u, sc, sh, mh);
        for (uint32_t l = 0; l < 32u; ++l) {
          out[b * 256u + pair * 64u + l]       = d * sl * float(qs[pair * 32u + l] & 0xFu) - dm * ml;
          out[b * 256u + pair * 64u + 32u + l] = d * sh * float(qs[pair * 32u + l] >> 4)   - dm * mh;
        }
      }
    }
  } else if (type == GgmlType::Q6_K) {
    const size_t nb = n_elems / 256u;
    for (size_t b = 0; b < nb; ++b) {
      const uint8_t* blk = data + b * 210u;
      const uint8_t* ql = blk;
      const uint8_t* qh = blk + 128;
      const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
      f16 dh;
      std::memcpy(&dh, blk + 208, 2);
      float d = static_cast<float>(dh);
      for (uint32_t h = 0; h < 2u; ++h) {
        const uint8_t* qlp = ql + h * 64u;
        const uint8_t* qhp = qh + h * 32u;
        const int8_t* scp = sc + h * 8u;
        float* op = out.data() + b * 256u + h * 128u;
        for (uint32_t l = 0; l < 32u; ++l) {
          uint32_t is = l / 16u;
          int q1 = int((qlp[l]       & 0xFu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
          int q2 = int((qlp[l + 32u] & 0xFu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
          int q3 = int((qlp[l]       >> 4)   | (((qhp[l] >> 4) & 3u) << 4)) - 32;
          int q4 = int((qlp[l + 32u] >> 4)   | (((qhp[l] >> 6) & 3u) << 4)) - 32;
          op[l +  0u] = d * float(scp[is + 0u]) * float(q1);
          op[l + 32u] = d * float(scp[is + 2u]) * float(q2);
          op[l + 64u] = d * float(scp[is + 4u]) * float(q3);
          op[l + 96u] = d * float(scp[is + 6u]) * float(q4);
        }
      }
    }
  } else if (type == GgmlType::Q8_0) {
    const size_t nb = n_elems / 32u;
    for (size_t b = 0; b < nb; ++b) {
      const uint8_t* blk = data + b * 34u;
      f16 dh;
      std::memcpy(&dh, blk, 2);
      const float d = static_cast<float>(dh);
      const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
      for (uint32_t i = 0; i < 32u; ++i) {
        out[b * 32u + i] = d * float(qs[i]);
      }
    }
  }
  return out;
}

// ============================================================================
// Pure-CPU FP32 Reference DFlash2 Implementation (Independent of GPU Kernels!)
// ============================================================================
struct CpuRefLayer {
  std::vector<float> attn_norm, attn_conv_base, attn_conv_proj;
  std::vector<float> attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output;
  std::vector<float> ffn_norm, ffn_conv_base, ffn_conv_proj;
  std::vector<float> ffn_gate, ffn_up, ffn_down;

  // Persistent KV cache: [pos][kv_h * head_dim + d]
  std::vector<std::vector<float>> k_cache;
  std::vector<std::vector<float>> v_cache;
};

struct CpuRefDFlash2 {
  DFlash2Config cfg;
  bool causal = true;

  std::vector<float> tok_embd;        // [vocab, hidden]
  std::vector<float> draft_lm_head;   // [vocab, hidden] (dequantized from Q4_32)
  std::vector<float> fc;              // [hidden, n_tl * hidden]
  std::vector<float> enc_output_norm; // [hidden]
  std::vector<float> output_norm;     // [hidden]
  std::vector<float> sel_hidden;      // [rank, hidden]
  std::vector<float> sel_pred;        // [vocab, rank]
  std::vector<float> sel_succ;        // [vocab, rank]
  std::vector<CpuRefLayer> layers;

  static void rms_norm(const float* x, const float* w, float* y, uint32_t D, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < D; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / float(D) + eps);
    for (uint32_t i = 0; i < D; ++i) y[i] = x[i] * inv * w[i];
  }

  static void matmul(const float* W, const float* X, float* Y,
                     uint32_t B, uint32_t N, uint32_t K) {
    for (uint32_t b = 0; b < B; ++b) {
      for (uint32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        const float* wr = W + size_t(n) * K;
        const float* xr = X + size_t(b) * K;
        for (uint32_t k = 0; k < K; ++k) acc += double(wr[k]) * double(xr[k]);
        Y[size_t(b) * N + n] = static_cast<float>(acc);
      }
    }
  }

  void apply_rope(float* v, uint32_t pos) const {
    const uint32_t R = cfg.rope_dim;
    const uint32_t half_r = R / 2u;
    for (uint32_t i = 0; i < half_r; ++i) {
      float theta = float(pos) * std::pow(cfg.rope_freq_base, -2.0f * float(i) / float(R));
      float c = std::cos(theta), s = std::sin(theta);
      float v0 = v[i], v1 = v[i + half_r];
      v[i]          = v0 * c - v1 * s;
      v[i + half_r] = v0 * s + v1 * c;
    }
  }

  void conv_op(const float* in, const float* dyn, const float* base, float* out,
               uint32_t B, uint32_t side, bool add_res) const {
    const uint32_t H = cfg.hidden_size;
    const uint32_t K = cfg.conv_kernel;
    const uint32_t G = H / cfg.conv_group_size;
    const uint32_t proj = 2u * K * G;
    for (uint32_t b = 0; b < B; ++b) {
      const uint32_t max_tap = std::min(K, b + 1u);
      for (uint32_t c = 0; c < H; ++c) {
        const uint32_t g = c / cfg.conv_group_size;
        float acc = 0.0f;
        for (uint32_t tap = 0; tap < max_tap; ++tap) {
          uint32_t st = side * K + tap;
          float w = base[st * H + c] + dyn[b * proj + st * G + g];
          acc += w * in[(b - tap) * H + c];
        }
        if (add_res) out[b * H + c] += acc;
        else         out[b * H + c] = acc;
      }
    }
  }

  void reset_cache() {
    for (auto& lw : layers) {
      lw.k_cache.clear();
      lw.v_cache.clear();
    }
  }

  void inject(const float* taps, uint32_t start_pos, uint32_t count) {
    const uint32_t H = cfg.hidden_size;
    const uint32_t enc_in = uint32_t(cfg.target_layers.size()) * H;
    const uint32_t kv_dim = cfg.n_kv_heads * cfg.head_dim;

    std::vector<float> fc_out(count * H), g(count * H);
    matmul(fc.data(), taps, fc_out.data(), count, H, enc_in);
    for (uint32_t t = 0; t < count; ++t) {
      rms_norm(fc_out.data() + t * H, enc_output_norm.data(), g.data() + t * H, H, cfg.rms_eps);
    }

    std::vector<float> k_raw(count * kv_dim), v_raw(count * kv_dim);
    for (uint32_t il = 0; il < cfg.n_layers; ++il) {
      auto& lw = layers[il];
      matmul(lw.attn_k.data(), g.data(), k_raw.data(), count, kv_dim, H);
      matmul(lw.attn_v.data(), g.data(), v_raw.data(), count, kv_dim, H);
      if (lw.k_cache.size() < start_pos + count) {
        lw.k_cache.resize(start_pos + count, std::vector<float>(kv_dim, 0.0f));
        lw.v_cache.resize(start_pos + count, std::vector<float>(kv_dim, 0.0f));
      }
      for (uint32_t t = 0; t < count; ++t) {
        uint32_t pos = start_pos + t;
        for (uint32_t kh = 0; kh < cfg.n_kv_heads; ++kh) {
          float* kd = lw.k_cache[pos].data() + kh * cfg.head_dim;
          float* vd = lw.v_cache[pos].data() + kh * cfg.head_dim;
          rms_norm(k_raw.data() + t * kv_dim + kh * cfg.head_dim,
                   lw.attn_k_norm.data(), kd, cfg.head_dim, cfg.rms_eps);
          apply_rope(kd, pos);
          for (uint32_t d = 0; d < cfg.head_dim; ++d) {
            kd[d] = static_cast<float>(static_cast<f16>(kd[d]));
            vd[d] = static_cast<float>(static_cast<f16>(v_raw[t * kv_dim + kh * cfg.head_dim + d]));
          }
        }
      }
    }
  }

  void draft_ref(int32_t anchor_tok, uint32_t anchor_pos, uint32_t n_draft,
                 float temperature, std::mt19937* rng,
                 std::vector<int32_t>& out_ids,
                 std::vector<uint32_t>& out_topk_ids,
                 std::vector<float>& out_topk_vals,
                 std::vector<float>& out_gate,
                 std::vector<DFlash2CandidateDist>* out_q) const {
    const uint32_t B = 1u + n_draft;
    const uint32_t H = cfg.hidden_size;
    const uint32_t I = cfg.inter_size;
    const uint32_t D = cfg.head_dim;
    const uint32_t q_dim  = cfg.n_heads * D;
    const uint32_t kv_dim = cfg.n_kv_heads * D;
    const uint32_t proj   = 2u * cfg.conv_kernel * (H / cfg.conv_group_size);

    std::vector<float> x(B * H);
    for (uint32_t b = 0; b < B; ++b) {
      uint32_t tid = (b == 0) ? uint32_t(anchor_tok) : cfg.mask_token_id;
      std::memcpy(x.data() + b * H, tok_embd.data() + size_t(tid) * H, H * sizeof(float));
    }

    std::vector<float> norm(B * H), dyn(B * proj), conv_in(B * H);
    std::vector<float> q(B * q_dim), k(B * kv_dim), v(B * kv_dim);
    std::vector<float> attn_out(B * q_dim), proj_out(B * H);
    std::vector<float> ffn_gate(B * I), ffn_up(B * I);
    const float scale = 1.0f / std::sqrt(float(D));
    const uint32_t gqa = cfg.n_heads / cfg.n_kv_heads;

    for (uint32_t il = 0; il < cfg.n_layers; ++il) {
      const auto& lw = layers[il];

      for (uint32_t b = 0; b < B; ++b) {
        rms_norm(x.data() + b * H, lw.attn_norm.data(), norm.data() + b * H, H, cfg.rms_eps);
      }
      matmul(lw.attn_conv_proj.data(), norm.data(), dyn.data(), B, proj, H);
      conv_op(norm.data(), dyn.data(), lw.attn_conv_base.data(), conv_in.data(), B, 0, false);

      matmul(lw.attn_q.data(), conv_in.data(), q.data(), B, q_dim, H);
      matmul(lw.attn_k.data(), conv_in.data(), k.data(), B, kv_dim, H);
      matmul(lw.attn_v.data(), conv_in.data(), v.data(), B, kv_dim, H);
      for (float& xv : v) xv = static_cast<float>(static_cast<f16>(xv));

      for (uint32_t b = 0; b < B; ++b) {
        uint32_t pos = anchor_pos + b;
        for (uint32_t h = 0; h < cfg.n_heads; ++h) {
          float* qh = q.data() + b * q_dim + h * D;
          std::vector<float> tmp(D);
          rms_norm(qh, lw.attn_q_norm.data(), tmp.data(), D, cfg.rms_eps);
          apply_rope(tmp.data(), pos);
          for (uint32_t d = 0; d < D; ++d) qh[d] = static_cast<float>(static_cast<f16>(tmp[d]));
        }
        for (uint32_t kh = 0; kh < cfg.n_kv_heads; ++kh) {
          float* khp = k.data() + b * kv_dim + kh * D;
          std::vector<float> tmp(D);
          rms_norm(khp, lw.attn_k_norm.data(), tmp.data(), D, cfg.rms_eps);
          apply_rope(tmp.data(), pos);
          for (uint32_t d = 0; d < D; ++d) khp[d] = static_cast<float>(static_cast<f16>(tmp[d]));
        }
      }

      // Sliding-window GQA attention
      for (uint32_t b = 0; b < B; ++b) {
        uint32_t pos_q = anchor_pos + b;
        uint32_t win_start = (cfg.sliding_window > 0 && pos_q + 1u > cfg.sliding_window)
                             ? (pos_q + 1u - cfg.sliding_window) : 0u;
        uint32_t ctx_start = std::min(win_start, anchor_pos);
        uint32_t ctx_end   = anchor_pos;
        uint32_t blk_start = (win_start > anchor_pos) ? std::min(win_start - anchor_pos, B) : 0u;
        uint32_t blk_end   = causal ? (b + 1u) : B;

        for (uint32_t h = 0; h < cfg.n_heads; ++h) {
          uint32_t kh = h / gqa;
          const float* qp = q.data() + b * q_dim + h * D;
          std::vector<float> scores;
          std::vector<const float*> vptrs;
          for (uint32_t pk = ctx_start; pk < ctx_end; ++pk) {
            const float* kp = lw.k_cache[pk].data() + kh * D;
            const float* vp = lw.v_cache[pk].data() + kh * D;
            float s = 0.0f;
            for (uint32_t d = 0; d < D; ++d) s += qp[d] * kp[d];
            scores.push_back(s * scale);
            vptrs.push_back(vp);
          }
          for (uint32_t j = blk_start; j < blk_end; ++j) {
            const float* kp = k.data() + j * kv_dim + kh * D;
            const float* vp = v.data() + j * kv_dim + kh * D;
            float s = 0.0f;
            for (uint32_t d = 0; d < D; ++d) s += qp[d] * kp[d];
            scores.push_back(s * scale);
            vptrs.push_back(vp);
          }
          float mx = *std::max_element(scores.begin(), scores.end());
          float sum = 0.0f;
          for (float& s : scores) { s = std::exp(s - mx); sum += s; }
          float* dst = attn_out.data() + b * q_dim + h * D;
          std::memset(dst, 0, D * sizeof(float));
          for (size_t idx = 0; idx < scores.size(); ++idx) {
            float w = scores[idx] / sum;
            for (uint32_t d = 0; d < D; ++d) dst[d] += w * vptrs[idx][d];
          }
        }
      }

      matmul(lw.attn_output.data(), attn_out.data(), proj_out.data(), B, H, q_dim);
      conv_op(proj_out.data(), dyn.data(), lw.attn_conv_base.data(), x.data(), B, 1, true);

      // FFN
      for (uint32_t b = 0; b < B; ++b) {
        rms_norm(x.data() + b * H, lw.ffn_norm.data(), norm.data() + b * H, H, cfg.rms_eps);
      }
      matmul(lw.ffn_conv_proj.data(), norm.data(), dyn.data(), B, proj, H);
      conv_op(norm.data(), dyn.data(), lw.ffn_conv_base.data(), conv_in.data(), B, 0, false);

      matmul(lw.ffn_gate.data(), conv_in.data(), ffn_gate.data(), B, I, H);
      matmul(lw.ffn_up.data(),   conv_in.data(), ffn_up.data(),   B, I, H);
      for (uint32_t i = 0; i < B * I; ++i) {
        float g = ffn_gate[i];
        ffn_gate[i] = (g / (1.0f + std::exp(-g))) * ffn_up[i];
      }
      matmul(lw.ffn_down.data(), ffn_gate.data(), proj_out.data(), B, H, I);
      conv_op(proj_out.data(), dyn.data(), lw.ffn_conv_base.data(), x.data(), B, 1, true);
    }

    // Final head on rows 1..n_draft
    std::vector<float> final_h(n_draft * H);
    for (uint32_t i = 0; i < n_draft; ++i) {
      rms_norm(x.data() + (1u + i) * H, output_norm.data(), final_h.data() + i * H, H, cfg.rms_eps);
    }

    const uint32_t rank = cfg.selector_rank;
    const uint32_t top_k = cfg.selector_top_k;
    out_gate.resize(n_draft * rank);
    matmul(sel_hidden.data(), final_h.data(), out_gate.data(), n_draft, rank, H);

    std::vector<float> logits(n_draft * cfg.vocab_size);
    matmul(draft_lm_head.data(), final_h.data(), logits.data(), n_draft, cfg.vocab_size, H);

    out_topk_ids.resize(n_draft * top_k);
    out_topk_vals.resize(n_draft * top_k);
    out_ids.clear();
    if (out_q) out_q->clear();

    int32_t prev_tok = anchor_tok;
    for (uint32_t i = 0; i < n_draft; ++i) {
      std::vector<uint32_t> order(cfg.vocab_size);
      for (uint32_t v = 0; v < cfg.vocab_size; ++v) order[v] = v;
      const float* row_l = logits.data() + size_t(i) * cfg.vocab_size;
      std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                        [row_l](uint32_t a, uint32_t b) {
                          if (row_l[a] != row_l[b]) return row_l[a] > row_l[b];
                          return a < b;
                        });
      for (uint32_t k = 0; k < top_k; ++k) {
        out_topk_ids[i * top_k + k]  = order[k];
        out_topk_vals[i * top_k + k] = row_l[order[k]];
      }

      const float* pred = sel_pred.data() + size_t(prev_tok) * rank;
      const float* gi   = out_gate.data() + size_t(i) * rank;
      std::vector<float> cond(rank);
      for (uint32_t r = 0; r < rank; ++r) cond[r] = pred[r] * gi[r];

      float scores[16];
      uint32_t best_k = 0;
      for (uint32_t k = 0; k < top_k; ++k) {
        const float* succ = sel_succ.data() + size_t(order[k]) * rank;
        float dv = 0.0f;
        for (uint32_t r = 0; r < rank; ++r) dv += succ[r] * cond[r];
        scores[k] = row_l[order[k]] + dv;
        if (k > 0 && (scores[k] > scores[best_k] ||
                      (scores[k] == scores[best_k] && order[k] < order[best_k]))) {
          best_k = k;
        }
      }

      uint32_t chosen_k = best_k;
      if (temperature > 1e-5f) {
        float probs[16];
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
          probs[k] = std::exp((scores[k] - scores[best_k]) / temperature);
          sum += probs[k];
        }
        for (uint32_t k = 0; k < top_k; ++k) probs[k] /= sum;
        if (rng != nullptr) {
          uint32_t sorder[16];
          for (uint32_t k = 0; k < top_k; ++k) sorder[k] = k;
          std::sort(sorder, sorder + top_k, [&](uint32_t a, uint32_t b) {
            return order[a] < order[b];
          });
          double u = std::uniform_real_distribution<double>(0.0, 1.0)(*rng);
          for (uint32_t idx = 0; idx < top_k; ++idx) {
            uint32_t k = sorder[idx];
            u -= double(probs[k]);
            if (u < 0.0) { chosen_k = k; break; }
          }
        }
        if (out_q) {
          DFlash2CandidateDist dist{};
          dist.count = top_k;
          for (uint32_t k = 0; k < top_k; ++k) {
            dist.ids[k]   = order[k];
            dist.probs[k] = probs[k];
          }
          out_q->push_back(dist);
        }
      }
      int32_t chosen_tok = static_cast<int32_t>(order[chosen_k]);
      out_ids.push_back(chosen_tok);
      prev_tok = chosen_tok;
    }
  }
};

bool check_parity(const char* label,
                  uint32_t n_draft,
                  uint32_t top_k,
                  const std::vector<int32_t>& gpu_ids,
                  const std::vector<int32_t>& cpu_ids,
                  const std::vector<uint32_t>& gpu_topk_ids,
                  const std::vector<uint32_t>& cpu_topk_ids,
                  const std::vector<float>& gpu_topk_vals,
                  const std::vector<float>& cpu_topk_vals,
                  const std::vector<float>& gpu_gate,
                  const std::vector<float>& cpu_gate) {
  float max_gate_err = 0.0f;
  for (size_t i = 0; i < gpu_gate.size(); ++i) {
    max_gate_err = std::max(max_gate_err, std::fabs(gpu_gate[i] - cpu_gate[i]));
  }
  float max_val_err = 0.0f;
  for (size_t i = 0; i < gpu_topk_vals.size(); ++i) {
    max_val_err = std::max(max_val_err, std::fabs(gpu_topk_vals[i] - cpu_topk_vals[i]));
  }

  bool topk_order_exact = (gpu_topk_ids == cpu_topk_ids);
  bool topk_set_exact = true;
  bool topk_swaps_within_eps = true;
  for (uint32_t r = 0; r < n_draft; ++r) {
    std::vector<uint32_t> gs(gpu_topk_ids.begin() + r * top_k, gpu_topk_ids.begin() + (r + 1) * top_k);
    std::vector<uint32_t> cs(cpu_topk_ids.begin() + r * top_k, cpu_topk_ids.begin() + (r + 1) * top_k);
    std::sort(gs.begin(), gs.end());
    std::sort(cs.begin(), cs.end());
    if (gs != cs) topk_set_exact = false;
    for (uint32_t k = 0; k < top_k; ++k) {
      size_t idx = r * top_k + k;
      if (gpu_topk_ids[idx] != cpu_topk_ids[idx] &&
          std::fabs(gpu_topk_vals[idx] - cpu_topk_vals[idx]) > 5e-3f) {
        topk_swaps_within_eps = false;
      }
    }
  }
  bool ids_ok = (gpu_ids == cpu_ids);

  std::printf("[%s] draft_ids=%s, top16_set=%s (order=%s), max_gate_err=%.6f, max_topk_val_err=%.6f\n",
              label, ids_ok ? "EXACT" : "DIFF",
              topk_set_exact ? "EXACT" : "DIFF",
              topk_order_exact ? "EXACT" : "TIE_SWAP",
              max_gate_err, max_val_err);

  if (!ids_ok || !topk_set_exact || !topk_swaps_within_eps ||
      max_gate_err > 5e-3f || max_val_err > 5e-3f) {
    std::printf("  GPU draft_ids:");
    for (int32_t v : gpu_ids) std::printf(" %d", v);
    std::printf("\n  CPU draft_ids:");
    for (int32_t v : cpu_ids) std::printf(" %d", v);
    std::printf("\n");
    return false;
  }
  return true;
}

}  // namespace

int main() {
  const std::string synth_path = "/tmp/md_dflash2_synth.gguf";
  const std::string cache_path = "/tmp/md_dflash2_test.binarchive";
  auto cleanup = [&]() {
    std::error_code ec;
    std::filesystem::remove(synth_path, ec);
    for (const auto& e : std::filesystem::directory_iterator("/tmp", ec)) {
      if (e.path().filename().string().rfind("md_dflash2_test.binarchive", 0) == 0) {
        std::filesystem::remove(e.path(), ec);
      }
    }
  };
  cleanup();

  // ---- 1. Build Synthetic DFlash2 GGUF (mixed Q4_K, Q6_K, F32) ----
  const uint32_t n_layers = 2;
  const uint32_t H = 256;
  const uint32_t I = 512;
  const uint32_t n_heads = 4;
  const uint32_t n_kv_heads = 2;
  const uint32_t D = 64;
  const uint32_t rope_dim = 64;
  const float freq_base = 1e7f;
  const float rms_eps = 1e-6f;
  const uint32_t sliding_window = 32;
  const uint32_t block_size = 8;
  const uint32_t conv_kernel = 2;
  const uint32_t conv_group_size = 16;
  const uint32_t proj_dim = 2u * conv_kernel * (H / conv_group_size); // 64
  const uint32_t selector_rank = 256;
  const uint32_t selector_top_k = 16;
  const uint32_t vocab_size = 512;
  const uint32_t mask_tok = 509;
  const std::vector<uint32_t> target_layers = {1u, 3u};
  const uint32_t enc_in = uint32_t(target_layers.size()) * H; // 512

  std::mt19937 gen(20260421u);
  auto rand_vec = [&](size_t n, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(gen);
    return v;
  };
  auto rand_norm = [&](size_t n) {
    std::uniform_real_distribution<float> dist(0.75f, 1.25f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(gen);
    return v;
  };

  std::vector<TensorRec> tensors;
  auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& v) {
    std::vector<uint8_t> bytes(v.size() * sizeof(float));
    std::memcpy(bytes.data(), v.data(), bytes.size());
    tensors.push_back({name, std::move(dims), GgmlType::F32, std::move(bytes)});
  };
  auto add_q4k = [&](const std::string& name, uint64_t K, uint64_t N, const std::vector<float>& v) {
    tensors.push_back({name, {K, N}, GgmlType::Q4_K, quantize_q4_k(v)});
  };
  auto add_q6k = [&](const std::string& name, uint64_t K, uint64_t N, const std::vector<float>& v) {
    tensors.push_back({name, {K, N}, GgmlType::Q6_K, quantize_q6_k(v)});
  };

  // Global tensors
  add_q4k("fc.weight", enc_in, H, rand_vec(size_t(H) * enc_in, 0.15f));
  add_f32("enc.output_norm.weight", {H}, rand_norm(H));
  add_f32("output_norm.weight", {H}, rand_norm(H));
  add_q4k("selector_hidden.weight", H, selector_rank, rand_vec(size_t(selector_rank) * H, 0.15f));
  add_q4k("selector_predecessor.weight", selector_rank, vocab_size, rand_vec(size_t(vocab_size) * selector_rank, 0.2f));
  add_q4k("selector_successor.weight", selector_rank, vocab_size, rand_vec(size_t(vocab_size) * selector_rank, 0.2f));

  // Per-layer tensors (layer 0 all Q4_K, layer 1 mixed Q6_K on attn_v & ffn_down!)
  for (uint32_t il = 0; il < n_layers; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    add_f32(p + "attn_norm.weight", {H}, rand_norm(H));
    add_f32(p + "attn_conv_base", {H, conv_kernel, 2}, rand_vec(size_t(H) * conv_kernel * 2, 0.4f));
    add_q4k(p + "attn_conv_proj.weight", H, proj_dim, rand_vec(size_t(proj_dim) * H, 0.12f));
    add_q4k(p + "attn_q.weight", H, n_heads * D, rand_vec(size_t(n_heads * D) * H, 0.12f));
    add_q4k(p + "attn_k.weight", H, n_kv_heads * D, rand_vec(size_t(n_kv_heads * D) * H, 0.12f));
    if (il == 1) {
      add_q6k(p + "attn_v.weight", H, n_kv_heads * D, rand_vec(size_t(n_kv_heads * D) * H, 0.12f));
    } else {
      add_q4k(p + "attn_v.weight", H, n_kv_heads * D, rand_vec(size_t(n_kv_heads * D) * H, 0.12f));
    }
    add_f32(p + "attn_q_norm.weight", {D}, rand_norm(D));
    add_f32(p + "attn_k_norm.weight", {D}, rand_norm(D));
    add_q4k(p + "attn_output.weight", n_heads * D, H, rand_vec(size_t(H) * n_heads * D, 0.12f));

    add_f32(p + "ffn_norm.weight", {H}, rand_norm(H));
    add_f32(p + "ffn_conv_base", {H, conv_kernel, 2}, rand_vec(size_t(H) * conv_kernel * 2, 0.4f));
    add_q4k(p + "ffn_conv_proj.weight", H, proj_dim, rand_vec(size_t(proj_dim) * H, 0.12f));
    add_q4k(p + "ffn_gate.weight", H, I, rand_vec(size_t(I) * H, 0.10f));
    add_q4k(p + "ffn_up.weight", H, I, rand_vec(size_t(I) * H, 0.10f));
    if (il == 1) {
      add_q6k(p + "ffn_down.weight", I, H, rand_vec(size_t(H) * I, 0.10f));
    } else {
      add_q4k(p + "ffn_down.weight", I, H, rand_vec(size_t(H) * I, 0.10f));
    }
  }

  // Write GGUF v3 file
  {
    GgufWriter w;
    w.put<uint32_t>(0x46554747u);
    w.put<uint32_t>(3u);
    w.put<uint64_t>(tensors.size());
    w.put<uint64_t>(19u); // kv count

    w.kv_str("general.architecture", "dflash");
    w.kv_u32("dflash.block_count", n_layers);
    w.kv_u32("dflash.embedding_length", H);
    w.kv_u32("dflash.feed_forward_length", I);
    w.kv_u32("dflash.attention.head_count", n_heads);
    w.kv_u32("dflash.attention.head_count_kv", n_kv_heads);
    w.kv_u32("dflash.attention.key_length", D);
    w.kv_u32("dflash.attention.value_length", D);
    w.kv_u32("dflash.rope.dimension_count", rope_dim);
    w.kv_f32("dflash.rope.freq_base", freq_base);
    w.kv_f32("dflash.attention.layer_norm_rms_epsilon", rms_eps);
    w.kv_u32("dflash.attention.sliding_window", sliding_window);
    w.kv_bool("dflash.attention.causal", true);
    w.kv_u32("dflash.block_size", block_size);
    w.kv_u32("dflash.conv_kernel_size", conv_kernel);
    w.kv_u32("dflash.conv_group_size", conv_group_size);
    w.kv_u32("dflash.selector_rank", selector_rank);
    w.kv_u32("dflash.selector_top_k", selector_top_k);
    w.kv_u32_arr("dflash.target_layers", target_layers);

    uint64_t rel_off = 0;
    for (const auto& tr : tensors) {
      w.put_str(tr.name);
      w.put<uint32_t>(uint32_t(tr.dims.size()));
      for (uint64_t dm : tr.dims) w.put<uint64_t>(dm);
      w.put<uint32_t>(static_cast<uint32_t>(tr.type));
      w.put<uint64_t>(rel_off);
      rel_off += ((tr.data.size() + 31u) / 32u) * 32u;
    }
    w.align(32u);
    for (const auto& tr : tensors) {
      w.put_bytes(tr.data.data(), tr.data.size());
      w.align(32u);
    }

    std::ofstream ofs(synth_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
    ofs.close();
  }

  // Build synthetic target tok_embd (Q4_K) and target lm_head (Q6_K)
  std::vector<uint8_t> tok_embd_q4k = quantize_q4_k(rand_vec(size_t(vocab_size) * H, 0.35f));
  std::vector<uint8_t> lm_head_q6k  = quantize_q6_k(rand_vec(size_t(vocab_size) * H, 0.25f));

  // ---- 2. Load DFlash2Drafter on Metal GPU ----
  std::string err;
  auto* mctx = dflash2_test_bridge::create_metal_ctx(err);
  if (!mctx) {
    std::fprintf(stderr, "Metal init failed: %s\n", err.c_str());
    cleanup();
    return 1;
  }

  auto* tok_embd_buf = dflash2_test_bridge::create_shared_buf(mctx, tok_embd_q4k.data(), tok_embd_q4k.size());
  DFlash2Drafter drafter;
  DFlash2LoadOptions opts;
  opts.max_seq_len = 256;
  opts.shader_path = "engine/metal/md_dflash2_kernels.metal";
  opts.cache_path  = cache_path;

  if (!dflash2_test_bridge::load_drafter(drafter, synth_path, opts, mctx,
                                         tok_embd_buf, 0,
                                         lm_head_q6k.data(), GgmlType::Q6_K,
                                         vocab_size, int32_t(mask_tok), err)) {
    std::fprintf(stderr, "DFlash2Drafter::load failed: %s\n", err.c_str());
    dflash2_test_bridge::destroy_buf(tok_embd_buf);
    dflash2_test_bridge::destroy_metal_ctx(mctx);
    cleanup();
    return 1;
  }
  std::printf("Loaded synthetic DFlash2: n_layers=%u, hidden=%u, gpu_bytes=%llu\n",
              drafter.config().n_layers, drafter.config().hidden_size,
              static_cast<unsigned long long>(drafter.gpu_bytes()));

  // ---- 3. Build Pure-CPU Reference From Exact Loaded Weights ----
  CpuRefDFlash2 ref;
  ref.cfg = drafter.config();
  ref.causal = true;
  ref.tok_embd = dequant_tensor_f32(tok_embd_q4k.data(), GgmlType::Q4_K, size_t(vocab_size) * H);
  if (!dflash2_test_bridge::get_draft_lm_head_f32(drafter, ref.draft_lm_head)) {
    std::fprintf(stderr, "Failed reading draft_lm_head\n");
    return 1;
  }

  GgufFile gf;
  if (!gf.open(synth_path, err)) {
    std::fprintf(stderr, "Re-open synth GGUF failed: %s\n", err.c_str());
    return 1;
  }
  auto load_ref = [&](const std::string& name) {
    const auto* t = gf.find_tensor(name);
    return dequant_tensor_f32(gf.tensor_data(*t), t->type, size_t(t->n_elements));
  };
  ref.fc              = load_ref("fc.weight");
  ref.enc_output_norm = load_ref("enc.output_norm.weight");
  ref.output_norm     = load_ref("output_norm.weight");
  ref.sel_hidden      = load_ref("selector_hidden.weight");
  ref.sel_pred        = load_ref("selector_predecessor.weight");
  ref.sel_succ        = load_ref("selector_successor.weight");
  ref.layers.resize(n_layers);
  for (uint32_t il = 0; il < n_layers; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    auto& lw = ref.layers[il];
    lw.attn_norm      = load_ref(p + "attn_norm.weight");
    lw.attn_conv_base = load_ref(p + "attn_conv_base");
    lw.attn_conv_proj = load_ref(p + "attn_conv_proj.weight");
    lw.attn_q         = load_ref(p + "attn_q.weight");
    lw.attn_k         = load_ref(p + "attn_k.weight");
    lw.attn_v         = load_ref(p + "attn_v.weight");
    lw.attn_q_norm    = load_ref(p + "attn_q_norm.weight");
    lw.attn_k_norm    = load_ref(p + "attn_k_norm.weight");
    lw.attn_output    = load_ref(p + "attn_output.weight");
    lw.ffn_norm       = load_ref(p + "ffn_norm.weight");
    lw.ffn_conv_base  = load_ref(p + "ffn_conv_base");
    lw.ffn_conv_proj  = load_ref(p + "ffn_conv_proj.weight");
    lw.ffn_gate       = load_ref(p + "ffn_gate.weight");
    lw.ffn_up         = load_ref(p + "ffn_up.weight");
    lw.ffn_down       = load_ref(p + "ffn_down.weight");
  }

  // Helper to run & compare one test case
  auto verify_case = [&](const char* name,
                         const std::vector<float>* taps,
                         uint32_t inject_start, uint32_t inject_count,
                         int32_t anchor_tok, uint32_t anchor_pos, uint32_t n_draft,
                         float temp, uint32_t seed) -> bool {
    dflash2_test_bridge::BufHandle* taps_buf = nullptr;
    if (taps && inject_count > 0) {
      taps_buf = dflash2_test_bridge::create_shared_buf(mctx, taps->data(), taps->size() * sizeof(float));
      ref.inject(taps->data(), inject_start, inject_count);
    }

    std::mt19937 rng_gpu(seed), rng_cpu(seed);
    std::vector<int32_t> gpu_ids, cpu_ids;
    std::vector<DFlash2CandidateDist> gpu_q, cpu_q;
    std::string derr;

    bool ok = dflash2_test_bridge::run_draft(
        drafter, taps_buf, 0, inject_start, inject_count,
        anchor_tok, anchor_pos, n_draft, temp,
        (temp > 1e-5f) ? &rng_gpu : nullptr,
        gpu_ids, (temp > 1e-5f) ? &gpu_q : nullptr, derr);
    if (taps_buf) dflash2_test_bridge::destroy_buf(taps_buf);
    if (!ok) {
      std::fprintf(stderr, "[%s] GPU draft failed: %s\n", name, derr.c_str());
      return false;
    }

    std::vector<uint32_t> gpu_topk_ids, cpu_topk_ids;
    std::vector<float> gpu_topk_vals, cpu_topk_vals, gpu_gate, cpu_gate;
    dflash2_test_bridge::get_last_topk_and_gate(drafter, n_draft, gpu_topk_ids, gpu_topk_vals, gpu_gate);

    ref.draft_ref(anchor_tok, anchor_pos, n_draft, temp,
                  (temp > 1e-5f) ? &rng_cpu : nullptr,
                  cpu_ids, cpu_topk_ids, cpu_topk_vals, cpu_gate,
                  (temp > 1e-5f) ? &cpu_q : nullptr);

    if (!check_parity(name, n_draft, selector_top_k, gpu_ids, cpu_ids, gpu_topk_ids, cpu_topk_ids,
                      gpu_topk_vals, cpu_topk_vals, gpu_gate, cpu_gate)) {
      return false;
    }

    if (temp > 1e-5f) {
      if (gpu_q.size() != n_draft || cpu_q.size() != n_draft) {
        std::fprintf(stderr, "[%s] out_q size mismatch\n", name);
        return false;
      }
      float max_prob_err = 0.0f;
      for (uint32_t i = 0; i < n_draft; ++i) {
        float sum = 0.0f;
        for (uint32_t k = 0; k < gpu_q[i].count; ++k) {
          sum += gpu_q[i].probs[k];
          float cp = cpu_q[i].prob_of(static_cast<int32_t>(gpu_q[i].ids[k]));
          max_prob_err = std::max(max_prob_err, std::fabs(gpu_q[i].probs[k] - cp));
        }
        if (std::fabs(sum - 1.0f) > 1e-4f || gpu_q[i].prob_of(gpu_ids[i]) <= 0.0f || max_prob_err > 5e-3f) {
          std::fprintf(stderr, "[%s] invalid candidate dist at i=%u (sum=%.6f, p=%.6f, err=%.6f)\n",
                       name, i, sum, gpu_q[i].prob_of(gpu_ids[i]), max_prob_err);
          return false;
        }
      }
      std::printf("[%s] temp=%.2f dist valid (sum=1.0, max_prob_err=%.6f)\n", name, temp, max_prob_err);
    }
    return true;
  };

  bool all_ok = true;

  // Test 1: inject_count=0, n_draft = 1, 4, 7 (empty context, block-only attention)
  all_ok &= verify_case("T1a_inj0_d1", nullptr, 0, 0, 17, 0, 1, 0.0f, 1);
  all_ok &= verify_case("T1b_inj0_d4", nullptr, 0, 0, 42, 0, 4, 0.0f, 1);
  all_ok &= verify_case("T1c_inj0_d7", nullptr, 0, 0, 99, 0, 7, 0.0f, 1);

  // Test 2: inject_count=1 fused
  {
    auto taps1 = rand_vec(1u * enc_in, 0.5f);
    all_ok &= verify_case("T2_inj1_d4", &taps1, 0, 1, 105, 1, 4, 0.0f, 1);
  }

  // Test 3: inject_count=5 fused
  {
    auto taps5 = rand_vec(5u * enc_in, 0.5f);
    all_ok &= verify_case("T3_inj5_d7", &taps5, 1, 5, 211, 6, 7, 0.0f, 1);
  }

  // Test 4: inject_count=80 (> kMaxInjectChunk=64 AND > sliding_window=32!)
  {
    auto taps80 = rand_vec(80u * enc_in, 0.5f);
    all_ok &= verify_case("T4_inj80_swa_d7", &taps80, 6, 80, 307, 86, 7, 0.0f, 1);
  }

  // Test 5: Standalone encode_inject (70 tokens -> tests ring wrap across 128-slot ring!) + sampling temp=0.8
  {
    auto taps70 = rand_vec(70u * enc_in, 0.5f);
    auto* tb = dflash2_test_bridge::create_shared_buf(mctx, taps70.data(), taps70.size() * sizeof(float));
    if (!dflash2_test_bridge::run_inject_only(drafter, mctx, tb, 0, 86, 70, err)) {
      std::fprintf(stderr, "[T5_inject_only] failed: %s\n", err.c_str());
      all_ok = false;
    }
    dflash2_test_bridge::destroy_buf(tb);
    ref.inject(taps70.data(), 86, 70);
    all_ok &= verify_case("T5_ringwrap_temp0.8_d7", nullptr, 0, 0, 77, 156, 7, 0.8f, 12345u);
  }

  // Test 6: reset_cache() + fresh small inject
  {
    drafter.reset_cache();
    ref.reset_cache();
    auto taps4 = rand_vec(4u * enc_in, 0.5f);
    all_ok &= verify_case("T6_after_reset_d7", &taps4, 0, 4, 13, 4, 7, 0.0f, 1);
  }

  // Test 7: Q8_0 target_tok_embd + zero-copy Q8_0 target_lm_head (validates qwen4:35b-a3b-uncensored path!)
  {
    auto q8_tok_raw = quantize_q8_0(rand_vec(size_t(vocab_size) * H, 0.35f));
    auto q8_lm_raw  = quantize_q8_0(rand_vec(size_t(vocab_size) * H, 0.25f));
    auto* q8_tok_buf = dflash2_test_bridge::create_shared_buf(mctx, q8_tok_raw.data(), q8_tok_raw.size());

    DFlash2Drafter drafter_q8;
    std::string q8_err;
    if (!dflash2_test_bridge::load_drafter(drafter_q8, synth_path, opts, mctx,
                                           q8_tok_buf, 0,
                                           q8_lm_raw.data(), GgmlType::Q8_0,
                                           vocab_size, int32_t(mask_tok), q8_err, GgmlType::Q8_0)) {
      std::fprintf(stderr, "[T7_q8_0_emb_lm] load failed: %s\n", q8_err.c_str());
      all_ok = false;
    } else {
      CpuRefDFlash2 ref_q8 = ref;
      ref_q8.reset_cache();
      ref_q8.tok_embd = dequant_tensor_f32(q8_tok_raw.data(), GgmlType::Q8_0, size_t(vocab_size) * H);
      if (!dflash2_test_bridge::get_draft_lm_head_f32(drafter_q8, ref_q8.draft_lm_head)) {
        std::fprintf(stderr, "[T7_q8_0_emb_lm] get_draft_lm_head_f32 failed\n");
        all_ok = false;
      } else {
        auto taps4 = rand_vec(4u * enc_in, 0.5f);
        auto* tb = dflash2_test_bridge::create_shared_buf(mctx, taps4.data(), taps4.size() * sizeof(float));
        ref_q8.inject(taps4.data(), 0, 4);
        std::vector<int32_t> gpu_ids, cpu_ids;
        std::vector<uint32_t> gpu_topk_ids, cpu_topk_ids;
        std::vector<float> gpu_topk_vals, cpu_topk_vals, gpu_gate, cpu_gate;
        if (!dflash2_test_bridge::run_draft(drafter_q8, tb, 0, 0, 4, 29, 4, 7, 0.0f, nullptr, gpu_ids, nullptr, q8_err)) {
          std::fprintf(stderr, "[T7_q8_0_emb_lm] GPU draft failed: %s\n", q8_err.c_str());
          all_ok = false;
        } else {
          dflash2_test_bridge::get_last_topk_and_gate(drafter_q8, 7, gpu_topk_ids, gpu_topk_vals, gpu_gate);
          ref_q8.draft_ref(29, 4, 7, 0.0f, nullptr, cpu_ids, cpu_topk_ids, cpu_topk_vals, cpu_gate, nullptr);
          all_ok &= check_parity("T7_q8_0_emb_lm_d7", 7, selector_top_k,
                                 gpu_ids, cpu_ids, gpu_topk_ids, cpu_topk_ids,
                                 gpu_topk_vals, cpu_topk_vals, gpu_gate, cpu_gate);
        }
        dflash2_test_bridge::destroy_buf(tb);
      }
    }
    dflash2_test_bridge::destroy_buf(q8_tok_buf);
  }

  dflash2_test_bridge::destroy_buf(tok_embd_buf);

  // ---- 4. Optional Real GGUF Smoke Check (Read-Only) ----
  const std::string real_path = find_default_dflash2_gguf();
  if (!real_path.empty()) {
    std::printf("\nFound real DFlash2 GGUF: %s\n", real_path.c_str());
    // Construct lightweight zero-filled dummy target tok_embd (Q4_K) & lm_head (Q4_K) to verify full 81-tensor load + 1 GPU draft timing
    const uint32_t rv = 248320;
    const uint32_t rh = 2048;
    const size_t q4k_bytes = size_t(rv) * (rh / 256u) * 144u;
    std::vector<uint8_t> dummy_q4k(q4k_bytes, 0);
    auto* dummy_emb_buf = dflash2_test_bridge::create_shared_buf(mctx, dummy_q4k.data(), dummy_q4k.size());

    DFlash2Drafter real_drafter;
    DFlash2LoadOptions ropts;
    ropts.max_seq_len = 8192;
    ropts.shader_path = "engine/metal/md_dflash2_kernels.metal";
    ropts.cache_path  = cache_path;

    auto t0 = std::chrono::steady_clock::now();
    bool rok = dflash2_test_bridge::load_drafter(
        real_drafter, real_path, ropts, mctx,
        dummy_emb_buf, 0, dummy_q4k.data(), GgmlType::Q4_K, rv, -1, err);
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (!rok) {
      std::fprintf(stderr, "[RealGGUF] load failed: %s\n", err.c_str());
      all_ok = false;
    } else {
      const auto& rc = real_drafter.config();
      std::printf("[RealGGUF] Loaded OK in %.1f ms: layers=%u hidden=%u inter=%u heads=%u/%u D=%u rope=%u swa=%u blk=%u mask=%u rank=%u topk=%u target_layers=%zu gpu_MB=%.1f\n",
                  load_ms, rc.n_layers, rc.hidden_size, rc.inter_size,
                  rc.n_heads, rc.n_kv_heads, rc.head_dim, rc.rope_dim,
                  rc.sliding_window, rc.block_size, rc.mask_token_id,
                  rc.selector_rank, rc.selector_top_k, rc.target_layers.size(),
                  double(real_drafter.gpu_bytes()) / (1024.0 * 1024.0));

      // Quick timing benchmark of 1 inject + 7-token draft pass on real 5-layer weights!
      std::vector<float> dummy_taps(size_t(rc.target_layers.size()) * rc.hidden_size, 0.01f);
      auto* taps_b = dflash2_test_bridge::create_shared_buf(mctx, dummy_taps.data(), dummy_taps.size() * sizeof(float));
      std::vector<int32_t> rids;
      // Warmup
      if (!dflash2_test_bridge::run_draft(real_drafter, taps_b, 0, 0, 1, 100, 1, 7, 0.0f, nullptr, rids, nullptr, err)) {
        std::fprintf(stderr, "[RealGGUF] warmup draft failed: %s\n", err.c_str());
        all_ok = false;
      } else {
        auto td0 = std::chrono::steady_clock::now();
        constexpr int kRuns = 5;
        for (int r = 0; r < kRuns; ++r) {
          dflash2_test_bridge::run_draft(real_drafter, taps_b, 0, uint32_t(r + 1), 1, 100, uint32_t(r + 2), 7, 0.0f, nullptr, rids, nullptr, err);
        }
        double avg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count() / kRuns;
        std::printf("[RealGGUF] 1-inject + 7-draft avg GPU+CPU time: %.2f ms (drafted %zu tokens)\n",
                    avg_ms, rids.size());
      }
      dflash2_test_bridge::destroy_buf(taps_b);
    }
    dflash2_test_bridge::destroy_buf(dummy_emb_buf);
  }

  dflash2_test_bridge::destroy_metal_ctx(mctx);
  cleanup();

  if (!all_ok) {
    std::fprintf(stderr, "\nDFlash2 unit test FAILED!\n");
    return 1;
  }
  std::printf("\nALL DFlash2 unit tests PASSED!\n");
  return 0;
}
