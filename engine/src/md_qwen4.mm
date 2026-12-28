#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

#include "md_dflash2.h"
#include "md_gguf.h"
namespace mdock { class ExpertProfile; }
#include "md_qwen4.h"

namespace mdock {

namespace {

using f16 = _Float16;

struct half2_host { f16 x; f16 y; };

struct Q4eGemvParams {
  uint32_t N;
  uint32_t K;
  float scale;
  uint32_t flags;
};

struct Q4eGemmParams {
  uint32_t N;
  uint32_t K;
  uint32_t B;
  float scale;
  uint32_t flags;
};

struct Q4eTapParams {
  uint32_t B;
  uint32_t tap_idx;
  uint32_t n_taps;
  uint32_t hidden;
};

static constexpr uint32_t kMaxStateSlots = 9u;
static constexpr uint32_t kMaxPrefillBatch = 512u;
static constexpr uint32_t kMaxQsaSubBatch = 32u;

struct Q4eGdnMbParams {
  uint32_t B;
  float eps;
};

struct Q4eIdxMbParams {
  uint32_t start_pos;
  uint32_t B;
  uint32_t max_n_pool;
  uint32_t scores_stride;
  float freq_base;
  float eps;
  uint32_t raw_ring_mask = UINT32_MAX;
  uint32_t batch_start = 0;
  uint32_t want = 0; // 1: refresh last query, 2: global selection per query
};

struct Q4eIdxParams {
  uint32_t pos;
  uint32_t seq_len;
  uint32_t n_pool;
  float freq_base;
  float eps;
  uint32_t raw_ring_mask = UINT32_MAX;
  uint32_t batch_start = 0;
  uint32_t want = 0; // 1: refresh last query, 2: global selection per query
};

struct AttnKvSlice {
  uint32_t seq_len = 0u;
  std::vector<uint16_t> k_cache;    // [2][seq_len][256] FP16 packed head0 then head1
  std::vector<uint16_t> v_cache;    // [2][seq_len][256] FP16 packed head0 then head1
  std::vector<uint16_t> idx_k_raw;  // [seq_len][128] FP16 (when has_indexer)
  std::vector<uint16_t> idx_k_pool; // [(seq_len + 3) / 4][128] FP16 (when has_indexer)

  uint64_t approx_bytes() const {
    return (k_cache.size() + v_cache.size() + idx_k_raw.size() + idx_k_pool.size()) * sizeof(uint16_t);
  }

  void clear() {
    seq_len = 0u;
    k_cache.clear();
    k_cache.shrink_to_fit();
    v_cache.clear();
    v_cache.shrink_to_fit();
    idx_k_raw.clear();
    idx_k_raw.shrink_to_fit();
    idx_k_pool.clear();
    idx_k_pool.shrink_to_fit();
  }
};

using RopePosition = std::array<int32_t, 4>;

struct Qwen4VisionSpanMeta {
  uint32_t start_token_pos, nx, ny;
  uint64_t image_hash;
  bool operator==(const Qwen4VisionSpanMeta&) const = default;
};

using VisionMetadata = std::vector<Qwen4VisionSpanMeta>;

static bool vision_prefix_matches(const VisionMetadata& slot, bool slot_1d, size_t len,
                                  const VisionMetadata& prompt, bool prompt_1d) {
  if (slot_1d != prompt_1d) return false;
  size_t i = 0;
  for (const auto& span : prompt) {
    if (span.start_token_pos >= len) break;
    if (uint64_t(span.nx) * span.ny > len - span.start_token_pos ||
        i >= slot.size() || slot[i] != span) return false;
    ++i;
  }
  return i == slot.size();
}

static bool validate_vision(const std::vector<Qwen4VisionSpan>& spans, uint32_t length,
                            VisionMetadata& meta, std::string& err) {
  meta.clear();
  uint64_t end = 0;
  for (const auto& span : spans) {
    const uint64_t count = uint64_t(span.nx) * span.ny;
    if (!count || !span.image_hash || !span.embeddings || span.start_token_pos < end ||
        span.start_token_pos >= length || count > length - span.start_token_pos) {
      err = "Invalid or overlapping Qwen4 vision span";
      return false;
    }
    meta.push_back({span.start_token_pos, span.nx, span.ny, span.image_hash});
    end = span.start_token_pos + count;
  }
  return true;
}

// Build the decode and speculative lookahead tail before submitting any commands.
// Physical KV cells stay consecutive even when spatial coordinates repeat.
static int32_t build_positions(const VisionMetadata& spans, bool force_1d, uint32_t n_prompt,
                               std::vector<RopePosition>& positions) {
  uint32_t cell = 0;
  int32_t rp = 0;
  auto text_until = [&](size_t end) {
    while (cell < end) {
      positions[cell++] = {rp, rp, rp, 0};
      ++rp;
    }
  };
  if (!force_1d) {
    for (const auto& span : spans) {
      text_until(span.start_token_pos);
      for (uint32_t y = 0; y < span.ny; ++y)
        for (uint32_t x = 0; x < span.nx; ++x)
          positions[cell++] = {rp, rp + int32_t(y), rp + int32_t(x), 0};
      rp += int32_t(std::max(span.nx, span.ny));
    }
  }
  text_until(n_prompt);
  const int32_t delta = rp - int32_t(n_prompt);
  text_until(positions.size());
  return delta;
}

static bool stage_vision(const std::vector<Qwen4VisionSpan>& spans, uint32_t start, uint32_t count,
                         float* rows, int32_t* slots) {
  std::fill_n(slots, count, -1);
  uint32_t used = 0;
  for (const auto& span : spans) {
    if (span.start_token_pos >= start + count) break;
    const auto first = std::max(start, span.start_token_pos);
    const auto end = std::min(start + count, span.start_token_pos + span.nx * span.ny);
    if (first >= end) continue;
    std::memcpy(rows + used * 2048u, span.embeddings + size_t(first - span.start_token_pos) * 2048u,
                size_t(end - first) * 2048u * sizeof(float));
    for (auto i = first; i < end; ++i) slots[i - start] = int32_t(used++);
  }
  return used != 0;
}

struct HybridCheckpoint {
  VisionMetadata vision_spans;
  std::vector<RopePosition> pos_3d;
  int32_t rope_delta = 0;
  bool force_1d_rope = false;
  std::vector<int32_t> tokens;
  std::vector<float> last_res_hc;                // 8192 floats
  std::vector<float> ple_conv_hist;              // 9 * 8192 floats
  std::vector<std::vector<float>> gdn_conv_hist; // 30 x (3 * 8192 floats)
  std::vector<std::vector<float>> gdn_state;     // 30 x (32 * 128 * 128 floats)
  std::vector<AttnKvSlice> attn_kv;              // 10 trunk full-attention layers
  AttnKvSlice mtp_kv;                            // optional blk.40 MTP full-attention layer
  bool has_mtp_kv = false;
  uint64_t last_used_seq = 0u;

  uint64_t approx_bytes() const {
    uint64_t bytes = tokens.size() * sizeof(int32_t)
                   + pos_3d.size() * sizeof(RopePosition)
                   + vision_spans.size() * sizeof(Qwen4VisionSpanMeta)
                   + last_res_hc.size() * sizeof(float)
                   + ple_conv_hist.size() * sizeof(float);
    for (const auto& v : gdn_conv_hist) bytes += v.size() * sizeof(float);
    for (const auto& v : gdn_state) bytes += v.size() * sizeof(float);
    for (const auto& kv : attn_kv) bytes += kv.approx_bytes();
    if (has_mtp_kv) bytes += mtp_kv.approx_bytes();
    return bytes;
  }

  void clear() {
    tokens.clear();
    tokens.shrink_to_fit();
    vision_spans.clear();
    pos_3d.clear();
    rope_delta = 0;
    force_1d_rope = false;
    last_res_hc.clear();
    last_res_hc.shrink_to_fit();
    ple_conv_hist.clear();
    ple_conv_hist.shrink_to_fit();
    gdn_conv_hist.clear();
    gdn_conv_hist.shrink_to_fit();
    gdn_state.clear();
    gdn_state.shrink_to_fit();
    attn_kv.clear();
    attn_kv.shrink_to_fit();
    mtp_kv.clear();
    has_mtp_kv = false;
    last_used_seq = 0u;
  }
};

struct Q4eRopeParams {
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t rope_dim;
  uint32_t pos;
  uint32_t max_seq;
  float freq_base;
  float eps;
  uint32_t tiered = 0;
};

struct Q4eAttnParams {
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t seq_len;
  uint32_t max_seq;
  uint32_t split_k;
  float scale;
};

struct Q4eArgmaxParams {
  uint32_t vocab_size;
  uint32_t num_groups;
};

std::string fnv1a_64_hex(const std::string& a, const std::string& b) {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](const std::string& s) {
    for (unsigned char c : s) { h ^= uint64_t(c); h *= 1099511628211ULL; }
    h ^= 0xFFULL; h *= 1099511628211ULL;
  };
  mix(a); mix(b);
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
  return std::string(buf);
}

inline void get_scale_min_k4_host(uint32_t j, const uint8_t* q, float& sc, float& m) {
  if (j < 4u) {
    sc = float(q[j] & 63u);
    m = float(q[j + 4u] & 63u);
  } else {
    sc = float((q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4));
    m = float((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
  }
}

inline float bf16_to_f32_host(uint16_t raw) {
  uint32_t u = uint32_t(raw) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

// Exact GGML Q5_0 / Q4_0 / Q8_0 / F16 / BF16 / F32 dequantizer for lazy CPU mmap PLE table rows
inline void dequant_ple_row(const uint8_t* src, GgmlType type, float* dst, uint32_t n_elems) {
  if (type == GgmlType::Q5_0) {
    const uint32_t nb = n_elems / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
      const uint8_t* blk = src + b * 22u;
      f16 dh;
      uint32_t qh = 0;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&qh, blk + 2, 4);
      const float d = static_cast<float>(dh);
      const uint8_t* qs = blk + 6;
      float* out = dst + b * 32u;
      for (uint32_t j = 0; j < 16u; ++j) {
        int xh0 = int((qh >> j) & 1u) << 4;
        int xh1 = int((qh >> (j + 16u)) & 1u) << 4;
        int x0 = (int(qs[j] & 0x0Fu) | xh0) - 16;
        int x1 = (int(qs[j] >> 4) | xh1) - 16;
        out[j] = d * float(x0);
        out[j + 16u] = d * float(x1);
      }
    }
    return;
  }
  if (type == GgmlType::Q8_0) {
    const uint32_t nb = n_elems / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
      const uint8_t* blk = src + b * 34u;
      f16 dh;
      std::memcpy(&dh, blk, 2);
      const float d = static_cast<float>(dh);
      const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
      float* out = dst + b * 32u;
      for (uint32_t j = 0; j < 32u; ++j) out[j] = d * float(qs[j]);
    }
    return;
  }
  if (type == GgmlType::Q4_0) {
    const uint32_t nb = n_elems / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
      const uint8_t* blk = src + b * 18u;
      f16 dh;
      std::memcpy(&dh, blk, 2);
      const float d = static_cast<float>(dh);
      const uint8_t* qs = blk + 2;
      float* out = dst + b * 32u;
      for (uint32_t j = 0; j < 16u; ++j) {
        out[j] = d * float(int(qs[j] & 0x0Fu) - 8);
        out[j + 16u] = d * float(int(qs[j] >> 4) - 8);
      }
    }
    return;
  }
  if (type == GgmlType::F16) {
    const f16* p = reinterpret_cast<const f16*>(src);
    for (uint32_t i = 0; i < n_elems; ++i) dst[i] = static_cast<float>(p[i]);
    return;
  }
  if (type == GgmlType::BF16) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
    for (uint32_t i = 0; i < n_elems; ++i) dst[i] = bf16_to_f32_host(p[i]);
    return;
  }
  std::memcpy(dst, src, size_t(n_elems) * sizeof(float));
}

struct BufSlice {
  id<MTLBuffer> buf = nil;
  NSUInteger off = 0;
};

enum class Q4eFmt { NONE, Q4_32, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16, F32, PACKED };

struct Q4eMat {
  uint32_t quant_id = 0;
  bool keep_fp32 = false;
  Q4eFmt fmt = Q4eFmt::NONE;
  uint32_t N = 0;
  uint32_t K = 0;
  BufSlice raw;
  id<MTLBuffer> qs = nil;
  id<MTLBuffer> pr = nil;
};

struct Q4eLayer {
  uint32_t layer_idx = kMaxTrunkExpertLayers;
  uint32_t n_experts = 256u;
  uint32_t bucket_id = 0u;
  bool is_recr = true;
  bool has_ple = false;

  // Hyper-Connections
  BufSlice hc_attn_norm, hc_ffn_norm;
  Q4eMat hc_attn_down_inject, hc_attn_up;
  Q4eMat hc_ffn_down_inject, hc_ffn_up;

  // PLE (layer 1 only) — ring-buffered for O(1) MTP / DFlash2 rollback!
  Q4eMat ple_key, ple_value;
  BufSlice ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
  id<MTLBuffer> ple_conv_hist[kMaxStateSlots] = {}; // [9 * 8192] FP32

  // Gated DeltaNet (30 layers) — ring-buffered for O(1) MTP / DFlash2 rollback!
  Q4eMat attn_qkv_gate, ssm_beta_alpha, ssm_out;
  BufSlice ssm_conv1d, ssm_dt_bias, ssm_a, ssm_norm;
  id<MTLBuffer> gdn_conv_hist[kMaxStateSlots] = {}; // [3 * 8192] FP32
  id<MTLBuffer> gdn_state[kMaxStateSlots] = {};     // [32 * 128 * 128] FP32

  // Full Attention (10 layers) + QSA Block-4 Lightning Indexer
  Q4eMat attn_q, attn_k, attn_v, attn_output;
  BufSlice attn_q_norm, attn_k_norm;
  id<MTLBuffer> k_cache = nil; // [2 * max_seq * 256] FP16
  id<MTLBuffer> v_cache = nil; // [2 * max_seq * 256] FP16

  bool has_indexer = false;
  Q4eMat idx_q_proj, idx_k_proj;
  BufSlice idx_q_norm, idx_k_norm;
  id<MTLBuffer> idx_k_raw = nil;  // [max_seq * 128] FP16
  id<MTLBuffer> idx_k_pool = nil; // [(max_seq + 3) / 4 * 128] FP16

  // MoE + Shared Expert (all 40 layers + blk.40 MTP; supports independent exps/shexp quant types!)
  uint32_t moe_exps_gu_fmt = 0u;
  uint32_t moe_shexp_gu_fmt = 0u;
  uint32_t moe_exps_down_fmt = 2u;
  uint32_t moe_shexp_down_fmt = 2u;
  BufSlice ffn_gate_inp, ffn_gate_inp_shexp;
  BufSlice ffn_gate_exps, ffn_up_exps, ffn_down_exps;
  BufSlice ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
};

struct Q4eMtpLayer {
  bool loaded = false;
  Q4eLayer block; // blk.40 (Full Attention + MoE)
  BufSlice enorm, hnorm, hc_head_norm;
  Q4eMat eh_proj, hc_head_down, hc_head_up;
};

struct PleTokenKey {
  int32_t tok0 = 0;
  int32_t prev1 = -1;
  int32_t prev2 = -1;
};

// High-density in-memory 88-byte PLE row cache (192 MiB = 2,097,152 rows = 186x denser than
// XNU 16 KiB VM pages!) + F_NOCACHE 8-thread sorted pread pool + persistent async overlap runner.
class PleAccelerator {
 public:
  static constexpr uint32_t kNumSets = 524288u; // 1 << 19 sets
  static constexpr uint32_t kWays = 4u;         // 2,097,152 cached 88-byte rows (192 MiB RAM)
  static constexpr uint32_t kShards = 256u;
  static constexpr uint32_t kIoWorkers = 8u;

  struct CacheEntry {
    uint64_t tag = std::numeric_limits<uint64_t>::max();
    uint8_t data[88] = {};
  };
  struct CacheSet {
    CacheEntry ways[kWays];
  };
  static_assert(sizeof(CacheEntry) == 96u, "CacheEntry must be 96 bytes");

  PleAccelerator() = default;
  ~PleAccelerator() { shutdown(); }
  PleAccelerator(const PleAccelerator&) = delete;
  PleAccelerator& operator=(const PleAccelerator&) = delete;

  void shutdown() {
    stop_and_wait_async();
    {
      std::lock_guard<std::mutex> lk(async_mu_);
      async_stop_ = true;
    }
    async_cv_.notify_all();
    if (async_th_.joinable()) async_th_.join();

    {
      std::lock_guard<std::mutex> lk(io_mu_);
      io_stop_ = true;
    }
    io_cv_.notify_all();
    for (auto& w : io_workers_) {
      if (w.joinable()) w.join();
    }
    io_workers_.clear();

    if (ple_fd_ >= 0) {
      ::close(ple_fd_);
      ple_fd_ = -1;
    }
    sets_.clear();
    sets_.shrink_to_fit();
    hands_.clear();
    hands_.shrink_to_fit();
    active_ = false;
  }

  void init(const std::string& blob_path,
            const uint8_t* ptr,
            GgmlType type,
            uint64_t row_bytes,
            uint64_t rows,
            uint64_t file_offset,
            uint64_t n_bytes,
            uint32_t eos_id,
            const std::vector<uint64_t>& mult,
            const std::vector<uint64_t>& offsets,
            const std::vector<uint64_t>& vocabs) {
    shutdown();
    ple_ptr_ = ptr;
    ple_type_ = type;
    row_bytes_ = row_bytes;
    table_rows_ = rows;
    eos_id_ = eos_id;
    mult_ = mult;
    offsets_ = offsets;
    vocabs_ = vocabs;
    page_sz_ = static_cast<uintptr_t>(getpagesize());
    ple_fd_base_ = file_offset;

    if (!ple_ptr_ || mult_.size() < 3 || offsets_.size() < 16 || vocabs_.size() < 16) {
      return;
    }

    // Optional opt-in internal NVMe mirror for the PLE slice (zero bytes written unless opted in).
    std::string open_path = blob_path;
    if (!blob_path.empty() && n_bytes > 0) {
      const char* home = std::getenv("HOME");
      if (home && home[0] != '\0') {
        size_t slash = blob_path.find_last_of('/');
        std::string base = (slash == std::string::npos) ? blob_path : blob_path.substr(slash + 1);
        std::string cache_dir = std::string(home) + "/Library/Caches/Mako/ple";
        std::string mirror_path = cache_dir + "/" + base + ".ple";
        struct stat mst {};
        if (::stat(mirror_path.c_str(), &mst) == 0 && static_cast<uint64_t>(mst.st_size) == n_bytes) {
          open_path = mirror_path;
          ple_fd_base_ = 0u;
        } else if (const char* opt = std::getenv("MAKO_PLE_NVME_CACHE")
                                         ? std::getenv("MAKO_PLE_NVME_CACHE")
                                         : std::getenv("MODELDOCK_PLE_NVME_CACHE");
                   opt && std::strcmp(opt, "1") == 0) {
          struct statvfs svfs {};
          if (::statvfs(home, &svfs) == 0 &&
              static_cast<uint64_t>(svfs.f_bavail) * static_cast<uint64_t>(svfs.f_frsize) >=
                  n_bytes + (12ULL << 30)) {
            ::mkdir((std::string(home) + "/Library/Caches/Mako").c_str(), 0700);
            ::mkdir(cache_dir.c_str(), 0700);
            std::string tmp_path = mirror_path + ".tmp";
            int sfd = ::open(blob_path.c_str(), O_RDONLY);
            int dfd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
            if (sfd >= 0 && dfd >= 0) {
              ::fcntl(sfd, F_NOCACHE, 1);
              ::fcntl(dfd, F_NOCACHE, 1);
              std::vector<uint8_t> cbuf(8u * 1024u * 1024u);
              uint64_t copied = 0;
              bool ok = true;
              while (copied < n_bytes) {
                size_t want = static_cast<size_t>(std::min<uint64_t>(cbuf.size(), n_bytes - copied));
                ssize_t r = ::pread(sfd, cbuf.data(), want, static_cast<off_t>(file_offset + copied));
                if (r <= 0) { ok = false; break; }
                ssize_t w = ::write(dfd, cbuf.data(), static_cast<size_t>(r));
                if (w != r) { ok = false; break; }
                copied += static_cast<uint64_t>(r);
              }
              ::close(sfd);
              ::close(dfd);
              if (ok && copied == n_bytes && ::rename(tmp_path.c_str(), mirror_path.c_str()) == 0) {
                open_path = mirror_path;
                ple_fd_base_ = 0u;
              } else {
                ::unlink(tmp_path.c_str());
              }
            } else {
              if (sfd >= 0) ::close(sfd);
              if (dfd >= 0) ::close(dfd);
            }
          }
        }
      }
    }

    if (row_bytes_ == 88u && !open_path.empty()) {
      ple_fd_ = ::open(open_path.c_str(), O_RDONLY);
      if (ple_fd_ >= 0) {
        ::fcntl(ple_fd_, F_NOCACHE, 1);
        sets_.assign(kNumSets, CacheSet{});
        hands_.assign(kNumSets, 0u);
        active_ = true;

        io_stop_ = false;
        io_gen_ = 0;
        io_workers_.reserve(kIoWorkers);
        for (uint32_t wi = 0; wi < kIoWorkers; ++wi) {
          io_workers_.emplace_back([this]() { io_worker_loop(); });
        }
      }
    }

    async_stop_ = false;
    async_running_ = false;
    async_th_ = std::thread([this]() { async_loop(); });
  }

  inline uint64_t compute_row(int32_t tok0, int32_t prev1, int32_t prev2, uint32_t h) const {
    const int64_t eos = static_cast<int64_t>(eos_id_);
    const int64_t c0 = tok0;
    const bool cut1 = (prev1 < 0 || prev1 == eos);
    const int64_t c1 = cut1 ? eos : prev1;
    const bool cut2 = cut1 || (prev2 < 0 || prev2 == eos);
    const int64_t c2 = cut2 ? eos : prev2;
    const uint64_t m2 = (uint64_t(c0) * mult_[0]) ^ (uint64_t(c1) * mult_[1]);
    const uint64_t mixed = (h < 8u) ? m2 : (m2 ^ (uint64_t(c2) * mult_[2]));
    uint64_t row = (mixed % vocabs_[h]) + offsets_[h];
    return (row < table_rows_) ? row : 0u;
  }

  inline bool cache_contains(uint64_t row) const {
    if (!active_) return true;
    const uint32_t sidx = set_index(row);
    std::lock_guard<std::mutex> lk(shard_mu_[sidx & (kShards - 1u)]);
    const auto& s = sets_[sidx];
    for (uint32_t w = 0; w < kWays; ++w) {
      if (s.ways[w].tag == row) return true;
    }
    return false;
  }

  void fill_batch(const PleTokenKey* keys, uint32_t count, float* dst_base) {
    if (!ple_ptr_ || mult_.size() < 3 || offsets_.size() < 16 || vocabs_.size() < 16) {
      std::memset(dst_base, 0, size_t(count) * 2048u * sizeof(float));
      return;
    }
    if (!active_) {
      for (uint32_t m = 0; m < count; ++m) {
        for (uint32_t h = 0; h < 16u; ++h) {
          uint64_t row = compute_row(keys[m].tok0, keys[m].prev1, keys[m].prev2, h);
          dequant_ple_row(ple_ptr_ + row * row_bytes_, ple_type_,
                          dst_base + size_t(m) * 2048u + h * 128u, 128u);
        }
      }
      return;
    }

    struct MissRef {
      uint64_t file_off;
      uint64_t row;
      uint16_t m;
      uint16_t h;
    };
    thread_local std::vector<MissRef> misses;
    misses.clear();
    misses.reserve(size_t(count) * 16u);
    uint8_t local88[88];

    for (uint32_t m = 0; m < count; ++m) {
      const int64_t eos = static_cast<int64_t>(eos_id_);
      const int64_t c0 = keys[m].tok0;
      const bool cut1 = (keys[m].prev1 < 0 || keys[m].prev1 == eos);
      const int64_t c1 = cut1 ? eos : keys[m].prev1;
      const bool cut2 = cut1 || (keys[m].prev2 < 0 || keys[m].prev2 == eos);
      const int64_t c2 = cut2 ? eos : keys[m].prev2;
      const uint64_t m2 = (uint64_t(c0) * mult_[0]) ^ (uint64_t(c1) * mult_[1]);
      const uint64_t m3 = m2 ^ (uint64_t(c2) * mult_[2]);

      for (uint32_t h = 0; h < 16u; ++h) {
        uint64_t row = (((h < 8u) ? m2 : m3) % vocabs_[h]) + offsets_[h];
        if (row >= table_rows_) row = 0u;

        // 1. Fast L3/DRAM 88-byte direct row cache lookup (~40 ns)
        if (cache_get(row, local88)) {
          dequant_ple_row(local88, ple_type_, dst_base + size_t(m) * 2048u + h * 128u, 128u);
          continue;
        }

        // 2. Harvest already-resident XNU UBC pages via mincore() with zero disk I/O (~200 ns)
        const uint8_t* src_ptr = ple_ptr_ + row * 88u;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(src_ptr);
        const uintptr_t page_addr = (addr / page_sz_) * page_sz_;
        const uintptr_t end_page = ((addr + 87u) / page_sz_) * page_sz_;
        const size_t span = static_cast<size_t>((end_page - page_addr) + page_sz_);
        char vec[2] = {0, 0};
        if (::mincore(reinterpret_cast<const void*>(page_addr), span, vec) == 0 &&
            (vec[0] & 1) != 0 && (span <= page_sz_ || (vec[1] & 1) != 0)) {
          std::memcpy(local88, src_ptr, 88u);
          cache_put(row, local88);
          dequant_ple_row(local88, ple_type_, dst_base + size_t(m) * 2048u + h * 128u, 128u);
          continue;
        }

        // 3. Defer cold miss for sorted F_NOCACHE QD=8 pread (zero 16 KiB UBC eviction!)
        misses.push_back(MissRef{ple_fd_base_ + row * 88u, row, static_cast<uint16_t>(m),
                                 static_cast<uint16_t>(h)});
      }
    }

    if (misses.empty()) return;

    // Sort all missing rows across the entire batch by ascending file offset
    std::sort(misses.begin(), misses.end(),
              [](const MissRef& a, const MissRef& b) { return a.file_off < b.file_off; });

    // Deduplicate identical rows into unique pread jobs
    thread_local std::vector<UniqueJob> jobs;
    jobs.clear();
    jobs.reserve(misses.size());
    for (const auto& ms : misses) {
      if (jobs.empty() || jobs.back().row != ms.row) {
        jobs.push_back(UniqueJob{ms.file_off, ms.row, {}});
      }
    }

    run_pread_jobs(jobs.data(), static_cast<uint32_t>(jobs.size()), nullptr);

    // Dequantize every missing slot from the fetched 88-byte rows (already inserted in cache)
    size_t ji = 0u;
    for (const auto& ms : misses) {
      while (ji + 1u < jobs.size() && jobs[ji].row != ms.row) ++ji;
      dequant_ple_row(jobs[ji].data, ple_type_,
                      dst_base + size_t(ms.m) * 2048u + size_t(ms.h) * 128u, 128u);
    }
  }

  void start_async_fill(const PleTokenKey* keys, uint32_t count, float* dst_base) {
    if (!async_th_.joinable() || count == 0u) {
      fill_batch(keys, count, dst_base);
      return;
    }
    wait_async();
    {
      std::lock_guard<std::mutex> lk(async_mu_);
      async_mode_ = AsyncMode::FILL;
      async_count_ = std::min<uint32_t>(count, kMaxPrefillBatch);
      for (uint32_t i = 0; i < async_count_; ++i) async_keys_[i] = keys[i];
      async_dst_ = dst_base;
      async_running_ = true;
    }
    async_cv_.notify_one();
  }

  void start_async_spec_warm(const uint64_t* rows, uint32_t count) {
    if (!active_ || !async_th_.joinable() || count == 0u) return;
    wait_async();
    {
      std::lock_guard<std::mutex> lk(async_mu_);
      async_mode_ = AsyncMode::SPEC_WARM;
      async_count_ = std::min<uint32_t>(count, 32u);
      for (uint32_t i = 0; i < async_count_; ++i) async_warm_rows_[i] = rows[i];
      abort_spec_warm_.store(false, std::memory_order_release);
      async_running_ = true;
    }
    async_cv_.notify_one();
  }

  void wait_async() {
    if (!async_th_.joinable()) return;
    std::unique_lock<std::mutex> lk(async_mu_);
    async_done_cv_.wait(lk, [this]() { return !async_running_; });
  }

  void stop_and_wait_async() {
    abort_spec_warm_.store(true, std::memory_order_release);
    wait_async();
  }

 private:
  struct UniqueJob {
    uint64_t file_off = 0;
    uint64_t row = 0;
    uint8_t data[88] = {};
  };

  enum class AsyncMode { NONE, FILL, SPEC_WARM };

  static inline uint32_t set_index(uint64_t row) {
    return static_cast<uint32_t>((row * 0x9E3779B97F4A7C15ULL) >> 45);
  }

  inline bool cache_get(uint64_t row, uint8_t* out88) const {
    const uint32_t sidx = set_index(row);
    std::lock_guard<std::mutex> lk(shard_mu_[sidx & (kShards - 1u)]);
    const auto& s = sets_[sidx];
    for (uint32_t w = 0; w < kWays; ++w) {
      if (s.ways[w].tag == row) {
        std::memcpy(out88, s.ways[w].data, 88u);
        return true;
      }
    }
    return false;
  }

  inline void cache_put(uint64_t row, const uint8_t* in88) {
    const uint32_t sidx = set_index(row);
    std::lock_guard<std::mutex> lk(shard_mu_[sidx & (kShards - 1u)]);
    auto& s = sets_[sidx];
    for (uint32_t w = 0; w < kWays; ++w) {
      if (s.ways[w].tag == row) {
        return;
      }
      if (s.ways[w].tag == std::numeric_limits<uint64_t>::max()) {
        s.ways[w].tag = row;
        std::memcpy(s.ways[w].data, in88, 88u);
        return;
      }
    }
    const uint32_t victim = hands_[sidx] & (kWays - 1u);
    hands_[sidx] = static_cast<uint8_t>(victim + 1u);
    s.ways[victim].tag = row;
    std::memcpy(s.ways[victim].data, in88, 88u);
  }

  void execute_one_pread(UniqueJob& job) {
    ssize_t got = ::pread(ple_fd_, job.data, 88u, static_cast<off_t>(job.file_off));
    if (got != 88) {
      std::memcpy(job.data, ple_ptr_ + job.row * 88u, 88u);
    }
    cache_put(job.row, job.data);
  }

  void run_pread_jobs(UniqueJob* jobs, uint32_t n_jobs, const std::atomic<bool>* abort_flag) {
    if (n_jobs == 0u) return;
    if (n_jobs == 1u || io_workers_.empty()) {
      for (uint32_t i = 0; i < n_jobs; ++i) {
        if (abort_flag && abort_flag->load(std::memory_order_acquire)) break;
        execute_one_pread(jobs[i]);
      }
      return;
    }
    {
      std::lock_guard<std::mutex> lk(io_mu_);
      io_jobs_ = jobs;
      io_count_ = n_jobs;
      io_abort_ = abort_flag;
      io_next_.store(0u, std::memory_order_relaxed);
      io_active_workers_ = static_cast<uint32_t>(io_workers_.size());
      ++io_gen_;
    }
    io_cv_.notify_all();

    std::unique_lock<std::mutex> lk(io_mu_);
    io_done_cv_.wait(lk, [this]() { return io_active_workers_ == 0u; });
    io_jobs_ = nullptr;
    io_count_ = 0u;
    io_abort_ = nullptr;
  }

  void io_worker_loop() {
    uint64_t my_gen = 0;
    while (true) {
      UniqueJob* jobs = nullptr;
      uint32_t count = 0u;
      const std::atomic<bool>* abort_flag = nullptr;
      {
        std::unique_lock<std::mutex> lk(io_mu_);
        io_cv_.wait(lk, [this, my_gen]() { return io_stop_ || io_gen_ != my_gen; });
        if (io_stop_) return;
        my_gen = io_gen_;
        jobs = io_jobs_;
        count = io_count_;
        abort_flag = io_abort_;
      }
      while (true) {
        if (abort_flag && abort_flag->load(std::memory_order_acquire)) break;
        uint32_t idx = io_next_.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= count) break;
        execute_one_pread(jobs[idx]);
      }
      {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (--io_active_workers_ == 0u) {
          io_done_cv_.notify_one();
        }
      }
    }
  }

  void async_loop() {
    while (true) {
      AsyncMode mode = AsyncMode::NONE;
      uint32_t count = 0u;
      PleTokenKey keys[kMaxPrefillBatch];
      float* dst = nullptr;
      uint64_t warm_rows[32];
      {
        std::unique_lock<std::mutex> lk(async_mu_);
        async_cv_.wait(lk, [this]() { return async_stop_ || async_running_; });
        if (async_stop_) return;
        mode = async_mode_;
        count = async_count_;
        if (mode == AsyncMode::FILL) {
          for (uint32_t i = 0; i < count; ++i) keys[i] = async_keys_[i];
          dst = async_dst_;
        } else if (mode == AsyncMode::SPEC_WARM) {
          for (uint32_t i = 0; i < count; ++i) warm_rows[i] = async_warm_rows_[i];
        }
      }

      if (mode == AsyncMode::FILL) {
        fill_batch(keys, count, dst);
      } else if (mode == AsyncMode::SPEC_WARM && active_) {
        UniqueJob jobs[32];
        uint32_t nj = 0u;
        for (uint32_t i = 0; i < count; ++i) {
          if (abort_spec_warm_.load(std::memory_order_acquire)) break;
          const uint64_t r = warm_rows[i];
          if (cache_contains(r)) continue;
          jobs[nj++] = UniqueJob{ple_fd_base_ + r * 88u, r, {}};
        }
        if (nj > 0u && !abort_spec_warm_.load(std::memory_order_acquire)) {
          std::sort(jobs, jobs + nj,
                    [](const UniqueJob& a, const UniqueJob& b) { return a.file_off < b.file_off; });
          // Deduplicate sorted warm rows
          uint32_t u = 0u;
          for (uint32_t i = 0; i < nj; ++i) {
            if (u == 0u || jobs[u - 1u].row != jobs[i].row) jobs[u++] = jobs[i];
          }
          run_pread_jobs(jobs, u, &abort_spec_warm_);
        }
      }

      {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_running_ = false;
        async_mode_ = AsyncMode::NONE;
      }
      async_done_cv_.notify_all();
    }
  }

  const uint8_t* ple_ptr_ = nullptr;
  GgmlType ple_type_ = GgmlType::Q5_0;
  uint64_t row_bytes_ = 88u;
  uint64_t table_rows_ = 0u;
  uint64_t ple_fd_base_ = 0u;
  uint32_t eos_id_ = 248044u;
  uintptr_t page_sz_ = 16384u;
  std::vector<uint64_t> mult_;
  std::vector<uint64_t> offsets_;
  std::vector<uint64_t> vocabs_;

  bool active_ = false;
  int ple_fd_ = -1;
  std::vector<CacheSet> sets_;
  std::vector<uint8_t> hands_;
  mutable std::array<std::mutex, kShards> shard_mu_;

  std::mutex io_mu_;
  std::condition_variable io_cv_;
  std::condition_variable io_done_cv_;
  bool io_stop_ = false;
  uint64_t io_gen_ = 0;
  UniqueJob* io_jobs_ = nullptr;
  uint32_t io_count_ = 0u;
  const std::atomic<bool>* io_abort_ = nullptr;
  std::atomic<uint32_t> io_next_{0u};
  uint32_t io_active_workers_ = 0u;
  std::vector<std::thread> io_workers_;

  std::mutex async_mu_;
  std::condition_variable async_cv_;
  std::condition_variable async_done_cv_;
  bool async_stop_ = false;
  bool async_running_ = false;
  AsyncMode async_mode_ = AsyncMode::NONE;
  uint32_t async_count_ = 0u;
  PleTokenKey async_keys_[kMaxPrefillBatch];
  float* async_dst_ = nullptr;
  uint64_t async_warm_rows_[32] = {};
  std::atomic<bool> abort_spec_warm_{false};
  std::thread async_th_;
};

}  // namespace

static bool remap_experts(uint32_t batch, uint32_t width, const int32_t* slots, uint32_t capacity,
                          uint32_t* ids, uint32_t* groups, std::string& err,
                          uint32_t* hot_tiles = nullptr, uint32_t* indirect_args = nullptr,
                          uint32_t hot_thresh = 3u) {
  for (uint32_t i = 0; i < batch * 8u; ++i) {
    if (ids[i] >= width || slots[ids[i]] < 0 || uint32_t(slots[ids[i]]) >= capacity) {
      err = "Expert fill left an invalid slot";
      return false;
    }
    ids[i] = uint32_t(slots[ids[i]]);
  }
  if (batch > 1u) {
    const bool hot_enable = (hot_tiles != nullptr && indirect_args != nullptr && batch >= 16u);
    const uint32_t cold_cap = hot_enable ? 256u : (batch * 9u);
    uint32_t total_cold = 0u;
    for (uint32_t i = 0; i < cold_cap; ++i) {
      uint32_t& header = groups[4u * i];
      if ((header >> 16) != 0u) total_cold = i + 1u;
      const uint32_t key = header & 0xffffu;
      if (!key) continue;
      if (key > width || slots[key - 1u] < 0 || uint32_t(slots[key - 1u]) >= capacity ||
          uint32_t(slots[key - 1u]) >= 65535u) {
        err = "Invalid grouped expert slot";
        return false;
      }
      header = (header & 0xffff0000u) | (uint32_t(slots[key - 1u]) + 1u);
    }
    if (hot_enable) {
      const uint32_t eff_ht = std::clamp<uint32_t>(hot_thresh, 1u, 5u);
      const uint32_t n_sh_hot = (batch + 15u) >> 4;
      const uint32_t n_pairs = batch * 8u;
      const uint32_t hot_cap = std::min<uint32_t>(
          1024u, n_sh_hot + std::min<uint32_t>(256u, n_pairs / eff_ht) + (n_pairs >> 4) + 4u);
      uint32_t total_hot = 0u;
      for (uint32_t i = 0; i < hot_cap; ++i) {
        uint32_t& header = hot_tiles[4u * i];
        if ((header >> 16) != 0u) total_hot = i + 1u;
        const uint32_t key = header & 0xffffu;
        if (!key) continue;
        if (key > width || slots[key - 1u] < 0 || uint32_t(slots[key - 1u]) >= capacity ||
            uint32_t(slots[key - 1u]) >= 65535u) {
          err = "Invalid hot MMA16 expert slot";
          return false;
        }
        header = (header & 0xffff0000u) | (uint32_t(slots[key - 1u]) + 1u);
      }
      const uint32_t cy = total_cold;
      const uint32_t hy = total_hot;
      const uint32_t sy = n_sh_hot;
      const uint32_t ry = (total_hot > n_sh_hot) ? (total_hot - n_sh_hot) : 0u;
      indirect_args[0]  = 128u; indirect_args[1]  = cy; indirect_args[2]  = 1u;
      indirect_args[3]  = 512u; indirect_args[4]  = cy; indirect_args[5]  = 1u;
      indirect_args[6]  = 16u;  indirect_args[7]  = hy; indirect_args[8]  = 1u;
      indirect_args[9]  = 32u;  indirect_args[10] = hy; indirect_args[11] = 1u;
      indirect_args[12] = 16u;  indirect_args[13] = sy; indirect_args[14] = 1u;
      indirect_args[15] = 16u;  indirect_args[16] = ry; indirect_args[17] = 1u;
      indirect_args[18] = 32u;  indirect_args[19] = sy; indirect_args[20] = 1u;
      indirect_args[21] = 32u;  indirect_args[22] = ry; indirect_args[23] = 1u;
    }
  }
  return true;
}

struct Qwen4Engine::Impl {
  GgufFile gguf, external_ple;
  ExpertModelLayout layout;
  ExpertProfile profile;
  ExpertCacheManager expert_cache;
  std::string profile_path;
  bool dynamic_moe = false;
  bool soft_moe_active = false;
  SoftMoeManager soft_moe;
  // [Q4_32, Q4_K, Q5_K, Q6_K, Q8_0][32/64 rows][strict/configured]
  id<MTLComputePipelineState> dense_mma[5][2][2] = {};
  id<MTLComputePipelineState> pso_quant = nil;
  id<MTLComputePipelineState> pso_mpp[3] = {};
  id<MTLComputePipelineState> pso_pool_gate[2] = {}, pso_pool_down[2] = {};
  id<MTLComputePipelineState> pso_pool_gate_mma16 = nil, pso_pool_down_mma16 = nil;
  bool profiling = false;
  bool profile_dirty = false;
  uint32_t window = kMaxTrunkExpertLayers;
  id<MTLBuffer> b_trap = nil, b_identity = nil, b_obs = nil;
  id<MTLComputePipelineState> pso_saliency = nil;
  Tokenizer tok;
  Qwen4Stats stats;

  uint32_t n_layers = 40;
  uint32_t vocab_size = 248320;
  uint32_t max_seq = 2048;
  using Tier = QsaTieredKvManager;
  FlashKvConfig kv_config;
  std::unique_ptr<Tier> tier;
  std::unique_ptr<PersistentHybridPrefixStore> disk;
  uint32_t phys_seq = 2048, raw_mask = UINT32_MAX;
  uint32_t write_start = 0, decode_step = 0, mtp_start = 0, mtp_end = 0, mtp_pending = 0;
  bool exact_batch = false, prefilling = false, kv_write_pending = false;
  std::array<bool, 11> refresh{};
  std::string kv_error;
  id<MTLBuffer> b_want = nil, b_exact = nil;
  id<MTLComputePipelineState> pso_tier = nil, pso_tier_mb = nil;
  uint64_t index_bytes() const {
    return (uint64_t(Tier::kIdxRawRingTokens) + (max_seq + 3u) / 4u) * 256u;
  }
  float eps = 1e-6f;
  float freq_base = 1e7f;

  // PLE CPU mmap metadata + 192 MiB direct 88-byte row accelerator
  const uint8_t* ple_table_ptr = nullptr;
  GgmlType ple_table_type = GgmlType::Q5_0;
  uint64_t ple_table_row_bytes = 88u;
  uint64_t ple_table_rows = 0;
  uint32_t ple_eos_id = 248044;
  std::vector<uint64_t> ple_mult;
  std::vector<uint64_t> ple_offsets;
  std::vector<uint64_t> ple_vocabs;
  PleAccelerator ple_accel;

  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLBinaryArchive> archive = nil;
  id<MTLResidencySet> res_set API_AVAILABLE(macos(15.0)) = nil;

  // PSOs
  id<MTLComputePipelineState> pso_embed_hc = nil;
  id<MTLComputePipelineState> pso_embed_hc_mb = nil;
  id<MTLComputePipelineState> pso_vis_override_hc_mb = nil;
  id<MTLComputePipelineState> pso_hc_norm = nil;
  id<MTLComputePipelineState> pso_hc_gate_mix = nil;
  id<MTLComputePipelineState> pso_hc_combine = nil;
  id<MTLComputePipelineState> pso_hc_combine_mb = nil;
  id<MTLComputePipelineState> pso_gemv_q4k = nil;
  id<MTLComputePipelineState> pso_gemv_q5k = nil;
  id<MTLComputePipelineState> pso_gemv_q6k = nil;
  id<MTLComputePipelineState> pso_gemv_q8_0 = nil;
  id<MTLComputePipelineState> pso_gemv_q4_32 = nil;
  id<MTLComputePipelineState> pso_ple_fuse = nil;
  id<MTLComputePipelineState> pso_gdn_conv = nil;
  id<MTLComputePipelineState> pso_gdn_l2 = nil;
  id<MTLComputePipelineState> pso_gdn_step = nil;
  id<MTLComputePipelineState> pso_attn_rope_kv = nil;
  id<MTLComputePipelineState> pso_flash_d256 = nil;
  id<MTLComputePipelineState> pso_flash_reduce = nil;
  id<MTLComputePipelineState> pso_moe_logits = nil;
  id<MTLComputePipelineState> pso_moe_topk = nil;
  id<MTLComputePipelineState> pso_moe_gate_up[kNumExpertQuantTypes] = {};
  id<MTLComputePipelineState> pso_moe_down[kNumExpertQuantTypes] = {};
  id<MTLComputePipelineState> pso_argmax1 = nil;
  id<MTLComputePipelineState> pso_argmax2 = nil;
  id<MTLComputePipelineState> pso_mtp_prep = nil;
  id<MTLComputePipelineState> pso_mtp_prep_mb = nil;
  id<MTLComputePipelineState> pso_gemv_q4k_m2 = nil;
  id<MTLComputePipelineState> pso_gemv_q5k_m2 = nil;
  id<MTLComputePipelineState> pso_gemv_q6k_m2 = nil;
  id<MTLComputePipelineState> pso_gemv_q8_0_m2 = nil;
  id<MTLComputePipelineState> pso_gemv_q4_32_m2 = nil;
  id<MTLComputePipelineState> pso_ple_fuse_db = nil;
  id<MTLComputePipelineState> pso_gdn_conv_db = nil;
  id<MTLComputePipelineState> pso_gdn_step_db = nil;
  // Batched M=B Prefill + SLC-Coalesced MoE + Simdgroup MMA PSOs
  id<MTLComputePipelineState> pso_gemm_q4_32_mb = nil;
  id<MTLComputePipelineState> pso_gemm_q4_32_2row_mb = nil;
  id<MTLComputePipelineState> pso_gemm_q4k_mb = nil;
  id<MTLComputePipelineState> pso_gemm_q5k_mb = nil;
  id<MTLComputePipelineState> pso_gemm_q6k_mb = nil;
  id<MTLComputePipelineState> pso_gemm_q8_0_2row_mb = nil;
  id<MTLComputePipelineState> pso_gemm_bf16_mb = nil;
  id<MTLComputePipelineState> pso_gemm_f16_mb = nil;
  id<MTLComputePipelineState> pso_gemm_f32_mb = nil;
  id<MTLComputePipelineState> pso_moe_logits_mb = nil;
  id<MTLComputePipelineState> pso_moe_logits_mma_mb = nil;
  id<MTLComputePipelineState> pso_moe_topk_mb = nil;
  id<MTLComputePipelineState> pso_moe_gate_up_slc_mb[kNumExpertQuantTypes] = {};
  id<MTLComputePipelineState> pso_moe_gate_up_mma16_mb[kNumExpertQuantTypes] = {};
  id<MTLComputePipelineState> pso_moe_down_grp_mb[kNumExpertQuantTypes] = {};
  id<MTLComputePipelineState> pso_moe_down_mma16_mb[kNumExpertQuantTypes] = {};
  id<MTLComputePipelineState> pso_moe_down_reduce9_mb = nil;
  id<MTLComputePipelineState> pso_tap_hc_mean_mb = nil;
  id<MTLComputePipelineState> pso_tap_cur_mb = nil;
  // Phase-2 Batched GDN & GQA/QSA Prefill PSOs
  id<MTLComputePipelineState> pso_gdn_conv_mb = nil;
  id<MTLComputePipelineState> pso_gdn_copy_hist = nil;
  id<MTLComputePipelineState> pso_gdn_l2_mb = nil;
  id<MTLComputePipelineState> pso_gdn_recur_reg_mb = nil;
  id<MTLComputePipelineState> pso_gdn_norm_gate_mb = nil;
  id<MTLComputePipelineState> pso_attn_rope_kv_mb = nil;
  id<MTLComputePipelineState> pso_idx_k_store_mb = nil;
  id<MTLComputePipelineState> pso_idx_k_pool_mb = nil;
  id<MTLComputePipelineState> pso_flash_prefill_d256_mb = nil;
  id<MTLComputePipelineState> pso_idx_q_norm_rope_mb = nil;
  id<MTLComputePipelineState> pso_idx_score_blocks_mb = nil;
  id<MTLComputePipelineState> pso_idx_topk_select_mb = nil;
  id<MTLComputePipelineState> pso_flash_prefill_d256_qsa_mb = nil;
  // QSA Block-4 Lightning Indexer PSOs
  id<MTLComputePipelineState> pso_idx_k_store_pool = nil;
  id<MTLComputePipelineState> pso_idx_q_norm_rope = nil;
  id<MTLComputePipelineState> pso_idx_score_blocks = nil;
  id<MTLComputePipelineState> pso_idx_topk_select = nil;
  id<MTLComputePipelineState> pso_flash_d256_qsa = nil;

  // Global weights
  BufSlice tok_embd;
  GgmlType tok_embd_type = GgmlType::Q4_K;
  uint32_t tok_embd_fmt = 0u;
  BufSlice out_hc_norm;
  Q4eMat out_hc_down, out_hc_up, lm_head;
  std::vector<Q4eLayer> layers;
  Q4eMtpLayer mtp;
  uint32_t num_state_slots = 2u;
  int cur_db = 0; // Active ring slot for DeltaNet & PLE state!

  // DFlash2 Block-Diffusion Drafter + 4-Gram Context Lookup
  std::unique_ptr<DFlash2Drafter> dflash;
  bool dflash_active = false;
  bool dflash_kv_synced = true;
  bool dflash_tap_hc_mixed = false; // true when dflash.target_feature == "hc_mixed"
  bool enable_ngram = true;
  uint32_t dflash_max_draft = 7u;
  uint32_t dflash_n_taps = 0u;
  std::vector<int32_t> dflash_tap_idx; // [n_layers], -1 if not tapped
  // On-demand lazy DFlash2 metadata (deferred on default temp==0 to save ~860-924 MiB RAM!)
  std::string lazy_dflash_path;
  DFlash2LoadOptions lazy_dflash_opts;
  int32_t lazy_dflash_mask_override = -1;
  const uint8_t* lm_head_host_ptr = nullptr;
  GgmlType lm_head_ggml_type = GgmlType::Q6_K;
  bool lazy_dflash_tried = false;

  // 4-Slot Longest-Prefix-Match LRU Hybrid State + KV Cache
  static constexpr size_t kMaxPrefixSlots = 4u;
  VisionMetadata active_vision_spans;
  std::vector<RopePosition> active_pos_3d;
  bool active_force_1d_rope = false;
  int32_t active_rope_delta = 0;
  id<MTLBuffer> b_pos_3d = nil;
  id<MTLBuffer> b_vis_override = nil;
  id<MTLBuffer> b_vis_slot_map = nil;
  id<MTLBuffer> b_mtp_vis_override = nil;
  id<MTLBuffer> b_mtp_vis_slot_map = nil;
  std::vector<int32_t> active_seq;
  std::vector<float> active_last_res_hc; // 8192 floats when !active_seq.empty()
  std::vector<HybridCheckpoint> prefix_slots;
  uint64_t prefix_lru_clock = 0u;

  // Scratch buffers (sized to scratch_batch: 64..128 in dynamic Flash-MoE, 512 in full residency)
  uint32_t scratch_batch = kMaxPrefillBatch;
  uint32_t moe_hot_thresh = 3u;           // 1..5 (env MD_QWEN4_MOE_HOT_THRESH, default 3)
  bool use_moe_indirect = true;           // 0/1  (env MD_QWEN4_MOE_INDIRECT, default 1)
  id<MTLBuffer> b_res_hc = nil;           // [scratch_batch * 8192] f32
  id<MTLBuffer> b_mtp_eh = nil;           // [scratch_batch * 4 * 4096] f32
  id<MTLBuffer> b_mtp_res = nil;          // [scratch_batch * 8192] f32 (isolated from trunk b_res_hc!)
  id<MTLBuffer> b_mtp_pending_h = nil;    // [9 * 8192] f32 queued trunk hidden states for MTP KV sync
  id<MTLBuffer> b_mtp_toks = nil;         // [scratch_batch] u32 next_toks for batched MTP KV sync
  id<MTLBuffer> b_xn = nil;               // [8 * 8192] f32
  id<MTLBuffer> b_hc_lo = nil;            // [8 * 260] f32
  id<MTLBuffer> b_hc_gate = nil;          // [8 * 8192] f32
  id<MTLBuffer> b_cur = nil;              // [8 * 2048] f32
  id<MTLBuffer> b_ple_emb = nil;          // [32 * 2048] f32
  id<MTLBuffer> b_ple_key = nil;          // [8 * 8192] f32
  id<MTLBuffer> b_ple_val = nil;          // [8 * 2048] f32
  id<MTLBuffer> b_qkvz = nil;             // [kMaxPrefillBatch * 12288] f32
  id<MTLBuffer> b_qkv_conv = nil;         // [kMaxPrefillBatch * 8192] f32
  id<MTLBuffer> b_gdn_hist_tmp = nil;     // [3 * 8192] f32 staged GDN conv history
  id<MTLBuffer> b_ba = nil;               // [kMaxPrefillBatch * 64] f32
  id<MTLBuffer> b_beta = nil;             // [kMaxPrefillBatch * 32] f32
  id<MTLBuffer> b_gate = nil;             // [kMaxPrefillBatch * 32] f32
  id<MTLBuffer> b_qfull = nil;            // [8 * 8192] f32
  id<MTLBuffer> b_k = nil;                // [8 * 512] f32
  id<MTLBuffer> b_v = nil;                // [8 * 512] f32
  id<MTLBuffer> b_q16 = nil;              // [4096] f16
  id<MTLBuffer> b_po = nil;               // [16 * 32 * 256] f32
  id<MTLBuffer> b_pml = nil;              // [16 * 32 * 2] f32
  id<MTLBuffer> b_attn_out = nil;         // [8 * 4096] f32
  id<MTLBuffer> b_moe_logits = nil;       // [8 * 256] f32
  id<MTLBuffer> b_sh_gate = nil;          // [8] f32
  id<MTLBuffer> b_moe_ids = nil;          // [8 * 8] u32
  id<MTLBuffer> b_moe_wts = nil;          // [8 * 8] f32
  id<MTLBuffer> b_moe_sched = nil;        // [9 * kMaxPrefillBatch] uint4 cold schedule
  id<MTLBuffer> b_moe_hot_tiles = nil;    // [1024] uint4 hot MMA16 tiles
  id<MTLBuffer> b_moe_hot_ts = nil;       // [9 * kMaxPrefillBatch] u32 hot (b<<4)|slot
  id<MTLBuffer> b_moe_indirect = nil;     // [8 * 3] u32 MTLDispatchThreadgroupsIndirectArguments
  id<MTLBuffer> b_moe_act = nil;          // [kMaxPrefillBatch * 9 * 512] f32
  id<MTLBuffer> b_moe_uexps = nil;        // [64] u32
  id<MTLBuffer> b_moe_ucnt = nil;         // [1] u32
  id<MTLBuffer> b_moe_mask = nil;         // [65] u32
  id<MTLBuffer> b_moe_slot_wt = nil;      // [65 * 8] f32
  id<MTLBuffer> b_moe_down_partial = nil; // [8 * 9 * 2048] f32 (576 KB grouped down_out)
  id<MTLBuffer> b_dflash_taps = nil;      // [8 * n_taps * 2048] f32
  id<MTLBuffer> b_idx_q = nil;            // [8 * 512] f32
  id<MTLBuffer> b_idx_k = nil;            // [8 * 128] f32
  id<MTLBuffer> b_idx_q_rot = nil;        // [512] f32
  id<MTLBuffer> b_idx_scores = nil;       // [max_seq / 4] f32
  id<MTLBuffer> b_qsa_sel_pos = nil;      // [2056] u32
  id<MTLBuffer> b_logits = nil;           // [8 or 2 * 248320] f32
  id<MTLBuffer> b_argmax_v = nil;         // [64] f32
  id<MTLBuffer> b_argmax_i = nil;         // [64] u32
  id<MTLBuffer> b_argmax_out = nil;       // [8] u32

  std::vector<id<MTLAllocation>> residency_allocs;

  ~Impl() {
    ple_accel.shutdown();
    if (@available(macOS 15.0, *)) {
      if (res_set && queue) {
        [queue removeResidencySet:res_set];
        [res_set endResidency];
      }
    }
  }

  id<MTLComputePipelineState> make_pso(NSString* name, std::string& err) {
    id<MTLFunction> fn = [library newFunctionWithName:name];
    if (!fn) { err = std::string("Missing Qwen4 Metal fn: ") + [name UTF8String]; return nil; }
    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    if (archive) desc.binaryArchives = @[ archive ];
    NSError* nsErr = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithDescriptor:desc
                                                                            options:MTLPipelineOptionNone
                                                                         reflection:nil
                                                                              error:&nsErr];
    if (!pso) {
      err = std::string("Qwen4 PSO failed for ") + [name UTF8String] + ": " +
            (nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
      return nil;
    }
    if (archive) [archive addComputePipelineFunctionsWithDescriptor:desc error:nil];
    return pso;
  }

  bool init_metal(const Qwen4LoadOptions& opts, std::string& err) {
    auto t0 = std::chrono::steady_clock::now();
    device = MTLCreateSystemDefaultDevice();
    if (!device) { err = "No Metal device"; return false; }
    queue = [device newCommandQueue];
    if (!queue) { err = "Failed creating MTLCommandQueue"; return false; }

    std::ifstream ifs(opts.shader_path);
    if (!ifs) { err = "Cannot open Qwen4 shader: " + opts.shader_path; return false; }
    std::stringstream ss; ss << ifs.rdbuf();
    std::string src = ss.str();

    MTLCompileOptions* copts = [[MTLCompileOptions alloc] init];
    copts.mathMode = MTLMathModeFast;
    NSError* nsErr = nil;
    library = [device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                   options:copts error:&nsErr];
    if (!library) {
      err = std::string("Qwen4 shader compile error: ") + (nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
      return false;
    }

    auto precision = opts.prefill_precision;
    const char* env = std::getenv("MAKO_PREFILL_PREC");
    if ((env && *env && !parse_qwen4_prefill_precision(env, precision)) ||
        static_cast<uint32_t>(precision) > static_cast<uint32_t>(Qwen4PrefillPrecision::MPP)) {
      err = "Invalid prefill precision";
      return false;
    }
    stats.prefill_precision = qwen4_prefill_precision_name(precision);
    if (precision == Qwen4PrefillPrecision::MPP) {
      copts.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
      NSString* msl = [@"#define Q4E_MPP 1\n" stringByAppendingString:
          [NSString stringWithUTF8String:src.c_str()]];
      id<MTLLibrary> mpp = [device newLibraryWithSource:msl options:copts error:&nsErr];
      if (!mpp) {
        err = nsErr ? nsErr.localizedDescription.UTF8String : "MPP library compilation failed";
        return false;
      }
      NSArray<NSString*>* names = @[@"q4e_mpp_q4_32", @"q4e_mpp_q4k", @"q4e_mpp_q6k"];
      for (NSUInteger i = 0; i < names.count; ++i) {
        id<MTLFunction> fn = [mpp newFunctionWithName:names[i]];
        if (!fn) { err = "Missing MPP kernel: " + std::string(names[i].UTF8String); return false; }
        pso_mpp[i] = [device newComputePipelineStateWithFunction:fn error:&nsErr];
        if (!pso_mpp[i]) {
          err = nsErr ? nsErr.localizedDescription.UTF8String : "MPP pipeline compilation failed";
          return false;
        }
      }
      stats.mpp_active = true;
    }
    std::string dev_name = [[device name] UTF8String];
    std::string vcache;
    if (!opts.cache_path.empty()) {
      vcache = opts.cache_path + "." + fnv1a_64_hex(src, dev_name);
      NSString* nsPath = [NSString stringWithUTF8String:vcache.c_str()];
      NSURL* url = [NSURL fileURLWithPath:nsPath];
      MTLBinaryArchiveDescriptor* ad = [[MTLBinaryArchiveDescriptor alloc] init];
      if ([[NSFileManager defaultManager] fileExistsAtPath:nsPath]) {
        ad.url = url;
        archive = [device newBinaryArchiveWithDescriptor:ad error:nil];
        if (archive) stats.binary_archive_hit = true;
      }
      if (!archive) {
        ad.url = nil;
        archive = [device newBinaryArchiveWithDescriptor:ad error:nil];
      }
    }

    #define LP(f, n) do { f = make_pso(@n, err); if (!f) return false; } while (0)
    LP(pso_quant, "q4e_gemm_quant_mb");
    LP(pso_pool_gate[0], "q4e_moe_gate_up_soft");
    LP(pso_pool_gate[1], "q4e_moe_gate_up_soft_slc_mb");
    LP(pso_pool_down[0], "q4e_moe_down_reduce_soft");
    LP(pso_pool_down[1], "q4e_moe_down_soft_grp_mb");
    for (uint32_t f = 4; f < kNumExpertQuantTypes; ++f) {
      pso_moe_gate_up[f] = pso_pool_gate[0];
      pso_moe_gate_up_slc_mb[f] = pso_pool_gate[1];
      pso_moe_down[f] = pso_pool_down[0];
      pso_moe_down_grp_mb[f] = pso_pool_down[1];
    }
    NSString* suffix = precision == Qwen4PrefillPrecision::FP32 ? @"_mb" :
        precision == Qwen4PrefillPrecision::FP16_ACT ? @"_fp16act_mb" : @"_fp16smem_mb";
    pso_pool_gate_mma16 = make_pso([@"q4e_moe_gate_up_soft_mma16" stringByAppendingString:suffix], err);
    if (!pso_pool_gate_mma16) return false;
    pso_pool_down_mma16 = make_pso([@"q4e_moe_down_soft_mma16" stringByAppendingString:suffix], err);
    if (!pso_pool_down_mma16) return false;
    NSArray<NSString*>* formats = @[@"q4_32", @"q4k", @"q5k", @"q6k", @"q8_0"];
    for (NSUInteger i = 0; i < formats.count; ++i) {
      for (unsigned wide = 0; wide < 2; ++wide) {
        NSString* base = [NSString stringWithFormat:@"q4e_gemm_%@_mma%@", formats[i], wide ? @"" : @"32"];
        auto& pair = dense_mma[i][wide];
        pair[0] = make_pso([base stringByAppendingString:@"_mb"], err);
        if (!pair[0]) return false;
        pair[1] = precision == Qwen4PrefillPrecision::FP32 ? pair[0] :
            make_pso([base stringByAppendingString:suffix], err);
        if (!pair[1]) return false;
      }
    }
    LP(pso_embed_hc, "q4e_embed_hc_init_q4k");
    LP(pso_embed_hc_mb, "q4e_embed_hc_init_mb");
    LP(pso_vis_override_hc_mb, "q4e_vis_override_hc_mb");
    LP(pso_hc_norm, "q4e_hc_norm");
    LP(pso_hc_gate_mix, "q4e_hc_gate_mix");
    LP(pso_hc_combine, "q4e_hc_combine");
    LP(pso_hc_combine_mb, "q4e_hc_combine_mb");
    LP(pso_gemv_q4k, "q4e_gemv_q4k_f32");
    LP(pso_gemv_q5k, "q4e_gemv_q5k_f32");
    LP(pso_gemv_q6k, "q4e_gemv_q6k_f32");
    LP(pso_gemv_q8_0, "q4e_gemv_q8_0_f32");
    LP(pso_gemv_q4_32, "q4e_gemv_q4_32_f32");
    LP(pso_ple_fuse, "q4e_ple_fuse");
    LP(pso_gdn_conv, "q4e_gdn_conv_silu");
    LP(pso_gdn_l2, "q4e_gdn_l2norm_qk");
    LP(pso_gdn_step, "q4e_gdn_step_norm");
    LP(pso_attn_rope_kv, "q4e_attn_qknorm_rope_kv");
    LP(pso_flash_d256, "q4e_flash_decode_d256");
    LP(pso_flash_reduce, "q4e_flash_reduce_gated");
    LP(pso_saliency, "q4e_moe_saliency");
    LP(pso_moe_logits, "q4e_moe_router_logits");
    LP(pso_moe_topk, "q4e_moe_router_topk");
    LP(pso_moe_gate_up[0], "q4e_moe_gate_up_q4k");
    LP(pso_moe_gate_up[1], "q4e_moe_gate_up_q5k");
    LP(pso_moe_gate_up[2], "q4e_moe_gate_up_q6k");
    LP(pso_moe_gate_up[3], "q4e_moe_gate_up_q8_0");
    LP(pso_moe_down[0], "q4e_moe_down_reduce_q4k");
    LP(pso_moe_down[1], "q4e_moe_down_reduce_q5k");
    LP(pso_moe_down[2], "q4e_moe_down_reduce_q6k");
    LP(pso_moe_down[3], "q4e_moe_down_reduce_q8_0");
    LP(pso_argmax1, "q4e_argmax_stage1");
    LP(pso_argmax2, "q4e_argmax_stage2");
    LP(pso_mtp_prep, "q4e_mtp_prep");
    LP(pso_mtp_prep_mb, "q4e_mtp_prep_mb");
    LP(pso_gemv_q4k_m2, "q4e_gemv_q4k_m2");
    LP(pso_gemv_q5k_m2, "q4e_gemv_q5k_m2");
    LP(pso_gemv_q6k_m2, "q4e_gemv_q6k_m2");
    LP(pso_gemv_q8_0_m2, "q4e_gemv_q8_0_m2");
    LP(pso_gemv_q4_32_m2, "q4e_gemv_q4_32_m2");
    LP(pso_ple_fuse_db, "q4e_ple_fuse_db");
    LP(pso_gdn_conv_db, "q4e_gdn_conv_silu_db");
    LP(pso_gdn_step_db, "q4e_gdn_step_norm_db");
    LP(pso_gemm_q4_32_mb, "q4e_gemm_q4_32_mb");
    LP(pso_gemm_q4_32_2row_mb, "q4e_gemm_q4_32_2row_mb");
    LP(pso_gemm_q4k_mb, "q4e_gemm_q4k_mb");
    LP(pso_gemm_q5k_mb, "q4e_gemm_q5k_mb");
    LP(pso_gemm_q6k_mb, "q4e_gemm_q6k_mb");
    LP(pso_gemm_q8_0_2row_mb, "q4e_gemm_q8_0_2row_mb");
    LP(pso_gemm_bf16_mb, "q4e_gemm_bf16_mb");
    LP(pso_gemm_f16_mb, "q4e_gemm_f16_mb");
    LP(pso_gemm_f32_mb, "q4e_gemm_f32_mb");
    LP(pso_moe_logits_mb, "q4e_moe_logits_mb");
    LP(pso_moe_logits_mma_mb, "q4e_moe_logits_mma_mb");
    LP(pso_moe_topk_mb, "q4e_moe_topk_mb");
    LP(pso_gdn_conv_mb, "q4e_gdn_conv_mb");
    LP(pso_gdn_copy_hist, "q4e_gdn_copy_hist");
    LP(pso_gdn_l2_mb, "q4e_gdn_l2_mb");
    LP(pso_gdn_recur_reg_mb, "q4e_gdn_recur_reg_mb");
    LP(pso_gdn_norm_gate_mb, "q4e_gdn_norm_gate_mb");
    LP(pso_attn_rope_kv_mb, "q4e_attn_qknorm_rope_kv_mb");
    LP(pso_idx_k_store_mb, "q4e_idx_k_store_mb");
    LP(pso_idx_k_pool_mb, "q4e_idx_k_pool_mb");
    LP(pso_flash_prefill_d256_mb, "q4e_flash_prefill_d256_mb");
    LP(pso_idx_q_norm_rope_mb, "q4e_idx_q_norm_rope_mb");
    LP(pso_idx_score_blocks_mb, "q4e_idx_score_blocks_mb");
    LP(pso_idx_topk_select_mb, "q4e_idx_topk_select_mb");
    LP(pso_flash_prefill_d256_qsa_mb, "q4e_flash_prefill_d256_qsa_mb");
    LP(pso_moe_gate_up_slc_mb[0], "q4e_moe_gate_up_slc_mb");
    LP(pso_moe_gate_up_slc_mb[1], "q4e_moe_gate_up_q5k_slc_mb");
    LP(pso_moe_gate_up_slc_mb[2], "q4e_moe_gate_up_q6k_slc_mb");
    LP(pso_moe_gate_up_slc_mb[3], "q4e_moe_gate_up_q8_0_slc_mb");
    LP(pso_moe_down_grp_mb[0], "q4e_moe_down_q4k_grp_mb");
    LP(pso_moe_down_grp_mb[1], "q4e_moe_down_q5k_grp_mb");
    LP(pso_moe_down_grp_mb[2], "q4e_moe_down_q6k_grp_mb");
    LP(pso_moe_down_grp_mb[3], "q4e_moe_down_q8_0_grp_mb");
    for (unsigned f = 0; f < 4; ++f) {
      NSString* gate_name = [NSString stringWithFormat:@"q4e_moe_gate_up_%@_mma16%@", formats[f+1], suffix];
      NSString* down_name = [NSString stringWithFormat:@"q4e_moe_down_%@_mma16%@", formats[f+1], suffix];
      pso_moe_gate_up_mma16_mb[f] = make_pso(gate_name, err);
      if (!pso_moe_gate_up_mma16_mb[f]) return false;
      pso_moe_down_mma16_mb[f] = make_pso(down_name, err);
      if (!pso_moe_down_mma16_mb[f]) return false;
    }
    LP(pso_moe_down_reduce9_mb, "q4e_moe_down_reduce9_mb");
    LP(pso_tap_hc_mean_mb, "q4e_tap_hc_mean_mb");
    LP(pso_tap_cur_mb, "q4e_tap_cur_mb");
    LP(pso_idx_k_store_pool, "q4e_idx_k_store_pool");
    LP(pso_idx_q_norm_rope, "q4e_idx_q_norm_rope");
    LP(pso_idx_score_blocks, "q4e_idx_score_blocks");
    LP(pso_idx_topk_select, "q4e_idx_topk_select");
    LP(pso_flash_d256_qsa, "q4e_flash_decode_d256_qsa");
    #undef LP

    if (archive && !vcache.empty() && !stats.binary_archive_hit) {
      [archive serializeToURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:vcache.c_str()]] error:nil];
    }
    stats.shader_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }

  // On-demand DFlash2 hot-attach + recurrent state ring expansion (2 -> dflash_max_draft+2).
  // Called only when temperature > 0 (or non-MTP / MAKO_DFLASH_ALWAYS=1) so default temp==0
  // never pays the ~482 MiB DFlash2 weight + ~378-442 MiB extra state-slot memory tax.
  bool ensure_dflash_loaded() {
    if (dflash_active && dflash != nullptr) return true;
    if (lazy_dflash_tried || lazy_dflash_path.empty() || !lm_head_host_ptr) return false;
    lazy_dflash_tried = true;

    auto drafter = std::make_unique<DFlash2Drafter>();
    std::string df_err;
    if (!drafter->load(lazy_dflash_path, lazy_dflash_opts, device, queue,
                       tok_embd.buf, tok_embd.off,
                       lm_head_host_ptr, lm_head_ggml_type, vocab_size,
                       lazy_dflash_mask_override, df_err, tok_embd_type)) {
      std::fprintf(stderr, "[Qwen4] Lazy DFlash2 hot-attach skipped (%s): %s; falling back to M=1.\n",
                   lazy_dflash_path.c_str(), df_err.c_str());
      return false;
    }

    const auto& cfg = drafter->config();
    uint32_t max_blk_draft = (cfg.block_size > 1u) ? (cfg.block_size - 1u) : 1u;
    uint32_t eff_max_draft = std::min<uint32_t>(dflash_max_draft, max_blk_draft);
    uint32_t needed_slots = std::min<uint32_t>(kMaxStateSlots, std::max<uint32_t>(num_state_slots, eff_max_draft + 2u));

    std::vector<id<MTLAllocation>> new_allocs;
    uint64_t added_state_bytes = 0u;
    for (uint32_t il = 0; il < n_layers; ++il) {
      auto& lw = layers[il];
      if (lw.has_ple) {
        for (uint32_t b = num_state_slots; b < needed_slots; ++b) {
          id<MTLBuffer> buf = [device newBufferWithLength:9u * 8192u * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
          if (!buf) {
            std::fprintf(stderr, "[Qwen4] Lazy DFlash2 OOM expanding PLE state ring.\n");
            return false;
          }
          std::memset(buf.contents, 0, buf.length);
          lw.ple_conv_hist[b] = buf;
          new_allocs.push_back(buf);
          added_state_bytes += buf.length;
        }
      }
      if (lw.is_recr) {
        for (uint32_t b = num_state_slots; b < needed_slots; ++b) {
          id<MTLBuffer> ch = [device newBufferWithLength:3u * 8192u * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
          id<MTLBuffer> st = [device newBufferWithLength:32u * 128u * 128u * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
          if (!ch || !st) {
            std::fprintf(stderr, "[Qwen4] Lazy DFlash2 OOM expanding GDN state ring.\n");
            return false;
          }
          std::memset(ch.contents, 0, ch.length);
          std::memset(st.contents, 0, st.length);
          lw.gdn_conv_hist[b] = ch;
          lw.gdn_state[b] = st;
          new_allocs.push_back(ch);
          new_allocs.push_back(st);
          added_state_bytes += ch.length + st.length;
        }
      }
    }

    uint32_t n_taps = static_cast<uint32_t>(cfg.target_layers.size());
    if (n_taps > 0u && !b_dflash_taps) {
      id<MTLBuffer> tb = [device newBufferWithLength:size_t(scratch_batch) * n_taps * 2048u * sizeof(float)
                                             options:MTLResourceStorageModeShared];
      if (!tb) {
        std::fprintf(stderr, "[Qwen4] Lazy DFlash2 OOM allocating tap buffer.\n");
        return false;
      }
      b_dflash_taps = tb;
      new_allocs.push_back(tb);
    }

    for (id<MTLAllocation> a : new_allocs) residency_allocs.push_back(a);
    if (@available(macOS 15.0, *)) {
      if (res_set && !new_allocs.empty()) {
        for (id<MTLAllocation> a : new_allocs) [res_set addAllocation:a];
        [res_set commit];
        [res_set requestResidency];
      }
    }

    dflash_max_draft = eff_max_draft;
    dflash_n_taps = n_taps;
    dflash_tap_idx.assign(n_layers, -1);
    for (uint32_t ti = 0; ti < dflash_n_taps; ++ti) {
      if (cfg.target_layers[ti] < n_layers) {
        dflash_tap_idx[cfg.target_layers[ti]] = static_cast<int32_t>(ti);
      }
    }
    num_state_slots = needed_slots;
    dflash_tap_hc_mixed = cfg.tap_hc_mixed;
    stats.state_kv_bytes += added_state_bytes + drafter->gpu_bytes();
    dflash = std::move(drafter);
    dflash_active = true;
    stats.dflash_enabled = true;
    // If active_seq was populated on a prior temp==0 turn without DFlash2 taps,
    // force a clean re-prefill once so DFlash2's tap KV cache is synchronized.
    dflash_kv_synced = active_seq.empty();
    return true;
  }

  bool map_raw(const std::string& name, BufSlice& out, std::string& err) {
    const GgufTensorInfo* t = gguf.find_tensor(name);
    if (!t) { err = "Missing tensor: " + name; return false; }
    const uint64_t page_sz = static_cast<uint64_t>(getpagesize());
    const uint64_t aligned_off = (t->file_offset / page_sz) * page_sz;
    const uint64_t delta = t->file_offset - aligned_off;
    const uint64_t map_len = ((delta + t->n_bytes + page_sz - 1) / page_sz) * page_sz;
    const uint64_t mapped_end = ((gguf.file_size() + page_sz - 1) / page_sz) * page_sz;

    if ((delta % 4u) == 0 && aligned_off + map_len <= mapped_end) {
      void* ptr = const_cast<uint8_t*>(gguf.mapped_base() + aligned_off);
      id<MTLBuffer> b = [device newBufferWithBytesNoCopy:ptr
                                                  length:static_cast<NSUInteger>(map_len)
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
      if (b) {
        out.buf = b; out.off = static_cast<NSUInteger>(delta);
        residency_allocs.push_back(b);
        stats.gpu_zerocopy_bytes += t->n_bytes;
        return true;
      }
    }
    id<MTLBuffer> b = [device newBufferWithBytes:gguf.tensor_data(*t)
                                          length:static_cast<NSUInteger>(t->n_bytes)
                                         options:MTLResourceStorageModeShared];
    if (!b) { err = "Failed mapping tensor: " + name; return false; }
    out.buf = b; out.off = 0;
    residency_allocs.push_back(b);
    return true;
  }

  bool load_f32_vec(const std::string& name, BufSlice& out, std::string& err) {
    const GgufTensorInfo* t = gguf.find_tensor(name);
    if (!t) { err = "Missing float tensor: " + name; return false; }
    if (t->type == GgmlType::F32) {
      return map_raw(name, out, err);
    }
    if (t->type == GgmlType::F16 || t->type == GgmlType::BF16) {
      const uint64_t n = t->n_elements;
      const uint64_t bytes = n * sizeof(float);
      id<MTLBuffer> b = [device newBufferWithLength:static_cast<NSUInteger>(std::max<uint64_t>(bytes, 16u))
                                            options:MTLResourceStorageModeShared];
      if (!b) { err = "OOM converting float tensor: " + name; return false; }
      float* dst = static_cast<float*>(b.contents);
      const uint8_t* src = gguf.tensor_data(*t);
      if (t->type == GgmlType::F16) {
        const f16* p = reinterpret_cast<const f16*>(src);
        for (uint64_t i = 0; i < n; ++i) dst[i] = static_cast<float>(p[i]);
      } else {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (uint64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32_host(p[i]);
      }
      out.buf = b; out.off = 0;
      residency_allocs.push_back(b);
      stats.gpu_repacked_bytes += bytes;
      return true;
    }
    err = "Unsupported float tensor type for " + name + ": " + ggml_type_name(t->type);
    return false;
  }

  bool load_mat(const std::string& name, bool allow_repack, Q4eMat& out, std::string& err) {
    const GgufTensorInfo* t = gguf.find_tensor(name);
    if (!t) { err = "Missing matrix: " + name; return false; }
    if (!expert_quant_fmt(t->type, out.quant_id) || out.quant_id >= kNumExpertQuantTypes ||
        t->n_dims != 2 || !t->dims[0] || !t->dims[1] || t->dims[0] > UINT32_MAX ||
        t->dims[1] > UINT32_MAX || !expert_row_bytes(t->type, t->dims[0])) {
      err = "Unsupported matrix format or geometry: " + name;
      return false;
    }
    out.keep_fp32 = name == "output.weight" || name.find(".indexer.") != std::string::npos;
    out.K = static_cast<uint32_t>(t->dims[0]);
    out.N = static_cast<uint32_t>(t->dims[1]);

    if (allow_repack && t->type == GgmlType::Q4_K && (out.K % 256u) == 0) {
      auto tr0 = std::chrono::steady_clock::now();
      const uint32_t nb = out.K / 256u;
      const uint32_t k_words = out.K / 8u;
      const uint32_t k_groups = out.K / 32u;
      const uint64_t qs_b = uint64_t(out.N) * k_words * sizeof(uint32_t);
      const uint64_t pr_b = uint64_t(out.N) * k_groups * sizeof(half2_host);
      out.qs = [device newBufferWithLength:static_cast<NSUInteger>(qs_b) options:MTLResourceStorageModeShared];
      out.pr = [device newBufferWithLength:static_cast<NSUInteger>(pr_b) options:MTLResourceStorageModeShared];
      if (!out.qs || !out.pr) { err = "OOM repacking " + name; return false; }

      const uint8_t* src = gguf.tensor_data(*t);
      uint32_t* dqs = static_cast<uint32_t*>(out.qs.contents);
      half2_host* dpr = static_cast<half2_host*>(out.pr.contents);
      const uint64_t rstride = uint64_t(nb) * 144u;

      dispatch_apply(out.N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
        const uint8_t* rs = src + uint64_t(r) * rstride;
        uint32_t* rq = dqs + uint64_t(r) * k_words;
        half2_host* rp = dpr + uint64_t(r) * k_groups;
        for (uint32_t bi = 0; bi < nb; ++bi) {
          const uint8_t* blk = rs + uint64_t(bi) * 144u;
          f16 dh, dmh;
          std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
          float d = static_cast<float>(dh), dm = static_cast<float>(dmh);
          const uint8_t* sc = blk + 4;
          const uint8_t* qs = blk + 16;
          for (uint32_t pair = 0; pair < 4u; ++pair) {
            float sl, ml, sh, mh;
            get_scale_min_k4_host(pair * 2u, sc, sl, ml);
            get_scale_min_k4_host(pair * 2u + 1u, sc, sh, mh);
            rp[bi * 8u + pair * 2u] = half2_host{static_cast<f16>(d * sl), static_cast<f16>(-(dm * ml))};
            rp[bi * 8u + pair * 2u + 1u] = half2_host{static_cast<f16>(d * sh), static_cast<f16>(-(dm * mh))};
            for (uint32_t w = 0; w < 4u; ++w) {
              uint32_t wl = 0, wh = 0;
              const uint8_t* q8 = qs + pair * 32u + w * 8u;
              for (uint32_t b = 0; b < 8u; ++b) {
                wl |= uint32_t(q8[b] & 0xFu) << (b * 4u);
                wh |= uint32_t(q8[b] >> 4) << (b * 4u);
              }
              rq[bi * 32u + (pair * 2u) * 4u + w] = wl;
              rq[bi * 32u + (pair * 2u + 1u) * 4u + w] = wh;
            }
          }
        }
      });
      out.fmt = Q4eFmt::Q4_32;
      residency_allocs.push_back(out.qs);
      residency_allocs.push_back(out.pr);
      stats.gpu_repacked_bytes += qs_b + pr_b;
      stats.repack_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
      return true;
    }

    switch (t->type) {
      case GgmlType::Q4_K:
        if ((out.K % 256u) != 0u) { err = "Q4_K K must be multiple of 256: " + name; return false; }
        out.fmt = Q4eFmt::Q4_K;
        break;
      case GgmlType::Q5_K:
        if ((out.K % 256u) != 0u) { err = "Q5_K K must be multiple of 256: " + name; return false; }
        out.fmt = Q4eFmt::Q5_K;
        break;
      case GgmlType::Q6_K:
        if ((out.K % 256u) != 0u) { err = "Q6_K K must be multiple of 256: " + name; return false; }
        out.fmt = Q4eFmt::Q6_K;
        break;
      case GgmlType::Q8_0:
        if ((out.K % 32u) != 0u) { err = "Q8_0 K must be multiple of 32: " + name; return false; }
        out.fmt = Q4eFmt::Q8_0;
        break;
      case GgmlType::Q4_0: case GgmlType::Q5_0:
      case GgmlType::Q4_1: case GgmlType::Q5_1:
      case GgmlType::Q2_K: case GgmlType::Q3_K:
      case GgmlType::IQ4_NL: case GgmlType::IQ4_XS:
        out.fmt = Q4eFmt::PACKED;
        break;
      case GgmlType::BF16: out.fmt = Q4eFmt::BF16; break;
      case GgmlType::F16:  out.fmt = Q4eFmt::F16;  break;
      case GgmlType::F32:  out.fmt = Q4eFmt::F32;  break;
      default:
        err = "Unsupported matrix type for " + name + ": " + ggml_type_name(t->type);
        return false;
    }
    return map_raw(name, out.raw, err);
  }

  void fill_ple_slot(int32_t tok0, int32_t prev1, int32_t prev2, float* dst2048) {
    PleTokenKey k{tok0, prev1, prev2};
    ple_accel.fill_batch(&k, 1u, dst2048);
  }

  void fill_ple_batch(const PleTokenKey* keys, uint32_t count, float* dst_base) {
    ple_accel.fill_batch(keys, count, dst_base);
  }

  void enc_packed(id<MTLComputeCommandEncoder> enc, const Q4eMat& m,
                  id<MTLBuffer> bx, NSUInteger xoff, id<MTLBuffer> by, NSUInteger yoff,
                  uint32_t B, float scale, uint32_t flags) {
    const Q4eGemmParams gp{m.N, m.K, B, scale, flags};
    [enc setComputePipelineState:pso_quant];
    [enc setBuffer:m.raw.buf offset:m.raw.off atIndex:0];
    [enc setBuffer:bx offset:xoff atIndex:1];
    [enc setBuffer:by offset:yoff atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc setBytes:&m.quant_id length:sizeof(m.quant_id) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((m.N + 3u) / 4u, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  void enc_mat(id<MTLComputeCommandEncoder> enc, const Q4eMat& m,
               id<MTLBuffer> bx, NSUInteger xoff, id<MTLBuffer> by, NSUInteger yoff = 0,
               float scale = 1.0f, uint32_t flags = 0u) {
    if (m.fmt == Q4eFmt::PACKED)
      return enc_packed(enc, m, bx, xoff, by, yoff, 1, scale, flags);
    if (m.fmt == Q4eFmt::BF16 || m.fmt == Q4eFmt::F16 || m.fmt == Q4eFmt::F32) {
      Q4eGemmParams gp{m.N, m.K, 1u, scale, flags};
      id<MTLComputePipelineState> pso = (m.fmt == Q4eFmt::BF16) ? pso_gemm_bf16_mb
                                      : (m.fmt == Q4eFmt::F16)  ? pso_gemm_f16_mb
                                                                : pso_gemm_f32_mb;
      [enc setComputePipelineState:pso];
      [enc setBuffer:m.raw.buf offset:m.raw.off atIndex:0];
      [enc setBuffer:bx offset:xoff atIndex:1];
      [enc setBuffer:by offset:yoff atIndex:2];
      [enc setBytes:&gp length:sizeof(gp) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((m.N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }
    Q4eGemvParams gp{m.N, m.K, scale, flags};
    if (m.fmt == Q4eFmt::Q4_32) {
      [enc setComputePipelineState:pso_gemv_q4_32];
      [enc setBuffer:m.qs offset:0 atIndex:0];
      [enc setBuffer:m.pr offset:0 atIndex:1];
      [enc setBuffer:bx offset:xoff atIndex:2];
      [enc setBuffer:by offset:yoff atIndex:3];
      [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    } else {
      id<MTLComputePipelineState> pso = (m.fmt == Q4eFmt::Q4_K) ? pso_gemv_q4k : nil;
      if (m.fmt == Q4eFmt::Q5_K)      pso = pso_gemv_q5k;
      else if (m.fmt == Q4eFmt::Q6_K) pso = pso_gemv_q6k;
      else if (m.fmt == Q4eFmt::Q8_0) pso = pso_gemv_q8_0;
      [enc setComputePipelineState:pso];
      [enc setBuffer:m.raw.buf offset:m.raw.off atIndex:0];
      [enc setBuffer:bx offset:xoff atIndex:1];
      [enc setBuffer:by offset:yoff atIndex:2];
      [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    }
    uint32_t tg_threads = (m.fmt == Q4eFmt::Q6_K) ? 128u : 64u;
    [enc dispatchThreadgroups:MTLSizeMake((m.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
  }

  void enc_mat_m2(id<MTLComputeCommandEncoder> enc, const Q4eMat& m,
                  id<MTLBuffer> bx, NSUInteger xoff, id<MTLBuffer> by, NSUInteger yoff = 0,
                  float scale = 1.0f, uint32_t flags = 0u) {
    if (m.fmt == Q4eFmt::PACKED)
      return enc_packed(enc, m, bx, xoff, by, yoff, 2, scale, flags);
    if (m.fmt == Q4eFmt::BF16 || m.fmt == Q4eFmt::F16 || m.fmt == Q4eFmt::F32) {
      Q4eGemmParams gp{m.N, m.K, 2u, scale, flags};
      id<MTLComputePipelineState> pso = (m.fmt == Q4eFmt::BF16) ? pso_gemm_bf16_mb
                                      : (m.fmt == Q4eFmt::F16)  ? pso_gemm_f16_mb
                                                                : pso_gemm_f32_mb;
      [enc setComputePipelineState:pso];
      [enc setBuffer:m.raw.buf offset:m.raw.off atIndex:0];
      [enc setBuffer:bx offset:xoff atIndex:1];
      [enc setBuffer:by offset:yoff atIndex:2];
      [enc setBytes:&gp length:sizeof(gp) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((m.N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }
    Q4eGemvParams gp{m.N, m.K, scale, flags};
    if (m.fmt == Q4eFmt::Q4_32) {
      [enc setComputePipelineState:pso_gemv_q4_32_m2];
      [enc setBuffer:m.qs offset:0 atIndex:0];
      [enc setBuffer:m.pr offset:0 atIndex:1];
      [enc setBuffer:bx offset:xoff atIndex:2];
      [enc setBuffer:by offset:yoff atIndex:3];
      [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    } else {
      id<MTLComputePipelineState> pso = (m.fmt == Q4eFmt::Q4_K) ? pso_gemv_q4k_m2 : nil;
      if (m.fmt == Q4eFmt::Q5_K)      pso = pso_gemv_q5k_m2;
      else if (m.fmt == Q4eFmt::Q6_K) pso = pso_gemv_q6k_m2;
      else if (m.fmt == Q4eFmt::Q8_0) pso = pso_gemv_q8_0_m2;
      [enc setComputePipelineState:pso];
      [enc setBuffer:m.raw.buf offset:m.raw.off atIndex:0];
      [enc setBuffer:bx offset:xoff atIndex:1];
      [enc setBuffer:by offset:yoff atIndex:2];
      [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    }
    uint32_t tg_threads = (m.fmt == Q4eFmt::Q6_K) ? 128u : 64u;
    [enc dispatchThreadgroups:MTLSizeMake((m.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
  }

  void enc_mat_mb(id<MTLComputeCommandEncoder> enc, const Q4eMat& m,
                  id<MTLBuffer> bx, NSUInteger xoff, id<MTLBuffer> by, NSUInteger yoff,
                  uint32_t B, float scale = 1.0f, uint32_t flags = 0u) {
    if (m.fmt == Q4eFmt::PACKED)
      return enc_packed(enc, m, bx, xoff, by, yoff, B, scale, flags);
    if (B <= 1u) {
      enc_mat(enc, m, bx, xoff, by, yoff, scale, flags);
      return;
    }
    if (B == 2u) {
      enc_mat_m2(enc, m, bx, xoff, by, yoff, scale, flags);
      return;
    }
    const bool can_mma_quant =
        ((m.fmt == Q4eFmt::Q4_32 && (m.K % 32u) == 0u) ||
         (m.fmt == Q4eFmt::Q8_0  && (m.K % 32u) == 0u) ||
         ((m.fmt == Q4eFmt::Q4_K || m.fmt == Q4eFmt::Q5_K || m.fmt == Q4eFmt::Q6_K) && (m.K % 256u) == 0u));

    if (!can_mma_quant && B > 8u) {
      const NSUInteger x_row_b = static_cast<NSUInteger>((flags & 2u) ? 260u : m.K) * sizeof(float);
      const NSUInteger y_row_b = static_cast<NSUInteger>(m.N) * sizeof(float);
      for (uint32_t off = 0u; off < B; off += 8u) {
        const uint32_t sub = std::min<uint32_t>(8u, B - off);
        enc_mat_mb(enc, m, bx, xoff + off * x_row_b, by, yoff + off * y_row_b, sub, scale, flags);
      }
      return;
    }

    Q4eGemmParams gp{m.N, m.K, B, scale, flags};
    if (can_mma_quant && B > 8u) {
      const bool use_64 = (m.N >= 2048u);
      const uint32_t gx = use_64 ? ((m.N + 63u) / 64u) : ((m.N + 31u) / 32u);
      const uint32_t gy = (B + 31u) / 32u;
      const bool repacked = m.fmt == Q4eFmt::Q4_32;
      const uint32_t index = repacked ? 0u : m.quant_id + 1u;
      if (stats.mpp_active && use_64 && !m.keep_fp32 &&
          (repacked || m.fmt == Q4eFmt::Q4_K || m.fmt == Q4eFmt::Q6_K)) {
        [enc setComputePipelineState:pso_mpp[repacked ? 0 : (m.fmt == Q4eFmt::Q4_K ? 1 : 2)]];
        [enc setBuffer:(repacked ? m.qs : m.raw.buf) offset:(repacked ? 0 : m.raw.off) atIndex:0];
        [enc setBuffer:bx offset:xoff atIndex:1];
        [enc setBuffer:by offset:yoff atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc setBuffer:(repacked ? m.pr : m.raw.buf) offset:0 atIndex:4];
      } else if (repacked) {
        [enc setComputePipelineState:dense_mma[index][use_64][!m.keep_fp32]];
        [enc setBuffer:m.qs offset:0 atIndex:0];
        [enc setBuffer:m.pr offset:0 atIndex:1];
        [enc setBuffer:bx offset:xoff atIndex:2];
        [enc setBuffer:by offset:yoff atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
      } else {
        [enc setComputePipelineState:dense_mma[index][use_64][!m.keep_fp32]];
        [enc setBuffer:m.raw.buf offset:m.raw.off atIndex:0];
        [enc setBuffer:bx offset:xoff atIndex:1];
        [enc setBuffer:by offset:yoff atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
      }
      [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }
    if (m.fmt == Q4eFmt::Q4_32) {
      if ((m.K % 256u) == 0u) {
        [enc setComputePipelineState:pso_gemm_q4_32_2row_mb];
        [enc setBuffer:m.qs offset:0 atIndex:0];
        [enc setBuffer:m.pr offset:0 atIndex:1];
        [enc setBuffer:bx offset:xoff atIndex:2];
        [enc setBuffer:by offset:yoff atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((m.N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
      }
      [enc setComputePipelineState:pso_gemm_q4_32_mb];
      [enc setBuffer:m.qs offset:0 atIndex:0];
      [enc setBuffer:m.pr offset:0 atIndex:1];
      [enc setBuffer:bx offset:xoff atIndex:2];
      [enc setBuffer:by offset:yoff atIndex:3];
      [enc setBytes:&gp length:sizeof(gp) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((m.N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }
    if (m.fmt == Q4eFmt::Q8_0) {
      [enc setComputePipelineState:pso_gemm_q8_0_2row_mb];
      [enc setBuffer:m.raw.buf offset:m.raw.off atIndex:0];
      [enc setBuffer:bx offset:xoff atIndex:1];
      [enc setBuffer:by offset:yoff atIndex:2];
      [enc setBytes:&gp length:sizeof(gp) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((m.N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      return;
    }
    id<MTLComputePipelineState> pso = (m.fmt == Q4eFmt::Q4_K) ? pso_gemm_q4k_mb : nil;
    if (m.fmt == Q4eFmt::Q5_K)      pso = pso_gemm_q5k_mb;
    else if (m.fmt == Q4eFmt::Q6_K) pso = pso_gemm_q6k_mb;
    else if (m.fmt == Q4eFmt::BF16) pso = pso_gemm_bf16_mb;
    else if (m.fmt == Q4eFmt::F16)  pso = pso_gemm_f16_mb;
    else if (m.fmt == Q4eFmt::F32)  pso = pso_gemm_f32_mb;
    [enc setComputePipelineState:pso];
    [enc setBuffer:m.raw.buf offset:m.raw.off atIndex:0];
    [enc setBuffer:bx offset:xoff atIndex:1];
    [enc setBuffer:by offset:yoff atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((m.N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  void enc_argmax(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> logits_buf, NSUInteger logits_off, NSUInteger out_off) {
    Q4eArgmaxParams ap{vocab_size, 64u};
    [enc setComputePipelineState:pso_argmax1];
    [enc setBuffer:logits_buf offset:logits_off atIndex:0];
    [enc setBuffer:b_argmax_v offset:0 atIndex:1];
    [enc setBuffer:b_argmax_i offset:0 atIndex:2];
    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:pso_argmax2];
    [enc setBuffer:b_argmax_v offset:0 atIndex:0];
    [enc setBuffer:b_argmax_i offset:0 atIndex:1];
    [enc setBuffer:b_argmax_out offset:out_off atIndex:2];
    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }

  void enc_hc_mix(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> res_buf, const BufSlice& norm_w,
                  const Q4eMat& down_inj, const Q4eMat& up, NSUInteger res_off = 0) {
    [enc setComputePipelineState:pso_hc_norm];
    [enc setBuffer:res_buf offset:res_off atIndex:0];
    [enc setBuffer:norm_w.buf offset:norm_w.off atIndex:1];
    [enc setBuffer:b_xn offset:0 atIndex:2];
    [enc setBytes:&eps length:sizeof(eps) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // down_inj: scale=0.25, flags=1 (silu on first 256 rows, linear on rows 256..259 inject)
    enc_mat(enc, down_inj, b_xn, 0, b_hc_lo, 0, 0.25f, 1u);
    enc_mat(enc, up, b_hc_lo, 0, b_hc_gate, 0, 1.0f, 0u);

    [enc setComputePipelineState:pso_hc_gate_mix];
    [enc setBuffer:b_xn offset:0 atIndex:0];
    [enc setBuffer:b_hc_gate offset:0 atIndex:1];
    [enc setBuffer:b_cur offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void enc_hc_combine(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> res_buf) {
    [enc setComputePipelineState:pso_hc_combine];
    [enc setBuffer:res_buf offset:0 atIndex:0];
    [enc setBuffer:b_cur offset:0 atIndex:1];
    [enc setBuffer:b_hc_lo offset:256u * sizeof(float) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void enc_hc_mix_m2(id<MTLComputeCommandEncoder> enc, const BufSlice& norm_w,
                     const Q4eMat& down_inj, const Q4eMat& up, bool has_inject = true) {
    for (uint32_t m = 0; m < 2u; ++m) {
      NSUInteger off = m * 8192u * sizeof(float);
      [enc setComputePipelineState:pso_hc_norm];
      [enc setBuffer:b_res_hc offset:off atIndex:0];
      [enc setBuffer:norm_w.buf offset:norm_w.off atIndex:1];
      [enc setBuffer:b_xn offset:off atIndex:2];
      [enc setBytes:&eps length:sizeof(eps) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    enc_mat_m2(enc, down_inj, b_xn, 0, b_hc_lo, 0, 0.25f, 1u);
    enc_mat_m2(enc, up, b_hc_lo, 0, b_hc_gate, 0, 1.0f, has_inject ? 2u : 0u);
    for (uint32_t m = 0; m < 2u; ++m) {
      [enc setComputePipelineState:pso_hc_gate_mix];
      [enc setBuffer:b_xn offset:m * 8192u * sizeof(float) atIndex:0];
      [enc setBuffer:b_hc_gate offset:m * 8192u * sizeof(float) atIndex:1];
      [enc setBuffer:b_cur offset:m * 2048u * sizeof(float) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }

  void enc_hc_combine_m2(id<MTLComputeCommandEncoder> enc) {
    for (uint32_t m = 0; m < 2u; ++m) {
      [enc setComputePipelineState:pso_hc_combine];
      [enc setBuffer:b_res_hc offset:m * 8192u * sizeof(float) atIndex:0];
      [enc setBuffer:b_cur offset:m * 2048u * sizeof(float) atIndex:1];
      [enc setBuffer:b_hc_lo offset:(m * 260u + 256u) * sizeof(float) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }

  void enc_hc_mix_mb(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> res_buf, const BufSlice& norm_w,
                     const Q4eMat& down_inj, const Q4eMat& up, uint32_t B, bool has_inject = true) {
    [enc setComputePipelineState:pso_hc_norm];
    [enc setBuffer:res_buf offset:0 atIndex:0];
    [enc setBuffer:norm_w.buf offset:norm_w.off atIndex:1];
    [enc setBuffer:b_xn offset:0 atIndex:2];
    [enc setBytes:&eps length:sizeof(eps) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    enc_mat_mb(enc, down_inj, b_xn, 0, b_hc_lo, 0, B, 0.25f, 1u);
    enc_mat_mb(enc, up, b_hc_lo, 0, b_hc_gate, 0, B, 1.0f, has_inject ? 2u : 0u);

    [enc setComputePipelineState:pso_hc_gate_mix];
    [enc setBuffer:b_xn offset:0 atIndex:0];
    [enc setBuffer:b_hc_gate offset:0 atIndex:1];
    [enc setBuffer:b_cur offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void enc_hc_mix_mb(id<MTLComputeCommandEncoder> enc, const BufSlice& norm_w,
                     const Q4eMat& down_inj, const Q4eMat& up, uint32_t B, bool has_inject = true) {
    enc_hc_mix_mb(enc, b_res_hc, norm_w, down_inj, up, B, has_inject);
  }

  void enc_hc_combine_mb(id<MTLComputeCommandEncoder> enc, uint32_t B) {
    [enc setComputePipelineState:pso_hc_combine_mb];
    [enc setBuffer:b_res_hc offset:0 atIndex:0];
    [enc setBuffer:b_cur offset:0 atIndex:1];
    [enc setBuffer:b_hc_lo offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void bind_router(id<MTLComputeCommandEncoder> enc, const Q4eLayer& lw) {
    const bool pooled = dynamic_moe && lw.layer_idx < n_layers;
    id<MTLBuffer> table = pooled ? (__bridge id<MTLBuffer>)expert_cache.slot_table_buf() : b_identity;
    const NSUInteger off = pooled ? lw.layer_idx * kMaxExpertsPerLayer * sizeof(int32_t) : 0;
    [enc setBytes:&lw.n_experts length:sizeof(uint32_t) atIndex:5];
    [enc setBuffer:table offset:off atIndex:6];
    [enc setBytes:&lw.layer_idx length:sizeof(uint32_t) atIndex:7];
    [enc setBuffer:b_obs offset:lw.layer_idx * (kMaxExpertObsBatch * 8u) * sizeof(ExpertStepSlotObs) atIndex:8];
  }

  // Resolve on each encode because pressure trimming replaces bucket buffers.
  std::array<BufSlice, 3> routed_weights(const Q4eLayer& lw) const {
    if (soft_moe_active && lw.layer_idx < n_layers)
      return {BufSlice{(__bridge id<MTLBuffer>)soft_moe.native_bucket_gate_buf(lw.bucket_id)},
              BufSlice{(__bridge id<MTLBuffer>)soft_moe.native_bucket_up_buf(lw.bucket_id)},
              BufSlice{(__bridge id<MTLBuffer>)soft_moe.native_bucket_down_buf(lw.bucket_id)}};
    if (!dynamic_moe || lw.layer_idx >= n_layers)
      return {lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps};
    return {BufSlice{(__bridge id<MTLBuffer>)expert_cache.bucket_gate_buf(lw.bucket_id)},
            BufSlice{(__bridge id<MTLBuffer>)expert_cache.bucket_up_buf(lw.bucket_id)},
            BufSlice{(__bridge id<MTLBuffer>)expert_cache.bucket_down_buf(lw.bucket_id)}};
  }

  bool use_pool_kernel(const Q4eLayer& lw) const {
    return (soft_moe_active && lw.layer_idx < n_layers) ||
        lw.moe_exps_gu_fmt >= 4 || lw.moe_exps_down_fmt >= 4 ||
        lw.moe_shexp_gu_fmt >= 4 || lw.moe_shexp_down_fmt >= 4;
  }

  // Extended native formats share the dual-pool kernels with table lookup disabled.
  // The router and weighted reduction retain their original FP32 paths.
  void enc_pool(id<MTLComputeCommandEncoder> enc, const Q4eLayer& lw, uint32_t B, NSUInteger off) {
    const bool dual = soft_moe_active && lw.layer_idx < n_layers;
    const bool batch = B > 1;
    const auto [gate, up, down] = routed_weights(lw);
    const uint32_t params[] = {dual, lw.moe_exps_gu_fmt, lw.moe_exps_down_fmt,
                               lw.moe_shexp_gu_fmt, lw.moe_shexp_down_fmt};
    id<MTLBuffer> entries = dual ? (__bridge id<MTLBuffer>)soft_moe.entry_table_buf() : b_identity;
    const NSUInteger base = dual ? lw.layer_idx * kMaxExpertsPerLayer * sizeof(SoftExpertEntry) : 0;
    id<MTLBuffer> ids = batch ? b_moe_sched : b_moe_ids;
    const bool hot = B >= 16u;
    const uint32_t hot_y = hot ? std::min(1024u, ((B + 15u) >> 4) +
        std::min(256u, (8u * B) / moe_hot_thresh) + ((8u * B) >> 4) + 4u) : 0u;
    auto dispatch = [&](uint32_t index, uint32_t width, uint32_t height) {
      const MTLSize threads = MTLSizeMake(index < 2 ? 64 : 128, 1, 1);
      if (hot && use_moe_indirect) {
        [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect
                            indirectBufferOffset:index * 12u threadsPerThreadgroup:threads];
      } else {
        [enc dispatchThreadgroups:MTLSizeMake(width, height, 1) threadsPerThreadgroup:threads];
      }
    };
    [enc setComputePipelineState:pso_pool_gate[batch]];
    [enc setBuffer:b_cur offset:off atIndex:0];
    [enc setBuffer:gate.buf offset:gate.off atIndex:1];
    [enc setBuffer:up.buf offset:up.off atIndex:2];
    [enc setBuffer:lw.ffn_gate_shexp.buf offset:lw.ffn_gate_shexp.off atIndex:3];
    [enc setBuffer:lw.ffn_up_shexp.buf offset:lw.ffn_up_shexp.off atIndex:4];
    [enc setBuffer:ids offset:0 atIndex:5];
    [enc setBuffer:b_moe_act offset:0 atIndex:6];
    [enc setBytes:params length:sizeof(params) atIndex:7];
    [enc setBuffer:entries offset:base atIndex:8];
    [enc setBuffer:(dual ? (__bridge id<MTLBuffer>)soft_moe.cold_q2_gate_buf() : gate.buf) offset:0 atIndex:9];
    [enc setBuffer:(dual ? (__bridge id<MTLBuffer>)soft_moe.cold_q2_up_buf() : up.buf) offset:0 atIndex:10];
    dispatch(0, 128, hot ? 256 : 9 * B);
    if (hot) {
      // Both gate pipelines share the input, weight, output and entry bindings.
      [enc setComputePipelineState:pso_pool_gate_mma16];
      [enc setBuffer:b_moe_hot_tiles offset:0 atIndex:5];
      [enc setBuffer:b_moe_hot_ts offset:0 atIndex:11];
      dispatch(2, 16, hot_y);
    }

    [enc setComputePipelineState:pso_pool_down[batch]];
    [enc setBuffer:b_moe_act offset:0 atIndex:0];
    [enc setBuffer:down.buf offset:down.off atIndex:1];
    [enc setBuffer:lw.ffn_down_shexp.buf offset:lw.ffn_down_shexp.off atIndex:2];
    [enc setBuffer:ids offset:0 atIndex:3];
    [enc setBuffer:b_moe_wts offset:0 atIndex:4];
    [enc setBuffer:b_sh_gate offset:0 atIndex:5];
    [enc setBuffer:(batch ? b_moe_down_partial : b_cur) offset:off atIndex:6];
    [enc setBytes:params length:sizeof(params) atIndex:7];
    [enc setBuffer:entries offset:base atIndex:8];
    [enc setBuffer:(dual ? (__bridge id<MTLBuffer>)soft_moe.cold_q2_down_buf() : down.buf) offset:0 atIndex:9];
    dispatch(1, batch ? 512 : 256, hot ? 256 : (batch ? 9 * B : 1));
    if (hot) {
      [enc setComputePipelineState:pso_pool_down_mma16];
      [enc setBuffer:b_moe_hot_tiles offset:0 atIndex:3];
      [enc setBuffer:b_moe_hot_ts offset:0 atIndex:4];
      dispatch(3, 32, hot_y);
    }
  }

  void enc_moe_single(id<MTLComputeCommandEncoder> enc, const Q4eLayer& lw,
                      NSUInteger cur_off, bool resume = false) {
    if (!resume) {
      [enc setComputePipelineState:pso_moe_logits];
      [enc setBuffer:b_cur offset:cur_off atIndex:0];
      [enc setBuffer:lw.ffn_gate_inp.buf offset:lw.ffn_gate_inp.off atIndex:1];
      [enc setBuffer:lw.ffn_gate_inp_shexp.buf offset:lw.ffn_gate_inp_shexp.off atIndex:2];
      [enc setBuffer:b_moe_logits offset:0 atIndex:3];
      [enc setBuffer:b_sh_gate offset:0 atIndex:4];
      [enc setBytes:&lw.n_experts length:sizeof(uint32_t) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((lw.n_experts + 7u) / 8u + 1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      [enc setComputePipelineState:pso_moe_topk];
      [enc setBuffer:b_moe_logits offset:0 atIndex:0];
      [enc setBuffer:b_moe_ids offset:0 atIndex:1];
      [enc setBuffer:b_moe_wts offset:0 atIndex:2];
      bind_router(enc, lw);
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (use_pool_kernel(lw)) return enc_pool(enc, lw, 1, cur_off);
    const auto [gate, up, down] = routed_weights(lw);

    if (lw.moe_exps_gu_fmt == lw.moe_shexp_gu_fmt) {
      uint32_t slot_base = 0u;
      [enc setComputePipelineState:pso_moe_gate_up[lw.moe_exps_gu_fmt]];
      [enc setBuffer:b_cur offset:cur_off atIndex:0];
      [enc setBuffer:gate.buf offset:gate.off atIndex:1];
      [enc setBuffer:up.buf offset:up.off atIndex:2];
      [enc setBuffer:lw.ffn_gate_shexp.buf offset:lw.ffn_gate_shexp.off atIndex:3];
      [enc setBuffer:lw.ffn_up_shexp.buf offset:lw.ffn_up_shexp.off atIndex:4];
      [enc setBuffer:b_moe_ids offset:0 atIndex:5];
      [enc setBuffer:b_moe_act offset:0 atIndex:6];
      [enc setBytes:&slot_base length:sizeof(slot_base) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(128, 9, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
      uint32_t slot_base = 0u;
      [enc setComputePipelineState:pso_moe_gate_up[lw.moe_exps_gu_fmt]];
      [enc setBuffer:b_cur offset:cur_off atIndex:0];
      [enc setBuffer:gate.buf offset:gate.off atIndex:1];
      [enc setBuffer:up.buf offset:up.off atIndex:2];
      [enc setBuffer:lw.ffn_gate_shexp.buf offset:lw.ffn_gate_shexp.off atIndex:3];
      [enc setBuffer:lw.ffn_up_shexp.buf offset:lw.ffn_up_shexp.off atIndex:4];
      [enc setBuffer:b_moe_ids offset:0 atIndex:5];
      [enc setBuffer:b_moe_act offset:0 atIndex:6];
      [enc setBytes:&slot_base length:sizeof(slot_base) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(128, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

      slot_base = 8u;
      [enc setComputePipelineState:pso_moe_gate_up[lw.moe_shexp_gu_fmt]];
      [enc setBuffer:b_cur offset:cur_off atIndex:0];
      [enc setBuffer:gate.buf offset:gate.off atIndex:1];
      [enc setBuffer:up.buf offset:up.off atIndex:2];
      [enc setBuffer:lw.ffn_gate_shexp.buf offset:lw.ffn_gate_shexp.off atIndex:3];
      [enc setBuffer:lw.ffn_up_shexp.buf offset:lw.ffn_up_shexp.off atIndex:4];
      [enc setBuffer:b_moe_ids offset:0 atIndex:5];
      [enc setBuffer:b_moe_act offset:0 atIndex:6];
      [enc setBytes:&slot_base length:sizeof(slot_base) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    [enc setComputePipelineState:pso_moe_down[lw.moe_exps_down_fmt]];
    [enc setBuffer:b_moe_act offset:0 atIndex:0];
    [enc setBuffer:down.buf offset:down.off atIndex:1];
    [enc setBuffer:lw.ffn_down_shexp.buf offset:lw.ffn_down_shexp.off atIndex:2];
    [enc setBuffer:b_moe_ids offset:0 atIndex:3];
    [enc setBuffer:b_moe_wts offset:0 atIndex:4];
    [enc setBuffer:b_sh_gate offset:0 atIndex:5];
    [enc setBuffer:b_cur offset:cur_off atIndex:6];
    [enc setBytes:&lw.moe_shexp_down_fmt length:sizeof(uint32_t) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  }

  void enc_moe_mb(id<MTLComputeCommandEncoder> enc, const Q4eLayer& lw, uint32_t B, bool resume) {
    if (B <= 1u) {
      enc_moe_single(enc, lw, 0, resume);
      return;
    }
    const uint32_t hot_enable = (B >= 16u) ? 1u : 0u;
    const uint32_t hot_thresh = moe_hot_thresh;
    if (!resume) {
      if (B >= 16u) {
        [enc setComputePipelineState:pso_moe_logits_mma_mb];
        [enc setBuffer:b_cur offset:0 atIndex:0];
        [enc setBuffer:lw.ffn_gate_inp.buf offset:lw.ffn_gate_inp.off atIndex:1];
        [enc setBuffer:lw.ffn_gate_inp_shexp.buf offset:lw.ffn_gate_inp_shexp.off atIndex:2];
        [enc setBuffer:b_moe_logits offset:0 atIndex:3];
        [enc setBuffer:b_sh_gate offset:0 atIndex:4];
        [enc setBytes:&lw.n_experts length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&B length:sizeof(B) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((lw.n_experts + 31u) / 32u + 1u, (B + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        [enc setComputePipelineState:pso_moe_logits_mb];
        [enc setBuffer:b_cur offset:0 atIndex:0];
        [enc setBuffer:lw.ffn_gate_inp.buf offset:lw.ffn_gate_inp.off atIndex:1];
        [enc setBuffer:lw.ffn_gate_inp_shexp.buf offset:lw.ffn_gate_inp_shexp.off atIndex:2];
        [enc setBuffer:b_moe_logits offset:0 atIndex:3];
        [enc setBuffer:b_sh_gate offset:0 atIndex:4];
        [enc setBytes:&lw.n_experts length:sizeof(uint32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((lw.n_experts + 7u) / 8u + 1u, B, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }

      [enc setComputePipelineState:pso_moe_topk_mb];
      [enc setBuffer:b_moe_logits offset:0 atIndex:0];
      [enc setBuffer:b_moe_ids offset:0 atIndex:1];
      [enc setBuffer:b_moe_wts offset:0 atIndex:2];
      [enc setBuffer:b_moe_sched offset:0 atIndex:3];
      [enc setBytes:&B length:sizeof(B) atIndex:4];
      bind_router(enc, lw);
      [enc setBuffer:b_moe_hot_tiles offset:0 atIndex:9];
      [enc setBuffer:b_moe_hot_ts offset:0 atIndex:10];
      [enc setBytes:&hot_enable length:sizeof(hot_enable) atIndex:11];
      [enc setBuffer:b_moe_indirect offset:0 atIndex:12];
      [enc setBytes:&hot_thresh length:sizeof(hot_thresh) atIndex:13];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    const auto [gate, up, down] = routed_weights(lw);

    if (use_pool_kernel(lw)) {
      enc_pool(enc, lw, B, 0);
    } else if (hot_enable == 0u) {
      const uint32_t n_sh_grp = (B + 3u) / 4u; // eid_key==0 always occupies gate_up_sched[0 .. n_sh_grp-1]

      // Grouped Unique-Expert 2-Row/SG Gate+Up+SiLU (deduplicates shared & colliding experts!)
      if (lw.moe_exps_gu_fmt == lw.moe_shexp_gu_fmt) {
        uint32_t sched_base = 0u, run_mask = 3u;
        [enc setComputePipelineState:pso_moe_gate_up_slc_mb[lw.moe_exps_gu_fmt]];
        [enc setBuffer:b_cur offset:0 atIndex:0];
        [enc setBuffer:gate.buf offset:gate.off atIndex:1];
        [enc setBuffer:up.buf offset:up.off atIndex:2];
        [enc setBuffer:lw.ffn_gate_shexp.buf offset:lw.ffn_gate_shexp.off atIndex:3];
        [enc setBuffer:lw.ffn_up_shexp.buf offset:lw.ffn_up_shexp.off atIndex:4];
        [enc setBuffer:b_moe_sched offset:0 atIndex:5];
        [enc setBuffer:b_moe_act offset:0 atIndex:6];
        [enc setBytes:&sched_base length:sizeof(sched_base) atIndex:7];
        [enc setBytes:&run_mask length:sizeof(run_mask) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(128, 9u * B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      } else {
        uint32_t sh_base = 0u, sh_mask = 2u;
        [enc setComputePipelineState:pso_moe_gate_up_slc_mb[lw.moe_shexp_gu_fmt]];
        [enc setBuffer:b_cur offset:0 atIndex:0];
        [enc setBuffer:gate.buf offset:gate.off atIndex:1];
        [enc setBuffer:up.buf offset:up.off atIndex:2];
        [enc setBuffer:lw.ffn_gate_shexp.buf offset:lw.ffn_gate_shexp.off atIndex:3];
        [enc setBuffer:lw.ffn_up_shexp.buf offset:lw.ffn_up_shexp.off atIndex:4];
        [enc setBuffer:b_moe_sched offset:0 atIndex:5];
        [enc setBuffer:b_moe_act offset:0 atIndex:6];
        [enc setBytes:&sh_base length:sizeof(sh_base) atIndex:7];
        [enc setBytes:&sh_mask length:sizeof(sh_mask) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(128, n_sh_grp, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        uint32_t ex_base = n_sh_grp, ex_mask = 1u;
        [enc setComputePipelineState:pso_moe_gate_up_slc_mb[lw.moe_exps_gu_fmt]];
        [enc setBuffer:b_cur offset:0 atIndex:0];
        [enc setBuffer:gate.buf offset:gate.off atIndex:1];
        [enc setBuffer:up.buf offset:up.off atIndex:2];
        [enc setBuffer:lw.ffn_gate_shexp.buf offset:lw.ffn_gate_shexp.off atIndex:3];
        [enc setBuffer:lw.ffn_up_shexp.buf offset:lw.ffn_up_shexp.off atIndex:4];
        [enc setBuffer:b_moe_sched offset:0 atIndex:5];
        [enc setBuffer:b_moe_act offset:0 atIndex:6];
        [enc setBytes:&ex_base length:sizeof(ex_base) atIndex:7];
        [enc setBytes:&ex_mask length:sizeof(ex_mask) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(128, 8u * B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      }

      // Grouped Unique-Expert 2-Row/SG Down-Projection -> b_moe_down_partial[B, 9, 2048]
      if (lw.moe_exps_down_fmt == lw.moe_shexp_down_fmt) {
        uint32_t sched_base = 0u, run_mask = 3u;
        [enc setComputePipelineState:pso_moe_down_grp_mb[lw.moe_exps_down_fmt]];
        [enc setBuffer:b_moe_act offset:0 atIndex:0];
        [enc setBuffer:down.buf offset:down.off atIndex:1];
        [enc setBuffer:lw.ffn_down_shexp.buf offset:lw.ffn_down_shexp.off atIndex:2];
        [enc setBuffer:b_moe_sched offset:0 atIndex:3];
        [enc setBuffer:b_moe_down_partial offset:0 atIndex:4];
        [enc setBytes:&sched_base length:sizeof(sched_base) atIndex:5];
        [enc setBytes:&run_mask length:sizeof(run_mask) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(512, 9u * B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      } else {
        uint32_t sh_base = 0u, sh_mask = 2u;
        [enc setComputePipelineState:pso_moe_down_grp_mb[lw.moe_shexp_down_fmt]];
        [enc setBuffer:b_moe_act offset:0 atIndex:0];
        [enc setBuffer:down.buf offset:down.off atIndex:1];
        [enc setBuffer:lw.ffn_down_shexp.buf offset:lw.ffn_down_shexp.off atIndex:2];
        [enc setBuffer:b_moe_sched offset:0 atIndex:3];
        [enc setBuffer:b_moe_down_partial offset:0 atIndex:4];
        [enc setBytes:&sh_base length:sizeof(sh_base) atIndex:5];
        [enc setBytes:&sh_mask length:sizeof(sh_mask) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(512, n_sh_grp, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        uint32_t ex_base = n_sh_grp, ex_mask = 1u;
        [enc setComputePipelineState:pso_moe_down_grp_mb[lw.moe_exps_down_fmt]];
        [enc setBuffer:b_moe_act offset:0 atIndex:0];
        [enc setBuffer:down.buf offset:down.off atIndex:1];
        [enc setBuffer:lw.ffn_down_shexp.buf offset:lw.ffn_down_shexp.off atIndex:2];
        [enc setBuffer:b_moe_sched offset:0 atIndex:3];
        [enc setBuffer:b_moe_down_partial offset:0 atIndex:4];
        [enc setBytes:&ex_base length:sizeof(ex_base) atIndex:5];
        [enc setBytes:&ex_mask length:sizeof(ex_mask) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(512, 8u * B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      }
    } else {
      // Hybrid Prefill MoE (16 <= B <= 512, full residency):
      //   - Cold routed experts (cnt < hot_thresh): zero-smem TG=64 slc_mb / grp_mb (<= 256 groups max)
      //   - Hot routed experts (cnt >= hot_thresh) + Shared Expert: pre-tiled z=1 32x16 / 64x16 MMA16 with FP32 accumulation
      const uint32_t cold_y = 256u;
      const uint32_t n_sh_hot = (B + 15u) >> 4;
      const uint32_t total_hot_y = std::min<uint32_t>(
          1024u, n_sh_hot + std::min<uint32_t>(256u, (8u * B) / hot_thresh) + ((8u * B) >> 4) + 4u);

      // 1a. Cold Routed Gate+Up+SiLU
      {
        uint32_t sched_base = 0u, run_mask = 1u;
        [enc setComputePipelineState:pso_moe_gate_up_slc_mb[lw.moe_exps_gu_fmt]];
        [enc setBuffer:b_cur offset:0 atIndex:0];
        [enc setBuffer:gate.buf offset:gate.off atIndex:1];
        [enc setBuffer:up.buf offset:up.off atIndex:2];
        [enc setBuffer:lw.ffn_gate_shexp.buf offset:lw.ffn_gate_shexp.off atIndex:3];
        [enc setBuffer:lw.ffn_up_shexp.buf offset:lw.ffn_up_shexp.off atIndex:4];
        [enc setBuffer:b_moe_sched offset:0 atIndex:5];
        [enc setBuffer:b_moe_act offset:0 atIndex:6];
        [enc setBytes:&sched_base length:sizeof(sched_base) atIndex:7];
        [enc setBytes:&run_mask length:sizeof(run_mask) atIndex:8];
        if (use_moe_indirect) {
          [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect
                                 indirectBufferOffset:0u * 12u
                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
          [enc dispatchThreadgroups:MTLSizeMake(128, cold_y, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
      }

      // 1b. Hot Routed + Shared Gate+Up+SiLU (Full-FP32 32x16 MMA16)
      if (lw.moe_exps_gu_fmt == lw.moe_shexp_gu_fmt) {
        uint32_t sched_base = 0u, run_mask = 3u;
        [enc setComputePipelineState:pso_moe_gate_up_mma16_mb[lw.moe_exps_gu_fmt]];
        [enc setBuffer:b_cur offset:0 atIndex:0];
        [enc setBuffer:gate.buf offset:gate.off atIndex:1];
        [enc setBuffer:up.buf offset:up.off atIndex:2];
        [enc setBuffer:lw.ffn_gate_shexp.buf offset:lw.ffn_gate_shexp.off atIndex:3];
        [enc setBuffer:lw.ffn_up_shexp.buf offset:lw.ffn_up_shexp.off atIndex:4];
        [enc setBuffer:b_moe_hot_tiles offset:0 atIndex:5];
        [enc setBuffer:b_moe_hot_ts offset:0 atIndex:6];
        [enc setBuffer:b_moe_act offset:0 atIndex:7];
        [enc setBytes:&sched_base length:sizeof(sched_base) atIndex:8];
        [enc setBytes:&run_mask length:sizeof(run_mask) atIndex:9];
        if (use_moe_indirect) {
          [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect
                                 indirectBufferOffset:2u * 12u
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc dispatchThreadgroups:MTLSizeMake(16, total_hot_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      } else {
        uint32_t sh_base = 0u, sh_mask = 2u;
        [enc setComputePipelineState:pso_moe_gate_up_mma16_mb[lw.moe_shexp_gu_fmt]];
        [enc setBuffer:b_cur offset:0 atIndex:0];
        [enc setBuffer:gate.buf offset:gate.off atIndex:1];
        [enc setBuffer:up.buf offset:up.off atIndex:2];
        [enc setBuffer:lw.ffn_gate_shexp.buf offset:lw.ffn_gate_shexp.off atIndex:3];
        [enc setBuffer:lw.ffn_up_shexp.buf offset:lw.ffn_up_shexp.off atIndex:4];
        [enc setBuffer:b_moe_hot_tiles offset:0 atIndex:5];
        [enc setBuffer:b_moe_hot_ts offset:0 atIndex:6];
        [enc setBuffer:b_moe_act offset:0 atIndex:7];
        [enc setBytes:&sh_base length:sizeof(sh_base) atIndex:8];
        [enc setBytes:&sh_mask length:sizeof(sh_mask) atIndex:9];
        if (use_moe_indirect) {
          [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect
                                 indirectBufferOffset:4u * 12u
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc dispatchThreadgroups:MTLSizeMake(16, n_sh_hot, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        uint32_t ex_base = n_sh_hot, ex_mask = 1u;
        [enc setComputePipelineState:pso_moe_gate_up_mma16_mb[lw.moe_exps_gu_fmt]];
        [enc setBuffer:b_cur offset:0 atIndex:0];
        [enc setBuffer:gate.buf offset:gate.off atIndex:1];
        [enc setBuffer:up.buf offset:up.off atIndex:2];
        [enc setBuffer:lw.ffn_gate_shexp.buf offset:lw.ffn_gate_shexp.off atIndex:3];
        [enc setBuffer:lw.ffn_up_shexp.buf offset:lw.ffn_up_shexp.off atIndex:4];
        [enc setBuffer:b_moe_hot_tiles offset:0 atIndex:5];
        [enc setBuffer:b_moe_hot_ts offset:0 atIndex:6];
        [enc setBuffer:b_moe_act offset:0 atIndex:7];
        [enc setBytes:&ex_base length:sizeof(ex_base) atIndex:8];
        [enc setBytes:&ex_mask length:sizeof(ex_mask) atIndex:9];
        if (use_moe_indirect) {
          [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect
                                 indirectBufferOffset:5u * 12u
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc dispatchThreadgroups:MTLSizeMake(16, total_hot_y - n_sh_hot, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      }

      // 2a. Cold Routed Down-Projection
      {
        uint32_t sched_base = 0u, run_mask = 1u;
        [enc setComputePipelineState:pso_moe_down_grp_mb[lw.moe_exps_down_fmt]];
        [enc setBuffer:b_moe_act offset:0 atIndex:0];
        [enc setBuffer:down.buf offset:down.off atIndex:1];
        [enc setBuffer:lw.ffn_down_shexp.buf offset:lw.ffn_down_shexp.off atIndex:2];
        [enc setBuffer:b_moe_sched offset:0 atIndex:3];
        [enc setBuffer:b_moe_down_partial offset:0 atIndex:4];
        [enc setBytes:&sched_base length:sizeof(sched_base) atIndex:5];
        [enc setBytes:&run_mask length:sizeof(run_mask) atIndex:6];
        if (use_moe_indirect) {
          [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect
                                 indirectBufferOffset:1u * 12u
                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
          [enc dispatchThreadgroups:MTLSizeMake(512, cold_y, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
      }

      // 2b. Hot Routed + Shared Down-Projection (Full-FP32 64x16 MMA16)
      if (lw.moe_exps_down_fmt == lw.moe_shexp_down_fmt) {
        uint32_t sched_base = 0u, run_mask = 3u;
        [enc setComputePipelineState:pso_moe_down_mma16_mb[lw.moe_exps_down_fmt]];
        [enc setBuffer:b_moe_act offset:0 atIndex:0];
        [enc setBuffer:down.buf offset:down.off atIndex:1];
        [enc setBuffer:lw.ffn_down_shexp.buf offset:lw.ffn_down_shexp.off atIndex:2];
        [enc setBuffer:b_moe_hot_tiles offset:0 atIndex:3];
        [enc setBuffer:b_moe_hot_ts offset:0 atIndex:4];
        [enc setBuffer:b_moe_down_partial offset:0 atIndex:5];
        [enc setBytes:&sched_base length:sizeof(sched_base) atIndex:6];
        [enc setBytes:&run_mask length:sizeof(run_mask) atIndex:7];
        if (use_moe_indirect) {
          [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect
                                 indirectBufferOffset:3u * 12u
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc dispatchThreadgroups:MTLSizeMake(32, total_hot_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      } else {
        uint32_t sh_base = 0u, sh_mask = 2u;
        [enc setComputePipelineState:pso_moe_down_mma16_mb[lw.moe_shexp_down_fmt]];
        [enc setBuffer:b_moe_act offset:0 atIndex:0];
        [enc setBuffer:down.buf offset:down.off atIndex:1];
        [enc setBuffer:lw.ffn_down_shexp.buf offset:lw.ffn_down_shexp.off atIndex:2];
        [enc setBuffer:b_moe_hot_tiles offset:0 atIndex:3];
        [enc setBuffer:b_moe_hot_ts offset:0 atIndex:4];
        [enc setBuffer:b_moe_down_partial offset:0 atIndex:5];
        [enc setBytes:&sh_base length:sizeof(sh_base) atIndex:6];
        [enc setBytes:&sh_mask length:sizeof(sh_mask) atIndex:7];
        if (use_moe_indirect) {
          [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect
                                 indirectBufferOffset:6u * 12u
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc dispatchThreadgroups:MTLSizeMake(32, n_sh_hot, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        uint32_t ex_base = n_sh_hot, ex_mask = 1u;
        [enc setComputePipelineState:pso_moe_down_mma16_mb[lw.moe_exps_down_fmt]];
        [enc setBuffer:b_moe_act offset:0 atIndex:0];
        [enc setBuffer:down.buf offset:down.off atIndex:1];
        [enc setBuffer:lw.ffn_down_shexp.buf offset:lw.ffn_down_shexp.off atIndex:2];
        [enc setBuffer:b_moe_hot_tiles offset:0 atIndex:3];
        [enc setBuffer:b_moe_hot_ts offset:0 atIndex:4];
        [enc setBuffer:b_moe_down_partial offset:0 atIndex:5];
        [enc setBytes:&ex_base length:sizeof(ex_base) atIndex:6];
        [enc setBytes:&ex_mask length:sizeof(ex_mask) atIndex:7];
        if (use_moe_indirect) {
          [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect
                                 indirectBufferOffset:7u * 12u
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc dispatchThreadgroups:MTLSizeMake(32, total_hot_y - n_sh_hot, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      }
    }

    if (profiling) {
      [enc setComputePipelineState:pso_saliency];
      [enc setBuffer:b_moe_down_partial offset:0 atIndex:0];
      [enc setBuffer:b_obs offset:lw.layer_idx * (kMaxExpertObsBatch * 8u) * sizeof(ExpertStepSlotObs) atIndex:1];
      [enc dispatchThreadgroups:MTLSizeMake(B * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // Exact Slot-0..8 Weighted Reduction -> b_cur[B, 2048] (100% bit-exact M=1 order!)
    [enc setComputePipelineState:pso_moe_down_reduce9_mb];
    [enc setBuffer:b_moe_down_partial offset:0 atIndex:0];
    [enc setBuffer:b_moe_wts offset:0 atIndex:1];
    [enc setBuffer:b_sh_gate offset:0 atIndex:2];
    [enc setBuffer:b_cur offset:0 atIndex:3];
    [enc setBytes:&B length:sizeof(B) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  void enc_tap_hc_mean(id<MTLComputeCommandEncoder> enc, uint32_t B, uint32_t tap_idx) {
    Q4eTapParams tp{B, tap_idx, dflash_n_taps, 2048u};
    [enc setComputePipelineState:pso_tap_hc_mean_mb];
    [enc setBuffer:b_res_hc offset:0 atIndex:0];
    [enc setBuffer:b_dflash_taps offset:0 atIndex:1];
    [enc setBytes:&tp length:sizeof(tp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  void enc_tap_cur(id<MTLComputeCommandEncoder> enc, uint32_t B, uint32_t tap_idx) {
    Q4eTapParams tp{B, tap_idx, dflash_n_taps, 2048u};
    [enc setComputePipelineState:pso_tap_cur_mb];
    [enc setBuffer:b_cur offset:0 atIndex:0];
    [enc setBuffer:b_dflash_taps offset:0 atIndex:1];
    [enc setBytes:&tp length:sizeof(tp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  // Exact full or QSA Block-4 attention for single token m at position cur_pos
  uint32_t attn_slot(const Q4eLayer& lw) const {
    return &lw == &mtp.block ? 10u : lw.layer_idx / 4u;
  }

  static uint16_t* fp16(id<MTLBuffer> buf) { return static_cast<uint16_t*>(buf.contents); }

  bool prepare_layer(const Q4eLayer& lw, uint32_t committed, uint32_t pos, uint32_t count) {
    const auto slot = attn_slot(lw);
    auto* k = fp16(lw.k_cache);
    auto* v = fp16(lw.v_cache);
    if (tier->has_inflight_prefetch(slot) &&
        !tier->apply_completed_prefetch(slot, k, v, true, kv_error)) return false;
    return tier->prepare_write_range(slot, committed, pos, count, k, v, kv_error);
  }

  bool begin_trunk(uint32_t pos, uint32_t count, std::string& err) {
    if (!tier) return true;
    kv_write_pending = true;
    write_start = pos;
    for (const auto& lw : layers) {
      if (lw.is_recr) continue;
      if (!prepare_layer(lw, pos, pos, count)) { err = kv_error; return false; }
      const auto slot = attn_slot(lw);
      refresh[slot] = !prefilling && pos + 1u > Tier::kHotTokens &&
          tier->should_trigger_refresh(slot, decode_step, pos + 1u);
    }
    return true;
  }

  // MTP writes only known successors. Several pending updates may share a command buffer.
  void begin_mtp(uint32_t pos, uint32_t count, bool draft) {
    if (!tier || !kv_error.empty()) return;
    kv_write_pending = true;
    // A cancelled turn may have drafted the successor of its last live
    // hidden state. The bridge must replace that slot on the next turn.
    if (pos < mtp_end && mtp_pending == mtp_end) {
      tier->commit_tokens(10u, pos, mtp_end);
      mtp_pending = mtp_end = pos;
    }
    if (mtp_pending == mtp_end) {
      refresh[10] = false;
      mtp_start = pos;
    }
    if (!prepare_layer(mtp.block, mtp_end, pos, count)) return;
    mtp_pending = pos + count;
    refresh[10] = draft && mtp_pending > Tier::kHotTokens &&
        (mtp_end <= Tier::kHotTokens || tier->should_trigger_refresh(10, decode_step, mtp_pending));
  }

  bool finish_layer(const Q4eLayer& lw, uint32_t end, uint32_t tentative, std::string& err) {
    const auto slot = attn_slot(lw);
    tier->commit_tokens(slot, end, tentative);
    if (!refresh[slot]) return true;
    refresh[slot] = false;
    auto* wanted = static_cast<const uint32_t*>(b_want.contents) + slot * 512u;
    if (kv_config.async_prefetch) tier->enqueue_async_prefetch(slot, wanted, 512u);
    else if (!tier->ensure_blocks_resident_sync(slot, wanted, 512u, fp16(lw.k_cache),
                                                 fp16(lw.v_cache), err)) return false;
    return true;
  }

  bool finish_kv(uint32_t pos, uint32_t accepted, uint32_t batch, std::string& err) {
    if (!tier) return true;
    if (!kv_error.empty()) { err = kv_error; return false; }
    if (mtp_pending != mtp_end) {
      if (!finish_layer(mtp.block, mtp_pending, mtp_pending, err)) return false;
      mtp_end = mtp_pending;
    }
    if (exact_batch && batch && mtp.loaded && mtp_pending + 1u == pos + batch) {
      // MTP has only KV projections during prefill. Seed it from the last
      // trunk query until its first draft supplies an independent ranking.
      const auto* last = static_cast<const uint32_t*>(b_exact.contents)
                       + ((batch - 1u) % kMaxQsaSubBatch) * 512u;
      if (mtp_pending > Tier::kHotTokens &&
          !tier->ensure_blocks_resident_sync(10u, last, 512u, fp16(mtp.block.k_cache),
                                              fp16(mtp.block.v_cache), err)) return false;
    }
    if (batch) {
      for (const auto& lw : layers)
        if (!lw.is_recr && !finish_layer(lw, pos + accepted, pos + batch, err)) return false;
      if (!prefilling) ++decode_step;
    }
    kv_write_pending = false;
    return true;
  }

  template<class Params>
  void bind_tier(id<MTLComputeCommandEncoder> enc, const Q4eLayer& lw, Params& ip, bool exact) {
    const auto slot = attn_slot(lw);
    ip.batch_start = slot == 10u ? mtp_start : write_start;
    ip.want = exact ? 2u : uint32_t(refresh[slot]);
    [enc setBuffer:(__bridge id<MTLBuffer>)tier->block_to_phys_buf(slot) offset:0 atIndex:3];
    [enc setBuffer:(exact ? b_exact : b_want) offset:(exact ? 0 : slot * 2048u) atIndex:4];
  }

  void enc_attn_single_token(id<MTLComputeCommandEncoder> enc, const Q4eLayer& lw,
                             uint32_t m, uint32_t cur_pos, bool has_precomputed_idx_q) {
    const uint32_t seq_len = cur_pos + 1u;
    Q4eRopeParams rp{16u, 2u, 256u, 64u, cur_pos, phys_seq, freq_base, eps, uint32_t(tier != nullptr)};
    [enc setComputePipelineState:pso_attn_rope_kv];
    [enc setBuffer:b_pos_3d offset:0 atIndex:9];
    [enc setBuffer:b_qfull offset:m * 8192u * sizeof(float) atIndex:0];
    [enc setBuffer:b_k offset:m * 512u * sizeof(float) atIndex:1];
    [enc setBuffer:b_v offset:m * 512u * sizeof(float) atIndex:2];
    [enc setBuffer:lw.attn_q_norm.buf offset:lw.attn_q_norm.off atIndex:3];
    [enc setBuffer:lw.attn_k_norm.buf offset:lw.attn_k_norm.off atIndex:4];
    [enc setBuffer:b_q16 offset:0 atIndex:5];
    [enc setBuffer:lw.k_cache offset:0 atIndex:6];
    [enc setBuffer:lw.v_cache offset:0 atIndex:7];
    [enc setBytes:&rp length:sizeof(rp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(18, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (lw.has_indexer) {
      Q4eIdxParams ip{cur_pos, seq_len, seq_len >> 2, freq_base, eps, raw_mask};
      [enc setComputePipelineState:pso_idx_k_store_pool];
      [enc setBuffer:b_pos_3d offset:0 atIndex:5];
      [enc setBuffer:b_idx_k offset:m * 128u * sizeof(float) atIndex:0];
      [enc setBuffer:lw.idx_k_norm.buf offset:lw.idx_k_norm.off atIndex:1];
      [enc setBuffer:lw.idx_k_raw offset:0 atIndex:2];
      [enc setBuffer:lw.idx_k_pool offset:0 atIndex:3];
      [enc setBytes:&ip length:sizeof(ip) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (seq_len <= 2048u || !lw.has_indexer) {
      const uint32_t split_k = (seq_len < 64u) ? 1u : (seq_len < 256u ? 4u : (seq_len < 1024u ? 16u : 32u));
      Q4eAttnParams ap{16u, 2u, 256u, seq_len, phys_seq, split_k, 1.0f / 16.0f};
      [enc setComputePipelineState:pso_flash_d256];
      [enc setBuffer:b_q16 offset:0 atIndex:0];
      [enc setBuffer:lw.k_cache offset:0 atIndex:1];
      [enc setBuffer:lw.v_cache offset:0 atIndex:2];
      [enc setBuffer:b_po offset:0 atIndex:3];
      [enc setBuffer:b_pml offset:0 atIndex:4];
      [enc setBytes:&ap length:sizeof(ap) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(split_k, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:pso_flash_reduce];
      [enc setBuffer:b_po offset:0 atIndex:0];
      [enc setBuffer:b_pml offset:0 atIndex:1];
      [enc setBuffer:b_qfull offset:m * 8192u * sizeof(float) atIndex:2];
      [enc setBuffer:b_attn_out offset:m * 4096u * sizeof(float) atIndex:3];
      [enc setBytes:&ap length:sizeof(ap) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
      // Exact QSA Block-4 Lightning Indexer for seq_len > 2048!
      if (!has_precomputed_idx_q) {
        enc_mat(enc, lw.idx_q_proj, b_cur, m * 2048u * sizeof(float),
                b_idx_q, m * 512u * sizeof(float));
      }
      Q4eIdxParams ip{cur_pos, seq_len, seq_len >> 2, freq_base, eps, raw_mask};
      [enc setComputePipelineState:pso_idx_q_norm_rope];
      [enc setBuffer:b_pos_3d offset:0 atIndex:4];
      [enc setBuffer:b_idx_q offset:m * 512u * sizeof(float) atIndex:0];
      [enc setBuffer:lw.idx_q_norm.buf offset:lw.idx_q_norm.off atIndex:1];
      [enc setBuffer:b_idx_q_rot offset:0 atIndex:2];
      [enc setBytes:&ip length:sizeof(ip) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      [enc setComputePipelineState:pso_idx_score_blocks];
      [enc setBuffer:b_idx_q_rot offset:0 atIndex:0];
      [enc setBuffer:lw.idx_k_pool offset:0 atIndex:1];
      [enc setBuffer:b_idx_scores offset:0 atIndex:2];
      [enc setBytes:&ip length:sizeof(ip) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((ip.n_pool + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      [enc setComputePipelineState:(tier ? pso_tier : pso_idx_topk_select)];
      if (tier) {
        bind_tier(enc, lw, ip, false);
        // Only the anchor is guaranteed to survive speculative verification.
        if (m != 0u) ip.want = 0u;
      }
      [enc setBuffer:b_idx_scores offset:0 atIndex:0];
      [enc setBuffer:b_qsa_sel_pos offset:0 atIndex:1];
      [enc setBytes:&ip length:sizeof(ip) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      const uint32_t n_sel = 2048u + (seq_len & 3u);
      const uint32_t split_k = 32u;
      Q4eAttnParams ap{16u, 2u, 256u, n_sel, phys_seq, split_k, 1.0f / 16.0f};
      [enc setComputePipelineState:pso_flash_d256_qsa];
      [enc setBuffer:b_q16 offset:0 atIndex:0];
      [enc setBuffer:lw.k_cache offset:0 atIndex:1];
      [enc setBuffer:lw.v_cache offset:0 atIndex:2];
      [enc setBuffer:b_po offset:0 atIndex:3];
      [enc setBuffer:b_pml offset:0 atIndex:4];
      [enc setBuffer:b_qsa_sel_pos offset:0 atIndex:5];
      [enc setBytes:&ap length:sizeof(ap) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(split_k, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:pso_flash_reduce];
      [enc setBuffer:b_po offset:0 atIndex:0];
      [enc setBuffer:b_pml offset:0 atIndex:1];
      [enc setBuffer:b_qfull offset:m * 8192u * sizeof(float) atIndex:2];
      [enc setBuffer:b_attn_out offset:m * 4096u * sizeof(float) atIndex:3];
      [enc setBytes:&ap length:sizeof(ap) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
  }

  // The packed schedule keeps shared groups at key zero. Only the low 16 bits
  // change when substituting a physical slot for a logical expert.
  bool resolve_trap(const ExpertTrapState& trap, std::string& err) {
    const auto& lw = layers[trap.miss_layer];
    if (!expert_cache.ensure_layer_experts(trap.miss_layer, trap.required_ids, trap.required_count, err))
      return false;
    id<MTLBuffer> table = (__bridge id<MTLBuffer>)expert_cache.slot_table_buf();
    const auto* slots = static_cast<const int32_t*>(table.contents) + trap.miss_layer * kMaxExpertsPerLayer;
    const uint32_t capacity = expert_cache.bucket_capacity_slots(lw.bucket_id);
    const bool hot_enable = trap.batch_size >= 16u;
    return remap_experts(trap.batch_size, lw.n_experts, slots, capacity,
                         static_cast<uint32_t*>(b_moe_ids.contents),
                         static_cast<uint32_t*>(b_moe_sched.contents), err,
                         hot_enable ? static_cast<uint32_t*>(b_moe_hot_tiles.contents) : nullptr,
                         hot_enable ? static_cast<uint32_t*>(b_moe_indirect.contents) : nullptr,
                         moe_hot_thresh);
  }

  // Prologue is already encoded. Leave a live encoder for the caller's epilogue.
  // A resumed layer has already updated its recurrent state and selected routes.
  template<class EncodePrefix>
  bool encode_trunk(id<MTLCommandBuffer> __strong& cb, id<MTLComputeCommandEncoder> __strong& enc,
                    uint32_t batch, std::string& err, EncodePrefix prefix) {
    if (!dynamic_moe) {
      for (uint32_t l = 0; l < n_layers; ++l) {
        prefix(l);
        if (tier && !kv_error.empty()) { err = kv_error; return false; }
        enc_moe_mb(enc, layers[l], batch, false);
        enc_hc_combine_mb(enc, batch);
      }
      return true;
    }
    auto& trap = *static_cast<ExpertTrapState*>(b_trap.contents);
    ++trap.epoch;
    uint32_t start = 0;
    bool resume = false;
    while (start < n_layers) @autoreleasepool {
      const uint32_t end = std::min(n_layers, start + window);
      const uint32_t first_router = start + uint32_t(resume);
      for (uint32_t l = start; l < end; ++l) {
        const bool skip = resume && l == start;
        if (!skip) prefix(l);
        if (tier && !kv_error.empty()) { err = kv_error; return false; }
        enc_moe_mb(enc, layers[l], batch, skip);
        enc_hc_combine_mb(enc, batch);
      }
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        trap.tripped = 0;
        err = "Qwen4 Metal expert window failed";
        return false;
      }
      resume = trap.tripped != 0;
      const uint32_t next = resume ? trap.miss_layer : end;
      if (resume && (next < first_router || next >= end || trap.batch_size != batch ||
                     !trap.required_count || trap.required_count > batch * 8u ||
                     trap.required_count > kMaxTrapMissingIds ||
                     !trap.missing_count || trap.missing_count > trap.required_count)) {
        trap.tripped = 0;
        err = "Invalid expert trap";
        return false;
      }
      const uint32_t hits = next - first_router;
      if (hits) {
        expert_cache.record_hit_window(first_router, next, batch,
                                       static_cast<const ExpertStepSlotObs*>(b_obs.contents));
      }
      if (resume) {
        const bool filled = resolve_trap(trap, err);
        trap.tripped = 0;
        if (!filled) return false;
        window = std::max(2u, std::min(window, hits + 2u));
      } else {
        window = std::min(n_layers, window * 2u);
      }
      start = next;
      cb = [queue commandBuffer];
      enc = [cb computeCommandEncoder];
      if (!enc) { err = "Cannot create expert command encoder"; return false; }
      [enc setBuffer:b_trap offset:0 atIndex:30];
    }
    return true;
  }

  void record_step(uint32_t committed, uint32_t batch) {
    if (!profiling) return;
    profile_dirty = true;
    profile.record_committed_batch(n_layers, committed, kMaxExpertObsBatch,
        static_cast<const ExpertStepSlotObs*>(b_obs.contents), batch > 1u);
  }

  void set_positions(VisionMetadata spans, bool force_1d, uint32_t n_prompt) {
    active_vision_spans = std::move(spans);
    active_force_1d_rope = force_1d;
    active_pos_3d.resize(max_seq);
    active_rope_delta = build_positions(active_vision_spans, force_1d, n_prompt, active_pos_3d);
    std::memcpy(b_pos_3d.contents, active_pos_3d.data(), active_pos_3d.size() * sizeof(RopePosition));
  }

  bool stage_batch(const std::vector<Qwen4VisionSpan>& spans, uint32_t start, uint32_t count) {
    // A bridge uses the trunk's first row. MTP for this batch starts one token later.
    // Keep the two maps separate since both dispatches can share one command buffer.
    if (mtp.loaded)
      stage_vision(spans, start + 1u, count, static_cast<float*>(b_mtp_vis_override.contents),
                   static_cast<int32_t*>(b_mtp_vis_slot_map.contents));
    return stage_vision(spans, start, count, static_cast<float*>(b_vis_override.contents),
                        static_cast<int32_t*>(b_vis_slot_map.contents));
  }

  void override_hc(id<MTLComputeCommandEncoder> enc, uint32_t count) {
    [enc setComputePipelineState:pso_vis_override_hc_mb];
    [enc setBuffer:b_vis_override offset:0 atIndex:0];
    [enc setBuffer:b_vis_slot_map offset:0 atIndex:1];
    [enc setBuffer:b_res_hc offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(16, count, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }

  bool encode_token_step(id<MTLCommandBuffer> __strong& cb, id<MTLComputeCommandEncoder> __strong& enc,
                         std::string& err, uint32_t token_id, uint32_t pos,
                         NSUInteger ple_byte_off, bool compute_logits, bool run_argmax = true,
                         bool tap_dflash = false, bool visual = false) {
    if (!begin_trunk(pos, 1u, err)) return false;
    // 1. Token embedding -> b_res_hc[0]
    const uint32_t hidden = 2048u;
    [enc setComputePipelineState:pso_embed_hc];
    [enc setBuffer:tok_embd.buf offset:tok_embd.off atIndex:0];
    [enc setBuffer:b_res_hc offset:0 atIndex:1];
    [enc setBytes:&token_id length:sizeof(token_id) atIndex:2];
    [enc setBytes:&hidden length:sizeof(hidden) atIndex:3];
    [enc setBytes:&tok_embd_fmt length:sizeof(tok_embd_fmt) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (visual) override_hc(enc, 1u);

    const int db = cur_db;

    // 2. Hybrid trunk. Full residency keeps all layers in this encoder.
    if (!encode_trunk(cb, enc, 1u, err, [&](uint32_t il) {
      const auto& lw = layers[il];

      const bool want_tap = tap_dflash && il < dflash_tap_idx.size() && dflash_tap_idx[il] >= 0;
      if (want_tap && !dflash_tap_hc_mixed) {
        enc_tap_hc_mean(enc, 1u, static_cast<uint32_t>(dflash_tap_idx[il]));
      }

      if (lw.has_ple) {
        enc_mat(enc, lw.ple_key, b_ple_emb, ple_byte_off, b_ple_key);
        enc_mat(enc, lw.ple_value, b_ple_emb, ple_byte_off, b_ple_val);
        [enc setComputePipelineState:pso_ple_fuse];
        [enc setBuffer:b_res_hc offset:0 atIndex:0];
        [enc setBuffer:b_ple_key offset:0 atIndex:1];
        [enc setBuffer:b_ple_val offset:0 atIndex:2];
        [enc setBuffer:lw.ple_norm_key.buf offset:lw.ple_norm_key.off atIndex:3];
        [enc setBuffer:lw.ple_norm_query.buf offset:lw.ple_norm_query.off atIndex:4];
        [enc setBuffer:lw.ple_norm_conv.buf offset:lw.ple_norm_conv.off atIndex:5];
        [enc setBuffer:lw.ple_conv1d.buf offset:lw.ple_conv1d.off atIndex:6];
        [enc setBuffer:lw.ple_conv_hist[db] offset:0 atIndex:7];
        [enc setBytes:&eps length:sizeof(eps) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      enc_hc_mix(enc, b_res_hc, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up);

      if (want_tap && dflash_tap_hc_mixed) {
        enc_tap_cur(enc, 1u, static_cast<uint32_t>(dflash_tap_idx[il]));
      }

      if (lw.is_recr) {
        enc_mat(enc, lw.attn_qkv_gate, b_cur, 0, b_qkvz);
        enc_mat(enc, lw.ssm_beta_alpha, b_cur, 0, b_ba);

        [enc setComputePipelineState:pso_gdn_conv];
        [enc setBuffer:b_qkvz offset:0 atIndex:0];
        [enc setBuffer:lw.ssm_conv1d.buf offset:lw.ssm_conv1d.off atIndex:1];
        [enc setBuffer:lw.gdn_conv_hist[db] offset:0 atIndex:2];
        [enc setBuffer:b_qkv_conv offset:0 atIndex:3];
        [enc setBuffer:b_ba offset:0 atIndex:4];
        [enc setBuffer:lw.ssm_dt_bias.buf offset:lw.ssm_dt_bias.off atIndex:5];
        [enc setBuffer:lw.ssm_a.buf offset:lw.ssm_a.off atIndex:6];
        [enc setBuffer:b_beta offset:0 atIndex:7];
        [enc setBuffer:b_gate offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_gdn_l2];
        [enc setBuffer:b_qkv_conv offset:0 atIndex:0];
        [enc setBytes:&eps length:sizeof(eps) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:pso_gdn_step];
        [enc setBuffer:b_qkv_conv offset:0 atIndex:0];
        [enc setBuffer:b_qkvz offset:8192u * sizeof(float) atIndex:1];
        [enc setBuffer:b_beta offset:0 atIndex:2];
        [enc setBuffer:b_gate offset:0 atIndex:3];
        [enc setBuffer:lw.ssm_norm.buf offset:lw.ssm_norm.off atIndex:4];
        [enc setBuffer:lw.gdn_state[db] offset:0 atIndex:5];
        [enc setBuffer:b_attn_out offset:0 atIndex:6];
        [enc setBytes:&eps length:sizeof(eps) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        enc_mat(enc, lw.ssm_out, b_attn_out, 0, b_cur);
      } else {
        enc_mat(enc, lw.attn_q, b_cur, 0, b_qfull);
        enc_mat(enc, lw.attn_k, b_cur, 0, b_k);
        enc_mat(enc, lw.attn_v, b_cur, 0, b_v);
        if (lw.has_indexer) {
          enc_mat(enc, lw.idx_k_proj, b_cur, 0, b_idx_k, 0);
        }
        enc_attn_single_token(enc, lw, 0, pos, false);
        enc_mat(enc, lw.attn_output, b_attn_out, 0, b_cur);
      }

      enc_hc_combine(enc, b_res_hc);
      enc_hc_mix(enc, b_res_hc, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up);
    })) return false;

    if (!compute_logits) return true;

    enc_hc_mix(enc, b_res_hc, out_hc_norm, out_hc_down, out_hc_up);
    enc_mat(enc, lm_head, b_cur, 0, b_logits);
    if (run_argmax) enc_argmax(enc, b_logits, 0, 0);
    return true;
  }

  // ---- Native blk.40 MTP Draft Step (1 layer! ~0.06ms KV-only, ~2.2ms with draft token!) ----
  enum class MtpInput { Decode, Bridge, Prefill };

  void bind_mtp_embedding(id<MTLComputeCommandEncoder> enc, MtpInput input) {
    const bool bridge = input == MtpInput::Bridge;
    [enc setBuffer:(bridge ? b_vis_override : b_mtp_vis_override) offset:0 atIndex:7];
    if (input == MtpInput::Decode) {
      const int32_t text = -1;
      [enc setBytes:&text length:sizeof(text) atIndex:8];
    } else {
      [enc setBuffer:(bridge ? b_vis_slot_map : b_mtp_vis_slot_map) offset:0 atIndex:8];
    }
    [enc setBytes:&tok_embd_fmt length:sizeof(tok_embd_fmt) atIndex:9];
  }

  void encode_mtp_step(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> h_trunk_buf, NSUInteger h_trunk_off,
                       uint32_t next_tok_id, uint32_t pos, bool compute_draft,
                       MtpInput input = MtpInput::Decode) {
    begin_mtp(pos, 1u, compute_draft);
    if (tier && !kv_error.empty()) return;
    // 1. Fused e_norm (RMS 2048) + h_norm (global RMS 8192) -> b_mtp_eh[4, 4096]
    [enc setComputePipelineState:pso_mtp_prep];
    [enc setBuffer:tok_embd.buf offset:tok_embd.off atIndex:0];
    [enc setBuffer:h_trunk_buf offset:h_trunk_off atIndex:1];
    [enc setBuffer:mtp.enorm.buf offset:mtp.enorm.off atIndex:2];
    [enc setBuffer:mtp.hnorm.buf offset:mtp.hnorm.off atIndex:3];
    [enc setBuffer:b_mtp_eh offset:0 atIndex:4];
    [enc setBytes:&next_tok_id length:sizeof(next_tok_id) atIndex:5];
    [enc setBytes:&eps length:sizeof(eps) atIndex:6];
    bind_mtp_embedding(enc, input);
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 2. eh_proj across 4 HC streams in TWO M=2 calls -> b_mtp_res[4, 2048]
    enc_mat_m2(enc, mtp.eh_proj, b_mtp_eh, 0, b_mtp_res, 0);
    enc_mat_m2(enc, mtp.eh_proj, b_mtp_eh, 2u * 4096u * sizeof(float), b_mtp_res, 2u * 2048u * sizeof(float));

    // 3. blk.40 Full Attention + MoE (isolated inside b_mtp_res!)
    const auto& lw = mtp.block;
    enc_hc_mix(enc, b_mtp_res, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up);

    if (!compute_draft) {
      // Fast KV-only path (~60 us): skip dead attn_q, flash_decode, attn_output, and hc_combine!
      enc_mat(enc, lw.attn_k, b_cur, 0, b_k);
      enc_mat(enc, lw.attn_v, b_cur, 0, b_v);
      if (lw.has_indexer) {
        enc_mat(enc, lw.idx_k_proj, b_cur, 0, b_idx_k, 0);
      }
      Q4eRopeParams rp{0u, 2u, 256u, 64u, pos, phys_seq, freq_base, eps, uint32_t(tier != nullptr)};
      [enc setComputePipelineState:pso_attn_rope_kv];
      [enc setBuffer:b_pos_3d offset:0 atIndex:9];
      [enc setBuffer:b_qfull offset:0 atIndex:0];
      [enc setBuffer:b_k offset:0 atIndex:1];
      [enc setBuffer:b_v offset:0 atIndex:2];
      [enc setBuffer:lw.attn_q_norm.buf offset:lw.attn_q_norm.off atIndex:3];
      [enc setBuffer:lw.attn_k_norm.buf offset:lw.attn_k_norm.off atIndex:4];
      [enc setBuffer:b_q16 offset:0 atIndex:5];
      [enc setBuffer:lw.k_cache offset:0 atIndex:6];
      [enc setBuffer:lw.v_cache offset:0 atIndex:7];
      [enc setBytes:&rp length:sizeof(rp) atIndex:8];
      [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      if (lw.has_indexer) {
        const uint32_t seq_len = pos + 1u;
        Q4eIdxParams ip{pos, seq_len, seq_len >> 2, freq_base, eps, raw_mask};
        [enc setComputePipelineState:pso_idx_k_store_pool];
        [enc setBuffer:b_pos_3d offset:0 atIndex:5];
        [enc setBuffer:b_idx_k offset:0 atIndex:0];
        [enc setBuffer:lw.idx_k_norm.buf offset:lw.idx_k_norm.off atIndex:1];
        [enc setBuffer:lw.idx_k_raw offset:0 atIndex:2];
        [enc setBuffer:lw.idx_k_pool offset:0 atIndex:3];
        [enc setBytes:&ip length:sizeof(ip) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      return;
    }

    enc_mat(enc, lw.attn_q, b_cur, 0, b_qfull);
    enc_mat(enc, lw.attn_k, b_cur, 0, b_k);
    enc_mat(enc, lw.attn_v, b_cur, 0, b_v);
    if (lw.has_indexer) {
      enc_mat(enc, lw.idx_k_proj, b_cur, 0, b_idx_k, 0);
    }
    enc_attn_single_token(enc, lw, 0, pos, false);
    enc_mat(enc, lw.attn_output, b_attn_out, 0, b_cur);
    enc_hc_combine(enc, b_mtp_res);

    enc_hc_mix(enc, b_mtp_res, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up);
    enc_moe_single(enc, lw, 0);
    enc_hc_combine(enc, b_mtp_res);

    // 4. MTP HC Head -> Shared LM Head -> Draft Argmax -> b_argmax_out[0]
    enc_hc_mix(enc, b_mtp_res, mtp.hc_head_norm, mtp.hc_head_down, mtp.hc_head_up);
    enc_mat(enc, lm_head, b_cur, 0, b_logits);
    enc_argmax(enc, b_logits, 0, 0);
  }

  void encode_mtp_step(id<MTLComputeCommandEncoder> enc, NSUInteger h_trunk_off,
                       uint32_t next_tok_id, uint32_t pos, bool compute_draft,
                       MtpInput input = MtpInput::Decode) {
    encode_mtp_step(enc, b_res_hc, h_trunk_off, next_tok_id, pos, compute_draft, input);
  }

  // Batched KV-only blk.40 MTP sync for M_mtp tokens (1 < M_mtp <= kMaxPrefillBatch).
  // Eliminates M_mtp separate M=1 GEMV sweeps over eh_proj, hc_attn_down/up, attn_k, attn_v, idx_k.
  void encode_mtp_kv_batch(id<MTLComputeCommandEncoder> enc, const uint32_t* next_toks,
                           uint32_t M_mtp, uint32_t start_pos) {
    if (M_mtp == 0u) return;
    if (M_mtp == 1u) {
      encode_mtp_step(enc, 0, next_toks[0], start_pos, false, MtpInput::Prefill);
      return;
    }
    begin_mtp(start_pos, M_mtp, false);
    if (tier && !kv_error.empty()) return;
    std::memcpy(b_mtp_toks.contents, next_toks, M_mtp * sizeof(uint32_t));
    [enc setComputePipelineState:pso_mtp_prep_mb];
    [enc setBuffer:tok_embd.buf offset:tok_embd.off atIndex:0];
    [enc setBuffer:b_res_hc offset:0 atIndex:1];
    [enc setBuffer:mtp.enorm.buf offset:mtp.enorm.off atIndex:2];
    [enc setBuffer:mtp.hnorm.buf offset:mtp.hnorm.off atIndex:3];
    [enc setBuffer:b_mtp_eh offset:0 atIndex:4];
    [enc setBuffer:b_mtp_toks offset:0 atIndex:5];
    [enc setBytes:&eps length:sizeof(eps) atIndex:6];
    bind_mtp_embedding(enc, MtpInput::Prefill);
    [enc dispatchThreadgroups:MTLSizeMake(1, M_mtp, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // eh_proj across all 4 * M_mtp streams (chunked at <= kMaxPrefillBatch inside enc_mat_mb)
    enc_mat_mb(enc, mtp.eh_proj, b_mtp_eh, 0, b_mtp_res, 0, 4u * M_mtp);

    const auto& lw = mtp.block;
    enc_hc_mix_mb(enc, b_mtp_res, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, M_mtp, true);
    enc_mat_mb(enc, lw.attn_k, b_cur, 0, b_k, 0, M_mtp);
    enc_mat_mb(enc, lw.attn_v, b_cur, 0, b_v, 0, M_mtp);
    if (lw.has_indexer) {
      enc_mat_mb(enc, lw.idx_k_proj, b_cur, 0, b_idx_k, 0, M_mtp);
    }
    Q4eRopeParams rp{0u, 2u, 256u, 64u, start_pos, phys_seq, freq_base, eps, uint32_t(tier != nullptr)};
    [enc setComputePipelineState:pso_attn_rope_kv_mb];
    [enc setBuffer:b_pos_3d offset:0 atIndex:9];
    [enc setBuffer:b_qfull offset:0 atIndex:0];
    [enc setBuffer:b_k offset:0 atIndex:1];
    [enc setBuffer:b_v offset:0 atIndex:2];
    [enc setBuffer:lw.attn_q_norm.buf offset:lw.attn_q_norm.off atIndex:3];
    [enc setBuffer:lw.attn_k_norm.buf offset:lw.attn_k_norm.off atIndex:4];
    [enc setBuffer:b_q16 offset:0 atIndex:5];
    [enc setBuffer:lw.k_cache offset:0 atIndex:6];
    [enc setBuffer:lw.v_cache offset:0 atIndex:7];
    [enc setBytes:&rp length:sizeof(rp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(2, M_mtp, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    if (lw.has_indexer) {
      Q4eIdxMbParams ip_store{start_pos, M_mtp, 0u, 0u, freq_base, eps, raw_mask};
      [enc setComputePipelineState:pso_idx_k_store_mb];
      [enc setBuffer:b_idx_k offset:0 atIndex:0];
      [enc setBuffer:lw.idx_k_raw offset:0 atIndex:1];
      [enc setBytes:&ip_store length:sizeof(ip_store) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, M_mtp, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      const uint32_t first_blk = start_pos >> 2;
      const uint32_t end_excl_blk = (start_pos + M_mtp) >> 2;
      if (end_excl_blk > first_blk) {
        Q4eIdxMbParams ip_pool{first_blk, end_excl_blk - first_blk, 0u, 0u, freq_base, eps, raw_mask};
        [enc setComputePipelineState:pso_idx_k_pool_mb];
        [enc setBuffer:b_pos_3d offset:0 atIndex:4];
        [enc setBuffer:lw.idx_k_norm.buf offset:lw.idx_k_norm.off atIndex:0];
        [enc setBuffer:lw.idx_k_raw offset:0 atIndex:1];
        [enc setBuffer:lw.idx_k_pool offset:0 atIndex:2];
        [enc setBytes:&ip_pool length:sizeof(ip_pool) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(end_excl_blk - first_blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    }
  }

  // ---- Batched M=B Prefill Step (1 <= B <= 8, 1 weight read for B tokens + SLC MoE!) ----
  // Synchronize before reusing a working-set slot. A tripped window has not
  // produced scores for this layer and will replay it after the MoE miss.
  bool split_exact(id<MTLCommandBuffer> __strong& cb, id<MTLComputeCommandEncoder> __strong& enc) {
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      kv_error = "Qwen4 exact prefill command failed";
      return false;
    }
    cb = [queue commandBuffer];
    enc = [cb computeCommandEncoder];
    if (!enc) { kv_error = "Cannot resume Qwen4 exact prefill"; return false; }
    [enc setBuffer:b_trap offset:0 atIndex:30];
    return !static_cast<const ExpertTrapState*>(b_trap.contents)->tripped;
  }

  // Preserve the exact GPU tie selection. Split only when the union of cold
  // blocks exceeds the pool, completing all readers before the next gather.
  uint32_t gather_exact(const Q4eLayer& lw, uint32_t row, uint32_t rows, uint32_t start) {
    const auto slot = attn_slot(lw);
    auto* map = tier->block_to_phys_ptr(slot);
    const auto* wants = static_cast<const uint32_t*>(b_exact.contents);
    auto* selected = static_cast<uint32_t*>(b_qsa_sel_pos.contents);
    std::bitset<65536> seen;
    std::array<uint32_t, Tier::kWorkBlocks> cold;
    uint32_t count = 0, end = row;
    for (; end < rows; ++end) {
      const uint32_t before = count;
      bool overflow = false;
      for (uint32_t j = 0; j < 512u; ++j) {
        const uint32_t b = wants[end * 512u + j];
        if (b >= ((start + end + 1u) >> 2)) { kv_error = "Invalid QSA block"; return 0; }
        if (b >= (write_start >> 2) || map[b] < 528u || seen[b]) continue;
        if (count == cold.size()) { overflow = true; break; }
        cold[count++] = b;
        seen.set(b);
      }
      if (overflow) { count = before; break; }
    }
    if (count && !tier->ensure_blocks_resident_sync(slot, cold.data(), count,
                                                     fp16(lw.k_cache), fp16(lw.v_cache), kv_error)) return 0;
    for (uint32_t m = row; m < end; ++m) {
      auto* dst = selected + 2056u * m;
      for (uint32_t j = 0; j < 512u; ++j) {
        uint32_t b = wants[m * 512u + j];
        uint32_t phys = b >= (write_start >> 2) ? b & 511u : map[b];
        if (phys >= Tier::kPhysBlocks) { kv_error = "QSA working set incomplete"; return 0; }
        for (uint32_t t = 0; t < 4u; ++t) dst[4u * j + t] = phys * 4u + t;
      }
      const uint32_t seq = start + m + 1u;
      for (uint32_t t = 0; t < (seq & 3u); ++t) dst[2048u + t] = ((seq & ~3u) + t) & 2047u;
    }
    return end - row;
  }

  uint32_t prefill_batch_size() {
    uint32_t max_allowed_batch = scratch_batch;
    if (dynamic_moe) {
      uint32_t min_bucket_cap = kMaxExpertsPerLayer;
      for (const auto& bspec : layout.buckets) {
        min_bucket_cap = std::min<uint32_t>(
            min_bucket_cap, expert_cache.bucket_capacity_slots(bspec.bucket_id));
      }
      if (min_bucket_cap < kMaxExpertsPerLayer) {
        max_allowed_batch = std::min<uint32_t>(max_allowed_batch, std::max<uint32_t>(1u, min_bucket_cap / 8u));
      }
    }
    uint32_t max_batch = dynamic_moe ? std::min<uint32_t>(128u, max_allowed_batch) : max_allowed_batch;
    if (const char* env_b = std::getenv("MD_QWEN4_PREFILL_BATCH"); env_b && *env_b) {
      int v = std::atoi(env_b);
      if (v >= 1) max_batch = std::clamp<uint32_t>(static_cast<uint32_t>(v), 1u, max_allowed_batch);
    }
    if (dynamic_moe) {
      if (const char* env_db = std::getenv("MD_QWEN4_DYN_PREFILL_BATCH"); env_db && *env_db) {
        int v = std::atoi(env_db);
        if (v >= 1) max_batch = std::clamp<uint32_t>(static_cast<uint32_t>(v), 1u, max_allowed_batch);
      }
    }
    return max_batch;
  }

  uint32_t prefill_count(uint32_t pos, uint32_t remaining, uint32_t limit) const {
    uint32_t count = std::min(remaining, limit);
    if (tier && pos < Tier::kHotTokens) count = std::min(count, Tier::kHotTokens - pos);
    if (tier && !kv_config.prefill_exact_all && kv_config.tail_exact_tokens > 0u &&
        pos + remaining > Tier::kHotTokens) {
      const uint32_t tail_cap = std::min<uint32_t>(kv_config.tail_exact_tokens, 64u);
      if (remaining > tail_cap && count > remaining - tail_cap) {
        count = remaining - tail_cap;
      }
    }
    return count;
  }

  void set_prefill_mode(uint32_t end, uint32_t total) {
    prefilling = true;
    const uint32_t tail_cap = std::min<uint32_t>(kv_config.tail_exact_tokens, 64u);
    exact_batch = tier && end > Tier::kHotTokens &&
        (kv_config.prefill_exact_all || (tail_cap > 0u && total - end < tail_cap));
  }

  bool encode_batch_step(id<MTLCommandBuffer> __strong& cb, id<MTLComputeCommandEncoder> __strong& enc,
                         std::string& err, const int32_t* toks, uint32_t B,
                         uint32_t start_pos, NSUInteger ple_base_off,
                         bool compute_last_logits, bool run_argmax,
                         const std::vector<int32_t>& full_prompt, uint32_t total_prompt_len,
                         bool inject_dflash, bool visual) {
    if (B == 1u && !exact_batch) {
      if (!encode_token_step(cb, enc, err, static_cast<uint32_t>(toks[0]), start_pos, ple_base_off,
                        compute_last_logits, run_argmax, inject_dflash, visual)) return false;
      if (inject_dflash && dflash) {
        dflash->encode_inject(enc, b_dflash_taps, 0, start_pos, 1u);
      }
      if (mtp.loaded && start_pos + 1u < total_prompt_len) {
        encode_mtp_step(enc, 0, static_cast<uint32_t>(full_prompt[start_pos + 1u]),
                        start_pos, false, MtpInput::Prefill);
      }
      return true;
    }

    if (!begin_trunk(start_pos, B, err)) return false;
    const uint32_t hidden = 2048u;
    [enc setComputePipelineState:pso_embed_hc_mb];
    [enc setBuffer:tok_embd.buf offset:tok_embd.off atIndex:0];
    [enc setBuffer:b_res_hc offset:0 atIndex:1];
    [enc setBytes:toks length:B * sizeof(int32_t) atIndex:2];
    [enc setBytes:&hidden length:sizeof(hidden) atIndex:3];
    [enc setBytes:&tok_embd_fmt length:sizeof(tok_embd_fmt) atIndex:4];
    [enc setBytes:&B length:sizeof(B) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (visual) override_hc(enc, B);

    const int db = cur_db;
    if (!encode_trunk(cb, enc, B, err, [&](uint32_t il) {
      const auto& lw = layers[il];

      const bool want_tap = inject_dflash && il < dflash_tap_idx.size() && dflash_tap_idx[il] >= 0;
      if (want_tap && !dflash_tap_hc_mixed) {
        enc_tap_hc_mean(enc, B, static_cast<uint32_t>(dflash_tap_idx[il]));
      }

      if (lw.has_ple) {
        enc_mat_mb(enc, lw.ple_key, b_ple_emb, ple_base_off, b_ple_key, 0, B);
        enc_mat_mb(enc, lw.ple_value, b_ple_emb, ple_base_off, b_ple_val, 0, B);
        for (uint32_t m = 0; m < B; ++m) {
          [enc setComputePipelineState:pso_ple_fuse];
          [enc setBuffer:b_res_hc offset:m * 8192u * sizeof(float) atIndex:0];
          [enc setBuffer:b_ple_key offset:m * 8192u * sizeof(float) atIndex:1];
          [enc setBuffer:b_ple_val offset:m * 2048u * sizeof(float) atIndex:2];
          [enc setBuffer:lw.ple_norm_key.buf offset:lw.ple_norm_key.off atIndex:3];
          [enc setBuffer:lw.ple_norm_query.buf offset:lw.ple_norm_query.off atIndex:4];
          [enc setBuffer:lw.ple_norm_conv.buf offset:lw.ple_norm_conv.off atIndex:5];
          [enc setBuffer:lw.ple_conv1d.buf offset:lw.ple_conv1d.off atIndex:6];
          [enc setBuffer:lw.ple_conv_hist[db] offset:0 atIndex:7];
          [enc setBytes:&eps length:sizeof(eps) atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }

      enc_hc_mix_mb(enc, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, B, true);

      if (want_tap && dflash_tap_hc_mixed) {
        enc_tap_cur(enc, B, static_cast<uint32_t>(dflash_tap_idx[il]));
      }

      if (lw.is_recr) {
        enc_mat_mb(enc, lw.attn_qkv_gate, b_cur, 0, b_qkvz, 0, B);
        enc_mat_mb(enc, lw.ssm_beta_alpha, b_cur, 0, b_ba, 0, B);

        if (B >= 4u) {
          Q4eGdnMbParams gp{B, eps};
          [enc setComputePipelineState:pso_gdn_conv_mb];
          [enc setBuffer:b_qkvz offset:0 atIndex:0];
          [enc setBuffer:lw.ssm_conv1d.buf offset:lw.ssm_conv1d.off atIndex:1];
          [enc setBuffer:lw.gdn_conv_hist[db] offset:0 atIndex:2];
          [enc setBuffer:b_gdn_hist_tmp offset:0 atIndex:3];
          [enc setBuffer:b_qkv_conv offset:0 atIndex:4];
          [enc setBuffer:b_ba offset:0 atIndex:5];
          [enc setBuffer:lw.ssm_dt_bias.buf offset:lw.ssm_dt_bias.off atIndex:6];
          [enc setBuffer:lw.ssm_a.buf offset:lw.ssm_a.off atIndex:7];
          [enc setBuffer:b_beta offset:0 atIndex:8];
          [enc setBuffer:b_gate offset:0 atIndex:9];
          [enc setBytes:&gp length:sizeof(gp) atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          [enc setComputePipelineState:pso_gdn_copy_hist];
          [enc setBuffer:b_gdn_hist_tmp offset:0 atIndex:0];
          [enc setBuffer:lw.gdn_conv_hist[db] offset:0 atIndex:1];
          [enc dispatchThreadgroups:MTLSizeMake(96, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          [enc setComputePipelineState:pso_gdn_l2_mb];
          [enc setBuffer:b_qkv_conv offset:0 atIndex:0];
          [enc setBytes:&gp length:sizeof(gp) atIndex:1];
          [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

          [enc setComputePipelineState:pso_gdn_recur_reg_mb];
          [enc setBuffer:b_qkv_conv offset:0 atIndex:0];
          [enc setBuffer:b_beta offset:0 atIndex:1];
          [enc setBuffer:b_gate offset:0 atIndex:2];
          [enc setBuffer:lw.gdn_state[db] offset:0 atIndex:3];
          [enc setBuffer:b_attn_out offset:0 atIndex:4];
          [enc setBytes:&gp length:sizeof(gp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          [enc setComputePipelineState:pso_gdn_norm_gate_mb];
          [enc setBuffer:b_attn_out offset:0 atIndex:0];
          [enc setBuffer:b_qkvz offset:0 atIndex:1];
          [enc setBuffer:lw.ssm_norm.buf offset:lw.ssm_norm.off atIndex:2];
          [enc setBytes:&gp length:sizeof(gp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(32, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          for (uint32_t m = 0; m < B; ++m) {
            NSUInteger qkv_off = m * 12288u * sizeof(float);
            NSUInteger ba_off = m * 64u * sizeof(float);
            NSUInteger aout_off = m * 4096u * sizeof(float);

            [enc setComputePipelineState:pso_gdn_conv];
            [enc setBuffer:b_qkvz offset:qkv_off atIndex:0];
            [enc setBuffer:lw.ssm_conv1d.buf offset:lw.ssm_conv1d.off atIndex:1];
            [enc setBuffer:lw.gdn_conv_hist[db] offset:0 atIndex:2];
            [enc setBuffer:b_qkv_conv offset:0 atIndex:3];
            [enc setBuffer:b_ba offset:ba_off atIndex:4];
            [enc setBuffer:lw.ssm_dt_bias.buf offset:lw.ssm_dt_bias.off atIndex:5];
            [enc setBuffer:lw.ssm_a.buf offset:lw.ssm_a.off atIndex:6];
            [enc setBuffer:b_beta offset:0 atIndex:7];
            [enc setBuffer:b_gate offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_gdn_l2];
            [enc setBuffer:b_qkv_conv offset:0 atIndex:0];
            [enc setBytes:&eps length:sizeof(eps) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:pso_gdn_step];
            [enc setBuffer:b_qkv_conv offset:0 atIndex:0];
            [enc setBuffer:b_qkvz offset:qkv_off + 8192u * sizeof(float) atIndex:1];
            [enc setBuffer:b_beta offset:0 atIndex:2];
            [enc setBuffer:b_gate offset:0 atIndex:3];
            [enc setBuffer:lw.ssm_norm.buf offset:lw.ssm_norm.off atIndex:4];
            [enc setBuffer:lw.gdn_state[db] offset:0 atIndex:5];
            [enc setBuffer:b_attn_out offset:aout_off atIndex:6];
            [enc setBytes:&eps length:sizeof(eps) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        }
        enc_mat_mb(enc, lw.ssm_out, b_attn_out, 0, b_cur, 0, B);
      } else {
        enc_mat_mb(enc, lw.attn_q, b_cur, 0, b_qfull, 0, B);
        enc_mat_mb(enc, lw.attn_k, b_cur, 0, b_k, 0, B);
        enc_mat_mb(enc, lw.attn_v, b_cur, 0, b_v, 0, B);
        if (lw.has_indexer) {
          enc_mat_mb(enc, lw.idx_k_proj, b_cur, 0, b_idx_k, 0, B);
        }

        // Batched Q/K RMSNorm + IMRoPE + FP16 KV Cache Write across all B tokens
        Q4eRopeParams rp{16u, 2u, 256u, 64u, start_pos, phys_seq, freq_base, eps, uint32_t(tier != nullptr)};
        [enc setComputePipelineState:pso_attn_rope_kv_mb];
        [enc setBuffer:b_pos_3d offset:0 atIndex:9];
        [enc setBuffer:b_qfull offset:0 atIndex:0];
        [enc setBuffer:b_k offset:0 atIndex:1];
        [enc setBuffer:b_v offset:0 atIndex:2];
        [enc setBuffer:lw.attn_q_norm.buf offset:lw.attn_q_norm.off atIndex:3];
        [enc setBuffer:lw.attn_k_norm.buf offset:lw.attn_k_norm.off atIndex:4];
        [enc setBuffer:b_q16 offset:0 atIndex:5];
        [enc setBuffer:lw.k_cache offset:0 atIndex:6];
        [enc setBuffer:lw.v_cache offset:0 atIndex:7];
        [enc setBytes:&rp length:sizeof(rp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(18, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (lw.has_indexer) {
          Q4eIdxMbParams ip_store{start_pos, B, 0u, 0u, freq_base, eps, raw_mask};
          [enc setComputePipelineState:pso_idx_k_store_mb];
          [enc setBuffer:b_idx_k offset:0 atIndex:0];
          [enc setBuffer:lw.idx_k_raw offset:0 atIndex:1];
          [enc setBytes:&ip_store length:sizeof(ip_store) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          const uint32_t first_blk = start_pos >> 2;
          const uint32_t end_excl_blk = (start_pos + B) >> 2;
          if (end_excl_blk > first_blk) {
            Q4eIdxMbParams ip_pool{first_blk, end_excl_blk - first_blk, 0u, 0u, freq_base, eps, raw_mask};
            [enc setComputePipelineState:pso_idx_k_pool_mb];
            [enc setBuffer:b_pos_3d offset:0 atIndex:4];
            [enc setBuffer:lw.idx_k_norm.buf offset:lw.idx_k_norm.off atIndex:0];
            [enc setBuffer:lw.idx_k_raw offset:0 atIndex:1];
            [enc setBuffer:lw.idx_k_pool offset:0 atIndex:2];
            [enc setBytes:&ip_pool length:sizeof(ip_pool) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(end_excl_blk - first_blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        }

        const uint32_t m_dense = (!lw.has_indexer) ? B
                               : ((start_pos < 2048u) ? std::min<uint32_t>(B, 2048u - start_pos) : 0u);
        if (m_dense > 0u) {
          Q4eAttnParams ap{16u, 2u, 256u, start_pos, phys_seq, 1u, 1.0f / 16.0f};
          [enc setComputePipelineState:pso_flash_prefill_d256_mb];
          [enc setBuffer:b_q16 offset:0 atIndex:0];
          [enc setBuffer:lw.k_cache offset:0 atIndex:1];
          [enc setBuffer:lw.v_cache offset:0 atIndex:2];
          [enc setBuffer:b_qfull offset:0 atIndex:3];
          [enc setBuffer:b_attn_out offset:0 atIndex:4];
          [enc setBytes:&ap length:sizeof(ap) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(m_dense, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (m_dense < B) {
          const uint32_t n_qsa = B - m_dense;
          enc_mat_mb(enc, lw.idx_q_proj, b_cur, m_dense * 2048u * sizeof(float),
                     b_idx_q, m_dense * 512u * sizeof(float), n_qsa);
          const uint32_t scores_stride = (max_seq + 3u) / 4u;
          for (uint32_t q_off = m_dense; q_off < B; q_off += kMaxQsaSubBatch) {
            const uint32_t sub_B = std::min<uint32_t>(kMaxQsaSubBatch, B - q_off);
            const uint32_t sub_start = start_pos + q_off;
            const uint32_t max_n_pool = (sub_start + sub_B) >> 2;
            Q4eIdxMbParams ip{sub_start, sub_B, max_n_pool, scores_stride, freq_base, eps, raw_mask};

            [enc setComputePipelineState:pso_idx_q_norm_rope_mb];
            [enc setBuffer:b_pos_3d offset:0 atIndex:4];
            [enc setBuffer:b_idx_q offset:q_off * 512u * sizeof(float) atIndex:0];
            [enc setBuffer:lw.idx_q_norm.buf offset:lw.idx_q_norm.off atIndex:1];
            [enc setBuffer:b_idx_q_rot offset:0 atIndex:2];
            [enc setBytes:&ip length:sizeof(ip) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(4, sub_B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_idx_score_blocks_mb];
            [enc setBuffer:b_idx_q_rot offset:0 atIndex:0];
            [enc setBuffer:lw.idx_k_pool offset:0 atIndex:1];
            [enc setBuffer:b_idx_scores offset:0 atIndex:2];
            [enc setBytes:&ip length:sizeof(ip) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((max_n_pool + 3u) / 4u, sub_B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(tier ? pso_tier_mb : pso_idx_topk_select_mb)];
            if (tier) bind_tier(enc, lw, ip, exact_batch);
            [enc setBuffer:b_idx_scores offset:0 atIndex:0];
            [enc setBuffer:b_qsa_sel_pos offset:0 atIndex:1];
            [enc setBytes:&ip length:sizeof(ip) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(sub_B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (uint32_t row = 0; row < sub_B;) {
              uint32_t n = sub_B;
              if (exact_batch) {
                if (!split_exact(cb, enc)) return;
                n = gather_exact(lw, row, sub_B, sub_start);
                if (!n) return;
              }
              Q4eAttnParams ap{16u, 2u, 256u, sub_start + row, phys_seq, 1u, 1.0f / 16.0f};
              [enc setComputePipelineState:pso_flash_prefill_d256_qsa_mb];
              [enc setBuffer:b_q16 offset:(q_off + row) * 4096u * sizeof(f16) atIndex:0];
              [enc setBuffer:lw.k_cache offset:0 atIndex:1];
              [enc setBuffer:lw.v_cache offset:0 atIndex:2];
              [enc setBuffer:b_qfull offset:(q_off + row) * 8192u * sizeof(float) atIndex:3];
              [enc setBuffer:b_qsa_sel_pos offset:row * 2056u * sizeof(uint32_t) atIndex:4];
              [enc setBuffer:b_attn_out offset:(q_off + row) * 4096u * sizeof(float) atIndex:5];
              [enc setBytes:&ap length:sizeof(ap) atIndex:6];
              [enc dispatchThreadgroups:MTLSizeMake(n, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              row += n;
            }
          }
        }
        enc_mat_mb(enc, lw.attn_output, b_attn_out, 0, b_cur, 0, B);
      }

      enc_hc_combine_mb(enc, B);
      enc_hc_mix_mb(enc, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up, B, true);
    })) return false;

    // Immediately inject prefetched target taps into DFlash2 KV cache for [start_pos .. start_pos + B - 1]
    if (inject_dflash && dflash) {
      dflash->encode_inject(enc, b_dflash_taps, 0, start_pos, B);
    }

    // Populate blk.40 MTP KV cache in ONE batched pass for all tokens in batch whose next prompt token is known!
    if (mtp.loaded) {
      uint32_t next_toks[kMaxPrefillBatch];
      uint32_t m_mtp = 0u;
      for (uint32_t m = 0u; m < B && start_pos + m + 1u < total_prompt_len; ++m) {
        next_toks[m_mtp++] = static_cast<uint32_t>(full_prompt[start_pos + m + 1u]);
      }
      if (m_mtp > 0u) {
        encode_mtp_kv_batch(enc, next_toks, m_mtp, start_pos);
      }
    }

    if (!compute_last_logits) return true;

    enc_hc_mix(enc, b_res_hc, out_hc_norm, out_hc_down, out_hc_up, (B - 1u) * 8192u * sizeof(float));
    enc_mat(enc, lm_head, b_cur, 0, b_logits);
    if (run_argmax) enc_argmax(enc, b_logits, 0, 0);
    return true;
  }

  // ---- Multi-Token M=2..8 Trunk Verification with O(1) Ring State Rollback & Target Taps ----
  // Verifies toks[0..M-1] at positions [start_pos .. start_pos + M - 1]:
  //   - Token m reads recurrent state from slot (cur_db + m) % num_state_slots
  //     and writes updated state to slot (cur_db + m + 1) % num_state_slots!
  //   - Captures 4-stream HC mean taps at dflash target_layers into b_dflash_taps[0..M-1].
  //   - Runs untouched target Q6_K output.weight LM head on ALL M tokens -> b_logits[0..M-1].
  //   - When run_argmax is true, computes GPU argmax -> b_argmax_out[0..M-1].
  bool encode_verify_step_mb(id<MTLCommandBuffer> __strong& cb, id<MTLComputeCommandEncoder> __strong& enc,
                         std::string& err, const int32_t* toks, uint32_t M,
                             uint32_t start_pos, bool run_argmax, bool tap_dflash) {
    if (!begin_trunk(start_pos, M, err)) return false;
    const uint32_t hidden = 2048u;
    for (uint32_t m = 0; m < M; ++m) {
      uint32_t tid = static_cast<uint32_t>(toks[m]);
      [enc setComputePipelineState:pso_embed_hc];
      [enc setBuffer:tok_embd.buf offset:tok_embd.off atIndex:0];
      [enc setBuffer:b_res_hc offset:m * 8192u * sizeof(float) atIndex:1];
      [enc setBytes:&tid length:sizeof(tid) atIndex:2];
      [enc setBytes:&hidden length:sizeof(hidden) atIndex:3];
      [enc setBytes:&tok_embd_fmt length:sizeof(tok_embd_fmt) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    const uint32_t base_slot = static_cast<uint32_t>(cur_db);
    if (!encode_trunk(cb, enc, M, err, [&](uint32_t il) {
      const auto& lw = layers[il];

      const bool want_tap = tap_dflash && il < dflash_tap_idx.size() && dflash_tap_idx[il] >= 0;
      if (want_tap && !dflash_tap_hc_mixed) {
        enc_tap_hc_mean(enc, M, static_cast<uint32_t>(dflash_tap_idx[il]));
      }

      if (lw.has_ple) {
        enc_mat_mb(enc, lw.ple_key, b_ple_emb, 0, b_ple_key, 0, M);
        enc_mat_mb(enc, lw.ple_value, b_ple_emb, 0, b_ple_val, 0, M);
        for (uint32_t m = 0; m < M; ++m) {
          const uint32_t s_in  = (base_slot + m) % num_state_slots;
          const uint32_t s_out = (base_slot + m + 1u) % num_state_slots;
          [enc setComputePipelineState:pso_ple_fuse_db];
          [enc setBuffer:b_res_hc offset:m * 8192u * sizeof(float) atIndex:0];
          [enc setBuffer:b_ple_key offset:m * 8192u * sizeof(float) atIndex:1];
          [enc setBuffer:b_ple_val offset:m * 2048u * sizeof(float) atIndex:2];
          [enc setBuffer:lw.ple_norm_key.buf offset:lw.ple_norm_key.off atIndex:3];
          [enc setBuffer:lw.ple_norm_query.buf offset:lw.ple_norm_query.off atIndex:4];
          [enc setBuffer:lw.ple_norm_conv.buf offset:lw.ple_norm_conv.off atIndex:5];
          [enc setBuffer:lw.ple_conv1d.buf offset:lw.ple_conv1d.off atIndex:6];
          [enc setBuffer:lw.ple_conv_hist[s_in] offset:0 atIndex:7];
          [enc setBuffer:lw.ple_conv_hist[s_out] offset:0 atIndex:8];
          [enc setBytes:&eps length:sizeof(eps) atIndex:9];
          [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }

      enc_hc_mix_mb(enc, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, M, true);

      if (want_tap && dflash_tap_hc_mixed) {
        enc_tap_cur(enc, M, static_cast<uint32_t>(dflash_tap_idx[il]));
      }

      if (lw.is_recr) {
        enc_mat_mb(enc, lw.attn_qkv_gate, b_cur, 0, b_qkvz, 0, M);
        enc_mat_mb(enc, lw.ssm_beta_alpha, b_cur, 0, b_ba, 0, M);

        for (uint32_t m = 0; m < M; ++m) {
          const uint32_t s_in  = (base_slot + m) % num_state_slots;
          const uint32_t s_out = (base_slot + m + 1u) % num_state_slots;
          NSUInteger qkv_off  = m * 12288u * sizeof(float);
          NSUInteger ba_off   = m * 64u * sizeof(float);
          NSUInteger aout_off = m * 4096u * sizeof(float);

          [enc setComputePipelineState:pso_gdn_conv_db];
          [enc setBuffer:b_qkvz offset:qkv_off atIndex:0];
          [enc setBuffer:lw.ssm_conv1d.buf offset:lw.ssm_conv1d.off atIndex:1];
          [enc setBuffer:lw.gdn_conv_hist[s_in] offset:0 atIndex:2];
          [enc setBuffer:lw.gdn_conv_hist[s_out] offset:0 atIndex:3];
          [enc setBuffer:b_qkv_conv offset:0 atIndex:4];
          [enc setBuffer:b_ba offset:ba_off atIndex:5];
          [enc setBuffer:lw.ssm_dt_bias.buf offset:lw.ssm_dt_bias.off atIndex:6];
          [enc setBuffer:lw.ssm_a.buf offset:lw.ssm_a.off atIndex:7];
          [enc setBuffer:b_beta offset:0 atIndex:8];
          [enc setBuffer:b_gate offset:0 atIndex:9];
          [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          [enc setComputePipelineState:pso_gdn_l2];
          [enc setBuffer:b_qkv_conv offset:0 atIndex:0];
          [enc setBytes:&eps length:sizeof(eps) atIndex:1];
          [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

          [enc setComputePipelineState:pso_gdn_step_db];
          [enc setBuffer:b_qkv_conv offset:0 atIndex:0];
          [enc setBuffer:b_qkvz offset:qkv_off + 8192u * sizeof(float) atIndex:1];
          [enc setBuffer:b_beta offset:0 atIndex:2];
          [enc setBuffer:b_gate offset:0 atIndex:3];
          [enc setBuffer:lw.ssm_norm.buf offset:lw.ssm_norm.off atIndex:4];
          [enc setBuffer:lw.gdn_state[s_in] offset:0 atIndex:5];
          [enc setBuffer:lw.gdn_state[s_out] offset:0 atIndex:6];
          [enc setBuffer:b_attn_out offset:aout_off atIndex:7];
          [enc setBytes:&eps length:sizeof(eps) atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        enc_mat_mb(enc, lw.ssm_out, b_attn_out, 0, b_cur, 0, M);
      } else {
        enc_mat_mb(enc, lw.attn_q, b_cur, 0, b_qfull, 0, M);
        enc_mat_mb(enc, lw.attn_k, b_cur, 0, b_k, 0, M);
        enc_mat_mb(enc, lw.attn_v, b_cur, 0, b_v, 0, M);
        bool precomp_q = false;
        if (lw.has_indexer) {
          enc_mat_mb(enc, lw.idx_k_proj, b_cur, 0, b_idx_k, 0, M);
          if (start_pos + M > 2048u) {
            enc_mat_mb(enc, lw.idx_q_proj, b_cur, 0, b_idx_q, 0, M);
            precomp_q = true;
          }
        }
        for (uint32_t m = 0; m < M; ++m) {
          enc_attn_single_token(enc, lw, m, start_pos + m, precomp_q);
        }
        enc_mat_mb(enc, lw.attn_output, b_attn_out, 0, b_cur, 0, M);
      }

      enc_hc_combine_mb(enc, M);
      enc_hc_mix_mb(enc, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up, M, true);
    })) return false;

    // Final Output HC Mix + Untouched Target Q6_K LM Head for ALL M tokens!
    enc_hc_mix_mb(enc, out_hc_norm, out_hc_down, out_hc_up, M, false);
    enc_mat_mb(enc, lm_head, b_cur, 0, b_logits, 0, M);
    if (run_argmax) {
      for (uint32_t m = 0; m < M; ++m) {
        enc_argmax(enc, b_logits, uint64_t(m) * vocab_size * sizeof(float), m * sizeof(uint32_t));
      }
    }
    return true;
  }

  // ---- Single-Weight-Read M=2 Trunk Verification (with O(1) Double-Buffer Rollback!) ----
  // Verifies [tok0 @ pos, tok1 @ pos+1] reading EVERY dense matrix & 398 MB LM Head ONCE!
  // Leaves: b_res_hc[0] = h(pos), b_res_hc[1] = h(pos+1),
  //         b_argmax_out[0] = v0 (true greedy after tok0), b_argmax_out[1] = v1 (true greedy after tok1),
  //         state[cur_db] = state after tok1, state[1 - cur_db] = state after tok0!
  bool encode_dual_step(id<MTLCommandBuffer> __strong& cb, id<MTLComputeCommandEncoder> __strong& enc,
                        std::string& err, uint32_t tok0, uint32_t tok1, uint32_t pos) {
    if (!begin_trunk(pos, 2u, err)) return false;
    const uint32_t hidden = 2048u;
    uint32_t toks[2] = {tok0, tok1};
    for (uint32_t m = 0; m < 2u; ++m) {
      [enc setComputePipelineState:pso_embed_hc];
      [enc setBuffer:tok_embd.buf offset:tok_embd.off atIndex:0];
      [enc setBuffer:b_res_hc offset:m * 8192u * sizeof(float) atIndex:1];
      [enc setBytes:&toks[m] length:sizeof(uint32_t) atIndex:2];
      [enc setBytes:&hidden length:sizeof(hidden) atIndex:3];
      [enc setBytes:&tok_embd_fmt length:sizeof(tok_embd_fmt) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    const int s0 = cur_db;
    const int s1 = static_cast<int>((static_cast<uint32_t>(cur_db) + 1u) % num_state_slots);

    if (!encode_trunk(cb, enc, 2u, err, [&](uint32_t il) {
      const auto& lw = layers[il];

      if (lw.has_ple) {
        enc_mat_m2(enc, lw.ple_key, b_ple_emb, 0, b_ple_key, 0);
        enc_mat_m2(enc, lw.ple_value, b_ple_emb, 0, b_ple_val, 0);
        // Token 0: hist[s0] -> hist[s1]; Token 1: hist[s1] -> hist[s0]
        for (uint32_t m = 0; m < 2u; ++m) {
          id<MTLBuffer> hin  = lw.ple_conv_hist[m == 0u ? s0 : s1];
          id<MTLBuffer> hout = lw.ple_conv_hist[m == 0u ? s1 : s0];
          [enc setComputePipelineState:pso_ple_fuse_db];
          [enc setBuffer:b_res_hc offset:m * 8192u * sizeof(float) atIndex:0];
          [enc setBuffer:b_ple_key offset:m * 8192u * sizeof(float) atIndex:1];
          [enc setBuffer:b_ple_val offset:m * 2048u * sizeof(float) atIndex:2];
          [enc setBuffer:lw.ple_norm_key.buf offset:lw.ple_norm_key.off atIndex:3];
          [enc setBuffer:lw.ple_norm_query.buf offset:lw.ple_norm_query.off atIndex:4];
          [enc setBuffer:lw.ple_norm_conv.buf offset:lw.ple_norm_conv.off atIndex:5];
          [enc setBuffer:lw.ple_conv1d.buf offset:lw.ple_conv1d.off atIndex:6];
          [enc setBuffer:hin offset:0 atIndex:7];
          [enc setBuffer:hout offset:0 atIndex:8];
          [enc setBytes:&eps length:sizeof(eps) atIndex:9];
          [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }

      enc_hc_mix_m2(enc, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, true);

      if (lw.is_recr) {
        // Single-weight-read for BOTH 19.69 MB attn_qkv_gate AND ssm_beta_alpha!
        enc_mat_m2(enc, lw.attn_qkv_gate, b_cur, 0, b_qkvz, 0);
        enc_mat_m2(enc, lw.ssm_beta_alpha, b_cur, 0, b_ba, 0);

        // Sequential DeltaNet update across tok 0 (s0 -> s1) then tok 1 (s1 -> s0)!
        for (uint32_t m = 0; m < 2u; ++m) {
          id<MTLBuffer> chin  = lw.gdn_conv_hist[m == 0u ? s0 : s1];
          id<MTLBuffer> chout = lw.gdn_conv_hist[m == 0u ? s1 : s0];
          id<MTLBuffer> stin  = lw.gdn_state[m == 0u ? s0 : s1];
          id<MTLBuffer> stout = lw.gdn_state[m == 0u ? s1 : s0];
          NSUInteger qkv_off  = m * 12288u * sizeof(float);
          NSUInteger ba_off   = m * 64u * sizeof(float);
          NSUInteger aout_off = m * 4096u * sizeof(float);

          [enc setComputePipelineState:pso_gdn_conv_db];
          [enc setBuffer:b_qkvz offset:qkv_off atIndex:0];
          [enc setBuffer:lw.ssm_conv1d.buf offset:lw.ssm_conv1d.off atIndex:1];
          [enc setBuffer:chin offset:0 atIndex:2];
          [enc setBuffer:chout offset:0 atIndex:3];
          [enc setBuffer:b_qkv_conv offset:0 atIndex:4];
          [enc setBuffer:b_ba offset:ba_off atIndex:5];
          [enc setBuffer:lw.ssm_dt_bias.buf offset:lw.ssm_dt_bias.off atIndex:6];
          [enc setBuffer:lw.ssm_a.buf offset:lw.ssm_a.off atIndex:7];
          [enc setBuffer:b_beta offset:0 atIndex:8];
          [enc setBuffer:b_gate offset:0 atIndex:9];
          [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          [enc setComputePipelineState:pso_gdn_l2];
          [enc setBuffer:b_qkv_conv offset:0 atIndex:0];
          [enc setBytes:&eps length:sizeof(eps) atIndex:1];
          [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

          [enc setComputePipelineState:pso_gdn_step_db];
          [enc setBuffer:b_qkv_conv offset:0 atIndex:0];
          [enc setBuffer:b_qkvz offset:qkv_off + 8192u * sizeof(float) atIndex:1];
          [enc setBuffer:b_beta offset:0 atIndex:2];
          [enc setBuffer:b_gate offset:0 atIndex:3];
          [enc setBuffer:lw.ssm_norm.buf offset:lw.ssm_norm.off atIndex:4];
          [enc setBuffer:stin offset:0 atIndex:5];
          [enc setBuffer:stout offset:0 atIndex:6];
          [enc setBuffer:b_attn_out offset:aout_off atIndex:7];
          [enc setBytes:&eps length:sizeof(eps) atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        // Single-weight-read for ssm_out!
        enc_mat_m2(enc, lw.ssm_out, b_attn_out, 0, b_cur, 0);
      } else {
        // Single-weight-read for Q, K, V!
        enc_mat_m2(enc, lw.attn_q, b_cur, 0, b_qfull, 0);
        enc_mat_m2(enc, lw.attn_k, b_cur, 0, b_k, 0);
        enc_mat_m2(enc, lw.attn_v, b_cur, 0, b_v, 0);
        bool precomp_q = false;
        if (lw.has_indexer) {
          enc_mat_mb(enc, lw.idx_k_proj, b_cur, 0, b_idx_k, 0, 2u);
          if (pos + 2u > 2048u) {
            enc_mat_mb(enc, lw.idx_q_proj, b_cur, 0, b_idx_q, 0, 2u);
            precomp_q = true;
          }
        }
        for (uint32_t m = 0; m < 2u; ++m) {
          enc_attn_single_token(enc, lw, m, pos + m, precomp_q);
        }
        // Single-weight-read for attn_output!
        enc_mat_m2(enc, lw.attn_output, b_attn_out, 0, b_cur, 0);
      }

      enc_hc_combine_m2(enc);
      enc_hc_mix_m2(enc, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up, true);
    })) return false;

    // Final Output HC Mix + Single-Weight-Read 398 MB LM Head for BOTH tokens!
    enc_hc_mix_m2(enc, out_hc_norm, out_hc_down, out_hc_up, false);
    enc_mat_m2(enc, lm_head, b_cur, 0, b_logits, 0);
    enc_argmax(enc, b_logits, 0, 0);
    enc_argmax(enc, b_logits, vocab_size * sizeof(float), sizeof(uint32_t));
    return true;
  }

  uint64_t prefix_cache_max_bytes() const {
    uint64_t mib = 512u;
    if (const char* env_mb = std::getenv("MAKO_PREFIX_CACHE_MIB"); env_mb && *env_mb) {
      char* end = nullptr;
      unsigned long long v = std::strtoull(env_mb, &end, 10);
      if (end != env_mb && *end == '\0') {
        mib = static_cast<uint64_t>(v);
      }
    }
    return mib * (1024ULL * 1024ULL);
  }

  uint64_t estimate_checkpoint_bytes(uint32_t seq_len) const {
    uint64_t bytes = uint64_t(seq_len) * (sizeof(int32_t) + sizeof(RopePosition))
                   + active_vision_spans.size() * sizeof(Qwen4VisionSpanMeta) + 8192ULL * sizeof(float);
    for (const auto& lw : layers) {
      if (lw.has_ple && lw.ple_conv_hist[0]) bytes += 9ULL * 8192ULL * sizeof(float);
      if (lw.is_recr) {
        bytes += (3ULL * 8192ULL + 32ULL * 128ULL * 128ULL) * sizeof(float);
      } else {
        bytes += 4ULL * uint64_t(seq_len) * 256ULL * sizeof(uint16_t); // k_cache + v_cache (2 heads each)
        if (lw.has_indexer) {
          const uint64_t pool_blks = std::min<uint64_t>((uint64_t(seq_len) + 3u) / 4u, (uint64_t(max_seq) + 3u) / 4u);
          bytes += (uint64_t(seq_len) + pool_blks) * 128ULL * sizeof(uint16_t);
        }
      }
    }
    if (mtp.loaded) {
      bytes += 4ULL * uint64_t(seq_len) * 256ULL * sizeof(uint16_t);
      if (mtp.block.has_indexer) {
        const uint64_t pool_blks = std::min<uint64_t>((uint64_t(seq_len) + 3u) / 4u, (uint64_t(max_seq) + 3u) / 4u);
        bytes += (uint64_t(seq_len) + pool_blks) * 128ULL * sizeof(uint16_t);
      }
    }
    return bytes;
  }

  // Exact head-major [2][max_seq][256] FP16 slice capture & restore matching md_qwen4_kernels.metal
  bool capture_attn_kv(const Q4eLayer& lw, uint32_t seq_len, AttnKvSlice& out) const {
    out.seq_len = seq_len;
    if (tier) {
      std::string error;
      if (!tier->export_layer_kv(attn_slot(lw), seq_len, fp16(lw.k_cache), fp16(lw.v_cache),
                                 out.k_cache, out.v_cache, error)) return false;
      auto* pool = fp16(lw.idx_k_pool);
      auto* tail = fp16(lw.idx_k_raw) + ((seq_len & ~3u) & raw_mask) * 128u;
      out.idx_k_pool.assign(pool, pool + (seq_len >> 2) * 128u);
      out.idx_k_raw.assign(tail, tail + (seq_len & 3u) * 128u);
      return true;
    }
    const size_t head_elems = size_t(seq_len) * 256u;
    const size_t kv_stride_elems = size_t(max_seq) * 256u;
    out.k_cache.resize(2u * head_elems);
    out.v_cache.resize(2u * head_elems);
    if (lw.k_cache && head_elems > 0u) {
      const uint16_t* src = static_cast<const uint16_t*>(lw.k_cache.contents);
      std::memcpy(out.k_cache.data(), src, head_elems * sizeof(uint16_t));
      std::memcpy(out.k_cache.data() + head_elems, src + kv_stride_elems, head_elems * sizeof(uint16_t));
    }
    if (lw.v_cache && head_elems > 0u) {
      const uint16_t* src = static_cast<const uint16_t*>(lw.v_cache.contents);
      std::memcpy(out.v_cache.data(), src, head_elems * sizeof(uint16_t));
      std::memcpy(out.v_cache.data() + head_elems, src + kv_stride_elems, head_elems * sizeof(uint16_t));
    }
    if (lw.has_indexer) {
      const size_t raw_elems = size_t(seq_len) * 128u;
      const size_t pool_blks = std::min<size_t>((size_t(seq_len) + 3u) / 4u, (size_t(max_seq) + 3u) / 4u);
      const size_t pool_elems = pool_blks * 128u;
      out.idx_k_raw.resize(raw_elems);
      out.idx_k_pool.resize(pool_elems);
      if (lw.idx_k_raw && raw_elems > 0u) {
        std::memcpy(out.idx_k_raw.data(), lw.idx_k_raw.contents, raw_elems * sizeof(uint16_t));
      }
      if (lw.idx_k_pool && pool_elems > 0u) {
        std::memcpy(out.idx_k_pool.data(), lw.idx_k_pool.contents, pool_elems * sizeof(uint16_t));
      }
    } else {
      out.idx_k_raw.clear();
      out.idx_k_pool.clear();
    }
    return true;
  }

  bool restore_attn_kv(Q4eLayer& lw, const AttnKvSlice& in) {
    if (tier) {
      if (!tier->import_layer_kv(attn_slot(lw), in.seq_len, in.k_cache.data(), in.v_cache.data(),
                                 fp16(lw.k_cache), fp16(lw.v_cache), kv_error)) return false;
      std::copy(in.idx_k_pool.begin(), in.idx_k_pool.end(), fp16(lw.idx_k_pool));
      auto* tail = fp16(lw.idx_k_raw) + ((in.seq_len & ~3u) & raw_mask) * 128u;
      std::copy(in.idx_k_raw.begin(), in.idx_k_raw.end(), tail);
      return true;
    }
    const size_t head_elems = size_t(in.seq_len) * 256u;
    const size_t kv_stride_elems = size_t(max_seq) * 256u;
    if (lw.k_cache && in.k_cache.size() == 2u * head_elems && head_elems > 0u) {
      uint16_t* dst = static_cast<uint16_t*>(lw.k_cache.contents);
      std::memcpy(dst, in.k_cache.data(), head_elems * sizeof(uint16_t));
      std::memcpy(dst + kv_stride_elems, in.k_cache.data() + head_elems, head_elems * sizeof(uint16_t));
    }
    if (lw.v_cache && in.v_cache.size() == 2u * head_elems && head_elems > 0u) {
      uint16_t* dst = static_cast<uint16_t*>(lw.v_cache.contents);
      std::memcpy(dst, in.v_cache.data(), head_elems * sizeof(uint16_t));
      std::memcpy(dst + kv_stride_elems, in.v_cache.data() + head_elems, head_elems * sizeof(uint16_t));
    }
    if (lw.has_indexer) {
      if (lw.idx_k_raw && !in.idx_k_raw.empty()) {
        std::memcpy(lw.idx_k_raw.contents, in.idx_k_raw.data(), in.idx_k_raw.size() * sizeof(uint16_t));
      }
      if (lw.idx_k_pool && !in.idx_k_pool.empty()) {
        std::memcpy(lw.idx_k_pool.contents, in.idx_k_pool.data(), in.idx_k_pool.size() * sizeof(uint16_t));
      }
    }
    return true;
  }

  bool capture_checkpoint(const std::vector<int32_t>& seq, const float* last_h8192,
                          HybridCheckpoint& out) const {
    const uint32_t ckpt_len = static_cast<uint32_t>(seq.size());
    out.tokens = seq;
    out.vision_spans = active_vision_spans;
    out.force_1d_rope = active_force_1d_rope;
    out.rope_delta = active_rope_delta;
    out.pos_3d.assign(active_pos_3d.begin(), active_pos_3d.begin() + ckpt_len);
    out.last_res_hc.assign(last_h8192, last_h8192 + 8192u);
    out.ple_conv_hist.clear();
    out.gdn_conv_hist.clear();
    out.gdn_state.clear();
    out.attn_kv.clear();
    out.mtp_kv.clear();
    out.has_mtp_kv = false;

    const int db = cur_db;
    for (const auto& lw : layers) {
      if (lw.has_ple && lw.ple_conv_hist[db]) {
        const float* src = static_cast<const float*>(lw.ple_conv_hist[db].contents);
        out.ple_conv_hist.assign(src, src + 9u * 8192u);
      }
      if (lw.is_recr) {
        const float* csrc = static_cast<const float*>(lw.gdn_conv_hist[db].contents);
        const float* ssrc = static_cast<const float*>(lw.gdn_state[db].contents);
        out.gdn_conv_hist.emplace_back(csrc, csrc + 3u * 8192u);
        out.gdn_state.emplace_back(ssrc, ssrc + 32u * 128u * 128u);
      } else {
        AttnKvSlice slice;
        if (!capture_attn_kv(lw, ckpt_len, slice)) return false;
        out.attn_kv.push_back(std::move(slice));
      }
    }
    if (mtp.loaded) {
      // The final prompt hidden state has no known successor yet.
      if (tier && mtp_end + 1u != ckpt_len) return false;
      if (!capture_attn_kv(mtp.block, tier ? mtp_end : ckpt_len, out.mtp_kv)) return false;
      out.has_mtp_kv = true;
    }
    return true;
  }

  // Swap payloads to avoid a second full logical KV allocation during persistence.
  static void exchange_snapshot(HybridCheckpoint& ram, HybridDiskSnapshot& file) {
    ram.tokens.swap(file.tokens);
    ram.last_res_hc.swap(file.last_res_hc);
    ram.ple_conv_hist.swap(file.ple_conv_hist);
    ram.gdn_conv_hist.swap(file.gdn_conv_hist);
    ram.gdn_state.swap(file.gdn_state);
    std::swap(ram.has_mtp_kv, file.has_mtp_kv);
    auto exchange_layer = [](AttnKvSlice& a, HybridDiskLayerKv& b) {
      a.k_cache.swap(b.k_fp16);
      a.v_cache.swap(b.v_fp16);
      a.idx_k_pool.swap(b.idx_k_pool);
      a.idx_k_raw.swap(b.idx_k_tail_raw);
      a.seq_len = uint32_t(a.k_cache.size() / 512u);
    };
    const size_t layers_count = std::max(ram.attn_kv.size(), file.attn_kv.size());
    ram.attn_kv.resize(layers_count);
    file.attn_kv.resize(layers_count);
    for (size_t i = 0; i < layers_count; ++i) exchange_layer(ram.attn_kv[i], file.attn_kv[i]);
    exchange_layer(ram.mtp_kv, file.mtp_kv);
  }

  bool restore_disk(const std::vector<int32_t>& prompt) {
    HybridDiskSnapshot file;
    std::string error;
    if (!disk || prompt.size() <= 64u ||
        !disk->load_longest_prefix(layout.model_fingerprint, prompt, uint32_t(prompt.size() - 1u),
                                   mtp.loaded, file, error)) return false;
    const size_t n = file.tokens.size();
    if (file.model_fingerprint != layout.model_fingerprint || n < 64u || n >= prompt.size() ||
        !std::equal(file.tokens.begin(), file.tokens.end(), prompt.begin()) ||
        file.last_res_hc.size() != 8192u || file.attn_kv.size() != 10u ||
        file.ple_conv_hist.size() != (layers[1].has_ple ? 9u * 8192u : 0u) ||
        file.gdn_conv_hist.size() != 30u || file.gdn_state.size() != 30u) return false;
    for (size_t i = 0; i < 30u; ++i)
      if (file.gdn_conv_hist[i].size() != 3u * 8192u ||
          file.gdn_state[i].size() != 32u * 128u * 128u) return false;
    auto valid_layer = [](const HybridDiskLayerKv& l, size_t len) {
      return l.k_fp16.size() == len * 512u && l.v_fp16.size() == len * 512u &&
             l.idx_k_pool.size() == (len >> 2) * 128u && l.idx_k_tail_raw.size() == (len & 3u) * 128u;
    };
    for (const auto& l : file.attn_kv) if (!valid_layer(l, n)) return false;
    if (mtp.loaded && (!file.has_mtp_kv || !valid_layer(file.mtp_kv, n - 1u))) return false;
    HybridCheckpoint slot;
    exchange_snapshot(slot, file);
    slot.pos_3d.resize(n);
    build_positions({}, false, uint32_t(n), slot.pos_3d);
    if (!restore_checkpoint(slot)) { reset_active_metal_state(); return false; }
    dflash_kv_synced = false;
    return true;
  }

  void save_prefix_slot(const std::vector<int32_t>& seq, const float* last_h8192,
                        size_t* protected_idx = nullptr) {
    if (seq.empty() || !last_h8192 || seq.size() > max_seq) return;
    const uint64_t cap_bytes = prefix_cache_max_bytes();
    const uint64_t est_bytes = estimate_checkpoint_bytes(static_cast<uint32_t>(seq.size()));
    const bool persist = disk && active_vision_spans.empty() && !active_force_1d_rope && seq.size() >= 64u;
    if (!persist && (cap_bytes == 0u || est_bytes > cap_bytes)) return;

    for (size_t i = 0; i < prefix_slots.size(); ++i) {
      if (prefix_slots[i].tokens == seq && matches_live_vision(prefix_slots[i])) {
        prefix_slots[i].last_used_seq = ++prefix_lru_clock;
        return;
      }
    }

    HybridCheckpoint ckpt;
    if (!capture_checkpoint(seq, last_h8192, ckpt)) return;
    if (persist) {
      HybridDiskSnapshot file;
      file.model_fingerprint = layout.model_fingerprint;
      exchange_snapshot(ckpt, file);
      std::string error;
      disk->save_snapshot(file, error); // Cache misses and disk quota failures are non-fatal.
      if (!cap_bytes || est_bytes > cap_bytes) return;
      exchange_snapshot(ckpt, file);
    }
    ckpt.last_used_seq = ++prefix_lru_clock;
    const uint64_t newest_seq = ckpt.last_used_seq;
    if (ckpt.approx_bytes() > cap_bytes) return;

    const size_t prot = protected_idx ? *protected_idx : std::numeric_limits<size_t>::max();
    size_t replace_idx = std::numeric_limits<size_t>::max();
    for (size_t i = 0; i < prefix_slots.size(); ++i) {
      if (i == prot) continue;
      const auto& s = prefix_slots[i];
      if (s.tokens.size() < seq.size() && matches_live_vision(s) &&
          std::equal(s.tokens.begin(), s.tokens.end(), seq.begin())) {
        if (replace_idx == std::numeric_limits<size_t>::max() ||
            s.tokens.size() > prefix_slots[replace_idx].tokens.size()) {
          replace_idx = i;
        }
      }
    }

    if (replace_idx != std::numeric_limits<size_t>::max()) {
      prefix_slots[replace_idx] = std::move(ckpt);
    } else {
      prefix_slots.push_back(std::move(ckpt));
    }

    auto total_bytes = [&]() -> uint64_t {
      uint64_t sum = 0u;
      for (const auto& s : prefix_slots) sum += s.approx_bytes();
      return sum;
    };
    while (prefix_slots.size() > kMaxPrefixSlots || total_bytes() > cap_bytes) {
      const size_t cur_prot = protected_idx ? *protected_idx : std::numeric_limits<size_t>::max();
      size_t victim = std::numeric_limits<size_t>::max();
      for (size_t i = 0; i < prefix_slots.size(); ++i) {
        if (i == cur_prot || prefix_slots[i].last_used_seq == newest_seq) continue;
        if (victim == std::numeric_limits<size_t>::max() ||
            prefix_slots[i].last_used_seq < prefix_slots[victim].last_used_seq) {
          victim = i;
        }
      }
      if (victim == std::numeric_limits<size_t>::max()) {
        for (size_t i = 0; i < prefix_slots.size(); ++i) {
          if (prefix_slots[i].last_used_seq == newest_seq) {
            if (protected_idx && i < *protected_idx) --(*protected_idx);
            prefix_slots.erase(prefix_slots.begin() + static_cast<ptrdiff_t>(i));
            break;
          }
        }
        break;
      }
      if (protected_idx && victim < *protected_idx) --(*protected_idx);
      prefix_slots.erase(prefix_slots.begin() + static_cast<ptrdiff_t>(victim));
    }
  }

  bool matches_live_vision(const HybridCheckpoint& slot) const {
    return vision_prefix_matches(slot.vision_spans, slot.force_1d_rope, slot.tokens.size(),
                                 active_vision_spans, active_force_1d_rope);
  }

  bool restore_checkpoint(HybridCheckpoint& slot) {
    if (slot.pos_3d.size() != slot.tokens.size() || slot.tokens.size() > max_seq) return false;
    if (tier) {
      tier->reset_session();
      mtp_end = mtp_pending = 0;
      refresh.fill(false);
    }
    slot.last_used_seq = ++prefix_lru_clock;
    cur_db = 0;
    const int db = cur_db;
    size_t ri = 0u, ai = 0u;
    for (auto& lw : layers) {
      if (lw.has_ple && lw.ple_conv_hist[db] && slot.ple_conv_hist.size() == 9u * 8192u) {
        std::memcpy(lw.ple_conv_hist[db].contents, slot.ple_conv_hist.data(),
                    9u * 8192u * sizeof(float));
      }
      if (lw.is_recr && ri < slot.gdn_conv_hist.size() && ri < slot.gdn_state.size()) {
        std::memcpy(lw.gdn_conv_hist[db].contents, slot.gdn_conv_hist[ri].data(),
                    3u * 8192u * sizeof(float));
        std::memcpy(lw.gdn_state[db].contents, slot.gdn_state[ri].data(),
                    32u * 128u * 128u * sizeof(float));
        ++ri;
      } else if (!lw.is_recr && ai < slot.attn_kv.size()) {
        if (!restore_attn_kv(lw, slot.attn_kv[ai])) return false;
        ++ai;
      }
    }
    if (mtp.loaded && slot.has_mtp_kv) {
      if (!restore_attn_kv(mtp.block, slot.mtp_kv)) return false;
      if (tier) mtp_pending = mtp_end = slot.mtp_kv.seq_len;
    }
    active_vision_spans = slot.vision_spans;
    active_force_1d_rope = slot.force_1d_rope;
    active_rope_delta = slot.rope_delta;
    active_pos_3d = slot.pos_3d;
    std::memcpy(b_pos_3d.contents, active_pos_3d.data(), active_pos_3d.size() * sizeof(RopePosition));
    active_seq = slot.tokens;
    active_last_res_hc = slot.last_res_hc;
    return true;
  }

  void reset_active_metal_state() {
    if (tier) {
      tier->reset_session();
      mtp_end = mtp_pending = decode_step = 0;
      refresh.fill(false);
      kv_error.clear();
      prefilling = exact_batch = kv_write_pending = false;
    }
    cur_db = 0;
    dflash_kv_synced = true;
    active_vision_spans.clear();
    active_pos_3d.clear();
    active_rope_delta = 0;
    active_force_1d_rope = false;
    active_seq.clear();
    active_last_res_hc.clear();
    for (auto& lw : layers) {
      for (uint32_t b = 0; b < num_state_slots; ++b) {
        if (lw.ple_conv_hist[b]) std::memset(lw.ple_conv_hist[b].contents, 0, lw.ple_conv_hist[b].length);
        if (lw.gdn_conv_hist[b]) std::memset(lw.gdn_conv_hist[b].contents, 0, lw.gdn_conv_hist[b].length);
        if (lw.gdn_state[b]) std::memset(lw.gdn_state[b].contents, 0, lw.gdn_state[b].length);
      }
      if (lw.k_cache) std::memset(lw.k_cache.contents, 0, lw.k_cache.length);
      if (lw.v_cache) std::memset(lw.v_cache.contents, 0, lw.v_cache.length);
      if (lw.idx_k_raw) std::memset(lw.idx_k_raw.contents, 0, lw.idx_k_raw.length);
      if (lw.idx_k_pool) std::memset(lw.idx_k_pool.contents, 0, lw.idx_k_pool.length);
    }
    if (mtp.loaded) {
      auto& lw = mtp.block;
      if (lw.k_cache) std::memset(lw.k_cache.contents, 0, lw.k_cache.length);
      if (lw.v_cache) std::memset(lw.v_cache.contents, 0, lw.v_cache.length);
      if (lw.idx_k_raw) std::memset(lw.idx_k_raw.contents, 0, lw.idx_k_raw.length);
      if (lw.idx_k_pool) std::memset(lw.idx_k_pool.contents, 0, lw.idx_k_pool.length);
    }
    if (dflash_active && dflash) {
      dflash->reset_cache();
    }
  }

  bool load_indexer_weights(const std::string& pfx, Q4eLayer& lw, std::string& err) {
    if (!gguf.find_tensor(pfx + "indexer.q_proj.weight")) {
      if (tier) { err = "Missing QSA indexer for Flash-KV"; return false; }
      lw.has_indexer = false;
      return true;
    }
    if (!load_mat(pfx + "indexer.q_proj.weight", false, lw.idx_q_proj, err)) return false;
    if (!load_mat(pfx + "indexer.k_proj.weight", false, lw.idx_k_proj, err)) return false;
    if (!load_f32_vec(pfx + "indexer.q_norm.weight", lw.idx_q_norm, err)) return false;
    if (!load_f32_vec(pfx + "indexer.k_norm.weight", lw.idx_k_norm, err)) return false;

    size_t raw_b = size_t(tier ? Tier::kIdxRawRingTokens : max_seq) * 128u * sizeof(f16);
    size_t pool_b = size_t((max_seq + 3u) / 4u) * 128u * sizeof(f16);
    lw.idx_k_raw = [device newBufferWithLength:std::max<size_t>(raw_b, 16) options:MTLResourceStorageModeShared];
    lw.idx_k_pool = [device newBufferWithLength:std::max<size_t>(pool_b, 16) options:MTLResourceStorageModeShared];
    if (!lw.idx_k_raw || !lw.idx_k_pool) {
      err = "OOM allocating QSA indexer buffers for " + pfx;
      return false;
    }
    residency_allocs.push_back(lw.idx_k_raw);
    residency_allocs.push_back(lw.idx_k_pool);
    stats.state_kv_bytes += raw_b + pool_b;
    lw.has_indexer = true;
    return true;
  }

  bool load_moe_weights(const std::string& pfx, Q4eLayer& lw, std::string& err) {
    if (!load_f32_vec(pfx + "ffn_gate_inp.weight", lw.ffn_gate_inp, err)) return false;
    if (!load_f32_vec(pfx + "ffn_gate_inp_shexp.weight", lw.ffn_gate_inp_shexp, err)) return false;
    if ((!dynamic_moe && !soft_moe_active) || lw.layer_idx >= n_layers) {
      if (!map_raw(pfx + "ffn_gate_exps.weight", lw.ffn_gate_exps, err)) return false;
      if (!map_raw(pfx + "ffn_up_exps.weight", lw.ffn_up_exps, err)) return false;
      if (!map_raw(pfx + "ffn_down_exps.weight", lw.ffn_down_exps, err)) return false;
    }
    if (!map_raw(pfx + "ffn_gate_shexp.weight", lw.ffn_gate_shexp, err)) return false;
    if (!map_raw(pfx + "ffn_up_shexp.weight", lw.ffn_up_shexp, err)) return false;
    if (!map_raw(pfx + "ffn_down_shexp.weight", lw.ffn_down_shexp, err)) return false;

    const auto* t_gex = gguf.find_tensor(pfx + "ffn_gate_exps.weight");
    const auto* t_uex = gguf.find_tensor(pfx + "ffn_up_exps.weight");
    const auto* t_dex = gguf.find_tensor(pfx + "ffn_down_exps.weight");
    const auto* t_gsh = gguf.find_tensor(pfx + "ffn_gate_shexp.weight");
    const auto* t_ush = gguf.find_tensor(pfx + "ffn_up_shexp.weight");
    const auto* t_dsh = gguf.find_tensor(pfx + "ffn_down_shexp.weight");
    if (!t_gex || !t_uex || !t_dex || !t_gsh || !t_ush || !t_dsh) {
      err = "Missing MoE tensors for " + pfx;
      return false;
    }
    const auto* router = gguf.find_tensor(pfx + "ffn_gate_inp.weight");
    if (!router || router->n_dims != 2 || router->dims[0] != 2048 ||
        router->dims[1] < 8 || router->dims[1] > kMaxExpertsPerLayer ||
        t_gsh->n_dims != 2 || t_ush->n_dims != 2 || t_dsh->n_dims != 2 ||
        t_gsh->dims[0] != 2048 || t_gsh->dims[1] != 512 ||
        t_ush->dims[0] != 2048 || t_ush->dims[1] != 512 ||
        t_dsh->dims[0] != 512 || t_dsh->dims[1] != 2048 ||
        t_gex->n_dims != 3 || t_uex->n_dims != 3 || t_dex->n_dims != 3 ||
        t_gex->dims[2] != router->dims[1] || t_uex->dims[2] != router->dims[1] ||
        t_dex->dims[2] != router->dims[1]) {
      err = "Invalid MoE geometry for " + pfx;
      return false;
    }
    lw.n_experts = static_cast<uint32_t>(router->dims[1]);
    if (lw.layer_idx < n_layers) {
      const auto& layer = layout.layers[lw.layer_idx];
      if (layer.n_experts != lw.n_experts || layer.bucket_id >= layout.buckets.size()) {
        err = "Inconsistent expert layout for " + pfx;
        return false;
      }
      lw.bucket_id = layer.bucket_id;
    }
    if (t_gex->type != t_uex->type) {
      err = "Mismatched ffn_gate_exps/ffn_up_exps quant types for " + pfx + ": " +
            ggml_type_name(t_gex->type) + " vs " + ggml_type_name(t_uex->type);
      return false;
    }
    if (t_gsh->type != t_ush->type) {
      err = "Mismatched ffn_gate_shexp/ffn_up_shexp quant types for " + pfx + ": " +
            ggml_type_name(t_gsh->type) + " vs " + ggml_type_name(t_ush->type);
      return false;
    }
    if (!expert_quant_fmt(t_gex->type, lw.moe_exps_gu_fmt)) {
      err = "Unsupported ffn_gate/up_exps quant type for " + pfx + ": " + ggml_type_name(t_gex->type);
      return false;
    }
    if (!expert_quant_fmt(t_gsh->type, lw.moe_shexp_gu_fmt)) {
      err = "Unsupported ffn_gate/up_shexp quant type for " + pfx + ": " + ggml_type_name(t_gsh->type);
      return false;
    }
    if (!expert_quant_fmt(t_dex->type, lw.moe_exps_down_fmt)) {
      err = "Unsupported ffn_down_exps quant type for " + pfx + ": " + ggml_type_name(t_dex->type);
      return false;
    }
    if (!expert_quant_fmt(t_dsh->type, lw.moe_shexp_down_fmt)) {
      err = "Unsupported ffn_down_shexp quant type for " + pfx + ": " + ggml_type_name(t_dsh->type);
      return false;
    }
    return true;
  }
};

uint32_t recommended_qwen4_max_seq_len(uint64_t memory_budget_bytes) {
  if (const char* env_ctx = std::getenv("MAKO_MAX_SEQ_LEN"); env_ctx && *env_ctx) {
    char* end = nullptr;
    unsigned long long parsed = std::strtoull(env_ctx, &end, 10);
    if (end != env_ctx && *end == '\0' && parsed > 0ULL) {
      return static_cast<uint32_t>(std::clamp<unsigned long long>(parsed, 1024ULL, 262144ULL));
    }
  }
  uint64_t hw_mem = 0u;
  size_t msz = sizeof(hw_mem);
  if (::sysctlbyname("hw.memsize", &hw_mem, &msz, nullptr, 0) != 0) {
    hw_mem = 0u;
  }
  uint64_t eff_mem = hw_mem;
  if (memory_budget_bytes > 0u) {
    eff_mem = (hw_mem > 0u) ? std::min<uint64_t>(hw_mem, memory_budget_bytes) : memory_budget_bytes;
  }
  if (eff_mem >= (24ULL << 30)) return 32768u;
  if (eff_mem >= (16ULL << 30)) return 16384u;
  return 8192u;
}

Qwen4Engine::Qwen4Engine() : impl_(new Impl()) {}
Qwen4Engine::~Qwen4Engine() {
  if (impl_->profile_dirty) impl_->profile.flush_if_needed(impl_->profile_path, true);
  delete impl_;
}

SoftMoeStats Qwen4Engine::soft_moe_stats() const {
  return impl_->stats.soft_moe;
}

ExpertCacheStats Qwen4Engine::expert_cache_stats() const {
  return impl_->dynamic_moe ? impl_->expert_cache.stats() : ExpertCacheStats{};
}

SlimReadiness Qwen4Engine::slim_readiness() const {
  return impl_->profile.evaluate_slim_readiness(impl_->layout);
}

uint64_t Qwen4Engine::model_fingerprint() const { return impl_->layout.model_fingerprint; }
const ExpertModelLayout& Qwen4Engine::expert_layout() const { return impl_->layout; }
const ExpertProfile& Qwen4Engine::expert_profile() const { return impl_->profile; }

uint64_t Qwen4Engine::trim_expert_cache(double keep_fraction) {
  if (!impl_->dynamic_moe || !std::isfinite(keep_fraction)) return 0;
  const auto freed = impl_->expert_cache.trim_under_pressure(std::clamp(keep_fraction, 0.0, 1.0));
  impl_->stats.expert_cache = expert_cache_stats();
  return freed;
}

void Qwen4Engine::flush_expert_profile(bool force) {
  if (!impl_->profiling || !impl_->profile_dirty) return;
  if (impl_->profile.flush_if_needed(impl_->profile_path, force) && force) impl_->profile_dirty = false;
  if (impl_->dynamic_moe) impl_->expert_cache.maybe_mirror_hot_experts_to_nvme(impl_->profile);
  impl_->stats.slim_readiness = slim_readiness();
}

namespace {
bool run_calibration_token_sequences(Qwen4Engine& engine,
                                     const std::vector<std::vector<int32_t>>& seqs,
                                     uint32_t max_seq,
                                     bool& profile_dirty,
                                     const std::atomic<bool>* cancel_flag,
                                     std::string& err) {
  Qwen4GenerateParams params;
  params.max_tokens = 0;
  params.disable_speculative = true;
  params.reuse_prefix_cache = false;
  params.cancel_flag = cancel_flag;
  bool processed = false;
  for (const auto& ids : seqs) {
    if (cancel_flag && cancel_flag->load()) { err = "Calibration cancelled"; return false; }
    for (size_t offset = 0; offset < ids.size();) {
      const size_t count = std::min<size_t>(ids.size() - offset, max_seq - 3u);
      std::vector<int32_t> chunk(ids.begin() + offset, ids.begin() + offset + count);
      Qwen4Stats st;
      if (!engine.generate(chunk, params, {}, st, err)) return false;
      if (st.cancelled) { err = "Calibration cancelled"; return false; }
      if (profile_dirty) { err = "Cannot persist calibration profile"; return false; }
      offset += count;
      processed = true;
    }
  }
  if (!processed) err = "No calibration tokens";
  return processed;
}
}  // namespace

bool Qwen4Engine::ensure_anchor_profile(const std::atomic<bool>* cancel_flag, std::string& err) {
  err.clear();
  if (impl_->layout.is_pruned) return true;
  if (!impl_->b_obs || impl_->max_seq <= 3u) {
    err = "Anchor calibration requires a loaded model with usable context";
    return false;
  }
  const std::string anchor_path =
      resolve_anchor_profile_path(impl_->layout.model_fingerprint, impl_->profile_path);
  if (anchor_path.empty()) {
    err = "Cannot resolve anchor profile path";
    return false;
  }
  {
    auto existing = std::make_unique<ExpertProfile>();
    if (existing->load_from_file(anchor_path, impl_->layout.model_fingerprint) &&
        existing->observed_tokens() >= 256u) {
      return true;
    }
  }
  if (cancel_flag && cancel_flag->load()) {
    err = "Anchor calibration cancelled";
    return false;
  }

  // Compact holdout-disjoint multi-domain ChatML Q&A anchor covering exact decimal arithmetic,
  // formal logic, systems code/JSON/SQL, clinical physiology, governance, and clean turn termination.
  std::vector<std::vector<int32_t>> seqs;
  ChatFormatOptions cf_direct;
  cf_direct.arch = "qwen4exp";
  cf_direct.enable_thinking = false;
  cf_direct.reasoning_effort = "off";
  cf_direct.add_generation_prompt = false;

  const std::vector<std::pair<std::string, std::string>> direct_pairs = {
      {"计算以下两题并保留两位小数：1）若毛利 148.5 万元对应毛利率 16.5%，求总营收；2）若患病率 4%，检测灵敏度 90%、特异度 95%，阳性预测值（PPV）是多少？",
       "1）总营收 = 毛利 ÷ 毛利率 = 148.5 ÷ 0.165 = 900.00 万元。\n"
       "2）根据贝叶斯公式：真阳性 = 0.04 × 0.90 = 0.036，假阳性 = 0.96 × 0.05 = 0.048，"
       "PPV = 0.036 ÷ (0.036 + 0.048) = 0.036 ÷ 0.084 ≈ 0.4286，即 42.86%。"},
      {"有四个串并联研发任务：A(3天) 完成后才可并行开始 B(4天) 和 C(6天)，两者均完成后才能做 D(2天)。请给出最短总工期、关键路径与 B 的总浮动时间。",
       "1）最短总工期：A(3) + max(B=4, C=6) + D(2) = 3 + 6 + 2 = 11 天。\n"
       "2）关键路径：A -> C -> D。\n"
       "3）任务 B 的总浮动时间（Float）= 6 - 4 = 2 天，延误不超过 2 天不影响总工期。"},
      {"写出 Python 有序数组二分查找下界函数，并用一条 SQL 窗口函数查询每个部门薪资排名前 2 的员工，最后给出简短 JSON 示例。",
       "```python\ndef lower_bound(nums: list[int], target: int) -> int:\n"
       "    lo, hi = 0, len(nums)\n"
       "    while lo < hi:\n"
       "        mid = lo + (hi - lo) // 2\n"
       "        if nums[mid] < target:\n"
       "            lo = mid + 1\n"
       "        else:\n"
       "            hi = mid\n"
       "    return lo\n```\n"
       "```sql\nSELECT dept, emp_id, salary FROM (\n"
       "  SELECT dept, emp_id, salary,\n"
       "         DENSE_RANK() OVER (PARTITION BY dept ORDER BY salary DESC) AS rk\n"
       "  FROM employees\n"
       ") t WHERE rk <= 2;\n```\n"
       "```json\n{\"status\": \"ok\", \"items\": [{\"dept\": \"infra\", \"rk\": 1}]}\n```"},
      {"简述代谢性酸中毒的 Winters 代偿公式、肾小球滤过率（GFR）的 Starling 滤过压决定因素，以及 β-内酰胺类抗生素的杀菌机制。",
       "1）Winters 公式：预期 PaCO2 = 1.5 × [HCO3-] + 8 ± 2 mmHg，用于判断是否合并呼吸性酸碱失衡。\n"
       "2）有效滤过压 = 肾小球毛细血管血压 - (血浆胶体渗透压 + 肾小囊内压)，决定单位时间 GFR。\n"
       "3）β-内酰胺类与细菌青霉素结合蛋白（PBP）共价结合，抑制肽聚糖交联，引起细胞壁缺损与渗透性裂解。"},
      {"在 B2B 云服务合同与财务核对中，简述 SLA 违约赔偿上限与除外情形，以及权责发生制收入与经营性现金流产生差异的常见原因。",
       "1）SLA 赔偿通常以过去 12 个月已付服务费为上限，但故意违约、知识产权侵权与保密义务违反常设为除外（Carve-out）。\n"
       "2）利润表权责发生制收入与现金流差异主要来自应收账款增减、预收款/合同负债递延、折旧摊销与存货变动。"},
  };
  for (const auto& [q, a] : direct_pairs) {
    auto f = impl_->tok.encode_chat_messages(
        {ChatTurn{.role = "user", .content = q}, ChatTurn{.role = "assistant", .content = a}}, cf_direct);
    if (!f.token_ids.empty()) seqs.push_back(std::move(f.token_ids));
  }

  ChatFormatOptions cf_think;
  cf_think.arch = "qwen4exp";
  cf_think.enable_thinking = true;
  cf_think.reasoning_effort = "low";
  cf_think.add_generation_prompt = false;
  auto f_think = impl_->tok.encode_chat_messages(
      {ChatTurn{.role = "user",
                .content = "Explain in 2 concise points why unit normalization helps compare metrics across different scales, and compute (125.4 - 98.2) / 98.2 in percent."},
       ChatTurn{.role = "assistant",
                .content = "1. Normalization removes unit and magnitude bias so features contribute on a comparable dimensionless scale.\n"
                "2. Relative change = (125.4 - 98.2) / 98.2 = 27.2 / 98.2 ≈ 27.70%.",
                .reasoning_content = "Compute numerator: 125.4 - 98.2 = 27.2. Divide 27.2 by 98.2 to get 0.276985..., which rounds to 27.70%."}},
      cf_think);
  if (!f_think.token_ids.empty()) seqs.push_back(std::move(f_think.token_ids));

  auto saved_profile = std::make_unique<ExpertProfile>(impl_->profile);
  const std::string saved_path = impl_->profile_path;
  const bool saved_profiling = impl_->profiling;
  const bool saved_dirty = impl_->profile_dirty;
  const SlimReadiness saved_slim = impl_->stats.slim_readiness;
  struct RestoreGuard {
    Impl* impl;
    std::unique_ptr<ExpertProfile> profile;
    std::string path;
    bool profiling;
    bool dirty;
    SlimReadiness slim;
    Qwen4Engine* owner;
    ~RestoreGuard() {
      impl->profile = *profile;
      impl->profile_path = std::move(path);
      impl->profiling = profiling;
      impl->profile_dirty = dirty;
      impl->stats.slim_readiness = slim;
      owner->reset_state();
    }
  } guard{impl_, std::move(saved_profile), saved_path, saved_profiling, saved_dirty, saved_slim, this};

  uint32_t widths[kMaxExpertLayers] = {};
  for (uint32_t l = 0; l < impl_->n_layers && l < impl_->layout.layers.size(); ++l) {
    widths[l] = impl_->layout.layers[l].n_experts;
  }
  impl_->profile.reset(impl_->layout.model_fingerprint, impl_->n_layers, widths);
  impl_->profile_path = anchor_path;
  impl_->profiling = true;
  impl_->profile_dirty = false;

  if (!run_calibration_token_sequences(*this, seqs, impl_->max_seq, impl_->profile_dirty, cancel_flag, err)) {
    return false;
  }
  if (!impl_->profile.save_to_file(anchor_path)) {
    err = "Cannot save anchor profile";
    return false;
  }
  return true;
}

bool Qwen4Engine::calibrate_texts(const std::vector<std::string>& texts,
                                  const std::atomic<bool>* cancel_flag, std::string& err) {
  if (!impl_->profiling || !impl_->b_obs || impl_->max_seq <= 3u) {
    err = "Calibration requires a loaded model with profiling enabled and a usable context";
    return false;
  }
  std::vector<std::vector<int32_t>> seqs;
  seqs.reserve(texts.size());
  for (const auto& text : texts) {
    auto ids = impl_->tok.encode(text, false, true);
    if (!ids.empty()) seqs.push_back(std::move(ids));
  }
  if (!run_calibration_token_sequences(*this, seqs, impl_->max_seq, impl_->profile_dirty, cancel_flag, err)) {
    return false;
  }
  if (!impl_->layout.is_pruned && !(cancel_flag && cancel_flag->load())) {
    std::string anc_err;
    if (!ensure_anchor_profile(cancel_flag, anc_err)) {
      std::fprintf(stderr, "[Qwen4] General-capability anchor profile skipped: %s\n", anc_err.c_str());
    }
  }
  return true;
}

bool Qwen4Engine::load(const std::string& model_or_path, const Qwen4LoadOptions& opts, std::string& err) {
  @autoreleasepool {
    auto t0 = std::chrono::steady_clock::now();
    // Tear down PLE workers and GPU mappings before replacing the backing GGUF.
    if (impl_->gguf.mapped_base()) {
      flush_expert_profile(true);
      auto fresh = std::make_unique<Impl>();
      delete impl_;
      impl_ = fresh.release();
    }

    std::vector<std::string> blobs;
    if (!resolve_ollama_model_blobs(model_or_path, blobs, err)) return false;
    std::vector<std::string> shards;
    std::string shard_err;
    if (blobs.empty() || !resolve_gguf_split_shards(blobs[0], shards, shard_err)) {
      err = blobs.empty() ? "Missing primary GGUF" : shard_err;
      return false;
    }
    if (!impl_->gguf.open(blobs[0], err)) return false;
    if (opts.stage_cb) opts.stage_cb("gguf_meta", 0u, 0u);

    const auto& g = impl_->gguf;
    if (g.get_string("general.architecture") != "qwen4exp") {
      err = "Not a qwen4exp model: " + g.get_string("general.architecture");
      return false;
    }
    if (!impl_->tok.load_from_gguf(g, err)) return false;

    uint32_t total_blocks = static_cast<uint32_t>(g.get_u64("qwen4exp.block_count", 41));
    uint32_t nextn = static_cast<uint32_t>(g.get_u64("qwen4exp.nextn_predict_layers", 1));
    impl_->n_layers = (total_blocks > nextn) ? (total_blocks - nextn) : total_blocks;
    uint32_t model_ctx = static_cast<uint32_t>(
        std::min<uint64_t>(g.get_u64("qwen4exp.context_length", 65536u), 262144u));
    if (model_ctx < 1024u) model_ctx = 65536u;
    const uint32_t requested_ctx = (opts.max_seq_len > 0u)
                                       ? opts.max_seq_len
                                       : recommended_qwen4_max_seq_len(opts.memory_budget_bytes);
    impl_->kv_config = opts.kv_config;
    impl_->max_seq = std::clamp(requested_ctx, 16u, model_ctx);
    impl_->eps = static_cast<float>(g.get_f64("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6));
    impl_->freq_base = static_cast<float>(g.get_f64("qwen4exp.rope.freq_base", 1e7));

    if (auto sec_it = g.metadata().find("qwen4exp.rope.dimension_sections");
        sec_it != g.metadata().end()) {
      const auto& v = sec_it->second;
      const size_t elem_sz =
          (v.array_elem_type == 4u || v.array_elem_type == 5u) ? 4u :
          ((v.array_elem_type == 10u || v.array_elem_type == 11u) ? 8u : 0u);
      bool ok = (v.kind == GgufValue::ARRAY_SUMMARY && elem_sz > 0u && v.array_len >= 3u &&
                 v.array_data_offset <= g.file_size() &&
                 v.array_len <= (g.file_size() - v.array_data_offset) / elem_sz);
      if (ok) {
        auto read_sec = [&](uint64_t idx) -> int64_t {
          const uint8_t* p = g.mapped_base() + v.array_data_offset + idx * elem_sz;
          if (v.array_elem_type == 4u) { uint32_t x = 0; std::memcpy(&x, p, 4); return int64_t(x); }
          if (v.array_elem_type == 5u) { int32_t x = 0; std::memcpy(&x, p, 4); return int64_t(x); }
          if (v.array_elem_type == 10u) { uint64_t x = 0; std::memcpy(&x, p, 8); return int64_t(x); }
          int64_t x = 0; std::memcpy(&x, p, 8); return x;
        };
        ok = (read_sec(0) == 11 && read_sec(1) == 11 && read_sec(2) == 10);
        for (uint64_t i = 3; ok && i < v.array_len; ++i) {
          if (read_sec(i) != 0) ok = false;
        }
      }
      if (!ok) {
        err = "Unsupported qwen4exp.rope.dimension_sections (expected [11, 11, 10, 0])";
        return false;
      }
    }

    auto& layout = impl_->layout;
    if (!inspect_qwen4_expert_layout(g, layout, err)) return false;
    if (!impl_->n_layers || impl_->n_layers > kMaxTrunkExpertLayers ||
        layout.n_trunk_layers != impl_->n_layers || layout.layers.size() < impl_->n_layers ||
        layout.hidden_dim != 2048u || layout.moe_inter_dim != 512u || layout.n_expert_used != 8u) {
      err = "Invalid Qwen4 trunk layout";
      return false;
    }
    impl_->stats.memory_mode = expert_memory_mode_name(opts.memory_mode);
    impl_->stats.memory_budget_bytes = opts.memory_budget_bytes;
    impl_->stats.model_fingerprint = layout.model_fingerprint;
    impl_->stats.external_volume = layout.is_external_volume;
    impl_->stats.non_dynamic_warm_ranges = layout.non_dynamic_warm_ranges;
    uint32_t widths[kMaxTrunkExpertLayers] = {};
    for (uint32_t i = 0; i < impl_->n_layers; ++i) widths[i] = layout.layers[i].n_experts;
    impl_->profile.reset(layout.model_fingerprint, impl_->n_layers, widths);
    impl_->profiling = opts.enable_expert_profile;
    if (impl_->profiling) {
      impl_->profile_path = opts.profile_path.empty() ? resolve_expert_profile_path(layout.model_fingerprint)
                                                      : opts.profile_path;
      if (!impl_->profile.load_from_file(impl_->profile_path, layout.model_fingerprint) ||
          impl_->profile.n_layers() != impl_->n_layers) {
        impl_->profile.reset(layout.model_fingerprint, impl_->n_layers, widths);
      }
    }
    if (layout.has_external_ple && !impl_->external_ple.open(layout.external_ple_path, err)) return false;
    bool external = layout.has_external_ple;
    if (!external && !g.find_tensor("per_layer_token_embd.weight")) {
      const auto shard_count = shards.size();
      shards.insert(shards.end(), blobs.begin() + 1, blobs.end());
      for (size_t i = 1; i < shards.size(); ++i) {
        if (!impl_->external_ple.open(shards[i], shard_err)) {
          if (i < shard_count) { err = shard_err; return false; }
          continue; // Auxiliary Ollama blobs can contain non-GGUF data.
        }
        if (impl_->external_ple.find_tensor("per_layer_token_embd.weight")) {
          external = true;
          break;
        }
        impl_->external_ple.close();
      }
    }
    const auto& ple_file = external ? impl_->external_ple : g;
    const auto* pt = ple_file.find_tensor("per_layer_token_embd.weight");
    if (!pt && (g.metadata().contains("qwen4exp.ple.layer_multipliers") ||
                g.metadata().contains("qwen4exp.ple.head_offsets") || g.find_tensor("blk.1.ple_key.weight"))) {
      err = "Missing required per_layer_token_embd.weight in GGUF shards";
      return false;
    }
    if (layout.has_external_ple && (!pt || pt->file_offset != layout.external_ple_offset ||
        pt->n_bytes != layout.external_ple_bytes || pt->file_offset > ple_file.file_size() ||
        pt->n_bytes > ple_file.file_size() - pt->file_offset)) {
      err = "External PLE tensor does not match the slim model";
      return false;
    }

    // Setup lazy CPU mmap PLE table (13.11 GiB — ZERO GPU memory!)
    if (pt) {
      if (pt->n_dims != 2 || pt->dims[0] != 128u || !pt->dims[1] ||
          !pt->n_bytes || pt->file_offset > ple_file.file_size() ||
          pt->n_bytes > ple_file.file_size() - pt->file_offset || !ple_file.tensor_data(*pt)) {
        err = "Invalid PLE table dimensions";
        return false;
      }
      size_t bs = ggml_type_block_size(pt->type);
      size_t bsz = ggml_type_byte_size(pt->type);
      if ((pt->type != GgmlType::Q5_0 && pt->type != GgmlType::Q8_0 && pt->type != GgmlType::Q4_0 &&
           pt->type != GgmlType::F16 && pt->type != GgmlType::BF16 && pt->type != GgmlType::F32) ||
          bs == 0 || bsz == 0 || (128u % bs) != 0) {
        err = std::string("Unsupported per_layer_token_embd.weight type: ") + ggml_type_name(pt->type);
        return false;
      }
      impl_->ple_table_ptr = ple_file.tensor_data(*pt);
      impl_->ple_table_type = pt->type;
      impl_->ple_table_row_bytes = (128u / bs) * bsz;
      impl_->ple_table_rows = pt->dims[1];
      impl_->stats.cpu_ple_mmap_bytes = pt->n_bytes;
      impl_->stats.cpu_ple_file_offset = pt->file_offset;
      // Disable XNU speculative cluster read-ahead (128 KiB - 1 MiB) on random 88-byte N-gram PLE lookups
      // so external USB misses only fault single 16 KiB pages and never pollute the GPU weight UBC cache.
      if (impl_->ple_table_ptr && pt->n_bytes > 0) {
        const uint64_t page_sz = static_cast<uint64_t>(getpagesize());
        const uint64_t aligned_off = (pt->file_offset / page_sz) * page_sz;
        const uint64_t delta = pt->file_offset - aligned_off;
        const uint64_t map_len = ((delta + pt->n_bytes + page_sz - 1u) / page_sz) * page_sz;
        const uint64_t mapped_end = ((ple_file.file_size() + page_sz - 1u) / page_sz) * page_sz;
        if (aligned_off + map_len <= mapped_end) {
          ::madvise(const_cast<uint8_t*>(ple_file.mapped_base() + aligned_off),
                    static_cast<size_t>(map_len), MADV_RANDOM);
        }
      }
      impl_->ple_eos_id = static_cast<uint32_t>(g.get_u64("qwen4exp.ple.eos_token_id", 248044));
      g.get_u64_array("qwen4exp.ple.layer_multipliers", impl_->ple_mult);
      g.get_u64_array("qwen4exp.ple.head_offsets", impl_->ple_offsets);
      g.get_u64_array("qwen4exp.ple.head_vocab_sizes", impl_->ple_vocabs);
      if (impl_->ple_mult.size() < 3 || impl_->ple_offsets.size() < 16 || impl_->ple_vocabs.size() < 16) {
        err = "Incomplete Qwen4 PLE lookup metadata";
        return false;
      }
      for (size_t head = 0; head < 16; ++head) {
        const auto off = impl_->ple_offsets[head], count = impl_->ple_vocabs[head];
        if (!count || off >= pt->dims[1] || count > pt->dims[1] - off) {
          err = "Invalid Qwen4 PLE head range";
          return false;
        }
      }
      impl_->ple_accel.init(ple_file.path(), impl_->ple_table_ptr, impl_->ple_table_type,
                            impl_->ple_table_row_bytes, impl_->ple_table_rows,
                            pt->file_offset, pt->n_bytes, impl_->ple_eos_id,
                            impl_->ple_mult, impl_->ple_offsets, impl_->ple_vocabs);
    }

    if (!impl_->init_metal(opts, err)) return false;

    // Validate global weights metadata up front; bind & repack after sequential UBC pre-warm
    // so cold external-drive tensors are read sequentially at full bus bandwidth before NoCopy/repack.
    const auto* emb_t = g.find_tensor("token_embd.weight");
    if (!emb_t) { err = "Missing token_embd.weight"; return false; }
    if (emb_t->n_dims != 2 || emb_t->dims[0] != 2048 || !emb_t->dims[1] ||
        emb_t->dims[1] > UINT32_MAX || !expert_row_bytes(emb_t->type, 2048) ||
        !expert_quant_fmt(emb_t->type, impl_->tok_embd_fmt)) {
      err = std::string("Unsupported token_embd.weight type: ") + ggml_type_name(emb_t->type);
      return false;
    }
    impl_->tok_embd_type = emb_t->type;
    impl_->vocab_size = static_cast<uint32_t>(emb_t->dims[1]);
    const auto* lm_t = g.find_tensor("output.weight");
    if (!lm_t) { err = "Missing output.weight"; return false; }
    impl_->lm_head_host_ptr = g.tensor_data(*lm_t);
    impl_->lm_head_ggml_type = lm_t->type;

    // Configure DFlash2 block-diffusion drafter BEFORE allocating layer state rings.
    // On default temp==0 workloads with blk.40 MTP available, defer DFlash2 loading until
    // the first sampling (temperature > 0) request to save ~860-924 MiB of Unified Memory.
    impl_->dflash_active = false;
    impl_->dflash.reset();
    impl_->dflash_n_taps = 0u;
    impl_->dflash_tap_idx.assign(impl_->n_layers, -1);
    impl_->lazy_dflash_path.clear();
    impl_->lazy_dflash_mask_override = -1;
    impl_->lazy_dflash_tried = false;
    impl_->enable_ngram = opts.enable_ngram;
    impl_->dflash_max_draft = std::clamp<uint32_t>(opts.dflash_max_draft, 1u, 7u);

    auto sibling_path = [](const std::string& base_path, const std::string& filename) -> std::string {
      if (base_path.empty()) return "";
      size_t slash = base_path.find_last_of('/');
      if (slash == std::string::npos) return filename;
      return base_path.substr(0, slash + 1) + filename;
    };

    const bool will_load_mtp = opts.enable_mtp && nextn >= 1u && total_blocks > impl_->n_layers;
    if (impl_->kv_config.mode == FlashKvMode::FULL)
      impl_->max_seq = std::min(impl_->max_seq, 65536u);
    const char* force_df_env = std::getenv("MAKO_DFLASH_ALWAYS")
                                   ? std::getenv("MAKO_DFLASH_ALWAYS")
                                   : std::getenv("MODELDOCK_DFLASH_ALWAYS");
    const bool force_dflash_opt = (force_df_env != nullptr && std::strcmp(force_df_env, "1") == 0);

    if (opts.enable_dflash) {
      std::string df_path = opts.dflash_path.empty() ? find_default_dflash2_gguf() : opts.dflash_path;
      if (!df_path.empty()) {
        DFlash2LoadOptions df_opts;
        df_opts.max_seq_len = impl_->max_seq;
        df_opts.shader_path = opts.dflash_shader_path.empty()
                                  ? sibling_path(opts.shader_path, "md_dflash2_kernels.metal")
                                  : opts.dflash_shader_path;
        df_opts.cache_path = opts.dflash_cache_path.empty()
                                 ? sibling_path(opts.cache_path, "md_dflash2_kernels.binarchive")
                                 : opts.dflash_cache_path;

        int32_t mask_override = -1;
        auto mask_ids = impl_->tok.encode("<|MASK|>", false, true);
        if (mask_ids.size() == 1u && impl_->tok.is_special(mask_ids[0])) {
          mask_override = mask_ids[0];
        }

        const bool eager_dflash = !opts.dflash_path.empty() || !will_load_mtp || force_dflash_opt;
        if (eager_dflash) {
          if (!impl_->tok_embd.buf && !impl_->map_raw("token_embd.weight", impl_->tok_embd, err)) return false;
          auto drafter = std::make_unique<DFlash2Drafter>();
          std::string df_err;
          if (drafter->load(df_path, df_opts, impl_->device, impl_->queue,
                            impl_->tok_embd.buf, impl_->tok_embd.off,
                            g.tensor_data(*lm_t), lm_t->type, impl_->vocab_size,
                            mask_override, df_err, impl_->tok_embd_type)) {
            const auto& cfg = drafter->config();
            uint32_t max_blk_draft = (cfg.block_size > 1u) ? (cfg.block_size - 1u) : 1u;
            impl_->dflash_max_draft = std::min<uint32_t>(impl_->dflash_max_draft, max_blk_draft);
            impl_->dflash_n_taps = static_cast<uint32_t>(cfg.target_layers.size());
            for (uint32_t ti = 0; ti < impl_->dflash_n_taps; ++ti) {
              if (cfg.target_layers[ti] < impl_->n_layers) {
                impl_->dflash_tap_idx[cfg.target_layers[ti]] = static_cast<int32_t>(ti);
              }
            }
            impl_->dflash = std::move(drafter);
            impl_->dflash_active = true;
            impl_->dflash_tap_hc_mixed = cfg.tap_hc_mixed;
            impl_->stats.dflash_enabled = true;
            impl_->stats.state_kv_bytes += impl_->dflash->gpu_bytes();
          } else {
            if (!opts.dflash_path.empty()) {
              err = "Failed loading DFlash2 drafter (" + df_path + "): " + df_err;
              return false;
            }
            std::fprintf(stderr, "[Qwen4] DFlash2 auto-attach skipped (%s): %s; falling back to MTP.\n",
                         df_path.c_str(), df_err.c_str());
          }
        } else {
          struct stat df_st {};
          if (::stat(df_path.c_str(), &df_st) == 0 && S_ISREG(df_st.st_mode)) {
            impl_->lazy_dflash_path = std::move(df_path);
            impl_->lazy_dflash_opts = std::move(df_opts);
            impl_->lazy_dflash_mask_override = mask_override;
          }
        }
      }
    }

    impl_->num_state_slots = impl_->dflash_active
                                 ? std::min<uint32_t>(kMaxStateSlots, std::max<uint32_t>(2u, impl_->dflash_max_draft + 2u))
                                 : (will_load_mtp ? 2u : 1u);

    // First use the original FULL budget, including eager DFlash2 state. If
    // tiering is selected, return the saved KV reservation to the expert pool.
    const uint64_t fixed_runtime = impl_->stats.state_kv_bytes + (320ull << 20)
        + 30ull * impl_->num_state_slots * (3u * 8192u + 32u * 128u * 128u) * 4u;
    auto budget_layout = layout;
    if (!will_load_mtp) budget_layout.mtp_expert_bytes = 0;
    const bool soft = opts.memory_mode == ExpertMemoryMode::SOFT_MOE;
    auto expert_budget = [&](uint64_t bytes_per_layer) -> uint64_t {
      if (soft) {
        impl_->dynamic_moe = false;
        const uint64_t fixed = budget_layout.dense_gpu_bytes + budget_layout.mtp_expert_bytes +
            fixed_runtime + (10ull + will_load_mtp) * bytes_per_layer;
        return opts.memory_budget_bytes ? opts.memory_budget_bytes - std::min(opts.memory_budget_bytes, fixed)
                                        : layout.routed_expert_bytes * 3u / 4u;
      }
      return compute_autopilot_expert_budget(budget_layout,
          fixed_runtime + (10ull + will_load_mtp) * bytes_per_layer,
          opts.memory_mode, opts.memory_budget_bytes, impl_->dynamic_moe);
    };
    impl_->phys_seq = std::min(impl_->max_seq, 65536u);
    uint64_t pool = expert_budget(2368ull * impl_->phys_seq);
    using Tier = QsaTieredKvManager;
    if (Tier::should_activate(impl_->kv_config, impl_->max_seq, impl_->dynamic_moe || (!soft && opts.force_dynamic_moe),
                              opts.memory_budget_bytes)) {
      if (impl_->n_layers != 40u) { err = "Flash-KV requires 40 Qwen4 trunk layers"; return false; }
      impl_->tier = std::make_unique<Tier>();
      if (!impl_->tier->init(impl_->kv_config, 10u + will_load_mtp, impl_->max_seq,
                             layout.model_fingerprint, (__bridge void*)impl_->device, err)) return false;
      impl_->phys_seq = Tier::kPhysTokens;
      impl_->raw_mask = Tier::kIdxRawRingMask;
      impl_->pso_tier = impl_->make_pso(@"q4e_idx_topk_select_tiered", err);
      impl_->pso_tier_mb = impl_->make_pso(@"q4e_idx_topk_select_tiered_mb", err);
      if (!impl_->pso_tier || !impl_->pso_tier_mb) return false;
      for (uint32_t i = 0; i < impl_->tier->n_attn_layers(); ++i)
        impl_->residency_allocs.push_back((__bridge id<MTLBuffer>)impl_->tier->block_to_phys_buf(i));
      if (impl_->kv_config.persist_prefix_disk) {
        impl_->disk = std::make_unique<PersistentHybridPrefixStore>();
        if (!impl_->disk->init(resolve_flash_kv_cache_dir(impl_->kv_config.cache_dir),
                               impl_->kv_config.disk_cap_bytes, impl_->kv_config.quant, err)) return false;
      }
      pool = expert_budget(2048ull * impl_->phys_seq + impl_->index_bytes());
    } else {
      impl_->max_seq = impl_->phys_seq;
    }
    if (!soft && opts.force_dynamic_moe) {
      impl_->dynamic_moe = true;
      if (!opts.memory_budget_bytes) pool = std::min<uint64_t>(pool, 1ull << 30);
    }

    const uint32_t total_bind_layers = impl_->n_layers + (will_load_mtp ? 1u : 0u);

    // Sequentially pre-populate cold XNU UBC pages for the active GPU weight ranges BEFORE
    // dispatch_apply repacking and newBufferWithBytesNoCopy:, avoiding random USB page faults.
    if (opts.prewarm_cold_weights) {
      if (opts.stage_cb) opts.stage_cb("prewarm", 0u, total_bind_layers);
      const std::string mtp_pfx = "blk." + std::to_string(impl_->n_layers) + ".";
      std::vector<std::pair<uint64_t, uint64_t>> warm_ranges;
      warm_ranges.reserve(g.tensors().size());
      for (const auto& t : g.tensors()) {
        if (t.n_bytes == 0 || t.name == "per_layer_token_embd.weight") continue;
        const bool is_mtp_tensor = t.name.starts_with(mtp_pfx);
        if (!will_load_mtp && is_mtp_tensor) continue;
        if ((soft || impl_->dynamic_moe) && !is_mtp_tensor &&
            (t.name.ends_with(".ffn_gate_exps.weight") ||
             t.name.ends_with(".ffn_up_exps.weight") ||
             t.name.ends_with(".ffn_down_exps.weight"))) {
          continue;
        }
        warm_ranges.emplace_back(t.file_offset, t.n_bytes);
      }
      UbcPrewarmStats pw{};
      const bool is_ext = layout.is_external_volume;
      if (!prewarm_file_ranges_to_ubc(
              blobs[0], g.mapped_base(), g.file_size(), warm_ranges, opts.prewarm_threads,
              opts.cancel_flag,
              [&](uint64_t done, uint64_t total, uint64_t bps) {
                if (opts.progress_cb) opts.progress_cb(done, total, bps, is_ext);
              },
              pw)) {
        err = "model load cancelled";
        return false;
      }
      impl_->stats.prewarm_ms = pw.elapsed_ms;
      impl_->stats.prewarm_target_bytes = pw.target_bytes;
      impl_->stats.prewarm_read_bytes = pw.read_bytes;
      impl_->stats.prewarm_read_bps = pw.read_bps;
    }

    if (opts.cancel_flag && opts.cancel_flag->load(std::memory_order_acquire)) {
      err = "model load cancelled";
      return false;
    }

    // Bind & repack global weights now that target GPU ranges are resident in UBC.
    if (opts.stage_cb) opts.stage_cb("metal_bind", 0u, total_bind_layers);
    if (!impl_->tok_embd.buf && !impl_->map_raw("token_embd.weight", impl_->tok_embd, err)) return false;
    if (!impl_->load_f32_vec("output_hc_norm.weight", impl_->out_hc_norm, err)) return false;
    if (!impl_->load_mat("output_hc_down.weight", opts.repack_q4k_dense, impl_->out_hc_down, err)) return false;
    if (!impl_->load_mat("output_hc_up.weight", opts.repack_q4k_dense, impl_->out_hc_up, err)) return false;
    if (!impl_->load_mat("output.weight", false, impl_->lm_head, err)) return false;

    if (soft) {
      auto& manager = impl_->soft_moe;
      if (!manager.init((__bridge void*)impl_->device, blobs[0], layout, pool, opts.soft_moe_policy,
                        impl_->profiling ? &impl_->profile : nullptr, err, opts.soft_moe_seed,
                        opts.stage_cb, opts.cancel_flag)) return false;
      auto retain = [&](void* ptr) {
        if (!ptr) { err = "Missing SoftMoE pool buffer"; return false; }
        impl_->residency_allocs.push_back((__bridge id<MTLBuffer>)ptr);
        return true;
      };
      if (!retain(manager.entry_table_buf()) || !retain(manager.cold_q2_gate_buf()) ||
          !retain(manager.cold_q2_up_buf()) || !retain(manager.cold_q2_down_buf())) return false;
      for (const auto& bucket : layout.buckets) {
        const uint32_t bid = bucket.bucket_id;
        if (!retain(manager.native_bucket_gate_buf(bid)) || !retain(manager.native_bucket_up_buf(bid)) ||
            !retain(manager.native_bucket_down_buf(bid))) return false;
      }
      impl_->soft_moe_active = true;
      impl_->stats.soft_moe = manager.stats();
      if (opts.stage_cb) opts.stage_cb("metal_bind", 0u, total_bind_layers);
    }
    if (impl_->dynamic_moe &&
        !impl_->expert_cache.init((__bridge void*)impl_->device, blobs[0], layout, pool,
                                  impl_->profiling ? &impl_->profile : nullptr, err)) return false;
    if (impl_->dynamic_moe && impl_->profiling &&
        (impl_->profile.observed_tokens() >= 2048u ||
         (std::getenv("MAKO_L2_PREFILL") && std::strcmp(std::getenv("MAKO_L2_PREFILL"), "1") == 0))) {
      impl_->expert_cache.maybe_mirror_hot_experts_to_nvme(impl_->profile);
    }

    // Load all 40 trunk layers
    impl_->layers.clear();
    impl_->layers.resize(impl_->n_layers);
    for (uint32_t il = 0; il < impl_->n_layers; ++il) {
      if (opts.cancel_flag && opts.cancel_flag->load(std::memory_order_acquire)) {
        err = "model load cancelled";
        return false;
      }
      std::string pfx = "blk." + std::to_string(il) + ".";
      auto& lw = impl_->layers[il];
      lw.layer_idx = il;
      lw.is_recr = ((il + 1u) % 4u != 0u);
      lw.has_ple = (il == 1u && impl_->ple_table_ptr != nullptr);

      if (!impl_->load_f32_vec(pfx + "hc_attn_norm.weight", lw.hc_attn_norm, err)) return false;
      if (!impl_->load_mat(pfx + "hc_attn_down_inject.weight", opts.repack_q4k_dense, lw.hc_attn_down_inject, err)) return false;
      if (!impl_->load_mat(pfx + "hc_attn_up.weight", opts.repack_q4k_dense, lw.hc_attn_up, err)) return false;
      if (!impl_->load_f32_vec(pfx + "hc_ffn_norm.weight", lw.hc_ffn_norm, err)) return false;
      if (!impl_->load_mat(pfx + "hc_ffn_down_inject.weight", opts.repack_q4k_dense, lw.hc_ffn_down_inject, err)) return false;
      if (!impl_->load_mat(pfx + "hc_ffn_up.weight", opts.repack_q4k_dense, lw.hc_ffn_up, err)) return false;

      if (lw.has_ple) {
        if (!impl_->load_mat(pfx + "ple_key.weight", opts.repack_q4k_dense, lw.ple_key, err)) return false;
        if (!impl_->load_mat(pfx + "ple_value.weight", opts.repack_q4k_dense, lw.ple_value, err)) return false;
        if (!impl_->load_f32_vec(pfx + "ple_norm_key.weight", lw.ple_norm_key, err)) return false;
        if (!impl_->load_f32_vec(pfx + "ple_norm_query.weight", lw.ple_norm_query, err)) return false;
        if (!impl_->load_f32_vec(pfx + "ple_norm_conv.weight", lw.ple_norm_conv, err)) return false;
        if (!impl_->load_f32_vec(pfx + "ple_conv1d.weight", lw.ple_conv1d, err)) return false;
        for (uint32_t b = 0; b < impl_->num_state_slots; ++b) {
          lw.ple_conv_hist[b] = [impl_->device newBufferWithLength:9u * 8192u * sizeof(float) options:MTLResourceStorageModeShared];
          impl_->stats.state_kv_bytes += lw.ple_conv_hist[b].length;
        }
      }

      if (lw.is_recr) {
        if (!impl_->load_mat(pfx + "attn_qkv_gate.weight", opts.repack_q4k_dense, lw.attn_qkv_gate, err)) return false;
        if (!impl_->load_mat(pfx + "ssm_beta_alpha.weight", opts.repack_q4k_dense, lw.ssm_beta_alpha, err)) return false;
        if (!impl_->load_mat(pfx + "ssm_out.weight", opts.repack_q4k_dense, lw.ssm_out, err)) return false;
        if (!impl_->load_f32_vec(pfx + "ssm_conv1d.weight", lw.ssm_conv1d, err)) return false;
        if (!impl_->load_f32_vec(pfx + "ssm_dt.bias", lw.ssm_dt_bias, err)) return false;
        if (!impl_->load_f32_vec(pfx + "ssm_a", lw.ssm_a, err)) return false;
        if (!impl_->load_f32_vec(pfx + "ssm_norm.weight", lw.ssm_norm, err)) return false;

        for (uint32_t b = 0; b < impl_->num_state_slots; ++b) {
          lw.gdn_conv_hist[b] = [impl_->device newBufferWithLength:3u * 8192u * sizeof(float) options:MTLResourceStorageModeShared];
          lw.gdn_state[b] = [impl_->device newBufferWithLength:32u * 128u * 128u * sizeof(float) options:MTLResourceStorageModeShared];
          impl_->stats.state_kv_bytes += lw.gdn_conv_hist[b].length + lw.gdn_state[b].length;
        }
      } else {
        if (!impl_->load_mat(pfx + "attn_q.weight", opts.repack_q4k_dense, lw.attn_q, err)) return false;
        if (!impl_->load_mat(pfx + "attn_k.weight", opts.repack_q4k_dense, lw.attn_k, err)) return false;
        if (!impl_->load_mat(pfx + "attn_v.weight", opts.repack_q4k_dense, lw.attn_v, err)) return false;
        if (!impl_->load_mat(pfx + "attn_output.weight", opts.repack_q4k_dense, lw.attn_output, err)) return false;
        if (!impl_->load_f32_vec(pfx + "attn_q_norm.weight", lw.attn_q_norm, err)) return false;
        if (!impl_->load_f32_vec(pfx + "attn_k_norm.weight", lw.attn_k_norm, err)) return false;

        size_t kv_b = size_t(2u) * size_t(impl_->phys_seq) * 256u * sizeof(f16);
        lw.k_cache = [impl_->device newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        lw.v_cache = [impl_->device newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        if (!lw.k_cache || !lw.v_cache) {
          err = "OOM allocating FP16 KV cache for " + pfx;
          return false;
        }
        impl_->residency_allocs.push_back(lw.k_cache);
        impl_->residency_allocs.push_back(lw.v_cache);
        impl_->stats.state_kv_bytes += kv_b * 2u;
        if (!impl_->load_indexer_weights(pfx, lw, err)) return false;
      }

      if (!impl_->load_moe_weights(pfx, lw, err)) return false;
      if (opts.stage_cb) opts.stage_cb("metal_bind", il + 1u, total_bind_layers);
    }

    // Load Native MTP Block (blk.40) only if DFlash2 is not active, MTP is enabled, and present in GGUF!
    impl_->mtp.loaded = false;
    if (will_load_mtp) {
      std::string pfx = "blk." + std::to_string(impl_->n_layers) + ".";
      auto& m = impl_->mtp;
      auto& lw = m.block;
      lw.is_recr = false;
      lw.has_ple = false;
      bool ok = true;
      ok = ok && impl_->load_f32_vec(pfx + "nextn.enorm.weight", m.enorm, err);
      ok = ok && impl_->load_f32_vec(pfx + "nextn.hnorm.weight", m.hnorm, err);
      ok = ok && impl_->load_f32_vec(pfx + "nextn.hc_head_norm.weight", m.hc_head_norm, err);
      ok = ok && impl_->load_mat(pfx + "nextn.eh_proj.weight", opts.repack_q4k_dense, m.eh_proj, err);
      ok = ok && impl_->load_mat(pfx + "nextn.hc_head_down.weight", opts.repack_q4k_dense, m.hc_head_down, err);
      ok = ok && impl_->load_mat(pfx + "nextn.hc_head_up.weight", opts.repack_q4k_dense, m.hc_head_up, err);

      ok = ok && impl_->load_f32_vec(pfx + "hc_attn_norm.weight", lw.hc_attn_norm, err);
      ok = ok && impl_->load_mat(pfx + "hc_attn_down_inject.weight", opts.repack_q4k_dense, lw.hc_attn_down_inject, err);
      ok = ok && impl_->load_mat(pfx + "hc_attn_up.weight", opts.repack_q4k_dense, lw.hc_attn_up, err);
      ok = ok && impl_->load_f32_vec(pfx + "hc_ffn_norm.weight", lw.hc_ffn_norm, err);
      ok = ok && impl_->load_mat(pfx + "hc_ffn_down_inject.weight", opts.repack_q4k_dense, lw.hc_ffn_down_inject, err);
      ok = ok && impl_->load_mat(pfx + "hc_ffn_up.weight", opts.repack_q4k_dense, lw.hc_ffn_up, err);

      ok = ok && impl_->load_mat(pfx + "attn_q.weight", opts.repack_q4k_dense, lw.attn_q, err);
      ok = ok && impl_->load_mat(pfx + "attn_k.weight", opts.repack_q4k_dense, lw.attn_k, err);
      ok = ok && impl_->load_mat(pfx + "attn_v.weight", opts.repack_q4k_dense, lw.attn_v, err);
      ok = ok && impl_->load_mat(pfx + "attn_output.weight", opts.repack_q4k_dense, lw.attn_output, err);
      ok = ok && impl_->load_f32_vec(pfx + "attn_q_norm.weight", lw.attn_q_norm, err);
      ok = ok && impl_->load_f32_vec(pfx + "attn_k_norm.weight", lw.attn_k_norm, err);

      ok = ok && impl_->load_moe_weights(pfx, lw, err);
      if (!ok) return false;

      size_t kv_b = size_t(2u) * size_t(impl_->phys_seq) * 256u * sizeof(f16);
      lw.k_cache = [impl_->device newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
      lw.v_cache = [impl_->device newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
      if (!lw.k_cache || !lw.v_cache) {
        err = "OOM allocating MTP FP16 KV cache for " + pfx;
        return false;
      }
      impl_->stats.state_kv_bytes += kv_b * 2u;
      if (!impl_->load_indexer_weights(pfx, lw, err)) return false;
      m.loaded = true;
      impl_->stats.mtp_enabled = true;
      if (opts.stage_cb) opts.stage_cb("metal_bind", total_bind_layers, total_bind_layers);
    }

    bool scratch_oom = false;
    auto ab = [&](size_t n) -> id<MTLBuffer> {
      id<MTLBuffer> b = [impl_->device newBufferWithLength:std::max<size_t>(n, 16) options:MTLResourceStorageModeShared];
      if (b) {
        impl_->residency_allocs.push_back(b);
      } else {
        scratch_oom = true;
      }
      return b;
    };
    impl_->b_trap = ab(sizeof(ExpertTrapState));
    impl_->b_identity = ab(kMaxExpertsPerLayer * sizeof(int32_t));
    impl_->b_obs = ab(kMaxExpertLayers * kMaxExpertObsBatch * 8u * sizeof(ExpertStepSlotObs));
    if (!impl_->b_trap || !impl_->b_identity || !impl_->b_obs) {
      err = "Failed allocating expert routing buffers";
      return false;
    }
    *static_cast<ExpertTrapState*>(impl_->b_trap.contents) = {};
    auto* identity = static_cast<int32_t*>(impl_->b_identity.contents);
    for (uint32_t i = 0; i < kMaxExpertsPerLayer; ++i) identity[i] = i;
    impl_->stats.expert_cache = expert_cache_stats();
    impl_->stats.slim_readiness = slim_readiness();

    // Size per-batch scratch buffers to 128 (or 64 under <14 GiB explicit budget) in dynamic
    // Flash-MoE so batched prefill scales to B=64/128, and kMaxPrefillBatch (512) in full residency.
    impl_->scratch_batch = impl_->dynamic_moe
        ? ((opts.memory_budget_bytes > 0u && opts.memory_budget_bytes < (14ULL << 30)) ? 64u : 128u)
        : kMaxPrefillBatch;
    const size_t sb = impl_->scratch_batch;
    const size_t qsa_sb = std::min<size_t>(sb, kMaxQsaSubBatch);
    impl_->b_pos_3d = ab(size_t(impl_->max_seq) * sizeof(RopePosition));
    impl_->b_vis_override = ab(kMaxPrefillBatch * 2048u * sizeof(float));
    impl_->b_vis_slot_map = ab(kMaxPrefillBatch * sizeof(int32_t));
    impl_->b_mtp_vis_override = ab(kMaxPrefillBatch * 2048u * sizeof(float));
    impl_->b_mtp_vis_slot_map = ab(kMaxPrefillBatch * sizeof(int32_t));
    impl_->b_res_hc      = ab(sb * 8192u * 4u);
    impl_->b_mtp_eh      = ab(sb * 4u * 4096u * 4u);
    impl_->b_mtp_res     = ab(sb * 8192u * 4u);
    impl_->b_mtp_toks    = ab(sb * sizeof(uint32_t));
    if (impl_->mtp.loaded) {
      impl_->b_mtp_pending_h = ab(9u * 8192u * 4u);
    }
    impl_->b_xn          = ab(sb * 8192u * 4u);
    impl_->b_hc_lo       = ab(sb * 260u * 4u);
    impl_->b_hc_gate     = ab(sb * 8192u * 4u);
    impl_->b_cur         = ab(sb * 2048u * 4u);
    impl_->b_ple_emb     = ab(2u * sb * 2048u * 4u);
    impl_->b_ple_key     = ab(sb * 8192u * 4u);
    impl_->b_ple_val     = ab(sb * 2048u * 4u);
    impl_->b_qkvz        = ab(sb * 12288u * 4u);
    impl_->b_qkv_conv    = ab(sb * 8192u * 4u);
    impl_->b_gdn_hist_tmp= ab(3u * 8192u * 4u);
    impl_->b_ba          = ab(sb * 64u * 4u);
    impl_->b_beta        = ab(sb * 32u * 4u);
    impl_->b_gate        = ab(sb * 32u * 4u);
    impl_->b_qfull       = ab(sb * 8192u * 4u);
    impl_->b_k           = ab(sb * 512u * 4u);
    impl_->b_v           = ab(sb * 512u * 4u);
    impl_->b_q16         = ab(sb * 4096u * 2u);
    impl_->b_po          = ab(16u * 32u * 256u * 4u);
    impl_->b_pml         = ab(16u * 32u * 2u * 4u);
    impl_->b_attn_out    = ab(sb * 4096u * 4u);
    impl_->b_moe_logits  = ab(sb * 256u * 4u);
    impl_->b_sh_gate     = ab(sb * 4u);
    impl_->b_moe_ids     = ab(sb * 8u * 4u);
    impl_->b_moe_wts     = ab(sb * 8u * 4u);
    impl_->b_moe_sched     = ab(std::max<size_t>(9u * sb, 256u) * 16u);
    impl_->b_moe_hot_tiles = ab(1024u * 16u);
    impl_->b_moe_hot_ts    = ab(9u * sb * 4u);
    impl_->b_moe_indirect  = ab(8u * 3u * sizeof(uint32_t));
    impl_->b_moe_act       = ab(sb * 9u * 512u * 4u);
    impl_->b_moe_uexps   = ab(64u * 4u);
    impl_->b_moe_ucnt    = ab(4u);
    impl_->b_moe_mask         = ab(65u * 4u);
    impl_->b_moe_slot_wt      = ab(65u * 8u * 4u);
    impl_->b_moe_down_partial = ab(sb * 9u * 2048u * 4u);
    if (impl_->dflash_active && impl_->dflash_n_taps > 0u) {
      impl_->b_dflash_taps    = ab(sb * size_t(impl_->dflash_n_taps) * 2048u * 4u);
    }
    impl_->b_idx_q            = ab(sb * 512u * 4u);
    impl_->b_idx_k            = ab(sb * 128u * 4u);
    impl_->b_idx_q_rot        = ab(qsa_sb * 512u * 4u);
    if (impl_->tier) {
      impl_->b_want = ab(11u * 512u * sizeof(uint32_t));
      impl_->b_exact = ab(qsa_sb * 512u * sizeof(uint32_t));
    }
    impl_->b_idx_scores       = ab(qsa_sb * size_t((impl_->max_seq + 3u) / 4u) * 4u);
    impl_->b_qsa_sel_pos      = ab(qsa_sb * 2056u * 4u);
    impl_->b_logits           = ab(size_t(8u) * size_t(impl_->vocab_size) * 4u);
    impl_->b_argmax_v         = ab(64u * 4u);
    impl_->b_argmax_i         = ab(64u * 4u);
    impl_->b_argmax_out       = ab(8u * 4u);
    if (scratch_oom) {
      err = "Failed allocating Metal scratch buffers";
      return false;
    }
    std::memset(impl_->b_moe_indirect.contents, 0, 8u * 3u * sizeof(uint32_t));

    reset_state();

    // Wire ONLY GPU allocations (~20.55 GiB weights + ~0.87 GiB KV/State, excluding 13.11 GiB CPU PLE)
    // via MTLResidencySet so XNU keeps GPU weights resident in Unified Memory and never evicts them
    // back to external USB storage between turns!
    if (@available(macOS 15.0, *)) {
      if (!impl_->residency_allocs.empty()) {
        MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
        rdesc.initialCapacity = impl_->residency_allocs.size() + 4;
        NSError* rerr = nil;
        impl_->res_set = [impl_->device newResidencySetWithDescriptor:rdesc error:&rerr];
        if (impl_->res_set) {
          for (id<MTLAllocation> a : impl_->residency_allocs) {
            [impl_->res_set addAllocation:a];
          }
          [impl_->res_set commit];
          [impl_->res_set requestResidency];
          [impl_->queue addResidencySet:impl_->res_set];
        }
      }
    }
    impl_->stats.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }
}

void Qwen4Engine::reset_state() {
  impl_->reset_active_metal_state();
  impl_->prefix_slots.clear();
  impl_->prefix_slots.shrink_to_fit();
}

void Qwen4Engine::clear_prefix_cache() {
  impl_->prefix_slots.clear();
  impl_->prefix_slots.shrink_to_fit();
  impl_->active_seq.clear();
  impl_->active_last_res_hc.clear();
}

const Tokenizer& Qwen4Engine::tokenizer() const { return impl_->tok; }
FlashKvStats Qwen4Engine::flash_kv_stats() const {
  const auto& state = *impl_;
  const uint64_t count = state.n_layers / 4u + state.mtp.loaded;
  const uint64_t full = count * state.max_seq * 2368ull;
  FlashKvStats result;
  if (state.tier) {
    result = state.tier->stats(count * state.index_bytes(), full);
    if (state.disk) {
      result.disk_prefix_hits = state.disk->hits();
      result.disk_prefix_saves = state.disk->saves();
      result.disk_prefix_bytes = state.disk->total_disk_bytes();
    }
  } else if (!state.layers.empty()) {
    result.mode = "full";
    result.async_prefetch = false;
    result.phys_gpu_tokens = result.max_seq_len = state.max_seq;
    result.gpu_kv_bytes = result.full_equiv_kv_bytes = full;
  }
  return result;
}

const Qwen4Stats& Qwen4Engine::stats() const { return impl_->stats; }
uint32_t Qwen4Engine::hidden_dim() const {
  return impl_->n_layers > 0 ? impl_->layout.hidden_dim : 0u;
}

bool Qwen4Engine::debug_trace(uint32_t token_id, std::string& err) {
  @autoreleasepool {
    reset_state();
    auto stats_of = [](const char* tag, id<MTLBuffer> b, size_t n) {
      const float* p = static_cast<const float*>(b.contents);
      float mn = 1e30f, mx = -1e30f;
      int nans = 0, infs = 0;
      for (size_t i = 0; i < n; ++i) {
        if (std::isnan(p[i])) ++nans;
        else if (std::isinf(p[i])) ++infs;
        else { if (p[i] < mn) mn = p[i]; if (p[i] > mx) mx = p[i]; }
      }
      std::fprintf(stderr, "  %-28s min=%9.4f max=%9.4f nan=%d inf=%d first3=[%.4f, %.4f, %.4f]\n",
                   tag, mn, mx, nans, infs, p[0], p[1], p[2]);
    };
    auto run_sync = [&](auto fn) {
      id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBuffer:impl_->b_trap offset:0 atIndex:30];
      if (!fn(cb, enc)) return false;
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] == MTLCommandBufferStatusError) {
        err = "Metal debug trace failed";
        return false;
      }
      return true;
    };

    float* ple_base = static_cast<float*>(impl_->b_ple_emb.contents);
    impl_->fill_ple_slot(static_cast<int32_t>(token_id), -1, -1, ple_base);
    stats_of("ple_emb (CPU Q5_0)", impl_->b_ple_emb, 2048);

    const uint32_t hidden = 2048u;
    if (!run_sync([&](id<MTLCommandBuffer> __strong&, id<MTLComputeCommandEncoder> __strong& enc) {
      [enc setComputePipelineState:impl_->pso_embed_hc];
      [enc setBuffer:impl_->tok_embd.buf offset:impl_->tok_embd.off atIndex:0];
      [enc setBuffer:impl_->b_res_hc offset:0 atIndex:1];
      [enc setBytes:&token_id length:sizeof(token_id) atIndex:2];
      [enc setBytes:&hidden length:sizeof(hidden) atIndex:3];
      [enc setBytes:&impl_->tok_embd_fmt length:sizeof(impl_->tok_embd_fmt) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return true;
    })) return false;
    stats_of("embed -> res_hc", impl_->b_res_hc, 8192);

    // Simplified debug trace
    reset_state();
    if (!run_sync([&](id<MTLCommandBuffer> __strong& cb, id<MTLComputeCommandEncoder> __strong& enc) {
      return impl_->encode_token_step(cb, enc, err, token_id, 0u, 0u, true);
    })) return false;
    stats_of("final res_hc", impl_->b_res_hc, 8192);
    stats_of("final cur", impl_->b_cur, 2048);
    stats_of("final logits", impl_->b_logits, impl_->vocab_size);
    return true;
  }
}

static void apply_repeat_penalty_f32(std::vector<float>& work, uint32_t vocab,
                                     const Qwen4GenerateParams& params,
                                     const std::vector<int32_t>& recent_tokens) {
  if (params.repeat_penalty != 1.0f && params.repeat_last_n > 0u && !recent_tokens.empty()) {
    const size_t n_rec = recent_tokens.size();
    const size_t start = (n_rec > params.repeat_last_n) ? (n_rec - params.repeat_last_n) : 0u;
    std::vector<int32_t> uniq(recent_tokens.begin() + static_cast<ptrdiff_t>(start), recent_tokens.end());
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    for (int32_t id : uniq) {
      if (id >= 0 && static_cast<uint32_t>(id) < vocab) {
        float& v = work[static_cast<uint32_t>(id)];
        v = (v > 0.0f) ? (v / params.repeat_penalty) : (v * params.repeat_penalty);
      }
    }
  }
}

static int32_t greedy_logits_f32(const float* logits, uint32_t vocab,
                                 const Qwen4GenerateParams& params,
                                 const std::vector<int32_t>& recent_tokens,
                                 std::vector<float>& work) {
  work.assign(logits, logits + vocab);
  apply_repeat_penalty_f32(work, vocab, params, recent_tokens);
  uint32_t best = 0u;
  float best_v = work[0];
  for (uint32_t i = 1u; i < vocab; ++i) {
    if (work[i] > best_v) { best_v = work[i]; best = i; }
  }
  return static_cast<int32_t>(best);
}

static void build_target_prob_dist(const float* logits, uint32_t vocab,
                                   const Qwen4GenerateParams& params,
                                   const std::vector<int32_t>& recent_tokens,
                                   std::vector<float>& work,
                                   std::vector<std::pair<float, uint32_t>>& cand) {
  work.assign(logits, logits + vocab);
  apply_repeat_penalty_f32(work, vocab, params, recent_tokens);

  cand.clear();
  cand.reserve(vocab);
  for (uint32_t i = 0; i < vocab; ++i) cand.emplace_back(work[i], i);

  auto cmp_desc = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
    return a.first > b.first;
  };
  uint32_t k = (params.top_k > 0u) ? std::min<uint32_t>(vocab, params.top_k) : vocab;
  if (k < vocab) {
    std::nth_element(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(k), cand.end(), cmp_desc);
    cand.resize(k);
  }
  std::sort(cand.begin(), cand.end(), cmp_desc);

  const float max_v = cand[0].first;
  float sum = 0.0f;
  for (auto& c : cand) {
    c.first = std::exp((c.first - max_v) / params.temperature);
    sum += c.first;
  }
  const float inv_sum = 1.0f / std::max(sum, 1e-12f);
  for (auto& c : cand) c.first *= inv_sum;

  float cum = 0.0f;
  size_t cut = cand.size();
  const float top_p = (params.top_p > 0.0f && params.top_p < 1.0f) ? params.top_p : 1.0f;
  for (size_t i = 0; i < cand.size(); ++i) {
    cum += cand[i].first;
    if (cum >= top_p) { cut = i + 1; break; }
  }
  cand.resize(cut);
  const float inv_cum = 1.0f / std::max(cum, 1e-12f);
  for (auto& c : cand) c.first *= inv_cum;
}

static int32_t sample_from_dist(const std::vector<std::pair<float, uint32_t>>& cand, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  const float r = dist(rng);
  float acc = 0.0f;
  for (const auto& c : cand) {
    acc += c.first;
    if (r <= acc) return static_cast<int32_t>(c.second);
  }
  return static_cast<int32_t>(cand.back().second);
}

static int32_t sample_logits_f32(const float* logits, uint32_t vocab,
                                 const Qwen4GenerateParams& params,
                                 const std::vector<int32_t>& recent_tokens,
                                 std::vector<float>& work,
                                 std::vector<std::pair<float, uint32_t>>& cand,
                                 std::mt19937& rng) {
  if (params.temperature <= 1e-5f) {
    return greedy_logits_f32(logits, vocab, params, recent_tokens, work);
  }
  build_target_prob_dist(logits, vocab, params, recent_tokens, work, cand);
  return sample_from_dist(cand, rng);
}

bool Qwen4Engine::eval_logprobs(const std::vector<int32_t>& seq, uint32_t eval_offset,
    const std::function<void(uint32_t, const float*, uint32_t)>& on_step_logits, std::string& err,
    const std::vector<Qwen4VisionSpan>& vision_spans, bool force_1d_rope) {
  auto& e = *impl_;
  if (!e.b_logits || !on_step_logits || seq.size() < 2u || seq.size() > e.max_seq ||
      eval_offset >= seq.size() - 1u) {
    err = "Invalid Qwen4 evaluation range or engine state";
    return false;
  }
  for (int32_t id : seq) {
    if (id < 0 || uint32_t(id) >= e.vocab_size) { err = "Invalid evaluation token"; return false; }
  }
  VisionMetadata meta;
  if (!validate_vision(vision_spans, uint32_t(seq.size()), meta, err)) return false;
  e.reset_active_metal_state();
  e.set_positions(std::move(meta), force_1d_rope, uint32_t(seq.size()));
  const auto limit = e.prefill_batch_size();
  for (uint32_t pos = 0; pos + 1u < seq.size();) @autoreleasepool {
    const bool prefill = pos < eval_offset;
    const uint32_t n = prefill ? e.prefill_count(pos, eval_offset - pos, limit) : 1u;
    if (prefill) e.set_prefill_mode(pos + n, eval_offset);
    else e.prefilling = e.exact_batch = false;
    PleTokenKey keys[kMaxPrefillBatch];
    for (uint32_t j = pos; j < pos + n; ++j)
      keys[j - pos] = {seq[j], j ? seq[j - 1u] : -1, j > 1u ? seq[j - 2u] : -1};
    e.fill_ple_batch(keys, n, static_cast<float*>(e.b_ple_emb.contents));
    id<MTLCommandBuffer> cb = [e.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setBuffer:e.b_trap offset:0 atIndex:30];
    const bool visual = e.stage_batch(vision_spans, pos, n);
    if (prefill) {
      if (!e.encode_batch_step(cb, enc, err, seq.data() + pos, n, pos, 0, false, false,
                               seq, eval_offset, false, visual)) return false;
    } else if (!e.encode_token_step(cb, enc, err, uint32_t(seq[pos]), pos, 0, true, false, false, visual)) {
      return false;
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { err = "Qwen4 evaluation failed"; return false; }
    if (!e.finish_kv(pos, n, n, err)) return false;
    if (!prefill) on_step_logits(pos - eval_offset, static_cast<const float*>(e.b_logits.contents), e.vocab_size);
    pos += n;
  }
  return true;
}

bool Qwen4Engine::generate(const std::vector<int32_t>& prompt_ids,
                           uint32_t max_tokens,
                           std::function<bool(int32_t, const std::string&)> on_token,
                           Qwen4Stats& out_stats,
                           std::string& err) {
  Qwen4GenerateParams params;
  params.max_tokens = max_tokens;
  return generate(prompt_ids, params, std::move(on_token), out_stats, err);
}

bool Qwen4Engine::generate(const std::vector<int32_t>& prompt_ids,
                           const Qwen4GenerateParams& params,
                           std::function<bool(int32_t, const std::string&)> on_token,
                           Qwen4Stats& out_stats,
                           std::string& err) {
  @autoreleasepool {
    if (impl_->tier && (impl_->kv_write_pending || !impl_->kv_error.empty()))
      impl_->reset_active_metal_state();
    if (prompt_ids.empty()) { err = "Empty prompt"; return false; }
    if (prompt_ids.size() + 2 >= impl_->max_seq) { err = "Prompt exceeds max_seq"; return false; }

    auto is_cancelled = [&]() -> bool {
      return params.cancel_flag && params.cancel_flag->load(std::memory_order_relaxed);
    };

    // Include early cancellation and partial requests. Only completed steps mark the profile dirty.
    struct FinishRequest {
      Qwen4Engine& engine;
      Qwen4Stats& result;
      ~FinishRequest() {
        engine.flush_expert_profile(true);
        result.expert_cache = engine.impl_->stats.expert_cache = engine.expert_cache_stats();
        result.slim_readiness = engine.impl_->stats.slim_readiness;
      }
    } finish{*this, out_stats};
    out_stats = impl_->stats;
    out_stats.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
    out_stats.cached_prefix_tokens = 0;
    out_stats.generated_tokens = 0;
    out_stats.mtp_drafted = 0;
    out_stats.mtp_accepted = 0;
    out_stats.spec_cycles = 0;
    out_stats.dflash_drafted = 0;
    out_stats.dflash_accepted = 0;
    out_stats.ngram_drafted = 0;
    out_stats.ngram_accepted = 0;
    out_stats.cancelled = false;
    out_stats.prefill_ms = 0.0;
    out_stats.decode_ms = 0.0;
    out_stats.ttft_ms = 0.0;

    if (is_cancelled()) {
      out_stats.cancelled = true;
      return true;
    }

    const uint32_t n_prompt = static_cast<uint32_t>(prompt_ids.size());
    VisionMetadata meta;
    if (!validate_vision(params.vision_spans, n_prompt, meta, err)) return false;
    const char* force_df_env = std::getenv("MAKO_DFLASH_ALWAYS")
                                   ? std::getenv("MAKO_DFLASH_ALWAYS")
                                   : std::getenv("MODELDOCK_DFLASH_ALWAYS");
    const bool force_dflash_opt = (force_df_env != nullptr && std::strcmp(force_df_env, "1") == 0);
    const bool fast_gpu_greedy = (params.temperature <= 1e-5f && params.repeat_penalty == 1.0f);
    if (!params.disable_speculative && (!fast_gpu_greedy || !impl_->mtp.loaded || force_dflash_opt) &&
        !impl_->dflash_active) {
      if (impl_->ensure_dflash_loaded()) {
        out_stats.state_kv_bytes = impl_->stats.state_kv_bytes;
      }
    }
    // Long-horizon Sparse-MoE routing policy:
    // - Greedy (temp == 0): Fused M=2 blk.40 MTP + 4-Gram (encode_dual_step) outperforms M=5..7 DFlash2
    //   on 1,024+ token workloads (avoiding 40-expert MoE fanout & 5-layer GQA KV scan) and preserves
    //   100% 32-lane simd_sum FP32 bit-exact parity with M=1.
    // - Sampling (temp > 0) or MAKO_DFLASH_ALWAYS=1: DFlash2 M=8 + 4-Gram Leviathan-Chen rejection sampling.
    const bool use_dflash_decode = !params.disable_speculative && impl_->dflash_active && impl_->dflash != nullptr &&
                                   (!fast_gpu_greedy || !impl_->mtp.loaded || force_dflash_opt);
    const bool use_mtp_decode = !params.disable_speculative && !use_dflash_decode && impl_->mtp.loaded && fast_gpu_greedy;
    out_stats.dflash_enabled = use_dflash_decode;
    out_stats.mtp_enabled = use_mtp_decode || (use_dflash_decode && impl_->mtp.loaded);
    if (params.disable_speculative) {
      out_stats.dflash_enabled = false;
      out_stats.mtp_enabled = false;
    }
    std::mt19937 rng(params.seed);
    std::vector<float> sample_work;
    std::vector<std::pair<float, uint32_t>> sample_cand;
    std::vector<int32_t> recent_tokens;
    if (params.repeat_penalty != 1.0f && params.repeat_last_n > 0u) {
      size_t start_rec = (prompt_ids.size() > params.repeat_last_n)
                             ? (prompt_ids.size() - params.repeat_last_n)
                             : 0u;
      recent_tokens.assign(prompt_ids.begin() + static_cast<ptrdiff_t>(start_rec), prompt_ids.end());
    }

    // ---- 1. 4-Slot Longest-Prefix-Match LRU Hybrid State + KV Cache Resolution ----
    uint32_t start_pos = 0;
    const bool allow_prefix_reuse = params.reuse_prefix_cache && n_prompt > 1u &&
                                    (!use_dflash_decode || impl_->dflash_kv_synced);
    if (allow_prefix_reuse && !impl_->active_seq.empty() && impl_->active_seq.size() < n_prompt &&
        impl_->active_seq.size() <= impl_->max_seq && impl_->active_last_res_hc.size() == 8192u &&
        vision_prefix_matches(impl_->active_vision_spans, impl_->active_force_1d_rope,
                              impl_->active_seq.size(), meta, params.force_1d_rope) &&
        std::equal(impl_->active_seq.begin(), impl_->active_seq.end(), prompt_ids.begin())) {
      // Case 1: Zero-copy hit on live active_seq!
      start_pos = static_cast<uint32_t>(impl_->active_seq.size());
    } else {
      // Search prefix_slots for the longest matching prefix before saving active_seq,
      // so we never overwrite or evict the target slot we are about to restore.
      constexpr size_t kNoSlot = std::numeric_limits<size_t>::max();
      size_t best_idx = kNoSlot;
      if (allow_prefix_reuse) {
        const uint32_t df_win = (use_dflash_decode && impl_->dflash)
                                    ? impl_->dflash->config().sliding_window
                                    : 0u;
        for (size_t i = 0; i < impl_->prefix_slots.size(); ++i) {
          const auto& slot = impl_->prefix_slots[i];
          if (slot.tokens.empty() || slot.tokens.size() >= n_prompt || slot.tokens.size() > impl_->max_seq ||
              slot.last_res_hc.size() != 8192u) {
            continue;
          }
          if (!vision_prefix_matches(slot.vision_spans, slot.force_1d_rope, slot.tokens.size(),
                                     meta, params.force_1d_rope) ||
              !std::equal(slot.tokens.begin(), slot.tokens.end(), prompt_ids.begin())) {
            continue;
          }
          if (use_dflash_decode) {
            // DFlash2 keeps an un-checkpointed sliding-window KV ring; only reuse a slot
            // if DFlash2's live ring still contains exact target taps for [0..slot.tokens.size()).
            const bool same_live_prefix =
                slot.tokens.size() <= impl_->active_seq.size() && impl_->matches_live_vision(slot) &&
                std::equal(slot.tokens.begin(), slot.tokens.end(), impl_->active_seq.begin()) &&
                (df_win == 0u || impl_->active_seq.size() <= df_win);
            if (!same_live_prefix) continue;
          }
          if (best_idx == kNoSlot || slot.tokens.size() > impl_->prefix_slots[best_idx].tokens.size()) {
            best_idx = i;
          }
        }
      }

      if (best_idx != kNoSlot) {
        const bool was_same_conv_prefix =
            impl_->matches_live_vision(impl_->prefix_slots[best_idx]) &&
            impl_->prefix_slots[best_idx].tokens.size() <= impl_->active_seq.size() &&
            std::equal(impl_->prefix_slots[best_idx].tokens.begin(),
                       impl_->prefix_slots[best_idx].tokens.end(), impl_->active_seq.begin());
        if (!impl_->restore_checkpoint(impl_->prefix_slots[best_idx])) impl_->reset_active_metal_state();
        if (!was_same_conv_prefix) {
          impl_->dflash_kv_synced = false;
        }
        start_pos = static_cast<uint32_t>(impl_->active_seq.size());
      } else {
        impl_->reset_active_metal_state();
        if (allow_prefix_reuse && !use_dflash_decode && meta.empty() && !params.force_1d_rope &&
            impl_->restore_disk(prompt_ids))
          start_pos = uint32_t(impl_->active_seq.size());
      }
    }
    impl_->set_positions(std::move(meta), params.force_1d_rope, n_prompt);
    out_stats.cached_prefix_tokens = start_pos;

    // Prefill batch size: up to 512 in full residency; defaults to 64 in dynamic Flash-MoE
    // (clamped to scratch_batch and bucket slot capacity so a single-layer trap never overflows L1).
    const uint32_t max_batch = impl_->prefill_batch_size();
    // Runtime MoE prefill ablation toggles (re-read per generate() for zero-recompile ablations):
    //   MD_QWEN4_MOE_HOT_THRESH: [1..5], default 3 (clamped to <=5 so cold_cap=256 never overflows)
    //   MD_QWEN4_MOE_INDIRECT:   0 or 1, default 1 (GPU-driven dispatchThreadgroupsWithIndirectBuffer:)
    impl_->moe_hot_thresh = 3u;
    if (const char* env_ht = std::getenv("MD_QWEN4_MOE_HOT_THRESH"); env_ht && *env_ht) {
      int v = std::atoi(env_ht);
      if (v < 1) v = 1;
      if (v > 5) v = 5;
      impl_->moe_hot_thresh = static_cast<uint32_t>(v);
    }
    impl_->use_moe_indirect = true;
    if (const char* env_ind = std::getenv("MD_QWEN4_MOE_INDIRECT"); env_ind && *env_ind) {
      impl_->use_moe_indirect = (std::atoi(env_ind) != 0);
    }

    // Ensure any in-flight async PLE task is cleanly stopped before generate() returns.
    struct PleAsyncGuard {
      PleAccelerator& accel;
      ~PleAsyncGuard() { accel.stop_and_wait_async(); }
    } ple_async_guard{impl_->ple_accel};

    // ---- 2. Batched M=B Prefill (1 <= B <= 32, double-buffered async PLE overlap + SLC MoE!) ----
    auto tp0 = std::chrono::steady_clock::now();
    float* ple_base = static_cast<float*>(impl_->b_ple_emb.contents);
    bool need_mtp_bridge = (start_pos > 0u && impl_->mtp.loaded);
    uint32_t last_batch_B = 1u;

    auto compute_batch_len = [&](uint32_t p0) -> uint32_t {
      uint32_t B = impl_->prefill_count(p0, n_prompt - p0, max_batch);
      if (params.checkpoint_pos > p0 && params.checkpoint_pos < p0 + B) {
        B = params.checkpoint_pos - p0;
      }
      return B;
    };
    auto build_prompt_keys = [&](uint32_t p0, uint32_t B, PleTokenKey* out_keys) {
      for (uint32_t m = 0; m < B; ++m) {
        uint32_t p = p0 + m;
        int32_t prev1 = (p >= 1u) ? prompt_ids[p - 1u] : -1;
        int32_t prev2 = (p >= 2u) ? prompt_ids[p - 2u] : -1;
        out_keys[m] = PleTokenKey{prompt_ids[p], prev1, prev2};
      }
    };

    uint32_t cur_ple_slot = 0u;
    if (start_pos < n_prompt) {
      PleTokenKey init_keys[kMaxPrefillBatch];
      uint32_t B0 = compute_batch_len(start_pos);
      build_prompt_keys(start_pos, B0, init_keys);
      impl_->fill_ple_batch(init_keys, B0, ple_base);
    }

    if (params.prefill_cb) {
      params.prefill_cb(start_pos, n_prompt, start_pos);
    }

    for (uint32_t pos = start_pos; pos < n_prompt; ) {
      if (is_cancelled()) {
        impl_->ple_accel.stop_and_wait_async();
        out_stats.cancelled = true;
        out_stats.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        out_stats.ttft_ms = out_stats.prefill_ms;
        return true;
      }

      const uint32_t B = compute_batch_len(pos);
      const bool is_last_batch = (pos + B == n_prompt);
      impl_->set_prefill_mode(pos + B, n_prompt);
      const NSUInteger cur_ple_byte_off = static_cast<NSUInteger>(cur_ple_slot) * impl_->scratch_batch * 2048u * sizeof(float);

      const bool visual = impl_->stage_batch(params.vision_spans, pos, B);
      if (need_mtp_bridge) {
        std::memcpy(impl_->b_res_hc.contents, impl_->active_last_res_hc.data(), 8192u * sizeof(float));
      }

      id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBuffer:impl_->b_trap offset:0 atIndex:30];
      if (need_mtp_bridge) {
        // Populate blk.40 MTP KV at start_pos - 1 with (h_trunk[start_pos-1], prompt[start_pos])
        impl_->encode_mtp_step(enc, 0, static_cast<uint32_t>(prompt_ids[start_pos]),
                               start_pos - 1u, false, Impl::MtpInput::Bridge);
        need_mtp_bridge = false;
      }
      if (!impl_->encode_batch_step(cb, enc, err, prompt_ids.data() + pos, B, pos, cur_ple_byte_off,
                               is_last_batch && params.max_tokens > 0, is_last_batch && fast_gpu_greedy,
                               prompt_ids, n_prompt, use_dflash_decode, visual)) {
        clear_prefix_cache();
        return false;
      }
      [enc endEncoding];
      [cb commit];

      // Overlap next batch's PLE fetch on CPU/USB behind the GPU prefill command buffer!
      const uint32_t next_pos = pos + B;
      const uint32_t next_ple_slot = cur_ple_slot ^ 1u;
      bool prefetched_next = false;
      if (next_pos < n_prompt) {
        PleTokenKey next_keys[kMaxPrefillBatch];
        uint32_t next_B = compute_batch_len(next_pos);
        build_prompt_keys(next_pos, next_B, next_keys);
        impl_->ple_accel.start_async_fill(next_keys, next_B,
                                          ple_base + static_cast<size_t>(next_ple_slot) * impl_->scratch_batch * 2048u);
        prefetched_next = true;
      }

      [cb waitUntilCompleted];
      if (prefetched_next) {
        impl_->ple_accel.wait_async();
      }
      if ([cb status] == MTLCommandBufferStatusError) { err = "Qwen4 Metal prefill error"; return false; }
      if (!impl_->finish_kv(pos, B, B, err)) return false;
      impl_->record_step(B, B);

      const float* last_h = static_cast<const float*>(impl_->b_res_hc.contents) + uint64_t(B - 1u) * 8192u;
      impl_->active_seq.insert(impl_->active_seq.end(),
                               prompt_ids.begin() + static_cast<ptrdiff_t>(pos),
                               prompt_ids.begin() + static_cast<ptrdiff_t>(pos + B));
      impl_->active_last_res_hc.assign(last_h, last_h + 8192u);
      last_batch_B = B;
      pos = next_pos;
      cur_ple_slot = next_ple_slot;
      if (params.prefill_cb) {
        params.prefill_cb(pos, n_prompt, start_pos);
      }
    }

    impl_->prefilling = impl_->exact_batch = false;
    impl_->decode_step = 0;
    if (params.reuse_prefix_cache && (params.max_tokens || (impl_->disk && n_prompt >= 64u)) &&
        n_prompt >= 16u &&
        impl_->active_seq.size() == n_prompt && impl_->active_last_res_hc.size() == 8192u) {
      impl_->save_prefix_slot(impl_->active_seq, impl_->active_last_res_hc.data());
    }
    if (last_batch_B > 1u && impl_->active_last_res_hc.size() == 8192u) {
      // Ensure b_res_hc[0] holds h_trunk[n_prompt - 1] for initial MTP draft / M=1 MTP KV update
      std::memcpy(impl_->b_res_hc.contents, impl_->active_last_res_hc.data(), 8192u * sizeof(float));
    }

    auto tp1 = std::chrono::steady_clock::now();
    out_stats.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    out_stats.ttft_ms = out_stats.prefill_ms;

    if (is_cancelled()) {
      out_stats.cancelled = true;
      return true;
    }

    if (!params.max_tokens) return true;
    int32_t prev2 = (n_prompt >= 2u) ? prompt_ids[n_prompt - 2u] : -1;
    int32_t prev1 = prompt_ids[n_prompt - 1u];
    const uint32_t* argmax_ptr = static_cast<const uint32_t*>(impl_->b_argmax_out.contents);
    const float* logits_ptr = static_cast<const float*>(impl_->b_logits.contents);
    int32_t t0 = fast_gpu_greedy
                     ? static_cast<int32_t>(argmax_ptr[0])
                     : sample_logits_f32(logits_ptr, impl_->vocab_size, params, recent_tokens,
                                         sample_work, sample_cand, rng);

    auto td0 = std::chrono::steady_clock::now();
    uint32_t pos = n_prompt;

    if (use_dflash_decode) {
      // ---- Unified 3-Gear Lossless Speculative Decode: 4-Gram + DFlash2 + blk.40 MTP ----
      // Gear 3: Zero-cost 4-Gram context lookup (always tried first!)
      // Gear 2: DFlash2 parallel block-diffusion (M=4..7, optimal for Code/Math/structured text)
      // Gear 1: Native blk.40 MTP (M=2, ~80% accept on Chinese prose when DFlash2 dips below break-even!)
      // Works identically for BOTH temp == 0 (100% bit-exact greedy) AND temp > 0 (Leviathan-Chen)!
      enum class DraftSource { DFLASH, NGRAM, MTP };

      std::vector<int32_t> context_tokens(prompt_ids.begin(), prompt_ids.end());
      context_tokens.reserve(prompt_ids.size() + params.max_tokens);

      const char* force_env = std::getenv("MAKO_DFLASH_ALWAYS")
                                  ? std::getenv("MAKO_DFLASH_ALWAYS")
                                  : std::getenv("MODELDOCK_DFLASH_ALWAYS");
      const bool force_dflash = (force_env != nullptr && std::strcmp(force_env, "1") == 0);
      const bool can_use_mtp_gear = !force_dflash && impl_->mtp.loaded && impl_->b_mtp_pending_h && fast_gpu_greedy;

      const double dyn_pool_ratio =
          (impl_->dynamic_moe && impl_->layout.routed_expert_bytes > 0u)
              ? (static_cast<double>(impl_->expert_cache.stats().capacity_bytes) /
                 static_cast<double>(impl_->layout.routed_expert_bytes))
              : 1.0;
      const bool tight_dyn_moe = impl_->dynamic_moe && !force_dflash && (dyn_pool_ratio < 0.45);
      const bool medium_dyn_moe =
          impl_->dynamic_moe && !force_dflash && (dyn_pool_ratio >= 0.45 && dyn_pool_ratio < 0.70);
      uint32_t max_draft = std::clamp<uint32_t>(impl_->dflash_max_draft, 1u, 7u);
      if (tight_dyn_moe) {
        max_draft = std::min<uint32_t>(max_draft, can_use_mtp_gear ? 2u : 1u);
      } else if (medium_dyn_moe) {
        max_draft = std::min<uint32_t>(max_draft, 3u);
      }
      const bool allow_dflash_turbo = !tight_dyn_moe || !can_use_mtp_gear;
      bool in_dflash_turbo = !can_use_mtp_gear;
      uint32_t mtp_accept_streak = 0u;
      uint32_t dflash_low_streak = 0u;
      uint32_t cur_n_draft = std::min<uint32_t>(can_use_mtp_gear ? 4u : 4u, max_draft);
      float ema_acc = 0.55f;
      float ema_dflash_len = 3.1f;

      uint32_t pending_inject_start = 0u;
      uint32_t pending_inject_count = 0u;

      uint32_t pending_mtp_pos[8] = {};
      uint32_t pending_mtp_tok[8] = {};
      uint32_t pending_mtp_count = 0u;
      bool mtp_prev_synced = false;

      // Encodes queued intermediate MTP KV updates (and optionally slot cur_pos-1 from active_last_res_hc)
      // into an already-open command buffer with ZERO extra GPU sync (~60 us per slot!).
      auto encode_flush_pending_mtp = [&](id<MTLComputeCommandEncoder> enc,
                                          bool sync_prev_pos,
                                          int32_t cur_t0,
                                          uint32_t cur_pos) {
        if (!impl_->mtp.loaded || !impl_->b_mtp_pending_h) return;
        for (uint32_t i = 0u; i < pending_mtp_count; ++i) {
          impl_->encode_mtp_step(enc, impl_->b_mtp_pending_h,
                                 NSUInteger(i) * 8192u * sizeof(float),
                                 pending_mtp_tok[i], pending_mtp_pos[i], false);
        }
        if (sync_prev_pos && !mtp_prev_synced && cur_pos >= 1u && impl_->active_last_res_hc.size() == 8192u) {
          const uint32_t slot = pending_mtp_count; // <= 7 < 9 allocated slots!
          float* dst = static_cast<float*>(impl_->b_mtp_pending_h.contents) + size_t(slot) * 8192u;
          std::memcpy(dst, impl_->active_last_res_hc.data(), 8192u * sizeof(float));
          impl_->encode_mtp_step(enc, impl_->b_mtp_pending_h,
                                 NSUInteger(slot) * 8192u * sizeof(float),
                                 static_cast<uint32_t>(cur_t0), cur_pos - 1u, false);
          mtp_prev_synced = true;
        }
        pending_mtp_count = 0u;
      };

      std::vector<int32_t> draft_ids;
      std::vector<DFlash2CandidateDist> draft_q;
      std::vector<float> res_probs;
      std::vector<int32_t> sim_recent;
      int32_t in_tok[8] = {};

      auto try_ngram_draft = [&](uint32_t max_len, std::vector<int32_t>& out_draft) -> bool {
        out_draft.clear();
        if (!impl_->enable_ngram || context_tokens.size() < 6u || max_len < 2u) return false;
        const size_t L = context_tokens.size();
        const int32_t k0 = context_tokens[L - 4u];
        const int32_t k1 = context_tokens[L - 3u];
        const int32_t k2 = context_tokens[L - 2u];
        const int32_t k3 = context_tokens[L - 1u];
        const size_t search_min = (L > 2048u) ? std::max<size_t>(3u, L - 2048u) : 3u;
        const size_t start_idx = L - 3u; // guarantees at least 2 continuation tokens [idx+1, idx+2]
        if (start_idx < search_min) return false;
        for (size_t idx = start_idx; ; --idx) {
          if (context_tokens[idx] == k3 &&
              context_tokens[idx - 1u] == k2 &&
              context_tokens[idx - 2u] == k1 &&
              context_tokens[idx - 3u] == k0) {
            const size_t avail = (L - 1u) - idx;
            if (avail >= 2u) {
              const uint32_t take = static_cast<uint32_t>(std::min<size_t>(avail, max_len));
              out_draft.reserve(take);
              for (uint32_t j = 0; j < take; ++j) {
                out_draft.push_back(context_tokens[idx + 1u + j]);
              }
              return true;
            }
          }
          if (idx == search_min) break;
        }
        return false;
      };

      while (out_stats.generated_tokens < params.max_tokens) {
        if (is_cancelled()) { out_stats.cancelled = true; break; }
        if (impl_->tok.is_eos(t0)) break;

        out_stats.generated_tokens++;
        if (params.repeat_penalty != 1.0f && params.repeat_last_n > 0u) {
          recent_tokens.push_back(t0);
        }
        context_tokens.push_back(t0);
        std::string piece0 = impl_->tok.decode_token(t0, true);
        if (on_token && !on_token(t0, piece0)) break;

        const uint32_t remaining_to_max = params.max_tokens - out_stats.generated_tokens;
        if (remaining_to_max == 0u || pos >= impl_->max_seq) break;
        if (is_cancelled()) { out_stats.cancelled = true; break; }

        // If only 1 token left to emit or 1 KV slot left, run a clean M=1 step (flushing pending taps & MTP KV first)
        if (remaining_to_max == 1u || pos + 1u >= impl_->max_seq) {
          impl_->fill_ple_slot(t0, prev1, prev2, ple_base);
          id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setBuffer:impl_->b_trap offset:0 atIndex:30];
          if (pending_inject_count > 0u) {
            impl_->dflash->encode_inject(enc, impl_->b_dflash_taps, 0, pending_inject_start, pending_inject_count);
            pending_inject_count = 0u;
          }
          encode_flush_pending_mtp(enc, true, t0, pos);
          if (!impl_->encode_token_step(cb, enc, err, static_cast<uint32_t>(t0), pos, 0, true, fast_gpu_greedy, true)) {
            clear_prefix_cache();
            return false;
          }
          impl_->dflash->encode_inject(enc, impl_->b_dflash_taps, 0, pos, 1u);
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          if ([cb status] == MTLCommandBufferStatusError) { err = "Qwen4 Metal M=1 decode error"; return false; }
          if (!impl_->finish_kv(pos, 1u, 1u, err)) return false;
          impl_->record_step(1u, 1u);

          const float* h0 = static_cast<const float*>(impl_->b_res_hc.contents);
          impl_->active_seq.push_back(t0);
          impl_->active_last_res_hc.assign(h0, h0 + 8192u);
          prev2 = prev1;
          prev1 = t0;
          pos++;
          mtp_prev_synced = false;
          out_stats.spec_cycles++;
          t0 = fast_gpu_greedy
                   ? static_cast<int32_t>(argmax_ptr[0])
                   : sample_logits_f32(logits_ptr, impl_->vocab_size, params, recent_tokens,
                                       sample_work, sample_cand, rng);
          continue;
        }

        // Determine parallel draft length (1 .. max_draft) bounded by remaining budget & max_seq
        const uint32_t max_seq_draft = impl_->max_seq - 1u - pos;
        const uint32_t max_allowed_draft = std::min<uint32_t>({max_draft, remaining_to_max - 1u, max_seq_draft});
        const uint32_t eff_n_draft = std::min<uint32_t>(cur_n_draft, max_allowed_draft);

        DraftSource draft_source = DraftSource::DFLASH;
        draft_ids.clear();
        draft_q.clear();
        bool t0_ple_async = false;

        if (try_ngram_draft(max_allowed_draft, draft_ids)) {
          draft_source = DraftSource::NGRAM;
        } else if (can_use_mtp_gear && !in_dflash_turbo) {
          // Overlap t0's PLE fetch with the ~7.5 ms GPU blk.40 MTP draft command buffer!
          PleTokenKey t0_key{t0, prev1, prev2};
          impl_->ple_accel.start_async_fill(&t0_key, 1u, ple_base);
          t0_ple_async = true;

          // Gear 1 (General-Purpose Base Gear): Native blk.40 MTP (1-token draft, M=2 via enc_mat_m2 + Grouped MoE!)
          id<MTLCommandBuffer> cb_mtp = [impl_->queue commandBuffer];
          id<MTLComputeCommandEncoder> enc_mtp = [cb_mtp computeCommandEncoder];
          [enc_mtp setBuffer:impl_->b_trap offset:0 atIndex:30];
          const uint32_t slot = pending_mtp_count; // preserve pending_mtp_h[0..slot-1] before commit!
          encode_flush_pending_mtp(enc_mtp, false, 0, 0);
          if (pos >= 1u && impl_->active_last_res_hc.size() == 8192u) {
            float* dst = static_cast<float*>(impl_->b_mtp_pending_h.contents) + size_t(slot) * 8192u;
            std::memcpy(dst, impl_->active_last_res_hc.data(), 8192u * sizeof(float));
            impl_->encode_mtp_step(enc_mtp, impl_->b_mtp_pending_h,
                                   NSUInteger(slot) * 8192u * sizeof(float),
                                   static_cast<uint32_t>(t0), pos - 1u, true);
            mtp_prev_synced = true;
          }
          [enc_mtp endEncoding];
          [cb_mtp commit];
          [cb_mtp waitUntilCompleted];
          if ([cb_mtp status] == MTLCommandBufferStatusError) {
            impl_->ple_accel.wait_async();
            err = "Qwen4 Metal MTP draft error";
            return false;
          }
          if (!impl_->finish_kv(0, 0, 0, err)) return false;
          draft_ids.push_back(static_cast<int32_t>(argmax_ptr[0]));
          draft_source = DraftSource::MTP;
        } else {
          // Overlap t0's PLE fetch with the ~7.6 ms GPU DFlash2 block-diffusion draft!
          PleTokenKey t0_key{t0, prev1, prev2};
          impl_->ple_accel.start_async_fill(&t0_key, 1u, ple_base);
          t0_ple_async = true;

          // Gear 2 (High-Certainty Turbo / Sampling Gear): DFlash2 parallel block-diffusion draft
          const float draft_temp = (params.temperature > 1e-5f) ? params.temperature : 0.0f;
          if (!impl_->dflash->draft(impl_->b_dflash_taps, 0,
                                    pending_inject_start, pending_inject_count,
                                    t0, pos, eff_n_draft, draft_temp, &rng,
                                    draft_ids, (params.temperature > 1e-5f) ? &draft_q : nullptr,
                                    err)) {
            impl_->ple_accel.wait_async();
            return false;
          }
          pending_inject_count = 0u;
        }

        // Defensive fallback if drafter returned 0 tokens
        if (draft_ids.empty()) {
          if (t0_ple_async) {
            impl_->ple_accel.wait_async();
          } else {
            impl_->fill_ple_slot(t0, prev1, prev2, ple_base);
          }
          id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setBuffer:impl_->b_trap offset:0 atIndex:30];
          if (pending_inject_count > 0u) {
            impl_->dflash->encode_inject(enc, impl_->b_dflash_taps, 0, pending_inject_start, pending_inject_count);
            pending_inject_count = 0u;
          }
          encode_flush_pending_mtp(enc, true, t0, pos);
          if (!impl_->encode_token_step(cb, enc, err, static_cast<uint32_t>(t0), pos, 0, true, fast_gpu_greedy, true)) {
            clear_prefix_cache();
            return false;
          }
          impl_->dflash->encode_inject(enc, impl_->b_dflash_taps, 0, pos, 1u);
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          if ([cb status] == MTLCommandBufferStatusError) { err = "Qwen4 Metal M=1 fallback error"; return false; }
          if (!impl_->finish_kv(pos, 1u, 1u, err)) return false;
          impl_->record_step(1u, 1u);

          const float* h0 = static_cast<const float*>(impl_->b_res_hc.contents);
          impl_->active_seq.push_back(t0);
          impl_->active_last_res_hc.assign(h0, h0 + 8192u);
          prev2 = prev1;
          prev1 = t0;
          pos++;
          mtp_prev_synced = false;
          out_stats.spec_cycles++;
          t0 = fast_gpu_greedy
                   ? static_cast<int32_t>(argmax_ptr[0])
                   : sample_logits_f32(logits_ptr, impl_->vocab_size, params, recent_tokens,
                                       sample_work, sample_cand, rng);
          continue;
        }

        const uint32_t actual_n_draft = std::min<uint32_t>(static_cast<uint32_t>(draft_ids.size()), max_allowed_draft);
        const uint32_t M = 1u + actual_n_draft; // 2 <= M <= 8
        in_tok[0] = t0;
        for (uint32_t i = 0; i < actual_n_draft; ++i) {
          in_tok[1u + i] = draft_ids[i];
        }

        // Fill PLE table rows for all M tokens [in_tok[0 .. M-1]] using sorted QD=8 F_NOCACHE batching
        if (t0_ple_async) {
          impl_->ple_accel.wait_async();
          if (M > 1u) {
            PleTokenKey dkeys[7];
            for (uint32_t m = 1u; m < M; ++m) {
              int32_t p1 = in_tok[m - 1u];
              int32_t p2 = (m == 1u) ? prev1 : in_tok[m - 2u];
              dkeys[m - 1u] = PleTokenKey{in_tok[m], p1, p2};
            }
            impl_->fill_ple_batch(dkeys, M - 1u, ple_base + 2048u);
          }
        } else {
          PleTokenKey all_keys[8];
          for (uint32_t m = 0; m < M; ++m) {
            int32_t p1 = (m == 0u) ? prev1 : in_tok[m - 1u];
            int32_t p2 = (m == 0u) ? prev2 : ((m == 1u) ? prev1 : in_tok[m - 2u]);
            all_keys[m] = PleTokenKey{in_tok[m], p1, p2};
          }
          impl_->fill_ple_batch(all_keys, M, ple_base);
        }

        // M-token target trunk verification.
        // Flush any pending committed DFlash2 taps & MTP KV slots BEFORE trunk overwrites scratch!
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:impl_->b_trap offset:0 atIndex:30];
        if (pending_inject_count > 0u) {
          impl_->dflash->encode_inject(enc, impl_->b_dflash_taps, 0, pending_inject_start, pending_inject_count);
          pending_inject_count = 0u;
        }
        encode_flush_pending_mtp(enc, true, t0, pos);
        if (!impl_->encode_verify_step_mb(cb, enc, err, in_tok, M, pos, fast_gpu_greedy, true)) {
          clear_prefix_cache();
          return false;
        }
        [enc endEncoding];
        [cb commit];

        // While the GPU executes the remaining commands, opportunistically pre-warm
        // up to 24 uncached PLE rows into the 192 MiB direct row cache (aborted instantly on GPU done).
        if (impl_->ple_table_ptr && impl_->ple_mult.size() >= 3u) {
          uint64_t spec_rows[32];
          uint32_t n_spec = 0u;
          const int32_t last_ctx = in_tok[M - 1u];
          // Recent unique context tokens paired as bigrams (heads h=0..7) with last_ctx
          const size_t ctx_len = context_tokens.size();
          const size_t scan_lim = std::min<size_t>(ctx_len, 24u);
          int32_t seen_tok[4] = {-1, -1, -1, -1};
          uint32_t n_seen = 0u;
          for (size_t back = 0u; back < scan_lim && n_seen < 3u && n_spec + 8u <= 24u; ++back) {
            int32_t cand = context_tokens[ctx_len - 1u - back];
            bool dup = false;
            for (uint32_t s = 0u; s < n_seen; ++s) {
              if (seen_tok[s] == cand) { dup = true; break; }
            }
            if (dup) continue;
            seen_tok[n_seen++] = cand;
            for (uint32_t h = 0u; h < 8u && n_spec < 24u; ++h) {
              uint64_t r = impl_->ple_accel.compute_row(cand, last_ctx, -1, h);
              if (!impl_->ple_accel.cache_contains(r)) {
                spec_rows[n_spec++] = r;
              }
            }
          }
          if (n_spec > 0u) {
            impl_->ple_accel.start_async_spec_warm(spec_rows, n_spec);
          }
        }

        [cb waitUntilCompleted];
        impl_->ple_accel.stop_and_wait_async();
        if ([cb status] == MTLCommandBufferStatusError) { err = "Qwen4 Metal M=B verify error"; return false; }

        // Lossless verification: exact greedy (temp <= 1e-5) OR Leviathan-Chen rejection sampling (temp > 1e-5)
        uint32_t k = 0u;
        int32_t next_anchor = 0;
        if (fast_gpu_greedy) {
          for (uint32_t i = 0; i < actual_n_draft; ++i) {
            int32_t target_tok = static_cast<int32_t>(argmax_ptr[i]);
            if (target_tok == draft_ids[i]) {
              ++k;
            } else {
              next_anchor = target_tok;
              break;
            }
          }
          if (k == actual_n_draft) {
            next_anchor = static_cast<int32_t>(argmax_ptr[actual_n_draft]);
          }
        } else if (params.temperature <= 1e-5f) {
          // Greedy with repeat_penalty != 1.0f (100% exact to M=1)
          sim_recent = recent_tokens;
          for (uint32_t i = 0; i < actual_n_draft; ++i) {
            const float* row_logits = logits_ptr + uint64_t(i) * impl_->vocab_size;
            int32_t target_tok = greedy_logits_f32(row_logits, impl_->vocab_size, params, sim_recent, sample_work);
            if (target_tok == draft_ids[i]) {
              if (params.repeat_last_n > 0u) sim_recent.push_back(draft_ids[i]);
              ++k;
            } else {
              next_anchor = target_tok;
              break;
            }
          }
          if (k == actual_n_draft) {
            const float* row_logits = logits_ptr + uint64_t(actual_n_draft) * impl_->vocab_size;
            next_anchor = greedy_logits_f32(row_logits, impl_->vocab_size, params, sim_recent, sample_work);
          }
        } else {
          // Exact Leviathan-Chen rejection sampling (temp > 1e-5f)
          sim_recent = recent_tokens;
          std::uniform_real_distribution<float> u01(0.0f, 1.0f);
          for (uint32_t i = 0; i < actual_n_draft; ++i) {
            const float* row_logits = logits_ptr + uint64_t(i) * impl_->vocab_size;
            build_target_prob_dist(row_logits, impl_->vocab_size, params, sim_recent, sample_work, sample_cand);

            const int32_t d_tok = draft_ids[i];
            float p_d = 0.0f;
            for (const auto& c : sample_cand) {
              if (static_cast<int32_t>(c.second) == d_tok) {
                p_d = c.first;
                break;
              }
            }
            const bool use_point_mass_q = (draft_source != DraftSource::DFLASH) || (i >= draft_q.size());
            const float q_d = use_point_mass_q ? 1.0f : draft_q[i].prob_of(d_tok);
            const float alpha = std::min(1.0f, p_d / std::max(q_d, 1e-12f));
            if (u01(rng) < alpha) {
              if (params.repeat_penalty != 1.0f && params.repeat_last_n > 0u) sim_recent.push_back(d_tok);
              ++k;
            } else {
              // Sample correction token from normalized residual r(x) = max(0, p(x) - q(x))
              res_probs.resize(sample_cand.size());
              float r_sum = 0.0f;
              for (size_t ci = 0; ci < sample_cand.size(); ++ci) {
                const int32_t tid = static_cast<int32_t>(sample_cand[ci].second);
                const float qx = use_point_mass_q ? ((tid == d_tok) ? 1.0f : 0.0f) : draft_q[i].prob_of(tid);
                const float rv = std::max(0.0f, sample_cand[ci].first - qx);
                res_probs[ci] = rv;
                r_sum += rv;
              }
              if (r_sum > 1e-12f) {
                std::uniform_real_distribution<float> rdist(0.0f, r_sum);
                const float r = rdist(rng);
                float acc = 0.0f;
                next_anchor = static_cast<int32_t>(sample_cand.back().second);
                for (size_t ci = 0; ci < sample_cand.size(); ++ci) {
                  acc += res_probs[ci];
                  if (r <= acc) {
                    next_anchor = static_cast<int32_t>(sample_cand[ci].second);
                    break;
                  }
                }
              } else {
                next_anchor = sample_from_dist(sample_cand, rng);
              }
              break;
            }
          }
          if (k == actual_n_draft) {
            const float* row_logits = logits_ptr + uint64_t(actual_n_draft) * impl_->vocab_size;
            build_target_prob_dist(row_logits, impl_->vocab_size, params, sim_recent, sample_work, sample_cand);
            next_anchor = sample_from_dist(sample_cand, rng);
          }
        }

        // Update speculation metrics, EMA adaptive draft length & MTP-First 3-gear controller
        out_stats.spec_cycles++;
        if (draft_source == DraftSource::NGRAM) {
          out_stats.ngram_drafted += actual_n_draft;
          out_stats.ngram_accepted += k;
          if (k == actual_n_draft && actual_n_draft >= 2u) {
            mtp_accept_streak++;
          } else {
            mtp_accept_streak = 0u;
          }
        } else if (draft_source == DraftSource::MTP) {
          out_stats.mtp_drafted += actual_n_draft;
          out_stats.mtp_accepted += k;
          if (k == 1u) {
            mtp_accept_streak++;
            if (allow_dflash_turbo && mtp_accept_streak >= 12u) {
              // Sustained predictable streak -> promote to DFlash2 Turbo (M=5..7)
              in_dflash_turbo = true;
              cur_n_draft = std::min<uint32_t>(4u, max_draft);
              ema_dflash_len = 3.8f;
              mtp_accept_streak = 0u;
              dflash_low_streak = 0u;
            }
          } else {
            mtp_accept_streak = 0u;
          }
        } else {
          out_stats.dflash_drafted += actual_n_draft;
          out_stats.dflash_accepted += k;
          const float cyc_len = 1.0f + static_cast<float>(k);
          ema_dflash_len = 0.65f * ema_dflash_len + 0.35f * cyc_len;
          const float acc_ratio = static_cast<float>(k) / static_cast<float>(actual_n_draft);
          ema_acc = 0.78f * ema_acc + 0.22f * acc_ratio;
          if (can_use_mtp_gear) {
            if (k + 1u >= actual_n_draft && cur_n_draft < max_draft) {
              cur_n_draft++;
            } else if (k <= 2u && cur_n_draft > std::min<uint32_t>(4u, max_draft)) {
              cur_n_draft--;
            }
            if (k <= 1u) {
              dflash_low_streak++;
            } else {
              dflash_low_streak = 0u;
            }
            if (dflash_low_streak >= 2u || ema_dflash_len < 3.65f) {
              in_dflash_turbo = false;
              mtp_accept_streak = 0u;
              dflash_low_streak = 0u;
            }
          } else {
            if (ema_acc > 0.60f && cur_n_draft < max_draft) {
              cur_n_draft++;
            } else if (ema_acc < 0.45f && cur_n_draft > std::min<uint32_t>(2u, max_draft)) {
              cur_n_draft--;
            }
          }
        }

        // Emit accepted draft tokens [0 .. k-1] and determine exact committed count commit_A
        uint32_t commit_A = 1u; // in_tok[0] = t0 was already emitted
        bool stop_loop = false;
        for (uint32_t i = 0; i < k; ++i) {
          const int32_t dtok = draft_ids[i];
          if (impl_->tok.is_eos(dtok)) {
            stop_loop = true;
            break;
          }
          if (is_cancelled()) {
            out_stats.cancelled = true;
            stop_loop = true;
            break;
          }
          out_stats.generated_tokens++;
          if (params.repeat_penalty != 1.0f && params.repeat_last_n > 0u) {
            recent_tokens.push_back(dtok);
          }
          context_tokens.push_back(dtok);
          std::string piece_d = impl_->tok.decode_token(dtok, true);
          if (on_token && !on_token(dtok, piece_d)) {
            stop_loop = true;
            break;
          }
          commit_A = 1u + i + 1u;
          if (out_stats.generated_tokens >= params.max_tokens) {
            stop_loop = true;
            break;
          }
        }

        if (!impl_->finish_kv(pos, commit_A, M, err)) return false;
        impl_->record_step(commit_A, M);
        // Queue intermediate committed trunk hidden states [pos .. pos + commit_A - 2] for MTP KV sync
        if (impl_->mtp.loaded && impl_->b_mtp_pending_h && commit_A >= 2u) {
          float* dst_h = static_cast<float*>(impl_->b_mtp_pending_h.contents);
          const float* src_h = static_cast<const float*>(impl_->b_res_hc.contents);
          std::memcpy(dst_h, src_h, size_t(commit_A - 1u) * 8192u * sizeof(float));
          for (uint32_t m = 0u; m + 1u < commit_A; ++m) {
            pending_mtp_pos[m] = pos + m;
            pending_mtp_tok[m] = static_cast<uint32_t>(in_tok[m + 1u]);
          }
          pending_mtp_count = commit_A - 1u;
        }

        // O(1) Ring State Advance / Rollback for commit_A committed tokens [pos .. pos + commit_A - 1]
        impl_->cur_db = static_cast<int>((static_cast<uint32_t>(impl_->cur_db) + commit_A) % impl_->num_state_slots);
        const float* h_last = static_cast<const float*>(impl_->b_res_hc.contents) + uint64_t(commit_A - 1u) * 8192u;
        impl_->active_seq.insert(impl_->active_seq.end(), in_tok, in_tok + commit_A);
        impl_->active_last_res_hc.assign(h_last, h_last + 8192u);

        pending_inject_start = pos;
        pending_inject_count = commit_A;
        pos += commit_A;
        mtp_prev_synced = false;

        if (commit_A >= 2u) {
          prev2 = in_tok[commit_A - 2u];
          prev1 = in_tok[commit_A - 1u];
        } else {
          prev2 = prev1;
          prev1 = in_tok[0];
        }

        if (stop_loop) break;
        t0 = next_anchor;
      }

      // Flush any pending committed target taps & MTP KV slots before returning
      // so Hybrid Prefix State Cache hits on the next turn have 100% synced DFlash2 & MTP KV!
      if (pending_inject_count > 0u || (impl_->mtp.loaded && pending_mtp_count > 0u)) {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:impl_->b_trap offset:0 atIndex:30];
        if (pending_inject_count > 0u) {
          impl_->dflash->encode_inject(enc, impl_->b_dflash_taps, 0, pending_inject_start, pending_inject_count);
          pending_inject_count = 0u;
        }
        encode_flush_pending_mtp(enc, false, 0, 0);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) { err = "Qwen4 Metal DFlash2 flush error"; return false; }
        if (!impl_->finish_kv(0, 0, 0, err)) return false;
      }
    } else if (!use_mtp_decode) {
      impl_->dflash_kv_synced = false;
      // ---- Standard M=1 Single-Command-Buffer Decode Loop (Sampling or MTP-off) ----
      for (uint32_t step = 0; step < params.max_tokens; ++step) {
        if (is_cancelled()) { out_stats.cancelled = true; break; }
        if (impl_->tok.is_eos(t0)) break;
        out_stats.generated_tokens++;
        if (params.repeat_penalty != 1.0f && params.repeat_last_n > 0u) {
          recent_tokens.push_back(t0);
        }
        std::string piece = impl_->tok.decode_token(t0, true);
        if (on_token && !on_token(t0, piece)) break;

        if (step + 1u >= params.max_tokens || pos >= impl_->max_seq) break;
        if (is_cancelled()) { out_stats.cancelled = true; break; }

        impl_->fill_ple_slot(t0, prev1, prev2, ple_base);
        prev2 = prev1;
        prev1 = t0;

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:impl_->b_trap offset:0 atIndex:30];
        if (impl_->mtp.loaded) {
          // Keep blk.40 MTP KV cache in sync for future greedy turns hitting active_seq!
          impl_->encode_mtp_step(enc, 0, static_cast<uint32_t>(t0), pos - 1u, false);
        }
        if (!impl_->encode_token_step(cb, enc, err, static_cast<uint32_t>(t0), pos, 0, true, fast_gpu_greedy)) {
          clear_prefix_cache();
          return false;
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) { err = "Qwen4 Metal decode error"; return false; }
        if (!impl_->finish_kv(pos, 1u, 1u, err)) return false;
        impl_->record_step(1u, 1u);

        const float* h0 = static_cast<const float*>(impl_->b_res_hc.contents);
        impl_->active_seq.push_back(t0);
        impl_->active_last_res_hc.assign(h0, h0 + 8192u);
        pos++;
        t0 = fast_gpu_greedy
                 ? static_cast<int32_t>(argmax_ptr[0])
                 : sample_logits_f32(logits_ptr, impl_->vocab_size, params, recent_tokens,
                                     sample_work, sample_cand, rng);
      }
    } else {
      impl_->dflash_kv_synced = false;
      // ---- Fused Native blk.40 MTP Speculative Decode Loop (100% Bit-Exact Greedy!) ----
      auto run_mtp_draft = [&](NSUInteger h_off, int32_t tok, uint32_t mpos,
                               bool update_prev, NSUInteger prev_h_off, int32_t prev_tok, uint32_t prev_pos) -> int32_t {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:impl_->b_trap offset:0 atIndex:30];
        if (update_prev) {
          impl_->encode_mtp_step(enc, prev_h_off, static_cast<uint32_t>(prev_tok), prev_pos, false);
        }
        impl_->encode_mtp_step(enc, h_off, static_cast<uint32_t>(tok), mpos, true);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { err = "Qwen4 MTP draft failed"; return -1; }
        if (!impl_->finish_kv(0, 0, 0, err)) return -1;
        return static_cast<int32_t>(argmax_ptr[0]);
      };
      auto sync_mtp_kv_only = [&](NSUInteger h_off, int32_t tok, uint32_t mpos) {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:impl_->b_trap offset:0 atIndex:30];
        impl_->encode_mtp_step(enc, h_off, static_cast<uint32_t>(tok), mpos, false);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { err = "Qwen4 MTP sync failed"; return false; }
        return impl_->finish_kv(0, 0, 0, err);
      };

      int32_t d1 = 0;
      if (!impl_->tok.is_eos(t0) && params.max_tokens > 1u && pos + 1u < impl_->max_seq && !is_cancelled()) {
        d1 = run_mtp_draft(0, t0, pos - 1u, false, 0, 0, 0);
        if (d1 < 0) return false;
      }

      while (out_stats.generated_tokens < params.max_tokens) {
        if (is_cancelled()) { out_stats.cancelled = true; break; }
        if (impl_->tok.is_eos(t0)) break;
        out_stats.generated_tokens++;
        std::string piece0 = impl_->tok.decode_token(t0, true);
        if (on_token && !on_token(t0, piece0)) break;
        if (out_stats.generated_tokens >= params.max_tokens || pos + 1u >= impl_->max_seq) break;
        if (is_cancelled()) { out_stats.cancelled = true; break; }

        // Prepare PLE for both [t0 @ pos, d1 @ pos+1] in a single sorted QD=8 batch
        PleTokenKey m2_keys[2] = {{t0, prev1, prev2}, {d1, t0, prev1}};
        impl_->fill_ple_batch(m2_keys, 2u, ple_base);

        // Single-weight-read M=2 trunk verification!
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:impl_->b_trap offset:0 atIndex:30];
        if (!impl_->encode_dual_step(cb, enc, err, static_cast<uint32_t>(t0), static_cast<uint32_t>(d1), pos)) {
          clear_prefix_cache();
          return false;
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) { err = "Qwen4 Metal M=2 verify error"; return false; }

        int32_t v0 = static_cast<int32_t>(argmax_ptr[0]); // True greedy token after t0
        int32_t v1 = static_cast<int32_t>(argmax_ptr[1]); // True greedy token after d1
        out_stats.spec_cycles++;
        out_stats.mtp_drafted++;

        if (!impl_->finish_kv(pos, v0 == d1 ? 2u : 1u, 2u, err)) return false;
        impl_->record_step(v0 == d1 ? 2u : 1u, 2u);
        if (v0 == d1) {
          // ACCEPTED!! Both t0 and d1 are committed in state[cur_db]!
          out_stats.mtp_accepted++;
          const float* h1 = static_cast<const float*>(impl_->b_res_hc.contents) + 8192u;
          impl_->active_seq.push_back(t0);
          impl_->active_seq.push_back(d1);
          impl_->active_last_res_hc.assign(h1, h1 + 8192u);

          if (impl_->tok.is_eos(d1)) {
            if (!sync_mtp_kv_only(0, d1, pos)) return false;
            break;
          }
          if (is_cancelled()) {
            out_stats.cancelled = true;
            if (!sync_mtp_kv_only(0, d1, pos)) return false;
            break;
          }
          out_stats.generated_tokens++;
          std::string piece1 = impl_->tok.decode_token(d1, true);
          if (on_token && !on_token(d1, piece1)) {
            if (!sync_mtp_kv_only(0, d1, pos)) return false;
            break;
          }
          if (out_stats.generated_tokens >= params.max_tokens || pos + 2u >= impl_->max_seq) {
            if (!sync_mtp_kv_only(0, d1, pos)) return false;
            break;
          }
          if (is_cancelled()) {
            out_stats.cancelled = true;
            if (!sync_mtp_kv_only(0, d1, pos)) return false;
            break;
          }

          // Update MTP KV at pos with (h0, d1) and draft next token at pos+1 with (h1, v1)
          int32_t next_d1 = run_mtp_draft(8192u * sizeof(float), v1, pos + 1u, true, 0, d1, pos);
          if (next_d1 < 0) return false;
          prev2 = t0;
          prev1 = d1;
          t0 = v1;
          d1 = next_d1;
          pos += 2u;
        } else {
          // REJECTED: O(1) zero-copy pointer-swap rollback of DeltaNet & PLE state!
          impl_->cur_db = static_cast<int>((static_cast<uint32_t>(impl_->cur_db) + 1u) % impl_->num_state_slots);
          const float* h0 = static_cast<const float*>(impl_->b_res_hc.contents);
          impl_->active_seq.push_back(t0);
          impl_->active_last_res_hc.assign(h0, h0 + 8192u);

          if (impl_->tok.is_eos(v0)) break;
          if (is_cancelled()) { out_stats.cancelled = true; break; }
          int32_t next_d1 = run_mtp_draft(0, v0, pos, false, 0, 0, 0);
          if (next_d1 < 0) return false;
          prev2 = prev1;
          prev1 = t0;
          t0 = v0;
          d1 = next_d1;
          pos += 1u;
        }
      }
    }

    auto td1 = std::chrono::steady_clock::now();
    out_stats.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    return true;
  }
}

const uint8_t* Qwen4Engine::mapped_base() const {
  return impl_ ? impl_->gguf.mapped_base() : nullptr;
}

uint64_t Qwen4Engine::mapped_size() const {
  return impl_ ? impl_->gguf.file_size() : 0u;
}

}  // namespace mdock

#ifdef MD_QWEN4_ROUTING_TEST
#include <cassert>

// Standalone synthetic GPU test. No model, profile, or user data is opened.
int main() {
  @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    NSError* error = nil;
    auto src = [NSString stringWithContentsOfFile:@"engine/metal/md_qwen4_kernels.metal"
                                        encoding:NSUTF8StringEncoding error:&error];
    auto lib = [device newLibraryWithSource:src options:nil error:&error];
    if (!lib) { NSLog(@"%@", error); return 1; }
    auto pipeline = [&](NSString* name) {
      auto fn = [lib newFunctionWithName:name];
      auto state = [device newComputePipelineStateWithFunction:fn error:nil];
      assert(state);
      return state;
    };
    auto buffer = [&](NSUInteger bytes) {
      return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    };
    std::printf("Metal device: %s\n", device.name.UTF8String);
    double max_mpp = 0, max_pool = 0, max_hot = 0;
    auto compare = [](double got, double expected, double& peak) {
      const double diff = std::abs(got - expected);
      if (!(diff < 1e-3)) {
        std::fprintf(stderr, "GPU %.9g CPU %.9g abs error %.9g\n", got, expected, diff);
        std::abort();
      }
      peak = std::max(peak, diff);
    };
    // Compare every output, including partial tiles, to the independent GGML CPU reader.
    {
      using namespace mdock;
      auto opts = [MTLCompileOptions new];
      opts.languageVersion = (MTLLanguageVersion)(4 << 16);
      auto mpp = [device newLibraryWithSource:[@"#define Q4E_MPP 1\n" stringByAppendingString:src]
                                      options:opts error:&error];
      if (!mpp) { NSLog(@"%@", error); return 1; }
      constexpr uint32_t N = 131, K = 512, B = 35;
      auto in = buffer(B * K * 4), out = buffer(B * N * 4), stop = buffer(sizeof(ExpertTrapState));
      auto* input = static_cast<float*>(in.contents);
      std::mt19937 rng(42);
      for (uint32_t i = 0; i < B * K; ++i) input[i] = (int(rng() % 101) - 50) / 79.f;
      for (auto type : {GgmlType::Q4_1, GgmlType::Q5_1, GgmlType::Q2_K, GgmlType::Q3_K,
                        GgmlType::IQ4_NL, GgmlType::IQ4_XS, GgmlType::Q4_K, GgmlType::Q6_K,
                        GgmlType::Q5_K, GgmlType::Q8_0, GgmlType::Q4_0}) {
        const bool repack = type == GgmlType::Q4_0; // Exercise the separate Q4_32 nibble layout.
        const auto bytes = ggml_type_byte_size(type);
        auto raw = buffer(N * expert_row_bytes(type, K)), pr = buffer(N * K / 8);
        auto* data = static_cast<uint8_t*>(raw.contents);
        std::vector<float> cpu(N * K);
        uint32_t fmt;
        assert(expert_quant_fmt(type, fmt));
        for (size_t i = 0; i < raw.length; ++i) data[i] = rng() & 255;
        if (repack) {
          auto* scales = static_cast<f16*>(pr.contents);
          for (uint32_t i = 0; i < N * K / 32; ++i) {
            scales[2*i] = f16(0.013f);
            scales[2*i+1] = f16(-0.093f);
          }
          for (uint32_t i = 0; i < N * K; ++i)
            cpu[i] = float(scales[0]) * ((data[i/2] >> (4*(i%2))) & 15) + float(scales[1]);
        } else {
          for (size_t i = 0; i < raw.length; i += bytes) {
            const size_t off = fmt == 11 ? 80 : fmt == 12 ? 108 : fmt == 2 ? 208 : 0;
            const f16 d = f16(0.00073f);
            std::memcpy(data + i + off, &d, 2);
            if (fmt == 0 || fmt == 1 || fmt == 9 || fmt == 10 || fmt == 11)
              std::memcpy(data + i + off + 2, &d, 2);
          }
          assert(ggml_dequantize_row_f32(type, data, cpu.data(), cpu.size()));
        }
        auto check = [&](NSString* name, uint32_t batch, uint32_t width, bool round_x, bool round_w) {
          std::memset(out.contents, 0xff, out.length);
          const bool use_mpp = [name hasPrefix:@"q4e_mpp_"];
          auto fn = [(use_mpp ? mpp : lib) newFunctionWithName:name];
          assert(fn);
          auto state = [device newComputePipelineStateWithFunction:fn error:nil];
          assert(state);
          auto cb = [queue commandBuffer];
          auto enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:state];
          [enc setBuffer:stop offset:0 atIndex:30];
          [enc setBuffer:raw offset:0 atIndex:0];
          const unsigned shift = repack && !use_mpp;
          if (repack) [enc setBuffer:pr offset:0 atIndex:(use_mpp ? 4 : 1)];
          [enc setBuffer:in offset:0 atIndex:1+shift];
          [enc setBuffer:out offset:0 atIndex:2+shift];
          Q4eGemmParams p{N, K, batch, 0.25f, 1u};
          [enc setBytes:&p length:sizeof(p) atIndex:3+shift];
          if (width == 4) [enc setBytes:&fmt length:4 atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((N+width-1)/width, width == 4 ? batch : (batch+31)/32, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          assert(cb.status == MTLCommandBufferStatusCompleted);
          for (unsigned b = 0; b < batch; ++b) for (unsigned n = 0; n < N; ++n) {
            double sum = 0;
            for (unsigned k = 0; k < K; ++k) {
              float a = input[b*K+k], w = cpu[n*K+k];
              sum += double(round_x ? float(f16(a)) : a) * (round_w ? float(f16(w)) : w);
            }
            sum *= p.scale;
            sum /= 1.0 + std::exp(-sum);
            const float got = static_cast<float*>(out.contents)[b*N+n];
            if (use_mpp) compare(got, sum, max_mpp);
            if (!(std::abs(got-sum) < 0.0002 * (1 + std::abs(sum)))) {
              NSLog(@"%@ [%u,%u] %.8g expected %.8g", name, b, n, got, sum);
              std::abort();
            }
          }
        };
        if (fmt >= 9) {
          for (uint32_t batch : {1u, 2u, B}) check(@"q4e_gemm_quant_mb", batch, 4, false, false);
        } else {
          NSString* tag = repack ? @"q4_32" : (@[@"q4k", @"q5k", @"q6k", @"q8_0"])[fmt];
          for (uint32_t width : {32u, 64u}) {
            NSString* prefix = [NSString stringWithFormat:@"q4e_gemm_%@_mma%@", tag, width == 32 ? @"32" : @""];
            check([prefix stringByAppendingString:@"_mb"], B, width, false, false);
            check([prefix stringByAppendingString:@"_fp16act_mb"], B, width, true, false);
            check([prefix stringByAppendingString:@"_fp16smem_mb"], B, width, true, true);
          }
          if (!repack) {
            // One partial hot tile, testing both sides of the 8-column split.
            constexpr unsigned count = 13;
            auto tokens = buffer(count * 4);
            for (unsigned b = 0; b < count; ++b)
              static_cast<unsigned*>(tokens.contents)[b] = (b << 4) | (b % 8);
            const uint32_t tile[] = {(count << 16) | 1u, 0, 0, 0};
            const uint32_t base = 0, mask = 1;
            auto a = buffer(count * 9 * 2048 * 4), y = buffer(a.length);
            auto* ax = static_cast<float*>(a.contents);
            for (unsigned i = 0; i < a.length / 4; ++i) ax[i] = input[i % (K*B)] / 8;
            for (NSString* suffix in @[@"_mb", @"_fp16act_mb", @"_fp16smem_mb"]) {
              for (bool gate_up : {false, true}) {
                NSString* name = [NSString stringWithFormat:@"q4e_moe_%@_%@_mma16%@",
                                  gate_up ? @"gate_up" : @"down", tag, suffix];
                std::memset(y.contents, 0xff, y.length);
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pipeline(name)];
                [enc setBuffer:stop offset:0 atIndex:30];
                [enc setBuffer:a offset:0 atIndex:0];
                const unsigned idx = gate_up ? 5 : 3;
                for (unsigned j = 1; j < idx; ++j) [enc setBuffer:raw offset:0 atIndex:j];
                [enc setBytes:tile length:sizeof(tile) atIndex:idx];
                [enc setBuffer:tokens offset:0 atIndex:idx+1];
                [enc setBuffer:y offset:0 atIndex:idx+2];
                [enc setBytes:&base length:4 atIndex:idx+3];
                [enc setBytes:&mask length:4 atIndex:idx+4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                assert(cb.status == MTLCommandBufferStatusCompleted);
                const unsigned cols = gate_up ? 2048 : 512;
                const bool rx = ![suffix isEqualToString:@"_mb"], rw = [suffix isEqualToString:@"_fp16smem_mb"];
                for (unsigned b = 0; b < count; ++b) {
                  const unsigned slot = b*9 + b%8;
                  for (unsigned r = 0; r < (gate_up ? 32u : 64u); ++r) {
                    double sum = 0;
                    for (unsigned k = 0; k < cols; ++k) {
                      float v = ax[(gate_up ? b : slot)*cols+k], w = cpu[r*cols+k];
                      sum += double(rx ? float(f16(v)) : v) * (rw ? float(f16(w)) : w);
                    }
                    if (gate_up) sum *= sum / (1 + std::exp(-sum));
                    const float got = static_cast<float*>(y.contents)[slot*(gate_up ? 512 : 2048)+r];
                    assert(std::abs(got-sum) < 0.0002 * (1 + std::abs(sum)));
                  }
                }
              }
            }
          }
          if (repack || fmt == 0 || fmt == 2)
            check([@"q4e_mpp_" stringByAppendingString:tag], B, 64, true, true);
        }
      }
    }
    // Nonzero table offset, physical slot 1 and logical key 256. Repeat
    // eight distinct rows so the CPU reference stays small even at B=512.
    for (unsigned seed : {73u, 137u, 251u}) @autoreleasepool {
      using namespace mdock;
      auto entries = buffer(512 * sizeof(SoftExpertEntry));
      auto* map = static_cast<SoftExpertEntry*>(entries.contents) + 256;
      std::mt19937 rng(seed);
      double sample_peak = 0;
      struct Matrix {
        id<MTLBuffer> data;
        std::vector<float> cpu;
      };
      auto matrix = [&](GgmlType type, unsigned k) {
        const size_t bytes = ggml_type_byte_size(type);
        const size_t tile = 8 * expert_row_bytes(type, k);
        const size_t stride = (2048 * 512 / (8*k)) * tile;
        Matrix w{buffer(2 * stride), std::vector<float>(8*k)};
        auto* dst = static_cast<uint8_t*>(w.data.contents) + stride;
        for (size_t i = 0; i < tile; ++i) dst[i] = rng() & 255;
        for (size_t i = 0; i < tile; i += bytes) {
          const unsigned off = type == GgmlType::Q2_K ? 80 : type == GgmlType::Q6_K ? 208 :
                               type == GgmlType::Q3_K ? 108 : 0;
          // Keep dequantized magnitudes comparable across the different codebooks.
          const f16 d = f16(type == GgmlType::Q2_K || type == GgmlType::Q4_1 ||
                            type == GgmlType::Q5_1 ? 0.001f :
                            type == GgmlType::Q8_0 || type == GgmlType::IQ4_NL ||
                            type == GgmlType::Q3_K ? 0.0002f : 0.00001f);
          std::memcpy(dst+i+off, &d, 2);
          if (type == GgmlType::Q4_K || type == GgmlType::Q5_K || type == GgmlType::Q2_K ||
              type == GgmlType::Q4_1 || type == GgmlType::Q5_1)
            std::memcpy(dst+i+off+2, &d, 2);
        }
        assert(ggml_dequantize_row_f32(type, dst, w.cpu.data(), w.cpu.size()));
        for (size_t pos = tile; pos < stride; pos += tile) std::memcpy(dst+pos, dst, tile);
        return w;
      };
      auto shared_w = buffer(2048*512*4);
      std::fill_n(static_cast<float*>(shared_w.contents), 2048*512, 3.f/2048);
      const Matrix cold[] = {matrix(GgmlType::Q2_K, 2048), matrix(GgmlType::Q2_K, 2048),
                             matrix(GgmlType::Q2_K, 512)};
      auto input = buffer(512*2048*4), act = buffer(512*9*512*4), output = buffer(512*9*2048*4);
      auto stop = buffer(sizeof(ExpertTrapState)), sched = buffer(512*9*16);
      auto wt = buffer(512*8*4), sh = buffer(512*4);
      std::fill_n(static_cast<float*>(wt.contents), 512*8, 0.125f);
      std::fill_n(static_cast<float*>(sh.contents), 512, 0.5f);
      auto* values = static_cast<float*>(input.contents);
      for (unsigned i = 0; i < 4*2048; ++i) values[i] = (int(rng()%201)-99)/127.f;
      for (unsigned i = 4*2048; i < 512*2048; ++i) values[i] = values[i%(4*2048)];
      for (auto type : {GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q5_K, GgmlType::Q8_0,
                        GgmlType::Q3_K, GgmlType::IQ4_NL, GgmlType::IQ4_XS, GgmlType::Q4_1,
                        GgmlType::Q5_1}) {
        // Cross the K formats to catch accidental use of gu_fmt in down and vice versa.
        const auto down_type = type == GgmlType::Q4_K ? GgmlType::Q6_K :
                               type == GgmlType::Q6_K ? GgmlType::Q4_K : type;
        uint32_t native_fmt, down_fmt;
        assert(expert_quant_fmt(type, native_fmt) && expert_quant_fmt(down_type, down_fmt));
        const uint32_t params[] = {1, native_fmt, down_fmt, 6, 6};
        const Matrix native[] = {matrix(type, 2048), matrix(type, 2048), matrix(down_type, 512)};
        auto hot_ts = buffer(512*9*4), indirect = buffer(12*4);
        // The empty suffix keeps the original single-token and grouped tests.
        for (NSString* suffix in @[@"", @"_mb", @"_fp16act_mb", @"_fp16smem_mb"]) {
          const bool hot = suffix.length != 0;
          if (hot && native_fmt > 3 && type != GgmlType::Q3_K) continue;
          const bool half_weights = [suffix isEqualToString:@"_fp16smem_mb"];
          const bool half_inputs = half_weights || [suffix isEqualToString:@"_fp16act_mb"];
          auto round_input = [half_inputs](double v) { return half_inputs ? double(f16(v)) : v; };
          double& peak = hot ? sample_peak : max_pool;
          double activation[4][3][8] = {}, expected[4][3][8] = {};
          for (unsigned b = 0; b < 4; ++b) {
            for (unsigned pool = 0; pool < 3; ++pool) {
              auto weight = [&](unsigned which, unsigned i) {
                const float v = pool == 2 ? 3.f/2048 : (pool ? cold : native)[which].cpu[i];
                return half_weights ? float(f16(v)) : v;
              };
              for (unsigned r = 0; r < 8; ++r) {
                double g = 0, u = 0;
                for (unsigned k = 0; k < 2048; ++k) {
                  g += weight(0, r*2048+k) * round_input(values[b*2048+k]);
                  u += weight(1, r*2048+k) * round_input(values[b*2048+k]);
                }
                activation[b][pool][r] = g*u / (1 + std::exp(-g));
              }
              for (unsigned r = 0; r < 8; ++r)
                for (unsigned k = 0; k < 512; ++k)
                  expected[b][pool][r] += weight(2, r*512+k) * round_input(activation[b][pool][k%8]);
            }
          }
          const std::vector<unsigned> batches = hot ? std::vector<unsigned>{16, 33, 512}
                                                    : std::vector<unsigned>{1, 2, 3, 5, 512};
          for (unsigned B : batches) @autoreleasepool {
            if (B == 512 && native_fmt > 3) continue;
            std::memset(act.contents, 0xff, act.length);
            const bool mb = B > 1;
            auto* schedule = static_cast<uint32_t*>(sched.contents);
            std::memset(schedule, 0, sched.length);
            std::memset(output.contents, 0xff, output.length);
            unsigned groups = 0;
            for (unsigned slot = 0; slot < 9; ++slot) {
              const unsigned eid = slot == 7 ? 255 : slot;
              const uint8_t fmt = slot % 2 ? 11 : native_fmt;
              if (slot < 8) map[eid] = {1, uint16_t(slot%2), fmt, uint8_t(slot%2 ? 11 : down_fmt)};
              if (!mb) {
                if (slot < 8) schedule[slot] = eid;
                continue;
              }
              const unsigned tile_size = hot ? 16 : 4;
              for (unsigned b = 0; b < B; b += tile_size) {
                const unsigned count = std::min(tile_size, B-b);
                auto* group = schedule + 4*groups++;
                group[0] = (count << 16) | (slot == 8 ? 0 : eid+1);
                if (hot) {
                  group[1] = slot*B + b;
                  for (unsigned j = 0; j < count; ++j)
                    static_cast<uint32_t*>(hot_ts.contents)[group[1]+j] = ((b+j) << 4) | slot;
                  continue;
                }
                for (unsigned j = 0; j < count; ++j)
                  group[1+j/2] |= (((b+j) << 4) | slot) << (16*(j%2));
              }
            }
            auto cb = [queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            auto gate = hot ? [@"q4e_moe_gate_up_soft_mma16" stringByAppendingString:suffix]
                            : (mb ? @"q4e_moe_gate_up_soft_slc_mb" : @"q4e_moe_gate_up_soft");
            auto down = hot ? [@"q4e_moe_down_soft_mma16" stringByAppendingString:suffix]
                            : (mb ? @"q4e_moe_down_soft_grp_mb" : @"q4e_moe_down_reduce_soft");
            [enc setComputePipelineState:pipeline(gate)];
            [enc setBuffer:stop offset:0 atIndex:30];
            [enc setBuffer:input offset:0 atIndex:0];
            [enc setBuffer:native[0].data offset:0 atIndex:1];
            [enc setBuffer:native[1].data offset:0 atIndex:2];
            [enc setBuffer:shared_w offset:0 atIndex:3];
            [enc setBuffer:shared_w offset:0 atIndex:4];
            [enc setBuffer:sched offset:0 atIndex:5];
            [enc setBuffer:act offset:0 atIndex:6];
            [enc setBytes:params length:sizeof(params) atIndex:7];
            [enc setBuffer:entries offset:256*sizeof(SoftExpertEntry) atIndex:8];
            [enc setBuffer:cold[0].data offset:0 atIndex:9];
            [enc setBuffer:cold[1].data offset:0 atIndex:10];
            const unsigned args[12] = {0,0,0, 0,0,0, 16,groups,1, 32,groups,1};
            std::memcpy(indirect.contents, args, sizeof(args));
            auto dispatch = [&](unsigned index, unsigned width, unsigned height) {
              if (hot && B != 33) {
                [enc dispatchThreadgroupsWithIndirectBuffer:indirect indirectBufferOffset:index*12
                                      threadsPerThreadgroup:MTLSizeMake(128,1,1)];
              } else {
                // Include a zero-count tail tile in the direct dispatch.
                [enc dispatchThreadgroups:MTLSizeMake(hot ? args[index*3] : width, hot ? groups+1 : height, 1)
                    threadsPerThreadgroup:MTLSizeMake(hot ? 128 : 64,1,1)];
              }
            };
            if (hot) [enc setBuffer:hot_ts offset:0 atIndex:11];
            dispatch(2, 128, 9*B);
            [enc setComputePipelineState:pipeline(down)];
            [enc setBuffer:native[2].data offset:0 atIndex:1];
            [enc setBuffer:cold[2].data offset:0 atIndex:9];
            [enc setBuffer:act offset:0 atIndex:0];
            [enc setBuffer:shared_w offset:0 atIndex:2];
            [enc setBuffer:sched offset:0 atIndex:3];
            [enc setBuffer:(hot ? hot_ts : wt) offset:0 atIndex:4];
            [enc setBuffer:sh offset:0 atIndex:5];
            [enc setBuffer:output offset:0 atIndex:6];
            dispatch(3, mb ? 512 : 256, mb ? 9*B : 1);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);
            for (unsigned b = 0; b < B; ++b) {
              double total[8] = {};
              for (unsigned slot = 0; slot < 9; ++slot) {
                const unsigned pool = slot == 8 ? 2 : slot%2;
                const unsigned index = b*9+slot;
                for (unsigned r = 0; r < 8; ++r)
                  total[r] += expected[b%4][pool][r] * (slot == 8 ? 0.5 : 0.125);
                for (unsigned n = 0; n < 512; ++n)
                  compare(static_cast<float*>(act.contents)[index*512+n], activation[b%4][pool][n%8], peak);
                if (mb) for (unsigned n = 0; n < 2048; ++n)
                  compare(static_cast<float*>(output.contents)[index*2048+n], expected[b%4][pool][n%8], peak);
              }
              if (!mb) for (unsigned n = 0; n < 2048; ++n)
                compare(static_cast<float*>(output.contents)[n], total[n%8], peak);
            }
          }
        }
      }
      assert(max_pool < 1e-5);
      max_hot = std::max(max_hot, sample_peak);
      std::printf("Soft-MoE MMA16 seed %u max absolute error %.9g\n", seed, sample_peak);
    }
    std::printf("Soft-MoE MMA16 B=16,33,512 all precisions max absolute error %.9g\n", max_hot);
    std::printf("max absolute error: MPP %.9g, dual pool %.9g\n", max_mpp, max_pool);
    std::puts("Qwen4 quant, mixed precision, MPP and dual-pool GPU parity passed");
    constexpr uint32_t kMaxTestB = 128u;
    auto logits = buffer(kMaxTestB * 256u * 4u), ids = buffer(kMaxTestB * 8u * 4u);
    auto weights = buffer(kMaxTestB * 8u * 4u);
    auto schedule = buffer(9u * kMaxTestB * 16u), hot_tiles = buffer(1024u * 16u);
    auto hot_ts = buffer(9u * kMaxTestB * 4u), indirect = buffer(8u * 3u * 4u);
    auto table = buffer(256u * 4u), obs = buffer(kMaxTestB * 8u * 8u);
    auto trap = buffer(sizeof(mdock::ExpertTrapState)), partial = buffer(kMaxTestB * 9u * 2048u * 4u);
    auto x = buffer(kMaxTestB * 2048u * 4u), router = buffer(256u * 2048u * 4u), shared = buffer(2048u * 4u);
    auto gate = buffer(kMaxTestB * 4u);
    auto* slots = static_cast<int32_t*>(table.contents);
    auto* selected = static_cast<uint32_t*>(ids.contents);
    auto* observations = static_cast<mdock::ExpertStepSlotObs*>(obs.contents);
    auto& t = *static_cast<mdock::ExpertTrapState*>(trap.contents);
    for (uint32_t b = 0; b < kMaxTestB; ++b) {
      static_cast<float*>(x.contents)[2048u * b + b] = 1.f;
      for (uint32_t k = 0; k < 8u; ++k)
        static_cast<float*>(partial.contents)[(9u * b + k) * 2048u] = 3.f;
    }
    // Synthetic QSA transition. Only 496 of the first 512 blocks are
    // resident. The other 16 still belong to the unmasked global selection.
    {
      using namespace mdock;
      auto scores = buffer(4u * 513u * sizeof(float)), map = buffer(513u * sizeof(uint16_t));
      auto sel = buffer(4u * 2056u * sizeof(uint32_t)), want = buffer(4u * 512u * sizeof(uint32_t));
      auto* phys = static_cast<uint16_t*>(map.contents);
      auto* positions = static_cast<uint32_t*>(sel.contents);
      auto* blocks = static_cast<uint32_t*>(want.contents);
      for (uint32_t b = 0; b < 513; ++b) {
        phys[b] = b < 16 ? 512u + b : (b < 32 || b == 512 ? 0xFFFFu : b);
        for (uint32_t m = 0; m < 4; ++m)
          static_cast<float*>(scores.contents)[m * 513 + b] = float(b);
      }
      auto run = [&](NSString* name, uint32_t groups, uint32_t threads, auto bind) {
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipeline(name)];
        [enc setBuffer:trap offset:0 atIndex:30];
        bind(enc);
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
      };
      // Two images, a checkpoint on either side of a span, and a decode tail.
      {
        std::vector<float> pixels(6 * 2048);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = float(i / 2048 + 1);
        std::vector<Qwen4VisionSpan> images{{2, 3, 2, 42, pixels.data()}, {9, 2, 2, 43, pixels.data()}};
        std::string err;
        VisionMetadata meta;
        assert(!validate_vision(images, 12, meta, err));
        auto bad = images;
        bad.back().start_token_pos = 7;
        assert(!validate_vision(bad, 14, meta, err));
        bad.front().nx = UINT32_MAX;
        assert(!validate_vision(bad, 14, meta, err));
        bad.front() = {2, 1, 1, 0, pixels.data()};
        assert(!validate_vision(bad, 14, meta, err));
        assert(validate_vision(images, 14, meta, err));
        VisionMetadata first{meta.front()};
        assert(vision_prefix_matches({}, false, 2, meta, false));
        assert(!vision_prefix_matches({}, false, 3, meta, false));
        assert(vision_prefix_matches(first, false, 8, meta, false));
        assert(!vision_prefix_matches(first, true, 8, meta, false));
        assert(!vision_prefix_matches(first, false, 10, meta, false));
        assert(!vision_prefix_matches(first, false, 8, {}, false));
        std::swap(first[0].nx, first[0].ny);
        assert(!vision_prefix_matches(first, false, 8, meta, false));
        first[0] = meta[0];
        ++first[0].image_hash;
        assert(!vision_prefix_matches(first, false, 8, meta, false));
        std::vector<RopePosition> coords(24);
        assert(build_positions(meta, false, 14, coords) == -5);
        assert(coords[7] == (RopePosition{2, 3, 4, 0}));
        assert(coords[8] == (RopePosition{5, 5, 5, 0}));
        assert(coords[12] == (RopePosition{6, 7, 7, 0}));
        for (int i = 13; i < 24; ++i)
          assert(coords[i] == (RopePosition{i - 5, i - 5, i - 5, 0}));
        assert(build_positions(meta, true, 14, coords) == 0);
        for (int i = 0; i < 24; ++i) assert(coords[i] == (RopePosition{i, i, i, 0}));

        auto rows = buffer(3 * 2048 * 4), slots = buffer(3 * 4), hc = buffer(3 * 8192 * 4);
        auto* row = static_cast<float*>(rows.contents);
        auto* slot = static_cast<int32_t*>(slots.contents);
        assert(stage_vision(images, 7, 3, row, slot));
        assert(slot[0] == 0 && slot[1] == -1 && slot[2] == 1 && row[0] == 6 && row[2048] == 1);
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipeline(@"q4e_vis_override_hc_mb")];
        [enc setBuffer:rows offset:0 atIndex:0];
        [enc setBuffer:slots offset:0 atIndex:1];
        [enc setBuffer:hc offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(16, 3, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
        const auto* res = static_cast<float*>(hc.contents);
        for (int i = 0; i < 8192; ++i)
          assert(res[i] == 6 && res[8192 + i] == 0 && res[16384 + i] == 1);

        auto weights = buffer(8192 * 4), eh = buffer(16384 * 4), token = buffer(2048 * 4);
        std::fill_n(static_cast<float*>(weights.contents), 8192, 1.f);
        for (bool mb : {false, true}) for (bool image : {true, false}) {
          assert(stage_vision(images, image ? 7 : 8, 1, row, slot) == image);
          run(mb ? @"q4e_mtp_prep_mb" : @"q4e_mtp_prep", 1, 256, [&](auto e) {
            const uint32_t fmt = 0;
            const float eps = 1e-6f;
            [e setBuffer:token offset:0 atIndex:0];
            [e setBuffer:hc offset:0 atIndex:1];
            [e setBuffer:weights offset:0 atIndex:2];
            [e setBuffer:weights offset:0 atIndex:3];
            [e setBuffer:eh offset:0 atIndex:4];
            [e setBuffer:token offset:0 atIndex:5];
            [e setBytes:&eps length:sizeof(eps) atIndex:6];
            [e setBuffer:rows offset:0 atIndex:7];
            [e setBuffer:slots offset:0 atIndex:8];
            [e setBytes:&fmt length:sizeof(fmt) atIndex:9];
          });
          for (int i = 0; i < 16384; ++i)
            assert(std::abs(static_cast<float*>(eh.contents)[i] - (!image && i % 4096 < 2048 ? 0.f : 1.f)) < 1e-5f);
        }
      }
      // Physical cell 7 and pooled block 1 rotate at different spatial coordinates.
      {
        auto pos = buffer(8 * sizeof(RopePosition)), ones = buffer(512 * 4);
        auto* coords = static_cast<RopePosition*>(pos.contents);
        coords[4] = {1, 2, 3, 0};
        coords[7] = {2, 4, 5, 0};
        std::fill_n(static_cast<float*>(ones.contents), 512, 1.f);
        auto check = [&](const auto* data, int cell) {
          for (int d = 0; d < 32; ++d) {
            const double angle = coords[cell][d % 3] * std::pow(10000., -d / 32.);
            assert(std::abs(float(data[d]) - (std::cos(angle) - std::sin(angle))) < 0.001);
            assert(std::abs(float(data[d + 32]) - (std::cos(angle) + std::sin(angle))) < 0.001);
          }
          assert(std::abs(float(data[64]) - 1.f) < 0.001);
        };
        for (bool mb : {false, true}) {
          auto query = buffer(512 * 4), keys = buffer(8 * 256 * 2), values = buffer(8 * 256 * 2);
          run(mb ? @"q4e_attn_qknorm_rope_kv_mb" : @"q4e_attn_qknorm_rope_kv", 2, 32,
              [&](auto e) {
            Q4eRopeParams p{1, 1, 256, 64, 7, 8, 10000.f, 1e-6f, 0};
            for (int i = 0; i < 5; ++i) [e setBuffer:ones offset:0 atIndex:i];
            [e setBuffer:query offset:0 atIndex:5];
            [e setBuffer:keys offset:0 atIndex:6];
            [e setBuffer:values offset:0 atIndex:7];
            [e setBytes:&p length:sizeof(p) atIndex:8];
            [e setBuffer:pos offset:0 atIndex:9];
          });
          check(static_cast<f16*>(query.contents), 7);
          check(static_cast<f16*>(keys.contents) + 7 * 256, 7);
          assert(static_cast<f16*>(values.contents)[7 * 256] == 1);
          Q4eIdxParams single{7, 8, 2, 10000.f, 1e-6f};
          Q4eIdxMbParams batch{7, 1, 2, 2, 10000.f, 1e-6f};
          run(mb ? @"q4e_idx_q_norm_rope_mb" : @"q4e_idx_q_norm_rope", 1, 128, [&](auto e) {
            [e setBuffer:ones offset:0 atIndex:0];
            [e setBuffer:ones offset:0 atIndex:1];
            [e setBuffer:query offset:0 atIndex:2];
            if (mb) [e setBytes:&batch length:sizeof(batch) atIndex:3];
            else [e setBytes:&single length:sizeof(single) atIndex:3];
            [e setBuffer:pos offset:0 atIndex:4];
          });
          check(static_cast<float*>(query.contents), 7);
          auto raw = buffer(8 * 128 * 2), pool = buffer(2 * 128 * 2);
          std::fill_n(static_cast<f16*>(raw.contents), 8 * 128, f16(1));
          batch.start_pos = 1;
          run(mb ? @"q4e_idx_k_pool_mb" : @"q4e_idx_k_store_pool", 1, 128, [&](auto e) {
            int i = 0;
            if (!mb) { [e setBuffer:ones offset:0 atIndex:0]; ++i; }
            [e setBuffer:ones offset:0 atIndex:i];
            [e setBuffer:raw offset:0 atIndex:i+1];
            [e setBuffer:pool offset:0 atIndex:i+2];
            if (mb) [e setBytes:&batch length:sizeof(batch) atIndex:3];
            else [e setBytes:&single length:sizeof(single) atIndex:4];
            [e setBuffer:pos offset:0 atIndex:i+4];
          });
          check(static_cast<f16*>(pool.contents) + 128, 4);
        }
        std::puts("Qwen4 vision prefix, grid, HC, MTP and six IMRoPE kernels passed");
      }
      for (uint32_t mode : {0u, 1u, 2u}) {
        const bool mb = mode != 0;
        run(mb ? @"q4e_idx_topk_select_tiered_mb" : @"q4e_idx_topk_select_tiered",
            mb ? 4 : 1, 256, [&](id<MTLComputeCommandEncoder> enc) {
          Q4eIdxParams single{2048, 2049, 512, 0, 0, 1023, 2048, 1};
          Q4eIdxMbParams batch{2048, 4, 513, 513, 0, 0, 1023, 2048, mode};
          [enc setBuffer:scores offset:0 atIndex:0];
          [enc setBuffer:sel offset:0 atIndex:1];
          if (mb) [enc setBytes:&batch length:sizeof(batch) atIndex:2];
          else [enc setBytes:&single length:sizeof(single) atIndex:2];
          [enc setBuffer:map offset:0 atIndex:3];
          [enc setBuffer:want offset:0 atIndex:4];
        });
        for (uint32_t m = 0; m < (mb ? 4u : 1u); ++m) {
          if (mode != 2u) {
            std::bitset<4160> actual;
            auto* row = positions + 2056 * m;
            for (uint32_t i = 0; i < 2052; ++i) {
              if (i >= 496 * 4 + m + 1) { assert(row[i] == UINT32_MAX); continue; }
              assert(row[i] < actual.size() && !actual[row[i]]);
              actual.set(row[i]);
            }
            for (uint32_t i = 0; i < actual.size(); ++i)
              assert(actual[i] == (i <= m || (i >= 128 && i < 2112)));
          }
          if (mode == 1 && m != 3) continue;
          auto* w = blocks + (mode == 2 ? m * 512 : 0);
          std::sort(w, w + 512);
          for (uint32_t i = 0; i < 512; ++i) assert(w[i] == i + (m == 3));
        }
      }
      auto k = buffer(2 * 4160 * 256 * sizeof(f16)), v = buffer(k.length);
      auto q = buffer(4096 * sizeof(f16)), qfull = buffer(8192 * sizeof(float));
      auto out = buffer(4096 * sizeof(float));
      std::fill_n(static_cast<f16*>(v.contents), v.length / 2, f16(2));
      run(@"q4e_flash_prefill_d256_qsa_mb", 1, 256, [&](id<MTLComputeCommandEncoder> enc) {
        Q4eAttnParams p{16, 2, 256, 2048, 4160, 1, 1.f / 16};
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:k offset:0 atIndex:1];
        [enc setBuffer:v offset:0 atIndex:2];
        [enc setBuffer:qfull offset:0 atIndex:3];
        [enc setBuffer:sel offset:0 atIndex:4];
        [enc setBuffer:out offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
      });
      for (uint32_t i = 0; i < 2048; ++i)
        assert(std::abs(static_cast<float*>(out.contents)[i] - 1.f) < 1e-5f);
      auto ml = buffer(16 * 2 * sizeof(float));
      run(@"q4e_flash_decode_d256_qsa", 1, 256, [&](id<MTLComputeCommandEncoder> enc) {
        Q4eAttnParams p{16, 2, 256, 2049, 4160, 1, 1.f / 16};
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:k offset:0 atIndex:1];
        [enc setBuffer:v offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBuffer:ml offset:0 atIndex:4];
        [enc setBuffer:sel offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
      });
      for (uint32_t h = 0; h < 8; ++h) {
        assert(static_cast<float*>(ml.contents)[2 * h + 1] == 1985.f);
        assert(static_cast<float*>(out.contents)[256 * h] == 3970.f);
      }
      auto input = buffer(512 * sizeof(float)), norm = buffer(256 * sizeof(float));
      std::fill_n(static_cast<float*>(norm.contents), 256, 1.f);
      for (uint32_t pos : {0u, 2048u}) {
        std::fill_n(static_cast<float*>(input.contents), 512, pos ? 5.f : 3.f);
        run(pos ? @"q4e_attn_qknorm_rope_kv_mb" : @"q4e_attn_qknorm_rope_kv", 2, 32,
            [&](id<MTLComputeCommandEncoder> enc) {
          Q4eRopeParams p{0, 2, 256, 64, pos, 4160, 1e7f, 1e-6f, 1};
          [enc setBuffer:qfull offset:0 atIndex:0];
          [enc setBuffer:input offset:0 atIndex:1];
          [enc setBuffer:input offset:0 atIndex:2];
          [enc setBuffer:norm offset:0 atIndex:3];
          [enc setBuffer:norm offset:0 atIndex:4];
          [enc setBuffer:q offset:0 atIndex:5];
          [enc setBuffer:k offset:0 atIndex:6];
          [enc setBuffer:v offset:0 atIndex:7];
          [enc setBytes:&p length:sizeof(p) atIndex:8];
        });
        for (uint32_t h = 0; h < 2; ++h) {
          auto* values = static_cast<f16*>(v.contents) + h * 4160u * 256u;
          auto* keys = static_cast<f16*>(k.contents) + h * 4160u * 256u;
          for (uint32_t d = 0; d < 256; ++d) {
            assert(values[d] == (pos ? 5.f : 3.f) && values[2048 * 256 + d] == 3.f);
            assert(std::abs(float(keys[2048 * 256 + d]) - 1.f) < 0.002f);
          }
        }
      }
      auto raw = buffer(1024 * 128 * sizeof(f16));
      run(@"q4e_idx_k_store_mb", 1, 128, [&](id<MTLComputeCommandEncoder> enc) {
        Q4eIdxMbParams p{1024, 1, 0, 0, 0, 0, 1023};
        [enc setBuffer:input offset:0 atIndex:0];
        [enc setBuffer:raw offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
      });
      for (uint32_t i = 0; i < 128; ++i) assert(static_cast<f16*>(raw.contents)[i] == 5.f);
      std::puts("Qwen4 tiered QSA selection, sentinel attention and ring writes passed");
    }
    auto saliency = pipeline(@"q4e_moe_saliency");
    uint32_t cases = 0u;
    for (uint32_t batch : {1u, 2u, 8u, 64u, 128u}) {
      auto top = pipeline(batch == 1u ? @"q4e_moe_router_topk" : @"q4e_moe_topk_mb");
      auto logit = pipeline(batch == 1u ? @"q4e_moe_router_logits" : @"q4e_moe_logits_mb");
      const uint32_t hot_enable = (batch >= 16u) ? 1u : 0u;
      const uint32_t hot_thresh = 3u;
      for (uint32_t width : {8u, 13u, 128u, 256u}) {
        // Wide layers with batch>=32 exercise up to 256 unique experts & 128 missing experts per trap!
        const uint32_t unique = width >= 64u ? std::min<uint32_t>(width, 8u * batch) : 8u;
        const uint32_t group_cnt = unique / 8u;
        std::memset(router.contents, 0, 256u * 2048u * 4u);
        for (uint32_t e = 0; e < width; ++e)
          for (uint32_t b = 0; b < batch; ++b)
            static_cast<float*>(router.contents)[2048u * e + b] =
                (e / 8u == (b % group_cnt)) ? 1.f : 0.f;
        std::fill_n(static_cast<float*>(logits.contents), kMaxTestB * 256u, 100.f);
        std::vector<uint32_t> expected_sched(9u * kMaxTestB * 4u, 0u);
        std::vector<uint32_t> expected_hot(1024u * 4u, 0u);
        std::array<uint32_t, 24> expected_ind{};
        for (bool miss : {false, true}) {
          for (uint32_t i = 0; i < 256u; ++i) slots[i] = 500 - int32_t(i);
          std::vector<uint32_t> expected_missing;
          if (miss) {
            if (unique > 64u) {
              // Mark every even expert missing (64 missing for width=128, 128 missing for width=256!)
              for (uint32_t e = 0; e < unique; e += 2u) {
                slots[e] = -1;
                expected_missing.push_back(e);
              }
            } else {
              slots[3] = -1;
              expected_missing.push_back(3u);
            }
          }
          t = {};
          auto cb = [queue commandBuffer];
          auto enc = [cb computeCommandEncoder];
          [enc setBuffer:trap offset:0 atIndex:30];
          [enc setComputePipelineState:logit];
          [enc setBuffer:x offset:0 atIndex:0];
          [enc setBuffer:router offset:0 atIndex:1];
          [enc setBuffer:shared offset:0 atIndex:2];
          [enc setBuffer:logits offset:0 atIndex:3];
          [enc setBuffer:gate offset:0 atIndex:4];
          [enc setBytes:&width length:4 atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((width + 7u) / 8u + 1u, batch, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc setComputePipelineState:top];
          [enc setBuffer:logits offset:0 atIndex:0];
          [enc setBuffer:ids offset:0 atIndex:1];
          [enc setBuffer:weights offset:0 atIndex:2];
          [enc setBuffer:schedule offset:0 atIndex:3];
          [enc setBytes:&batch length:4 atIndex:4];
          [enc setBytes:&width length:4 atIndex:5];
          [enc setBuffer:table offset:0 atIndex:6];
          [enc setBuffer:obs offset:0 atIndex:8];
          if (batch > 1u) {
            [enc setBuffer:hot_tiles offset:0 atIndex:9];
            [enc setBuffer:hot_ts offset:0 atIndex:10];
            [enc setBytes:&hot_enable length:4 atIndex:11];
            [enc setBuffer:indirect offset:0 atIndex:12];
            [enc setBytes:&hot_thresh length:4 atIndex:13];
          }
          const NSUInteger top_tg = (batch == 1u) ? 32u : 256u;
          for (uint32_t layer = 4u; layer <= (miss ? 5u : 4u); ++layer) {
            [enc setBytes:&layer length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(top_tg, 1, 1)];
          }
          [enc setComputePipelineState:saliency];
          [enc setBuffer:partial offset:0 atIndex:0];
          [enc setBuffer:obs offset:0 atIndex:1];
          [enc dispatchThreadgroups:MTLSizeMake(batch * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          assert(cb.status == MTLCommandBufferStatusCompleted && t.tripped == uint32_t(miss));
          assert(static_cast<float*>(gate.contents)[batch - 1u] == 0.5f);
          const size_t sched_bytes = (hot_enable ? 256u : (9u * batch)) * 16u;
          if (miss) {
            assert(t.miss_layer == 4u && t.batch_size == batch && t.required_count == unique);
            assert(t.missing_count == expected_missing.size());
            for (uint32_t i = 0; i < unique; ++i) assert(t.required_ids[i] == i);
            for (size_t i = 0; i < expected_missing.size(); ++i) assert(t.missing_ids[i] == expected_missing[i]);
            std::string err;
            for (uint32_t e : expected_missing) slots[e] = 500 - int32_t(e);
            assert(mdock::remap_experts(batch, width, slots, 501u, selected,
                                        static_cast<uint32_t*>(schedule.contents), err,
                                        hot_enable ? static_cast<uint32_t*>(hot_tiles.contents) : nullptr,
                                        hot_enable ? static_cast<uint32_t*>(indirect.contents) : nullptr,
                                        hot_thresh));
            if (batch > 1u) {
              const uint32_t n_cold_slots = hot_enable ? 256u : (9u * batch);
              const auto* act_s = static_cast<const uint32_t*>(schedule.contents);
              std::vector<std::pair<uint32_t, uint32_t>> exp_pairs, act_pairs;
              for (uint32_t i = 0; i < n_cold_slots; ++i) {
                assert(act_s[4u * i] == expected_sched[4u * i]);
                const uint32_t cnt = act_s[4u * i] >> 16;
                const uint32_t key = act_s[4u * i] & 0xFFFFu;
                if (cnt == 0u) continue;
                auto push_grp = [&](const uint32_t* g, std::vector<std::pair<uint32_t, uint32_t>>& dst) {
                  if (cnt > 0u) dst.emplace_back(key, g[1] & 0xFFFFu);
                  if (cnt > 1u) dst.emplace_back(key, g[1] >> 16);
                  if (cnt > 2u) dst.emplace_back(key, g[2] & 0xFFFFu);
                  if (cnt > 3u) dst.emplace_back(key, g[2] >> 16);
                };
                push_grp(expected_sched.data() + 4u * i, exp_pairs);
                push_grp(act_s + 4u * i, act_pairs);
              }
              std::sort(exp_pairs.begin(), exp_pairs.end());
              std::sort(act_pairs.begin(), act_pairs.end());
              assert(act_pairs == exp_pairs);
              if (hot_enable) {
                const auto* act_h = static_cast<const uint32_t*>(hot_tiles.contents);
                for (uint32_t i = 0; i < 1024u; ++i) {
                  assert(act_h[4u * i] == expected_hot[4u * i]);
                  assert(act_h[4u * i + 1u] == expected_hot[4u * i + 1u]);
                }
                assert(!std::memcmp(expected_ind.data(), indirect.contents, 24u * 4u));
              }
            }
          } else if (batch > 1u) {
            std::memcpy(expected_sched.data(), schedule.contents, sched_bytes);
            if (hot_enable) {
              std::memcpy(expected_hot.data(), hot_tiles.contents, 1024u * 16u);
              std::memcpy(expected_ind.data(), indirect.contents, 24u * 4u);
            }
          }
          for (uint32_t i = 0; i < batch * 8u; ++i) {
            assert(observations[i].logical_eid == i % unique);
            assert(selected[i] == 500u - i % unique);
            assert(observations[i].saliency == (miss ? 0.125f : 0.375f));
          }
          ++cases;
        }
      }
    }
    // Also verify hardware-aware recommended_qwen4_max_seq_len() clamping & env override!
    unsetenv("MAKO_MAX_SEQ_LEN");
    assert(mdock::recommended_qwen4_max_seq_len(8ULL << 30) == 8192u);
    assert(mdock::recommended_qwen4_max_seq_len(16ULL << 30) == 16384u);
    setenv("MAKO_MAX_SEQ_LEN", "49152", 1);
    assert(mdock::recommended_qwen4_max_seq_len(8ULL << 30) == 49152u);
    setenv("MAKO_MAX_SEQ_LEN", "999999", 1);
    assert(mdock::recommended_qwen4_max_seq_len() == 262144u);
    setenv("MAKO_MAX_SEQ_LEN", "256", 1);
    assert(mdock::recommended_qwen4_max_seq_len() == 1024u);
    unsetenv("MAKO_MAX_SEQ_LEN");
    std::printf("Qwen4 Metal routing + wide-trap + max_seq_len: %u cases passed\n", cases);
  }
}
#endif
