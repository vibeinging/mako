#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mdock {

enum class FlashKvMode : uint8_t {
  AUTO = 0,
  FULL = 1,
  FLASH_KV = 2,
};

enum class FlashKvQuant : uint8_t {
  FP16 = 0,
  Q8_0 = 1,
};

inline const char* flash_kv_mode_name(FlashKvMode m) {
  switch (m) {
    case FlashKvMode::AUTO:     return "auto";
    case FlashKvMode::FULL:     return "full";
    case FlashKvMode::FLASH_KV: return "flash_kv";
  }
  return "auto";
}

inline const char* flash_kv_quant_name(FlashKvQuant q) {
  switch (q) {
    case FlashKvQuant::FP16: return "fp16";
    case FlashKvQuant::Q8_0: return "q8_0";
  }
  return "fp16";
}

inline bool parse_flash_kv_mode(const std::string& raw, FlashKvMode& out) {
  std::string s;
  s.reserve(raw.size());
  for (unsigned char c : raw) s.push_back(static_cast<char>(std::tolower(c)));
  if (s == "auto") {
    out = FlashKvMode::AUTO;
    return true;
  }
  if (s == "full") {
    out = FlashKvMode::FULL;
    return true;
  }
  if (s == "flash_kv" || s == "flash-kv" || s == "nvme") {
    out = FlashKvMode::FLASH_KV;
    return true;
  }
  return false;
}

inline bool parse_flash_kv_quant(const std::string& raw, FlashKvQuant& out) {
  std::string s;
  s.reserve(raw.size());
  for (unsigned char c : raw) s.push_back(static_cast<char>(std::tolower(c)));
  if (s == "fp16" || s == "f16") {
    out = FlashKvQuant::FP16;
    return true;
  }
  if (s == "q8_0" || s == "q8" || s == "int8") {
    out = FlashKvQuant::Q8_0;
    return true;
  }
  return false;
}

struct FlashKvConfig {
  FlashKvMode mode = FlashKvMode::AUTO;
  FlashKvQuant quant = FlashKvQuant::FP16;
  uint32_t working_set_tokens = 2048u;
  uint32_t hot_window_tokens = 2048u;
  uint32_t sink_tokens = 64u;
  uint32_t refresh_interval = 16u;
  uint32_t tail_exact_tokens = 256u;
  bool stagger_layers = true;
  bool async_prefetch = true;
  bool prefill_exact_all = false;
  bool encrypt_spill = true;
  bool persist_prefix_disk = true;
  uint64_t disk_cap_bytes = 0u; // 0 = auto min(16 GiB, 25% free disk)
  std::string cache_dir = "";
};

// Reads optional environment overrides:
// MAKO_KV_MODE, MAKO_KV_QUANT, MAKO_KV_REFRESH_INTERVAL, MAKO_KV_TAIL_EXACT,
// MAKO_KV_ASYNC_PREFETCH, MAKO_KV_PREFILL_EXACT, MAKO_KV_ENCRYPT,
// MAKO_KV_PERSIST_DISK, MAKO_KV_DISK_MAX_MIB, MAKO_KV_CACHE_DIR.
void apply_flash_kv_env_overrides(FlashKvConfig& cfg);

// Defaults to $HOME/Library/Caches/Mako/kv_cache with 0700 permissions.
std::string resolve_flash_kv_cache_dir(const std::string& explicit_dir = "");

struct FlashKvStats {
  bool active = false;
  std::string mode = "auto";
  std::string quant = "fp16";
  bool encrypted = false;
  bool async_prefetch = true;
  uint32_t max_seq_len = 0u;
  uint32_t phys_gpu_tokens = 0u;
  uint32_t refresh_interval = 16u;
  uint64_t gpu_kv_bytes = 0u;
  uint64_t full_equiv_kv_bytes = 0u;
  uint64_t nvme_kv_bytes = 0u;
  uint64_t nvme_write_bytes = 0u;
  uint64_t nvme_read_bytes = 0u;
  uint64_t refreshes = 0u;
  uint64_t async_prefetch_hits = 0u;
  double io_wait_ms = 0.0;
  uint64_t disk_prefix_hits = 0u;
  uint64_t disk_prefix_saves = 0u;
  uint64_t disk_prefix_bytes = 0u;
};

// Hardware ARMv8 AES-256-GCM AEAD + HKDF-SHA256 / HMAC-SHA256 with crypto-shredding.
// Compiled with -march=armv8-a+crypto and linked with -framework Security.
class AesGcmSessionCipher {
 public:
  AesGcmSessionCipher();
  ~AesGcmSessionCipher();
  AesGcmSessionCipher(const AesGcmSessionCipher&) = delete;
  AesGcmSessionCipher& operator=(const AesGcmSessionCipher&) = delete;

  bool init_ephemeral(std::string& err);
  bool init_from_key(const uint8_t key[32]);
  bool init_or_create_keyfile(const std::string& key_path, std::string& err);
  void shred();
  bool is_initialized() const;

  void derive_nonce(uint32_t domain, uint32_t layer_idx, uint32_t block_idx,
                    uint64_t epoch, uint8_t out_nonce[12]) const;
  void hmac_sha256(const void* data, size_t len, uint8_t out_mac[32]) const;

  bool seal(const uint8_t nonce[12], const void* aad, size_t aad_len,
            const void* pt, size_t pt_len, void* ct, uint8_t out_tag[16]) const;
  bool open(const uint8_t nonce[12], const void* aad, size_t aad_len,
            const void* ct, size_t ct_len, const uint8_t tag[16], void* pt) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Head-major [2][seq_len][256] FP16 snapshot payload for one Qwen4 full-attention layer.
struct HybridDiskLayerKv {
  std::vector<uint16_t> k_fp16;
  std::vector<uint16_t> v_fp16;
  std::vector<uint16_t> idx_k_pool;     // [(seq_len / 4) * 128] FP16
  std::vector<uint16_t> idx_k_tail_raw; // [(seq_len & 3) * 128] FP16
};

struct HybridDiskSnapshot {
  uint64_t model_fingerprint = 0u;
  std::vector<int32_t> tokens;
  std::vector<float> last_res_hc;                  // [8192]
  std::vector<float> ple_conv_hist;                // [9 * 8192] (empty if no PLE)
  std::vector<std::vector<float>> gdn_conv_hist;   // [n_recr][3 * 8192]
  std::vector<std::vector<float>> gdn_state;       // [n_recr][32 * 128 * 128]
  std::vector<HybridDiskLayerKv> attn_kv;          // [n_attn]
  HybridDiskLayerKv mtp_kv;
  bool has_mtp_kv = false;
};

// Content-addressed (HMAC-SHA256 filename) AES-256-GCM encrypted .mkvc snapshot store
// with atomic .tmp -> fsync -> rename writes and bounded LRU disk eviction.
class PersistentHybridPrefixStore {
 public:
  PersistentHybridPrefixStore();
  ~PersistentHybridPrefixStore();
  PersistentHybridPrefixStore(const PersistentHybridPrefixStore&) = delete;
  PersistentHybridPrefixStore& operator=(const PersistentHybridPrefixStore&) = delete;

  bool init(const std::string& cache_dir, uint64_t disk_cap_bytes,
            FlashKvQuant quant, std::string& err);
  bool is_initialized() const;
  bool save_snapshot(const HybridDiskSnapshot& snap, std::string& err);
  bool load_longest_prefix(uint64_t model_fingerprint,
                           const std::vector<int32_t>& prompt_ids,
                           uint32_t max_match_len,
                           bool require_mtp_kv,
                           HybridDiskSnapshot& out_snap,
                           std::string& err);
  uint64_t clear_all();
  uint64_t total_disk_bytes() const;
  uint64_t hits() const;
  uint64_t saves() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Qwen4 QSA 4-token block tiered NVMe KV cache manager.
// Physical GPU KV layout per layer (head-major [2][kPhysTokens][256] FP16):
//   [0    .. 2047] Hot recent ring (kHotBlocks  = 512, slot = pos & 2047)
//   [2048 .. 2111] Pinned sinks    (kSinkBlocks =  16, mirror of logical pos 0..63)
//   [2112 .. 4159] Working-set pool(kWorkBlocks = 512, Clock-managed NVMe cold blocks)
class QsaTieredKvManager {
 public:
  static constexpr uint32_t kNumKvHeads = 2u;
  static constexpr uint32_t kHeadDim = 256u;
  static constexpr uint32_t kBlockTokens = 4u;
  static constexpr uint32_t kHotBlocks = 512u;
  static constexpr uint32_t kSinkBlocks = 16u;
  static constexpr uint32_t kWorkBlocks = 512u;
  static constexpr uint32_t kHotTokens = kHotBlocks * kBlockTokens;   // 2048
  static constexpr uint32_t kSinkTokens = kSinkBlocks * kBlockTokens; // 64
  static constexpr uint32_t kWorkTokens = kWorkBlocks * kBlockTokens; // 2048
  static constexpr uint32_t kPhysBlocks = kHotBlocks + kSinkBlocks + kWorkBlocks; // 1040
  static constexpr uint32_t kPhysTokens = kPhysBlocks * kBlockTokens; // 4160
  static constexpr uint16_t kUnmappedBlock = 0xFFFFu;
  static constexpr uint32_t kIdxRawRingTokens = 1024u;
  static constexpr uint32_t kIdxRawRingMask = 1023u;

  QsaTieredKvManager();
  ~QsaTieredKvManager();
  QsaTieredKvManager(const QsaTieredKvManager&) = delete;
  QsaTieredKvManager& operator=(const QsaTieredKvManager&) = delete;

  static bool should_activate(const FlashKvConfig& cfg, uint32_t max_seq_len,
                              bool dynamic_moe, uint64_t memory_budget_bytes);

  bool init(const FlashKvConfig& cfg, uint32_t n_attn_layers, uint32_t max_seq_len,
            uint64_t model_fingerprint, void* mtl_device, std::string& err);
  void reset_session();
  void close_and_shred();

  bool is_active() const;
  uint32_t n_attn_layers() const;
  uint32_t max_seq_len() const;
  uint32_t max_blocks() const;
  const FlashKvConfig& config() const;

  // __bridge void* to id<MTLBuffer> holding uint16_t[max_blocks] (kUnmappedBlock if not resident).
  void* block_to_phys_buf(uint32_t attn_slot) const;
  uint16_t* block_to_phys_ptr(uint32_t attn_slot);

  // Must be called before GPU writes tokens [write_start_pos, write_start_pos + write_count) into hot ring.
  // Spills any committed hot-ring block about to be overwritten to NVMe (encrypted if enabled).
  bool prepare_write_range(uint32_t attn_slot, uint32_t committed_tokens,
                           uint32_t write_start_pos, uint32_t write_count,
                           const uint16_t* gpu_k, const uint16_t* gpu_v,
                           std::string& err);

  // Updates block_to_phys residency after GPU commits tokens [0..new_committed_tokens).
  // Clears any tentative un-committed block mappings beyond new_committed_tokens up to prev_tentative_end_excl.
  void commit_tokens(uint32_t attn_slot, uint32_t new_committed_tokens,
                     uint32_t prev_tentative_end_excl);

  // Synchronously brings wanted logical blocks into the GPU working-set pool (skipping already-resident blocks).
  bool ensure_blocks_resident_sync(uint32_t attn_slot, const uint32_t* wanted_blocks, uint32_t count,
                                   uint16_t* gpu_k, uint16_t* gpu_v, std::string& err);

  bool should_trigger_refresh(uint32_t attn_slot, uint32_t decode_step_idx, uint32_t seq_len) const;
  void enqueue_async_prefetch(uint32_t attn_slot, const uint32_t* wanted_blocks, uint32_t count);
  bool has_inflight_prefetch(uint32_t attn_slot) const;
  bool apply_completed_prefetch(uint32_t attn_slot, uint16_t* gpu_k, uint16_t* gpu_v,
                                bool wait_if_inflight, std::string& err);
  void wait_all_async();

  // Export/import complete [0..seq_len) layer KV in head-major [2][seq_len][256] FP16 layout.
  bool export_layer_kv(uint32_t attn_slot, uint32_t seq_len,
                       const uint16_t* gpu_k, const uint16_t* gpu_v,
                       std::vector<uint16_t>& out_k_head_major,
                       std::vector<uint16_t>& out_v_head_major,
                       std::string& err);
  bool import_layer_kv(uint32_t attn_slot, uint32_t seq_len,
                       const uint16_t* in_k_head_major,
                       const uint16_t* in_v_head_major,
                       uint16_t* gpu_k, uint16_t* gpu_v,
                       std::string& err);

  FlashKvStats stats(uint64_t extra_gpu_index_bytes = 0u,
                     uint64_t full_equiv_bytes = 0u) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// General GQA/MoE Quest B=16 [min_k, max_k] bounding-box NVMe KV cache manager.
// Physical GPU KV layout per layer (head-major [n_kv_heads][kPhysTokens][head_dim] FP16):
//   [0    .. 2047] Hot recent ring (kHotBlocks  = 128, slot = pos & 2047)
//   [2048 .. 2111] Pinned sinks    (kSinkBlocks =   4, mirror of logical pos 0..63)
//   [2112 .. 4159] Working-set pool(kWorkBlocks = 128, Clock-managed NVMe cold blocks)
class QuestTieredKvManager {
 public:
  static constexpr uint32_t kBlockTokens = 16u;
  static constexpr uint32_t kHotBlocks = 128u;
  static constexpr uint32_t kSinkBlocks = 4u;
  static constexpr uint32_t kWorkBlocks = 128u;
  static constexpr uint32_t kHotTokens = kHotBlocks * kBlockTokens;   // 2048
  static constexpr uint32_t kSinkTokens = kSinkBlocks * kBlockTokens; // 64
  static constexpr uint32_t kWorkTokens = kWorkBlocks * kBlockTokens; // 2048
  static constexpr uint32_t kPhysBlocks = kHotBlocks + kSinkBlocks + kWorkBlocks; // 260
  static constexpr uint32_t kPhysTokens = kPhysBlocks * kBlockTokens; // 4160
  static constexpr uint32_t kMaxSelectedTokens = kPhysTokens;         // 4160
  static constexpr uint16_t kUnmappedBlock = 0xFFFFu;

  QuestTieredKvManager();
  ~QuestTieredKvManager();
  QuestTieredKvManager(const QuestTieredKvManager&) = delete;
  QuestTieredKvManager& operator=(const QuestTieredKvManager&) = delete;

  static bool should_activate(const FlashKvConfig& cfg, uint32_t max_seq_len,
                              bool flash_moe_active, uint64_t memory_budget_bytes);

  bool init(const FlashKvConfig& cfg, uint32_t n_layers, uint32_t n_heads,
            uint32_t n_kv_heads, uint32_t head_dim, uint32_t max_seq_len,
            void* mtl_device, std::string& err);
  void reset_session();
  void close_and_shred();

  bool is_active() const;
  uint32_t n_layers() const;
  uint32_t max_seq_len() const;
  uint32_t max_blocks() const;
  const FlashKvConfig& config() const;

  // Spills committed hot-ring blocks that will be overwritten by [write_start_pos, write_start_pos + write_count)
  // and updates outward-rounded [min_k, max_k] bounding boxes for any newly evicted blocks.
  bool prepare_write_range(uint32_t layer_idx, uint32_t committed_tokens,
                           uint32_t write_start_pos, uint32_t write_count,
                           const uint16_t* gpu_k, const uint16_t* gpu_v,
                           std::string& err);

  // Commits newly written tokens and computes outward-rounded [min_k, max_k] bounding boxes for completed blocks.
  // Optional gpu_k pointer allows indexing newly committed complete blocks immediately.
  void commit_tokens(uint32_t layer_idx, uint32_t new_committed_tokens,
                     const uint16_t* gpu_k = nullptr);

  // Writes all unique resident physical token indices ({Pinned Sinks} U {Working Set} U {Hot Ring})
  // for logical positions [0..seq_len) into out_phys_pos (capacity >= kMaxSelectedTokens).
  uint32_t build_active_positions(uint32_t layer_idx, uint32_t seq_len,
                                  uint32_t* out_phys_pos) const;

  // Scores all cold logical blocks (< hot_min_blk and < max_logical_blk_excl) using outward-rounded
  // per-KV-head [min_k, max_k] upper bound max_{gqa} sum_d max(q_d * min_d, q_d * max_d).
  // Returns up to kWorkBlocks logical block indices sorted descending by score.
  void score_top_blocks(uint32_t layer_idx, const uint16_t* q_fp16, uint32_t n_queries,
                        uint32_t max_logical_blk_excl,
                        std::vector<uint32_t>& out_top_blocks) const;

  bool ensure_blocks_resident_sync(uint32_t layer_idx, const uint32_t* wanted_blocks, uint32_t count,
                                   uint16_t* gpu_k, uint16_t* gpu_v, std::string& err);

  bool should_trigger_refresh(uint32_t layer_idx, uint32_t decode_step_idx, uint32_t seq_len) const;
  void enqueue_async_prefetch(uint32_t layer_idx, const uint32_t* wanted_blocks, uint32_t count);
  bool has_inflight_prefetch(uint32_t layer_idx) const;
  bool apply_completed_prefetch(uint32_t layer_idx, uint16_t* gpu_k, uint16_t* gpu_v,
                                bool wait_if_inflight, std::string& err);
  void wait_all_async();

  // Export/import complete [0..seq_len) layer KV in head-major [n_kv_heads][seq_len][head_dim] FP16 layout.
  // dst_head_stride_bytes / src_head_stride_bytes is the byte stride between KV heads.
  bool export_layer_kv(uint32_t layer_idx, uint32_t seq_len,
                       const uint16_t* gpu_k, const uint16_t* gpu_v,
                       uint8_t* dst_k, uint8_t* dst_v, uint64_t dst_head_stride_bytes,
                       std::string& err);
  bool import_layer_kv(uint32_t layer_idx, uint32_t seq_len,
                       const uint8_t* src_k, const uint8_t* src_v, uint64_t src_head_stride_bytes,
                       uint16_t* gpu_k, uint16_t* gpu_v,
                       std::string& err);

  FlashKvStats stats(uint64_t full_equiv_bytes = 0u) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mdock
