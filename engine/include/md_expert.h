#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "md_gguf.h"

namespace mdock {

// ============================================================================
// Frozen Cross-Module Contract for Mako MoE Autopilot:
//   1. ExpertModelLayout  (real GGUF per-layer expert geometry & format buckets)
//   2. ExpertProfile      (.eprof v1 zero-text daily-usage saliency & hits)
//   3. ExpertCacheManager (Flash-MoE elastic bucketed GPU pool + NVMe hot-tier)
//   4. ExpertPruner       (layer-adaptive REAP streaming GGUF slicer)
// ============================================================================

inline constexpr uint32_t kMaxExpertLayers = 65u;      // up to 64 trunk + 1 optional MTP
inline constexpr uint32_t kMaxTrunkExpertLayers = 64u; // trunk layers eligible for dynamic cache
inline constexpr uint32_t kMaxExpertsPerLayer = 256u;
inline constexpr uint32_t kMaxExpertBuckets = 8u;
inline constexpr uint32_t kMaxTrapMissingIds = kMaxExpertsPerLayer; // up to 256 unique routed experts per layer
inline constexpr uint32_t kMaxExpertObsBatch = 512u;                // B<=512 prefill observation stride per layer

// Exact POD shared with Metal shaders (md_qwen4_kernels.metal).
struct alignas(4) ExpertTrapState {
  uint32_t epoch = 0u;
  uint32_t tripped = 0u;        // 0 = all hit; 1 = first cache miss at miss_layer
  uint32_t miss_layer = 0u;     // 0..39
  uint32_t batch_size = 0u;     // 1..128
  uint32_t required_count = 0u; // unique logical_eids needed by miss_layer (<= 256)
  uint32_t missing_count = 0u;  // subset whose slot_table[eid] < 0 (<= 256)
  uint32_t required_ids[kMaxTrapMissingIds] = {};
  uint32_t missing_ids[kMaxTrapMissingIds] = {};
};
static_assert(sizeof(ExpertTrapState) == (6u + 2u * kMaxTrapMissingIds) * sizeof(uint32_t),
              "ExpertTrapState layout must match Metal struct");

// Compact GPU-to-CPU per-step observation for two-phase committed-token profiling.
// GPU writes step_obs[layer * 8 * 8 + m * 8 + k]; CPU commits ONLY tokens m < commit_A.
struct alignas(4) ExpertStepSlotObs {
  uint32_t logical_eid = 0u;
  float saliency = 0.0f; // exact w * ||y||_2 when available, else router weight w
};
static_assert(sizeof(ExpertStepSlotObs) == 8u, "ExpertStepSlotObs must be 8 bytes");

enum class ExpertMemoryMode : uint32_t {
  AUTO = 0u,     // Elastic autopilot: full if headroom allows, else auto-sized dynamic Flash-MoE
  FULL = 1u,     // Force all routed experts resident in GPU memory (legacy full speed)
  BUDGET = 2u,   // Explicit total engine memory budget (bytes)
  SOFT_MOE = 3u, // Zero-deletion all-expert Unified Memory residency (Hot Native + Cold Q2_K)
};

inline const char* expert_memory_mode_name(ExpertMemoryMode mode) {
  switch (mode) {
    case ExpertMemoryMode::FULL: return "full";
    case ExpertMemoryMode::BUDGET: return "budget";
    case ExpertMemoryMode::SOFT_MOE: return "soft_moe";
    case ExpertMemoryMode::AUTO:
    default: return "auto";
  }
}

inline ExpertMemoryMode parse_expert_memory_mode(const std::string& s) {
  if (s == "full" || s == "FULL") return ExpertMemoryMode::FULL;
  if (s == "budget" || s == "BUDGET" || s == "dynamic") return ExpertMemoryMode::BUDGET;
  if (s == "soft_moe" || s == "SOFT_MOE" || s == "soft") return ExpertMemoryMode::SOFT_MOE;
  return ExpertMemoryMode::AUTO;
}

// Quantization format index matching md_qwen4.mm & md_llm.mm:
//   0=Q4_K, 1=Q5_K, 2=Q6_K, 3=Q8_0, 4=F16, 5=BF16, 6=F32, 7=Q4_0, 8=Q5_0,
//   9=Q4_1, 10=Q5_1, 11=Q2_K, 12=Q3_K, 13=IQ4_NL, 14=IQ4_XS
enum class ExpertQuantType : uint32_t {
  Q4_K   = 0u,
  Q5_K   = 1u,
  Q6_K   = 2u,
  Q8_0   = 3u,
  F16    = 4u,
  BF16   = 5u,
  F32    = 6u,
  Q4_0   = 7u,
  Q5_0   = 8u,
  Q4_1   = 9u,
  Q5_1   = 10u,
  Q2_K   = 11u,
  Q3_K   = 12u,
  IQ4_NL = 13u,
  IQ4_XS = 14u,
  COUNT  = 15u,
};

inline constexpr uint32_t kNumExpertQuantTypes = static_cast<uint32_t>(ExpertQuantType::COUNT);

enum class SoftMoePolicy : uint32_t {
  HYBRID        = 0u, // Default: saliency * quant_err_per_byte (falls back to QUANT_ERR if profile tokens == 0)
  UNIFORM_Q2    = 1u, // 0% Hot Native, 100% Cold Q2_K (pure Q2_K baseline)
  RANDOM        = 2u, // Deterministic pseudo-random Hot Native selection at exact same byte budget
  REAP_SALIENCY = 3u, // .eprof saliency (+ structural prior tie-breaker) per saved byte
  QUANT_ERR     = 4u, // Zero-text ||W - W_q2||_F^2 per saved byte
};

inline const char* soft_moe_policy_name(SoftMoePolicy p) {
  switch (p) {
    case SoftMoePolicy::UNIFORM_Q2: return "uniform_q2";
    case SoftMoePolicy::RANDOM: return "random";
    case SoftMoePolicy::REAP_SALIENCY: return "reap";
    case SoftMoePolicy::QUANT_ERR: return "qerr";
    case SoftMoePolicy::HYBRID:
    default: return "hybrid";
  }
}

inline bool parse_soft_moe_policy(const std::string& s, SoftMoePolicy& out) {
  if (s == "hybrid" || s == "HYBRID") { out = SoftMoePolicy::HYBRID; return true; }
  if (s == "uniform_q2" || s == "UNIFORM_Q2" || s == "q2") { out = SoftMoePolicy::UNIFORM_Q2; return true; }
  if (s == "random" || s == "RANDOM") { out = SoftMoePolicy::RANDOM; return true; }
  if (s == "reap" || s == "REAP" || s == "reap_saliency" || s == "saliency") {
    out = SoftMoePolicy::REAP_SALIENCY;
    return true;
  }
  if (s == "qerr" || s == "QERR" || s == "quant_err") { out = SoftMoePolicy::QUANT_ERR; return true; }
  return false;
}

// Shared 8-byte descriptor indexed by [layer_idx * 256 + logical_eid] in Metal.
// Keeps router `eid_key` strictly 1..256 (0 = shared expert) with ZERO upper-16-bit packing!
struct alignas(8) SoftExpertEntry {
  uint32_t slot = 0u;        // Physical expert index inside target pool
  uint16_t is_cold_q2 = 0u;  // 0 = native bucket pool; 1 = cold Q2_K pool
  uint8_t  gu_fmt = 0u;      // ExpertQuantType of gate/up in target pool
  uint8_t  down_fmt = 0u;    // ExpertQuantType of down in target pool
};
static_assert(sizeof(SoftExpertEntry) == 8u, "SoftExpertEntry must be 8 bytes");

struct SoftMoeStats {
  bool active = false;
  std::string policy = "hybrid";
  uint32_t total_experts = 0u;
  uint32_t hot_native_experts = 0u;
  uint32_t cold_q2_experts = 0u;
  uint64_t hot_native_bytes = 0u;
  uint64_t cold_q2_bytes = 0u;
  uint64_t orig_routed_bytes = 0u;
  bool q2cache_hit = false;
  double transcode_ms = 0.0;
  double total_qerr_frob2 = 0.0;
  double retained_qerr_fraction = 0.0; // fraction of total Frobenius Q2 distortion eliminated by Hot Native slots
};

bool expert_quant_fmt(GgmlType t, uint32_t& out_fmt);
uint64_t expert_row_bytes(GgmlType t, uint32_t K);

struct ExpertBucketSpec {
  uint32_t bucket_id = 0u;
  GgmlType gu_type = GgmlType::Q4_K;
  GgmlType down_type = GgmlType::Q4_K;
  uint32_t gu_fmt = 0u;
  uint32_t down_fmt = 0u;
  uint64_t gate_exp_bytes = 0u;
  uint64_t up_exp_bytes = 0u;
  uint64_t down_exp_bytes = 0u;
  uint64_t total_exp_bytes = 0u; // gate + up + down for 1 expert
  uint32_t layer_count = 0u;
  uint32_t total_logical_experts = 0u;
  GgmlType up_type = GgmlType::Q4_K;
  uint32_t up_fmt = 0u;
};

struct ExpertLayerLayout {
  uint32_t layer_idx = 0u;    // 0..63 trunk, 40 = blk.40 MTP (for qwen4exp)
  bool is_mtp = false;
  uint32_t n_experts = 256u;  // 2..256 (multiple of 8 for qwen4exp pruned models)
  uint32_t bucket_id = 0u;
  GgmlType gu_type = GgmlType::Q4_K;
  GgmlType down_type = GgmlType::Q4_K;
  uint32_t gu_fmt = 0u;
  uint32_t down_fmt = 0u;
  GgmlType up_type = GgmlType::Q4_K;
  uint32_t up_fmt = 0u;

  uint64_t router_file_off = 0u;
  uint64_t router_bytes = 0u;
  uint64_t gate_file_off = 0u;
  uint64_t up_file_off = 0u;
  uint64_t down_file_off = 0u;
  uint64_t gate_exp_bytes = 0u;
  uint64_t up_exp_bytes = 0u;
  uint64_t down_exp_bytes = 0u;
  uint64_t total_exp_bytes = 0u;
  std::array<float, kMaxExpertsPerLayer> structural_prior{};
};

struct ExpertModelLayout {
  uint64_t model_fingerprint = 0u;
  uint64_t file_size = 0u;
  bool is_external_volume = false;
  bool is_pruned = false;
  std::string source_model_name;

  uint32_t n_trunk_layers = 0u; // 40
  bool has_mtp = false;         // blk.40 present
  uint32_t n_expert_used = 8u;
  uint32_t hidden_dim = 2048u;
  uint32_t moe_inter_dim = 512u;

  uint64_t dense_gpu_bytes = 0u;     // all non-PLE, non-routed-expert tensors (incl. shared experts, router, attn, GDN, head)
  uint64_t routed_expert_bytes = 0u; // trunk blk.0..39 routed gate+up+down
  uint64_t mtp_expert_bytes = 0u;    // blk.40 routed gate+up+down
  uint64_t ple_file_off = 0u;
  uint64_t ple_bytes = 0u;

  // Optional external shared PLE reference (used by --external-ple internal-SSD slim GGUFs)
  bool has_external_ple = false;
  std::string external_ple_path;
  uint64_t external_ple_offset = 0u;
  uint64_t external_ple_bytes = 0u;

  std::vector<ExpertBucketSpec> buckets;  // trunk format-tuple buckets (<= 4)
  std::vector<ExpertLayerLayout> layers;  // [0..n_trunk_layers-1] + optional MTP layer

  // Sorted merged [file_offset, length] ranges excluding trunk routed experts and PLE,
  // so md_serve WarmPlan warms ONLY resident dense tensors in dynamic Flash-MoE mode.
  std::vector<std::pair<uint64_t, uint64_t>> non_dynamic_warm_ranges;
};

using ExpertLayout = ExpertModelLayout;

// Inspects a qwen4exp GGUF file and builds the unified expert layout & WarmPlan ranges.
bool inspect_qwen4_expert_layout(const GgufFile& gguf, ExpertModelLayout& out, std::string& err);

// Inspects a general MoE GGUF file (qwen3moe / qwen2moe, <= 64 layers, 2..256 experts)
// and builds the unified expert layout & WarmPlan ranges for Dynamic Flash-MoE.
bool inspect_general_moe_expert_layout(const GgufFile& gguf, ExpertModelLayout& out, std::string& err);
bool inspect_general_moe_expert_layout(const GgufFile& gguf, ExpertLayout* out, std::string* err);

// Resolves ~/Library/Application Support/Mako/models (or $MAKO_MODELS_DIR) and ensures 0700.
std::string resolve_mako_models_dir();

// Resolves $MAKO_DATA_DIR/profiles/<hex-fp>.eprof (or ~/Library/Application Support/Mako/profiles/...).
std::string resolve_expert_profile_path(uint64_t model_fingerprint);

// Resolves <dir>/<hex-fp>.anchor.eprof (sibling of user_profile_path when provided, else profiles dir).
std::string resolve_anchor_profile_path(uint64_t model_fingerprint,
                                        const std::string& user_profile_path = "");

// Resolves ~/Library/Caches/Mako/hot_experts/<hex-fp>.l2cache (or $MAKO_L2_CACHE_DIR/<hex-fp>.l2cache).
std::string resolve_l2_cache_path(uint64_t model_fingerprint);

// Resolves .q2cache path:
//   1. $MAKO_Q2_CACHE_DIR ("off" disables disk persistence -> in-memory fallback)
//   2. If source_gguf_path is on an external volume (/Volumes/...), co-locates under
//      <dirname(source_gguf_path)>/.mako_cache/<hex-fp>.q2cache when writable & >= 12 GiB free
//      so external-drive models never consume internal Mac SSD space.
//   3. Otherwise $MAKO_L2_CACHE_DIR or ~/Library/Caches/Mako/hot_experts/<hex-fp>.q2cache.
std::string resolve_q2_cache_path(uint64_t model_fingerprint,
                                  const std::string& source_gguf_path = "");

class ExpertProfile;

using SoftMoeProgressFn = std::function<void(const char* subphase,
                                             uint32_t done_layers,
                                             uint32_t total_layers)>;

// ============================================================================
// Zero-Deletion Soft-Tiered Hot-Native / Cold-Q2_K All-Expert Residency
// ============================================================================

class SoftMoeManager {
 public:
  SoftMoeManager();
  ~SoftMoeManager();
  SoftMoeManager(const SoftMoeManager&) = delete;
  SoftMoeManager& operator=(const SoftMoeManager&) = delete;

  // Builds or loads checksummed <hex-fp>.q2cache (transcoded Q2_K experts + per-expert ||W-W_q2||_F^2),
  // solves global allocation under `routed_pool_budget_bytes` according to `policy`, and populates
  // pinned MTLBuffers for Hot Native buckets + Cold Q2_K pool + SoftExpertEntry[64*256].
  bool init(void* mtl_device,
            const std::string& gguf_path,
            const ExpertModelLayout& layout,
            uint64_t routed_pool_budget_bytes,
            SoftMoePolicy policy,
            const ExpertProfile* profile,
            std::string& err,
            uint32_t random_seed = 42u,
            const SoftMoeProgressFn& on_progress = nullptr,
            const std::atomic<bool>* cancel_flag = nullptr);

  void shutdown();
  bool active() const;
  const SoftMoeStats& stats() const;

  void* entry_table_buf() const;                    // SoftExpertEntry[kMaxTrunkExpertLayers * kMaxExpertsPerLayer]
  void* native_bucket_gate_buf(uint32_t bid) const; // Hot Native gate pool for bucket `bid`
  void* native_bucket_up_buf(uint32_t bid) const;   // Hot Native up pool for bucket `bid`
  void* native_bucket_down_buf(uint32_t bid) const; // Hot Native down pool for bucket `bid`
  void* cold_q2_gate_buf() const;                   // Cold Q2_K gate pool across all trunk layers
  void* cold_q2_up_buf() const;                     // Cold Q2_K up pool across all trunk layers
  void* cold_q2_down_buf() const;                   // Cold Q2_K down pool across all trunk layers

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ============================================================================
// ExpertProfile (.eprof v1): Zero-Text Daily-Usage Saliency & Frequency Store
// ============================================================================

struct SlimReadiness {
  bool ready = false;
  uint64_t observed_tokens = 0u;
  uint64_t min_required_tokens = 16384u;
  double retained_coverage = 0.0;        // mean normalized saliency retained at balanced 50%
  double target_keep_ratio = 0.50;
  uint64_t current_gpu_bytes = 0u;
  uint64_t est_slim_gpu_bytes = 0u;      // non-PLE weight memory after balanced pruning
  uint64_t est_standalone_file_bytes = 0u;
  uint64_t est_ext_ple_file_bytes = 0u;
};

class ExpertProfile {
 public:
  ExpertProfile() = default;

  void reset(uint64_t model_fingerprint, uint32_t n_layers, const uint32_t* layer_experts = nullptr);
  bool load_from_file(const std::string& path, uint64_t expected_fingerprint);
  bool save_to_file(const std::string& path) const;
  bool flush_if_needed(const std::string& path, bool force = false);

  // Commits ONLY accepted tokens (never rejected speculative drafts!).
  // obs layout: [n_layers][max_batch_stride][8] where only m in [0..committed_tokens-1] are read.
  // exact_saliency == true when obs.saliency is exact w * ||y||_2 (Prefill/Verify/Calibrate);
  // false when obs.saliency is router-weight proxy w (fast M=1 decode).
  void record_committed_batch(uint32_t n_layers,
                              uint32_t committed_tokens,
                              uint32_t batch_stride,
                              const ExpertStepSlotObs* obs,
                              bool exact_saliency);

  // Single-layer convenience recorder (for tests / calibrators).
  void record_layer_token(uint32_t layer,
                          const uint32_t* eids,
                          const float* weights_or_saliency,
                          uint32_t k,
                          bool exact_saliency);

  uint64_t model_fingerprint() const { return fingerprint_; }
  uint32_t n_layers() const { return n_layers_; }
  uint64_t observed_tokens() const { return observed_tokens_; }
  uint64_t exact_saliency_tokens() const { return exact_saliency_tokens_; }
  uint64_t hits(uint32_t layer, uint32_t eid) const;
  double saliency(uint32_t layer, uint32_t eid) const;

  // Returns (layer, eid) pairs ranked by hotness for pre-warming a bucket.
  std::vector<std::pair<uint32_t, uint32_t>> top_hot_experts_for_bucket(
      const ExpertModelLayout& layout, uint32_t bucket_id, size_t max_count) const;

  // Evaluates whether daily usage has matured enough to suggest 1-click slimming.
  SlimReadiness evaluate_slim_readiness(const ExpertModelLayout& layout,
                                        double target_keep_ratio = 0.50) const;

 private:
  uint64_t fingerprint_ = 0u;
  uint32_t n_layers_ = kMaxTrunkExpertLayers;
  uint64_t observed_tokens_ = 0u;
  uint64_t exact_saliency_tokens_ = 0u;
  uint64_t last_flushed_tokens_ = 0u;
  uint32_t layer_experts_[kMaxExpertLayers] = {};
  uint64_t hits_[kMaxExpertLayers][kMaxExpertsPerLayer] = {};
  double saliency_[kMaxExpertLayers][kMaxExpertsPerLayer] = {};
};

// ============================================================================
// Flash-MoE Elastic Bucketed Expert Cache Manager + Auto NVMe Hot-Tier Mirror
// ============================================================================

struct ExpertCacheStats {
  bool active = false;                  // true when running dynamic Flash-MoE mode
  uint64_t capacity_bytes = 0u;         // total allocated GPU L1 expert slot pool bytes
  uint64_t resident_bytes = 0u;         // bytes currently populated in L1 GPU pool
  uint64_t expert_hits = 0u;            // routed expert lookups satisfied in L1 GPU cache
  uint64_t expert_misses = 0u;          // routed expert lookups missed in L1 (resolved via L2 or L3)
  uint64_t layer_hits = 0u;             // layers where all active experts hit in L1
  uint64_t layer_traps = 0u;            // Trap-and-Resume events resolved
  uint64_t ssd_read_bytes = 0u;         // total bytes read into L1 (warmup + L2 + L3 misses)
  uint64_t nvme_mirror_bytes = 0u;      // bytes currently persisted in L2 internal NVMe cache
  uint64_t l2_nvme_hits = 0u;           // runtime L1 misses satisfied from L2 internal NVMe
  uint64_t l2_nvme_read_bytes = 0u;     // runtime bytes read from L2 internal NVMe
  uint64_t l2_written_bytes = 0u;       // new bytes written to L2 NVMe during this session
  uint64_t l2_evictions = 0u;           // L2 slots recycled via Clock replacement at cap
  uint64_t l3_external_read_bytes = 0u; // runtime bytes read from L3 external storage on L1+L2 miss
  double io_wait_ms = 0.0;              // cumulative L1-miss fetch wait time (L2 + L3)

  double expert_hit_rate() const {
    const uint64_t tot = expert_hits + expert_misses;
    return tot > 0u ? (static_cast<double>(expert_hits) / static_cast<double>(tot)) : 0.0;
  }
  double layer_hit_rate() const {
    const uint64_t tot = layer_hits + layer_traps;
    return tot > 0u ? (static_cast<double>(layer_hits) / static_cast<double>(tot)) : 0.0;
  }
  double l2_hit_rate_of_misses() const {
    return expert_misses > 0u ? (static_cast<double>(l2_nvme_hits) / static_cast<double>(expert_misses)) : 0.0;
  }
};

// Computes whether to use dynamic Flash-MoE and how many bytes to allocate for the expert slot pool.
// In AUTO mode, checks real-time macOS Mach VM headroom (HOST_VM_INFO64 + vm.swapusage).
uint64_t compute_autopilot_expert_budget(const ExpertModelLayout& layout,
                                         uint64_t extra_runtime_bytes,
                                         ExpertMemoryMode mode,
                                         uint64_t requested_total_budget_bytes,
                                         bool& out_use_dynamic);

class ExpertCacheManager {
 public:
  ExpertCacheManager();
  ~ExpertCacheManager();
  ExpertCacheManager(const ExpertCacheManager&) = delete;
  ExpertCacheManager& operator=(const ExpertCacheManager&) = delete;

  // Initializes format-tuple MTLBuffer buckets & slot_table[40][256] (`id<MTLDevice>` passed as void*).
  // Pre-warms hottest experts from `profile` (if non-null) or round-robin seed up to budget.
  bool init(void* mtl_device,
            const std::string& gguf_path,
            const ExpertModelLayout& layout,
            uint64_t expert_pool_budget_bytes,
            const ExpertProfile* profile,
            std::string& err);

  void shutdown();
  bool active() const;

  // Underlying id<MTLBuffer> handles (cast with (__bridge id<MTLBuffer>) in .mm files).
  void* slot_table_buf() const;                     // int32_t[64 * 256], layer l at offset l*256*4
  void* bucket_gate_buf(uint32_t bucket_id) const;  // [capacity_slots * gate_exp_bytes]
  void* bucket_up_buf(uint32_t bucket_id) const;    // [capacity_slots * up_exp_bytes]
  void* bucket_down_buf(uint32_t bucket_id) const;  // [capacity_slots * down_exp_bytes]
  uint32_t bucket_capacity_slots(uint32_t bucket_id) const;

  // Resolves a Trap at `layer`: pins ALL `required_eids[0..count-1]` so none evict each other,
  // fetches missing experts in parallel (NVMe hot-tier mirror first, then GGUF fd via F_NOCACHE pread),
  // updates slot_table[layer * 256 + eid], and records miss/IO metrics.
  bool ensure_layer_experts(uint32_t layer,
                            const uint32_t* required_eids,
                            uint32_t count,
                            std::string& err);

  // Records a fast-path hit layer (called after a clean CB without traps for accurate hit rate telemetry).
  void record_hit_layers(uint32_t n_hit_layers, uint32_t n_hit_experts);

  // Records a clean-hit layer window [first_layer, end_layer), refreshing 2Q frequency/recency
  // for every unique routed expert recorded in step_obs[layer * 64 + 0 .. batch_size * 8 - 1].
  void record_hit_window(uint32_t first_layer,
                         uint32_t end_layer,
                         uint32_t batch_size,
                         const ExpertStepSlotObs* step_obs);

  // Releases unpinned cold slots and shrinks GPU bucket buffers under DISPATCH_MEMORYPRESSURE_WARN.
  // Must be called when no GPU command buffer is actively reading the buckets (e.g. under infer_mu).
  // Returns bytes freed.
  uint64_t trim_under_pressure(double keep_fraction = 0.60);

  // Exclusively pre-fills non-L1 experts into persistent L2 internal NVMe cache
  // (~/Library/Caches/Mako/hot_experts/<hex-fp>.l2cache, up to 8 GiB cap) when internal SSD > 28 GiB free.
  void maybe_mirror_hot_experts_to_nvme(const ExpertProfile& profile);

  ExpertCacheStats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Layer-Adaptive REAP Static Pruner (Streaming GGUF Slicer)
// ============================================================================

struct PruneOptions {
  std::string source_gguf;
  std::string output_gguf;        // If empty, auto-placed under resolve_mako_models_dir()
  std::string model_display_name; // Optional custom general.name
  double target_keep_ratio = 0.50; // 0.75 conservative, 0.50 balanced, 0.375 aggressive, 0.25 extreme
  uint64_t target_weight_bytes = 0u; // Optional override: target non-PLE weight bytes
  uint32_t min_experts_per_layer = 32u; // Must be >= 8 and multiple of 8
  bool uniform_width = false;     // If true, keep equal K across all trunk layers
  bool external_ple = true;       // Omit 13.11 GiB PLE copy & link source PLE for ~11 GiB internal-SSD slim package
  bool preserve_mtp = true;       // Keep blk.40 MTP intact (recommended)
  std::string user_profile_path;   // Optional hint to auto-discover sibling <hex-fp>.anchor.eprof
  std::string anchor_profile_path; // Optional explicit general-capability anchor .eprof path
  double anchor_weight = 0.15;     // 0.0 disables anchor blending; adaptive boost when tokens < 4096
  bool use_hit_frequency_only = false; // Ablation: rank by hits(l,e) instead of REAP saliency(l,e)
  bool use_structural_prior = true;    // Ablation: tie-break unhit experts by router L2 norm
  const std::atomic<bool>* cancel_flag = nullptr;
};

struct PruneLayerDecision {
  uint32_t layer_idx = 0u;
  uint32_t orig_experts = 256u;
  uint32_t kept_experts = 128u;
  double retained_coverage = 0.0;
  std::vector<uint32_t> kept_ids; // Sorted ascending original expert IDs
};

struct PrunePlan {
  uint64_t source_fingerprint = 0u;
  uint64_t orig_file_bytes = 0u;
  uint64_t orig_gpu_weight_bytes = 0u;
  uint64_t est_output_file_bytes = 0u;
  uint64_t est_output_gpu_weight_bytes = 0u;
  double mean_retained_coverage = 0.0;
  uint32_t avg_kept_experts = 0u;
  bool external_ple = false;
  std::vector<PruneLayerDecision> layers;
};

using PruneProgressFn = std::function<void(const std::string& stage, double progress_0_to_1)>;

bool solve_reap_prune_plan(const ExpertModelLayout& layout,
                           const ExpertProfile& profile,
                           const PruneOptions& opts,
                           PrunePlan& out_plan,
                           std::string& err,
                           const ExpertProfile* anchor_profile = nullptr);

bool prune_qwen4_gguf(const PruneOptions& opts,
                      const ExpertProfile& profile,
                      PrunePlan& out_plan,
                      std::string& err,
                      const PruneProgressFn& on_progress = nullptr,
                      const ExpertProfile* anchor_profile = nullptr);

} // namespace mdock
