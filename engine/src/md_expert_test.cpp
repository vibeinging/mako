namespace mdock { class ExpertProfile; }  // Forward declaration for the frozen SoftMoeManager API.
#include "md_expert.h"
#include <objc/message.h>
#include <objc/runtime.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <thread>
#include <chrono>

extern "C" void* MTLCreateSystemDefaultDevice();
namespace {
using namespace mdock;
namespace fs = std::filesystem;
constexpr uint32_t layers = 4, width = 80;
template <class T>
T* contents(void* buf) {
  assert(buf);
  return static_cast<T*>(
      reinterpret_cast<void* (*)(void*, SEL)>(objc_msgSend)(buf, sel_registerName("contents")));
}
struct Fixture {
  std::ofstream stream;
  std::vector<GgufTensorInfo> tensors;
  uint64_t offset = 0;
  template <class T>
  void put(T v) {
    stream.write(reinterpret_cast<const char*>(&v), sizeof v);
  }
  void str(std::string v) {
    put(uint64_t(v.size()));
    stream << v;
  }
  void tensor(std::string name, GgmlType type, std::initializer_list<uint64_t> dims) {
    auto& t = tensors.emplace_back();
    t.name = name;
    t.type = type;
    t.n_dims = dims.size();
    std::copy(dims.begin(), dims.end(), t.dims);
    t.n_elements = std::accumulate(dims.begin(), dims.end(), uint64_t(1), std::multiplies<>());
    t.n_bytes = t.n_elements / ggml_type_block_size(type) * ggml_type_byte_size(type);
    t.rel_offset = offset;
    offset = (offset + t.n_bytes + 63) & ~63ull;
  }
  explicit Fixture(const std::string& path, uint32_t n_layers = layers, uint32_t n_width = width,
                   GgmlType routed = GgmlType::Q4_K)
      : stream(path, std::ios::binary) {
    tensor("per_layer_token_embd.weight", GgmlType::Q5_0, {128, 19});
    tensor("token_embd.weight", GgmlType::F16, {256, 17});
    for (unsigned l = 0; l < n_layers; ++l) {
      auto p = "blk." + std::to_string(l) + ".ffn_";
      tensor(p + "gate_inp.weight", GgmlType::F32, {256, n_width});
      tensor(p + "gate_exps.weight", routed, {256, 256, n_width});
      tensor(p + "up_exps.weight", routed, {256, 256, n_width});
      tensor(p + "down_exps.weight", l % 2 ? GgmlType::Q6_K : routed, {256, 256, n_width});
    }
    put(0x46554747u);
    put(3u);
    put(uint64_t(tensors.size()));
    put(uint64_t(4));
    str("general.architecture");
    put(8u);
    str("qwen4exp");
    str("general.name");
    put(8u);
    str("tiny");
    str("general.alignment");
    put(4u);
    put(64u);
    str("test.array");
    put(9u);
    put(8u);
    put(uint64_t(2));
    str("a");
    str("bc");
    for (auto& t : tensors) {
      str(t.name);
      put(t.n_dims);
      for (uint32_t d = 0; d < t.n_dims; ++d) put(t.dims[d]);
      put(uint32_t(t.type));
      put(t.rel_offset);
    }
    uint64_t base = (uint64_t(stream.tellp()) + 63) & ~63ull;
    unsigned seed = 1;
    for (auto& t : tensors) {
      stream.seekp(base + t.rel_offset);
      auto n = t.name.starts_with("blk.") ? n_width : 1u;
      for (unsigned i = 0; i < n; ++i) {
        std::string bytes(t.n_bytes / n, char(seed + i));
        bytes.back() = char(seed + i + 1);
        stream.write(bytes.data(), bytes.size());
      }
      seed += 11;
    }
    stream.close();
    assert(stream);
  }
};
void verify_cache(ExpertCacheManager& c, const ExpertModelLayout& a, const GgufFile& g) {
  auto map = contents<int32_t>(c.slot_table_buf());
  uint64_t resident = 0;
  for (auto& l : a.layers) {
    auto b = l.bucket_id;
    for (unsigned e = 0; e < l.n_experts; ++e) {
      auto j = map[l.layer_idx * 256 + e];
      if (j < 0) continue;
      assert(uint32_t(j) < c.bucket_capacity_slots(b));
      auto check = [&](void* buf, uint64_t off, uint64_t size) {
        assert(!memcmp(contents<uint8_t>(buf) + j * size, g.mapped_base() + off + e * size, size));
      };
      check(c.bucket_gate_buf(b), l.gate_file_off, l.gate_exp_bytes);
      check(c.bucket_up_buf(b), l.up_file_off, l.up_exp_bytes);
      check(c.bucket_down_buf(b), l.down_file_off, l.down_exp_bytes);
      resident += l.total_exp_bytes;
    }
  }
  assert(resident == c.stats().resident_bytes);
}
void test_wide_trap(const std::string& root) {
  static_assert(kMaxTrapMissingIds == 256u, "kMaxTrapMissingIds must be 256 for B=64/128 dynamic prefill");
  static_assert(sizeof(ExpertTrapState) == (6u + 2u * 256u) * sizeof(uint32_t),
                "ExpertTrapState must match 256-slot ABI");
  const std::string wide_path = root + "/wide256.gguf";
  Fixture wide_fix(wide_path, 2u, 256u);
  GgufFile g;
  ExpertModelLayout a;
  std::string err;
  assert(g.open(wide_path, err) && inspect_qwen4_expert_layout(g, a, err));
  assert(a.layers[0].n_experts == 256u);
  a.is_external_volume = true;

  auto device = MTLCreateSystemDefaultDevice();
  assert(device);
  ExpertCacheManager cache;
  setenv("MAKO_L2_CACHE", "0", 1);
  setenv("MAKO_EXTERNAL_WARM_MIB", "0", 1);  // leave all L1 slots empty so all 120 requested experts miss
  // Allocate 160 slots per bucket (> 120 required, < 256 total) to exercise >64 misses and capacity check.
  const uint64_t pool_160 = 160ull * (a.buckets[0].total_exp_bytes + a.buckets[1].total_exp_bytes);
  assert(cache.init(device, g.path(), a, pool_160, nullptr, err));
  assert(cache.bucket_capacity_slots(0) >= 160u);
  assert(cache.stats().resident_bytes == 0u);

  // Resolve a single-layer trap with 120 unique missing experts (> old 64 limit).
  uint32_t req120[120];
  for (uint32_t i = 0; i < 120u; ++i) req120[i] = i * 2u;  // 0, 2, 4, ..., 238
  assert(cache.ensure_layer_experts(0, req120, 120u, err));
  assert(cache.stats().layer_traps == 1u);
  assert(cache.stats().expert_misses == 120u);
  auto* smap = contents<int32_t>(cache.slot_table_buf());
  for (uint32_t e : req120) assert(smap[0 * 256 + e] >= 0);
  verify_cache(cache, a, g);

  // Second fill with 60 hits + 60 new misses (120 unique total) must preserve all 120 cleanly.
  uint32_t req120_mix[120];
  for (uint32_t i = 0; i < 60u; ++i) req120_mix[i] = i * 2u;
  for (uint32_t i = 0; i < 60u; ++i) req120_mix[60u + i] = i * 2u + 1u;
  assert(cache.ensure_layer_experts(0, req120_mix, 120u, err));
  for (uint32_t e : req120_mix) assert(smap[0 * 256 + e] >= 0);
  verify_cache(cache, a, g);

  // Requesting more unique experts than bucket capacity (200 > 160) must fail cleanly without OOB.
  uint32_t req200[200];
  std::iota(req200, req200 + 200u, 0u);
  assert(!cache.ensure_layer_experts(0, req200, 200u, err));
  verify_cache(cache, a, g);

  cache.shutdown();
  unsetenv("MAKO_EXTERNAL_WARM_MIB");
  unsetenv("MAKO_L2_CACHE");
  reinterpret_cast<void (*)(void*, SEL)>(objc_msgSend)(device, sel_registerName("release"));
  fs::remove(wide_path);
}
void test_cache(const GgufFile& g, ExpertModelLayout a, ExpertProfile& profile) {
  auto device = MTLCreateSystemDefaultDevice();
  assert(device);
  ExpertCacheManager cache;
  std::string err;
  bool dynamic = true;
  auto budget = compute_autopilot_expert_budget(a, 0, ExpertMemoryMode::FULL, 0, dynamic);
  assert(!dynamic && budget == a.routed_expert_bytes);
  assert(compute_autopilot_expert_budget(a, 0, ExpertMemoryMode::BUDGET, 1, dynamic) == 0 && dynamic);
  const auto limit = a.dense_gpu_bytes + 64 * (a.buckets[0].total_exp_bytes + a.buckets[1].total_exp_bytes);
  auto min = compute_autopilot_expert_budget(a, 0, ExpertMemoryMode::BUDGET, limit, dynamic);
  assert(dynamic && min == 64 * (a.buckets[0].total_exp_bytes + a.buckets[1].total_exp_bytes));
  assert(!cache.init(device, g.path(), a, min - 1, nullptr, err));
  assert(cache.init(device, g.path(), a, budget, &profile, err));
  verify_cache(cache, a, g);
  assert(cache.trim_under_pressure(.4) == budget - min);
  assert(cache.bucket_capacity_slots(0) == 64);
  verify_cache(cache, a, g);
  auto map = contents<int32_t>(cache.slot_table_buf());
  uint32_t ids[64];
  std::iota(ids, ids + 64, 0);
  for (unsigned l : {0, 2, 0, 1, 3}) {
    assert(cache.ensure_layer_experts(l, ids, 64, err));
    for (auto e : ids) assert(map[l * 256 + e] >= 0);
    // First sixteen IDs miss, the last 48 must survive the entire fill.
    for (unsigned i = 0; i < 16; ++i) ids[i] += 64;
    assert(cache.ensure_layer_experts(l, ids, 64, err));
    for (auto e : ids) assert(map[l * 256 + e] >= 0);
    assert(cache.ensure_layer_experts(l, ids, 64, err));
    std::iota(ids, ids + 64, 0);
  }
  verify_cache(cache, a, g);
  assert(cache.stats().layer_traps && cache.stats().layer_hits >= 5);
  ids[0] = width;
  assert(!cache.ensure_layer_experts(0, ids, 1, err));
  cache.shutdown();
  assert(!cache.active() && !cache.slot_table_buf());
  a.is_external_volume = true;  // Simulate only the volume classification, use real local file I/O.
  assert(cache.init(device, g.path(), a, min, &profile, err));
  assert(contents<int32_t>(cache.slot_table_buf())[79] >= 0);
  // 2Q scan-resistance + clean-hit window refresh: one-shot scan misses must not evict Protected hot experts.
  {
    ExpertStepSlotObs clean_obs[layers][64]{};
    for (unsigned i = 0; i < 8; ++i) clean_obs[0][i] = {72u + i, 1.f};
    const uint64_t lh_before = cache.stats().layer_hits;
    const uint64_t eh_before = cache.stats().expert_hits;
    cache.record_hit_window(0, 1, 1, &clean_obs[0][0]);
    assert(cache.stats().layer_hits == lh_before + 1 && cache.stats().expert_hits == eh_before + 8);
    // Bombard layer 0 with 40 distinct one-shot Probationary misses (> 16 probationary slots in 64-slot bucket).
    for (uint32_t cold = 0; cold < 40; ++cold) {
      assert(cache.ensure_layer_experts(0, &cold, 1, err));
    }
    auto cur_map = contents<int32_t>(cache.slot_table_buf());
    for (uint32_t hot_e = 72; hot_e < 80; ++hot_e) {
      assert(cur_map[0 * 256 + hot_e] >= 0);
      assert(cur_map[2 * 256 + hot_e] >= 0);
    }
    // Hitting a Probationary expert (39) a second time promotes it to Protected so it survives another scan.
    uint32_t promo = 39;
    assert(cache.ensure_layer_experts(0, &promo, 1, err));
    for (uint32_t cold = 0; cold < 30; ++cold) {
      assert(cache.ensure_layer_experts(0, &cold, 1, err));
    }
    assert(contents<int32_t>(cache.slot_table_buf())[0 * 256 + promo] >= 0);
    verify_cache(cache, a, g);
  }
  cache.shutdown();

  // Persistent Exclusive L2 NVMe Cache tests:
  // 1) MAKO_L2_CACHE=0 completely disables L2 read/write.
  {
    setenv("MAKO_L2_CACHE", "0", 1);
    assert(cache.init(device, g.path(), a, min, &profile, err));
    assert(cache.stats().nvme_mirror_bytes == 0 && cache.stats().l2_written_bytes == 0);
    auto cur_map = contents<int32_t>(cache.slot_table_buf());
    uint32_t miss_e = 0;
    for (uint32_t cand = 0; cand < width; ++cand) {
      if (cur_map[0 * 256 + cand] < 0) {
        miss_e = cand;
        break;
      }
    }
    assert(cache.ensure_layer_experts(0, &miss_e, 1, err));
    assert(cache.stats().l2_nvme_hits == 0 && cache.stats().l2_written_bytes == 0 &&
           cache.stats().l3_external_read_bytes == a.layers[0].total_exp_bytes);
    verify_cache(cache, a, g);
    cache.shutdown();
    unsetenv("MAKO_L2_CACHE");
  }

  if (fs::space(getenv("HOME")).available > (28ull << 30)) {
    const std::string l2_promo_dir = std::string(getenv("HOME")) + "/l2_promo";
    setenv("MAKO_L2_CACHE_DIR", l2_promo_dir.c_str(), 1);
    setenv("MAKO_L2_PREFILL", "0", 1);

    // 2) L3 miss + L1 victim promotion persists across restarts with zero redundant writes.
    uint32_t miss_e = width;
    {
      assert(cache.init(device, g.path(), a, min, &profile, err));
      assert(cache.stats().nvme_mirror_bytes == 0);
      auto cur_map = contents<int32_t>(cache.slot_table_buf());
      for (uint32_t cand = 0; cand < width; ++cand) {
        if (cur_map[0 * 256 + cand] < 0) {
          miss_e = cand;
          break;
        }
      }
      assert(miss_e < width);
      assert(cache.ensure_layer_experts(0, &miss_e, 1, err));
      assert(cache.stats().l2_nvme_hits == 0 &&
             cache.stats().l3_external_read_bytes == a.layers[0].total_exp_bytes);
      // Idle-gated default suppresses concurrent APFS pwrite during active trap window (< 250 ms).
      assert(cache.stats().l2_written_bytes == 0);
      verify_cache(cache, a, g);
      cache.shutdown();  // drains promo_q and fsyncs L2HeaderV1
    }
    const std::string l2_file = resolve_l2_cache_path(a.model_fingerprint);
    struct stat l2_st{};
    assert(!stat(l2_file.c_str(), &l2_st) && (l2_st.st_mode & 0777) == 0600);

    // Re-open fresh cache on the same L2 directory: verify zero rewrite and L2 preadv hit.
    {
      assert(cache.init(device, g.path(), a, min, &profile, err));
      assert(cache.stats().nvme_mirror_bytes >= a.layers[0].total_exp_bytes);
      assert(cache.stats().l2_written_bytes == 0);
      assert(contents<int32_t>(cache.slot_table_buf())[0 * 256 + miss_e] < 0);
      assert(cache.ensure_layer_experts(0, &miss_e, 1, err));
      assert(cache.stats().l2_nvme_hits == 1 &&
             cache.stats().l2_nvme_read_bytes == a.layers[0].total_exp_bytes &&
             cache.stats().l3_external_read_bytes == 0);
      verify_cache(cache, a, g);
      cache.shutdown();
    }

    // 3) Corrupted L2 header is cleanly rejected and recreated empty.
    {
      std::fstream f(l2_file, std::ios::in | std::ios::out | std::ios::binary);
      f.seekp(24);
      char bad = 0x5A;
      f.write(&bad, 1);
    }
    {
      assert(cache.init(device, g.path(), a, min, &profile, err));
      assert(cache.stats().nvme_mirror_bytes == 0 && cache.stats().l2_written_bytes == 0);
      verify_cache(cache, a, g);
      cache.shutdown();
    }

    // 4) Exclusive background non-L1 prefill populates 100% of non-L1 experts and 0 L1 duplicates.
    const std::string l2_excl_dir = std::string(getenv("HOME")) + "/l2_excl";
    setenv("MAKO_L2_CACHE_DIR", l2_excl_dir.c_str(), 1);
    setenv("MAKO_L2_PREFILL", "1", 1);
    setenv("MAKO_L2_WAIT_PREFILL", "1", 1);
    {
      assert(cache.init(device, g.path(), a, min, &profile, err));
      auto hot = std::make_unique<ExpertProfile>(profile);
      uint32_t e = 79;
      float v = 1;
      for (int i = 0; i < 2048; ++i) hot->record_layer_token(0, &e, &v, 1, false);
      cache.maybe_mirror_hot_experts_to_nvme(*hot);
      // Each bucket has 2 * 80 = 160 logical experts and 64 L1 slots -> exactly 96 non-L1 experts.
      const uint64_t expected_non_l1 = 96ull * (a.buckets[0].total_exp_bytes + a.buckets[1].total_exp_bytes);
      for (int i = 0; i < 500 && cache.stats().nvme_mirror_bytes < expected_non_l1; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      assert(cache.stats().nvme_mirror_bytes == expected_non_l1);
      // Collect 32 non-L1 experts from layer 2 and verify all 32 are served from L2 with 0 L3 reads.
      auto cur_map = contents<int32_t>(cache.slot_table_buf());
      uint32_t non_l1[32]{};
      uint32_t cnt = 0;
      for (uint32_t cand = 0; cand < width && cnt < 32; ++cand) {
        if (cur_map[2 * 256 + cand] < 0) non_l1[cnt++] = cand;
      }
      assert(cnt == 32);
      assert(cache.ensure_layer_experts(2, non_l1, cnt, err));
      assert(cache.stats().l2_nvme_hits == cnt && cache.stats().l3_external_read_bytes == 0);
      verify_cache(cache, a, g);
      cache.shutdown();
    }

    // 5) Clock slot recycling when L2 hits MAKO_L2_MAX_GIB cap: bounded file size, evictions > 0, bit-exact reload.
    const std::string l2_evict_dir = std::string(getenv("HOME")) + "/l2_evict";
    setenv("MAKO_L2_CACHE_DIR", l2_evict_dir.c_str(), 1);
    setenv("MAKO_L2_PREFILL", "0", 1);
    setenv("MAKO_L2_WRITE_POLICY", "eager", 1);
    setenv("MAKO_L2_MAX_GIB", "0.001", 1);  // 1 MiB cap (~8 synthetic experts past 128 KiB header)
    {
      assert(cache.init(device, g.path(), a, min, &profile, err));
      auto cur_map = contents<int32_t>(cache.slot_table_buf());
      std::vector<uint32_t> layer0_misses;
      for (uint32_t cand = 0; cand < width && layer0_misses.size() < 24; ++cand) {
        if (cur_map[0 * 256 + cand] < 0) layer0_misses.push_back(cand);
      }
      assert(layer0_misses.size() >= 16);
      for (uint32_t e : layer0_misses) {
        assert(cache.ensure_layer_experts(0, &e, 1, err));
      }
      verify_cache(cache, a, g);
      cache.shutdown();  // drains promo_q, runs Clock recycling, and fsyncs L2HeaderV1

      const std::string evict_file = resolve_l2_cache_path(a.model_fingerprint);
      struct stat ev_st{};
      assert(!stat(evict_file.c_str(), &ev_st));
      assert(uint64_t(ev_st.st_size) <= uint64_t(0.001 * double(1ull << 30)) + 4096ull);

      // Re-open on same capped L2 file: header must pass validation and most recent promoted experts hit L2 bit-exactly.
      assert(cache.init(device, g.path(), a, min, &profile, err));
      assert(cache.stats().nvme_mirror_bytes > 0);
      uint32_t last_promoted = layer0_misses.back();
      if (contents<int32_t>(cache.slot_table_buf())[0 * 256 + last_promoted] < 0) {
        assert(cache.ensure_layer_experts(0, &last_promoted, 1, err));
        assert(cache.stats().l2_nvme_hits >= 1);
      }
      // Trigger additional misses in the re-opened session to verify live l2_evictions counter > 0.
      for (uint32_t cand = 0; cand < width; ++cand) {
        if (contents<int32_t>(cache.slot_table_buf())[0 * 256 + cand] < 0) {
          assert(cache.ensure_layer_experts(0, &cand, 1, err));
        }
      }
      for (int w = 0; w < 200 && cache.stats().l2_evictions == 0; ++w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      const uint64_t evictions_pass1 = cache.stats().l2_evictions;
      assert(evictions_pass1 > 0);
      // Cycle layer0_misses again after Clock eviction to verify l2_pending was cleanly cleared
      // (even if an expert was already cached or recycled) and experts can re-promote via Clock.
      for (uint32_t e : layer0_misses) {
        assert(cache.ensure_layer_experts(0, &e, 1, err));
      }
      for (int w = 0; w < 200 && cache.stats().l2_evictions <= evictions_pass1; ++w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      assert(cache.stats().l2_evictions > evictions_pass1);
      verify_cache(cache, a, g);
      cache.shutdown();
    }
    unsetenv("MAKO_L2_CACHE_DIR");
    unsetenv("MAKO_L2_PREFILL");
    unsetenv("MAKO_L2_WAIT_PREFILL");
    unsetenv("MAKO_L2_WRITE_POLICY");
    unsetenv("MAKO_L2_MAX_GIB");
  }

  // 6) Bounded external-USB synchronous warmup (MAKO_EXTERNAL_WARM_MIB):
  //    leaves uncached slots empty ({key = -1}), preserves hot Protected experts, fills empty slots
  //    first on demand without evicting Protected slots, and trims cleanly under pressure.
  {
    setenv("MAKO_L2_CACHE", "0", 1);
    setenv("MAKO_EXTERNAL_WARM_MIB", "1.0", 1);
    assert(cache.init(device, g.path(), a, budget, &profile, err));
    const uint64_t cap_limit = (1024ull << 10) + a.buckets[0].total_exp_bytes + a.buckets[1].total_exp_bytes;
    assert(cache.stats().resident_bytes > 0 && cache.stats().resident_bytes <= cap_limit);
    assert(cache.stats().resident_bytes < cache.stats().capacity_bytes);
    // Both Bucket 0 (layers 0, 2) and Bucket 1 (layers 1, 3) receive proportional hot-expert warmup.
    auto* smap = contents<int32_t>(cache.slot_table_buf());
    assert(smap[0 * 256 + 72] >= 0 && smap[2 * 256 + 72] >= 0);
    assert(smap[1 * 256 + 72] >= 0 && smap[3 * 256 + 72] >= 0);
    verify_cache(cache, a, g);
    // Demand-fault 8 cold experts into empty L1 slots without evicting Protected expert 72.
    const uint64_t res_before = cache.stats().resident_bytes;
    uint32_t cold_ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    assert(cache.ensure_layer_experts(0, cold_ids, 8, err));
    assert(cache.stats().resident_bytes == res_before + 8ull * a.layers[0].total_exp_bytes);
    assert(contents<int32_t>(cache.slot_table_buf())[0 * 256 + 72] >= 0);
    verify_cache(cache, a, g);
    assert(cache.trim_under_pressure(0.5) > 0);
    verify_cache(cache, a, g);
    cache.shutdown();
    unsetenv("MAKO_EXTERNAL_WARM_MIB");
    unsetenv("MAKO_L2_CACHE");
  }
  reinterpret_cast<void (*)(void*, SEL)>(objc_msgSend)(device, sel_registerName("release"));
}
void verify_output(const GgufFile& g, const PrunePlan& plan, const std::string& path) {
  GgufFile slim;
  std::string err;
  ExpertModelLayout a;
  assert(slim.open(path, err) && inspect_qwen4_expert_layout(slim, a, err));
  assert(a.is_pruned && a.file_size == plan.est_output_file_bytes && a.has_external_ple == plan.external_ple);
  std::vector<std::string> arr;
  assert(slim.get_string_array("test.array", arr) && arr == std::vector<std::string>({"a", "bc"}));
  for (auto& t : g.tensors()) {
    auto dest = slim.find_tensor(t.name);
    if (plan.external_ple && t.name == "per_layer_token_embd.weight") {
      assert(!dest && a.external_ple_path == fs::canonical(g.path()) &&
             a.external_ple_offset == t.file_offset && a.external_ple_bytes == t.n_bytes);
      continue;
    }
    assert(dest && dest->type == t.type && dest->file_offset % 64 == 0);
    if (!t.name.starts_with("blk.")) {
      assert(dest->n_bytes == t.n_bytes && !memcmp(g.tensor_data(t), slim.tensor_data(*dest), t.n_bytes));
      continue;
    }
    auto& d = plan.layers.at(t.name[4] - '0');
    assert(dest->dims[t.n_dims - 1] == d.kept_experts);
    auto size = t.n_bytes / width;
    for (size_t i = 0; i < d.kept_ids.size(); ++i)
      assert(!memcmp(g.tensor_data(t) + d.kept_ids[i] * size, slim.tensor_data(*dest) + i * size, size));
  }
}
void test_ggml() {
  using T = GgmlType;
  struct TypeInfo { T type; const char* name; unsigned block, bytes; };
  constexpr TypeInfo types[] = {
    {T::F32, "F32", 1, 4},
    {T::F16, "F16", 1, 2},
    {T::BF16, "BF16", 1, 2},
    {T::I8, "I8", 1, 1},
    {T::I16, "I16", 1, 2},
    {T::I32, "I32", 1, 4},
    {T::I64, "I64", 1, 8},
    {T::F64, "F64", 1, 8},
    {T::Q4_0, "Q4_0", 32, 18},
    {T::Q4_1, "Q4_1", 32, 20},
    {T::Q5_0, "Q5_0", 32, 22},
    {T::Q5_1, "Q5_1", 32, 24},
    {T::Q8_0, "Q8_0", 32, 34},
    {T::Q8_1, "Q8_1", 32, 36},
    {T::IQ4_NL, "IQ4_NL", 32, 18},
    {T::MXFP4, "MXFP4", 32, 17},
    {T::Q2_K, "Q2_K", 256, 84},
    {T::Q3_K, "Q3_K", 256, 110},
    {T::Q4_K, "Q4_K", 256, 144},
    {T::Q5_K, "Q5_K", 256, 176},
    {T::Q6_K, "Q6_K", 256, 210},
    {T::Q8_K, "Q8_K", 256, 292},
    {T::IQ2_XXS, "IQ2_XXS", 256, 66},
    {T::IQ2_XS, "IQ2_XS", 256, 74},
    {T::IQ3_XXS, "IQ3_XXS", 256, 98},
    {T::IQ1_S, "IQ1_S", 256, 50},
    {T::IQ3_S, "IQ3_S", 256, 110},
    {T::IQ2_S, "IQ2_S", 256, 82},
    {T::IQ4_XS, "IQ4_XS", 256, 136},
    {T::IQ1_M, "IQ1_M", 256, 56},
    {T::TQ1_0, "TQ1_0", 256, 54},
    {T::TQ2_0, "TQ2_0", 256, 66},
  };
  static_assert(std::size(types) == 32);
  for (auto t : types) {
    assert(std::string_view(ggml_type_name(t.type)) == t.name);
    assert(ggml_type_block_size(t.type) == t.block && ggml_type_byte_size(t.type) == t.bytes);
  }
  constexpr T expert[] = {T::Q4_K, T::Q5_K, T::Q6_K, T::Q8_0, T::F16, T::BF16, T::F32, T::Q4_0,
                          T::Q5_0, T::Q4_1, T::Q5_1, T::Q2_K, T::Q3_K, T::IQ4_NL, T::IQ4_XS};
  static_assert(std::size(expert) == kNumExpertQuantTypes);
  uint32_t fmt;
  for (unsigned i = 0; i < std::size(expert); ++i) {
    assert(expert_quant_fmt(expert[i], fmt) && fmt == i);
    assert(expert_row_bytes(expert[i], 256) == 256 / ggml_type_block_size(expert[i]) * ggml_type_byte_size(expert[i]));
  }
  uint8_t raw[600]{};
  auto p = raw + 1;  // Deliberately misaligned, including the second Q3_K block.
  float y[512]{};
  auto half = [&](int offset, _Float16 d) { std::memcpy(p + offset, &d, 2); };
  assert(!expert_quant_fmt(T::IQ2_XS, fmt) && !ggml_dequantize_row_f32(T::IQ2_XS, p, y, 256));
  assert(!ggml_dequantize_row_f32(T::Q2_K, p, y, 255));
  assert(!ggml_dequantize_row_f32(T::F32, nullptr, y, 1));
  float f = -3.5f;
  assert(ggml_dequantize_row_f32(T::F32, &f, y, 1) && y[0] == f);
  half(0, f);
  assert(ggml_dequantize_row_f32(T::F16, p, y, 1) && y[0] == f);
  uint16_t bf = 0xc060;
  assert(ggml_dequantize_row_f32(T::BF16, &bf, y, 1) && y[0] == f);
  half(0, 2);
  p[2] = 0x81;
  assert(ggml_dequantize_row_f32(T::Q8_0, p, y, 32) && y[0] == -254);
  for (auto type : {T::Q4_0, T::Q4_1, T::Q5_0, T::Q5_1}) {
    bool five = type == T::Q5_0 || type == T::Q5_1, affine = type == T::Q4_1 || type == T::Q5_1;
    half(2, -3);
    uint32_t bits = five ? 0x80010002u : 0;
    if (five) std::memcpy(p + (affine ? 4 : 2), &bits, 4);
    for (int j = 0; j < 16; ++j) p[ggml_type_byte_size(type) - 16 + j] = j | ((15-j) << 4);
    assert(ggml_dequantize_row_f32(type, p, y, 32));
    for (int j = 0; j < 32; ++j) {
      int code = (j < 16 ? j : 31-j) + 16 * int((bits >> j) & 1);
      assert(y[j] == code * 2 + (affine ? -3 : five ? -32 : -16));
    }
  }
  constexpr int lut[] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
  for (auto type : {T::IQ4_NL, T::IQ4_XS}) {
    unsigned groups = type == T::IQ4_NL ? 1 : 8;
    p[2] = p[3] = 0xe4;
    for (int j = 0; j < 4; ++j) p[4+j] = 0x10 + 0x22*j;
    for (unsigned j = 0; j < groups * 16; ++j) p[(groups == 1 ? 2 : 8) + j] = 0xf0 - 15*(j%16);
    assert(ggml_dequantize_row_f32(type, p, y, groups*32));
    for (int i = 0; i < int(groups)*32; ++i) {
      int g = i/32, scale = groups == 1 ? 1 : 16*(g%4)+g-32;
      assert(y[i] == 2 * scale * lut[i%32 < 16 ? i%16 : 15-i%16]);
    }
  }
  for (int i = 0; i < 16; ++i) p[i] = i | ((15-i) << 4);
  for (int j = 0; j < 64; ++j) p[16+j] = j < 32 ? 0xe4 : 0x1b;
  half(80, 2);
  half(82, 0.5);
  assert(ggml_dequantize_row_f32(T::Q2_K, p, y, 256));
  for (int i = 0; i < 256; ++i)
    assert(y[i] == 2*(i/16)*(i < 128 ? i/32 : 7-i/32) - 0.5f*(15-i/16));
  for (int b = 0; b < 2; ++b) {
    auto q = p + b*110;
    for (int i = 0; i < 32; ++i) q[i] = 1 << (i%8);
    std::memset(q+32, 0xe4, 64);
    for (int i = 0; i < 8; ++i) q[96+i] = i | ((i+8)<<4);
    std::memset(q+104, 0xe4, 4);
    half(b*110+108, b+1);
  }
  assert(ggml_dequantize_row_f32(T::Q3_K, p, y, 512));
  for (int i = 0; i < 512; ++i) {
    int group = i/16%16;
    assert(y[i] == (1+i/256)*(group+16*(group/4)-32)*(group/2%4-(group/2 == i%8 ? 0 : 4)));
  }
  for (auto t : {T::Q4_K, T::Q5_K}) {
    std::memset(p, 0, 176);
    half(0, 2);
    half(2, 1);
    p[4] = 0x81;
    p[8] = 0x42;
    p[12] = 0x43;
    if (t == T::Q5_K) p[16] = 0x10;
    std::memset(p+ggml_type_byte_size(t)-128, 0x21, 128);
    assert(ggml_dequantize_row_f32(t, p, y, 256) && y[0] == 0);
    assert(y[128] == 2*35*(t == T::Q5_K ? 17 : 1)-20);
  }
  std::memset(p, 0x21, 128);
  std::memset(p+128, 0xe4, 64);
  std::memset(p+192, 0xfe, 16);
  half(208, 0.5);
  assert(ggml_dequantize_row_f32(T::Q6_K, p, y, 256));
  for (int i = 0; i < 256; ++i) assert(y[i] == 32-(1+i/64%2+16*(i/32%4)));

  float x[512]{};
  for (int i = 0; i < 256; ++i) x[i] = 15*(i%4)-15;
  ggml_quantize_row_q2_k(x, p, 512);
  assert(p[0] == 0xff && p[80] == 0 && p[81] == 0x3c && p[82] == 0 && p[83] == 0x3c);
  assert(ggml_dequantize_row_f32(T::Q2_K, p, y, 512) && std::equal(x, x+512, y));
  for (int i = 0; i < 512; ++i) x[i] = i < 256 ? -15.f : std::sin(i * 0.4f);
  ggml_quantize_row_q2_k(x, p, 512);
  assert(ggml_dequantize_row_f32(T::Q2_K, p, y, 512));
  double error = 0;
  for (int i = 0; i < 512; ++i) {
    if (i < 256) assert(y[i] == -15);
    error += (x[i]-y[i])*(x[i]-y[i]);
  }
  assert(error / 256 < 0.05);
}

void test_shards(const std::string& dir) {
  std::string a = dir + "/tiny-00001-of-00002.gguf", b = dir + "/tiny-00002-of-00002.gguf", err;
  std::vector<std::string> shards;
  assert(resolve_gguf_split_shards("plain.gguf", shards, err) && shards == std::vector<std::string>{"plain.gguf"});
  Fixture primary(a, 1, 8);
  assert(!resolve_gguf_split_shards(a, shards, err) && shards.empty() && err.find(b) != std::string::npos);
  Fixture second(b, 1, 16);
  assert(resolve_gguf_split_shards(b, shards, err) && shards.size() == 2 && shards[0] == a && shards[1] == b);
  unsigned seen = 0;
  for (const auto& model : list_local_gguf_models()) {
    assert(model.blob_path != b);
    if (model.blob_path == a) {
      ++seen;
      assert(model.size_bytes == fs::file_size(a) + fs::file_size(b));
    }
  }
  assert(seen == 1);
  fs::remove(a);
  fs::remove(b);
}

void test_routed_formats(const std::string& root) {
  using T = GgmlType;
  const auto path = root + "/formats.gguf";
  for (auto type : {T::Q4_K, T::Q5_K, T::Q6_K, T::Q8_0, T::Q4_0, T::Q5_0, T::Q4_1, T::Q5_1,
                    T::Q2_K, T::Q3_K, T::IQ4_NL, T::IQ4_XS, T::IQ2_XXS, T::F16, T::BF16, T::F32}) {
    Fixture fixture(path, 1, 8, type);
    GgufFile g;
    ExpertModelLayout layout;
    std::string err;
    assert(g.open(path, err));
    const bool supported = type != T::IQ2_XXS && type != T::F16 && type != T::BF16 && type != T::F32;
    assert(inspect_qwen4_expert_layout(g, layout, err) == supported);
    if (supported) {
      assert(layout.buckets.size() == 1 && layout.buckets[0].gu_type == type &&
             layout.buckets[0].down_type == type && layout.buckets[0].up_type == type);
    } else {
      assert(!err.empty());
    }
  }
}

void test_soft_moe(const std::string& root) {
  using P = SoftMoePolicy;
  const auto path = root + "/soft.gguf";
  Fixture fixture(path, 2, 16);
  std::string err;
  GgufFile g;
  ExpertModelLayout layout;
  assert(g.open(path, err) && inspect_qwen4_expert_layout(g, layout, err));
  // Give each expert three distinguishable matrices with increasing distortion.
  // Keep all other blocks zero to make the reference sum easy to audit.
  g.close();
  {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    for (auto& l : layout.layers) {
      for (unsigned e = 0; e < 16; ++e) {
        l.structural_prior[e] = 16 - e;
        unsigned k = 0;
        for (auto off : {l.gate_file_off, l.up_file_off, l.down_file_off}) {
          bool q6 = k == 2 && l.down_type == GgmlType::Q6_K;
          std::vector<uint8_t> bytes(k == 2 ? l.down_exp_bytes : l.gate_exp_bytes);
          _Float16 d = (16+e) * (k+1);
          std::memcpy(bytes.data() + (q6 ? 208 : 0), &d, 2);
          if (q6) {
            std::fill_n(bytes.data()+128, 64, 0xaa);
            std::fill_n(bytes.data()+192, 16, 1);
          } else {
            std::fill_n(bytes.data()+4, 8, 1);
          }
          for (int j = 0; j < 128; ++j) bytes[(q6 ? 0 : 16)+j] = (j%16)*17;
          f.seekp(off + e * bytes.size());
          f.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
          ++k;
        }
      }
    }
    assert(f);
  }
  assert(g.open(path, err));
  const auto fp = layout.model_fingerprint;
  unsetenv("MAKO_Q2_CACHE_DIR");
  setenv("MAKO_L2_CACHE_DIR", root.c_str(), 1);
  const fs::path fallback = resolve_q2_cache_path(fp);
  assert(fallback.parent_path() == root && resolve_q2_cache_path(fp, path) == fallback);
  // Exercise the external prefix while keeping every write in the temporary fixture.
  const auto external = "/Volumes/.." + path;
  assert(is_external_volume_path(external) && fs::equivalent(external, path));
  const auto colocated = fs::path(external).parent_path() / ".mako_cache" / fallback.filename();
  const auto resolved = resolve_q2_cache_path(fp, external);
  assert(resolved == (fs::space(root).available >= (12ull << 30) ? colocated : fallback));
  assert(std::ofstream(colocated).good());
  setenv("MAKO_L2_CACHE_DIR", "off", 1);
  assert(resolve_q2_cache_path(fp, external) == colocated && resolve_q2_cache_path(fp, path).empty());
  setenv("MAKO_Q2_CACHE_DIR", "off", 1);
  assert(resolve_q2_cache_path(fp, external).empty());
  setenv("MAKO_Q2_CACHE_DIR", root.c_str(), 1);
  assert(resolve_q2_cache_path(fp, external) == fallback);
  fs::remove(colocated);
  unsetenv("MAKO_Q2_CACHE_DIR");
  unsetenv("MAKO_L2_CACHE_DIR");
  assert(resolve_q2_cache_path(fp).starts_with(root + "/Library/Caches/Mako/hot_experts/"));
  setenv("MAKO_Q2_CACHE_DIR", root.c_str(), 1);
  const auto cache = resolve_q2_cache_path(fp);
  auto device = MTLCreateSystemDefaultDevice();
  assert(device);
  SoftMoeManager m;
  constexpr uint64_t matrix = 84 * 256, base = 3 * matrix * 32;
  const auto budget = (base + layout.routed_expert_bytes) / 2;
  std::atomic<bool> cancel{false};
  std::atomic_flag in_callback{};
  std::vector<std::pair<std::string, uint32_t>> events;
  std::string stop_phase = "soft_moe_transcode";
  auto progress = [&](const char* phase, uint32_t done, uint32_t total) {
    assert(!in_callback.test_and_set());
    assert(total == 2 && done <= total);
    events.emplace_back(phase, done);
    if (phase == stop_phase && done == 1) cancel.store(true, std::memory_order_release);
    in_callback.clear();
  };
  const decltype(events) transcode{{"soft_moe_transcode", 0}, {"soft_moe_transcode", 1},
                                    {"soft_moe_transcode", 2}};
  const decltype(events) bind{{"soft_moe_bind", 0}, {"soft_moe_bind", 1}, {"soft_moe_bind", 2}};
  auto check_cancel = [&](bool hit) {
    events.clear();
    cancel = false;
    assert(!m.init(device, path, layout, budget, P::HYBRID, nullptr, err, 42, progress, &cancel));
    assert(cancel && err == "model load cancelled" && !m.active() && !m.entry_table_buf());
    assert(fs::exists(cache) == hit);
    const auto& expected = hit ? bind : transcode;
    assert(events.size() == 2 && std::equal(events.begin(), events.end(), expected.begin()));
    cancel = false;
    stop_phase.clear();
  };
  check_cancel(false);
  auto load = [&](P policy, uint64_t bytes, const ExpertProfile* profile = nullptr, unsigned seed = 42) {
    events.clear();
    assert(m.init(device, path, layout, bytes, policy, profile, err, seed, progress, &cancel));
    decltype(events) expected;
    if (!m.stats().q2cache_hit) expected = transcode;
    expected.insert(expected.end(), bind.begin(), bind.end());
    assert(events == expected);
    const auto& s = m.stats();
    assert(m.active() && s.active && s.policy == soft_moe_policy_name(policy));
    assert(s.total_experts == 32 && s.hot_native_experts + s.cold_q2_experts == 32);
    assert(s.orig_routed_bytes == layout.routed_expert_bytes);
    assert(s.hot_native_bytes + s.cold_q2_bytes <= std::max(base, bytes));
    assert(s.cold_q2_bytes == s.cold_q2_experts * 3 * matrix);
    assert(m.cold_q2_gate_buf() && m.cold_q2_up_buf() && m.cold_q2_down_buf());
    assert(!m.native_bucket_gate_buf(kMaxExpertBuckets));
    auto entries = contents<SoftExpertEntry>(m.entry_table_buf());
    uint32_t mask = 0, cold = 0;
    for (auto& l : layout.layers) {
      uint32_t hot = 0;
      const auto bid = l.bucket_id;
      assert(m.native_bucket_gate_buf(bid) && m.native_bucket_up_buf(bid) && m.native_bucket_down_buf(bid));
      for (unsigned e = 0; e < 16; ++e) {
        const auto& entry = entries[l.layer_idx*256+e];
        if (entry.is_cold_q2) {
          assert(entry.is_cold_q2 == 1 && entry.gu_fmt == 11 && entry.down_fmt == 11 && entry.slot == cold++);
        } else {
          assert(entry.gu_fmt == l.gu_fmt && entry.down_fmt == l.down_fmt && entry.slot == hot++);
          mask |= 1u << (l.layer_idx*16+e);
          auto check = [&](void* buf, uint64_t off, uint64_t size) {
            assert(!std::memcmp(contents<uint8_t>(buf)+entry.slot*size, g.mapped_base()+off+e*size, size));
          };
          check(m.native_bucket_gate_buf(bid), l.gate_file_off, l.gate_exp_bytes);
          check(m.native_bucket_up_buf(bid), l.up_file_off, l.up_exp_bytes);
          check(m.native_bucket_down_buf(bid), l.down_file_off, l.down_exp_bytes);
        }
      }
    }
    assert(cold == s.cold_q2_experts);
    return mask;
  };
  assert(load(P::UNIFORM_Q2, layout.routed_expert_bytes) == 0);
  assert(!m.stats().q2cache_hit && m.stats().transcode_ms > 0);
  struct stat st{};
  assert(!stat(cache.c_str(), &st) && (st.st_mode & 0777) == 0600 && st.st_size == 131376 + base);
  std::ifstream file(cache, std::ios::binary);
  char magic[4];
  file.read(magic, 4);
  assert(!std::memcmp(magic, "MKQ2", 4));
  file.seekg(131376);
  double total = 0;
  for (const auto& l : layout.layers) {
    for (unsigned e = 0; e < 16; ++e) {
      auto check = [&](void* buf, uint64_t off, uint64_t size, GgmlType type) {
        auto ptr = contents<uint8_t>(buf) + (l.layer_idx*16+e)*matrix;
        std::vector<uint8_t> body(matrix);
        file.read(reinterpret_cast<char*>(body.data()), matrix);
        assert(file && !std::memcmp(body.data(), ptr, matrix));
        float src[256], dst[256];
        assert(ggml_dequantize_row_f32(type, g.mapped_base()+off+e*size, src, 256));
        assert(ggml_dequantize_row_f32(GgmlType::Q2_K, ptr, dst, 256));
        for (int j = 0; j < 256; ++j) {
          double diff = double(src[j]) - dst[j];
          total += diff*diff;
        }
      };
      check(m.cold_q2_gate_buf(), l.gate_file_off, l.gate_exp_bytes, l.gu_type);
      check(m.cold_q2_up_buf(), l.up_file_off, l.up_exp_bytes, l.up_type);
      check(m.cold_q2_down_buf(), l.down_file_off, l.down_exp_bytes, l.down_type);
    }
  }
  file.close();
  assert(total > 0 && m.stats().total_qerr_frob2 == total && !m.stats().retained_qerr_fraction);
  stop_phase = "soft_moe_bind";
  check_cancel(true);
  const auto by_error = load(P::QUANT_ERR, budget);
  assert(m.stats().q2cache_hit && !m.stats().transcode_ms && m.stats().total_qerr_frob2 == total);
  assert(by_error == 0xff00ff00u && m.stats().retained_qerr_fraction > 0.5);
  assert(load(P::HYBRID, budget) == by_error);
  assert(load(P::REAP_SALIENCY, budget) == 0x00ff00ffu);
  auto profile = std::make_unique<ExpertProfile>();
  uint32_t counts[] = {16,16};
  profile->reset(fp, 2, counts);
  uint32_t ids[] = {0,2,4,6,8,10,12,14};
  float scores[] = {1,1,1,1,1,1,1,1};
  auto observe = [&](unsigned tokens) {
    for (unsigned t = 0; t < tokens; ++t)
      for (unsigned l = 0; l < 2; ++l) profile->record_layer_token(l, ids, scores, 8, true);
  };
  assert(profile->observed_tokens() == 0 && load(P::HYBRID, budget, profile.get()) == by_error);
  observe(1);
  assert(load(P::REAP_SALIENCY, budget, profile.get()) == 0x55555555u);
  assert(load(P::HYBRID, budget, profile.get()) == by_error);
  observe(511);
  // At 512 tokens, the blend promotes expert 6 over 9 in both layers.
  assert(load(P::HYBRID, budget, profile.get()) == 0xfd40fd40u);
  observe(1536);
  assert(load(P::HYBRID, budget, profile.get()) == 0x55555555u);
  observe(2048);
  assert(profile->observed_tokens() == 4096 && load(P::HYBRID, budget, profile.get()) == 0x55555555u);
  // Equal saliency: the residual error term prefers the most distorted expert.
  const auto one_hot = base + layout.layers[0].total_exp_bytes - 3 * matrix;
  assert(load(P::HYBRID, one_hot, profile.get()) == (1u << 14));
  profile->reset(fp ^ 1, 2, counts);
  observe(4096);
  assert(load(P::HYBRID, budget, profile.get()) == by_error);
  auto random = load(P::RANDOM, budget);
  assert(random == load(P::RANDOM, budget) && random != load(P::RANDOM, budget, nullptr, 43));
  assert(load(P::QUANT_ERR, layout.routed_expert_bytes) == UINT32_MAX && m.stats().retained_qerr_fraction == 1);
  assert(load(P::QUANT_ERR, 0) == 0);
  const auto delta = layout.layers[0].total_exp_bytes - 3 * matrix;
  assert(load(P::QUANT_ERR, budget + delta) == (by_error | 0x80u));
  {
    std::fstream corrupt(cache, std::ios::in | std::ios::out | std::ios::binary);
    corrupt.seekp(296);
    corrupt.put(char(0xff));
  }
  assert(load(P::QUANT_ERR, budget) == by_error && !m.stats().q2cache_hit);
  fs::resize_file(cache, 131376);
  assert(load(P::QUANT_ERR, budget) == by_error && !m.stats().q2cache_hit);
  fs::remove(cache);
  unsetenv("MAKO_Q2_CACHE_DIR");
  setenv("MAKO_L2_CACHE_DIR", root.c_str(), 1);
  const bool enough_space = fs::space(root).available >= (24ull << 30);
  assert(load(P::HYBRID, budget) == by_error && !m.stats().q2cache_hit);
  assert(fs::exists(cache) == enough_space);
  fs::remove(cache);
  unsetenv("MAKO_L2_CACHE_DIR");
  setenv("MAKO_Q2_CACHE_DIR", "off", 1);
  assert(resolve_q2_cache_path(fp).empty());
  assert(load(P::HYBRID, budget) == by_error && !m.stats().q2cache_hit && !fs::exists(cache));
  assert(m.stats().total_qerr_frob2 == total);
  m.shutdown();
  assert(!m.active() && !m.entry_table_buf() && !m.cold_q2_up_buf() && !m.stats().active);
  layout.layers[0].gate_file_off = layout.file_size;
  assert(!m.init(device, path, layout, budget, P::HYBRID, nullptr, err) && !err.empty() && !m.active());
  unsetenv("MAKO_Q2_CACHE_DIR");
  reinterpret_cast<void (*)(void*, SEL)>(objc_msgSend)(device, sel_registerName("release"));
}

void run(const std::string& root) {
  setenv("HOME", root.c_str(), 1);
  setenv("MAKO_DATA_DIR", root.c_str(), 1);
  setenv("MAKO_MODELS_DIR", (root + "/models").c_str(), 1);
  setenv("OLLAMA_MODELS", root.c_str(), 1);
  unsetenv("MAKO_SLIM_MIN_TOKENS");
  auto dir = resolve_mako_models_dir();
  assert(dir == root + "/models");
  test_ggml();
  test_shards(dir);
  test_routed_formats(root);
  test_soft_moe(root);
  std::string path = root + "/tiny.gguf", err;
  Fixture fixture(path);
  GgufFile g;
  ExpertModelLayout a;
  assert(g.open(path, err) && inspect_qwen4_expert_layout(g, a, err));
  assert(a.n_trunk_layers == layers && a.buckets.size() == 2 && a.buckets[1].down_fmt == 2 &&
         a.layers[0].n_experts == width);
  uint64_t dense = 0;
  for (auto [off, len] : a.non_dynamic_warm_ranges) {
    dense += len;
    for (auto& t : g.tensors())
      if (t.name.find("_exps.") != std::string::npos || t.name.starts_with("per_layer_"))
        assert(off + len <= t.file_offset || off >= t.file_offset + t.n_bytes);
  }
  assert(dense == a.dense_gpu_bytes);
  auto fp = a.model_fingerprint;
  auto profile = std::make_unique<ExpertProfile>();
  uint32_t widths[layers] = {80, 80, 80, 80};
  profile->reset(fp, layers, widths);
  ExpertStepSlotObs obs[layers][8][8]{};
  for (auto& layer : obs)
    for (unsigned m = 0; m < 8; ++m)
      for (unsigned i = 0; i < 8; ++i) layer[m][i] = {m < 2 ? 79 - i : i, 1.f};
  profile->record_committed_batch(layers, 2, 8, &obs[0][0][0], true);
  profile->record_committed_batch(layers, 1, 8, &obs[0][0][0], false);
  assert(profile->observed_tokens() == 3 && profile->exact_saliency_tokens() == 2 &&
         profile->hits(3, 79) == 3 && !profile->hits(1, 0));
  assert(profile->saliency(2, 72) == 3 && profile->top_hot_experts_for_bucket(a, 0, 3).size() == 3);
  assert(!profile->evaluate_slim_readiness(a).ready);
  setenv("MAKO_SLIM_MIN_TOKENS", "3", 1);
  assert(profile->evaluate_slim_readiness(a).ready);
  auto file = resolve_expert_profile_path(fp);
  assert(profile->flush_if_needed(file, true));
  struct stat st{};
  assert(!stat(file.c_str(), &st) && (st.st_mode & 0777) == 0600);
  auto loaded = std::make_unique<ExpertProfile>();
  assert(!loaded->load_from_file(file, fp + 1) && loaded->load_from_file(file, fp) &&
         loaded->hits(2, 79) == 3);
  {
    std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(500);
    f.put(55);
  }
  assert(!loaded->load_from_file(file, fp) && loaded->observed_tokens() == 3);
  assert(profile->save_to_file(file));
  test_cache(g, a, *profile);
  test_wide_trap(root);
  PruneOptions opts;
  opts.source_gguf = path;
  PrunePlan plan;
  assert(solve_reap_prune_plan(a, *profile, opts, plan, err));
  assert(plan.mean_retained_coverage == 1 && plan.avg_kept_experts == 40);
  for (auto& d : plan.layers)
    assert(d.kept_ids.back() == 79 && std::is_sorted(d.kept_ids.begin(), d.kept_ids.end()));
  // Verify structural_prior tie-breaking on unhit experts prefers higher router norm over arbitrary index 0,
  // and --no-structural-prior / --metric hits ablation hooks behave deterministically.
  {
    ExpertModelLayout a_prior = a;
    for (uint32_t e = 0; e < width; ++e) a_prior.layers[0].structural_prior[e] = 0.001f;
    a_prior.layers[0].structural_prior[55] = 0.9f;
    PruneOptions prior_opts = opts;
    prior_opts.anchor_weight = 0.0;
    PrunePlan prior_plan;
    assert(solve_reap_prune_plan(a_prior, *profile, prior_opts, prior_plan, err));
    auto& ids0 = prior_plan.layers[0].kept_ids;
    assert(std::binary_search(ids0.begin(), ids0.end(), 55u));
    prior_opts.use_structural_prior = false;
    assert(solve_reap_prune_plan(a_prior, *profile, prior_opts, prior_plan, err));
    auto& ids0_noprior = prior_plan.layers[0].kept_ids;
    assert(!std::binary_search(ids0_noprior.begin(), ids0_noprior.end(), 55u));

    auto diff_prof = std::make_unique<ExpertProfile>();
    diff_prof->reset(fp, layers, widths);
    uint32_t e_hi_hits = 10, e_hi_sal = 20;
    float w_lo = 0.1f, w_hi = 50.0f;
    for (int t = 0; t < 10; ++t) diff_prof->record_layer_token(0, &e_hi_hits, &w_lo, 1, true);
    diff_prof->record_layer_token(0, &e_hi_sal, &w_hi, 1, true);
    PruneOptions ab_opts = opts;
    ab_opts.target_keep_ratio = 0.20;
    ab_opts.min_experts_per_layer = 8;
    ab_opts.uniform_width = true;
    ab_opts.anchor_weight = 0.0;
    ab_opts.use_structural_prior = false;
    PrunePlan sal_plan, hit_plan;
    assert(solve_reap_prune_plan(a, *diff_prof, ab_opts, sal_plan, err));
    ab_opts.use_hit_frequency_only = true;
    assert(solve_reap_prune_plan(a, *diff_prof, ab_opts, hit_plan, err));
    assert(std::binary_search(sal_plan.layers[0].kept_ids.begin(), sal_plan.layers[0].kept_ids.end(), 20u));
    assert(std::binary_search(hit_plan.layers[0].kept_ids.begin(), hit_plan.layers[0].kept_ids.end(), 10u));
  }
  // Verify sibling general-capability anchor profile auto-discovery & blending + --no-anchor disable.
  {
    auto anchor = std::make_unique<ExpertProfile>();
    anchor->reset(fp, layers, widths);
    uint32_t anc_ids[8] = {40, 41, 42, 43, 44, 45, 46, 47};
    float anc_w[8] = {10, 10, 10, 10, 10, 10, 10, 10};
    for (unsigned l = 0; l < layers; ++l) anchor->record_layer_token(l, anc_ids, anc_w, 8, true);
    auto anc_file = resolve_anchor_profile_path(fp, file);
    assert(!anc_file.empty() && anchor->save_to_file(anc_file));
    PruneOptions anc_opts = opts;
    anc_opts.user_profile_path = file;
    anc_opts.target_keep_ratio = 0.40;
    anc_opts.anchor_weight = 0.20;
    PrunePlan anc_plan;
    assert(solve_reap_prune_plan(a, *profile, anc_opts, anc_plan, err));
    auto& ids0 = anc_plan.layers[0].kept_ids;
    assert(std::binary_search(ids0.begin(), ids0.end(), 79u));
    for (uint32_t ae : anc_ids) assert(std::binary_search(ids0.begin(), ids0.end(), ae));
    anc_opts.anchor_weight = 0.0;
    assert(solve_reap_prune_plan(a, *profile, anc_opts, anc_plan, err));
    assert(anc_plan.mean_retained_coverage == 1);
    fs::remove(anc_file);
  }
  opts.target_weight_bytes = 1;
  assert(!solve_reap_prune_plan(a, *profile, opts, plan, err));
  opts.target_weight_bytes = 0;
  // Concentrate layer 0, spread layer 2 uniformly. Only the latter gains coverage beyond 32.
  auto spread = std::make_unique<ExpertProfile>(*profile);
  for (unsigned i = 0; i < width; i++) {
    float score = 1;
    spread->record_layer_token(2, &i, &score, 1, true);
  }
  assert(solve_reap_prune_plan(a, *spread, opts, plan, err));
  assert(plan.layers[2].kept_experts > plan.layers[0].kept_experts);
  opts.output_gguf = dir + "/adaptive.gguf";
  assert(prune_qwen4_gguf(opts, *spread, plan, err));
  verify_output(g, plan, opts.output_gguf);
  opts.uniform_width = true;
  for (bool ext : {false, true}) {
    opts.external_ple = ext;
    opts.output_gguf = dir + (ext ? "/ext.gguf" : "/standalone.gguf");
    double last = 0;
    assert(prune_qwen4_gguf(opts, *profile, plan, err, [&](auto&, double v) {
      assert(v >= last && v <= 1);
      last = v;
    }));
    assert(last == 1);
    verify_output(g, plan, opts.output_gguf);
    assert(!prune_qwen4_gguf(opts, *profile, plan, err));
  }
  // A standalone export of an external package must materialize the original PLE.
  GgufFile ext;
  ExpertModelLayout ext_layout;
  assert(ext.open(dir + "/ext.gguf", err) && inspect_qwen4_expert_layout(ext, ext_layout, err));
  auto second = std::make_unique<ExpertProfile>();
  uint32_t slim_widths[layers] = {40, 40, 40, 40};
  second->reset(ext_layout.model_fingerprint, layers, slim_widths);
  second->record_committed_batch(layers, 1, 8, &obs[0][0][0], true);
  PruneOptions export_opts;
  export_opts.source_gguf = ext.path();
  export_opts.external_ple = false;
  export_opts.target_keep_ratio = 1;
  export_opts.output_gguf = dir + "/materialized.gguf";
  assert(prune_qwen4_gguf(export_opts, *second, plan, err));
  GgufFile materialized;
  assert(materialized.open(export_opts.output_gguf, err));
  auto ple = g.find_tensor("per_layer_token_embd.weight");
  auto restored = materialized.find_tensor(ple->name);
  assert(restored && restored->n_bytes == ple->n_bytes &&
         !memcmp(g.tensor_data(*ple), materialized.tensor_data(*restored), ple->n_bytes));
  auto models = list_local_gguf_models();
  assert(std::count_if(models.begin(), models.end(), [](const auto& m) {
           return m.source == "mako" && m.id == "mako/ext" && m.supported;
         }) == 1);
  std::vector<std::string> paths;
  assert(resolve_ollama_model_blobs("mako/ext", paths, err) && paths.front() == dir + "/ext.gguf");
  assert(resolve_ollama_model_blobs("standalone", paths, err) && paths.front() == dir + "/standalone.gguf");
  std::atomic<bool> cancel = false;
  opts.cancel_flag = &cancel;
  opts.output_gguf = dir + "/cancel.gguf";
  assert(!prune_qwen4_gguf(opts, *profile, plan, err, [&](auto&, double v) {
    if (v > .05) cancel = true;
  }));
  assert(cancel && !fs::exists(opts.output_gguf));
  for (auto& entry : fs::directory_iterator(dir)) assert(entry.path().extension() == ".gguf");
  if (getenv("MD_EXPERT_TEST_CLI")) {
    auto cmd = "/tmp/md_prune --model " + path + " --profile " + file + " --out " + dir + "/cli.gguf";
    assert(system((cmd + " --dry-run").c_str()) == 0 && !fs::exists(dir + "/cli.gguf"));
    assert(system((cmd + " --standalone --uniform").c_str()) == 0 && fs::exists(dir + "/cli.gguf"));
  }

  // ---- General MoE Tests: 48-layer qwen3moe (ProfileV2 + 64-layer slot_table) & 60-expert qwen2moe ----
  {
    auto write_general_moe_fixture = [](const std::string& out_path, const std::string& arch,
                                        uint32_t n_layers, uint32_t n_experts, uint32_t H, uint32_t I,
                                        bool include_inter_kv, GgmlType gate_t, GgmlType up_t, GgmlType down_t) {
      std::ofstream s(out_path, std::ios::binary);
      auto put = [&](auto v) { s.write(reinterpret_cast<const char*>(&v), sizeof v); };
      auto str = [&](const std::string& v) { put(uint64_t(v.size())); s << v; };
      std::vector<GgufTensorInfo> ts;
      uint64_t off = 0;
      auto add_t = [&](const std::string& name, GgmlType ty, std::initializer_list<uint64_t> dims) {
        auto& t = ts.emplace_back();
        t.name = name;
        t.type = ty;
        t.n_dims = static_cast<uint32_t>(dims.size());
        std::copy(dims.begin(), dims.end(), t.dims);
        t.n_elements = std::accumulate(dims.begin(), dims.end(), uint64_t(1), std::multiplies<>());
        t.n_bytes = t.n_elements / ggml_type_block_size(ty) * ggml_type_byte_size(ty);
        t.rel_offset = off;
        off = (off + t.n_bytes + 31ull) & ~31ull;
      };
      add_t("token_embd.weight", GgmlType::F16, {H, 16});
      for (uint32_t l = 0; l < n_layers; ++l) {
        std::string p = "blk." + std::to_string(l) + ".ffn_";
        add_t(p + "gate_inp.weight", GgmlType::F32, {H, n_experts});
        add_t(p + "gate_exps.weight", gate_t, {H, I, n_experts});
        add_t(p + "up_exps.weight", up_t, {H, I, n_experts});
        add_t(p + "down_exps.weight", down_t, {I, H, n_experts});
      }
      put(0x46554747u);
      put(3u);
      put(uint64_t(ts.size()));
      put(uint64_t(include_inter_kv ? 7 : 6));
      str("general.architecture"); put(8u); str(arch);
      str("general.alignment"); put(4u); put(32u);
      str(arch + ".block_count"); put(4u); put(n_layers);
      str(arch + ".embedding_length"); put(4u); put(H);
      str(arch + ".expert_count"); put(4u); put(n_experts);
      str(arch + ".expert_used_count"); put(4u); put(4u);
      if (include_inter_kv) {
        str(arch + ".expert_feed_forward_length"); put(4u); put(I);
      }
      for (auto& t : ts) {
        str(t.name);
        put(t.n_dims);
        for (uint32_t d = 0; d < t.n_dims; ++d) put(t.dims[d]);
        put(uint32_t(t.type));
        put(t.rel_offset);
      }
      uint64_t base = (uint64_t(s.tellp()) + 31ull) & ~31ull;
      unsigned seed = 3;
      for (auto& t : ts) {
        s.seekp(static_cast<std::streamoff>(base + t.rel_offset));
        std::vector<uint8_t> data(static_cast<size_t>(t.n_bytes));
        for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>((seed + i * 7u) & 0xFFu);
        s.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        seed += 19;
      }
      s.close();
      assert(s);
    };

    auto device = MTLCreateSystemDefaultDevice();
    assert(device);
    setenv("MAKO_L2_CACHE", "0", 1);

    for (auto type : {GgmlType::Q4_1, GgmlType::Q5_1, GgmlType::Q2_K, GgmlType::Q3_K,
                      GgmlType::IQ4_NL, GgmlType::IQ4_XS, GgmlType::IQ2_XXS}) {
      const auto general_path = root + "/general-formats.gguf";
      write_general_moe_fixture(general_path, "qwen3moe", 1, 8, 256, 256, true, type, type, type);
      GgufFile general;
      ExpertModelLayout general_layout;
      assert(general.open(general_path, err));
      assert(inspect_general_moe_expert_layout(general, general_layout, err) == (type != GgmlType::IQ2_XXS));
    }

    // A) 48-layer qwen3moe (Q8_0) + ProfileV2 save/load + Trap-and-Resume at layer 47
    const std::string q3_48_path = root + "/qwen3moe_48l.gguf";
    write_general_moe_fixture(q3_48_path, "qwen3moe", 48u, 16u, 32u, 32u, true,
                              GgmlType::Q8_0, GgmlType::Q8_0, GgmlType::F16);
    GgufFile g48;
    ExpertLayout lay48;
    assert(g48.open(q3_48_path, err) && inspect_general_moe_expert_layout(g48, &lay48, &err));
    assert(lay48.n_trunk_layers == 48u && lay48.layers.size() == 48u && lay48.buckets.size() == 1u);
    assert(lay48.layers[47].layer_idx == 47u && lay48.layers[47].n_experts == 16u);
    assert(lay48.layers[47].gu_fmt == static_cast<uint32_t>(ExpertQuantType::Q8_0));
    assert(lay48.layers[47].down_fmt == static_cast<uint32_t>(ExpertQuantType::F16));

    // ProfileV2 persistence (> 41 layers)
    auto prof48 = std::make_unique<ExpertProfile>();
    std::vector<uint32_t> w48(48u, 16u);
    prof48->reset(lay48.model_fingerprint, 48u, w48.data());
    uint32_t eids47[4] = {1, 5, 9, 15};
    float sal47[4] = {2.0f, 3.0f, 4.0f, 5.0f};
    prof48->record_layer_token(0, eids47, sal47, 4, true);
    prof48->record_layer_token(47, eids47, sal47, 4, true);
    const std::string p48_file = root + "/prof48.eprof";
    assert(prof48->save_to_file(p48_file));
    auto prof48_loaded = std::make_unique<ExpertProfile>();
    assert(prof48_loaded->load_from_file(p48_file, lay48.model_fingerprint));
    assert(prof48_loaded->n_layers() == 48u && prof48_loaded->hits(47, 15) == 1u &&
           prof48_loaded->saliency(47, 15) == 5.0);

    // Dynamic Flash-MoE cache with tight budget (24 slots across 48 * 16 = 768 logical experts)
    ExpertCacheManager cache48;
    const uint64_t tight_budget48 = 24ull * lay48.buckets[0].total_exp_bytes;
    assert(cache48.init(device, g48.path(), lay48, tight_budget48, prof48_loaded.get(), err));
    assert(cache48.bucket_capacity_slots(0) == 24u);
    // Trap on layer 47 (beyond old 40-layer boundary!), then layer 0, then layer 47 again -> hits + evictions
    uint32_t req47[4] = {0, 5, 10, 15};
    assert(cache48.ensure_layer_experts(47, req47, 4, err));
    assert(cache48.ensure_layer_experts(47, req47, 4, err));  // must hit 100%
    uint32_t req_other[16];
    std::iota(req_other, req_other + 16u, 0u);
    assert(cache48.ensure_layer_experts(12, req_other, 16, err));
    assert(cache48.ensure_layer_experts(35, req_other, 16, err));  // forces eviction
    assert(cache48.ensure_layer_experts(47, req47, 4, err));
    assert(cache48.stats().layer_traps > 0 && cache48.stats().layer_hits > 0);
    verify_cache(cache48, lay48, g48);
    cache48.shutdown();

    // B) 60-expert qwen2moe (non-%8 expert count, omitted expert_feed_forward_length, mixed Q5_0/Q4_0/F32)
    const std::string q2_60_path = root + "/qwen2moe_60e.gguf";
    write_general_moe_fixture(q2_60_path, "qwen2moe", 4u, 60u, 32u, 64u, false,
                              GgmlType::Q5_0, GgmlType::Q4_0, GgmlType::F32);
    GgufFile g60;
    ExpertLayout lay60;
    assert(g60.open(q2_60_path, err) && inspect_general_moe_expert_layout(g60, &lay60, &err));
    assert(lay60.n_trunk_layers == 4u && lay60.moe_inter_dim == 64u && lay60.layers[0].n_experts == 60u);
    assert(lay60.layers[0].gu_fmt == static_cast<uint32_t>(ExpertQuantType::Q5_0));
    assert(lay60.layers[0].up_fmt == static_cast<uint32_t>(ExpertQuantType::Q4_0));
    assert(lay60.layers[0].down_fmt == static_cast<uint32_t>(ExpertQuantType::F32));

    ExpertCacheManager cache60;
    const uint64_t tight_budget60 = 60ull * lay60.buckets[0].total_exp_bytes;
    assert(cache60.init(device, g60.path(), lay60, tight_budget60, nullptr, err));
    uint32_t req60[4] = {0, 19, 41, 59};
    assert(cache60.ensure_layer_experts(3, req60, 4, err));
    assert(cache60.ensure_layer_experts(3, req60, 4, err));
    verify_cache(cache60, lay60, g60);
    cache60.shutdown();

    unsetenv("MAKO_L2_CACHE");
    reinterpret_cast<void (*)(void*, SEL)>(objc_msgSend)(device, sel_registerName("release"));
    fs::remove(q3_48_path);
    fs::remove(q2_60_path);
    fs::remove(p48_file);
  }
}
}  // namespace
int main() {
  char root[] = "/tmp/v09b_s1_expert.XXXXXX";
  if (!mkdtemp(root)) return 1;
  run(root);
  fs::remove_all(root);
  std::cout << "md_expert tests passed\n";
}
