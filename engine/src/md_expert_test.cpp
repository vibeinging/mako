#include "md_expert.h"
#include <objc/message.h>
#include <objc/runtime.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cassert>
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
  explicit Fixture(const std::string& path) : stream(path, std::ios::binary) {
    tensor("per_layer_token_embd.weight", GgmlType::Q5_0, {128, 19});
    tensor("token_embd.weight", GgmlType::F16, {256, 17});
    for (unsigned l = 0; l < layers; ++l) {
      auto p = "blk." + std::to_string(l) + ".ffn_";
      tensor(p + "gate_inp.weight", GgmlType::F32, {256, width});
      tensor(p + "gate_exps.weight", GgmlType::Q4_K, {256, 256, width});
      tensor(p + "up_exps.weight", GgmlType::Q4_K, {256, 256, width});
      tensor(p + "down_exps.weight", l % 2 ? GgmlType::Q6_K : GgmlType::Q4_K, {256, 256, width});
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
      auto n = t.name.starts_with("blk.") ? width : 1u;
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
    for (unsigned e = 0; e < width; ++e) {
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
  auto hot = std::make_unique<ExpertProfile>(profile);
  uint32_t e = 79;
  float v = 1;
  for (int i = 0; i < 2048; ++i) hot->record_layer_token(0, &e, &v, 1, false);
  cache.maybe_mirror_hot_experts_to_nvme(*hot);
  if (fs::space(getenv("HOME")).available > (28ull << 30)) {
    auto total = 16 * (a.buckets[0].total_exp_bytes + a.buckets[1].total_exp_bytes);
    for (int i = 0; i < 500 && cache.stats().nvme_mirror_bytes < total; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    assert(cache.stats().nvme_mirror_bytes == total);
    std::iota(ids, ids + 64, 0);
    assert(cache.ensure_layer_experts(2, ids, 64, err));
    assert(cache.ensure_layer_experts(0, &e, 1, err));
    verify_cache(cache, a, g);
  }
  cache.shutdown();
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
void run(const std::string& root) {
  setenv("HOME", root.c_str(), 1);
  setenv("MAKO_DATA_DIR", root.c_str(), 1);
  setenv("MAKO_MODELS_DIR", (root + "/models").c_str(), 1);
  setenv("OLLAMA_MODELS", root.c_str(), 1);
  unsetenv("MAKO_SLIM_MIN_TOKENS");
  auto dir = resolve_mako_models_dir();
  assert(dir == root + "/models");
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
}
}  // namespace
int main() {
  char root[] = "/tmp/md-expert.XXXXXX";
  if (!mkdtemp(root)) return 1;
  run(root);
  fs::remove_all(root);
  std::cout << "md_expert tests passed\n";
}
