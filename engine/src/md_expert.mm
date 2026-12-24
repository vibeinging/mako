#include "md_expert.h"
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <sys/mount.h>
#include <sys/sysctl.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <thread>
#include <tuple>
#include <utility>
#include <string_view>
#include <unordered_set>

namespace mdock {
namespace {
namespace fs = std::filesystem;
constexpr uint64_t GiB = 1ull << 30;
constexpr auto ple_name = "per_layer_token_embd.weight";
using Key = std::pair<uint32_t, uint32_t>;
bool fail(std::string& err, std::string msg) {
  err = std::move(msg);
  return false;
}
uint64_t fnv(const void* data, size_t n, uint64_t h = 14695981039346656037ull) {
  auto p = static_cast<const uint8_t*>(data);
  while (n--) h = (h ^ *p++) * 1099511628211ull;
  return h;
}
std::string hex_id(uint64_t id) {
  char buf[17];
  snprintf(buf, sizeof buf, "%016llx", (unsigned long long)id);
  return buf;
}
std::string env(const char* key) {
  auto p = getenv(key);
  return p ? p : "";
}
std::string private_dir(fs::path path) {
  if (path.empty()) return {};
  std::error_code ec;
  bool created = fs::create_directories(path, ec);
  if (ec) return {};
  struct stat st{};
  if (lstat(path.c_str(), &st) || !S_ISDIR(st.st_mode)) return {};
  // Never change permissions on an arbitrary existing MAKO_MODELS_DIR (e.g. /tmp).
  if ((created || path.filename() == "profiles" || path.filename() == "hot_experts" ||
       path.filename() == "models") &&
      (st.st_mode & 0777) != 0700 && chmod(path.c_str(), 0700))
    return {};
  return path.string();
}
struct Fd {
  int fd = -1;
  Fd() = default;
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  ~Fd() {
    if (fd >= 0) close(fd);
  }
};
bool read_all(int fd, void* dst, size_t n, uint64_t offset) {
  auto p = static_cast<uint8_t*>(dst);
  while (n) {
    ssize_t r = pread(fd, p, n, offset);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    p += r;
    offset += r;
    n -= r;
  }
  return true;
}
struct TempFile : Fd {
  std::string path;
  bool create(const std::string& dest) {
    if (dest.empty()) return false;
    path = dest + ".tmp.XXXXXX";
    fd = mkstemp(path.data());
    if (fd < 0) {
      path.clear();
      return false;
    }
    return fchmod(fd, 0600) == 0;
  }
  bool put(const void* src, size_t n) {
    auto p = static_cast<const uint8_t*>(src);
    while (n) {
      ssize_t w = write(fd, p, n);
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) return false;
      p += w;
      n -= w;
    }
    return true;
  }
  bool publish(const std::string& dest, bool replace) {
    if (fsync(fd)) return false;
    int rc =
        replace ? rename(path.c_str(), dest.c_str()) : renamex_np(path.c_str(), dest.c_str(), RENAME_EXCL);
    if (rc) return false;
    path.clear();
    return true;
  }
  ~TempFile() {
    if (!path.empty()) unlink(path.c_str());
  }
};
std::string prefix(uint32_t l) { return "blk." + std::to_string(l) + ".ffn_"; }
uint64_t weights(const ExpertModelLayout& a) {
  return a.dense_gpu_bytes + a.routed_expert_bytes + a.mtp_expert_bytes;
}
}  // namespace
std::string resolve_mako_models_dir() {
  auto dir = env("MAKO_MODELS_DIR");
  if (dir.empty() && !env("HOME").empty()) dir = env("HOME") + "/Library/Application Support/Mako/models";
  return private_dir(dir);
}
std::string resolve_expert_profile_path(uint64_t fp) {
  auto base = env("MAKO_DATA_DIR");
  if (base.empty() && !env("HOME").empty()) base = env("HOME") + "/Library/Application Support/Mako";
  if (base.empty()) return {};
  auto dir = private_dir(base + "/profiles");
  return dir.empty() ? "" : dir + "/" + hex_id(fp) + ".eprof";
}
std::string resolve_anchor_profile_path(uint64_t fp, const std::string& user_profile_path) {
  if (!user_profile_path.empty()) {
    auto parent = fs::path(user_profile_path).parent_path();
    if (!parent.empty()) {
      std::error_code ec;
      std::string dir = fs::is_directory(parent, ec) && !ec ? parent.string() : private_dir(parent);
      if (!dir.empty()) return dir + "/" + hex_id(fp) + ".anchor.eprof";
    }
  }
  auto base = env("MAKO_DATA_DIR");
  if (base.empty() && !env("HOME").empty()) base = env("HOME") + "/Library/Application Support/Mako";
  if (base.empty()) return {};
  auto dir = private_dir(base + "/profiles");
  return dir.empty() ? "" : dir + "/" + hex_id(fp) + ".anchor.eprof";
}
bool expert_quant_fmt(GgmlType t, uint32_t& fmt) {
  switch (t) {
    case GgmlType::Q4_K:
      fmt = 0;
      break;
    case GgmlType::Q5_K:
      fmt = 1;
      break;
    case GgmlType::Q6_K:
      fmt = 2;
      break;
    case GgmlType::Q8_0:
      fmt = 3;
      break;
    default:
      return false;
  }
  return true;
}
bool inspect_qwen4_expert_layout(const GgufFile& g, ExpertModelLayout& out, std::string& err) {
  err.clear();
  if (!g.mapped_base() || g.get_string("general.architecture") != "qwen4exp")
    return fail(err, "Expected qwen4exp GGUF");
  ExpertModelLayout a;
  a.file_size = g.file_size();
  a.source_model_name = g.get_string("general.name", fs::path(g.path()).stem().string());
  a.model_fingerprint = fnv(&a.file_size, sizeof a.file_size, fnv(g.mapped_base(), g.data_offset()));
  struct statfs vol{};
  a.is_external_volume =
      g.path().starts_with("/Volumes/") ||
      (!statfs(g.path().c_str(), &vol) &&
       (std::string_view(vol.f_mntonname).starts_with("/Volumes/") || !(vol.f_flags & MNT_LOCAL)));
  a.is_pruned =
      g.metadata().contains("mako.prune.version") || g.metadata().contains("mako.prune.source_fingerprint");
  auto used = g.get_u64("qwen4exp.expert_used_count", 8);
  if (!used || used > 8) return fail(err, "Invalid expert_used_count");
  a.n_expert_used = used;
  a.external_ple_path = g.get_string("mako.ple.external_path");
  a.external_ple_offset = g.get_u64("mako.ple.external_offset", UINT64_MAX);
  a.external_ple_bytes = g.get_u64("mako.ple.external_bytes");
  a.has_external_ple = !a.external_ple_path.empty();
  if (!a.has_external_ple) {
    if (g.metadata().contains("mako.ple.external_path") ||
        g.metadata().contains("mako.ple.external_offset") || g.metadata().contains("mako.ple.external_bytes"))
      return fail(err, "Incomplete external PLE metadata");
    a.external_ple_offset = 0;
  }
  if (a.has_external_ple &&
      (g.find_tensor(ple_name) || !a.external_ple_bytes || a.external_ple_bytes > INT64_MAX ||
       a.external_ple_offset > INT64_MAX - a.external_ple_bytes ||
       a.external_ple_path.find('\0') != std::string::npos || !fs::path(a.external_ple_path).is_absolute()))
    return fail(err, "Invalid external PLE metadata");
  std::unordered_set<const GgufTensorInfo*> routed;
  for (uint32_t l = 0; l < kMaxExpertLayers; ++l) {
    auto p = prefix(l);
    auto r = g.find_tensor(p + "gate_inp.weight"), gate = g.find_tensor(p + "gate_exps.weight"),
         up = g.find_tensor(p + "up_exps.weight"), down = g.find_tensor(p + "down_exps.weight");
    if (!r && !gate && !up && !down) continue;
    bool mtp = l == 40;
    if ((!mtp && l != a.n_trunk_layers) || !r || !gate || !up || !down || r->n_dims != 2 ||
        r->dims[1] > 256 || r->dims[1] % 8 || !r->n_bytes || r->dims[0] > UINT32_MAX ||
        gate->dims[1] > UINT32_MAX)
      return fail(err, "Invalid expert layout at " + p);
    ExpertLayerLayout x;
    x.layer_idx = l;
    x.is_mtp = mtp;
    x.n_experts = r->dims[1];
    x.gu_type = gate->type;
    x.down_type = down->type;
    if (!l) {
      a.hidden_dim = r->dims[0];
      a.moe_inter_dim = gate->dims[1];
    }
    if (r->dims[0] != a.hidden_dim || r->dims[0] % ggml_type_block_size(r->type) || gate->type != up->type ||
        !expert_quant_fmt(x.gu_type, x.gu_fmt) || !expert_quant_fmt(x.down_type, x.down_fmt))
      return fail(err, "Unsupported expert type or router shape at " + p);
    for (auto t : {gate, up, down}) {
      if (t->n_dims != 3 || t->dims[2] != x.n_experts || t->dims[0] % ggml_type_block_size(t->type) ||
          t->dims[0] != (t == down ? a.moe_inter_dim : a.hidden_dim) ||
          t->dims[1] != (t == down ? a.hidden_dim : a.moe_inter_dim))
        return fail(err, "Invalid expert dimensions: " + t->name);
      routed.insert(t);
    }
    // Distinguish fine-tunes with identical GGUF directories without scanning routed weights.
    a.model_fingerprint = fnv(g.tensor_data(*r), std::min<uint64_t>(4096, r->n_bytes), a.model_fingerprint);
    // Compute intrinsic structural prior from resident router row L2 norms (zero routed-expert page faults).
    bool computed_prior = false;
    if (r->type == GgmlType::F32 && r->n_bytes == uint64_t(x.n_experts) * a.hidden_dim * sizeof(float)) {
      const auto* rw = reinterpret_cast<const float*>(g.tensor_data(*r));
      std::array<double, kMaxExpertsPerLayer> norms{};
      double norm_sum = 0.0;
      bool all_finite = true;
      for (uint32_t e = 0; e < x.n_experts; ++e) {
        double acc = 0.0;
        const float* row = rw + uint64_t(e) * a.hidden_dim;
        for (uint32_t d = 0; d < a.hidden_dim; ++d) {
          float v = row[d];
          if (!std::isfinite(v)) {
            all_finite = false;
            break;
          }
          acc += double(v) * double(v);
        }
        if (!all_finite) break;
        double nrm = std::sqrt(acc);
        if (!std::isfinite(nrm)) {
          all_finite = false;
          break;
        }
        norms[e] = nrm;
        norm_sum += nrm;
      }
      if (all_finite && std::isfinite(norm_sum) && norm_sum > 0.0) {
        for (uint32_t e = 0; e < x.n_experts; ++e) x.structural_prior[e] = float(norms[e] / norm_sum);
        computed_prior = true;
      }
    }
    if (!computed_prior) {
      float u = 1.0f / float(x.n_experts);
      for (uint32_t e = 0; e < x.n_experts; ++e) x.structural_prior[e] = u;
    }
    x.router_file_off = r->file_offset;
    x.router_bytes = r->n_bytes;
    x.gate_file_off = gate->file_offset;
    x.up_file_off = up->file_offset;
    x.down_file_off = down->file_offset;
    x.gate_exp_bytes = gate->n_bytes / x.n_experts;
    x.up_exp_bytes = up->n_bytes / x.n_experts;
    x.down_exp_bytes = down->n_bytes / x.n_experts;
    x.total_exp_bytes = x.gate_exp_bytes + x.up_exp_bytes + x.down_exp_bytes;
    if (mtp) {
      a.has_mtp = true;
      a.mtp_expert_bytes = x.total_exp_bytes * x.n_experts;
    } else {
      ++a.n_trunk_layers;
      a.routed_expert_bytes += x.total_exp_bytes * x.n_experts;
      while (x.bucket_id < a.buckets.size() &&
             (a.buckets[x.bucket_id].gu_fmt != x.gu_fmt || a.buckets[x.bucket_id].down_fmt != x.down_fmt))
        ++x.bucket_id;
      if (x.bucket_id == a.buckets.size()) {
        if (x.bucket_id >= kMaxExpertBuckets) return fail(err, "Too many expert formats");
        a.buckets.push_back({x.bucket_id, x.gu_type, x.down_type, x.gu_fmt, x.down_fmt, x.gate_exp_bytes,
                             x.up_exp_bytes, x.down_exp_bytes, x.total_exp_bytes, 0, 0});
      }
      auto& b = a.buckets[x.bucket_id];
      ++b.layer_count;
      b.total_logical_experts += x.n_experts;
    }
    a.layers.push_back(x);
  }
  if (!a.n_trunk_layers) return fail(err, "Missing routed layers");
  std::vector<const GgufTensorInfo*> sorted;
  for (auto& t : g.tensors()) sorted.push_back(&t);
  std::sort(sorted.begin(), sorted.end(), [](auto l, auto r) { return l->file_offset < r->file_offset; });
  uint64_t end = g.data_offset();
  auto& ranges = a.non_dynamic_warm_ranges;
  for (auto t : sorted) {
    if (!t->n_bytes || t->file_offset < end || g.find_tensor(t->name) != t)
      return fail(err, "Invalid or overlapping tensor: " + t->name);
    end = t->file_offset + t->n_bytes;
    if (t->name == ple_name) {
      a.ple_file_off = t->file_offset;
      a.ple_bytes = t->n_bytes;
      continue;
    }
    if (routed.contains(t)) {
      if (!t->name.starts_with("blk.40.")) continue;
    } else
      a.dense_gpu_bytes += t->n_bytes;
    if (!ranges.empty() && ranges.back().first + ranges.back().second == t->file_offset)
      ranges.back().second += t->n_bytes;
    else
      ranges.emplace_back(t->file_offset, t->n_bytes);
  }
  out = std::move(a);
  return true;
}
namespace {
// Fixed-width little-endian v1. Only counts and aggregate scores go on disk.
struct ProfileV1 {
  uint32_t magic = 0x46525045, version = 1;
  uint64_t fingerprint = 0, tokens = 0, exact = 0;
  uint32_t layers = 0, widths[41] = {};
  uint64_t hits[41][256] = {};
  double scores[41][256] = {};
  uint64_t checksum = 0;
  uint64_t hash() const { return fnv(this, offsetof(ProfileV1, checksum)); }
};
static_assert(sizeof(ProfileV1) == 168144);
}  // namespace
void ExpertProfile::reset(uint64_t fp, uint32_t n, const uint32_t* widths) {
  fingerprint_ = fp;
  n_layers_ = std::min(n, kMaxExpertLayers);
  observed_tokens_ = exact_saliency_tokens_ = last_flushed_tokens_ = 0;
  memset(hits_, 0, sizeof hits_);
  memset(saliency_, 0, sizeof saliency_);
  for (uint32_t l = 0; l < 41; ++l)
    layer_experts_[l] = l < n_layers_ ? (widths ? std::min(widths[l], 256u) : 256) : 0;
}
bool ExpertProfile::save_to_file(const std::string& path) const {
  auto d = std::make_unique<ProfileV1>();
  d->fingerprint = fingerprint_;
  d->layers = n_layers_;
  d->tokens = observed_tokens_;
  d->exact = exact_saliency_tokens_;
  memcpy(d->widths, layer_experts_, sizeof layer_experts_);
  memcpy(d->hits, hits_, sizeof hits_);
  memcpy(d->scores, saliency_, sizeof saliency_);
  d->checksum = d->hash();
  TempFile f;
  return f.create(path) && f.put(d.get(), sizeof *d) && f.publish(path, true);
}
bool ExpertProfile::load_from_file(const std::string& path, uint64_t fp) {
  Fd f;
  f.fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
  struct stat st{};
  auto d = std::make_unique<ProfileV1>();
  if (f.fd < 0 || fstat(f.fd, &st) || !S_ISREG(st.st_mode) || st.st_size != sizeof *d ||
      !read_all(f.fd, d.get(), sizeof *d, 0) || d->magic != 0x46525045 || d->version != 1 ||
      d->fingerprint != fp || !d->layers || d->layers > 41 || d->exact > d->tokens ||
      d->checksum != d->hash())
    return false;
  for (uint32_t l = 0; l < d->layers; ++l) {
    if (!d->widths[l] || d->widths[l] > 256) return false;
    for (double v : d->scores[l])
      if (!std::isfinite(v) || v < 0) return false;
  }
  reset(fp, d->layers, d->widths);
  observed_tokens_ = last_flushed_tokens_ = d->tokens;
  exact_saliency_tokens_ = d->exact;
  memcpy(hits_, d->hits, sizeof hits_);
  memcpy(saliency_, d->scores, sizeof saliency_);
  return true;
}
bool ExpertProfile::flush_if_needed(const std::string& path, bool force) {
  if (!force && observed_tokens_ - last_flushed_tokens_ < 256) return true;
  if (!save_to_file(path)) return false;
  last_flushed_tokens_ = observed_tokens_;
  return true;
}
void ExpertProfile::record_layer_token(uint32_t l, const uint32_t* ids, const float* scores, uint32_t k,
                                       bool exact) {
  if (l >= n_layers_ || !ids || !scores || !k || k > 8) return;
  // Layer zero is the token boundary for callers recording a layer at a time.
  if (l == 0) {
    ++observed_tokens_;
    exact_saliency_tokens_ += exact;
  }
  for (uint32_t i = 0; i < k; ++i) {
    auto e = ids[i];
    auto v = scores[i];
    if (e >= layer_experts_[l] || !std::isfinite(v) || v <= 0) continue;
    ++hits_[l][e];
    saliency_[l][e] += v;
  }
}
void ExpertProfile::record_committed_batch(uint32_t n, uint32_t count, uint32_t stride,
                                           const ExpertStepSlotObs* obs, bool exact) {
  if (!obs || count > stride || stride > 8) return;
  for (uint32_t l = 0; l < std::min(n, n_layers_); ++l)
    for (uint32_t m = 0; m < count; ++m) {
      uint32_t ids[8];
      float scores[8];
      for (uint32_t k = 0; k < 8; ++k) {
        auto& o = obs[(l * stride + m) * 8 + k];
        ids[k] = o.logical_eid;
        scores[k] = o.saliency;
      }
      record_layer_token(l, ids, scores, 8, exact);
    }
}
uint64_t ExpertProfile::hits(uint32_t l, uint32_t e) const {
  return l < n_layers_ && e < layer_experts_[l] ? hits_[l][e] : 0;
}
double ExpertProfile::saliency(uint32_t l, uint32_t e) const {
  return l < n_layers_ && e < layer_experts_[l] ? saliency_[l][e] : 0;
}
std::vector<Key> ExpertProfile::top_hot_experts_for_bucket(const ExpertModelLayout& a, uint32_t b,
                                                           size_t limit) const {
  std::vector<Key> keys;
  if (a.model_fingerprint != fingerprint_ || !limit) return keys;
  auto score = [&](Key k) { return std::pair{hits(k.first, k.second), saliency(k.first, k.second)}; };
  std::vector<std::vector<Key>> per_layer;
  for (auto& l : a.layers) {
    if (l.is_mtp || l.bucket_id != b) continue;
    std::vector<Key> layer_keys;
    for (uint32_t e = 0; e < l.n_experts; ++e)
      if (hits(l.layer_idx, e)) layer_keys.emplace_back(l.layer_idx, e);
    if (layer_keys.empty()) continue;
    std::stable_sort(layer_keys.begin(), layer_keys.end(), [&](Key x, Key y) { return score(x) > score(y); });
    per_layer.push_back(std::move(layer_keys));
  }
  if (per_layer.empty()) return keys;
  const size_t floor_per_layer = std::min<size_t>(16, limit / per_layer.size() / 2);
  keys.reserve(limit);
  // Stage A: round-robin layer floor so flat shallow layers are never starved by peaked deep layers.
  for (size_t rank = 0; rank < floor_per_layer && keys.size() < limit; ++rank) {
    bool added = false;
    for (const auto& lk : per_layer) {
      if (rank < lk.size() && keys.size() < limit) {
        keys.push_back(lk[rank]);
        added = true;
      }
    }
    if (!added) break;
  }
  // Stage B: global marginal utility fill across remaining hit experts in the bucket.
  if (keys.size() < limit) {
    std::vector<Key> rest;
    for (const auto& lk : per_layer)
      for (size_t i = floor_per_layer; i < lk.size(); ++i) rest.push_back(lk[i]);
    std::stable_sort(rest.begin(), rest.end(), [&](Key x, Key y) { return score(x) > score(y); });
    size_t take = std::min(limit - keys.size(), rest.size());
    keys.insert(keys.end(), rest.begin(), rest.begin() + take);
  }
  return keys;
}
bool solve_reap_prune_plan(const ExpertModelLayout& a, const ExpertProfile& profile, const PruneOptions& opts,
                           PrunePlan& out, std::string& err, const ExpertProfile* anchor_profile) {
  err.clear();
  if (!a.n_trunk_layers || a.n_trunk_layers > 40 || a.layers.size() != a.n_trunk_layers + a.has_mtp ||
      profile.model_fingerprint() != a.model_fingerprint || profile.n_layers() < a.n_trunk_layers ||
      !(opts.target_keep_ratio > 0 && opts.target_keep_ratio <= 1) || opts.min_experts_per_layer < 8 ||
      opts.min_experts_per_layer > 256 || opts.min_experts_per_layer % 8 ||
      !(opts.anchor_weight >= 0.0 && opts.anchor_weight <= 0.5))
    return fail(err, "Invalid pruning options, layout or profile");
  ExpertProfile loaded_anchor;
  const ExpertProfile* anc = anchor_profile;
  if (!anc && opts.anchor_weight > 0.0) {
    std::string ap = !opts.anchor_profile_path.empty()
                         ? opts.anchor_profile_path
                         : resolve_anchor_profile_path(a.model_fingerprint, opts.user_profile_path);
    if (!ap.empty() && loaded_anchor.load_from_file(ap, a.model_fingerprint)) anc = &loaded_anchor;
  }
  if (anc && (anc->model_fingerprint() != a.model_fingerprint || anc->n_layers() < a.n_trunk_layers ||
              !anc->observed_tokens()))
    anc = nullptr;
  double w_anc = 0.0;
  if (anc && opts.anchor_weight > 0.0) {
    double boost = profile.observed_tokens() < 4096u
                       ? 0.15 * (1.0 - double(profile.observed_tokens()) / 4096.0)
                       : 0.0;
    w_anc = std::clamp(opts.anchor_weight + boost, 0.0, 0.35);
  }
  PrunePlan plan;
  plan.source_fingerprint = a.model_fingerprint;
  plan.orig_file_bytes = a.file_size;
  plan.orig_gpu_weight_bytes = weights(a);
  plan.external_ple = opts.external_ple && (a.ple_bytes || a.has_external_ple);
  struct Rank {
    std::vector<double> prefix;
    uint64_t cost;
    double protection;
  };
  std::vector<Rank> ranks;
  uint64_t fixed = weights(a), eligible = 0, current = 0;
  uint32_t common_width = 256;
  for (auto& l : a.layers) {
    if (l.is_mtp && opts.preserve_mtp) continue;
    if (l.n_experts < 8 || l.n_experts > 256 || l.n_experts % 8 || l.layer_idx >= 41 || !l.total_exp_bytes)
      return fail(err, "Invalid expert geometry");
    common_width = std::min(common_width, l.n_experts);
    auto& d = plan.layers.emplace_back();
    d.layer_idx = l.layer_idx;
    d.orig_experts = l.n_experts;
    d.kept_experts = std::min(opts.min_experts_per_layer, l.n_experts);
    d.kept_ids.resize(l.n_experts);
    std::iota(d.kept_ids.begin(), d.kept_ids.end(), 0);
    std::array<double, kMaxExpertsPerLayer> eff_scores{};
    auto user_val = [&](uint32_t e) -> double {
      return opts.use_hit_frequency_only ? static_cast<double>(profile.hits(l.layer_idx, e))
                                         : profile.saliency(l.layer_idx, e);
    };
    if (w_anc > 0.0) {
      auto anc_val = [&](uint32_t e) -> double {
        return opts.use_hit_frequency_only ? static_cast<double>(anc->hits(l.layer_idx, e))
                                           : anc->saliency(l.layer_idx, e);
      };
      double sum_u = 0.0, sum_a = 0.0;
      for (uint32_t e = 0; e < l.n_experts; ++e) {
        sum_u += user_val(e);
        sum_a += anc_val(e);
      }
      for (uint32_t e = 0; e < l.n_experts; ++e) {
        double u_norm = sum_u > 0.0 ? user_val(e) / sum_u : 1.0 / l.n_experts;
        double a_norm = sum_a > 0.0 ? anc_val(e) / sum_a : 1.0 / l.n_experts;
        eff_scores[e] = (1.0 - w_anc) * u_norm + w_anc * a_norm;
      }
    } else {
      for (uint32_t e = 0; e < l.n_experts; ++e) eff_scores[e] = user_val(e);
    }
    std::stable_sort(d.kept_ids.begin(), d.kept_ids.end(), [&](auto i, auto j) {
      float pi = opts.use_structural_prior ? l.structural_prior[i] : 0.0f;
      float pj = opts.use_structural_prior ? l.structural_prior[j] : 0.0f;
      return std::pair{eff_scores[i], pi} > std::pair{eff_scores[j], pj};
    });
    auto& r = ranks.emplace_back();
    r.cost = l.total_exp_bytes + l.router_bytes / l.n_experts;
    r.protection = l.layer_idx < 6
                       ? 1.35
                       : l.layer_idx < 12
                             ? 1.15
                             : (a.n_trunk_layers >= 16 && l.layer_idx >= a.n_trunk_layers - 2 ? 1.20 : 1.);
    r.prefix.push_back(0);
    for (auto e : d.kept_ids) r.prefix.push_back(r.prefix.back() + eff_scores[e]);
    double total = r.prefix.back();
    for (size_t i = 1; i < r.prefix.size(); ++i)
      r.prefix[i] = total ? r.prefix[i] / total : double(i) / l.n_experts;
    eligible += l.n_experts * r.cost;
    current += d.kept_experts * r.cost;
  }
  fixed -= eligible;
  uint64_t budget = opts.target_weight_bytes
                        ? opts.target_weight_bytes - std::min(fixed, opts.target_weight_bytes)
                        : uint64_t(std::round(eligible * opts.target_keep_ratio));
  if (opts.uniform_width) {
    uint64_t cost = 0;
    for (auto& r : ranks) cost += r.cost;
    uint32_t k = std::min<uint64_t>(common_width, budget / cost / 8 * 8);
    k = std::max(k, std::min(common_width, opts.min_experts_per_layer));
    for (auto& d : plan.layers) d.kept_experts = k;
    current = k * cost;
  } else {
    while (current < budget) {
      size_t best = ranks.size();
      double gain = -1;
      for (size_t i = 0; i < ranks.size(); ++i) {
        auto& r = ranks[i];
        auto& d = plan.layers[i];
        auto k = d.kept_experts;
        if (k + 8 > d.orig_experts || 8 * r.cost > budget - current) continue;
        double value = r.protection * (r.prefix[k + 8] - r.prefix[k]) / r.cost;
        if (best == ranks.size() || value > gain || (value == gain && k < plan.layers[best].kept_experts)) {
          gain = value;
          best = i;
        }
      }
      if (best == ranks.size()) break;
      plan.layers[best].kept_experts += 8;
      current += 8 * ranks[best].cost;
    }
  }
  if (opts.target_weight_bytes && fixed + current > opts.target_weight_bytes)
    return fail(err, "Weight target below minimum expert allocation");
  uint32_t kept = 0;
  for (size_t i = 0; i < plan.layers.size(); ++i) {
    auto& d = plan.layers[i];
    kept += d.kept_experts;
    d.kept_ids.resize(d.kept_experts);
    std::sort(d.kept_ids.begin(), d.kept_ids.end());
    d.retained_coverage = ranks[i].prefix[d.kept_experts];
    plan.mean_retained_coverage += d.retained_coverage;
  }
  plan.mean_retained_coverage /= plan.layers.size();
  plan.avg_kept_experts = kept / plan.layers.size();
  plan.est_output_gpu_weight_bytes = fixed + current;
  plan.est_output_file_bytes = a.file_size - (eligible - current) - (plan.external_ple ? a.ple_bytes : 0) +
                               (plan.external_ple ? 0 : a.external_ple_bytes);
  out = std::move(plan);
  return true;
}
SlimReadiness ExpertProfile::evaluate_slim_readiness(const ExpertModelLayout& a, double ratio) const {
  SlimReadiness s;
  s.observed_tokens = observed_tokens_;
  s.target_keep_ratio = ratio;
  s.current_gpu_bytes = weights(a);
  auto v = env("MAKO_SLIM_MIN_TOKENS");
  uint64_t min = 0;
  auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), min);
  if (ec == std::errc{} && end == v.data() + v.size() && min) s.min_required_tokens = min;
  PruneOptions opts;
  opts.target_keep_ratio = ratio;
  PrunePlan p;
  std::string err;
  if (!solve_reap_prune_plan(a, *this, opts, p, err)) return s;
  s.retained_coverage = p.mean_retained_coverage;
  s.est_slim_gpu_bytes = p.est_output_gpu_weight_bytes;
  s.est_ext_ple_file_bytes = p.est_output_file_bytes;
  s.est_standalone_file_bytes = p.est_output_file_bytes + a.ple_bytes + a.external_ple_bytes;
  bool diverse = true;
  for (const auto& l : a.layers) {
    if (l.is_mtp) continue;
    uint64_t unique_hits = 0;
    for (uint32_t e = 0; e < l.n_experts; ++e)
      if (hits(l.layer_idx, e) > 0) ++unique_hits;
    const uint64_t min_unique =
        s.min_required_tokens >= 1024u ? std::min<uint64_t>(32ull, uint64_t(l.n_experts / 4u))
                                       : std::min<uint64_t>(8ull, uint64_t(l.n_experts));
    if (unique_hits < min_unique) {
      diverse = false;
      break;
    }
  }
  s.ready = !a.is_pruned && diverse && observed_tokens_ >= s.min_required_tokens &&
            s.retained_coverage >= .92 && s.est_slim_gpu_bytes < s.current_gpu_bytes;
  return s;
}
namespace {
uint32_t minimum_slots(const ExpertModelLayout& a, uint32_t b) {
  uint32_t n = 0;
  for (auto& l : a.layers)
    if (!l.is_mtp && l.bucket_id == b) n = std::max(n, std::min(l.n_experts, 64u));
  return n;
}
uint64_t minimum_pool(const ExpertModelLayout& a) {
  uint64_t bytes = 0;
  for (auto& b : a.buckets) bytes += minimum_slots(a, b.bucket_id) * b.total_exp_bytes;
  return bytes;
}
uint64_t subtract(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }
}  // namespace
uint64_t compute_autopilot_expert_budget(const ExpertModelLayout& a, uint64_t extra, ExpertMemoryMode mode,
                                         uint64_t requested, bool& dynamic) {
  dynamic = false;
  if (mode == ExpertMemoryMode::FULL || !a.routed_expert_bytes) return a.routed_expert_bytes;
  uint64_t available = requested;
  if (!requested) {
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    auto host = mach_host_self();
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS)
      available = (uint64_t(vm.free_count) + vm.inactive_count) * vm_page_size;
    mach_port_deallocate(mach_task_self(), host);
    struct xsw_usage swap{};
    size_t n = sizeof swap;
    if (sysctlbyname("vm.swapusage", &swap, &n, nullptr, 0) == 0)
      available = subtract(available, std::min<uint64_t>(swap.xsu_used, 2 * GiB));
    available = subtract(available, 6 * GiB);
  }
  uint64_t pool = subtract(subtract(available, extra), a.dense_gpu_bytes + a.mtp_expert_bytes);
  dynamic = mode == ExpertMemoryMode::BUDGET || requested || pool < a.routed_expert_bytes;
  // An explicit cap is hard. init() rejects a pool too small for one complete trap.
  if (requested) return std::min(pool, a.routed_expert_bytes);
  return std::clamp(pool, minimum_pool(a), a.routed_expert_bytes);
}

struct ExpertCacheManager::Impl {
  struct Slot {
    int key = -1;
    uint8_t tier = 0;   // 0 = Probationary (scan buffer), 1 = Protected (hot working set)
    uint16_t freq = 0;  // reference credit (0..15)
    uint64_t last = 0;
    bool pinned = false;
  };
  struct Bucket {
    std::array<id<MTLBuffer>, 3> buffers{};
    std::vector<Slot> slots;
    size_t prob_hand = 0;
    size_t prot_hand = 0;
    size_t protected_count = 0;
    size_t max_protected() const { return (slots.size() * 3) / 4; }
    bool allocate(id<MTLDevice> device, const ExpertBucketSpec& b, uint32_t count) {
      size_t i = 0;
      for (auto size : {b.gate_exp_bytes, b.up_exp_bytes, b.down_exp_bytes}) {
        if (!size || size > device.maxBufferLength / count) return false;
        auto buf = [device newBufferWithLength:size * count options:MTLResourceStorageModeShared];
        if (!buf) return false;
        buffers[i++] = buf;
      }
      slots.resize(count);
      prob_hand = prot_hand = protected_count = 0;
      return true;
    }
    void demote_one() {
      size_t best = slots.size(), candidates = 0;
      for (size_t i = 0; i < slots.size(); ++i) {
        auto j = (prot_hand + i) % slots.size();
        auto& s = slots[j];
        if (s.pinned || s.tier != 1) continue;
        if (s.freq <= 1) {
          best = j;
          break;
        }
        --s.freq;
        if (best == slots.size() || std::tie(s.freq, s.last) < std::tie(slots[best].freq, slots[best].last))
          best = j;
        if (++candidates == 32) break;
      }
      if (best < slots.size()) {
        slots[best].tier = 0;
        slots[best].freq = 1;
        if (protected_count) --protected_count;
        prot_hand = (best + 1) % slots.size();
      }
    }
    void touch_hit(Slot& s, uint64_t& tick, bool two_q) {
      s.last = ++tick;
      if (!two_q) {
        s.freq = std::min<uint16_t>(s.freq + 1u, 1024u);
        return;
      }
      s.freq = std::min<uint16_t>(s.freq + 1u, 15u);
      if (s.tier == 0 && s.freq >= 2) {
        s.tier = 1;
        ++protected_count;
        if (protected_count > max_protected()) demote_one();
      }
    }
    size_t victim(bool two_q) {
      if (!two_q) {
        size_t best = slots.size(), candidates = 0;
        for (size_t i = 0; i < slots.size(); ++i) {
          auto j = (prob_hand + i) % slots.size();
          auto& s = slots[j];
          if (s.pinned) continue;
          if (s.key < 0) {
            best = j;
            break;
          }
          s.freq >>= 1;
          if (best == slots.size() || std::tie(s.freq, s.last) < std::tie(slots[best].freq, slots[best].last))
            best = j;
          if (++candidates == 32) break;
        }
        prob_hand = (best + 1) % slots.size();
        return best;
      }
      // Pass 1: 2Q Scan-Resistant Probationary scan. Protected slots are never decayed or evicted here.
      size_t best = slots.size(), candidates = 0;
      for (size_t i = 0; i < slots.size(); ++i) {
        auto j = (prob_hand + i) % slots.size();
        auto& s = slots[j];
        if (s.pinned) continue;
        if (s.key < 0) {
          prob_hand = (j + 1) % slots.size();
          return j;
        }
        if (s.tier != 0) continue;
        if (best == slots.size() || std::tie(s.freq, s.last) < std::tie(slots[best].freq, slots[best].last))
          best = j;
        if (s.freq == 0 || ++candidates == 32) break;
      }
      if (best < slots.size()) {
        prob_hand = (best + 1) % slots.size();
        return best;
      }
      // Pass 2: fallback only when every unpinned slot is Protected (e.g. minimal single-trap bucket).
      candidates = 0;
      for (size_t i = 0; i < slots.size(); ++i) {
        auto j = (prot_hand + i) % slots.size();
        auto& s = slots[j];
        if (s.pinned) continue;
        if (best == slots.size() ||
            std::tie(s.tier, s.freq, s.last) <
                std::tie(slots[best].tier, slots[best].freq, slots[best].last))
          best = j;
        if (++candidates == 32) break;
      }
      if (slots[best].tier == 1) {
        slots[best].tier = 0;
        if (protected_count) --protected_count;
      }
      prot_hand = (best + 1) % slots.size();
      return best;
    }
  };
  enum class CachePolicy : uint8_t { TWO_Q = 0, LEGACY = 1, CLOCK_REFRESH = 2 };
  CachePolicy policy = CachePolicy::TWO_Q;
  id<MTLDevice> device = nil;
  id<MTLBuffer> table = nil;
  int32_t* map = nullptr;
  ExpertModelLayout layout;
  std::vector<Bucket> buckets;
  Fd source, mirror;
  std::atomic<bool> stop{false};
  std::thread worker;
  std::mutex mirror_mu, mu;
  std::unordered_map<int, uint64_t> offsets;
  uint64_t mirrored = 0, tick = 0;
  ExpertCacheStats stats;
  ~Impl() {
    stop = true;
    if (worker.joinable()) worker.join();
  }
  // The mirror is private to this open source descriptor. Never trust a stale
  // cache file from an earlier process or publish a partially copied triple.
  bool fetch(int key, size_t slot) {
    auto& l = layout.layers[key / 256];
    auto& b = buckets[l.bucket_id];
    uint64_t off = 0;
    bool cached = false;
    {
      std::lock_guard lock(mirror_mu);
      auto it = offsets.find(key);
      if (it != offsets.end()) {
        cached = true;
        off = it->second;
      }
    }
    size_t i = 0;
    for (auto [base, size] :
         {std::pair{l.gate_file_off, l.gate_exp_bytes}, std::pair{l.up_file_off, l.up_exp_bytes},
          std::pair{l.down_file_off, l.down_exp_bytes}}) {
      auto dst = static_cast<uint8_t*>(b.buffers[i++].contents) + size * slot;
      if (!(cached && read_all(mirror.fd, dst, size, off)) &&
          !read_all(source.fd, dst, size, base + (key % 256) * size))
        return false;
      off += size;
    }
    return true;
  }
  bool fill(uint32_t layer, const uint32_t* ids, uint32_t n, std::string& err) {
    if (layer >= layout.n_trunk_layers || n > 64 || (!ids && n))
      return fail(err, "Invalid routed expert request");
    auto& l = layout.layers[layer];
    auto& b = buckets[l.bucket_id];
    std::array<bool, 256> seen{};
    std::array<std::pair<int, size_t>, 64> jobs{};
    size_t misses = 0, hits = 0;
    for (uint32_t i = 0; i < n; ++i)
      if (ids[i] >= l.n_experts) return fail(err, "Expert ID out of range");
    // Reserve every hit before looking for the first victim.
    for (uint32_t i = 0; i < n; ++i) {
      auto e = ids[i];
      if (seen[e]) continue;
      seen[e] = true;
      int key = layer * 256 + e;
      if (map[key] < 0) {
        jobs[misses++].first = key;
        continue;
      }
      auto& s = b.slots[map[key]];
      s.pinned = true;
      b.touch_hit(s, tick, policy == CachePolicy::TWO_Q);
      ++hits;
    }
    for (size_t i = 0; i < misses; ++i) {
      auto j = b.victim(policy == CachePolicy::TWO_Q);
      auto& s = b.slots[j];
      if (s.key >= 0) {
        map[s.key] = -1;
        stats.resident_bytes -= l.total_exp_bytes;
      }
      s = {-1, 0, 1, ++tick, true};
      jobs[i].second = j;
    }
    if (misses) {
      auto start = std::chrono::steady_clock::now();
      std::atomic<bool> success{true};
      auto run = [&](size_t i) {
        for (; i < misses; i += 8)
          if (!fetch(jobs[i].first, jobs[i].second)) success = false;
      };
      dispatch_apply(std::min<size_t>(8, misses), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     ^(size_t i) {
                       run(i);
                     });
      stats.io_wait_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (!success) {
        for (auto& s : b.slots) s.pinned = false;
        return fail(err, "Expert pread failed");
      }
      for (size_t i = 0; i < misses; ++i) {
        auto [key, j] = jobs[i];
        map[key] = j;
        b.slots[j].key = key;
      }
      stats.resident_bytes += l.total_exp_bytes * misses;
      stats.ssd_read_bytes += l.total_exp_bytes * misses;
      ++stats.layer_traps;
    } else if (hits)
      ++stats.layer_hits;
    stats.expert_hits += hits;
    stats.expert_misses += misses;
    for (uint32_t i = 0; i < n; ++i) b.slots[map[layer * 256 + ids[i]]].pinned = false;
    return true;
  }
  void copy_hot(const std::vector<Key>& keys) {
    std::vector<uint8_t> buf(1 << 20);
    uint64_t cursor = 0;
    for (auto [layer, e] : keys) {
      auto& l = layout.layers[layer];
      if (l.total_exp_bytes > 4 * GiB - cursor) continue;
      auto start = cursor;
      for (auto [base, size] :
           {std::pair{l.gate_file_off, l.gate_exp_bytes}, std::pair{l.up_file_off, l.up_exp_bytes},
            std::pair{l.down_file_off, l.down_exp_bytes}}) {
        for (uint64_t i = 0; i < size;) {
          auto n = std::min<uint64_t>(size - i, buf.size());
          if (stop || !read_all(source.fd, buf.data(), n, base + e * size + i)) return;
          size_t done = 0;
          while (done < n) {
            auto w = pwrite(mirror.fd, buf.data() + done, n - done, cursor + done);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) return;
            done += w;
          }
          i += n;
          cursor += n;
        }
      }
      std::lock_guard lock(mirror_mu);
      offsets[layer * 256 + e] = start;
      mirrored = cursor;
    }
  }
};
ExpertCacheManager::ExpertCacheManager() = default;
ExpertCacheManager::~ExpertCacheManager() = default;
void ExpertCacheManager::shutdown() { impl_.reset(); }
bool ExpertCacheManager::active() const { return impl_ != nullptr; }
void* ExpertCacheManager::slot_table_buf() const { return impl_ ? (__bridge void*)impl_->table : nullptr; }
void* ExpertCacheManager::bucket_gate_buf(uint32_t b) const {
  return bucket_capacity_slots(b) ? (__bridge void*)impl_->buckets[b].buffers[0] : nullptr;
}
void* ExpertCacheManager::bucket_up_buf(uint32_t b) const {
  return bucket_capacity_slots(b) ? (__bridge void*)impl_->buckets[b].buffers[1] : nullptr;
}
void* ExpertCacheManager::bucket_down_buf(uint32_t b) const {
  return bucket_capacity_slots(b) ? (__bridge void*)impl_->buckets[b].buffers[2] : nullptr;
}
uint32_t ExpertCacheManager::bucket_capacity_slots(uint32_t b) const {
  return impl_ && b < impl_->buckets.size() ? impl_->buckets[b].slots.size() : 0;
}
bool ExpertCacheManager::init(void* device, const std::string& path, const ExpertModelLayout& a,
                              uint64_t budget, const ExpertProfile* profile, std::string& err) {
  err.clear();
  shutdown();
  if (!device || !a.n_trunk_layers || a.n_trunk_layers > 40 || a.layers.size() < a.n_trunk_layers ||
      a.buckets.empty() || a.buckets.size() > 4 || budget < minimum_pool(a))
    return fail(err, "Missing Metal device, invalid layout or insufficient expert budget");
  for (uint32_t i = 0; i < a.n_trunk_layers; ++i) {
    const auto& l = a.layers[i];
    if (l.layer_idx != i || l.is_mtp || l.n_experts < 8 || l.n_experts > 256 ||
        l.bucket_id >= a.buckets.size())
      return fail(err, "Invalid cache layer");
    const auto& b = a.buckets[l.bucket_id];
    if (b.bucket_id != l.bucket_id || l.gate_exp_bytes != b.gate_exp_bytes ||
        l.up_exp_bytes != b.up_exp_bytes || l.down_exp_bytes != b.down_exp_bytes ||
        l.total_exp_bytes != b.total_exp_bytes)
      return fail(err, "Inconsistent cache geometry");
  }
  auto p = std::make_unique<Impl>();
  {
    auto pol = env("MAKO_CACHE_POLICY");
    if (pol == "legacy") p->policy = Impl::CachePolicy::LEGACY;
    else if (pol == "clock_refresh") p->policy = Impl::CachePolicy::CLOCK_REFRESH;
    else p->policy = Impl::CachePolicy::TWO_Q;
  }
  const bool use_two_q = (p->policy == Impl::CachePolicy::TWO_Q);
  p->device = (__bridge id<MTLDevice>)device;
  p->layout = a;
  p->source.fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  struct stat st{};
  if (p->source.fd < 0 || fstat(p->source.fd, &st) || uint64_t(st.st_size) != a.file_size)
    return fail(err, "Cannot open matching expert source");
  fcntl(p->source.fd, F_NOCACHE, 1);
  p->table = [p->device newBufferWithLength:40 * 256 * sizeof(int32_t) options:MTLResourceStorageModeShared];
  if (!p->table) return fail(err, "Metal slot table allocation failed");
  p->map = static_cast<int32_t*>(p->table.contents);
  std::fill_n(p->map, 40 * 256, -1);
  p->buckets.resize(a.buckets.size());
  auto minimum = minimum_pool(a);
  double fraction =
      minimum >= a.routed_expert_bytes
          ? 1.
          : double(std::min(budget, a.routed_expert_bytes) - minimum) / (a.routed_expert_bytes - minimum);
  for (auto& b : a.buckets) {
    auto idb = b.bucket_id;
    auto min = minimum_slots(a, idb);
    if (!min || idb >= a.buckets.size() || min > b.total_logical_experts) return fail(err, "Invalid bucket");
    uint32_t count = min + uint32_t(fraction * (b.total_logical_experts - min));
    if (!p->buckets[idb].allocate(p->device, b, count))
      return fail(err, "Metal expert buffer allocation failed");
    p->stats.capacity_bytes += count * b.total_exp_bytes;
    std::vector<Key> keys;
    if (profile && profile->model_fingerprint() == a.model_fingerprint) {
      if (use_two_q) {
        keys = profile->top_hot_experts_for_bucket(a, idb, count);
      } else {
        for (auto& l : a.layers)
          if (!l.is_mtp && l.bucket_id == idb)
            for (uint32_t e = 0; e < l.n_experts; ++e)
              if (profile->hits(l.layer_idx, e)) keys.emplace_back(l.layer_idx, e);
        auto score = [&](Key k) { return std::pair{profile->hits(k.first, k.second), profile->saliency(k.first, k.second)}; };
        std::stable_sort(keys.begin(), keys.end(), [&](Key x, Key y) { return score(x) > score(y); });
        keys.resize(std::min<size_t>(count, keys.size()));
      }
    }
    const size_t hot_count = keys.size();
    std::unordered_set<int> selected;
    for (auto [l, e] : keys) selected.insert(l * 256 + e);
    for (uint32_t e = 0; e < 256 && keys.size() < count; ++e)
      for (auto& l : a.layers) {
        if (keys.size() < count && !l.is_mtp && l.bucket_id == idb && e < l.n_experts &&
            !selected.contains(l.layer_idx * 256 + e))
          keys.emplace_back(l.layer_idx, e);
      }
    if (keys.size() != count) return fail(err, "Incomplete expert bucket");
    const size_t prot_n = use_two_q ? std::min(hot_count, p->buckets[idb].max_protected()) : 0u;
    p->buckets[idb].protected_count = prot_n;
    if (use_two_q) p->tick = std::max<uint64_t>(p->tick, prot_n + 4);
    // Fill each slot exactly once, without charging warmup to inference hit rates.
    auto& slots = p->buckets[idb].slots;
    std::atomic<bool> ok{true};
    auto warm = [&](size_t i) {
      for (; i < count && ok; i += 8) {
        auto [l, e] = keys[i];
        int key = l * 256 + e;
        if (!p->fetch(key, i)) {
          ok = false;
          break;
        }
        p->map[key] = i;
        if (!use_two_q) {
          slots[i] = {key, 0, uint16_t(profile && profile->hits(l, e) ? 4u : 1u), 0, false};
        } else if (i < prot_n) {
          uint16_t f = uint16_t(2 + (3 * (prot_n - 1 - i)) / std::max<size_t>(1, prot_n));
          slots[i] = {key, 1, f, uint64_t(2 + prot_n - i), false};
        } else if (i < hot_count) {
          slots[i] = {key, 0, 1, 1, false};
        } else {
          slots[i] = {key, 0, 0, 0, false};
        }
      }
    };
    dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
      warm(i);
    });
    if (!ok) return fail(err, "Expert warmup read failed");
  }
  p->stats.active = true;
  p->stats.resident_bytes = p->stats.capacity_bytes;
  p->stats.ssd_read_bytes = p->stats.resident_bytes;
  impl_ = std::move(p);
  return true;
}
bool ExpertCacheManager::ensure_layer_experts(uint32_t l, const uint32_t* ids, uint32_t n, std::string& err) {
  err.clear();
  if (!impl_) return fail(err, "Inactive expert cache");
  std::lock_guard lock(impl_->mu);
  return impl_->fill(l, ids, n, err);
}
void ExpertCacheManager::record_hit_layers(uint32_t layers, uint32_t experts) {
  if (!impl_) return;
  std::lock_guard lock(impl_->mu);
  impl_->stats.layer_hits += layers;
  impl_->stats.expert_hits += experts;
}
void ExpertCacheManager::record_hit_window(uint32_t first_layer, uint32_t end_layer, uint32_t batch_size,
                                           const ExpertStepSlotObs* step_obs) {
  if (!impl_ || first_layer >= end_layer) return;
  std::lock_guard lock(impl_->mu);
  end_layer = std::min(end_layer, impl_->layout.n_trunk_layers);
  if (first_layer >= end_layer) return;
  const uint32_t slots_per_layer = std::min<uint32_t>(batch_size, 8u) * 8u;
  if (!step_obs || !slots_per_layer) {
    impl_->stats.layer_hits += (end_layer - first_layer);
    return;
  }
  uint32_t lookups = 0;
  for (uint32_t l = first_layer; l < end_layer; ++l) {
    uint32_t seen[8] = {};
    const auto& lay = impl_->layout.layers[l];
    auto& b = impl_->buckets[lay.bucket_id];
    const auto* row = step_obs + size_t(l) * 64u;
    for (uint32_t i = 0; i < slots_per_layer; ++i) {
      uint32_t e = row[i].logical_eid;
      if (e >= lay.n_experts) continue;
      uint32_t bit = 1u << (e & 31u);
      if (seen[e >> 5] & bit) continue;
      seen[e >> 5] |= bit;
      ++lookups;
      if (impl_->policy != Impl::CachePolicy::LEGACY) {
        int slot = impl_->map[l * 256 + e];
        if (slot >= 0) b.touch_hit(b.slots[slot], impl_->tick, impl_->policy == Impl::CachePolicy::TWO_Q);
      }
    }
  }
  impl_->stats.layer_hits += (end_layer - first_layer);
  impl_->stats.expert_hits += lookups;
}
ExpertCacheStats ExpertCacheManager::stats() const {
  if (!impl_) return {};
  std::scoped_lock lock(impl_->mu, impl_->mirror_mu);
  auto s = impl_->stats;
  s.nvme_mirror_bytes = impl_->mirrored;
  return s;
}
uint64_t ExpertCacheManager::trim_under_pressure(double fraction) {
  if (!impl_ || !(fraction >= 0 && fraction < 1)) return 0;
  auto& p = *impl_;
  std::lock_guard lock(p.mu);
  auto before = p.stats.capacity_bytes;
  for (auto& spec : p.layout.buckets) {
    auto& b = p.buckets[spec.bucket_id];
    auto n = std::max(minimum_slots(p.layout, spec.bucket_id), uint32_t(b.slots.size() * fraction));
    if (n >= b.slots.size()) continue;
    Impl::Bucket next;
    if (!next.allocate(p.device, spec, n)) continue;
    std::vector<size_t> order(b.slots.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) {
      auto& x = b.slots[i];
      auto& y = b.slots[j];
      return std::tuple{x.key >= 0, x.tier, x.freq, x.last} > std::tuple{y.key >= 0, y.tier, y.freq, y.last};
    });
    for (auto& s : b.slots)
      if (s.key >= 0) {
        p.map[s.key] = -1;
        p.stats.resident_bytes -= spec.total_exp_bytes;
      }
    for (size_t i = 0; i < n; ++i) {
      auto j = order[i];
      auto s = b.slots[j];
      if (s.key < 0) break;
      size_t k = 0;
      for (auto size : {spec.gate_exp_bytes, spec.up_exp_bytes, spec.down_exp_bytes}) {
        memcpy(static_cast<uint8_t*>(next.buffers[k].contents) + i * size,
               static_cast<uint8_t*>(b.buffers[k].contents) + j * size, size);
        ++k;
      }
      if (s.tier == 1) {
        if (next.protected_count < next.max_protected())
          ++next.protected_count;
        else {
          s.tier = 0;
          s.freq = 1;
        }
      }
      next.slots[i] = s;
      p.map[s.key] = i;
      p.stats.resident_bytes += spec.total_exp_bytes;
    }
    p.stats.capacity_bytes -= (b.slots.size() - n) * spec.total_exp_bytes;
    b = std::move(next);
  }
  return before - p.stats.capacity_bytes;
}
void ExpertCacheManager::maybe_mirror_hot_experts_to_nvme(const ExpertProfile& profile) {
  if (!impl_ || !impl_->layout.is_external_volume || profile.observed_tokens() < 2048) return;
  auto& p = *impl_;
  std::lock_guard lock(p.mu);
  if (p.worker.joinable()) return;
  auto home = env("HOME");
  std::error_code ec;
  if (home.empty() || fs::space(home, ec).available <= 28 * GiB || ec) return;
  struct statfs volume{};
  if (statfs(home.c_str(), &volume) || !(volume.f_flags & MNT_LOCAL) ||
      std::string_view(volume.f_mntonname).starts_with("/Volumes/"))
    return;
  std::vector<Key> keys;
  for (auto& b : p.layout.buckets) {
    auto hot = profile.top_hot_experts_for_bucket(p.layout, b.bucket_id, b.total_logical_experts);
    keys.insert(keys.end(), hot.begin(), hot.end());
  }
  if (keys.empty()) return;
  std::stable_sort(keys.begin(), keys.end(), [&](Key x, Key y) {
    return profile.hits(x.first, x.second) > profile.hits(y.first, y.second);
  });
  auto dir = private_dir(home + "/Library/Caches/Mako/hot_experts");
  TempFile file;
  if (dir.empty() || !file.create(dir + "/" + hex_id(p.layout.model_fingerprint))) return;
  // Unlink immediately. The open fd keeps the mirror live until shutdown, and
  // the OS reclaims its space even when the application exits unexpectedly.
  if (unlink(file.path.c_str()) != 0) return;
  file.path.clear();
  p.mirror.fd = std::exchange(file.fd, -1);
  fcntl(p.mirror.fd, F_NOCACHE, 1);
  try {
    p.worker = std::thread([&p, keys = std::move(keys)] {
      try {
        p.copy_hot(keys);
      } catch (const std::bad_alloc&) {
      }
    });
  } catch (const std::system_error&) {
    close(p.mirror.fd);
    p.mirror.fd = -1;
  }
}
namespace {
struct Header {
  std::vector<uint8_t> bytes;
  template <class T>
  void put(T value) {
    auto p = reinterpret_cast<const uint8_t*>(&value);
    bytes.insert(bytes.end(), p, p + sizeof value);
  }
  void str(const std::string& s) {
    put(uint64_t(s.size()));
    bytes.insert(bytes.end(), s.begin(), s.end());
  }
  uint64_t count = 0;
  void number(const std::string& key, uint64_t v) {
    str(key);
    put(10u);
    put(v);
    ++count;
  }
  void text(const std::string& key, const std::string& v) {
    str(key);
    put(8u);
    str(v);
    ++count;
  }
};
struct Slice {
  GgufTensorInfo info;
  const PruneLayerDecision* decision = nullptr;
  int fd = -1;
};
}  // namespace
bool prune_qwen4_gguf(const PruneOptions& opts, const ExpertProfile& profile, PrunePlan& plan,
                      std::string& err, const PruneProgressFn& progress,
                      const ExpertProfile* anchor_profile) {
  auto cancelled = [&] { return opts.cancel_flag && opts.cancel_flag->load(); };
  if (progress) progress("planning", 0);
  if (cancelled()) return fail(err, "Cancelled");
  std::vector<std::string> paths;
  if (!resolve_ollama_model_blobs(opts.source_gguf, paths, err)) return false;
  GgufFile g, external;
  ExpertModelLayout a;
  if (!g.open(paths.front(), err) || !inspect_qwen4_expert_layout(g, a, err) ||
      !solve_reap_prune_plan(a, profile, opts, plan, err, anchor_profile))
    return false;
  std::error_code ec;
  auto source = fs::canonical(g.path(), ec);
  if (ec) return fail(err, "Cannot locate source GGUF");
  auto dest = opts.output_gguf;
  if (dest.empty()) {
    auto dir = resolve_mako_models_dir();
    if (dir.empty()) return fail(err, "Cannot create Mako models directory");
    dest = dir + "/slim-" + hex_id(a.model_fingerprint) + "-" + std::to_string(plan.avg_kept_experts) +
           (plan.external_ple ? "-external" : "") + ".gguf";
  }
  if (fs::exists(dest, ec) || ec) return fail(err, "Output already exists or is inaccessible");
  Fd input, ple_input;
  input.fd = open(source.c_str(), O_RDONLY | O_CLOEXEC);
  if (input.fd < 0) return fail(err, "Cannot reopen source GGUF");
  fcntl(input.fd, F_NOCACHE, 1);
  auto ple = g.find_tensor(ple_name);
  if (a.has_external_ple) {
    if (!external.open(a.external_ple_path, err)) return false;
    ple = external.find_tensor(ple_name);
    if (!ple || ple->file_offset != a.external_ple_offset || ple->n_bytes != a.external_ple_bytes)
      return fail(err, "External PLE does not match source GGUF");
    if (!plan.external_ple) {
      ple_input.fd = open(a.external_ple_path.c_str(), O_RDONLY | O_CLOEXEC);
      if (ple_input.fd < 0) return fail(err, "Cannot open external PLE");
      fcntl(ple_input.fd, F_NOCACHE, 1);
    }
  }
  // Pass 1: compute the complete directory before writing any tensor data.
  const auto alignment = g.get_u64("general.alignment", 32);
  if (!alignment || alignment > (1u << 20) || (alignment & (alignment - 1)))
    return fail(err, "Invalid GGUF alignment");
  auto align = [&](uint64_t n) { return (n + alignment - 1) & ~(alignment - 1); };
  std::unordered_map<std::string, const PruneLayerDecision*> decisions;
  for (auto& d : plan.layers)
    for (auto suffix : {"gate_inp.weight", "gate_exps.weight", "up_exps.weight", "down_exps.weight"})
      decisions.emplace(prefix(d.layer_idx) + suffix, &d);
  std::vector<Slice> slices;
  uint64_t payload = 0;
  auto add = [&](GgufTensorInfo t, int fd) {
    auto it = decisions.find(t.name);
    auto d = it == decisions.end() ? nullptr : it->second;
    if (d) {
      t.dims[t.n_dims - 1] = d->kept_experts;
      t.n_bytes = t.n_bytes / d->orig_experts * d->kept_experts;
    }
    t.rel_offset = align(payload);
    payload = t.rel_offset + t.n_bytes;
    slices.push_back({std::move(t), d, fd});
  };
  for (auto& t : g.tensors())
    if (!(plan.external_ple && t.name == ple_name)) add(t, input.fd);
  if (a.has_external_ple && !plan.external_ple) add(*ple, ple_input.fd);
  Header meta, dir, header;
  meta.text("general.name",
            opts.model_display_name.empty() ? a.source_model_name + " Slim" : opts.model_display_name);
  meta.number("mako.prune.version", 1);
  meta.number("mako.prune.source_fingerprint", a.model_fingerprint);
  meta.number("mako.prune.avg_kept_experts", plan.avg_kept_experts);
  meta.str("mako.prune.layer_experts");
  meta.put(9u);
  meta.put(4u);
  meta.put(uint64_t(plan.layers.size()));
  ++meta.count;
  for (auto& d : plan.layers) meta.put(d.kept_experts);
  if (plan.external_ple) {
    meta.text("mako.ple.external_path", a.has_external_ple ? a.external_ple_path : source.string());
    meta.number("mako.ple.external_offset", ple->file_offset);
    meta.number("mako.ple.external_bytes", ple->n_bytes);
    meta.number("mako.ple.external_type", uint32_t(ple->type));
    meta.number("mako.ple.external_rows", ple->dims[1]);
  }
  std::vector<std::pair<uint64_t, uint64_t>> records;
  uint64_t raw = 0;
  for (auto& [key, v] : g.metadata()) {
    if (key == "general.name" || key.starts_with("mako.prune.") || key.starts_with("mako.ple.external_"))
      continue;
    records.emplace_back(v.record_offset, v.record_bytes);
    raw += v.record_bytes;
  }
  std::sort(records.begin(), records.end());
  for (auto& s : slices) {
    auto& t = s.info;
    dir.str(t.name);
    dir.put(t.n_dims);
    for (uint32_t i = 0; i < t.n_dims; ++i) dir.put(t.dims[i]);
    dir.put(uint32_t(t.type));
    dir.put(t.rel_offset);
  }
  header.put(0x46554747u);
  header.put(3u);
  header.put(uint64_t(slices.size()));
  header.put(uint64_t(records.size() + meta.count));
  auto data = align(header.bytes.size() + raw + meta.bytes.size() + dir.bytes.size());
  plan.est_output_file_bytes = data + payload;
  if (progress) progress("writing", 0.05);
  if (cancelled()) return fail(err, "Cancelled");
  TempFile file;
  if (!file.create(dest)) return fail(err, "Cannot create temporary GGUF");
  fcntl(file.fd, F_NOCACHE, 1);
  // Pass 2: one bounded buffer, even for very large vocabulary arrays and PLE.
  std::vector<uint8_t> buf(16u << 20);
  auto copy = [&](int fd, uint64_t offset, uint64_t bytes, uint64_t position) {
    while (bytes) {
      if (cancelled()) return fail(err, "Cancelled");
      size_t n = std::min<uint64_t>(bytes, buf.size());
      if (!read_all(fd, buf.data(), n, offset) || !file.put(buf.data(), n))
        return fail(err, "GGUF streaming I/O failed");
      bytes -= n;
      offset += n;
      position += n;
      if (progress && position >= data && n == buf.size())
        progress("writing", .05 + .90 * position / plan.est_output_file_bytes);
    }
    return true;
  };
  if (!file.put(header.bytes.data(), header.bytes.size())) return fail(err, "GGUF header write failed");
  for (auto [off, len] : records)
    if (!copy(input.fd, off, len, 0)) return false;
  if (!file.put(meta.bytes.data(), meta.bytes.size()) || !file.put(dir.bytes.data(), dir.bytes.size()))
    return fail(err, "GGUF directory write failed");
  for (auto& s : slices) {
    auto& t = s.info;
    auto pos = data + t.rel_offset;
    if (lseek(file.fd, pos, SEEK_SET) < 0) return fail(err, "GGUF seek failed");
    if (auto d = s.decision) {
      uint64_t stride = t.n_bytes / d->kept_experts;
      for (auto e : d->kept_ids) {
        if (!copy(s.fd, t.file_offset + stride * e, stride, pos)) return false;
        pos += stride;
      }
    } else if (!copy(s.fd, t.file_offset, t.n_bytes, pos))
      return false;
    if (progress)
      progress("writing", .05 + .90 * (data + t.rel_offset + t.n_bytes) / plan.est_output_file_bytes);
  }
  if (progress) progress("verifying", .97);
  if (cancelled()) return fail(err, "Cancelled");
  GgufFile check;
  ExpertModelLayout result;
  if (!check.open(file.path, err) || !inspect_qwen4_expert_layout(check, result, err)) return false;
  if (check.file_size() != plan.est_output_file_bytes ||
      weights(result) != plan.est_output_gpu_weight_bytes || result.has_external_ple != plan.external_ple ||
      check.tensors().size() != slices.size())
    return fail(err, "Output GGUF layout mismatch");
  for (auto& s : slices) {
    auto t = check.find_tensor(s.info.name);
    if (!t || t->file_offset != data + s.info.rel_offset || t->n_bytes != s.info.n_bytes ||
        t->type != s.info.type)
      return fail(err, "Output tensor mismatch");
  }
  if (cancelled()) return fail(err, "Cancelled");
  if (!file.publish(dest, false)) return fail(err, "Failed to publish GGUF");
  if (progress) progress("done", 1);
  return true;
}
}  // namespace mdock
