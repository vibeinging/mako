namespace mdock { class ExpertProfile; }  // Forward declaration for the frozen SoftMoeManager API.
#include "md_expert.h"
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <pthread/qos.h>
#include <sys/mount.h>
#include <sys/sysctl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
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
bool pwrite_all(int fd, const void* src, size_t n, uint64_t offset) {
  auto p = static_cast<const uint8_t*>(src);
  while (n) {
    ssize_t w = pwrite(fd, p, n, offset);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return false;
    p += w;
    offset += w;
    n -= w;
  }
  return true;
}
bool preadv_all(int fd, iovec* iov, int iovcnt, uint64_t offset) {
  int idx = 0;
  while (idx < iovcnt) {
    if (iov[idx].iov_len == 0) {
      ++idx;
      continue;
    }
    ssize_t r = preadv(fd, iov + idx, iovcnt - idx, static_cast<off_t>(offset));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    offset += static_cast<uint64_t>(r);
    size_t rem = static_cast<size_t>(r);
    while (idx < iovcnt && rem > 0) {
      if (rem >= iov[idx].iov_len) {
        rem -= iov[idx].iov_len;
        ++idx;
      } else {
        iov[idx].iov_base = static_cast<uint8_t*>(iov[idx].iov_base) + rem;
        iov[idx].iov_len -= rem;
        rem = 0;
      }
    }
  }
  return true;
}
constexpr uint32_t kL2Magic = 0x324C4B4Du;  // "MKL2"
constexpr uint32_t kL2Version = 2u;
constexpr uint64_t kL2DataOffset = 262144ull;  // 256 KiB (16 x 16 KiB Apple Silicon pages)
constexpr size_t kL2KeyCount = kMaxTrunkExpertLayers * kMaxExpertsPerLayer;  // 64 * 256 = 16,384
struct L2HeaderV1 {
  uint32_t magic = kL2Magic;
  uint32_t version = kL2Version;
  uint64_t fingerprint = 0u;
  uint64_t source_file_size = 0u;
  uint64_t data_end = kL2DataOffset;
  uint32_t n_trunk_layers = 0u;
  uint32_t entry_count = 0u;
  uint64_t offsets[kL2KeyCount] = {};
  uint32_t sizes[kL2KeyCount] = {};
  uint64_t header_checksum = 0u;
  uint8_t pad[kL2DataOffset - 48u - kL2KeyCount * sizeof(uint64_t) - kL2KeyCount * sizeof(uint32_t)] = {};
  uint64_t hash() const { return fnv(this, offsetof(L2HeaderV1, header_checksum)); }
};
static_assert(sizeof(L2HeaderV1) == kL2DataOffset, "L2HeaderV1 must be 256 KiB");
bool is_local_internal_dir(const std::string& dir) {
  struct statfs volume{};
  if (dir.empty() || statfs(dir.c_str(), &volume) != 0) return false;
  if (!(volume.f_flags & MNT_LOCAL)) return false;
  if (std::string_view(volume.f_mntonname).starts_with("/Volumes/")) return false;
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
std::string resolve_l2_cache_path(uint64_t fp) {
  auto override_dir = env("MAKO_L2_CACHE_DIR");
  if (override_dir == "off" || env("MAKO_L2_CACHE") == "0") return {};
  std::string dir;
  if (!override_dir.empty()) {
    dir = private_dir(override_dir);
  } else if (!env("HOME").empty()) {
    dir = private_dir(env("HOME") + "/Library/Caches/Mako/hot_experts");
  }
  return dir.empty() ? "" : dir + "/" + hex_id(fp) + ".l2cache";
}
bool expert_quant_fmt(GgmlType t, uint32_t& fmt) {
  switch (t) {
    case GgmlType::Q4_K: fmt = static_cast<uint32_t>(ExpertQuantType::Q4_K); break;
    case GgmlType::Q5_K: fmt = static_cast<uint32_t>(ExpertQuantType::Q5_K); break;
    case GgmlType::Q6_K: fmt = static_cast<uint32_t>(ExpertQuantType::Q6_K); break;
    case GgmlType::Q8_0: fmt = static_cast<uint32_t>(ExpertQuantType::Q8_0); break;
    case GgmlType::F16:  fmt = static_cast<uint32_t>(ExpertQuantType::F16);  break;
    case GgmlType::BF16: fmt = static_cast<uint32_t>(ExpertQuantType::BF16); break;
    case GgmlType::F32:  fmt = static_cast<uint32_t>(ExpertQuantType::F32);  break;
    case GgmlType::Q4_0: fmt = static_cast<uint32_t>(ExpertQuantType::Q4_0); break;
    case GgmlType::Q5_0: fmt = static_cast<uint32_t>(ExpertQuantType::Q5_0); break;
    case GgmlType::Q4_1: fmt = static_cast<uint32_t>(ExpertQuantType::Q4_1); break;
    case GgmlType::Q5_1: fmt = static_cast<uint32_t>(ExpertQuantType::Q5_1); break;
    case GgmlType::Q2_K: fmt = static_cast<uint32_t>(ExpertQuantType::Q2_K); break;
    case GgmlType::Q3_K: fmt = static_cast<uint32_t>(ExpertQuantType::Q3_K); break;
    case GgmlType::IQ4_NL: fmt = static_cast<uint32_t>(ExpertQuantType::IQ4_NL); break;
    case GgmlType::IQ4_XS: fmt = static_cast<uint32_t>(ExpertQuantType::IQ4_XS); break;
    default:
      return false;
  }
  return true;
}

uint64_t expert_row_bytes(GgmlType t, uint32_t K) {
  uint32_t fmt = 0u;
  if (!expert_quant_fmt(t, fmt) || K == 0u) return 0u;
  const size_t blk_sz = ggml_type_block_size(t);
  const size_t blk_bytes = ggml_type_byte_size(t);
  if (blk_sz == 0u || blk_bytes == 0u || (K % blk_sz) != 0u) return 0u;
  return uint64_t(K / blk_sz) * uint64_t(blk_bytes);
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
  for (uint32_t l = 0; l < 41u; ++l) {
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
    x.up_type = up->type;
    x.down_type = down->type;
    if (!l) {
      a.hidden_dim = r->dims[0];
      a.moe_inter_dim = gate->dims[1];
    }
    auto routed_format = [](GgmlType type, uint32_t& fmt) {
      return type != GgmlType::F16 && type != GgmlType::BF16 && type != GgmlType::F32 &&
             expert_quant_fmt(type, fmt);
    };
    if (r->dims[0] != a.hidden_dim || r->dims[0] % ggml_type_block_size(r->type) || gate->type != up->type ||
        !routed_format(x.gu_type, x.gu_fmt) || !routed_format(x.down_type, x.down_fmt))
      return fail(err, "Unsupported expert type or router shape at " + p);
    x.up_fmt = x.gu_fmt;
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
             (a.buckets[x.bucket_id].gu_fmt != x.gu_fmt || a.buckets[x.bucket_id].up_fmt != x.up_fmt ||
              a.buckets[x.bucket_id].down_fmt != x.down_fmt))
        ++x.bucket_id;
      if (x.bucket_id == a.buckets.size()) {
        if (x.bucket_id >= kMaxExpertBuckets) return fail(err, "Too many expert formats");
        a.buckets.push_back({x.bucket_id, x.gu_type, x.down_type, x.gu_fmt, x.down_fmt, x.gate_exp_bytes,
                             x.up_exp_bytes, x.down_exp_bytes, x.total_exp_bytes, 0, 0, x.up_type, x.up_fmt});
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

bool inspect_general_moe_expert_layout(const GgufFile& g, ExpertModelLayout& out, std::string& err) {
  err.clear();
  if (!g.mapped_base()) return fail(err, "GGUF file is not mapped");
  const std::string arch = g.get_string("general.architecture");
  if (arch != "qwen3moe" && arch != "qwen2moe")
    return fail(err, "Expected qwen3moe or qwen2moe GGUF (got '" + arch + "')");

  ExpertModelLayout a;
  a.file_size = g.file_size();
  a.source_model_name = g.get_string("general.name", fs::path(g.path()).stem().string());
  a.model_fingerprint = fnv(&a.file_size, sizeof a.file_size, fnv(g.mapped_base(), g.data_offset()));
  struct statfs vol{};
  a.is_external_volume =
      g.path().starts_with("/Volumes/") ||
      (!statfs(g.path().c_str(), &vol) &&
       (std::string_view(vol.f_mntonname).starts_with("/Volumes/") || !(vol.f_flags & MNT_LOCAL)));
  a.is_pruned = false;

  const uint64_t n_layers = g.get_u64(arch + ".block_count", 0);
  if (!n_layers || n_layers > kMaxTrunkExpertLayers)
    return fail(err, "Unsupported general MoE block_count (" + std::to_string(n_layers) + ")");
  const uint64_t used = g.get_u64(arch + ".expert_used_count", 0);
  if (!used || used > 16) return fail(err, "Invalid expert_used_count");
  a.n_expert_used = static_cast<uint32_t>(used);

  const uint64_t meta_experts = g.get_u64(arch + ".expert_count", 0);
  if (meta_experts < 2 || meta_experts > kMaxExpertsPerLayer)
    return fail(err, "Invalid expert_count (" + std::to_string(meta_experts) + ")");
  a.hidden_dim = static_cast<uint32_t>(g.get_u64(arch + ".embedding_length", 0));
  a.moe_inter_dim = static_cast<uint32_t>(g.get_u64(arch + ".expert_feed_forward_length", 0));
  if (a.moe_inter_dim == 0u) {
    for (uint32_t l = 0; l < n_layers; ++l) {
      if (const auto* gt = g.find_tensor(prefix(l) + "gate_exps.weight"); gt && gt->n_dims == 3) {
        a.moe_inter_dim = static_cast<uint32_t>(gt->dims[1]);
        break;
      }
    }
  }
  if (!a.hidden_dim || !a.moe_inter_dim)
    return fail(err, "Missing hidden_dim or expert_feed_forward_length");

  std::unordered_set<const GgufTensorInfo*> routed;
  for (uint32_t l = 0; l < n_layers; ++l) {
    auto p = prefix(l);
    auto r = g.find_tensor(p + "gate_inp.weight");
    auto gate = g.find_tensor(p + "gate_exps.weight");
    auto up = g.find_tensor(p + "up_exps.weight");
    auto down = g.find_tensor(p + "down_exps.weight");
    if (!r || !gate || !up || !down || r->n_dims != 2 || !r->n_bytes ||
        r->dims[0] != a.hidden_dim || r->dims[1] < 2 || r->dims[1] > kMaxExpertsPerLayer)
      return fail(err, "Invalid general MoE expert layout at " + p);

    ExpertLayerLayout x;
    x.layer_idx = l;
    x.is_mtp = false;
    x.n_experts = static_cast<uint32_t>(r->dims[1]);
    x.gu_type = gate->type;
    x.up_type = up->type;
    x.down_type = down->type;
    if (!expert_quant_fmt(x.gu_type, x.gu_fmt) || !expert_quant_fmt(x.up_type, x.up_fmt) ||
        !expert_quant_fmt(x.down_type, x.down_fmt))
      return fail(err, "Unsupported general MoE expert quant type at " + p);

    for (auto t : {gate, up, down}) {
      const uint32_t exp_K = (t == down) ? a.moe_inter_dim : a.hidden_dim;
      const uint32_t exp_N = (t == down) ? a.hidden_dim : a.moe_inter_dim;
      const uint64_t row_b = expert_row_bytes(t->type, exp_K);
      if (t->n_dims != 3 || t->dims[2] != x.n_experts || t->dims[0] != exp_K || t->dims[1] != exp_N ||
          row_b == 0u || t->n_bytes != row_b * uint64_t(exp_N) * uint64_t(x.n_experts))
        return fail(err, "Invalid general MoE expert dimensions/bytes: " + t->name);
      routed.insert(t);
    }

    a.model_fingerprint = fnv(g.tensor_data(*r), std::min<uint64_t>(4096, r->n_bytes), a.model_fingerprint);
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
          if (!std::isfinite(v)) { all_finite = false; break; }
          acc += double(v) * double(v);
        }
        if (!all_finite) break;
        double nrm = std::sqrt(acc);
        if (!std::isfinite(nrm)) { all_finite = false; break; }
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

    ++a.n_trunk_layers;
    a.routed_expert_bytes += x.total_exp_bytes * x.n_experts;
    while (x.bucket_id < a.buckets.size() &&
           (a.buckets[x.bucket_id].gu_fmt != x.gu_fmt || a.buckets[x.bucket_id].up_fmt != x.up_fmt ||
            a.buckets[x.bucket_id].down_fmt != x.down_fmt ||
            a.buckets[x.bucket_id].gate_exp_bytes != x.gate_exp_bytes ||
            a.buckets[x.bucket_id].up_exp_bytes != x.up_exp_bytes ||
            a.buckets[x.bucket_id].down_exp_bytes != x.down_exp_bytes))
      ++x.bucket_id;
    if (x.bucket_id == a.buckets.size()) {
      if (x.bucket_id >= kMaxExpertBuckets) return fail(err, "Too many general MoE expert format buckets");
      a.buckets.push_back({x.bucket_id, x.gu_type, x.down_type, x.gu_fmt, x.down_fmt, x.gate_exp_bytes,
                           x.up_exp_bytes, x.down_exp_bytes, x.total_exp_bytes, 0, 0, x.up_type, x.up_fmt});
    }
    auto& b = a.buckets[x.bucket_id];
    ++b.layer_count;
    b.total_logical_experts += x.n_experts;
    a.layers.push_back(x);
  }
  if (!a.n_trunk_layers) return fail(err, "Missing routed MoE layers");

  std::vector<const GgufTensorInfo*> sorted;
  for (auto& t : g.tensors()) sorted.push_back(&t);
  std::sort(sorted.begin(), sorted.end(), [](auto l, auto r) { return l->file_offset < r->file_offset; });
  uint64_t end = g.data_offset();
  auto& ranges = a.non_dynamic_warm_ranges;
  for (auto t : sorted) {
    if (!t->n_bytes || t->file_offset < end || g.find_tensor(t->name) != t)
      return fail(err, "Invalid or overlapping tensor: " + t->name);
    end = t->file_offset + t->n_bytes;
    if (routed.contains(t)) continue;
    a.dense_gpu_bytes += t->n_bytes;
    if (!ranges.empty() && ranges.back().first + ranges.back().second == t->file_offset)
      ranges.back().second += t->n_bytes;
    else
      ranges.emplace_back(t->file_offset, t->n_bytes);
  }
  out = std::move(a);
  return true;
}

bool inspect_general_moe_expert_layout(const GgufFile& gguf, ExpertLayout* out, std::string* err) {
  std::string local_err;
  if (!out) {
    if (err) *err = "Null output pointer";
    return false;
  }
  bool ok = inspect_general_moe_expert_layout(gguf, *out, local_err);
  if (err) *err = std::move(local_err);
  return ok;
}
namespace {
// Fixed-width little-endian v1 (<= 41 layers) and v2 (<= 65 layers). Only counts and aggregate scores go on disk.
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

struct ProfileV2 {
  uint32_t magic = 0x46525045, version = 2;
  uint64_t fingerprint = 0, tokens = 0, exact = 0;
  uint32_t layers = 0, widths[kMaxExpertLayers] = {};
  uint64_t hits[kMaxExpertLayers][kMaxExpertsPerLayer] = {};
  double scores[kMaxExpertLayers][kMaxExpertsPerLayer] = {};
  uint64_t checksum = 0;
  uint64_t hash() const { return fnv(this, offsetof(ProfileV2, checksum)); }
};
}  // namespace
void ExpertProfile::reset(uint64_t fp, uint32_t n, const uint32_t* widths) {
  fingerprint_ = fp;
  n_layers_ = std::min(n, kMaxExpertLayers);
  observed_tokens_ = exact_saliency_tokens_ = last_flushed_tokens_ = 0;
  memset(hits_, 0, sizeof hits_);
  memset(saliency_, 0, sizeof saliency_);
  for (uint32_t l = 0; l < kMaxExpertLayers; ++l)
    layer_experts_[l] = l < n_layers_ ? (widths ? std::min(widths[l], 256u) : 256) : 0;
}
bool ExpertProfile::save_to_file(const std::string& path) const {
  TempFile f;
  if (n_layers_ <= 41u) {
    auto d = std::make_unique<ProfileV1>();
    d->fingerprint = fingerprint_;
    d->layers = n_layers_;
    d->tokens = observed_tokens_;
    d->exact = exact_saliency_tokens_;
    memcpy(d->widths, layer_experts_, sizeof d->widths);
    memcpy(d->hits, hits_, sizeof d->hits);
    memcpy(d->scores, saliency_, sizeof d->scores);
    d->checksum = d->hash();
    return f.create(path) && f.put(d.get(), sizeof *d) && f.publish(path, true);
  }
  auto d = std::make_unique<ProfileV2>();
  d->fingerprint = fingerprint_;
  d->layers = n_layers_;
  d->tokens = observed_tokens_;
  d->exact = exact_saliency_tokens_;
  memcpy(d->widths, layer_experts_, sizeof d->widths);
  memcpy(d->hits, hits_, sizeof d->hits);
  memcpy(d->scores, saliency_, sizeof d->scores);
  d->checksum = d->hash();
  return f.create(path) && f.put(d.get(), sizeof *d) && f.publish(path, true);
}
bool ExpertProfile::load_from_file(const std::string& path, uint64_t fp) {
  Fd f;
  f.fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
  struct stat st{};
  if (f.fd < 0 || fstat(f.fd, &st) || !S_ISREG(st.st_mode)) return false;
  if (st.st_size == static_cast<off_t>(sizeof(ProfileV1))) {
    auto d = std::make_unique<ProfileV1>();
    if (!read_all(f.fd, d.get(), sizeof *d, 0) || d->magic != 0x46525045 || d->version != 1 ||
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
    memcpy(hits_, d->hits, sizeof d->hits);
    memcpy(saliency_, d->scores, sizeof d->scores);
    return true;
  }
  if (st.st_size == static_cast<off_t>(sizeof(ProfileV2))) {
    auto d = std::make_unique<ProfileV2>();
    if (!read_all(f.fd, d.get(), sizeof *d, 0) || d->magic != 0x46525045 || d->version != 2 ||
        d->fingerprint != fp || !d->layers || d->layers > kMaxExpertLayers || d->exact > d->tokens ||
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
    memcpy(hits_, d->hits, sizeof d->hits);
    memcpy(saliency_, d->scores, sizeof d->scores);
    return true;
  }
  return false;
}
bool ExpertProfile::flush_if_needed(const std::string& path, bool force) {
  if (!force && observed_tokens_ - last_flushed_tokens_ < 256) return true;
  if (!save_to_file(path)) return false;
  last_flushed_tokens_ = observed_tokens_;
  return true;
}
void ExpertProfile::record_layer_token(uint32_t l, const uint32_t* ids, const float* scores, uint32_t k,
                                       bool exact) {
  if (l >= n_layers_ || !ids || !scores || !k || k > 16) return;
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
  if (!obs || count > stride || stride > kMaxExpertObsBatch) return;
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
  if (!a.n_trunk_layers || a.n_trunk_layers > kMaxTrunkExpertLayers || a.layers.size() != a.n_trunk_layers + a.has_mtp ||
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
    if (l.n_experts < 8 || l.n_experts > 256 || l.n_experts % 8 || l.layer_idx >= kMaxExpertLayers || !l.total_exp_bytes)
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
  if (!requested) {
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    auto host = mach_host_self();
    uint64_t reclaimable_queues = 0;
    uint64_t avail_for_files = 0;
    uint64_t free_bytes = 0;
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
      const uint64_t page_sz = uint64_t(vm_page_size);
      free_bytes = uint64_t(vm.free_count) * page_sz;
      // Disjoint XNU reclaimable page queues: free + inactive + speculative (read-ahead clean UBC).
      reclaimable_queues = (uint64_t(vm.free_count) + vm.inactive_count + vm.speculative_count) * page_sz;
      uint64_t memsize = 0;
      size_t msz = sizeof memsize;
      if (sysctlbyname("hw.memsize", &memsize, &msz, nullptr, 0) == 0 && memsize > 0) {
        const uint64_t non_file_bytes =
            (uint64_t(vm.wire_count) + vm.compressor_page_count + vm.internal_page_count) * page_sz;
        avail_for_files = subtract(memsize, non_file_bytes);
      }
    }
    mach_port_deallocate(mach_task_self(), host);

    const uint64_t raw_avail = std::max(reclaimable_queues, avail_for_files);
    int pressure_level = 1;  // 1 = NORMAL, 2 = WARN, 4 = CRITICAL
    size_t psz = sizeof pressure_level;
    (void)sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure_level, &psz, nullptr, 0);

    uint64_t swap_penalty = 0;
    if (pressure_level > 1 || free_bytes < GiB) {
      struct xsw_usage swap{};
      size_t n = sizeof swap;
      if (sysctlbyname("vm.swapusage", &swap, &n, nullptr, 0) == 0)
        swap_penalty = std::min<uint64_t>(swap.xsu_used, 2 * GiB);
    }

    // Zero-copy FULL mode maps file-backed weights directly (no anonymous MTLBuffer duplication),
    // so under NORMAL XNU memory pressure a 4 GiB OS reserve is sufficient.
    const uint64_t full_needed = a.dense_gpu_bytes + a.mtp_expert_bytes + a.routed_expert_bytes + extra;
    const uint64_t full_avail = subtract(raw_avail, swap_penalty + 4 * GiB);
    if (mode == ExpertMemoryMode::AUTO && pressure_level <= 1 && full_avail >= full_needed) {
      dynamic = false;
      return a.routed_expert_bytes;
    }

    // Dynamic Flash-MoE allocates anonymous MTLResourceStorageModeShared buffers; keep a 6 GiB OS reserve.
    const uint64_t dyn_avail = subtract(raw_avail, swap_penalty + 6 * GiB);
    const uint64_t pool = subtract(subtract(dyn_avail, extra), a.dense_gpu_bytes + a.mtp_expert_bytes);
    dynamic = true;
    return std::clamp(pool, minimum_pool(a), a.routed_expert_bytes);
  }
  uint64_t pool = subtract(subtract(requested, extra), a.dense_gpu_bytes + a.mtp_expert_bytes);
  dynamic = true;
  // An explicit cap is hard. init() rejects a pool too small for one complete trap.
  return std::min(pool, a.routed_expert_bytes);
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
      if (best < slots.size()) {
        if (slots[best].tier == 1) {
          slots[best].tier = 0;
          if (protected_count) --protected_count;
        }
        prot_hand = (best + 1) % slots.size();
      }
      return best;
    }
  };
  enum class CachePolicy : uint8_t { TWO_Q = 0, LEGACY = 1, CLOCK_REFRESH = 2 };
  enum class L2WritePolicy : uint8_t { IDLE_GATED = 0, EAGER = 1 };
  struct PromoItem {
    int key = -1;
    size_t size = 0;
    std::unique_ptr<uint8_t[]> payload;  // contiguous [gate|up|down] copied from L1 RAM (zero extra L3 reads)
  };
  static int64_t mono_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  CachePolicy policy = CachePolicy::TWO_Q;
  L2WritePolicy l2_write_policy = L2WritePolicy::IDLE_GATED;
  id<MTLDevice> device = nil;
  id<MTLBuffer> table = nil;
  int32_t* map = nullptr;
  ExpertModelLayout layout;
  std::vector<Bucket> buckets;
  Fd source, l2;
  std::string l2_dir, l2_path;
  std::unique_ptr<L2HeaderV1> l2_hdr;
  std::array<std::atomic<uint64_t>, kL2KeyCount> l2_offsets{};
  std::array<std::atomic<uint8_t>, kL2KeyCount> l2_ref_bit{};
  std::array<bool, kL2KeyCount> l2_pending{};
  std::array<bool, kL2KeyCount> deferred_queued{};
  uint64_t l2_cap_bytes = 0u;
  uint64_t l2_written_bytes = 0u;
  uint64_t l2_evictions = 0u;
  size_t l2_clock_hand = 0u;
  uint64_t promo_queued_bytes = 0u;
  bool l2_write_allowed = false;
  bool l2_wait_prefill = false;
  bool bg_started = false;
  std::deque<PromoItem> promo_q;
  std::deque<int> deferred_miss_q;
  std::vector<Key> bg_queue;
  size_t bg_cursor = 0u;
  std::atomic<uint32_t> active_traps{0};
  std::atomic<int64_t> last_trap_ns{0};
  std::atomic<bool> stop{false};
  std::thread l2_worker;
  std::mutex l2_mu, mu;
  std::condition_variable l2_cv;
  uint64_t mirrored = 0, tick = 0;
  ExpertCacheStats stats;
  ~Impl() {
    {
      std::lock_guard lock(l2_mu);
      stop = true;
    }
    l2_cv.notify_all();
    if (l2_worker.joinable()) l2_worker.join();
  }
  bool flush_l2_header_locked(bool do_fsync) {
    if (l2.fd < 0 || !l2_hdr || !l2_write_allowed) return false;
    l2_hdr->header_checksum = l2_hdr->hash();
    if (!pwrite_all(l2.fd, l2_hdr.get(), sizeof(L2HeaderV1), 0u)) return false;
    if (do_fsync) (void)fsync(l2.fd);
    return true;
  }
  bool write_l2_payload(int key, const void* data, size_t n, uint32_t& dirty_since_flush,
                        bool allow_evict = false) {
    if (key < 0 || size_t(key) >= kL2KeyCount || l2.fd < 0 || !l2_hdr || !l2_write_allowed) return false;
    if (l2_offsets[size_t(key)].load(std::memory_order_relaxed) != 0u) {
      std::lock_guard lock(l2_mu);
      l2_pending[size_t(key)] = false;
      return true;  // already cached: zero rewrite
    }
    const uint64_t start = l2_hdr->data_end;
    const uint64_t aligned_end = (start + n + 4095ull) & ~4095ull;
    if (aligned_end <= l2_cap_bytes) {
      if (!pwrite_all(l2.fd, data, n, start)) return false;
      // Publish to lock-free readers only after full [gate|up|down] payload is written.
      l2_ref_bit[size_t(key)].store(1u, std::memory_order_relaxed);
      l2_offsets[size_t(key)].store(start, std::memory_order_release);
      std::lock_guard lock(l2_mu);
      l2_hdr->offsets[size_t(key)] = start;
      l2_hdr->sizes[size_t(key)] = static_cast<uint32_t>(n);
      l2_hdr->data_end = aligned_end;
      ++l2_hdr->entry_count;
      mirrored += n;
      l2_written_bytes += n;
      l2_pending[size_t(key)] = false;
      if (++dirty_since_flush >= 32u) {
        if (flush_l2_header_locked(false)) dirty_since_flush = 0u;
      }
      return true;
    }

    if (!allow_evict) return false;

    // Crash-safe Clock second-chance slot recycling on cap saturation:
    // 1) Pick a cold victim slot with exact matching payload size.
    // 2) Unpublish victim & flush L2HeaderV1 BEFORE overwriting its offset on disk.
    // 3) Synchronize via empty mu fence (safe lock order) so no in-flight preadv reads reuse_off.
    // 4) Overwrite payload and publish new key.
    uint64_t reuse_off = 0u;
    {
      std::lock_guard lock(l2_mu);
      size_t victim = kL2KeyCount;
      for (size_t step = 0; step < 2u * kL2KeyCount; ++step) {
        const size_t cand = (l2_clock_hand + step) % kL2KeyCount;
        if (l2_hdr->offsets[cand] == 0u || l2_hdr->sizes[cand] != static_cast<uint32_t>(n)) continue;
        if (l2_ref_bit[cand].exchange(0u, std::memory_order_relaxed) != 0u) continue;
        victim = cand;
        l2_clock_hand = (cand + 1u) % kL2KeyCount;
        break;
      }
      if (victim == kL2KeyCount) return false;
      reuse_off = l2_hdr->offsets[victim];
      l2_offsets[victim].store(0u, std::memory_order_release);
      l2_hdr->offsets[victim] = 0u;
      l2_hdr->sizes[victim] = 0u;
      if (l2_hdr->entry_count > 0u) --l2_hdr->entry_count;
      if (mirrored >= n) mirrored -= n;
      // Flush header before overwriting reuse_off so power loss never leaves a dangling pointer.
      (void)flush_l2_header_locked(false);
    }
    // Reader fence (l2_mu not held -> matches mu -> l2_mu lock order; zero deadlock risk).
    {
      std::lock_guard<std::mutex> reader_fence(mu);
    }
    if (!pwrite_all(l2.fd, data, n, reuse_off)) return false;
    l2_ref_bit[size_t(key)].store(1u, std::memory_order_relaxed);
    l2_offsets[size_t(key)].store(reuse_off, std::memory_order_release);
    {
      std::lock_guard lock(l2_mu);
      l2_hdr->offsets[size_t(key)] = reuse_off;
      l2_hdr->sizes[size_t(key)] = static_cast<uint32_t>(n);
      ++l2_hdr->entry_count;
      mirrored += n;
      l2_written_bytes += n;
      ++l2_evictions;
      l2_pending[size_t(key)] = false;
      if (++dirty_since_flush >= 32u) {
        if (flush_l2_header_locked(false)) dirty_since_flush = 0u;
      }
    }
    return true;
  }
  void enqueue_slot_promotion(int key, size_t slot, bool is_miss) {
    if (key < 0 || size_t(key) >= kL2KeyCount || l2.fd < 0 || !l2_write_allowed) return;
    if (l2_offsets[size_t(key)].load(std::memory_order_acquire) != 0u) return;
    const auto& l = layout.layers[key / 256];
    const auto& b = buckets[l.bucket_id];
    const size_t total = static_cast<size_t>(l.total_exp_bytes);
    {
      std::lock_guard lock(l2_mu);
      if (l2_pending[size_t(key)]) return;
      if (promo_queued_bytes + total > (128ull << 20)) {
        if (is_miss && !deferred_queued[size_t(key)]) {
          deferred_queued[size_t(key)] = true;
          deferred_miss_q.push_back(key);
          l2_cv.notify_one();
        }
        return;
      }
      l2_pending[size_t(key)] = true;
      promo_queued_bytes += total;
    }
    PromoItem item;
    item.key = key;
    item.size = total;
    item.payload.reset(new uint8_t[total]);
    uint8_t* dst = item.payload.get();
    size_t i = 0;
    for (uint64_t sz : {l.gate_exp_bytes, l.up_exp_bytes, l.down_exp_bytes}) {
      memcpy(dst, static_cast<const uint8_t*>(b.buffers[i++].contents) + sz * slot, sz);
      dst += sz;
    }
    {
      std::lock_guard lock(l2_mu);
      promo_q.push_back(std::move(item));
    }
    l2_cv.notify_one();
  }
  void run_l2_worker() {
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
    std::vector<uint8_t> bg_buf;
    uint32_t dirty = 0u;
    constexpr int64_t kIdleQuietNs = 250'000'000LL;
    while (true) {
      PromoItem promo;
      bool has_promo = false;
      int deferred_key = -1;
      Key bg_key{0, 0};
      bool has_bg = false;
      {
        std::unique_lock lock(l2_mu);
        l2_cv.wait(lock, [&] {
          return !promo_q.empty() || !deferred_miss_q.empty() || bg_cursor < bg_queue.size() ||
                 stop.load(std::memory_order_relaxed);
        });
        const bool stopping = stop.load(std::memory_order_relaxed);
        if (!stopping && l2_write_policy == L2WritePolicy::IDLE_GATED) {
          const int64_t last = last_trap_ns.load(std::memory_order_relaxed);
          if (active_traps.load(std::memory_order_relaxed) > 0u ||
              (last > 0 && mono_ns() - last < kIdleQuietNs)) {
            l2_cv.wait_for(lock, std::chrono::milliseconds(50),
                           [&] { return stop.load(std::memory_order_relaxed); });
            continue;
          }
        }
        if (!promo_q.empty()) {
          promo = std::move(promo_q.front());
          promo_q.pop_front();
          promo_queued_bytes -= promo.size;
          has_promo = true;
        } else if (!deferred_miss_q.empty() && !stopping) {
          deferred_key = deferred_miss_q.front();
          deferred_miss_q.pop_front();
        } else if (bg_cursor < bg_queue.size() && (!stopping || l2_wait_prefill)) {
          bg_key = bg_queue[bg_cursor++];
          has_bg = true;
        } else if (stopping) {
          break;
        }
      }
      if (has_promo) {
        (void)write_l2_payload(promo.key, promo.payload.get(), promo.size, dirty, true);
        {
          std::lock_guard lock(l2_mu);
          l2_pending[size_t(promo.key)] = false;
        }
        continue;
      }
      if (deferred_key >= 0 || has_bg) {
        const int key = (deferred_key >= 0) ? deferred_key : static_cast<int>(bg_key.first * 256u + bg_key.second);
        const uint32_t l_idx = static_cast<uint32_t>(key / 256);
        const uint32_t e_idx = static_cast<uint32_t>(key % 256);
        if (l2_offsets[size_t(key)].load(std::memory_order_relaxed) != 0u) {
          if (deferred_key >= 0) {
            std::lock_guard lock(l2_mu);
            deferred_queued[size_t(key)] = false;
          }
          continue;
        }
        const auto& l = layout.layers[l_idx];
        const size_t total = static_cast<size_t>(l.total_exp_bytes);
        if (has_bg && l2_hdr->data_end + ((total + 4095ull) & ~4095ull) > l2_cap_bytes) {
          std::lock_guard lock(l2_mu);
          bg_cursor = bg_queue.size();
          continue;
        }
        bg_buf.resize(total);
        uint8_t* dst = bg_buf.data();
        bool ok = true;
        for (auto [base, size] :
             {std::pair{l.gate_file_off, l.gate_exp_bytes}, std::pair{l.up_file_off, l.up_exp_bytes},
              std::pair{l.down_file_off, l.down_exp_bytes}}) {
          if (!read_all(source.fd, dst, size, base + e_idx * size)) {
            ok = false;
            break;
          }
          dst += size;
        }
        if (ok) {
          (void)write_l2_payload(key, bg_buf.data(), total, dirty, deferred_key >= 0);
        }
        if (deferred_key >= 0) {
          std::lock_guard lock(l2_mu);
          deferred_queued[size_t(key)] = false;
        }
      }
    }
    std::lock_guard lock(l2_mu);
    if (dirty > 0u) {
      (void)flush_l2_header_locked(true);
    } else if (l2_written_bytes > 0u && l2.fd >= 0) {
      (void)fsync(l2.fd);
    }
  }
  bool open_or_create_l2() {
    if (env("MAKO_L2_CACHE") == "0" || env("MAKO_L2_CACHE_DIR") == "off") return false;
    const bool explicit_dir = !env("MAKO_L2_CACHE_DIR").empty();
    if (!layout.is_external_volume && !explicit_dir) return false;
    l2_path = resolve_l2_cache_path(layout.model_fingerprint);
    if (l2_path.empty()) return false;
    l2_dir = fs::path(l2_path).parent_path().string();
    if (!is_local_internal_dir(l2_dir)) return false;

    std::error_code ec;
    const uint64_t avail = fs::space(l2_dir, ec).available;
    if (ec) return false;
    double max_gib = 8.0;
    auto cap_env = env("MAKO_L2_MAX_GIB");
    if (!cap_env.empty()) {
      char* end = nullptr;
      double v = std::strtod(cap_env.c_str(), &end);
      if (end != cap_env.c_str() && *end == '\0' && std::isfinite(v) && v >= 0.001 && v <= 32.0) max_gib = v;
    }
    uint64_t desired_cap = std::min<uint64_t>(uint64_t(max_gib * double(GiB)),
                                              layout.routed_expert_bytes + kL2DataOffset + 4096ull * kL2KeyCount);
    l2_wait_prefill = (env("MAKO_L2_WAIT_PREFILL") == "1");
    l2_write_policy = (env("MAKO_L2_WRITE_POLICY") == "eager") ? L2WritePolicy::EAGER : L2WritePolicy::IDLE_GATED;
    l2_hdr = std::make_unique<L2HeaderV1>();

    auto validate_header = [&](const L2HeaderV1& h, uint64_t file_size, uint64_t& out_mirrored) -> bool {
      if (h.magic != kL2Magic || h.version != kL2Version || h.fingerprint != layout.model_fingerprint ||
          h.source_file_size != layout.file_size || h.n_trunk_layers != layout.n_trunk_layers ||
          h.data_end < kL2DataOffset || h.data_end > file_size || h.header_checksum != h.hash())
        return false;
      uint64_t sum = 0u;
      uint32_t cnt = 0u;
      for (size_t key = 0; key < kL2KeyCount; ++key) {
        if (h.offsets[key] == 0u) continue;
        uint32_t l_idx = static_cast<uint32_t>(key / 256u);
        uint32_t e_idx = static_cast<uint32_t>(key % 256u);
        if (l_idx >= layout.n_trunk_layers || e_idx >= layout.layers[l_idx].n_experts) return false;
        const uint64_t expected_sz = layout.layers[l_idx].total_exp_bytes;
        if (h.offsets[key] < kL2DataOffset || h.sizes[key] != expected_sz ||
            h.offsets[key] > h.data_end || expected_sz > h.data_end - h.offsets[key])
          return false;
        sum += expected_sz;
        ++cnt;
      }
      if (cnt != h.entry_count) return false;
      out_mirrored = sum;
      return true;
    };

    // 1. Try opening an existing persistent L2 cache file.
    int fd = open(l2_path.c_str(), O_RDWR | O_NOFOLLOW | O_CLOEXEC);
    if (fd >= 0) {
      fcntl(fd, F_NOCACHE, 1);
      struct stat st{};
      auto loaded = std::make_unique<L2HeaderV1>();
      uint64_t sum = 0u;
      if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && uint64_t(st.st_size) >= kL2DataOffset &&
          read_all(fd, loaded.get(), sizeof(L2HeaderV1), 0u) &&
          validate_header(*loaded, uint64_t(st.st_size), sum)) {
        l2.fd = fd;
        l2_hdr = std::move(loaded);
        for (size_t key = 0; key < kL2KeyCount; ++key) {
          l2_offsets[key].store(l2_hdr->offsets[key], std::memory_order_relaxed);
          l2_ref_bit[key].store(l2_hdr->offsets[key] != 0u ? 1u : 0u, std::memory_order_relaxed);
        }
        mirrored = sum;
        if (avail >= 20ull * GiB) {
          l2_write_allowed = true;
          l2_cap_bytes = std::min(desired_cap, l2_hdr->data_end + (avail - 20ull * GiB));
        } else {
          l2_write_allowed = false;
          l2_cap_bytes = l2_hdr->data_end;
        }
        return true;
      }
      // Corrupted or mismatched header: reject and unlink cleanly.
      close(fd);
      unlink(l2_path.c_str());
    }

    // 2. Create fresh persistent L2 cache if disk headroom >= 20 GiB.
    if (avail < 20ull * GiB) return false;
    fd = open(l2_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    if (fchmod(fd, 0600) != 0) {
      close(fd);
      unlink(l2_path.c_str());
      return false;
    }
    fcntl(fd, F_NOCACHE, 1);
    *l2_hdr = L2HeaderV1{};
    l2_hdr->fingerprint = layout.model_fingerprint;
    l2_hdr->source_file_size = layout.file_size;
    l2_hdr->n_trunk_layers = layout.n_trunk_layers;
    l2_hdr->data_end = kL2DataOffset;
    l2_hdr->header_checksum = l2_hdr->hash();
    if (!pwrite_all(fd, l2_hdr.get(), sizeof(L2HeaderV1), 0u)) {
      close(fd);
      unlink(l2_path.c_str());
      return false;
    }
    (void)fsync(fd);
    l2.fd = fd;
    l2_write_allowed = true;
    l2_cap_bytes = std::min(desired_cap, kL2DataOffset + (avail - 20ull * GiB));
    return true;
  }
  bool fetch(int key, size_t slot, bool& hit_l2) {
    hit_l2 = false;
    auto& l = layout.layers[key / 256];
    auto& b = buckets[l.bucket_id];
    const uint64_t l2_off =
        (l2.fd >= 0 && key >= 0 && size_t(key) < kL2KeyCount)
            ? l2_offsets[size_t(key)].load(std::memory_order_acquire)
            : 0u;
    if (l2_off != 0u) {
      iovec iov[3] = {
          {static_cast<uint8_t*>(b.buffers[0].contents) + l.gate_exp_bytes * slot,
           static_cast<size_t>(l.gate_exp_bytes)},
          {static_cast<uint8_t*>(b.buffers[1].contents) + l.up_exp_bytes * slot,
           static_cast<size_t>(l.up_exp_bytes)},
          {static_cast<uint8_t*>(b.buffers[2].contents) + l.down_exp_bytes * slot,
           static_cast<size_t>(l.down_exp_bytes)},
      };
      if (preadv_all(l2.fd, iov, 3, l2_off)) {
        l2_ref_bit[size_t(key)].store(1u, std::memory_order_relaxed);
        hit_l2 = true;
        return true;
      }
    }
    size_t i = 0;
    for (auto [base, size] :
         {std::pair{l.gate_file_off, l.gate_exp_bytes}, std::pair{l.up_file_off, l.up_exp_bytes},
          std::pair{l.down_file_off, l.down_exp_bytes}}) {
      auto dst = static_cast<uint8_t*>(b.buffers[i++].contents) + size * slot;
      if (!read_all(source.fd, dst, size, base + (key % 256) * size)) return false;
    }
    return true;
  }
  bool fill(uint32_t layer, const uint32_t* ids, uint32_t n, std::string& err) {
    if (layer >= layout.n_trunk_layers || n > kMaxTrapMissingIds || (!ids && n))
      return fail(err, "Invalid routed expert request");
    auto& l = layout.layers[layer];
    auto& b = buckets[l.bucket_id];
    std::array<bool, kMaxExpertsPerLayer> seen{};
    std::array<std::pair<int, size_t>, kMaxTrapMissingIds> jobs{};
    std::array<uint8_t, kMaxTrapMissingIds> job_hit_l2{};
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
    if (hits + misses > b.slots.size()) {
      for (uint32_t i = 0; i < n; ++i) {
        int sl = map[layer * 256 + ids[i]];
        if (sl >= 0) b.slots[sl].pinned = false;
      }
      return fail(err, "Required experts exceed bucket slot capacity");
    }
    for (size_t i = 0; i < misses; ++i) {
      auto j = b.victim(policy == CachePolicy::TWO_Q);
      if (j >= b.slots.size()) {
        for (auto& s : b.slots) s.pinned = false;
        return fail(err, "No unpinned victim slot available");
      }
      auto& s = b.slots[j];
      if (s.key >= 0) {
        // Exclusive victim promotion: copy evicted L1 expert into L2 asynchronously (zero L3 reads).
        enqueue_slot_promotion(s.key, j, false);
        map[s.key] = -1;
        stats.resident_bytes -= l.total_exp_bytes;
      }
      s = {-1, 0, 1, ++tick, true};
      jobs[i].second = j;
    }
    if (misses) {
      struct TrapScope {
        std::atomic<uint32_t>& active;
        std::atomic<int64_t>& last_ns;
        TrapScope(std::atomic<uint32_t>& a, std::atomic<int64_t>& t) : active(a), last_ns(t) {
          active.fetch_add(1u, std::memory_order_relaxed);
          last_ns.store(mono_ns(), std::memory_order_relaxed);
        }
        ~TrapScope() {
          last_ns.store(mono_ns(), std::memory_order_relaxed);
          active.fetch_sub(1u, std::memory_order_relaxed);
        }
      } trap_scope(active_traps, last_trap_ns);
      auto start = std::chrono::steady_clock::now();
      std::atomic<bool> success{true};
      auto run = [&](size_t i) {
        for (; i < misses; i += 8) {
          bool hit_l2 = false;
          if (!fetch(jobs[i].first, jobs[i].second, hit_l2)) success = false;
          else job_hit_l2[i] = hit_l2 ? 1u : 0u;
        }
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
        if (job_hit_l2[i]) {
          ++stats.l2_nvme_hits;
          stats.l2_nvme_read_bytes += l.total_exp_bytes;
        } else {
          stats.l3_external_read_bytes += l.total_exp_bytes;
          // Exclusive miss promotion: persist newly fetched L3 expert to L2 NVMe asynchronously.
          enqueue_slot_promotion(key, j, true);
        }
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
  if (!device || !a.n_trunk_layers || a.n_trunk_layers > kMaxTrunkExpertLayers || a.layers.size() < a.n_trunk_layers ||
      a.buckets.empty() || a.buckets.size() > kMaxExpertBuckets || budget < minimum_pool(a))
    return fail(err, "Missing Metal device, invalid layout or insufficient expert budget");
  for (uint32_t i = 0; i < a.n_trunk_layers; ++i) {
    const auto& l = a.layers[i];
    if (l.layer_idx != i || l.is_mtp || l.n_experts < 2 || l.n_experts > kMaxExpertsPerLayer ||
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
  p->table = [p->device newBufferWithLength:kMaxTrunkExpertLayers * kMaxExpertsPerLayer * sizeof(int32_t)
                                   options:MTLResourceStorageModeShared];
  if (!p->table) return fail(err, "Metal slot table allocation failed");
  p->map = static_cast<int32_t*>(p->table.contents);
  std::fill_n(p->map, kMaxTrunkExpertLayers * kMaxExpertsPerLayer, -1);
  // Open persistent exclusive L2 NVMe cache (if model is on external volume or override dir is set)
  // before L1 warmup so warmup can also benefit from already-persisted L2 entries.
  (void)p->open_or_create_l2();
  p->buckets.resize(a.buckets.size());
  auto minimum = minimum_pool(a);
  double fraction =
      minimum >= a.routed_expert_bytes
          ? 1.
          : double(std::min(budget, a.routed_expert_bytes) - minimum) / (a.routed_expert_bytes - minimum);
  // Cap synchronous L3 external-storage warmup at init() so cold Dynamic Flash-MoE boot on an
  // external USB SSD never stalls for minutes issuing tens of thousands of random F_NOCACHE preads.
  // L2 internal-NVMe hits always warm with zero cap; remaining L1 slots stay empty ({key = -1})
  // and fault on demand into empty slots first.
  uint64_t ext_warm_limit_bytes = UINT64_MAX;
  if (a.is_external_volume) {
    double mib = 128.0;
    auto wenv = env("MAKO_EXTERNAL_WARM_MIB");
    if (!wenv.empty()) {
      char* end = nullptr;
      double v = std::strtod(wenv.c_str(), &end);
      if (end != wenv.c_str() && *end == '\0' && std::isfinite(v) && v >= 0.0) mib = v;
    }
    ext_warm_limit_bytes = static_cast<uint64_t>(mib * double(1ull << 20));
  }
  std::vector<uint32_t> bucket_counts(a.buckets.size(), 0u);
  uint64_t total_planned_cap = 0;
  for (auto& b : a.buckets) {
    auto idb = b.bucket_id;
    auto min = minimum_slots(a, idb);
    if (!min || idb >= a.buckets.size() || min > b.total_logical_experts) return fail(err, "Invalid bucket");
    uint32_t count = min + uint32_t(fraction * (b.total_logical_experts - min));
    bucket_counts[idb] = count;
    total_planned_cap += count * b.total_exp_bytes;
  }
  uint64_t total_resident_bytes = 0;
  for (auto& b : a.buckets) {
    auto idb = b.bucket_id;
    uint32_t count = bucket_counts[idb];
    if (!p->buckets[idb].allocate(p->device, b, count))
      return fail(err, "Metal expert buffer allocation failed");
    const uint64_t bucket_cap_bytes = count * b.total_exp_bytes;
    p->stats.capacity_bytes += bucket_cap_bytes;
    const uint64_t bucket_ext_limit =
        (ext_warm_limit_bytes == UINT64_MAX)
            ? UINT64_MAX
            : uint64_t(std::ceil(double(ext_warm_limit_bytes) * double(bucket_cap_bytes) /
                                 double(std::max<uint64_t>(1u, total_planned_cap))));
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

    struct WarmJob {
      uint32_t slot = 0;
      Key k{0, 0};
      uint8_t tier = 0;
      uint16_t freq = 0;
      uint64_t last = 0;
    };
    const size_t max_prot = p->buckets[idb].max_protected();
    const size_t target_prot = use_two_q ? std::min(hot_count, max_prot) : 0u;
    std::vector<WarmJob> warm_plan;
    warm_plan.reserve(count);
    size_t prot_assigned = 0;
    uint64_t bucket_ext_planned = 0;
    for (size_t idx = 0; idx < count; ++idx) {
      auto [l, e] = keys[idx];
      const int key = int(l * 256u + e);
      const bool in_l2 =
          (p->l2.fd >= 0 && key >= 0 && size_t(key) < kL2KeyCount &&
           p->l2_offsets[size_t(key)].load(std::memory_order_relaxed) != 0u);
      if (!in_l2) {
        if (bucket_ext_limit != UINT64_MAX && bucket_ext_planned + b.total_exp_bytes > bucket_ext_limit) {
          continue;
        }
        bucket_ext_planned += b.total_exp_bytes;
      }
      WarmJob job;
      job.slot = static_cast<uint32_t>(warm_plan.size());
      job.k = {l, e};
      if (!use_two_q) {
        job.tier = 0;
        job.freq = uint16_t(profile && profile->hits(l, e) ? 4u : 1u);
        job.last = 0;
      } else if (idx < target_prot && prot_assigned < max_prot) {
        job.tier = 1;
        job.freq = uint16_t(2 + (3 * (target_prot - 1 - idx)) / std::max<size_t>(1, target_prot));
        job.last = uint64_t(2 + target_prot - idx);
        ++prot_assigned;
      } else if (idx < hot_count) {
        job.tier = 0;
        job.freq = 1;
        job.last = 1;
      } else {
        job.tier = 0;
        job.freq = 0;
        job.last = 0;
      }
      warm_plan.push_back(job);
    }
    p->buckets[idb].protected_count = prot_assigned;
    p->buckets[idb].prob_hand = warm_plan.size() % count;
    if (use_two_q) p->tick = std::max<uint64_t>(p->tick, prot_assigned + 4);
    // Fill each planned slot exactly once, without charging warmup to inference hit rates.
    auto& slots = p->buckets[idb].slots;
    if (!warm_plan.empty()) {
      std::atomic<bool> ok{true};
      const size_t n_warm = warm_plan.size();
      auto warm = [&](size_t i) {
        for (; i < n_warm && ok; i += 8) {
          const auto& job = warm_plan[i];
          const int key = int(job.k.first * 256u + job.k.second);
          bool hit_l2 = false;
          if (!p->fetch(key, job.slot, hit_l2)) {
            ok = false;
            break;
          }
          p->map[key] = int32_t(job.slot);
          slots[job.slot] = {key, job.tier, job.freq, job.last, false};
        }
      };
      dispatch_apply(std::min<size_t>(8, n_warm), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     ^(size_t i) {
                       warm(i);
                     });
      if (!ok) return fail(err, "Expert warmup read failed");
      total_resident_bytes += n_warm * b.total_exp_bytes;
    }
  }
  p->stats.active = true;
  p->stats.resident_bytes = total_resident_bytes;
  p->stats.ssd_read_bytes = total_resident_bytes;
  if (p->l2.fd >= 0 && p->l2_write_allowed) {
    try {
      auto* raw_p = p.get();
      p->l2_worker = std::thread([raw_p] {
        try {
          raw_p->run_l2_worker();
        } catch (const std::bad_alloc&) {
        }
      });
    } catch (const std::system_error&) {
      p->l2_write_allowed = false;
    }
  }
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
  const uint32_t slots_per_layer = std::min<uint32_t>(batch_size, kMaxExpertObsBatch) * 8u;
  if (!step_obs || !slots_per_layer) {
    impl_->stats.layer_hits += (end_layer - first_layer);
    return;
  }
  uint32_t lookups = 0;
  for (uint32_t l = first_layer; l < end_layer; ++l) {
    uint32_t seen[8] = {};
    const auto& lay = impl_->layout.layers[l];
    auto& b = impl_->buckets[lay.bucket_id];
    const auto* row = step_obs + size_t(l) * (kMaxExpertObsBatch * 8u);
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
  std::scoped_lock lock(impl_->mu, impl_->l2_mu);
  auto s = impl_->stats;
  s.nvme_mirror_bytes = impl_->mirrored;
  s.l2_written_bytes = impl_->l2_written_bytes;
  s.l2_evictions = impl_->l2_evictions;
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
  if (!impl_) return;
  auto& p = *impl_;
  if (p.l2.fd < 0 || !p.l2_write_allowed || !p.l2_worker.joinable()) return;
  if (env("MAKO_L2_PREFILL") == "0") return;
  const bool force_prefill = (env("MAKO_L2_PREFILL") == "1" || !env("MAKO_L2_CACHE_DIR").empty());
  if (!force_prefill && profile.observed_tokens() < 2048u) return;
  std::error_code ec;
  if (fs::space(p.l2_dir, ec).available <= 28ull * GiB || ec) return;

  // Snapshot L1 resident keys so background L2 fill is strictly EXCLUSIVE (non-L1, non-L2).
  std::array<bool, kL2KeyCount> in_l1{};
  {
    std::lock_guard lock(p.mu);
    for (size_t k = 0; k < kL2KeyCount; ++k) in_l1[k] = (p.map[k] >= 0);
  }
  std::vector<Key> warm_tail;
  std::vector<Key> unseen_tail;
  for (const auto& l : p.layout.layers) {
    if (l.is_mtp) continue;
    for (uint32_t e = 0; e < l.n_experts; ++e) {
      size_t key = size_t(l.layer_idx) * 256u + e;
      if (in_l1[key] || p.l2_offsets[key].load(std::memory_order_acquire) != 0u) continue;
      if (profile.model_fingerprint() == p.layout.model_fingerprint && profile.hits(l.layer_idx, e) > 0u) {
        warm_tail.emplace_back(l.layer_idx, e);
      } else {
        unseen_tail.emplace_back(l.layer_idx, e);
      }
    }
  }
  std::stable_sort(warm_tail.begin(), warm_tail.end(), [&](Key x, Key y) {
    return std::pair{profile.hits(x.first, x.second), profile.saliency(x.first, x.second)} >
           std::pair{profile.hits(y.first, y.second), profile.saliency(y.first, y.second)};
  });
  std::vector<Key> ordered;
  ordered.reserve(warm_tail.size() + unseen_tail.size());
  ordered.insert(ordered.end(), warm_tail.begin(), warm_tail.end());
  ordered.insert(ordered.end(), unseen_tail.begin(), unseen_tail.end());
  if (ordered.empty()) return;

  {
    std::lock_guard lock(p.l2_mu);
    if (p.bg_started) return;
    p.bg_started = true;
    p.bg_queue = std::move(ordered);
    p.bg_cursor = 0u;
  }
  p.l2_cv.notify_one();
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

namespace mdock {
namespace {
constexpr uint64_t kExternalQ2MinFree = 12 * GiB;
constexpr uint64_t kInternalQ2MinFree = 24 * GiB;

bool has_q2_space(const fs::path& dir, uint64_t minimum) {
  std::error_code ec;
  const auto space = fs::space(dir, ec);
  return !ec && space.available != uintmax_t(-1) && space.available >= minimum;
}

bool load_cancelled(const std::atomic<bool>* flag) {
  return flag && flag->load(std::memory_order_acquire);
}
}  // namespace

std::string resolve_q2_cache_path(uint64_t fp, const std::string& source_gguf_path) {
  const auto filename = hex_id(fp) + ".q2cache";
  auto dir = env("MAKO_Q2_CACHE_DIR");
  if (dir.empty()) {
    if (!source_gguf_path.empty() && is_external_volume_path(source_gguf_path)) {
      const auto parent = fs::path(source_gguf_path).parent_path() / ".mako_cache";
      const auto candidate = parent / filename;
      struct stat st{};
      // Reading an existing cache needs no additional disk space.
      if ((!stat(candidate.c_str(), &st) && S_ISREG(st.st_mode)) ||
          (!private_dir(parent).empty() && has_q2_space(parent, kExternalQ2MinFree)))
        return candidate.string();
    }
    dir = env("MAKO_L2_CACHE_DIR");
  }
  if (dir == "off") return {};
  if (dir.empty() && !env("HOME").empty()) dir = env("HOME") + "/Library/Caches/Mako/hot_experts";
  dir = private_dir(dir);
  return dir.empty() ? "" : (fs::path(dir) / filename).string();
}

namespace {
struct Q2Header {
  char magic[4] = {'M', 'K', 'Q', '2'};
  uint32_t version = 1;
  uint64_t fingerprint = 0, source_file_size = 0;
  uint32_t n_trunk_layers = 0, hidden_dim = 0, moe_inter_dim = 0;
  uint32_t layer_experts[kMaxTrunkExpertLayers] = {};
  uint32_t reserved = 0;  // Explicit alignment keeps the checksum deterministic.
  double qerr_frob2[kMaxTrunkExpertLayers][kMaxExpertsPerLayer] = {};
  uint64_t header_checksum = 0;

  uint64_t hash() const { return fnv(this, offsetof(Q2Header, header_checksum)); }
};
static_assert(sizeof(Q2Header) == 131376);

struct SoftItem {
  uint32_t layer, eid;
  double score = 0;
  bool hot = false;
};

using Sizes = std::array<uint64_t, 3>;
Sizes source_offsets(const ExpertLayerLayout& l, uint32_t e) {
  return {l.gate_file_off + e * l.gate_exp_bytes, l.up_file_off + e * l.up_exp_bytes,
          l.down_file_off + e * l.down_exp_bytes};
}

struct Q2Store {
  std::unique_ptr<Q2Header> header = std::make_unique<Q2Header>();
  Fd cache;
  TempFile temp;
  int body_fd = -1;
  std::vector<std::vector<uint8_t>> memory;
  uint64_t matrix_bytes = 0;

  uint64_t offset(size_t i) const { return sizeof(Q2Header) + i * 3 * matrix_bytes; }

  bool hit(const std::string& path, size_t count) {
    if (path.empty()) return false;
    cache.fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    struct stat st{};
    auto candidate = std::make_unique<Q2Header>();
    if (cache.fd < 0 || fstat(cache.fd, &st) || !S_ISREG(st.st_mode) ||
        uint64_t(st.st_size) != offset(count) || !read_all(cache.fd, candidate.get(), sizeof(Q2Header), 0) ||
        std::memcmp(candidate.get(), header.get(), offsetof(Q2Header, qerr_frob2)) ||
        candidate->hash() != candidate->header_checksum) return false;
    for (const auto& row : candidate->qerr_frob2)
      for (double qerr : row)
        if (!std::isfinite(qerr) || qerr < 0) return false;
    header = std::move(candidate);
    body_fd = cache.fd;
    return true;
  }

  bool transcode(int source, const ExpertModelLayout& layout, const std::vector<SoftItem>& items,
                 const std::string& path, std::string& err, const SoftMoeProgressFn& on_progress,
                 const std::atomic<bool>* cancel_flag) {
    const auto layers = layout.n_trunk_layers;
    if (on_progress) on_progress("soft_moe_transcode", 0u, layers);
    if (load_cancelled(cancel_flag)) return fail(err, "model load cancelled");
    const auto override_dir = env("MAKO_Q2_CACHE_DIR");
    bool can_persist = !path.empty() && override_dir != "off";
    if (can_persist && override_dir.empty()) {
      // The cache file may not exist yet. Query its directory for the mount type.
      const auto parent = fs::path(path).parent_path();
      const auto minimum = is_external_volume_path(parent.string()) ? kExternalQ2MinFree : kInternalQ2MinFree;
      can_persist = has_q2_space(parent, minimum);
    }
    const bool persist = can_persist && temp.create(path);
    if (!persist) memory.resize(items.size());
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false}, cancelled{false};
    std::atomic<uint32_t> done_experts{0}, last_reported_layer{0};
    std::mutex progress_mutex;
    auto report = [&] {
      const auto done = done_experts.fetch_add(1, std::memory_order_relaxed) + 1;
      const uint32_t completed = uint64_t(done) * layers / items.size();
      if (completed <= last_reported_layer.load(std::memory_order_relaxed)) return;
      std::lock_guard lock(progress_mutex);
      // Workers can reach the lock out of order. Emit each boundary exactly once.
      auto last = last_reported_layer.load(std::memory_order_relaxed);
      while (last < completed && !load_cancelled(cancel_flag)) {
        last_reported_layer.store(++last, std::memory_order_relaxed);
        on_progress("soft_moe_transcode", last, layers);
      }
    };
    auto worker = [&] {
      try {
        std::vector<uint8_t> raw, packed;
        std::array<float, 256> values, decoded;
        while (!failed.load()) {
          if (load_cancelled(cancel_flag)) {
            cancelled = true;
            return;
          }
          const size_t i = next.fetch_add(1);
          if (i >= items.size()) return;
          const auto& item = items[i];
          const auto& l = layout.layers[item.layer];
          const auto offsets = source_offsets(l, item.eid);
          const GgmlType types[] = {l.gu_type, l.up_type, l.down_type};
          const Sizes sizes{l.gate_exp_bytes, l.up_exp_bytes, l.down_exp_bytes};
          auto& output = persist ? packed : memory[i];
          output.resize(matrix_bytes * 3);
          double error = 0;
          for (unsigned k = 0; k < 3; ++k) {
            auto dst = output.data() + k * matrix_bytes;
            // A native Q2 matrix is already the optimal lossless cold copy.
            const bool identity = types[k] == GgmlType::Q2_K;
            if (!identity) raw.resize(sizes[k]);
            if (!read_all(source, identity ? dst : raw.data(), sizes[k], offsets[k])) {
              failed = true;
              return;
            }
            if (identity) continue;
            const auto stride = expert_row_bytes(types[k], 256);
            // Each row consists of independent 256-weight superblocks.
            for (size_t b = 0; b < matrix_bytes / 84; ++b) {
              if (!ggml_dequantize_row_f32(types[k], raw.data() + b * stride, values.data(), 256)) {
                failed = true;
                return;
              }
              for (float v : values) {
                if (!std::isfinite(v)) { failed = true; return; }
              }
              ggml_quantize_row_q2_k(values.data(), dst + b * 84, 256);
              if (!ggml_dequantize_row_f32(GgmlType::Q2_K, dst + b * 84, decoded.data(), 256)) {
                failed = true;
                return;
              }
              for (size_t j = 0; j < values.size(); ++j) {
                const double diff = double(values[j]) - decoded[j];
                error += diff * diff;
              }
            }
          }
          header->qerr_frob2[item.layer][item.eid] = error;
          if (persist && !pwrite_all(temp.fd, output.data(), output.size(), offset(i))) {
            failed = true;
            return;
          }
          if (on_progress) report();
        }
      } catch (const std::exception&) {
        failed = true;
      }
    };
    std::vector<std::thread> threads;
    const unsigned n = std::min<unsigned>(items.size(), std::clamp(std::thread::hardware_concurrency(), 1u, 12u));
    threads.reserve(n);
    try {
      for (unsigned i = 0; i < n; ++i) threads.emplace_back(worker);
    } catch (const std::system_error&) {
      failed = true;
    }
    for (auto& t : threads) t.join();
    if (cancelled || load_cancelled(cancel_flag)) return fail(err, "model load cancelled");
    if (failed) return fail(err, "SoftMoE Q2 transcode failed (source data, I/O or worker error)");
    if (persist) {
      body_fd = temp.fd;
      header->header_checksum = header->hash();
      // A failed publish still leaves a complete private body for this load.
      if (pwrite_all(temp.fd, header.get(), sizeof(Q2Header), 0)) temp.publish(path, true);
    }
    return true;
  }
};

uint64_t soft_random(uint32_t seed, uint32_t layer, uint32_t eid) {
  uint64_t x = (uint64_t(seed) << 32) | (layer << 8) | eid;
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

void select_native(std::vector<SoftItem>& items, const ExpertModelLayout& layout, const Q2Header& header,
                   uint64_t budget, uint64_t cold_bytes, SoftMoePolicy policy,
                   const ExpertProfile* profile, uint32_t seed) {
  if (policy == SoftMoePolicy::UNIFORM_Q2) return;
  uint64_t extra = budget > items.size() * cold_bytes ? budget - items.size() * cold_bytes : 0;
  const auto obs_tokens = profile && profile->model_fingerprint() == layout.model_fingerprint
                              ? profile->observed_tokens() : 0u;
  const double alpha = std::min(1.0, double(obs_tokens) / 2048.0);
  const bool observed = policy == SoftMoePolicy::HYBRID ? obs_tokens > 0 : profile && profile->observed_tokens();
  std::vector<size_t> order(items.size());
  std::iota(order.begin(), order.end(), 0);
  auto higher = [&](size_t a, size_t b) {
    if (items[a].score != items[b].score) return items[a].score > items[b].score;
    return a < b;
  };
  auto upgrade = [&](size_t i) {
    auto& item = items[i];
    const auto delta = layout.layers[item.layer].total_exp_bytes - cold_bytes;
    if (!item.hot && delta <= extra) {
      item.hot = true;
      extra -= delta;
    }
  };
  size_t first = 0;
  for (uint32_t l = 0; l < layout.n_trunk_layers; ++l) {
    const auto& layer = layout.layers[l];
    const double cost = std::max<uint64_t>(1, layer.total_exp_bytes - cold_bytes);
    std::array<double, kMaxExpertsPerLayer> sal{};
    double sum = 0, qerr_sum = 0;
    for (uint32_t e = 0; e < layer.n_experts; ++e) {
      if (policy == SoftMoePolicy::HYBRID) qerr_sum += header.qerr_frob2[l][e];
      const double s = observed ? profile->saliency(l, e) : 0;
      sal[e] = std::isfinite(s) && s > 0 ? s : 0;
      sum += sal[e];
    }
    if (!sum) {
      for (uint32_t e = 0; e < layer.n_experts; ++e) {
        const float s = layer.structural_prior[e];
        sal[e] = std::isfinite(s) && s > 0 ? s : 0;
        sum += sal[e];
      }
    }
    for (uint32_t e = 0; e < layer.n_experts; ++e) {
      const double norm = sum ? sal[e] / sum : 1.0 / layer.n_experts;
      double score = header.qerr_frob2[l][e] / cost;
      if (policy == SoftMoePolicy::RANDOM) score = double(soft_random(seed, l, e));
      if (policy == SoftMoePolicy::REAP_SALIENCY) score = norm / cost;
      if (policy == SoftMoePolicy::HYBRID) {
        const double qerr_norm = qerr_sum > 0 ? header.qerr_frob2[l][e] / qerr_sum : 1.0 / layer.n_experts;
        score = ((1.0 - alpha) * qerr_norm + alpha * (0.85 * norm + 0.15 * qerr_norm)) / cost;
      }
      items[first + e].score = score;
    }
    auto begin = order.begin() + first;
    const auto floor = std::min(8u, layer.n_experts);
    std::partial_sort(begin, begin + floor, begin + layer.n_experts, higher);
    for (unsigned j = 0; j < floor; ++j) upgrade(begin[j]);
    first += layer.n_experts;
  }
  std::sort(order.begin(), order.end(), higher);
  for (size_t i : order) upgrade(i);
}

struct SoftPool {
  id<MTLBuffer> parts[3] = {};
  bool allocate(id<MTLDevice> device, uint32_t count, Sizes sizes) {
    for (unsigned k = 0; k < 3; ++k) {
      const uint64_t length = std::max<uint64_t>(16, count * sizes[k]);
      if (length > device.maxBufferLength) return false;
      parts[k] = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
      if (!parts[k]) return false;
    }
    return true;
  }
};
}  // namespace

struct SoftMoeManager::Impl {
  SoftMoeStats stats;
  id<MTLBuffer> table = nil;
  SoftPool native[kMaxExpertBuckets], cold;
};

SoftMoeManager::SoftMoeManager() = default;
SoftMoeManager::~SoftMoeManager() = default;
void SoftMoeManager::shutdown() { impl_.reset(); }
bool SoftMoeManager::active() const { return impl_ && impl_->stats.active; }
const SoftMoeStats& SoftMoeManager::stats() const {
  static const SoftMoeStats empty;
  return impl_ ? impl_->stats : empty;
}
void* SoftMoeManager::entry_table_buf() const {
  return impl_ ? (__bridge void*)impl_->table : nullptr;
}
void* SoftMoeManager::native_bucket_gate_buf(uint32_t bid) const {
  return impl_ && bid < kMaxExpertBuckets ? (__bridge void*)impl_->native[bid].parts[0] : nullptr;
}
void* SoftMoeManager::native_bucket_up_buf(uint32_t bid) const {
  return impl_ && bid < kMaxExpertBuckets ? (__bridge void*)impl_->native[bid].parts[1] : nullptr;
}
void* SoftMoeManager::native_bucket_down_buf(uint32_t bid) const {
  return impl_ && bid < kMaxExpertBuckets ? (__bridge void*)impl_->native[bid].parts[2] : nullptr;
}
void* SoftMoeManager::cold_q2_gate_buf() const {
  return impl_ ? (__bridge void*)impl_->cold.parts[0] : nullptr;
}
void* SoftMoeManager::cold_q2_up_buf() const {
  return impl_ ? (__bridge void*)impl_->cold.parts[1] : nullptr;
}
void* SoftMoeManager::cold_q2_down_buf() const {
  return impl_ ? (__bridge void*)impl_->cold.parts[2] : nullptr;
}

bool SoftMoeManager::init(void* mtl_device, const std::string& path, const ExpertModelLayout& layout,
                          uint64_t budget, SoftMoePolicy policy, const ExpertProfile* profile,
                          std::string& err, uint32_t seed, const SoftMoeProgressFn& on_progress,
                          const std::atomic<bool>* cancel_flag) try {
  shutdown();
  err.clear();
  if (load_cancelled(cancel_flag)) return fail(err, "model load cancelled");
  const auto h = layout.hidden_dim, inter = layout.moe_inter_dim;
  if (!mtl_device || !h || !inter || h % 256 || inter % 256 ||
      !layout.n_trunk_layers || layout.n_trunk_layers > kMaxTrunkExpertLayers ||
      layout.n_trunk_layers > layout.layers.size() || layout.buckets.size() > kMaxExpertBuckets ||
      policy > SoftMoePolicy::QUANT_ERR)
    return fail(err, "Invalid SoftMoE device, policy or Q2_K geometry");
  Fd source;
  source.fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  struct stat st{};
  if (source.fd < 0 || fstat(source.fd, &st) || !S_ISREG(st.st_mode) ||
      uint64_t(st.st_size) != layout.file_size)
    return fail(err, "Missing or changed SoftMoE source file");

  auto p = std::make_unique<Impl>();
  auto& stats = p->stats;
  stats.policy = soft_moe_policy_name(policy);
  Q2Store store;
  store.header->fingerprint = layout.model_fingerprint;
  store.header->source_file_size = layout.file_size;
  store.header->n_trunk_layers = layout.n_trunk_layers;
  store.header->hidden_dim = h;
  store.header->moe_inter_dim = inter;
  const uint64_t matrix = store.matrix_bytes = expert_row_bytes(GgmlType::Q2_K, h) * inter;
  std::vector<SoftItem> items;
  for (unsigned i = 0; i < layout.n_trunk_layers; ++i) {
    const auto& l = layout.layers[i];
    if (l.is_mtp || l.layer_idx != i || !l.n_experts || l.n_experts > kMaxExpertsPerLayer ||
        l.bucket_id >= layout.buckets.size())
      return fail(err, "Invalid SoftMoE trunk layer");
    const auto& b = layout.buckets[l.bucket_id];
    uint32_t gu, down;
    // The frozen entry ABI has one shared format for gate and up.
    if (l.gu_type != l.up_type || !expert_quant_fmt(l.gu_type, gu) || !expert_quant_fmt(l.down_type, down) ||
        b.bucket_id != l.bucket_id || b.total_exp_bytes != l.total_exp_bytes ||
        gu != l.gu_fmt || down != l.down_fmt || gu != b.gu_fmt || down != b.down_fmt ||
        b.gate_exp_bytes != l.gate_exp_bytes || b.up_exp_bytes != l.up_exp_bytes ||
        b.down_exp_bytes != l.down_exp_bytes)
      return fail(err, "Inconsistent SoftMoE expert bucket");
    auto valid = [&](uint64_t off, uint64_t size, uint64_t stride, uint32_t rows) {
      return off <= layout.file_size && size <= (layout.file_size - off) / l.n_experts &&
             size % rows == 0 && size / rows == stride;
    };
    const auto gate_row = expert_row_bytes(l.gu_type, h);
    if (!valid(l.gate_file_off, l.gate_exp_bytes, gate_row, inter) ||
        !valid(l.up_file_off, l.up_exp_bytes, gate_row, inter) ||
        !valid(l.down_file_off, l.down_exp_bytes, expert_row_bytes(l.down_type, inter), h) ||
        l.gate_exp_bytes > (layout.file_size - l.down_exp_bytes) / 2 ||
        l.total_exp_bytes != 2 * l.gate_exp_bytes + l.down_exp_bytes ||
        l.total_exp_bytes > (layout.file_size - stats.orig_routed_bytes) / l.n_experts)
      return fail(err, "Invalid SoftMoE expert offsets or byte counts");
    stats.orig_routed_bytes += l.total_exp_bytes * l.n_experts;
    store.header->layer_experts[i] = l.n_experts;
    for (unsigned e = 0; e < l.n_experts; ++e) items.push_back({i, e});
  }
  stats.total_experts = items.size();
  const auto cache_path = resolve_q2_cache_path(layout.model_fingerprint, path);
  stats.q2cache_hit = store.hit(cache_path, items.size());
  if (!stats.q2cache_hit) {
    auto start = std::chrono::steady_clock::now();
    if (!store.transcode(source.fd, layout, items, cache_path, err, on_progress, cancel_flag)) return false;
    stats.transcode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }
  if (load_cancelled(cancel_flag)) return fail(err, "model load cancelled");
  if (on_progress) on_progress("soft_moe_bind", 0u, layout.n_trunk_layers);
  if (load_cancelled(cancel_flag)) return fail(err, "model load cancelled");
  select_native(items, layout, *store.header, budget, matrix * 3, policy, profile, seed);
  auto device = (__bridge id<MTLDevice>)mtl_device;
  p->table = [device newBufferWithLength:kL2KeyCount * sizeof(SoftExpertEntry)
                                options:MTLResourceStorageModeShared];
  if (!p->table) return fail(err, "Failed to allocate SoftMoE entry table");
  auto entries = static_cast<SoftExpertEntry*>(p->table.contents);
  std::fill_n(entries, kL2KeyCount, SoftExpertEntry{});
  uint32_t counts[kMaxExpertBuckets] = {};
  constexpr auto q2 = uint8_t(ExpertQuantType::Q2_K);
  double eliminated = 0;
  for (const auto& item : items) {
    const auto& l = layout.layers[item.layer];
    const double error = store.header->qerr_frob2[item.layer][item.eid];
    stats.total_qerr_frob2 += error;
    auto& entry = entries[item.layer * kMaxExpertsPerLayer + item.eid];
    if (item.hot) {
      entry = {counts[l.bucket_id]++, 0, uint8_t(l.gu_fmt), uint8_t(l.down_fmt)};
      ++stats.hot_native_experts;
      stats.hot_native_bytes += l.total_exp_bytes;
      eliminated += error;
    } else {
      entry = {stats.cold_q2_experts++, 1, q2, q2};
      stats.cold_q2_bytes += 3 * matrix;
    }
  }
  if (stats.total_qerr_frob2 > 0) stats.retained_qerr_fraction = eliminated / stats.total_qerr_frob2;
  for (size_t i = 0; i < layout.buckets.size(); ++i) {
    if (load_cancelled(cancel_flag)) return fail(err, "model load cancelled");
    const auto& b = layout.buckets[i];
    if (!p->native[i].allocate(device, counts[i], {b.gate_exp_bytes, b.up_exp_bytes, b.down_exp_bytes}))
      return fail(err, "Failed to allocate native SoftMoE pool");
  }
  if (load_cancelled(cancel_flag)) return fail(err, "model load cancelled");
  if (!p->cold.allocate(device, stats.cold_q2_experts, {matrix, matrix, matrix}))
    return fail(err, "Failed to allocate Q2_K SoftMoE pool");
  for (size_t i = 0; i < items.size(); ++i) {
    if (load_cancelled(cancel_flag)) return fail(err, "model load cancelled");
    const auto& item = items[i];
    const auto& l = layout.layers[item.layer];
    const auto slot = entries[item.layer * kMaxExpertsPerLayer + item.eid].slot;
    const auto offsets = source_offsets(l, item.eid);
    const Sizes sizes{l.gate_exp_bytes, l.up_exp_bytes, l.down_exp_bytes};
    auto& pool = item.hot ? p->native[l.bucket_id] : p->cold;
    for (unsigned k = 0; k < 3; ++k) {
      const auto bytes = item.hot ? sizes[k] : matrix;
      auto dst = static_cast<uint8_t*>(pool.parts[k].contents) + slot * bytes;
      if (!item.hot && store.body_fd < 0) {
        std::memcpy(dst, store.memory[i].data() + k * matrix, matrix);
      } else if (!read_all(item.hot ? source.fd : store.body_fd, dst, bytes,
                           item.hot ? offsets[k] : store.offset(i) + k * matrix)) {
        return fail(err, "Failed to populate SoftMoE pool");
      }
    }
    if (store.body_fd < 0) std::vector<uint8_t>().swap(store.memory[i]);
    if (on_progress && item.eid + 1 == l.n_experts)
      on_progress("soft_moe_bind", item.layer + 1, layout.n_trunk_layers);
  }
  if (load_cancelled(cancel_flag)) return fail(err, "model load cancelled");
  stats.active = true;
  impl_ = std::move(p);
  return true;
} catch (const std::exception& ex) {
  return fail(err, std::string("SoftMoE initialization failed: ") + ex.what());
}
}  // namespace mdock
