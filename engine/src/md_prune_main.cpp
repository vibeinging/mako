#include "md_expert.h"
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>

namespace {
int usage(int code) {
  std::cerr << "md_prune --model MODEL [--profile PATH] [--anchor-profile PATH] [--anchor-weight W | --no-anchor]\n"
               "         [--metric saliency|hits] [--no-structural-prior] [--out PATH] [--keep-ratio R]\n"
               "         [--target-weight-gib N] [--uniform] [--standalone | --external-ple] [--dry-run]\n";
  return code;
}
int error(const std::string& message) {
  std::cerr << "md_prune: " << message << "\n";
  return 1;
}
}  // namespace
int main(int argc, char** argv) {
  using namespace mdock;
  PruneOptions opts;
  std::string profile_path, err;
  bool dry = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") return usage(0);
    if (arg == "--uniform")
      opts.uniform_width = true;
    else if (arg == "--standalone")
      opts.external_ple = false;
    else if (arg == "--external-ple")
      opts.external_ple = true;
    else if (arg == "--dry-run")
      dry = true;
    else if (arg == "--no-anchor")
      opts.anchor_weight = 0.0;
    else if (arg == "--no-structural-prior")
      opts.use_structural_prior = false;
    else {
      if (++i == argc || !argv[i][0] || std::string_view(argv[i]).starts_with("--")) return usage(2);
      if (arg == "--model")
        opts.source_gguf = argv[i];
      else if (arg == "--profile")
        profile_path = argv[i];
      else if (arg == "--anchor-profile")
        opts.anchor_profile_path = argv[i];
      else if (arg == "--metric") {
        std::string m = argv[i];
        if (m == "hits") opts.use_hit_frequency_only = true;
        else if (m == "saliency") opts.use_hit_frequency_only = false;
        else return usage(2);
      } else if (arg == "--out")
        opts.output_gguf = argv[i];
      else if (arg == "--keep-ratio" || arg == "--target-weight-gib" || arg == "--anchor-weight") {
        char* end = nullptr;
        errno = 0;
        double v = std::strtod(argv[i], &end);
        if (errno || *end || !std::isfinite(v)) return usage(2);
        if (arg == "--anchor-weight") {
          if (v < 0.0 || v > 0.5) return usage(2);
          opts.anchor_weight = v;
        } else if (v <= 0) {
          return usage(2);
        } else if (arg == "--keep-ratio") {
          if (v > 1) return usage(2);
          opts.target_keep_ratio = v;
        } else {
          if (v >= 0x1p34 || v < 0x1p-30) return usage(2);
          opts.target_weight_bytes = uint64_t(v * 0x1p30);
        }
      } else
        return usage(2);
    }
  }
  if (opts.source_gguf.empty()) return usage(2);
  std::vector<std::string> paths;
  if (!resolve_ollama_model_blobs(opts.source_gguf, paths, err)) return error(err);
  opts.source_gguf = paths.front();
  GgufFile g;
  ExpertModelLayout layout;
  if (!g.open(opts.source_gguf, err) || !inspect_qwen4_expert_layout(g, layout, err)) return error(err);
  g.close();
  if (profile_path.empty()) profile_path = resolve_expert_profile_path(layout.model_fingerprint);
  opts.user_profile_path = profile_path;
  ExpertProfile profile;
  if (!profile.load_from_file(profile_path, layout.model_fingerprint))
    return error("Missing, invalid or mismatched expert profile");
  PrunePlan plan;
  if (!solve_reap_prune_plan(layout, profile, opts, plan, err)) return error(err);
  if (!dry) {
    if (opts.output_gguf.empty()) {
      auto dir = resolve_mako_models_dir();
      if (dir.empty()) return error("Cannot create models directory");
      char fp_hex[17];
      std::snprintf(fp_hex, sizeof(fp_hex), "%016llx",
                    static_cast<unsigned long long>(layout.model_fingerprint));
      opts.output_gguf = dir + "/slim-" + fp_hex + "-" + std::to_string(plan.avg_kept_experts) +
                         (plan.external_ple ? "-external" : "") + ".gguf";
    }
    if (!prune_qwen4_gguf(opts, profile, plan, err)) return error(err);
    std::cout << "output=" << opts.output_gguf << "\n";
  }
  std::cout << "avg_kept_experts=" << plan.avg_kept_experts
            << " retained_coverage=" << plan.mean_retained_coverage
            << " gpu_bytes=" << plan.est_output_gpu_weight_bytes
            << " file_bytes=" << plan.est_output_file_bytes << " external_ple=" << plan.external_ple << "\n";
  return 0;
}
