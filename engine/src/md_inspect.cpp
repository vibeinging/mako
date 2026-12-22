#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "md_gguf.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: md_inspect <gguf_path | ollama_model_name>\n");
    return 1;
  }
  std::vector<std::string> blobs;
  std::string err;
  if (!mdock::resolve_ollama_model_blobs(argv[1], blobs, err)) {
    std::fprintf(stderr, "Resolve error: %s\n", err.c_str());
    return 1;
  }

  for (size_t bi = 0; bi < blobs.size(); ++bi) {
    mdock::GgufFile g;
    if (!g.open(blobs[bi], err)) {
      std::fprintf(stderr, "Blob[%zu] open error: %s\n", bi, err.c_str());
      continue;
    }
    std::string arch = g.get_string("general.architecture", "unknown");
    std::printf("=== GGUF Blob[%zu]: %s ===\n", bi, blobs[bi].c_str());
    std::printf("Version     : v%u | Size: %.2f GiB | DataOffset: %llu | Tensors: %zu | KVs: %zu\n",
                g.version(), g.file_size() / 1073741824.0,
                static_cast<unsigned long long>(g.data_offset()),
                g.tensors().size(), g.metadata().size());
    std::printf("Arch        : %s | Name: %s\n", arch.c_str(), g.get_string("general.name", "-").c_str());

    // Print key architecture metadata (sorted)
    std::vector<std::string> keys;
    for (const auto& [k, v] : g.metadata()) {
      if (k.rfind(arch + ".", 0) == 0 || k.rfind("general.", 0) == 0 || k == "tokenizer.ggml.model") {
        keys.push_back(k);
      }
    }
    std::sort(keys.begin(), keys.end());
    for (const auto& k : keys) {
      const auto& v = g.metadata().at(k);
      if (v.kind == mdock::GgufValue::STRING) {
        std::printf("  %-44s = %s\n", k.c_str(), v.str.size() > 64 ? (v.str.substr(0, 64) + "...").c_str() : v.str.c_str());
      } else if (v.kind == mdock::GgufValue::UINT) {
        std::printf("  %-44s = %llu\n", k.c_str(), static_cast<unsigned long long>(v.u64));
      } else if (v.kind == mdock::GgufValue::INT) {
        std::printf("  %-44s = %lld\n", k.c_str(), static_cast<long long>(v.i64));
      } else if (v.kind == mdock::GgufValue::FLOAT) {
        std::printf("  %-44s = %.6g\n", k.c_str(), v.f64);
      } else if (v.kind == mdock::GgufValue::BOOL) {
        std::printf("  %-44s = %s\n", k.c_str(), v.b ? "true" : "false");
      } else if (v.kind == mdock::GgufValue::ARRAY_SUMMARY) {
        std::printf("  %-44s = [array len=%llu]\n", k.c_str(), static_cast<unsigned long long>(v.array_len));
      }
    }

    // Breakdown by quant type
    std::map<std::string, std::pair<size_t, uint64_t>> by_type;
    for (const auto& t : g.tensors()) {
      auto& entry = by_type[mdock::ggml_type_name(t.type)];
      entry.first++;
      entry.second += t.n_bytes;
    }
    std::printf("\nTensor Quantization Breakdown:\n");
    for (const auto& [tn, stat] : by_type) {
      std::printf("  %-10s : %5zu tensors | %8.2f MiB\n", tn.c_str(), stat.first, stat.second / 1048576.0);
    }

    // Print sample tensors from layer 0, layer 1, and non-blk tensors
    std::printf("\nSample Layer & Global Tensors:\n");
    int shown = 0;
    for (const auto& t : g.tensors()) {
      if (t.name.rfind("blk.0.", 0) == 0 || t.name.rfind("blk.1.", 0) == 0 || t.name.rfind("blk.3.", 0) == 0 || t.name.rfind("blk.", 0) != 0) {
        std::printf("  %-44s %-7s [", t.name.c_str(), mdock::ggml_type_name(t.type));
        for (uint32_t d = 0; d < t.n_dims; ++d) {
          std::printf("%s%llu", d ? ", " : "", static_cast<unsigned long long>(t.dims[d]));
        }
        std::printf("] (%.2f MiB)\n", t.n_bytes / 1048576.0);
        if (++shown >= 45) break;
      }
    }
    std::printf("\n");
  }
  return 0;
}
