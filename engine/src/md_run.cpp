#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "md_llm.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "Usage: %s <ollama-model-or-gguf> [prompt] [--max-tokens N] [--temp T] [--ctx N] [--no-repack] [--raw]\n",
                 argv[0]);
    return 1;
  }

  std::string model = argv[1];
  std::string prompt = "Explain why Apple Silicon Unified Memory benefits LLM inference in 3 bullet points.";
  mdock::LlmLoadOptions load_opts;
  mdock::LlmGenerateParams gen_params;
  bool raw_prompt = false;

  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--max-tokens" && i + 1 < argc) {
      gen_params.max_tokens = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--temp" && i + 1 < argc) {
      gen_params.temperature = std::strtof(argv[++i], nullptr);
    } else if (a == "--ctx" && i + 1 < argc) {
      load_opts.max_seq_len = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--no-repack") {
      load_opts.repack_q4k = false;
    } else if (a == "--raw") {
      raw_prompt = true;
    } else if (a == "--shader" && i + 1 < argc) {
      load_opts.shader_path = argv[++i];
    } else if (a[0] != '-') {
      prompt = a;
    }
  }

  mdock::NativeLlmEngine engine;
  std::string err;
  if (!engine.load(model, load_opts, err)) {
    std::fprintf(stderr, "Load failed: %s\n", err.c_str());
    return 1;
  }

  const auto& cfg = engine.config();
  const auto& st0 = engine.stats();
  std::fprintf(stderr,
               "[ModelDock Native Metal] %s (arch=%s, L=%u, H=%u, I=%u, heads=%u/%u, D=%u, vocab=%u, qk_norm=%s)\n",
               cfg.name.c_str(), cfg.arch.c_str(), cfg.n_layers, cfg.hidden_size, cfg.inter_size,
               cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab_size, cfg.has_qk_norm ? "yes" : "no");
  std::fprintf(stderr,
               "[Load] total=%.1f ms (shader=%.1f ms hit=%s, repack=%.1f ms) | ZeroCopy=%.1f MiB | RepackedQ4_32=%.1f MiB | KV=%.1f MiB\n",
               st0.load_ms, st0.shader_ms, st0.binary_archive_hit ? "yes" : "no", st0.repack_ms,
               st0.zerocopy_bytes / 1048576.0, st0.repacked_bytes / 1048576.0, st0.kv_cache_bytes / 1048576.0);

  std::string full_prompt = raw_prompt ? prompt : engine.tokenizer().format_chat_prompt(prompt);
  auto ids = engine.tokenizer().encode(full_prompt, engine.tokenizer().add_bos(), true);
  if (ids.empty()) {
    std::fprintf(stderr, "Prompt encoded to 0 tokens\n");
    return 1;
  }

  mdock::LlmStats stats;
  bool ok = engine.generate(
      ids, gen_params,
      [](int32_t /*id*/, const std::string& piece) {
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        return true;
      },
      stats, err);
  std::printf("\n");
  if (!ok) {
    std::fprintf(stderr, "Generate failed: %s\n", err.c_str());
    return 2;
  }

  std::fprintf(stderr,
               "[Perf] Prompt=%u tok (kv_reuse=%u, %.1f ms, %.1f tok/s) | Decode=%u tok (%.1f ms, %.1f tok/s) | TTFT=%.1f ms\n",
               stats.prompt_tokens, stats.cached_prefix_tokens, stats.prefill_ms, stats.prefill_tps(),
               stats.generated_tokens, stats.decode_ms, stats.decode_tps(), stats.ttft_ms);
  return 0;
}
