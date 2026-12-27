#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "md_gguf.h"

namespace mdock {

enum class EmbedPooling : uint8_t { NONE = 0, MEAN = 1, CLS = 2, LAST = 3 };

struct EmbedResult {
  std::vector<float> embedding;
  int32_t prompt_tokens = 0;
  double elapsed_ms = 0.0;
  std::string error;
  bool ok() const { return error.empty() && !embedding.empty(); }
};

class NativeEmbedEngine {
 public:
  NativeEmbedEngine();
  ~NativeEmbedEngine();
  NativeEmbedEngine(const NativeEmbedEngine&) = delete;
  NativeEmbedEngine& operator=(const NativeEmbedEngine&) = delete;

  static bool is_supported_embed_arch(const std::string& arch);

  bool load(const GgufFile& gguf, std::string* err = nullptr);
  void unload();
  bool is_loaded() const;

  uint32_t embedding_dim() const;
  uint32_t max_context() const;
  std::string arch() const;
  EmbedPooling pooling_type() const;
  uint64_t resident_bytes() const;

  EmbedResult embed(const std::string& text, bool normalize = true) const;
  EmbedResult embed_tokens(const std::vector<int32_t>& tokens, bool normalize = true) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mdock
