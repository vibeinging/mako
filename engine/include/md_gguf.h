#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mdock {

enum class GgmlType : uint32_t {
  F32     = 0,
  F16     = 1,
  Q4_0    = 2,
  Q4_1    = 3,
  Q5_0    = 6,
  Q5_1    = 7,
  Q8_0    = 8,
  Q8_1    = 9,
  Q2_K    = 10,
  Q3_K    = 11,
  Q4_K    = 12,
  Q5_K    = 13,
  Q6_K    = 14,
  Q8_K    = 15,
  IQ2_XXS = 16,
  IQ2_XS  = 17,
  IQ3_XXS = 18,
  IQ1_S   = 19,
  IQ4_NL  = 20,
  IQ3_S   = 21,
  IQ2_S   = 22,
  IQ4_XS  = 23,
  I8      = 24,
  I16     = 25,
  I32     = 26,
  I64     = 27,
  F64     = 28,
  IQ1_M   = 29,
  BF16    = 30,
  TQ1_0   = 34,
  TQ2_0   = 35,
  MXFP4   = 39,
};

const char* ggml_type_name(GgmlType t);
size_t ggml_type_block_size(GgmlType t);
size_t ggml_type_byte_size(GgmlType t);

// Canonical CPU reference row dequantizer (supports F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1,
// Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS). Returns false for unsupported types or
// invalid element counts (not a multiple of ggml_type_block_size(type)).
bool ggml_dequantize_row_f32(GgmlType type, const void* src, float* dst, uint64_t n_elems);

// Canonical GGML block_q2_K (84 bytes / 256 elements) row quantizer (n_elems must be multiple of 256).
void ggml_quantize_row_q2_k(const float* src, void* dst_q2k, uint64_t n_elems);

// Resolves a potentially sharded GGUF path (*-0000K-of-0000N.gguf) into all ordered sibling
// shard paths 00001..0000N and verifies every sibling file exists. Non-split paths return {path}.
bool resolve_gguf_split_shards(const std::string& primary_path,
                               std::vector<std::string>& out_shards,
                               std::string& err);

struct GgufTensorInfo {
  std::string name;
  uint32_t n_dims = 0;
  uint64_t dims[4] = {1, 1, 1, 1};
  GgmlType type = GgmlType::F32;
  uint64_t rel_offset = 0;   // relative to tensor data section
  uint64_t file_offset = 0;  // absolute byte offset inside file
  uint64_t n_elements = 0;
  uint64_t n_bytes = 0;
};

struct GgufValue {
  enum Kind { UINT, INT, FLOAT, BOOL, STRING, ARRAY_SUMMARY } kind = UINT;
  uint64_t u64 = 0;
  int64_t i64 = 0;
  double f64 = 0.0;
  bool b = false;
  std::string str;
  uint64_t array_len = 0;
  uint32_t array_elem_type = 0;
  uint64_t array_data_offset = 0;
  // Original encoded KV record, including its key and type, for lossless streaming.
  uint64_t record_offset = 0;
  uint64_t record_bytes = 0;
};

class GgufFile {
 public:
  GgufFile() = default;
  ~GgufFile();
  GgufFile(const GgufFile&) = delete;
  GgufFile& operator=(const GgufFile&) = delete;

  bool open(const std::string& path, std::string& err);
  void close();

  const std::string& path() const { return path_; }
  uint32_t version() const { return version_; }
  uint64_t file_size() const { return file_size_; }
  uint64_t data_offset() const { return data_offset_; }
  const uint8_t* mapped_base() const { return base_; }
  size_t mapped_size() const { return static_cast<size_t>(file_size_); }

  const std::unordered_map<std::string, GgufValue>& metadata() const { return kv_; }
  const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
  const GgufTensorInfo* find_tensor(const std::string& name) const;

  std::string get_string(const std::string& key, const std::string& fallback = "") const;
  uint64_t get_u64(const std::string& key, uint64_t fallback = 0) const;
  double get_f64(const std::string& key, double fallback = 0.0) const;
  bool get_bool(const std::string& key, bool fallback = false) const;
  bool get_string_array(const std::string& key, std::vector<std::string>& out) const;
  bool get_i32_array(const std::string& key, std::vector<int32_t>& out) const;
  bool get_u64_array(const std::string& key, std::vector<uint64_t>& out) const;

  // Pointer directly into zero-copy mmap region for a tensor
  const uint8_t* tensor_data(const GgufTensorInfo& t) const {
    return base_ ? (base_ + t.file_offset) : nullptr;
  }

 private:
  std::string path_;
  int fd_ = -1;
  const uint8_t* base_ = nullptr;
  uint64_t file_size_ = 0;
  uint32_t version_ = 0;
  uint64_t alignment_ = 32;
  uint64_t data_offset_ = 0;
  std::unordered_map<std::string, GgufValue> kv_;
  std::vector<GgufTensorInfo> tensors_;
  std::unordered_map<std::string, size_t> tensor_index_;
};

struct LocalModelInfo {
  std::string id;          // e.g. "qwen4:35b-a3b-q4_K_M" or "lmstudio/model.gguf"
  std::string name;        // display name from GGUF general.name or id
  std::string blob_path;   // primary GGUF file path
  std::string arch;        // general.architecture (e.g. "qwen4exp", "qwen3", "llama")
  std::string size_label;  // general.size_label (e.g. "35B-A3B")
  std::string source;      // "ollama", "lmstudio" or "mako"
  uint64_t size_bytes = 0; // stat file size
  bool supported = false;  // true if arch in {"qwen4exp", "llama", "qwen2", "qwen3"}
  bool external_volume = false; // true if backing GGUF resides on an external/non-local volume
  bool vision = false;     // true if a compatible companion mmproj GGUF was discovered
  std::string mmproj_path; // resolved companion mmproj GGUF path (internal use only)
};

struct UbcPrewarmStats {
  uint64_t target_bytes = 0;
  uint64_t resident_bytes = 0;
  uint64_t read_bytes = 0;
  double elapsed_ms = 0.0;
  double read_bps = 0.0;
  bool cancelled = false;
};

using UbcPrewarmProgressFn = std::function<void(uint64_t done_bytes,
                                                uint64_t total_bytes,
                                                uint64_t read_bps)>;

// Returns true when path resides on an external or non-local mounted volume (e.g. /Volumes/...).
bool is_external_volume_path(const std::string& path);

// Pre-populates non-resident XNU Unified Buffer Cache (UBC) pages for file byte ranges using
// aligned 4 MiB sequential pread() across `num_threads` workers (default 4, overridable via
// $MAKO_PREWARM_THREADS; disable via $MAKO_PREWARM_WEIGHTS=0). Already-resident chunks are
// skipped via mincore() with zero disk I/O. Returns false only if cancelled via cancel_flag.
bool prewarm_file_ranges_to_ubc(
    const std::string& path,
    const uint8_t* mapped_base,
    uint64_t file_size,
    const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
    uint32_t num_threads,
    const std::atomic<bool>* cancel_flag,
    const UbcPrewarmProgressFn& on_progress,
    UbcPrewarmStats& out_stats);

// Resolves a GGUF file path or local Ollama model name (e.g. "qwen4:35b-a3b-q4_K_M")
// into its primary GGUF blob path(s) without copying any weights.
bool resolve_ollama_model_blobs(const std::string& model_or_path,
                                std::vector<std::string>& out_paths,
                                std::string& err);

// Scans Mako model directories, $OLLAMA_MODELS, ~/.ollama/models manifests, and ~/.lmstudio/models/*.gguf
// reading only GGUF header metadata (zero tensor copy/read).
std::vector<LocalModelInfo> list_local_gguf_models();

// Fast GGUF architecture peek (<2ms header open)
bool peek_gguf_arch(const std::string& model_or_path,
                    std::string& out_arch,
                    std::string& out_blob_path,
                    std::string& err);

// Returns true when a GGUF file is a multimodal projector (general.type == "mmproj" or clip vision encoder).
bool is_mmproj_gguf(const GgufFile& g);

// Resolves a compatible companion mmproj GGUF path for a model (checking $MAKO_MMPROJ_PATH,
// Ollama projector manifest blobs, and sibling .gguf files in the same directory).
std::string resolve_mmproj_path(const std::string& model_or_path,
                                const std::string& primary_blob_path,
                                uint32_t expected_proj_dim = 0);

}  // namespace mdock
