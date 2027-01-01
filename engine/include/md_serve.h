#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "md_expert.h"
#include "md_flash_kv.h"
#include "md_gguf.h"
#include "md_tokenizer.h"

namespace mdock {

namespace json {

struct Value {
  enum class Type { Null, Bool, Int, Double, String, Array, Object };

  Type type = Type::Null;
  bool b = false;
  int64_t i = 0;
  double d = 0.0;
  std::string s;
  std::vector<Value> arr;
  std::vector<std::pair<std::string, Value>> obj;

  static Value null();
  static Value boolean(bool v);
  static Value integer(int64_t v);
  static Value number(double v);
  static Value string(std::string v);
  static Value array();
  static Value object();

  bool is_null() const { return type == Type::Null; }
  bool is_bool() const { return type == Type::Bool; }
  bool is_int() const { return type == Type::Int; }
  bool is_double() const { return type == Type::Double; }
  bool is_number() const { return type == Type::Int || type == Type::Double; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  bool as_bool(bool fallback = false) const;
  int64_t as_int(int64_t fallback = 0) const;
  double as_double(double fallback = 0.0) const;
  std::string as_string(const std::string& fallback = "") const;

  const Value* get(std::string_view key) const;
  Value* get_mut(std::string_view key);
  void set(std::string key, Value val);
};

// Strict bounds-checked RFC 8259 JSON parser (supports \uXXXX and UTF-16 surrogate pairs -> UTF-8).
bool parse(std::string_view input, Value& out, std::string& err);

// Escapes raw UTF-8 string content for JSON (without surrounding quotes).
std::string escape_string(std::string_view s);

// Escapes and wraps a string in double quotes.
std::string quote_string(std::string_view s);

// Serializes a Value into compact JSON text.
std::string stringify(const Value& v);

}  // namespace json

struct SplitDelta {
  std::string reasoning;
  std::string content;
};

// Streaming state-machine splitter for <think>...</think> blocks across arbitrary chunk boundaries.
class ThinkStreamSplitter {
 public:
  explicit ThinkStreamSplitter(bool prompt_starts_in_think);

  SplitDelta feed(const std::string& piece);
  SplitDelta flush();
  bool in_think() const { return state_ == State::PreThink || state_ == State::InThink; }

 private:
  enum class State { PreThink, InThink, AfterThinkTrim, InContent };

  void process_in_think(const std::string& chunk, SplitDelta& out);
  void process_after_think(const std::string& chunk, SplitDelta& out);

  State state_;
  std::string buf_;
};

// Lightweight zero-allocation online detector for degenerate periodic token repetition loops.
class TokenLoopDetector {
 public:
  void reset();
  bool observe(int32_t token_id, std::string_view piece);
  bool triggered() const { return triggered_; }

 private:
  static constexpr size_t kWindow = 512;
  int32_t ring_[kWindow]{};
  uint8_t is_ws_[kWindow]{};
  size_t count_ = 0;
  bool triggered_ = false;
};

struct ToolDefinition {
  std::string name;
  std::string normalized_json; // {"type":"function","function":{...}}
  std::unordered_map<std::string, std::string> param_types; // param_name -> JSON Schema "type"
};

struct ParsedToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;
};

struct ToolCallStreamDelta {
  std::string content;
  std::vector<ParsedToolCall> tool_calls;
};

// Streaming parser for Qwen4 XML and Qwen3/Hermes JSON <tool_call>...</tool_call> blocks.
class ToolCallStreamParser {
 public:
  explicit ToolCallStreamParser(const std::vector<ToolDefinition>& tools,
                                uint64_t call_seq = 1);

  ToolCallStreamDelta feed(const std::string& piece);
  ToolCallStreamDelta flush();

  size_t emitted_count() const { return emitted_count_; }

 private:
  enum class State { Plain, InToolCall };

  bool parse_tool_call_block(const std::string& inner, ParsedToolCall& out);
  bool parse_qwen4_xml(const std::string& inner, ParsedToolCall& out);
  bool parse_json_call(const std::string& inner, ParsedToolCall& out);
  std::string next_call_id();

  State state_ = State::Plain;
  std::string buf_;
  std::string pending_ws_;
  uint64_t call_seq_ = 1;
  size_t emitted_count_ = 0;
  std::unordered_map<std::string, std::unordered_map<std::string, std::string>> param_types_;
};

// Resolves directory containing the running executable via _NSGetExecutablePath.
std::string resolve_executable_dir();

// Resolves directory containing Metal shaders (checks explicit_dir, bundle Resources/metal,
// build/engine/../../engine/metal, and ./engine/metal for md_qwen4_kernels.metal).
std::string resolve_shader_dir(const std::string& explicit_dir = "");

// Resolves and creates (0700) the Metal binary archive cache directory.
// Defaults to $HOME/Library/Caches/Mako/metal.
std::string resolve_cache_dir(const std::string& explicit_dir = "");

struct LastStats {
  uint32_t prompt_tokens = 0;
  uint32_t cached_prefix_tokens = 0;
  uint32_t generated_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double ttft_ms = 0.0;
  double prefill_tps = 0.0;
  double decode_tps = 0.0;
  double mtp_accept_rate = 0.0;
  double mean_accept_len = 0.0;
  double draft_accept_rate = 0.0;
  uint32_t dflash_drafted = 0;
  uint32_t dflash_accepted = 0;
  uint32_t ngram_drafted = 0;
  uint32_t ngram_accepted = 0;
  uint32_t image_count = 0;
  uint32_t image_tokens = 0;
  double vision_ms = 0.0;
  double external_io_wait_ms = 0.0;
  bool loop_terminated = false;
  bool think_budget_closed = false;
};

struct EngineStatus {
  bool ok = true;
  std::string engine = "mako-native-metal";
  std::string loaded_model;
  std::string arch;
  bool busy = false;
  bool warming = false;
  bool external_volume = false;
  std::string loading_model;
  std::string load_subphase;
  uint32_t load_done_layers = 0;
  uint32_t load_total_layers = 0;
  uint64_t warm_done_bytes = 0;
  uint64_t warm_total_bytes = 0;
  uint64_t warm_bps = 0;
  bool mtp_enabled = false;
  bool dflash_enabled = false;
  std::string spec_mode = "none";
  double mean_accept_len = 0.0;
  double draft_accept_rate = 0.0;
  std::string memory_pressure = "normal";
  uint64_t gpu_bytes = 0;
  uint64_t cpu_mmap_bytes = 0;
  uint64_t state_kv_bytes = 0;
  LastStats last_stats;
  std::string memory_mode = "auto";
  uint64_t memory_budget_bytes = 0;
  std::string soft_moe_policy = "hybrid";
  bool enable_expert_profile = true;
  uint32_t idle_unload_sec = 0;
  std::string kv_mode = "auto";
  std::string kv_quant = "fp16";
  uint32_t kv_refresh_interval = 16;
  bool persist_prefix_disk = true;
  ExpertCacheStats expert_cache;
  SoftMoeStats soft_moe;
  FlashKvStats flash_kv;
  SlimReadiness slim;
  uint64_t model_fingerprint = 0;
  bool vision_capable = false;
  bool vision_loaded = false;
  uint64_t vision_gpu_bytes = 0;
  std::string mmproj_name;
};

struct EmbedRequest {
  std::string model;
  std::vector<std::string> inputs;
  std::string encoding_format = "float";  // "float" or "base64"
  int32_t dimensions = 0;                 // 0 = model native dim
};

struct EmbedResponseItem {
  std::vector<float> embedding;
  int32_t prompt_tokens = 0;
};

struct ChatRequest {
  std::string model;
  std::vector<ChatTurn> messages;
  bool stream = false;
  uint32_t max_tokens = 32768;
  bool has_explicit_max_tokens = false;
  float temperature = 0.0f;
  float top_p = 0.95f;
  uint32_t top_k = 20;
  float repeat_penalty = 1.0f;
  uint32_t seed = 42;
  std::vector<std::string> stop;
  std::string reasoning_effort;
  bool enable_thinking = true;
  bool include_usage = true;
  std::vector<ToolDefinition> tools;
  std::string tool_choice;
  std::vector<std::vector<uint8_t>> images;
  uint32_t max_image_tokens = 1280;
};

struct ChatCompletionStats {
  uint32_t prompt_tokens = 0;
  uint32_t cached_prefix_tokens = 0;
  uint32_t generated_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double ttft_ms = 0.0;
  double prefill_tps = 0.0;
  double decode_tps = 0.0;
  double mtp_accept_rate = 0.0;
  bool dflash_enabled = false;
  std::string spec_mode = "none";
  double mean_accept_len = 0.0;
  double draft_accept_rate = 0.0;
  uint32_t dflash_drafted = 0;
  uint32_t dflash_accepted = 0;
  uint32_t ngram_drafted = 0;
  uint32_t ngram_accepted = 0;
  uint32_t image_count = 0;
  uint32_t image_tokens = 0;
  double vision_ms = 0.0;
  double external_io_wait_ms = 0.0;
  bool loop_terminated = false;
  bool think_budget_closed = false;
  bool hit_max_tokens = false;
  bool cancelled = false;
};

inline uint64_t compute_qwen4_gpu_bytes(uint64_t zerocopy_bytes, uint64_t repacked_bytes,
                                        const ExpertCacheStats& cache, const SoftMoeStats& soft,
                                        uint64_t vision_bytes = 0) {
  const uint64_t soft_bytes = soft.active ? (soft.hot_native_bytes + soft.cold_q2_bytes) : 0ULL;
  return zerocopy_bytes + repacked_bytes + cache.capacity_bytes + soft_bytes + vision_bytes;
}

// Optional injected chat handler for unit testing HTTP/SSE/splitter/cancel without loading real GGUF weights.
using ChatHandler = std::function<bool(
    const ChatRequest& req,
    const std::atomic<bool>& cancel_flag,
    bool& out_prompt_starts_in_think,
    const std::function<bool(const std::string& piece)>& on_piece,
    ChatCompletionStats& out_stats,
    std::string& err)>;

using ModelsHandler = std::function<std::vector<LocalModelInfo>()>;

using EmbedHandler = std::function<bool(
    const EmbedRequest& req,
    std::vector<EmbedResponseItem>& out_items,
    int& out_http_status,
    std::string& err)>;

struct ServeConfig {
  std::string host = "127.0.0.1";
  int port = 17322;
  int parent_pid = 0;
  std::string shader_dir;
  std::string cache_dir;
  uint32_t default_max_seq_len = 0; // 0 = auto hardware-scaled (32768 on >=24GiB, 16384 on 16GiB, 8192 on <16GiB)
  bool default_enable_mtp = true;
  bool unload_on_critical = true;
  bool enable_page_warmer = true;
  std::string preload_model;
  std::string memory_mode = "auto";
  uint64_t memory_budget_bytes = 0;
  std::string soft_moe_policy = "hybrid";
  bool enable_expert_profile = true;
  uint32_t idle_unload_sec = 0;
  std::string kv_mode = "auto";
  std::string kv_quant = "fp16";
  uint32_t kv_refresh_interval = 16;
  bool persist_prefix_disk = true;

  // Test-only hooks (leave empty in production).
  ChatHandler chat_handler;
  ModelsHandler models_handler;
  EmbedHandler embed_handler;
};

class ServeServer {
 public:
  explicit ServeServer(ServeConfig config);
  ~ServeServer();
  ServeServer(const ServeServer&) = delete;
  ServeServer& operator=(const ServeServer&) = delete;

  // Binds the listening socket, installs macOS memory pressure governor & parent watchdog,
  // and starts the HTTP accept loop.
  bool start(std::string& err);

  // Blocks until stop() is invoked (or parent watchdog triggers shutdown).
  void wait();

  // Signals a clean shutdown, cancels active inference, joins worker/warmer threads, and unloads models.
  void stop();

  int bound_port() const;
  std::string bound_host() const;

  bool load_model(const std::string& model, uint32_t max_seq_len, bool enable_mtp, std::string& err);
  void unload_model();
  EngineStatus status() const;

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace mdock
