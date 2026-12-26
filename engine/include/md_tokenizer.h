#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "md_gguf.h"

namespace mdock {

struct ToolCallParam {
  std::string name;
  std::string value;
};

struct ToolCallMessage {
  std::string id;
  std::string name;
  std::vector<ToolCallParam> params; // ordered params for Qwen4 XML rendering
  std::string arguments_json;        // compact JSON object string for ChatML/Qwen3/Llama rendering
};

struct ChatTurn {
  std::string role = "";              // "system", "developer", "user", "assistant", "tool"
  std::string content = "";
  std::string reasoning_content = ""; // optional assistant reasoning
  std::string tool_call_id = "";
  std::string tool_name = "";
  std::vector<ToolCallMessage> tool_calls = {};
};

struct ChatFormatOptions {
  std::string arch;                  // e.g. "qwen4exp", "qwen3", "llama"
  std::string reasoning_effort = ""; // "", "high", "xhigh", "low", "off"
  bool enable_thinking = true;       // if false -> effort="off"
  bool add_generation_prompt = true;
  std::vector<std::string> tools_json;
  std::string tool_choice;           // "", "auto", "none", "required", or "function:<name>"
};

struct FormattedChatPrompt {
  std::vector<int32_t> token_ids;
  bool prompt_starts_in_think = false; // true when "<|im_start|>assistant\n<think>" was appended without "</think>"
  uint32_t prefix_checkpoint_pos = 0;  // token count right before the final user or tool turn (ideal checkpoint boundary)
};

class Tokenizer {
 public:
  bool load_from_gguf(const GgufFile& g, std::string& err);

  uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_token_.size()); }
  int32_t bos_id() const { return bos_id_; }
  int32_t eos_id() const { return eos_id_; }
  bool add_bos() const { return add_bos_; }
  bool is_eos(int32_t id) const;
  bool is_special(int32_t id) const;

  // Encode UTF-8 text (optionally parsing special tokens like <|im_start|>)
  std::vector<int32_t> encode(const std::string& text, bool add_bos_token = false, bool parse_special = true) const;

  // Decode a single token or sequence of tokens back to raw UTF-8 bytes
  std::string decode_token(int32_t id, bool skip_special = true) const;
  std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;

  // Format a single user turn in ChatML (Qwen2/3/4) or Llama-3 chat format if special tokens exist
  std::string format_chat_prompt(const std::string& user_msg, const std::string& system_msg = "") const;

  // Format multi-turn chat messages into exact token IDs with anti-injection (parse_special=false on message bodies)
  FormattedChatPrompt encode_chat_messages(const std::vector<ChatTurn>& messages,
                                           const ChatFormatOptions& opts) const;

 private:
  std::string model_type_;
  std::vector<std::string> id_to_token_;
  std::vector<int32_t> token_types_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  std::unordered_map<std::string, uint32_t> bpe_ranks_; // "a\x01b" -> rank
  std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first

  int32_t bos_id_ = -1;
  int32_t eos_id_ = -1;
  std::vector<int32_t> extra_eos_ids_;
  bool add_bos_ = false;
  bool is_gpt2_byte_bpe_ = true;

  // GPT-2 byte <-> UTF-8 encoded unicode tables
  std::string byte_to_u8_[256];
  std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

  void init_gpt2_byte_tables();
  void encode_chunk_bpe(const std::string& chunk, std::vector<int32_t>& out) const;
};

}  // namespace mdock
