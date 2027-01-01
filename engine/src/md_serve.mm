#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <pthread/qos.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

// The frozen md_expert.h references ExpertProfile before its definition.
namespace mdock { class ExpertProfile; }

#ifndef MD_SERVE_MOCK_ONLY
#include "md_embed.h"
#include "md_vision.h"
#endif
#include "md_gguf.h"
#include "md_llm.h"
#include "md_qwen4.h"
#include "md_serve.h"
#include "md_tokenizer.h"

namespace mdock {

// ============================================================================
// 1. Dependency-Free JSON Parser & Writer (mdock::json)
// ============================================================================
namespace json {

Value Value::null() {
  return Value{};
}

Value Value::boolean(bool v) {
  Value out;
  out.type = Type::Bool;
  out.b = v;
  return out;
}

Value Value::integer(int64_t v) {
  Value out;
  out.type = Type::Int;
  out.i = v;
  return out;
}

Value Value::number(double v) {
  Value out;
  out.type = Type::Double;
  out.d = std::isfinite(v) ? (v == 0.0 ? 0.0 : v) : 0.0;
  return out;
}

Value Value::string(std::string v) {
  Value out;
  out.type = Type::String;
  out.s = std::move(v);
  return out;
}

Value Value::array() {
  Value out;
  out.type = Type::Array;
  return out;
}

Value Value::object() {
  Value out;
  out.type = Type::Object;
  return out;
}

bool Value::as_bool(bool fallback) const {
  return type == Type::Bool ? b : fallback;
}

int64_t Value::as_int(int64_t fallback) const {
  if (type == Type::Int) return i;
  if (type == Type::Double && std::isfinite(d)) return static_cast<int64_t>(d);
  return fallback;
}

double Value::as_double(double fallback) const {
  if (type == Type::Double) return d;
  if (type == Type::Int) return static_cast<double>(i);
  return fallback;
}

std::string Value::as_string(const std::string& fallback) const {
  return type == Type::String ? s : fallback;
}

const Value* Value::get(std::string_view key) const {
  if (type != Type::Object) return nullptr;
  for (const auto& kv : obj) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

Value* Value::get_mut(std::string_view key) {
  if (type != Type::Object) return nullptr;
  for (auto& kv : obj) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

void Value::set(std::string key, Value val) {
  if (type != Type::Object) {
    type = Type::Object;
    obj.clear();
  }
  for (auto& kv : obj) {
    if (kv.first == key) {
      kv.second = std::move(val);
      return;
    }
  }
  obj.emplace_back(std::move(key), std::move(val));
}

namespace {

constexpr int kMaxJsonDepth = 128;

void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0x10FFFFu) {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

class Parser {
 public:
  explicit Parser(std::string_view src) : src_(src) {}

  bool parse_root(Value& out, std::string& err) {
    skip_ws();
    if (!parse_value(out, 0, err)) return false;
    skip_ws();
    if (pos_ != src_.size()) {
      err = "unexpected trailing characters at byte " + std::to_string(pos_);
      return false;
    }
    return true;
  }

 private:
  void skip_ws() {
    while (pos_ < src_.size()) {
      char c = src_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool parse_value(Value& out, int depth, std::string& err) {
    if (depth > kMaxJsonDepth) {
      err = "JSON nesting depth exceeded";
      return false;
    }
    skip_ws();
    if (pos_ >= src_.size()) {
      err = "unexpected end of JSON input";
      return false;
    }
    char c = src_[pos_];
    if (c == '{') return parse_object(out, depth + 1, err);
    if (c == '[') return parse_array(out, depth + 1, err);
    if (c == '"') {
      std::string s;
      if (!parse_string(s, err)) return false;
      out = Value::string(std::move(s));
      return true;
    }
    if (c == 't') {
      if (src_.substr(pos_, 4) == "true") {
        pos_ += 4;
        out = Value::boolean(true);
        return true;
      }
      err = "invalid token at byte " + std::to_string(pos_);
      return false;
    }
    if (c == 'f') {
      if (src_.substr(pos_, 5) == "false") {
        pos_ += 5;
        out = Value::boolean(false);
        return true;
      }
      err = "invalid token at byte " + std::to_string(pos_);
      return false;
    }
    if (c == 'n') {
      if (src_.substr(pos_, 4) == "null") {
        pos_ += 4;
        out = Value::null();
        return true;
      }
      err = "invalid token at byte " + std::to_string(pos_);
      return false;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      return parse_number(out, err);
    }
    err = "unexpected character at byte " + std::to_string(pos_);
    return false;
  }

  bool parse_hex4(uint32_t& out, std::string& err) {
    if (pos_ + 4 > src_.size()) {
      err = "truncated \\uXXXX escape";
      return false;
    }
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = src_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') {
        v |= static_cast<uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        v |= static_cast<uint32_t>(10 + (c - 'a'));
      } else if (c >= 'A' && c <= 'F') {
        v |= static_cast<uint32_t>(10 + (c - 'A'));
      } else {
        err = "invalid hex digit in \\uXXXX escape";
        return false;
      }
    }
    out = v;
    return true;
  }

  bool parse_string(std::string& out, std::string& err) {
    if (pos_ >= src_.size() || src_[pos_] != '"') {
      err = "expected '\"' at byte " + std::to_string(pos_);
      return false;
    }
    ++pos_;
    out.clear();
    while (pos_ < src_.size()) {
      unsigned char uc = static_cast<unsigned char>(src_[pos_++]);
      if (uc == '"') {
        return true;
      }
      if (uc < 0x20u) {
        err = "unescaped control character in JSON string";
        return false;
      }
      if (uc != '\\') {
        out.push_back(static_cast<char>(uc));
        continue;
      }
      if (pos_ >= src_.size()) {
        err = "unterminated escape sequence";
        return false;
      }
      char esc = src_[pos_++];
      switch (esc) {
        case '"':  out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/':  out.push_back('/'); break;
        case 'b':  out.push_back('\b'); break;
        case 'f':  out.push_back('\f'); break;
        case 'n':  out.push_back('\n'); break;
        case 'r':  out.push_back('\r'); break;
        case 't':  out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          if (!parse_hex4(cp, err)) return false;
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            // High surrogate: must be followed by \uXXXX low surrogate.
            if (pos_ + 2 > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u') {
              err = "unpaired UTF-16 high surrogate";
              return false;
            }
            pos_ += 2;
            uint32_t lo = 0;
            if (!parse_hex4(lo, err)) return false;
            if (lo < 0xDC00u || lo > 0xDFFFu) {
              err = "invalid UTF-16 low surrogate";
              return false;
            }
            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            err = "unexpected lone UTF-16 low surrogate";
            return false;
          }
          append_utf8(out, cp);
          break;
        }
        default:
          err = "invalid escape character in JSON string";
          return false;
      }
    }
    err = "unterminated JSON string";
    return false;
  }

  bool parse_number(Value& out, std::string& err) {
    size_t start = pos_;
    bool is_float = false;
    if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
    if (pos_ >= src_.size()) {
      err = "invalid number";
      return false;
    }
    if (src_[pos_] == '0') {
      ++pos_;
      if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
        err = "leading zero in JSON number";
        return false;
      }
    } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    } else {
      err = "invalid number at byte " + std::to_string(start);
      return false;
    }
    if (pos_ < src_.size() && src_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
        err = "expected digit after decimal point";
        return false;
      }
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    }
    if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
      if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
        err = "expected digit in exponent";
        return false;
      }
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    }
    std::string num_str(src_.substr(start, pos_ - start));
    if (!is_float) {
      errno = 0;
      char* endp = nullptr;
      long long iv = std::strtoll(num_str.c_str(), &endp, 10);
      if (errno == 0 && endp == num_str.c_str() + num_str.size()) {
        out = Value::integer(static_cast<int64_t>(iv));
        return true;
      }
    }
    errno = 0;
    char* endp = nullptr;
    double dv = std::strtod(num_str.c_str(), &endp);
    if (errno == ERANGE || endp != num_str.c_str() + num_str.size() || !std::isfinite(dv)) {
      err = "number out of range";
      return false;
    }
    out = Value::number(dv);
    return true;
  }

  bool parse_array(Value& out, int depth, std::string& err) {
    ++pos_;  // '['
    out = Value::array();
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == ']') {
      ++pos_;
      return true;
    }
    while (true) {
      Value elem;
      if (!parse_value(elem, depth, err)) return false;
      out.arr.push_back(std::move(elem));
      skip_ws();
      if (pos_ >= src_.size()) {
        err = "unterminated JSON array";
        return false;
      }
      if (src_[pos_] == ']') {
        ++pos_;
        return true;
      }
      if (src_[pos_] != ',') {
        err = "expected ',' or ']' in JSON array at byte " + std::to_string(pos_);
        return false;
      }
      ++pos_;
    }
  }

  bool parse_object(Value& out, int depth, std::string& err) {
    ++pos_;  // '{'
    out = Value::object();
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == '}') {
      ++pos_;
      return true;
    }
    while (true) {
      skip_ws();
      std::string key;
      if (!parse_string(key, err)) return false;
      skip_ws();
      if (pos_ >= src_.size() || src_[pos_] != ':') {
        err = "expected ':' after object key at byte " + std::to_string(pos_);
        return false;
      }
      ++pos_;
      Value val;
      if (!parse_value(val, depth, err)) return false;
      out.set(std::move(key), std::move(val));
      skip_ws();
      if (pos_ >= src_.size()) {
        err = "unterminated JSON object";
        return false;
      }
      if (src_[pos_] == '}') {
        ++pos_;
        return true;
      }
      if (src_[pos_] != ',') {
        err = "expected ',' or '}' in JSON object at byte " + std::to_string(pos_);
        return false;
      }
      ++pos_;
    }
  }

  std::string_view src_;
  size_t pos_ = 0;
};

void write_escaped(std::string_view s, std::string& out) {
  static constexpr char kHex[] = "0123456789abcdef";
  out.reserve(out.size() + s.size());
  for (unsigned char c : s) {
    switch (c) {
      case '"':  out.append("\\\""); break;
      case '\\': out.append("\\\\"); break;
      case '\b': out.append("\\b"); break;
      case '\f': out.append("\\f"); break;
      case '\n': out.append("\\n"); break;
      case '\r': out.append("\\r"); break;
      case '\t': out.append("\\t"); break;
      default:
        if (c < 0x20u) {
          out.append("\\u00");
          out.push_back(kHex[(c >> 4) & 0xFu]);
          out.push_back(kHex[c & 0xFu]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
}

void write_value(const Value& v, std::string& out) {
  switch (v.type) {
    case Value::Type::Null:
      out.append("null");
      break;
    case Value::Type::Bool:
      out.append(v.b ? "true" : "false");
      break;
    case Value::Type::Int:
      out.append(std::to_string(v.i));
      break;
    case Value::Type::Double: {
      double d = std::isfinite(v.d) ? (v.d == 0.0 ? 0.0 : v.d) : 0.0;
      char buf[64];
      int n = std::snprintf(buf, sizeof(buf), "%.15g", d);
      if (n > 0) out.append(buf, static_cast<size_t>(n));
      break;
    }
    case Value::Type::String:
      out.push_back('"');
      write_escaped(v.s, out);
      out.push_back('"');
      break;
    case Value::Type::Array:
      out.push_back('[');
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i > 0) out.push_back(',');
        write_value(v.arr[i], out);
      }
      out.push_back(']');
      break;
    case Value::Type::Object:
      out.push_back('{');
      for (size_t i = 0; i < v.obj.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('"');
        write_escaped(v.obj[i].first, out);
        out.append("\":");
        write_value(v.obj[i].second, out);
      }
      out.push_back('}');
      break;
  }
}

}  // namespace

bool parse(std::string_view input, Value& out, std::string& err) {
  Parser p(input);
  return p.parse_root(out, err);
}

std::string escape_string(std::string_view s) {
  std::string out;
  write_escaped(s, out);
  return out;
}

std::string quote_string(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  write_escaped(s, out);
  out.push_back('"');
  return out;
}

std::string stringify(const Value& v) {
  std::string out;
  write_value(v, out);
  return out;
}

}  // namespace json

// ============================================================================
// 2. Streaming <think>...</think> State-Machine Splitter
// ============================================================================
namespace {

constexpr std::string_view kOpenThinkTag = "<think>";
constexpr std::string_view kCloseThinkTag = "</think>";

}  // namespace

ThinkStreamSplitter::ThinkStreamSplitter(bool prompt_starts_in_think)
    : state_(prompt_starts_in_think ? State::InThink : State::PreThink) {}

void ThinkStreamSplitter::process_after_think(const std::string& chunk, SplitDelta& out) {
  size_t i = 0;
  while (i < chunk.size() && (chunk[i] == '\n' || chunk[i] == '\r')) {
    ++i;
  }
  if (i < chunk.size()) {
    state_ = State::InContent;
    out.content.append(chunk, i, std::string::npos);
  }
}

void ThinkStreamSplitter::process_in_think(const std::string& chunk, SplitDelta& out) {
  buf_.append(chunk);
  size_t pos = buf_.find(kCloseThinkTag);
  if (pos != std::string::npos) {
    if (pos > 0) {
      out.reasoning.append(buf_, 0, pos);
    }
    std::string rem = buf_.substr(pos + kCloseThinkTag.size());
    buf_.clear();
    state_ = State::AfterThinkTrim;
    if (!rem.empty()) {
      process_after_think(rem, out);
    }
    return;
  }

  // Buffer any trailing suffix that matches a prefix of "</think>".
  size_t keep = 0;
  const size_t max_len = std::min(buf_.size(), kCloseThinkTag.size() - 1);
  for (size_t len = max_len; len >= 1; --len) {
    if (buf_.compare(buf_.size() - len, len, kCloseThinkTag.data(), len) == 0) {
      keep = len;
      break;
    }
  }
  const size_t emit_len = buf_.size() - keep;
  if (emit_len > 0) {
    out.reasoning.append(buf_, 0, emit_len);
    buf_.erase(0, emit_len);
  }
}

SplitDelta ThinkStreamSplitter::feed(const std::string& piece) {
  SplitDelta out;
  if (piece.empty()) return out;

  switch (state_) {
    case State::PreThink: {
      buf_.append(piece);
      if (buf_.size() < kOpenThinkTag.size()) {
        if (kOpenThinkTag.compare(0, buf_.size(), buf_) == 0) {
          // Still a valid prefix of "<think>"; keep buffering.
          return out;
        }
        state_ = State::InContent;
        out.content.append(buf_);
        buf_.clear();
        return out;
      }
      if (buf_.compare(0, kOpenThinkTag.size(), kOpenThinkTag.data(), kOpenThinkTag.size()) == 0) {
        std::string rem = buf_.substr(kOpenThinkTag.size());
        buf_.clear();
        state_ = State::InThink;
        if (!rem.empty()) {
          process_in_think(rem, out);
        }
      } else {
        state_ = State::InContent;
        out.content.append(buf_);
        buf_.clear();
      }
      return out;
    }

    case State::InThink:
      process_in_think(piece, out);
      return out;

    case State::AfterThinkTrim:
      process_after_think(piece, out);
      return out;

    case State::InContent:
      out.content.append(piece);
      return out;
  }
  return out;
}

SplitDelta ThinkStreamSplitter::flush() {
  SplitDelta out;
  if (!buf_.empty()) {
    if (state_ == State::PreThink) {
      out.content.append(buf_);
      state_ = State::InContent;
    } else if (state_ == State::InThink) {
      out.reasoning.append(buf_);
    }
    buf_.clear();
  }
  return out;
}

// ============================================================================
// 2b. Streaming <tool_call>...</tool_call> Parser (Qwen4 XML + Qwen3/Hermes JSON)
void TokenLoopDetector::reset() {
  count_ = 0;
  triggered_ = false;
}

bool TokenLoopDetector::observe(int32_t token_id, std::string_view piece) {
  if (triggered_) return true;
  const bool ws = !piece.empty() && piece.find_first_not_of(" \t\r\n") == std::string_view::npos;
  ring_[count_ % kWindow] = token_id;
  is_ws_[count_ % kWindow] = ws ? 1u : 0u;
  ++count_;
  if (count_ < 96u || (count_ & 7u) != 0u) return false;

  // 1. Period P = 1 (single-token stutter): 96 non-whitespace or 160 whitespace tokens.
  {
    const size_t max_check = std::min<size_t>(count_, 160u);
    size_t run = 1u;
    while (run < max_check && ring_[(count_ - 1u - run) % kWindow] == token_id) {
      ++run;
    }
    if ((!ws && run >= 96u) || run >= 160u) {
      triggered_ = true;
      return true;
    }
  }

  // 2. Period P in [2..64]: require >= 8 consecutive exact cycles and >= 160 total tokens.
  for (size_t period = 2u; period <= 64u; ++period) {
    const size_t need = std::max<size_t>(160u, 8u * period);
    if (count_ < need || need > kWindow) continue;
    bool all_ws = true;
    for (size_t j = 0; j < period; ++j) {
      if (is_ws_[(count_ - 1u - j) % kWindow] == 0u) {
        all_ws = false;
        break;
      }
    }
    if (all_ws && need < 256u) continue;
    bool match = true;
    for (size_t k = 1u; k <= need - period; ++k) {
      if (ring_[(count_ - k) % kWindow] != ring_[(count_ - k - period) % kWindow]) {
        match = false;
        break;
      }
    }
    if (match) {
      triggered_ = true;
      return true;
    }
  }
  return false;
}

// ============================================================================
namespace {

constexpr std::string_view kOpenToolCallTag = "<tool_call>";
constexpr std::string_view kCloseToolCallTag = "</tool_call>";

std::string trim_tool_ws(std::string_view s) {
  size_t b = 0;
  while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
  size_t e = s.size();
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
    --e;
  }
  return std::string(s.substr(b, e - b));
}

bool is_all_ascii_ws(std::string_view s) {
  for (char c : s) {
    if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
  }
  return true;
}

}  // namespace

ToolCallStreamParser::ToolCallStreamParser(const std::vector<ToolDefinition>& tools,
                                           uint64_t call_seq)
    : call_seq_(call_seq) {
  param_types_.reserve(tools.size());
  for (const auto& td : tools) {
    if (!td.name.empty()) {
      param_types_[td.name] = td.param_types;
    }
  }
}

std::string ToolCallStreamParser::next_call_id() {
  const size_t idx = emitted_count_++;
  return "call_md_" + std::to_string(call_seq_) + "_" + std::to_string(idx);
}

bool ToolCallStreamParser::parse_qwen4_xml(const std::string& inner, ParsedToolCall& out) {
  constexpr std::string_view kFnOpen = "<function=";
  constexpr std::string_view kFnClose = "</function>";
  constexpr std::string_view kParamOpen = "<parameter=";
  constexpr std::string_view kParamClose = "</parameter>";

  const size_t fn_pos = inner.find(kFnOpen);
  if (fn_pos == std::string::npos) return false;
  if (!is_all_ascii_ws(std::string_view(inner).substr(0, fn_pos))) return false;

  const size_t name_start = fn_pos + kFnOpen.size();
  const size_t fn_gt = inner.find('>', name_start);
  if (fn_gt == std::string::npos) return false;

  const std::string fn_name =
      trim_tool_ws(std::string_view(inner).substr(name_start, fn_gt - name_start));
  if (fn_name.empty()) return false;

  const size_t fn_end = inner.rfind(kFnClose);
  if (fn_end == std::string::npos || fn_end < fn_gt + 1) return false;
  if (!is_all_ascii_ws(std::string_view(inner).substr(fn_end + kFnClose.size()))) return false;

  const std::string_view body(inner.data() + fn_gt + 1, fn_end - (fn_gt + 1));
  std::vector<std::pair<std::string, std::string>> kv_encoded;

  size_t pos = 0;
  while (pos < body.size()) {
    const size_t p_open = body.find(kParamOpen, pos);
    if (p_open == std::string::npos) {
      if (!is_all_ascii_ws(body.substr(pos))) return false;
      break;
    }
    if (!is_all_ascii_ws(body.substr(pos, p_open - pos))) return false;

    const size_t key_start = p_open + kParamOpen.size();
    const size_t p_gt = body.find('>', key_start);
    if (p_gt == std::string::npos) return false;

    const std::string param_name = trim_tool_ws(body.substr(key_start, p_gt - key_start));
    if (param_name.empty()) return false;

    const size_t val_start = p_gt + 1;
    const size_t p_close = body.find(kParamClose, val_start);
    if (p_close == std::string::npos) return false;

    std::string val(body.substr(val_start, p_close - val_start));
    // Trim at most one leading \r?\n immediately after <parameter=KEY>
    if (!val.empty() && val.front() == '\r') {
      if (val.size() >= 2 && val[1] == '\n') {
        val.erase(0, 2);
      } else {
        val.erase(0, 1);
      }
    } else if (!val.empty() && val.front() == '\n') {
      val.erase(0, 1);
    }
    // Trim at most one trailing \r?\n immediately before </parameter>
    if (!val.empty() && val.back() == '\n') {
      val.pop_back();
      if (!val.empty() && val.back() == '\r') val.pop_back();
    } else if (!val.empty() && val.back() == '\r') {
      val.pop_back();
    }

    std::string schema_type;
    if (auto tit = param_types_.find(fn_name); tit != param_types_.end()) {
      if (auto pit = tit->second.find(param_name); pit != tit->second.end()) {
        schema_type = pit->second;
      }
    }

    const std::string trimmed_val = trim_tool_ws(val);
    std::string encoded_val;
    if (!schema_type.empty()) {
      if (schema_type == "integer" || schema_type == "number" || schema_type == "boolean" ||
          schema_type == "object" || schema_type == "array" || schema_type == "null") {
        json::Value parsed_v;
        std::string perr;
        bool type_ok = false;
        if (json::parse(trimmed_val, parsed_v, perr)) {
          if (schema_type == "integer") {
            type_ok = parsed_v.is_int();
          } else if (schema_type == "number") {
            type_ok = parsed_v.is_number();
          } else if (schema_type == "boolean") {
            type_ok = parsed_v.is_bool();
          } else if (schema_type == "object") {
            type_ok = parsed_v.is_object();
          } else if (schema_type == "array") {
            type_ok = parsed_v.is_array();
          } else if (schema_type == "null") {
            type_ok = parsed_v.is_null();
          }
        }
        encoded_val = type_ok ? json::stringify(parsed_v) : json::quote_string(val);
      } else {
        encoded_val = json::quote_string(val);
      }
    } else {
      if (trimmed_val == "true" || trimmed_val == "false" || trimmed_val == "null") {
        encoded_val = trimmed_val;
      } else if (!trimmed_val.empty() &&
                 ((trimmed_val.front() == '{' && trimmed_val.back() == '}') ||
                  (trimmed_val.front() == '[' && trimmed_val.back() == ']'))) {
        json::Value parsed_v;
        std::string perr;
        if (json::parse(trimmed_val, parsed_v, perr) &&
            (parsed_v.is_object() || parsed_v.is_array())) {
          encoded_val = json::stringify(parsed_v);
        } else {
          encoded_val = json::quote_string(val);
        }
      } else {
        encoded_val = json::quote_string(val);
      }
    }

    bool updated = false;
    for (auto& kv : kv_encoded) {
      if (kv.first == param_name) {
        kv.second = std::move(encoded_val);
        updated = true;
        break;
      }
    }
    if (!updated) {
      kv_encoded.emplace_back(param_name, std::move(encoded_val));
    }
    pos = p_close + kParamClose.size();
  }

  std::string args_json = "{";
  for (size_t i = 0; i < kv_encoded.size(); ++i) {
    if (i > 0) args_json.push_back(',');
    args_json.append(json::quote_string(kv_encoded[i].first));
    args_json.push_back(':');
    args_json.append(kv_encoded[i].second);
  }
  args_json.push_back('}');

  out.id = next_call_id();
  out.name = fn_name;
  out.arguments_json = std::move(args_json);
  return true;
}

bool ToolCallStreamParser::parse_json_call(const std::string& inner, ParsedToolCall& out) {
  const std::string trimmed = trim_tool_ws(inner);
  if (trimmed.empty() || trimmed.front() != '{') return false;

  json::Value v;
  std::string jerr;
  if (!json::parse(trimmed, v, jerr) || !v.is_object()) return false;

  const auto* nm = v.get("name");
  if (!nm || !nm->is_string() || nm->s.empty()) return false;

  std::string args_json = "{}";
  if (const auto* arg = v.get("arguments")) {
    if (arg->is_object()) {
      args_json = json::stringify(*arg);
    } else if (arg->is_string()) {
      json::Value parsed_arg;
      std::string aerr;
      if (json::parse(arg->s, parsed_arg, aerr) && parsed_arg.is_object()) {
        args_json = json::stringify(parsed_arg);
      } else {
        json::Value wrapped = json::Value::object();
        wrapped.set("raw", json::Value::string(arg->s));
        args_json = json::stringify(wrapped);
      }
    } else if (!arg->is_null()) {
      json::Value wrapped = json::Value::object();
      wrapped.set("value", *arg);
      args_json = json::stringify(wrapped);
    }
  }

  out.id = next_call_id();
  out.name = nm->s;
  out.arguments_json = std::move(args_json);
  return true;
}

bool ToolCallStreamParser::parse_tool_call_block(const std::string& inner, ParsedToolCall& out) {
  const std::string trimmed = trim_tool_ws(inner);
  if (trimmed.empty()) return false;
  if (trimmed.front() == '{') {
    if (parse_json_call(inner, out)) return true;
    return parse_qwen4_xml(inner, out);
  }
  if (parse_qwen4_xml(inner, out)) return true;
  return parse_json_call(inner, out);
}

ToolCallStreamDelta ToolCallStreamParser::feed(const std::string& piece) {
  ToolCallStreamDelta out;
  if (piece.empty()) return out;
  buf_.append(piece);

  auto emit_plain_chunk = [&](std::string_view sv) {
    if (sv.empty()) return;
    if (emitted_count_ > 0 && pending_ws_.size() < 4096 && is_all_ascii_ws(sv)) {
      pending_ws_.append(sv);
      return;
    }
    if (!pending_ws_.empty()) {
      out.content.append(pending_ws_);
      pending_ws_.clear();
    }
    out.content.append(sv);
  };

  while (!buf_.empty()) {
    if (state_ == State::Plain) {
      const size_t open_pos = buf_.find(kOpenToolCallTag);
      if (open_pos != std::string::npos) {
        if (open_pos > 0) {
          std::string_view before(buf_.data(), open_pos);
          if (emitted_count_ > 0 && is_all_ascii_ws(before)) {
            // Pure inter-tool-call whitespace before the next <tool_call>: discard.
            pending_ws_.clear();
          } else {
            emit_plain_chunk(before);
          }
        } else if (emitted_count_ > 0) {
          pending_ws_.clear();
        }
        buf_.erase(0, open_pos + kOpenToolCallTag.size());
        state_ = State::InToolCall;
        continue;
      }

      // Hold at most a strict prefix of "<tool_call>" (<= 10 bytes).
      size_t keep = 0;
      const size_t max_len = std::min(buf_.size(), kOpenToolCallTag.size() - 1);
      for (size_t len = max_len; len >= 1; --len) {
        if (buf_.compare(buf_.size() - len, len, kOpenToolCallTag.data(), len) == 0) {
          keep = len;
          break;
        }
      }
      const size_t emit_len = buf_.size() - keep;
      if (emit_len > 0) {
        emit_plain_chunk(std::string_view(buf_.data(), emit_len));
        buf_.erase(0, emit_len);
      }
      break;
    } else {
      // State::InToolCall
      const size_t close_pos = buf_.find(kCloseToolCallTag);
      if (close_pos == std::string::npos) {
        break;
      }
      std::string inner = buf_.substr(0, close_pos);
      buf_.erase(0, close_pos + kCloseToolCallTag.size());
      state_ = State::Plain;

      ParsedToolCall parsed_tc;
      if (parse_tool_call_block(inner, parsed_tc)) {
        pending_ws_.clear();
        out.tool_calls.push_back(std::move(parsed_tc));
      } else {
        if (!pending_ws_.empty()) {
          out.content.append(pending_ws_);
          pending_ws_.clear();
        }
        out.content.append(kOpenToolCallTag);
        out.content.append(inner);
        out.content.append(kCloseToolCallTag);
      }
    }
  }
  return out;
}

ToolCallStreamDelta ToolCallStreamParser::flush() {
  ToolCallStreamDelta out;
  if (state_ == State::InToolCall) {
    if (!pending_ws_.empty()) {
      out.content.append(pending_ws_);
      pending_ws_.clear();
    }
    out.content.append(kOpenToolCallTag);
    out.content.append(buf_);
    buf_.clear();
    state_ = State::Plain;
    return out;
  }
  if (!buf_.empty()) {
    if (emitted_count_ > 0 && is_all_ascii_ws(buf_)) {
      pending_ws_.clear();
    } else {
      if (!pending_ws_.empty()) {
        out.content.append(pending_ws_);
        pending_ws_.clear();
      }
      out.content.append(buf_);
    }
    buf_.clear();
  } else {
    pending_ws_.clear();
  }
  return out;
}

// ============================================================================
// 3. Bundle-Safe Shader & BinaryArchive Path Resolution
// ============================================================================
namespace {

bool has_qwen4_shader(const std::filesystem::path& dir) {
  std::error_code ec;
  return std::filesystem::is_regular_file(dir / "md_qwen4_kernels.metal", ec);
}

bool mkdir_recursive_0700(const std::filesystem::path& dir) {
  std::error_code ec;
  if (std::filesystem::is_directory(dir, ec)) {
    ::chmod(dir.c_str(), 0700);
    return true;
  }
  std::vector<std::filesystem::path> missing;
  std::filesystem::path cur = dir;
  while (!cur.empty() && cur != cur.root_path()) {
    if (std::filesystem::exists(cur, ec)) break;
    missing.push_back(cur);
    cur = cur.parent_path();
  }
  for (auto it = missing.rbegin(); it != missing.rend(); ++it) {
    if (::mkdir(it->c_str(), 0700) != 0 && errno != EEXIST) {
      return false;
    }
  }
  ::chmod(dir.c_str(), 0700);
  return true;
}

}  // namespace

std::string resolve_executable_dir() {
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  if (size == 0) return ".";
  std::string buf(size, '\0');
  if (_NSGetExecutablePath(buf.data(), &size) != 0) {
    return ".";
  }
  // Trim trailing NULs
  size_t nul = buf.find('\0');
  if (nul != std::string::npos) buf.resize(nul);

  char resolved[PATH_MAX];
  std::filesystem::path exe_path =
      (::realpath(buf.c_str(), resolved) != nullptr) ? std::filesystem::path(resolved)
                                                     : std::filesystem::path(buf);
  return exe_path.parent_path().string();
}

std::string resolve_shader_dir(const std::string& explicit_dir) {
  const std::filesystem::path exe_dir(resolve_executable_dir());

  std::vector<std::filesystem::path> candidates;
  if (!explicit_dir.empty()) {
    candidates.emplace_back(explicit_dir);
  }
  candidates.push_back(exe_dir / ".." / "Resources" / "metal");
  candidates.push_back(exe_dir / ".." / ".." / "engine" / "metal");
  candidates.emplace_back("./engine/metal");

  for (const auto& c : candidates) {
    if (has_qwen4_shader(c)) {
      std::error_code ec;
      auto canon = std::filesystem::weakly_canonical(c, ec);
      return ec ? c.lexically_normal().string() : canon.string();
    }
  }
  return !explicit_dir.empty() ? explicit_dir : std::string("engine/metal");
}

std::string resolve_cache_dir(const std::string& explicit_dir) {
  std::filesystem::path target;
  if (!explicit_dir.empty()) {
    target = explicit_dir;
  } else {
    const char* home = std::getenv("HOME");
    if (home && home[0] != '\0') {
      target = std::filesystem::path(home) / "Library" / "Caches" / "Mako" / "metal";
    } else {
      target = std::filesystem::path("/tmp") / "Mako" / "metal";
    }
  }
  mkdir_recursive_0700(target);
  return target.lexically_normal().string();
}

// ============================================================================
// 4. Streaming Helpers (UTF-8 Boundary Buffer + Stop-Sequence Filter)
// ============================================================================
namespace {

class Utf8StreamBuffer {
 public:
  std::string push(const std::string& piece) {
    if (piece.empty()) return {};
    buf_.append(piece);
    const size_t n = buf_.size();
    size_t hold = 0;

    // Count up to 3 trailing continuation bytes (10xxxxxx).
    size_t cont = 0;
    while (cont < 3 && cont < n &&
           (static_cast<unsigned char>(buf_[n - 1 - cont]) & 0xC0u) == 0x80u) {
      ++cont;
    }
    if (cont < n) {
      unsigned char lead = static_cast<unsigned char>(buf_[n - 1 - cont]);
      size_t expected = 1;
      if ((lead & 0x80u) == 0x00u) {
        expected = 1;
      } else if ((lead & 0xE0u) == 0xC0u) {
        expected = 2;
      } else if ((lead & 0xF0u) == 0xE0u) {
        expected = 3;
      } else if ((lead & 0xF8u) == 0xF0u) {
        expected = 4;
      }
      const size_t avail = cont + 1;
      if (expected > 1 && avail < expected) {
        hold = avail;
      }
    }
    const size_t emit_len = n - hold;
    if (emit_len == 0) return {};
    std::string out(buf_, 0, emit_len);
    buf_.erase(0, emit_len);
    return out;
  }

  std::string flush() {
    std::string out = std::move(buf_);
    buf_.clear();
    return out;
  }

 private:
  std::string buf_;
};

class StopSequenceFilter {
 public:
  explicit StopSequenceFilter(const std::vector<std::string>& stops) {
    for (const auto& s : stops) {
      if (!s.empty()) stops_.push_back(s);
    }
  }

  // Returns true if a stop sequence was matched (stream should terminate).
  bool feed(const std::string& piece, std::string& out_emit) {
    out_emit.clear();
    if (piece.empty()) return false;
    if (stops_.empty()) {
      out_emit = piece;
      return false;
    }
    buf_.append(piece);
    size_t best_pos = std::string::npos;
    for (const auto& st : stops_) {
      size_t p = buf_.find(st);
      if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
        best_pos = p;
      }
    }
    if (best_pos != std::string::npos) {
      out_emit.assign(buf_, 0, best_pos);
      buf_.clear();
      matched_ = true;
      return true;
    }
    // Keep only the longest suffix of buf_ that is a strict prefix of any stop sequence.
    size_t keep = 0;
    for (const auto& st : stops_) {
      const size_t max_len = std::min(buf_.size(), st.size() - 1);
      for (size_t len = max_len; len > keep; --len) {
        if (buf_.compare(buf_.size() - len, len, st.data(), len) == 0) {
          keep = len;
          break;
        }
      }
    }
    const size_t emit_len = buf_.size() - keep;
    if (emit_len > 0) {
      out_emit.assign(buf_, 0, emit_len);
      buf_.erase(0, emit_len);
    }
    return false;
  }

  std::string flush() {
    if (matched_) {
      buf_.clear();
      return {};
    }
    std::string out = std::move(buf_);
    buf_.clear();
    return out;
  }

  bool matched() const { return matched_; }

 private:
  std::vector<std::string> stops_;
  std::string buf_;
  bool matched_ = false;
};

// ============================================================================
// 5. HTTP/1.1 Framing & Socket Helpers
// ============================================================================
constexpr size_t kMaxHttpHeaderBytes = 64 * 1024;
constexpr size_t kMaxHttpBodyBytes = 64 * 1024 * 1024;

struct HttpRequest {
  std::string method;
  std::string path;
  std::string version;
  std::vector<std::pair<std::string, std::string>> headers;  // lowercase keys
  std::string body;

  std::string header(std::string_view lower_key) const {
    for (const auto& kv : headers) {
      if (kv.first == lower_key) return kv.second;
    }
    return {};
  }
};

std::string to_lower_ascii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

std::string trim_ascii(std::string_view s) {
  size_t b = 0;
  while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
  size_t e = s.size();
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
  return std::string(s.substr(b, e - b));
}

bool send_all(int fd, const void* data, size_t len) {
  const char* p = static_cast<const char*>(data);
  size_t rem = len;
  while (rem > 0) {
    ssize_t n = ::send(fd, p, rem, 0);
    if (n > 0) {
      p += n;
      rem -= static_cast<size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

bool send_str(int fd, std::string_view s) {
  return send_all(fd, s.data(), s.size());
}

const char* http_reason(int status) {
  switch (status) {
    case 200: return "OK";
    case 202: return "Accepted";
    case 409: return "Conflict";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default:  return "Error";
  }
}

bool send_json_response(int fd, int status, const std::string& body) {
  std::string resp;
  resp.reserve(160 + body.size());
  resp.append("HTTP/1.1 ");
  resp.append(std::to_string(status));
  resp.push_back(' ');
  resp.append(http_reason(status));
  resp.append("\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: ");
  resp.append(std::to_string(body.size()));
  resp.append("\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n");
  resp.append(body);
  return send_str(fd, resp);
}

bool send_error_response(int fd, int status, const std::string& message,
                         const std::string& type = "invalid_request_error") {
  json::Value err_obj = json::Value::object();
  err_obj.set("message", json::Value::string(message));
  err_obj.set("type", json::Value::string(type));
  json::Value root = json::Value::object();
  root.set("error", std::move(err_obj));
  return send_json_response(fd, status, json::stringify(root));
}

bool recv_more(int fd, std::string& buf, size_t max_add,
               const std::atomic<bool>& stop_flag, int timeout_ms = 30000) {
  char tmp[8192];
  size_t to_read = std::min(sizeof(tmp), max_add);
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (!stop_flag.load(std::memory_order_acquire)) {
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return false;
    int rem_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    struct pollfd pfd {};
    pfd.fd = fd;
    pfd.events = POLLIN;
    int pr = ::poll(&pfd, 1, std::min(rem_ms, 100));
    if (pr == 0) continue;
    if (pr < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    ssize_t n = ::recv(fd, tmp, to_read, 0);
    if (n > 0) {
      buf.append(tmp, static_cast<size_t>(n));
      return true;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
  return false;
}

bool read_chunked_body(int fd, std::string& raw, size_t offset, std::string& out_body,
                       const std::atomic<bool>& stop_flag, int& err_status, std::string& err) {
  out_body.clear();
  size_t pos = offset;
  while (true) {
    // Ensure we have the chunk size line ending in \r\n.
    size_t crlf = std::string::npos;
    while ((crlf = raw.find("\r\n", pos)) == std::string::npos) {
      if (raw.size() - pos > 1024) {
        err_status = 400;
        err = "chunk size line too long";
        return false;
      }
      if (!recv_more(fd, raw, 4096, stop_flag)) {
        err_status = 400;
        err = "unexpected EOF in chunked request";
        return false;
      }
    }
    std::string size_line = raw.substr(pos, crlf - pos);
    pos = crlf + 2;
    size_t semi = size_line.find(';');
    if (semi != std::string::npos) size_line.resize(semi);
    size_line = trim_ascii(size_line);
    if (size_line.empty()) {
      err_status = 400;
      err = "empty chunk size";
      return false;
    }
    char* endp = nullptr;
    errno = 0;
    unsigned long long chunk_size = std::strtoull(size_line.c_str(), &endp, 16);
    if (errno != 0 || endp != size_line.c_str() + size_line.size()) {
      err_status = 400;
      err = "invalid chunk size";
      return false;
    }
    if (chunk_size == 0) {
      // Read trailing headers / final \r\n (tolerant if client closes cleanly after 0\r\n\r\n).
      while (raw.size() - pos < 2) {
        if (!recv_more(fd, raw, 1024, stop_flag, 1000)) break;
      }
      return true;
    }
    if (chunk_size > kMaxHttpBodyBytes || out_body.size() + chunk_size > kMaxHttpBodyBytes) {
      err_status = 413;
      err = "request body exceeds 64 MiB limit";
      return false;
    }
    const size_t need_total = static_cast<size_t>(chunk_size) + 2;  // chunk + \r\n
    while (raw.size() - pos < need_total) {
      const size_t missing = need_total - (raw.size() - pos);
      if (!recv_more(fd, raw, std::max<size_t>(missing, 4096), stop_flag)) {
        err_status = 400;
        err = "unexpected EOF in chunk data";
        return false;
      }
    }
    out_body.append(raw, pos, static_cast<size_t>(chunk_size));
    pos += static_cast<size_t>(chunk_size);
    if (raw.compare(pos, 2, "\r\n") != 0) {
      err_status = 400;
      err = "missing CRLF after chunk payload";
      return false;
    }
    pos += 2;
    // Periodically compact raw buffer so memory stays bounded.
    if (pos > 65536) {
      raw.erase(0, pos);
      pos = 0;
    }
  }
}

bool read_http_request(int fd, HttpRequest& req, const std::atomic<bool>& stop_flag,
                       int& err_status, std::string& err) {
  err_status = 400;
  std::string raw;
  raw.reserve(4096);

  size_t hdr_end = std::string::npos;
  while ((hdr_end = raw.find("\r\n\r\n")) == std::string::npos) {
    if (raw.size() >= kMaxHttpHeaderBytes) {
      err_status = 400;
      err = "HTTP headers exceed 64 KiB limit";
      return false;
    }
    if (!recv_more(fd, raw, kMaxHttpHeaderBytes - raw.size(), stop_flag)) {
      err = "client closed before sending HTTP headers";
      return false;
    }
  }

  const size_t body_offset = hdr_end + 4;
  std::string_view hdr_block(raw.data(), hdr_end);

  size_t line_end = hdr_block.find("\r\n");
  std::string_view req_line =
      (line_end == std::string_view::npos) ? hdr_block : hdr_block.substr(0, line_end);

  size_t sp1 = req_line.find(' ');
  size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : req_line.find(' ', sp1 + 1);
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
    err = "malformed HTTP request line";
    return false;
  }
  req.method = std::string(req_line.substr(0, sp1));
  std::string target(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
  req.version = std::string(req_line.substr(sp2 + 1));

  size_t qpos = target.find('?');
  req.path = (qpos == std::string::npos) ? target : target.substr(0, qpos);

  if (line_end != std::string_view::npos) {
    size_t pos = line_end + 2;
    while (pos < hdr_block.size()) {
      size_t next = hdr_block.find("\r\n", pos);
      std::string_view line = (next == std::string_view::npos)
                                  ? hdr_block.substr(pos)
                                  : hdr_block.substr(pos, next - pos);
      size_t colon = line.find(':');
      if (colon != std::string_view::npos) {
        std::string key = to_lower_ascii(trim_ascii(line.substr(0, colon)));
        std::string val = trim_ascii(line.substr(colon + 1));
        req.headers.emplace_back(std::move(key), std::move(val));
      }
      if (next == std::string_view::npos) break;
      pos = next + 2;
    }
  }

  std::string expect = to_lower_ascii(req.header("expect"));
  if (expect == "100-continue") {
    send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n");
  }

  std::string te = to_lower_ascii(req.header("transfer-encoding"));
  if (te.find("chunked") != std::string::npos) {
    return read_chunked_body(fd, raw, body_offset, req.body, stop_flag, err_status, err);
  }

  std::string cl = req.header("content-length");
  if (!cl.empty()) {
    char* endp = nullptr;
    errno = 0;
    unsigned long long content_len = std::strtoull(cl.c_str(), &endp, 10);
    if (errno != 0 || endp != cl.c_str() + cl.size()) {
      err_status = 400;
      err = "invalid Content-Length header";
      return false;
    }
    if (content_len > kMaxHttpBodyBytes) {
      err_status = 413;
      err = "request body exceeds 64 MiB limit";
      return false;
    }
    const size_t cl_sz = static_cast<size_t>(content_len);
    const size_t have = raw.size() - body_offset;
    req.body.reserve(cl_sz);
    if (have >= cl_sz) {
      req.body.assign(raw, body_offset, cl_sz);
    } else {
      req.body.assign(raw, body_offset, have);
      while (req.body.size() < cl_sz) {
        if (!recv_more(fd, req.body, cl_sz - req.body.size(), stop_flag)) {
          err_status = 400;
          err = "unexpected EOF while reading request body";
          return false;
        }
      }
    }
  }
  return true;
}

[[maybe_unused]] std::string compute_spec_mode(bool dflash_enabled, bool enable_ngram,
                                               bool mtp_enabled) {
  if (dflash_enabled) {
    return enable_ngram ? "dflash2+ngram" : "dflash2";
  }
  if (mtp_enabled) {
    return "mtp";
  }
  return "none";
}

// Publish the phase and both counters together, including the reset to zero
// when Soft-MoE switches from transcoding to binding.
auto load_stage_callback(EngineStatus& st, std::mutex& mu) {
  return [&st, &mu](const char* phase, uint32_t done, uint32_t total) {
    std::lock_guard<std::mutex> lock(mu);
    st.load_subphase = phase ? phase : "";
    st.load_done_layers = done;
    st.load_total_layers = total;
  };
}

json::Value status_to_json(const EngineStatus& st) {
  json::Value ls = json::Value::object();
  ls.set("image_count", json::Value::integer(st.last_stats.image_count));
  ls.set("image_tokens", json::Value::integer(st.last_stats.image_tokens));
  ls.set("vision_ms", json::Value::number(st.last_stats.vision_ms));
  ls.set("prompt_tokens", json::Value::integer(st.last_stats.prompt_tokens));
  ls.set("cached_prefix_tokens", json::Value::integer(st.last_stats.cached_prefix_tokens));
  ls.set("generated_tokens", json::Value::integer(st.last_stats.generated_tokens));
  ls.set("prefill_ms", json::Value::number(st.last_stats.prefill_ms));
  ls.set("decode_ms", json::Value::number(st.last_stats.decode_ms));
  ls.set("ttft_ms", json::Value::number(st.last_stats.ttft_ms));
  ls.set("prefill_tps", json::Value::number(st.last_stats.prefill_tps));
  ls.set("decode_tps", json::Value::number(st.last_stats.decode_tps));
  ls.set("mtp_accept_rate", json::Value::number(st.last_stats.mtp_accept_rate));
  ls.set("mean_accept_len", json::Value::number(st.last_stats.mean_accept_len));
  ls.set("draft_accept_rate", json::Value::number(st.last_stats.draft_accept_rate));
  ls.set("dflash_drafted", json::Value::integer(st.last_stats.dflash_drafted));
  ls.set("dflash_accepted", json::Value::integer(st.last_stats.dflash_accepted));
  ls.set("ngram_drafted", json::Value::integer(st.last_stats.ngram_drafted));
  ls.set("ngram_accepted", json::Value::integer(st.last_stats.ngram_accepted));
  if (st.last_stats.external_io_wait_ms > 0.0) {
    ls.set("external_io_wait_ms", json::Value::number(st.last_stats.external_io_wait_ms));
  }
  if (st.last_stats.loop_terminated) {
    ls.set("loop_terminated", json::Value::boolean(true));
  }
  if (st.last_stats.think_budget_closed) {
    ls.set("think_budget_closed", json::Value::boolean(true));
  }

  json::Value root = json::Value::object();
  root.set("ok", json::Value::boolean(st.ok));
  root.set("engine", json::Value::string(st.engine));
  root.set("loaded_model", json::Value::string(st.loaded_model));
  root.set("arch", json::Value::string(st.arch));
  root.set("busy", json::Value::boolean(st.busy));
  root.set("warming", json::Value::boolean(st.warming));
  root.set("external_volume", json::Value::boolean(st.external_volume));
  root.set("loading_model", json::Value::string(st.loading_model));
  if (!st.load_subphase.empty()) {
    root.set("load_subphase", json::Value::string(st.load_subphase));
  }
  if (st.load_total_layers > 0u) {
    root.set("load_done_layers", json::Value::integer(st.load_done_layers));
    root.set("load_total_layers", json::Value::integer(st.load_total_layers));
  }
  root.set("warm_done_bytes", json::Value::integer(static_cast<int64_t>(st.warm_done_bytes)));
  root.set("warm_total_bytes", json::Value::integer(static_cast<int64_t>(st.warm_total_bytes)));
  root.set("warm_bps", json::Value::integer(static_cast<int64_t>(st.warm_bps)));
  root.set("mtp_enabled", json::Value::boolean(st.mtp_enabled));
  root.set("dflash_enabled", json::Value::boolean(st.dflash_enabled));
  root.set("spec_mode", json::Value::string(st.spec_mode.empty() ? "none" : st.spec_mode));
  root.set("mean_accept_len", json::Value::number(st.mean_accept_len));
  root.set("draft_accept_rate", json::Value::number(st.draft_accept_rate));
  root.set("vision_capable", json::Value::boolean(st.vision_capable));
  root.set("vision_loaded", json::Value::boolean(st.vision_loaded));
  root.set("vision_gpu_bytes", json::Value::integer(st.vision_gpu_bytes));
  root.set("mmproj_name", json::Value::string(std::filesystem::path(st.mmproj_name).filename().string()));
  root.set("memory_pressure", json::Value::string(st.memory_pressure));
  using json::Value;
  root.set("memory_mode", Value::string(st.memory_mode));
  root.set("memory_budget_bytes", Value::integer(st.memory_budget_bytes));
  root.set("enable_expert_profile", Value::boolean(st.enable_expert_profile));
  root.set("idle_unload_sec", Value::integer(st.idle_unload_sec));
  root.set("soft_moe_policy", Value::string(st.soft_moe_policy));
  const auto& sm = st.soft_moe;
  Value soft = Value::object();
  soft.set("active", Value::boolean(sm.active));
  soft.set("policy", Value::string(sm.policy));
  soft.set("total_experts", Value::integer(sm.total_experts));
  soft.set("hot_native_experts", Value::integer(sm.hot_native_experts));
  soft.set("cold_q2_experts", Value::integer(sm.cold_q2_experts));
  soft.set("hot_native_bytes", Value::integer(sm.hot_native_bytes));
  soft.set("cold_q2_bytes", Value::integer(sm.cold_q2_bytes));
  soft.set("orig_routed_bytes", Value::integer(sm.orig_routed_bytes));
  soft.set("q2cache_hit", Value::boolean(sm.q2cache_hit));
  soft.set("transcode_ms", Value::number(sm.transcode_ms));
  soft.set("total_qerr_frob2", Value::number(sm.total_qerr_frob2));
  soft.set("retained_qerr_fraction", Value::number(sm.retained_qerr_fraction));
  root.set("soft_moe", std::move(soft));
  const auto& kv = st.flash_kv;
  json::Value flash = json::Value::object();
  flash.set("active", json::Value::boolean(kv.active));
  flash.set("mode", json::Value::string(kv.mode));
  flash.set("quant", json::Value::string(kv.quant));
  flash.set("encrypted", json::Value::boolean(kv.encrypted));
  flash.set("async_prefetch", json::Value::boolean(kv.async_prefetch));
  flash.set("max_seq_len", json::Value::integer(kv.max_seq_len));
  flash.set("phys_gpu_tokens", json::Value::integer(kv.phys_gpu_tokens));
  flash.set("refresh_interval", json::Value::integer(kv.refresh_interval));
  flash.set("gpu_kv_bytes", json::Value::integer(kv.gpu_kv_bytes));
  flash.set("full_equiv_kv_bytes", json::Value::integer(kv.full_equiv_kv_bytes));
  flash.set("nvme_kv_bytes", json::Value::integer(kv.nvme_kv_bytes));
  flash.set("nvme_write_bytes", json::Value::integer(kv.nvme_write_bytes));
  flash.set("nvme_read_bytes", json::Value::integer(kv.nvme_read_bytes));
  flash.set("refreshes", json::Value::integer(kv.refreshes));
  flash.set("async_prefetch_hits", json::Value::integer(kv.async_prefetch_hits));
  flash.set("io_wait_ms", json::Value::number(kv.io_wait_ms));
  flash.set("disk_prefix_hits", json::Value::integer(kv.disk_prefix_hits));
  flash.set("disk_prefix_saves", json::Value::integer(kv.disk_prefix_saves));
  flash.set("disk_prefix_bytes", json::Value::integer(kv.disk_prefix_bytes));
  root.set("flash_kv", std::move(flash));
  root.set("kv_mode", json::Value::string(st.kv_mode));
  root.set("kv_quant", json::Value::string(st.kv_quant));
  root.set("kv_refresh_interval", json::Value::integer(st.kv_refresh_interval));
  root.set("persist_prefix_disk", json::Value::boolean(st.persist_prefix_disk));

  const auto& cache = st.expert_cache;
  Value experts = Value::object();
  experts.set("active", Value::boolean(cache.active));
  experts.set("capacity_bytes", Value::integer(cache.capacity_bytes));
  experts.set("resident_bytes", Value::integer(cache.resident_bytes));
  experts.set("expert_hit_rate", Value::number(cache.expert_hit_rate()));
  experts.set("layer_hit_rate", Value::number(cache.layer_hit_rate()));
  experts.set("layer_traps", Value::integer(cache.layer_traps));
  experts.set("ssd_read_bytes", Value::integer(cache.ssd_read_bytes));
  experts.set("nvme_mirror_bytes", Value::integer(cache.nvme_mirror_bytes));
  experts.set("l2_nvme_hits", Value::integer(cache.l2_nvme_hits));
  experts.set("l2_nvme_read_bytes", Value::integer(cache.l2_nvme_read_bytes));
  experts.set("l2_written_bytes", Value::integer(cache.l2_written_bytes));
  experts.set("l2_evictions", Value::integer(cache.l2_evictions));
  experts.set("l3_external_read_bytes", Value::integer(cache.l3_external_read_bytes));
  experts.set("io_wait_ms", Value::number(cache.io_wait_ms));
  root.set("expert_cache", std::move(experts));
  const auto& r = st.slim;
  Value slim = Value::object();
  slim.set("ready", Value::boolean(r.ready));
  slim.set("observed_tokens", Value::integer(r.observed_tokens));
  slim.set("min_required_tokens", Value::integer(r.min_required_tokens));
  slim.set("retained_coverage", Value::number(r.retained_coverage));
  slim.set("current_gpu_bytes", Value::integer(r.current_gpu_bytes));
  slim.set("est_slim_gpu_bytes", Value::integer(r.est_slim_gpu_bytes));
  slim.set("est_standalone_file_bytes", Value::integer(r.est_standalone_file_bytes));
  slim.set("est_ext_ple_file_bytes", Value::integer(r.est_ext_ple_file_bytes));
  char fp[17] = {};
  if (st.model_fingerprint) {
    std::snprintf(fp, sizeof(fp), "%016llx", static_cast<unsigned long long>(st.model_fingerprint));
  }
  slim.set("model_fingerprint", Value::string(fp));
  root.set("slim", std::move(slim));
  root.set("gpu_bytes", json::Value::integer(static_cast<int64_t>(st.gpu_bytes)));
  root.set("cpu_mmap_bytes", json::Value::integer(static_cast<int64_t>(st.cpu_mmap_bytes)));
  root.set("state_kv_bytes", json::Value::integer(static_cast<int64_t>(st.state_kv_bytes)));
  root.set("last_stats", std::move(ls));
  return root;
}

json::Value model_info_to_json(const LocalModelInfo& m) {
  json::Value obj = json::Value::object();
  obj.set("id", json::Value::string(m.id));
  obj.set("object", json::Value::string("model"));
  obj.set("owned_by", json::Value::string("mako-native"));
  obj.set("name", json::Value::string(m.name));
  obj.set("arch", json::Value::string(m.arch));
  obj.set("size_label", json::Value::string(m.size_label));
  obj.set("size_bytes", json::Value::integer(static_cast<int64_t>(m.size_bytes)));
  obj.set("source", json::Value::string(m.source));
  obj.set("vision", json::Value::boolean(m.vision));
  obj.set("supported", json::Value::boolean(m.supported));
  obj.set("external_volume", json::Value::boolean(m.external_volume));
  return obj;
}

json::Value build_usage_json(const ChatCompletionStats& st) {
  json::Value details = json::Value::object();
  details.set("cached_tokens", json::Value::integer(st.cached_prefix_tokens));

  json::Value u = json::Value::object();
  u.set("prompt_tokens", json::Value::integer(st.prompt_tokens));
  u.set("completion_tokens", json::Value::integer(st.generated_tokens));
  u.set("total_tokens", json::Value::integer(st.prompt_tokens + st.generated_tokens));
  u.set("prompt_tokens_details", std::move(details));
  return u;
}

json::Value build_native_ext_json(const ChatCompletionStats& st) {
  json::Value x = json::Value::object();
  x.set("decode_tps", json::Value::number(st.decode_tps));
  x.set("prefill_tps", json::Value::number(st.prefill_tps));
  x.set("ttft_ms", json::Value::number(st.ttft_ms));
  x.set("mtp_accept_rate", json::Value::number(st.mtp_accept_rate));
  x.set("cached_prefix_tokens", json::Value::integer(st.cached_prefix_tokens));
  x.set("dflash_enabled", json::Value::boolean(st.dflash_enabled));
  x.set("spec_mode", json::Value::string(st.spec_mode.empty() ? "none" : st.spec_mode));
  x.set("mean_accept_len", json::Value::number(st.mean_accept_len));
  x.set("draft_accept_rate", json::Value::number(st.draft_accept_rate));
  x.set("dflash_drafted", json::Value::integer(st.dflash_drafted));
  x.set("dflash_accepted", json::Value::integer(st.dflash_accepted));
  x.set("ngram_drafted", json::Value::integer(st.ngram_drafted));
  x.set("ngram_accepted", json::Value::integer(st.ngram_accepted));
  if (st.external_io_wait_ms > 0.0) {
    x.set("external_io_wait_ms", json::Value::number(st.external_io_wait_ms));
  }
  if (st.loop_terminated) {
    x.set("loop_terminated", json::Value::boolean(true));
  }
  if (st.think_budget_closed) {
    x.set("think_budget_closed", json::Value::boolean(true));
  }
  return x;
}

std::string build_sse_delta_chunk(const std::string& id, int64_t created, const std::string& model,
                                  const char* delta_key, const std::string& delta_val) {
  std::string out;
  out.reserve(160 + id.size() + model.size() + delta_val.size());
  out.append("data: {\"id\":");
  out.append(json::quote_string(id));
  out.append(",\"object\":\"chat.completion.chunk\",\"created\":");
  out.append(std::to_string(created));
  out.append(",\"model\":");
  out.append(json::quote_string(model));
  out.append(",\"choices\":[{\"index\":0,\"delta\":{\"");
  out.append(delta_key);
  out.append("\":");
  out.append(json::quote_string(delta_val));
  out.append("},\"finish_reason\":null}]}\n\n");
  return out;
}

std::string build_sse_tool_call_chunk(const std::string& id, int64_t created,
                                      const std::string& model, size_t tc_index,
                                      const ParsedToolCall& tc) {
  std::string out;
  out.reserve(256 + id.size() + model.size() + tc.id.size() + tc.name.size() +
              tc.arguments_json.size());
  out.append("data: {\"id\":");
  out.append(json::quote_string(id));
  out.append(",\"object\":\"chat.completion.chunk\",\"created\":");
  out.append(std::to_string(created));
  out.append(",\"model\":");
  out.append(json::quote_string(model));
  out.append(",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":");
  out.append(std::to_string(tc_index));
  out.append(",\"id\":");
  out.append(json::quote_string(tc.id));
  out.append(",\"type\":\"function\",\"function\":{\"name\":");
  out.append(json::quote_string(tc.name));
  out.append(",\"arguments\":");
  out.append(json::quote_string(tc.arguments_json));
  out.append("}}]},\"finish_reason\":null}]}\n\n");
  return out;
}

struct StageLoadMeta {
  uint64_t done_bytes = 0;
  uint64_t total_bytes = 0;
  uint64_t read_bps = 0;
  bool external_volume = false;
  std::string subphase;
  uint32_t done_layers = 0;
  uint32_t total_layers = 0;
};

std::string build_sse_stage_chunk(const std::string& id, int64_t created, const std::string& model,
                                  const char* phase, int64_t elapsed_ms, uint32_t prompt_tokens,
                                  const StageLoadMeta& load_meta = {},
                                  uint32_t done_tokens = 0, uint32_t cached_tokens = 0) {
  std::string out;
  out.reserve(384 + id.size() + model.size());
  out.append("data: {\"id\":");
  out.append(json::quote_string(id));
  out.append(",\"object\":\"chat.completion.chunk\",\"created\":");
  out.append(std::to_string(created));
  out.append(",\"model\":");
  out.append(json::quote_string(model));
  out.append(",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":null}]");
  out.append(",\"x_mako_stage\":{\"phase\":");
  out.append(json::quote_string(phase));
  out.append(",\"elapsed_ms\":");
  out.append(std::to_string(elapsed_ms < 0 ? 0 : elapsed_ms));
  if (prompt_tokens > 0u) {
    out.append(",\"prompt_tokens\":");
    out.append(std::to_string(prompt_tokens));
  }
  if (std::strcmp(phase, "prefill") == 0) {
    if (done_tokens > 0u || cached_tokens > 0u) {
      out.append(",\"done_tokens\":");
      out.append(std::to_string(done_tokens));
    }
    if (cached_tokens > 0u) {
      out.append(",\"cached_tokens\":");
      out.append(std::to_string(cached_tokens));
    }
  }
  if (std::strcmp(phase, "loading") == 0) {
    if (!load_meta.subphase.empty()) {
      out.append(",\"subphase\":");
      out.append(json::quote_string(load_meta.subphase));
    }
    if (load_meta.total_layers > 0u) {
      out.append(",\"done_layers\":");
      out.append(std::to_string(load_meta.done_layers));
      out.append(",\"total_layers\":");
      out.append(std::to_string(load_meta.total_layers));
    }
    if (load_meta.total_bytes > 0u || load_meta.external_volume) {
      out.append(",\"done_bytes\":");
      out.append(std::to_string(load_meta.done_bytes));
      out.append(",\"total_bytes\":");
      out.append(std::to_string(load_meta.total_bytes));
      out.append(",\"read_bps\":");
      out.append(std::to_string(load_meta.read_bps));
      out.append(",\"external_volume\":");
      out.append(load_meta.external_volume ? "true" : "false");
    }
  }
  out.append("}}\n\n");
  return out;
}

std::string build_sse_error_chunk(const std::string& message) {
  return "data: {\"error\":{\"message\":" + json::quote_string(message) +
         ",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n";
}

bool has_headroom_for_full_ple_warm(uint64_t total_model_bytes) {
  uint64_t memsize = 0;
  size_t msz = sizeof(memsize);
  if (::sysctlbyname("hw.memsize", &memsize, &msz, nullptr, 0) != 0 || memsize < (48ULL << 30)) {
    return false;
  }
  struct xsw_usage xsw {};
  size_t xsz = sizeof(xsw);
  if (::sysctlbyname("vm.swapusage", &xsw, &xsz, nullptr, 0) == 0 &&
      xsw.xsu_used >= (2ULL << 30)) {
    return false;
  }
  vm_statistics64_data_t vm_stat {};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (::host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm_stat), &count) != KERN_SUCCESS) {
    return false;
  }
  const uint64_t page_sz = static_cast<uint64_t>(getpagesize());
  const uint64_t non_file_bytes =
      (static_cast<uint64_t>(vm_stat.wire_count) +
       static_cast<uint64_t>(vm_stat.compressor_page_count) +
       static_cast<uint64_t>(vm_stat.internal_page_count)) *
      page_sz;
  const uint64_t avail_for_files = (memsize > non_file_bytes) ? (memsize - non_file_bytes) : 0ULL;
  return avail_for_files >= total_model_bytes + (4ULL << 30);
}

std::string build_sse_final_chunk(const std::string& id, int64_t created, const std::string& model,
                                  const std::string& finish_reason,
                                  const ChatCompletionStats& st, bool include_usage) {
  json::Value choice = json::Value::object();
  choice.set("index", json::Value::integer(0));
  choice.set("delta", json::Value::object());
  choice.set("finish_reason", json::Value::string(finish_reason));

  json::Value choices = json::Value::array();
  choices.arr.push_back(std::move(choice));

  json::Value root = json::Value::object();
  root.set("id", json::Value::string(id));
  root.set("object", json::Value::string("chat.completion.chunk"));
  root.set("created", json::Value::integer(created));
  root.set("model", json::Value::string(model));
  root.set("choices", std::move(choices));
  if (include_usage) {
    root.set("usage", build_usage_json(st));
  }
  root.set("x_mako_native", build_native_ext_json(st));
  return "data: " + json::stringify(root) + "\n\n";
}

constexpr char kMediaError[] =
    "image/audio content blocks are not supported by text-only models without an active vision projector";

bool image_mime(std::string_view mime) {
  if (mime.size() <= 6 || to_lower_ascii(mime.substr(0, 6)) != "image/") return false;
  return mime.substr(6).find_first_not_of(
      "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!#$&^_.+-") == std::string_view::npos;
}

bool decode_data_url_strict(std::string_view input, std::vector<uint8_t>& bytes,
                            std::string& err, bool raw = false) {
  err = "invalid image data URL or base64";
  if (raw && input.find(':') != input.npos) return false;
#ifndef MD_SERVE_MOCK_ONLY
  err.clear();
  return VisionProjector::decode_image_data_url(input, bytes, err, raw);
#else
  if (!raw) {
    const auto comma = input.find(',');
    const auto semi = input.find(';');
    if (comma == input.npos || semi == input.npos || semi < 5 || comma < semi + 7 ||
        to_lower_ascii(input.substr(0, 5)) != "data:" ||
        !image_mime(input.substr(5, semi - 5)) ||
        to_lower_ascii(input.substr(comma - 7, 7)) != ";base64") return false;
    for (size_t pos = semi; pos < comma - 7;) {
      const size_t next = input.find(';', pos + 1);
      const auto param = input.substr(pos + 1, next - pos - 1);
      const auto eq = param.find('=');
      if (!eq || eq == param.npos || eq + 1 == param.size() ||
          std::any_of(param.begin(), param.end(), [](unsigned char c) { return c < 33 || c > 126; }))
        return false;
      pos = next;
    }
    input.remove_prefix(comma + 1);
  }
  // Mirror the projector validator without linking Metal or ImageIO into the mock.
  constexpr size_t limit = 32u << 20;
  bytes.clear();
  bytes.reserve(std::min(limit, input.size() / 4 * 3));
  uint32_t acc = 0;
  unsigned bits = 0, padding = 0;
  for (unsigned char c : input) {
    if (c == ' ' || (c >= '\t' && c <= '\r')) continue;
    if (c == '=') {
      if (++padding > 2) return false;
      continue;
    }
    if (padding) return false;
    unsigned value;
    if (c >= 'A' && c <= 'Z') value = c - 'A';
    else if (c >= 'a' && c <= 'z') value = c - 'a' + 26;
    else if (c >= '0' && c <= '9') value = c - '0' + 52;
    else if (c == '+' || c == '/') value = c == '+' ? 62 : 63;
    else return false;
    acc = (acc << 6) | value;
    bits += 6;
    if (bits >= 8) {
      if (bytes.size() == limit) return false;
      bits -= 8;
      bytes.push_back(static_cast<uint8_t>(acc >> bits));
    }
  }
  if (bytes.empty() || bits != 2 * padding || (acc & ((1u << bits) - 1))) return false;
  err.clear();
  return true;
#endif
}

bool parse_image_part(const json::Value& part, const std::string& type,
                      std::vector<uint8_t>& bytes, std::string& err) {
  err = kMediaError;
  if (type == "image") {
    const auto* source = part.get("source");
    if (source) {
      const auto* kind = source->get("type");
      if (!kind || !kind->is_string() || kind->s != "base64" || !source->get("media_type")) return false;
    } else {
      source = &part;
    }
    if (const auto* mime = source->get("media_type"); mime && (!mime->is_string() || !image_mime(mime->s))) {
      err = "expected image MIME type";
      return false;
    }
    const auto* data = source->get("data");
    return data && data->is_string() && decode_data_url_strict(data->s, bytes, err, true);
  }
  const auto* url = part.get("image_url");
  if (!url && type == "input_image") url = part.get("input_image");
  if (url && url->is_object()) url = url->get("url");
  return url && url->is_string() && decode_data_url_strict(url->s, bytes, err);
}

bool parse_chat_request(const json::Value& body, ChatRequest& req, std::string& err) {
  if (!body.is_object()) {
    err = "request body must be a JSON object";
    return false;
  }
  const json::Value* model_v = body.get("model");
  if (!model_v || !model_v->is_string() || model_v->s.empty()) {
    err = "missing required string field: model";
    return false;
  }
  req.model = model_v->s;
  req.images.clear();
  if (const auto* limit = body.get("max_image_tokens")) {
    if (!limit->is_int() || limit->i < 64 || limit->i > 2116) {
      err = "max_image_tokens must be an integer in [64, 2116]";
      return false;
    }
    req.max_image_tokens = static_cast<uint32_t>(limit->i);
  }

  const json::Value* msgs_v = body.get("messages");
  if (!msgs_v || !msgs_v->is_array() || msgs_v->arr.empty()) {
    err = "missing required non-empty array field: messages";
    return false;
  }
  req.messages.clear();
  req.messages.reserve(msgs_v->arr.size());
  for (const auto& mv : msgs_v->arr) {
    if (!mv.is_object()) {
      err = "each entry in messages must be an object";
      return false;
    }
    ChatTurn turn;
    if (const auto* r = mv.get("role"); r && r->is_string() && !r->s.empty()) {
      turn.role = r->s;
    } else {
      turn.role = "user";
    }
    if (const auto* c = mv.get("content")) {
      if (c->is_string()) {
        turn.content = c->s;
      } else if (c->is_array()) {
        for (const auto& part : c->arr) {
          if (!part.is_object()) {
            err = "each content part must be an object";
            return false;
          }
          const auto* pt = part.get("type");
          for (const char* media : {"input_audio", "audio_url", "video_url", "video"}) {
            if (part.get(media) || (pt && pt->is_string() && pt->s == media)) {
              err = kMediaError;
              return false;
            }
          }
          if (pt && !pt->is_string()) {
            err = "message content part type must be a string";
            return false;
          }
          if (pt && (pt->s == "image_url" || pt->s == "input_image" || pt->s == "image")) {
            if (req.images.size() >= 16) {
              err = "at most 16 images are allowed per request";
              return false;
            }
            std::vector<uint8_t> bytes;
            if (!parse_image_part(part, pt->s, bytes, err)) return false;
            turn.parts.push_back({ChatContentPart::Kind::Image, "", static_cast<uint32_t>(req.images.size())});
            req.images.push_back(std::move(bytes));
            continue;
          }
          if (part.get("image_url") || part.get("input_image") || part.get("image")) {
            err = kMediaError;
            return false;
          }
          if (pt && pt->s != "text" && pt->s != "input_text") {
            err = "unsupported message content part type: " + pt->s;
            return false;
          }
          const auto* tx = part.get("text");
          if (!tx || !tx->is_string()) {
            err = "message content part text must be a string";
            return false;
          }
          turn.parts.push_back({ChatContentPart::Kind::Text, tx->s, 0});
          turn.content.append(tx->s);
        }
      } else if (!c->is_null()) {
        err = "message content must be a string, array of parts, or null";
        return false;
      }
    }
    if (const auto* rc = mv.get("reasoning_content"); rc && rc->is_string()) {
      turn.reasoning_content = rc->s;
    } else if (const auto* r2 = mv.get("reasoning"); r2 && r2->is_string()) {
      turn.reasoning_content = r2->s;
    }
    if (const auto* tcid = mv.get("tool_call_id"); tcid && tcid->is_string()) {
      turn.tool_call_id = tcid->s;
    }
    if (const auto* nm = mv.get("name"); nm && nm->is_string()) {
      turn.tool_name = nm->s;
    }
    if (const auto* tcs = mv.get("tool_calls"); tcs && tcs->is_array()) {
      for (const auto& tcv : tcs->arr) {
        if (!tcv.is_object()) continue;
        ToolCallMessage tcm;
        if (const auto* idv = tcv.get("id"); idv && idv->is_string()) {
          tcm.id = idv->s;
        }
        const json::Value* fnv = tcv.get("function");
        if (!fnv || !fnv->is_object()) continue;
        if (const auto* nmv = fnv->get("name"); nmv && nmv->is_string()) {
          tcm.name = nmv->s;
        }
        if (tcm.name.empty()) continue;

        json::Value args_obj;
        bool have_args_obj = false;
        if (const auto* argv = fnv->get("arguments")) {
          if (argv->is_object()) {
            args_obj = *argv;
            have_args_obj = true;
            tcm.arguments_json = json::stringify(args_obj);
          } else if (argv->is_string()) {
            std::string aerr;
            json::Value parsed_args;
            if (json::parse(argv->s, parsed_args, aerr) && parsed_args.is_object()) {
              args_obj = std::move(parsed_args);
              have_args_obj = true;
              tcm.arguments_json = json::stringify(args_obj);
            } else {
              tcm.arguments_json = argv->s.empty() ? "{}" : argv->s;
            }
          }
        }
        if (tcm.arguments_json.empty()) {
          tcm.arguments_json = "{}";
        }
        if (have_args_obj) {
          for (const auto& kv : args_obj.obj) {
            ToolCallParam p;
            p.name = kv.first;
            if (kv.second.is_string()) {
              p.value = kv.second.s;
            } else {
              p.value = json::stringify(kv.second);
            }
            tcm.params.push_back(std::move(p));
          }
        }
        turn.tool_calls.push_back(std::move(tcm));
      }
    }
    req.messages.push_back(std::move(turn));
  }

  if (const auto* tools_v = body.get("tools")) {
    if (tools_v->is_array()) {
      req.tools.reserve(tools_v->arr.size());
      for (const auto& tv : tools_v->arr) {
        if (!tv.is_object()) {
          err = "each entry in tools must be an object";
          return false;
        }
        if (const auto* ty = tv.get("type"); ty && (!ty->is_string() || ty->s != "function")) {
          continue;
        }
        const auto* fn = tv.get("function");
        if (!fn || !fn->is_object()) {
          err = "tool entry missing function object";
          return false;
        }
        const auto* fn_name = fn->get("name");
        if (!fn_name || !fn_name->is_string() || fn_name->s.empty()) {
          err = "tool function missing non-empty name";
          return false;
        }
        ToolDefinition td;
        td.name = fn_name->s;
        json::Value norm = json::Value::object();
        norm.set("type", json::Value::string("function"));
        norm.set("function", *fn);
        td.normalized_json = json::stringify(norm);

        if (const auto* params = fn->get("parameters"); params && params->is_object()) {
          if (const auto* props = params->get("properties"); props && props->is_object()) {
            for (const auto& kv : props->obj) {
              if (!kv.second.is_object()) continue;
              if (const auto* pty = kv.second.get("type")) {
                if (pty->is_string() && !pty->s.empty()) {
                  td.param_types[kv.first] = pty->s;
                } else if (pty->is_array()) {
                  for (const auto& item : pty->arr) {
                    if (item.is_string() && !item.s.empty() && item.s != "null") {
                      td.param_types[kv.first] = item.s;
                      break;
                    }
                  }
                }
              }
            }
          }
        }
        req.tools.push_back(std::move(td));
      }
    } else if (!tools_v->is_null()) {
      err = "tools must be an array";
      return false;
    }
  }

  if (const auto* tc_v = body.get("tool_choice")) {
    if (tc_v->is_string()) {
      req.tool_choice = tc_v->s;
    } else if (tc_v->is_object()) {
      std::string forced_name;
      if (const auto* fn = tc_v->get("function"); fn && fn->is_object()) {
        if (const auto* nm = fn->get("name"); nm && nm->is_string()) {
          forced_name = nm->s;
        }
      } else if (const auto* nm = tc_v->get("name"); nm && nm->is_string()) {
        forced_name = nm->s;
      }
      if (forced_name.empty()) {
        err = "tool_choice object missing function.name";
        return false;
      }
      req.tool_choice = "function:" + forced_name;
    } else if (!tc_v->is_null()) {
      err = "tool_choice must be a string or object";
      return false;
    }
  }

  if (const auto* v = body.get("stream"); v && v->is_bool()) req.stream = v->b;

  if (const auto* v = body.get("max_completion_tokens"); v && v->is_number()) {
    int64_t n = v->as_int(32768);
    req.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, std::min<int64_t>(n, 131072)));
    req.has_explicit_max_tokens = true;
  } else if (const auto* v2 = body.get("max_tokens"); v2 && v2->is_number()) {
    int64_t n = v2->as_int(32768);
    req.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, std::min<int64_t>(n, 131072)));
    req.has_explicit_max_tokens = true;
  }

  if (const auto* v = body.get("temperature"); v && v->is_number()) {
    req.temperature = static_cast<float>(std::max(0.0, v->as_double(0.0)));
  }
  if (const auto* v = body.get("top_p"); v && v->is_number()) {
    req.top_p = static_cast<float>(std::clamp(v->as_double(0.95), 0.0, 1.0));
  }
  if (const auto* v = body.get("top_k"); v && v->is_number()) {
    req.top_k = static_cast<uint32_t>(std::max<int64_t>(0, v->as_int(20)));
  }
  if (const auto* v = body.get("repeat_penalty"); v && v->is_number()) {
    req.repeat_penalty = static_cast<float>(std::max(0.1, v->as_double(1.0)));
  }
  if (const auto* v = body.get("seed"); v && v->is_number()) {
    req.seed = static_cast<uint32_t>(v->as_int(42));
  }
  if (const auto* v = body.get("stop")) {
    if (v->is_string() && !v->s.empty()) {
      req.stop.push_back(v->s);
    } else if (v->is_array()) {
      for (const auto& s : v->arr) {
        if (s.is_string() && !s.s.empty()) req.stop.push_back(s.s);
      }
    }
  }
  if (const auto* v = body.get("reasoning_effort"); v && v->is_string()) {
    req.reasoning_effort = v->s;
  }
  if (const auto* v = body.get("enable_thinking"); v && v->is_bool()) {
    req.enable_thinking = v->b;
  }
  if (const auto* ctk = body.get("chat_template_kwargs"); ctk && ctk->is_object()) {
    if (const auto* v = ctk->get("enable_thinking"); v && v->is_bool()) {
      req.enable_thinking = v->b;
    }
  }
  if (const auto* so = body.get("stream_options"); so && so->is_object()) {
    if (const auto* iu = so->get("include_usage"); iu && iu->is_bool()) {
      req.include_usage = iu->b;
    }
  }
  return true;
}

std::string base64_encode_bytes(const uint8_t* data, size_t len) {
  static constexpr char kTable[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2u) / 3u) * 4u);
  size_t i = 0;
  while (i + 3u <= len) {
    uint32_t v = (uint32_t(data[i]) << 16) | (uint32_t(data[i + 1]) << 8) | uint32_t(data[i + 2]);
    out.push_back(kTable[(v >> 18) & 0x3Fu]);
    out.push_back(kTable[(v >> 12) & 0x3Fu]);
    out.push_back(kTable[(v >> 6) & 0x3Fu]);
    out.push_back(kTable[v & 0x3Fu]);
    i += 3u;
  }
  if (i < len) {
    uint32_t v = uint32_t(data[i]) << 16;
    if (i + 1u < len) v |= uint32_t(data[i + 1]) << 8;
    out.push_back(kTable[(v >> 18) & 0x3Fu]);
    out.push_back(kTable[(v >> 12) & 0x3Fu]);
    out.push_back(i + 1u < len ? kTable[(v >> 6) & 0x3Fu] : '=');
    out.push_back('=');
  }
  return out;
}

bool parse_embed_request(const json::Value& body, EmbedRequest& req, std::string& err) {
  if (!body.is_object()) {
    err = "request body must be a JSON object";
    return false;
  }
  const json::Value* model_v = body.get("model");
  if (!model_v || !model_v->is_string() || model_v->s.empty()) {
    err = "missing required string field: model";
    return false;
  }
  req.model = model_v->s;

  const json::Value* input_v = body.get("input");
  if (!input_v) {
    err = "missing required field: input";
    return false;
  }
  req.inputs.clear();
  if (input_v->is_string()) {
    req.inputs.push_back(input_v->s);
  } else if (input_v->is_array()) {
    if (input_v->arr.empty()) {
      err = "input array must not be empty";
      return false;
    }
    if (input_v->arr.size() > 256u) {
      err = "input batch size exceeds maximum (256)";
      return false;
    }
    req.inputs.reserve(input_v->arr.size());
    for (const auto& item : input_v->arr) {
      if (!item.is_string()) {
        err = "each entry in input array must be a string";
        return false;
      }
      req.inputs.push_back(item.s);
    }
  } else {
    err = "input must be a string or array of strings";
    return false;
  }

  req.encoding_format = "float";
  if (const json::Value* fmt_v = body.get("encoding_format"); fmt_v && !fmt_v->is_null()) {
    if (!fmt_v->is_string() || (fmt_v->s != "float" && fmt_v->s != "base64")) {
      err = "encoding_format must be 'float' or 'base64'";
      return false;
    }
    req.encoding_format = fmt_v->s;
  }

  req.dimensions = 0;
  if (const json::Value* dim_v = body.get("dimensions"); dim_v && !dim_v->is_null()) {
    if (!dim_v->is_int() || dim_v->i <= 0 || dim_v->i > 65536) {
      err = "dimensions must be a positive integer";
      return false;
    }
    req.dimensions = static_cast<int32_t>(dim_v->i);
  }
  return true;
}

}  // namespace

#ifdef MD_SERVE_MOCK_ONLY
json::Value test_load_stage_snapshot(EngineStatus& st, const char* phase, uint32_t done, uint32_t total) {
  std::mutex mu;
  load_stage_callback(st, mu)(phase, done, total);
  return status_to_json(st);
}
#endif

// ============================================================================
// 6. ServeServer::Impl — Residency, Page Warmer, Memory Governor, HTTP Server
// ============================================================================
struct ServeServer::Impl {
  explicit Impl(ServeConfig cfg) : config(std::move(cfg)) {
    if (config.idle_unload_sec == 0) {
      if (const char* env = std::getenv("MAKO_IDLE_UNLOAD_SEC"); env && env[0] != '\0') {
        char* endp = nullptr;
        long val = std::strtol(env, &endp, 10);
        if (endp && *endp == '\0' && val > 0 && val <= 86400 * 7) {
          config.idle_unload_sec = static_cast<uint32_t>(val);
        }
      }
    }
    FlashKvMode mode;
    FlashKvQuant quant;
    SoftMoePolicy policy;
    if (const char* v = std::getenv("MAKO_SOFT_MOE_POLICY"); v && parse_soft_moe_policy(v, policy))
      config.soft_moe_policy = soft_moe_policy_name(policy);
    else if (parse_soft_moe_policy(config.soft_moe_policy, policy))
      config.soft_moe_policy = soft_moe_policy_name(policy);
    if (const char* v = std::getenv("MAKO_KV_MODE"); v && parse_flash_kv_mode(v, mode))
      config.kv_mode = flash_kv_mode_name(mode);
    if (const char* v = std::getenv("MAKO_KV_QUANT"); v && parse_flash_kv_quant(v, quant))
      config.kv_quant = flash_kv_quant_name(quant);
    if (const char* v = std::getenv("MAKO_KV_REFRESH_INTERVAL")) {
      uint32_t interval = 0;
      const auto* end = v + std::strlen(v);
      const auto result = std::from_chars(v, end, interval);
      if (result.ec == std::errc{} && result.ptr == end && interval >= 1 && interval <= 128)
        config.kv_refresh_interval = interval;
    }
    if (const char* v = std::getenv("MAKO_KV_PERSIST_DISK")) {
      std::string value(v);
      for (char& c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      if (value == "1" || value == "true" || value == "yes" || value == "on")
        config.persist_prefix_disk = true;
      else if (value == "0" || value == "false" || value == "no" || value == "off")
        config.persist_prefix_disk = false;
    }
    publish_defaults();
    status.ok = true;
    status.engine = "mako-native-metal";
    status.memory_pressure = "normal";
    status.mtp_enabled = config.default_enable_mtp;
    status.dflash_enabled = false;
    status.spec_mode = "none";
    status.mean_accept_len = 0.0;
    status.draft_accept_rate = 0.0;
    touch_activity();
  }

  ~Impl() { stop(); }

  static int64_t steady_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  void touch_activity() {
    last_activity_ms.store(steady_now_ms(), std::memory_order_release);
  }

  ServeConfig config;
  std::string shader_dir;
  std::string cache_dir;

  // Synchronization: infer_mu_ guards engine ownership + inference; status_mu_ is fast & never blocked by inference.
  std::mutex infer_mu;
  mutable std::mutex status_mu;
  EngineStatus status;
  std::atomic<int64_t> last_activity_ms{0};

  std::mutex cancel_mu;
  std::shared_ptr<std::atomic<bool>> active_cancel;
  std::atomic<bool> pending_critical_unload{false};

#ifndef MD_SERVE_MOCK_ONLY
  std::unique_ptr<Qwen4Engine> qwen4;
  std::unique_ptr<VisionProjector> vision_proj;
  std::string active_mmproj_path;

  static std::string compatible_projector(const std::string& model, const std::string& blob,
                                          uint32_t expected_dim) {
    if (!expected_dim) return {};
    auto path = resolve_mmproj_path(model, blob, expected_dim);
    VisionModelInfo info;
    std::string err;
    if (path.empty() || !VisionProjector::probe_metadata(path, expected_dim, info, err)) return {};
    return path;
  }

  // Caller holds infer_mu, including during pressure-driven eviction.
  void release_vision_locked() {
    vision_proj.reset();
    {
      std::lock_guard<std::mutex> lk(status_mu);
      status.vision_loaded = false;
      status.vision_gpu_bytes = 0;
    }
    refresh_expert_status();
  }

  bool load_vision_locked(std::string& err) {
    if (vision_proj) return true;
    const uint32_t expected_dim = qwen4 ? qwen4->hidden_dim() : 2048u;
    auto projector = std::make_unique<VisionProjector>();
    if (!projector->load(active_mmproj_path, shader_dir + "/md_vision_kernels.metal",
                         cache_dir + "/md_vision_kernels.binarchive", expected_dim, err)) return false;
    vision_proj = std::move(projector);
    {
      std::lock_guard<std::mutex> lk(status_mu);
      status.vision_loaded = true;
      status.vision_gpu_bytes = vision_proj->gpu_bytes();
    }
    refresh_expert_status();
    return true;
  }

  std::unique_ptr<NativeLlmEngine> llm;
  std::unique_ptr<NativeEmbedEngine> embed_eng;
#endif
  std::string active_model;
  std::string active_arch;
  std::string active_blob_path;
  bool active_enable_ngram = true;

  uint32_t active_max_seq_len = 0;
  bool active_enable_mtp = false;

  void publish_defaults() {
    status.kv_mode = config.kv_mode;
    status.kv_quant = config.kv_quant;
    status.kv_refresh_interval = config.kv_refresh_interval;
    status.persist_prefix_disk = config.persist_prefix_disk;
    status.memory_mode = config.memory_mode;
    status.soft_moe_policy = config.soft_moe_policy;
    status.memory_budget_bytes = config.memory_budget_bytes;
    status.enable_expert_profile = config.enable_expert_profile;
    status.idle_unload_sec = config.idle_unload_sec;
  }

#ifndef MD_SERVE_MOCK_ONLY
  // Called under infer_mu. Keep profile evaluation outside the status lock.
  void refresh_expert_status() {
    if (qwen4) {
      const auto cache = qwen4->expert_cache_stats();
      const auto soft = qwen4->soft_moe_stats();
      const auto flash = qwen4->flash_kv_stats();
      const auto slim = qwen4->slim_readiness();
      const auto& st = qwen4->stats();
      const uint64_t vbytes = vision_proj ? vision_proj->gpu_bytes() : 0;
      std::lock_guard<std::mutex> lk(status_mu);
      status.vision_gpu_bytes = vbytes;
      status.gpu_bytes = compute_qwen4_gpu_bytes(
          st.gpu_zerocopy_bytes, st.gpu_repacked_bytes, cache, soft, vbytes);
      status.expert_cache = cache;
      status.flash_kv = flash;
      status.soft_moe = soft;
      status.slim = slim;
      status.model_fingerprint = st.model_fingerprint;
    } else if (llm) {
      const auto cache = llm->expert_cache_stats();
      const auto flash = llm->flash_kv_stats();
      const auto& st = llm->stats();
      std::lock_guard<std::mutex> lk(status_mu);
      status.gpu_bytes = st.zerocopy_bytes + st.repacked_bytes + cache.capacity_bytes;
      status.expert_cache = cache;
      status.flash_kv = flash;
    }
  }
#endif

  // Background page warmer
  std::atomic<bool> stop_warmer_flag{false};
  std::thread warmer_thread;
  std::thread idle_thread;

  // macOS Memory Pressure GCD source
  dispatch_queue_t mp_queue = nil;
  dispatch_source_t mp_source = nil;

  // Networking & threads
  int listen_fd = -1;
  int wake_pipe[2] = {-1, -1};
  int bound_port = 0;
  std::string bound_host;
  std::atomic<bool> started{false};
  std::atomic<bool> stop_requested{false};
  std::mutex lifecycle_mu;
  std::mutex wait_mu;
  std::condition_variable wait_cv;
  bool accept_exited = false;
  std::thread accept_thread;
  std::thread watchdog_thread;

  std::mutex conn_mu;
  std::condition_variable conn_cv;
  int active_conns = 0;
  static constexpr int kMaxConcurrentConns = 64;

  std::atomic<uint64_t> req_seq{0};

  struct PruneJob {
    std::string id, state = "idle", stage = "idle";
    double progress = 0;
    std::string source_model, output_path, output_model_id;
    uint64_t orig_gpu_bytes = 0, est_gpu_bytes = 0, est_file_bytes = 0;
    bool external_ple = true;
    std::string error;

    json::Value to_json() const {
      using json::Value;
      Value obj = Value::object();
      obj.set("id", Value::string(id));
      obj.set("state", Value::string(state));
      obj.set("stage", Value::string(stage));
      obj.set("progress", Value::number(progress));
      obj.set("source_model", Value::string(source_model));
      obj.set("output_path", Value::string(output_path));
      obj.set("output_model_id", Value::string(output_model_id));
      obj.set("orig_gpu_bytes", Value::integer(orig_gpu_bytes));
      obj.set("est_gpu_bytes", Value::integer(est_gpu_bytes));
      obj.set("est_file_bytes", Value::integer(est_file_bytes));
      obj.set("external_ple", Value::boolean(external_ple));
      obj.set("error", Value::string(error));
      return obj;
    }
  };

  std::mutex prune_mu;
  PruneJob prune_job;
  uint64_t prune_seq = 0;
  std::atomic<bool> prune_cancel{false};
  std::thread prune_thread;

  void handle_prune_start(int fd, const std::string& body) {
    json::Value obj;
    std::string err;
    if (!json::parse(body, obj, err) || !obj.is_object()) {
      send_error_response(fd, 400, "expected JSON object", "invalid_request_error");
      return;
    }
    const auto* model = obj.get("model");
    const auto* ratio = obj.get("keep_ratio");
    const auto* ext = obj.get("external_ple");
    const auto* name = obj.get("output_name");
    if (!model || !model->is_string() || model->s.empty() || model->s.find('\0') != std::string::npos ||
        (ratio && (!ratio->is_number() || !(ratio->as_double() > 0 && ratio->as_double() <= 1))) ||
        (ext && !ext->is_bool()) ||
        (name && (!name->is_string() || name->s.size() > 240 || name->s.starts_with('.') ||
                  name->s.find_first_of("/\\:") != std::string::npos ||
                  std::any_of(name->s.begin(), name->s.end(), [](unsigned char c) { return c < 32; })))) {
      send_error_response(fd, 400, "invalid prune options", "invalid_request_error");
      return;
    }

    std::unique_lock<std::mutex> lk(prune_mu);
    if (prune_job.state == "running") {
      lk.unlock();
      send_error_response(fd, 409, "prune already running", "conflict_error");
      return;
    }
    // A terminal worker has released prune_mu for the last time.
    if (prune_thread.joinable()) prune_thread.join();
    prune_cancel.store(false);
    PruneJob job;
    job.id = "prune-" + std::to_string(++prune_seq);
    job.state = "running";
    job.stage = "planning";
    job.source_model = model->s;
    job.external_ple = !ext || ext->b;
    PruneOptions opts;
    opts.external_ple = job.external_ple;
    opts.cancel_flag = &prune_cancel;
    if (ratio) opts.target_keep_ratio = ratio->as_double();
    if (name) opts.model_display_name = name->s;
    try {
      prune_thread = std::thread([this, job, opts]() mutable {
        @autoreleasepool {
          bool ok = false;
          try {
            ok = run_prune(job, opts);
          } catch (...) {
            job.error = "pruning failed unexpectedly";
          }
          std::lock_guard<std::mutex> guard(prune_mu);
          if (ok) {
            job.progress = 1;
            job.state = "done";
          } else {
            job.progress = prune_job.progress;
            job.state = prune_cancel.load() ? "cancelled" : "error";
            if (job.state == "cancelled") job.error.clear();
            else if (job.error.empty()) job.error = "pruning failed";
          }
          job.stage = job.state;
          prune_job = std::move(job);
        }
      });
    } catch (const std::system_error&) {
      lk.unlock();
      send_error_response(fd, 500, "cannot start prune worker", "server_error");
      return;
    }
    prune_job = job;
    lk.unlock();
    send_json_response(fd, 202, json::stringify(job.to_json()));
  }

  bool run_prune(PruneJob& job, PruneOptions& opts) {
    auto progress = [this](const std::string& stage, double value) {
      std::lock_guard<std::mutex> lk(prune_mu);
      if (prune_cancel.load()) return;
      prune_job.stage = stage;
      if (std::isfinite(value)) prune_job.progress = std::clamp(value, prune_job.progress, 1.0);
    };
#ifdef MD_SERVE_MOCK_ONLY
    for (int i = 1; i <= 20; ++i) {
      if (prune_cancel.load()) return false;
      progress("writing", i / 21.0);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (prune_cancel.load()) return false;
    job.orig_gpu_bytes = 20ULL << 30;
    job.est_gpu_bytes = static_cast<uint64_t>(job.orig_gpu_bytes * opts.target_keep_ratio);
    job.est_file_bytes = job.est_gpu_bytes + (opts.external_ple ? 0 : (13ULL << 30));
    job.output_model_id = "mock-" + job.id;
    job.output_path = "/tmp/" + job.output_model_id + ".gguf";
#else
    namespace fs = std::filesystem;
    auto profile = std::make_unique<ExpertProfile>();
    ExpertModelLayout layout;
    {
      // Copy mutable profiling data only between requests. Never hold infer_mu during file I/O.
      std::unique_lock<std::mutex> lk(infer_mu, std::defer_lock);
      while (!lk.try_lock()) {
        if (prune_cancel.load()) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      if (qwen4 && active_model == job.source_model) {
        opts.source_gguf = active_blob_path;
        *profile = qwen4->expert_profile();
        layout = qwen4->expert_layout();
        if (!layout.is_pruned && !prune_cancel.load()) {
          std::string anc_err;
          qwen4->ensure_anchor_profile(&prune_cancel, anc_err);
        }
      }
    }
    if (opts.source_gguf.empty()) {
      std::string arch;
      if (!peek_gguf_arch(job.source_model, arch, opts.source_gguf, job.error)) return false;
      GgufFile file;
      if (!file.open(opts.source_gguf, job.error) ||
          !inspect_qwen4_expert_layout(file, layout, job.error)) return false;
    }
    if (prune_cancel.load()) return false;
    opts.user_profile_path = resolve_expert_profile_path(layout.model_fingerprint);
    if (profile->model_fingerprint() != layout.model_fingerprint || !profile->observed_tokens()) {
      if (!profile->load_from_file(opts.user_profile_path,
                                   layout.model_fingerprint) || !profile->observed_tokens()) {
        job.error = "no matching expert profile with committed tokens";
        return false;
      }
    }
    PrunePlan plan;
    if (!solve_reap_prune_plan(layout, *profile, opts, plan, job.error)) return false;
    {
      std::lock_guard<std::mutex> lk(prune_mu);
      job.orig_gpu_bytes = prune_job.orig_gpu_bytes = plan.orig_gpu_weight_bytes;
      job.est_gpu_bytes = prune_job.est_gpu_bytes = plan.est_output_gpu_weight_bytes;
      job.est_file_bytes = prune_job.est_file_bytes = plan.est_output_file_bytes;
    }
    if (prune_cancel.load()) return false;
    const fs::path dir = resolve_mako_models_dir();
    if (dir.empty()) {
      job.error = "models directory unavailable";
      return false;
    }
    const bool has_custom_name = !opts.model_display_name.empty();
    std::string filename = opts.model_display_name;
    if (!has_custom_name) {
      std::string slug;
      for (unsigned char c : job.source_model) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-') {
          slug.push_back(static_cast<char>(c));
        } else if (!slug.empty() && slug.back() != '-') {
          slug.push_back('-');
        }
      }
      while (!slug.empty() && slug.back() == '-') slug.pop_back();
      if (slug.empty()) slug = "qwen4";
      std::string base = slug + "-slim-" + std::to_string(plan.avg_kept_experts) + "e";
      filename = base + ".gguf";
      for (int suffix = 2; fs::exists(dir / filename) && suffix < 100; ++suffix) {
        filename = base + "-" + std::to_string(suffix) + ".gguf";
      }
      if (fs::exists(dir / filename)) {
        filename = base + "-" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + ".gguf";
      }
      opts.model_display_name =
          layout.source_model_name + " Slim (" + std::to_string(plan.avg_kept_experts) + "e)";
    }
    if (!filename.ends_with(".gguf")) filename += ".gguf";
    const fs::path output = dir / filename;
    // Publish atomically without replacing an existing file, even if another writer races us.
    if (fs::exists(output)) {
      job.error = "output model already exists";
      return false;
    }
    const fs::path staging = dir / (".mako-" + std::to_string(::getpid()) + "-" + job.id +
                                    "-" + std::to_string(arc4random()) + ".partial");
    struct Cleanup {
      const fs::path& path;
      ~Cleanup() { ::unlink(path.c_str()); }
    } cleanup{staging};
    opts.output_gguf = staging.string();
    if (!prune_qwen4_gguf(opts, *profile, plan, job.error, progress) || prune_cancel.load()) return false;
    if (::link(staging.c_str(), output.c_str()) != 0) {
      job.error = std::string("cannot publish slim model: ") + std::strerror(errno);
      return false;
    }
    job.output_path = output.string();
    // Match list_local_gguf_models() without scanning every local model.
    job.output_model_id = "mako/" + output.stem().string();
#endif
    return true;
  }

  void stop_warmer() {
    stop_warmer_flag.store(true, std::memory_order_release);
    if (warmer_thread.joinable()) {
      warmer_thread.join();
    }
  }

  void start_warmer(const std::string& blob_path,
                    const uint8_t* map_base = nullptr, uint64_t map_size = 0,
                    uint64_t defer_off = 0, uint64_t defer_len = 0,
                    bool restricted = false,
                    const std::vector<std::pair<uint64_t, uint64_t>>& custom_ranges = {}) {
    stop_warmer();
    if (!config.enable_page_warmer || blob_path.empty() || (restricted && custom_ranges.empty())) return;
    stop_warmer_flag.store(false, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(status_mu);
      status.warming = true;
    }
    warmer_thread = std::thread([this, blob_path, map_base, map_size, defer_off, defer_len,
                                 restricted, custom_ranges]() {
      struct WarmGuard {
        Impl* self;
        ~WarmGuard() {
          std::lock_guard<std::mutex> lk(self->status_mu);
          self->status.warming = false;
        }
      } warm_guard{this};

      pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
      int fd = ::open(blob_path.c_str(), O_RDONLY);
      if (fd < 0) return;
      ::fcntl(fd, F_RDAHEAD, restricted ? 0 : 1);
      struct stat st {};
      if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return;
      }
      const uint64_t total = static_cast<uint64_t>(st.st_size);
      const uint64_t page_sz = static_cast<uint64_t>(getpagesize());
      constexpr uint64_t kChunkBytes = 4ULL * 1024 * 1024;
      std::vector<uint8_t> buf(static_cast<size_t>(kChunkBytes));
      std::vector<char> core_vec(static_cast<size_t>((kChunkBytes / page_sz) + 4u));
      volatile uint8_t touch_sink = 0;

      auto touch_resident_range = [&](uint64_t begin_off, uint64_t end_off) {
        if (!map_base || map_size == 0 || begin_off >= end_off) return;
        const uint64_t limit = std::min<uint64_t>(end_off, map_size);
        for (uint64_t off = begin_off; off < limit; off += kChunkBytes) {
          if (stop_warmer_flag.load(std::memory_order_acquire) ||
              stop_requested.load(std::memory_order_acquire)) {
            return;
          }
          {
            std::lock_guard<std::mutex> lk(status_mu);
            if (status.busy || status.memory_pressure != "normal") return;
          }
          const uint64_t aligned = (off / page_sz) * page_sz;
          const uint64_t chunk_end = std::min<uint64_t>(off + kChunkBytes, limit);
          const uint64_t span = ((chunk_end - aligned + page_sz - 1u) / page_sz) * page_sz;
          const size_t n_pages = static_cast<size_t>(span / page_sz);
          if (n_pages > core_vec.size()) core_vec.resize(n_pages);
          if (::mincore(map_base + aligned, static_cast<size_t>(span), core_vec.data()) != 0) {
            continue;
          }
          uint8_t acc = 0;
          for (size_t p = 0; p < n_pages; ++p) {
            if ((core_vec[p] & 1) != 0) {
              const uint64_t byte_off = aligned + static_cast<uint64_t>(p) * page_sz;
              acc ^= map_base[std::max(off, byte_off)];
            }
          }
          touch_sink = static_cast<uint8_t>(touch_sink ^ acc);
        }
      };

      auto warm_range = [&](uint64_t begin_off, uint64_t end_off, bool require_normal_pressure) {
        if (begin_off >= end_off) return;
        for (uint64_t off = begin_off; off < end_off; off += kChunkBytes) {
          if (stop_warmer_flag.load(std::memory_order_acquire) ||
              stop_requested.load(std::memory_order_acquire)) {
            return;
          }
          // Pause warming while an inference request is active so decode keeps 100% disk/DRAM bandwidth.
          while (!stop_warmer_flag.load(std::memory_order_acquire) &&
                 !stop_requested.load(std::memory_order_acquire)) {
            bool is_busy = false;
            bool pressure_ok = true;
            {
              std::lock_guard<std::mutex> lk(status_mu);
              is_busy = status.busy;
              if (require_normal_pressure && status.memory_pressure != "normal") {
                pressure_ok = false;
              }
            }
            if (!pressure_ok) return;
            if (!is_busy) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
          }
          if (stop_warmer_flag.load(std::memory_order_acquire) ||
              stop_requested.load(std::memory_order_acquire)) {
            return;
          }
          const size_t len = static_cast<size_t>(std::min<uint64_t>(kChunkBytes, end_off - off));
          // Fast zero-I/O check: if every page in this 4 MiB chunk is already resident in RAM,
          // touch 1 byte per page to refresh its XNU active bit and skip pread completely.
          if (map_base && off + len <= map_size) {
            const uint64_t aligned = (off / page_sz) * page_sz;
            const uint64_t span = ((off + len - aligned + page_sz - 1u) / page_sz) * page_sz;
            const size_t n_pages = static_cast<size_t>(span / page_sz);
            if (n_pages > core_vec.size()) core_vec.resize(n_pages);
            if (::mincore(map_base + aligned, static_cast<size_t>(span), core_vec.data()) == 0) {
              bool all_resident = true;
              for (size_t p = 0; p < n_pages; ++p) {
                if ((core_vec[p] & 1) == 0) {
                  all_resident = false;
                  break;
                }
              }
              if (all_resident) {
                uint8_t acc = 0;
                for (size_t p = 0; p < n_pages; ++p) {
                  const uint64_t byte_off = aligned + static_cast<uint64_t>(p) * page_sz;
                  acc ^= map_base[std::max(off, byte_off)];
                }
                touch_sink = static_cast<uint8_t>(touch_sink ^ acc);
                continue;
              }
            }
          }
          ssize_t got = ::pread(fd, buf.data(), len, static_cast<off_t>(off));
          if (got <= 0) return;
        }
      };

      // Pass 1: Sequentially warm all hot GPU tensors first (skipping deferred CPU PLE range).
      const uint64_t d_start = std::min<uint64_t>(defer_off, total);
      const uint64_t d_end = d_start + std::min(defer_len, total - d_start);
      auto for_each_range = [&](auto visit) {
        for (const auto& [start, length] : custom_ranges) {
          if (start < total && length) visit(start, start + std::min(length, total - start));
        }
      };
      if (restricted) {
        for_each_range([&](uint64_t start, uint64_t end) { warm_range(start, end, true); });
      } else if (d_end > d_start) {
        warm_range(0, d_start, false);
        warm_range(d_end, total, false);
        // Pass 2: ONLY warm the 13.11 GiB CPU PLE table when real-time Mach VM headroom
        // comfortably fits the entire model + 4 GiB without swap pressure, so Pass 2 NEVER
        // self-evicts hot GPU weights back to slow external USB storage.
        if (has_headroom_for_full_ple_warm(total)) {
          warm_range(d_start, d_end, true);
        }
      } else {
        warm_range(0, total, false);
      }
      ::close(fd);
      {
        std::lock_guard<std::mutex> lk(status_mu);
        status.warming = false;
      }

      // Idle zero-fault GPU residency refresher: every 20s while idle under normal memory pressure,
      // refresh the Accessed bit on ALREADY-resident GPU weight pages via mincore() so XNU keeps
      // them in the active queue instead of dropping them as inactive UBC victims (0 disk I/O, 0 wired RAM).
      if (map_base && map_size > 0) {
        while (!stop_warmer_flag.load(std::memory_order_acquire) &&
               !stop_requested.load(std::memory_order_acquire)) {
          for (int step = 0; step < 80; ++step) {
            if (stop_warmer_flag.load(std::memory_order_acquire) ||
                stop_requested.load(std::memory_order_acquire)) {
              return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
          }
          if (restricted) {
            for_each_range(touch_resident_range);
          } else if (d_end > d_start) {
            touch_resident_range(0, d_start);
            touch_resident_range(d_end, total);
          } else {
            touch_resident_range(0, total);
          }
        }
      }
    });
  }

  void unload_locked() {
    stop_warmer();
#ifndef MD_SERVE_MOCK_ONLY
    vision_proj.reset();
    active_mmproj_path.clear();
    qwen4.reset();
    llm.reset();
    embed_eng.reset();
#endif
    active_model.clear();
    active_arch.clear();
    active_blob_path.clear();
    active_enable_ngram = true;

    std::lock_guard<std::mutex> lk(status_mu);
    status.vision_capable = false;
    status.vision_loaded = false;
    status.vision_gpu_bytes = 0;
    status.mmproj_name.clear();
    status.loaded_model.clear();
    status.arch.clear();
    status.external_volume = false;
    status.loading_model.clear();
    status.warm_done_bytes = 0;
    status.warm_total_bytes = 0;
    status.warm_bps = 0;
    status.mtp_enabled = config.default_enable_mtp;
    status.dflash_enabled = false;
    status.spec_mode = "none";
    status.mean_accept_len = 0.0;
    status.draft_accept_rate = 0.0;
    status.gpu_bytes = 0;
    status.cpu_mmap_bytes = 0;
    status.state_kv_bytes = 0;
    status.expert_cache = {};
    status.soft_moe = {};
    status.flash_kv = {};
    status.slim = {};
    status.model_fingerprint = 0;
  }

  bool load_model_locked(const std::string& model, uint32_t max_seq_len, bool enable_mtp,
                         int& out_http_status, std::string& err,
                         const std::atomic<bool>* cancel_flag = nullptr) {
    out_http_status = 500;
    if (model.empty()) {
      out_http_status = 400;
      err = "model name cannot be empty";
      return false;
    }

#ifdef MD_SERVE_MOCK_ONLY
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      out_http_status = 499;
      err = "model load cancelled";
      return false;
    }
    if (config.models_handler) {
      for (const auto& item : config.models_handler()) {
        if (item.id != model || !item.supported) continue;
        unload_locked();
        active_model = model;
        active_arch = item.arch;
        active_max_seq_len = max_seq_len;
        active_enable_mtp = enable_mtp;
        touch_activity();
        std::lock_guard<std::mutex> lk(status_mu);
        status.loaded_model = model;
        status.arch = item.arch;
        status.vision_capable = item.vision;
        if (item.vision) status.mmproj_name = std::filesystem::path(item.mmproj_path).filename().string();
        status.external_volume = item.external_volume;
        status.mtp_enabled = enable_mtp;
        return true;
      }
      out_http_status = 404;
      err = "mock model not found";
      return false;
    }
    out_http_status = 500;
    err = "native Metal engine disabled in MD_SERVE_MOCK_ONLY build";
    return false;
#else
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      out_http_status = 499;
      err = "model load cancelled";
      return false;
    }
    std::string arch;
    std::string blob_path;
    std::string peek_err;
    if (!peek_gguf_arch(model, arch, blob_path, peek_err)) {
      out_http_status = 404;
      err = peek_err.empty() ? ("model not found: " + model) : peek_err;
      return false;
    }

    const bool is_qwen4 = (arch == "qwen4exp");
    const bool is_std_llm = (arch == "llama" || arch == "qwen2" || arch == "qwen3" ||
                             arch == "qwen3moe" || arch == "qwen2moe");
    const bool is_embed = NativeEmbedEngine::is_supported_embed_arch(arch);
    if (!is_qwen4 && !is_std_llm && !is_embed) {
      out_http_status = 400;
      err = "unsupported GGUF architecture '" + arch + "' for model '" + model + "'";
      return false;
    }

    // Always destroy the previous engine first to release Metal buffers before allocating new ones.
    unload_locked();

    const bool is_ext_vol = is_external_volume_path(blob_path);
    {
      std::lock_guard<std::mutex> lk(status_mu);
      status.loading_model = model;
      status.load_subphase = "gguf_meta";
      status.load_done_layers = 0;
      status.load_total_layers = 0;
      status.external_volume = is_ext_vol;
      status.warm_done_bytes = 0;
      status.warm_total_bytes = 0;
      status.warm_bps = 0;
    }
    struct LoadStatusGuard {
      Impl* self;
      bool succeeded = false;
      ~LoadStatusGuard() {
        std::lock_guard<std::mutex> lk(self->status_mu);
        self->status.loading_model.clear();
        self->status.load_subphase.clear();
        self->status.load_done_layers = 0;
        self->status.load_total_layers = 0;
        if (!succeeded) {
          self->status.external_volume = false;
          self->status.warm_done_bytes = 0;
          self->status.warm_total_bytes = 0;
          self->status.warm_bps = 0;
        }
      }
    } load_guard{this};

    auto on_load_progress = [this](uint64_t done, uint64_t total, uint64_t bps, bool ext) {
      std::lock_guard<std::mutex> lk(status_mu);
      status.warm_done_bytes = done;
      status.warm_total_bytes = total;
      status.warm_bps = bps;
      status.external_volume = ext;
    };
    auto on_load_stage = load_stage_callback(status, status_mu);

    const uint32_t seq_len = (max_seq_len > 0) ? max_seq_len : config.default_max_seq_len;

    FlashKvConfig kv;
#ifndef MD_SERVE_MOCK_ONLY
    apply_flash_kv_env_overrides(kv);
#endif
    parse_flash_kv_mode(config.kv_mode, kv.mode);
    parse_flash_kv_quant(config.kv_quant, kv.quant);
    kv.refresh_interval = config.kv_refresh_interval;
    kv.persist_prefix_disk = config.persist_prefix_disk;
    active_max_seq_len = seq_len;
    active_enable_mtp = enable_mtp;
    if (is_qwen4) {
      auto eng = std::make_unique<Qwen4Engine>();
      Qwen4LoadOptions opts;
      opts.kv_config = kv;
      opts.memory_mode = parse_expert_memory_mode(config.memory_mode);
      if (!parse_soft_moe_policy(config.soft_moe_policy, opts.soft_moe_policy)) {
        out_http_status = 400;
        err = "invalid soft_moe_policy";
        return false;
      }
      opts.memory_budget_bytes = config.memory_budget_bytes;
      opts.enable_expert_profile = config.enable_expert_profile;
      opts.max_seq_len = seq_len;
      opts.repack_q4k_dense = true;
      opts.enable_mtp = enable_mtp;
      opts.enable_dflash = true;
      opts.enable_ngram = true;
      opts.cancel_flag = cancel_flag;
      opts.progress_cb = on_load_progress;
      opts.stage_cb = on_load_stage;
      auto getenv_compat = [](const char* primary, const char* legacy) -> const char* {
        if (const char* v = std::getenv(primary); v && v[0] != '\0') return v;
        if (const char* v = std::getenv(legacy); v && v[0] != '\0') return v;
        return nullptr;
      };
      if (const char* env = getenv_compat("MAKO_DISABLE_DFLASH", "MODELDOCK_DISABLE_DFLASH");
          env && std::strcmp(env, "1") == 0) {
        opts.enable_dflash = false;
      }
      if (const char* env = getenv_compat("MAKO_DISABLE_NGRAM", "MODELDOCK_DISABLE_NGRAM");
          env && std::strcmp(env, "1") == 0) {
        opts.enable_ngram = false;
      }
      if (const char* env = getenv_compat("MAKO_DFLASH_MAX_DRAFT", "MODELDOCK_DFLASH_MAX_DRAFT");
          env && env[0] != '\0') {
        char* endp = nullptr;
        long val = std::strtol(env, &endp, 10);
        if (endp && *endp == '\0' && val >= 1 && val <= 7) {
          opts.dflash_max_draft = static_cast<uint32_t>(val);
        }
      }
      if (const char* env = getenv_compat("MAKO_DFLASH_PATH", "MODELDOCK_DFLASH_PATH");
          env && env[0] != '\0') {
        opts.dflash_path = env;
      }
      opts.shader_path = shader_dir + "/md_qwen4_kernels.metal";
      opts.cache_path = cache_dir + "/md_qwen4_kernels.binarchive";
      opts.dflash_shader_path =
          (std::filesystem::path(opts.shader_path).parent_path() / "md_dflash2_kernels.metal")
              .string();
      opts.dflash_cache_path =
          (std::filesystem::path(opts.cache_path).parent_path() / "md_dflash2_kernels.binarchive")
              .string();
      if (!eng->load(blob_path, opts, err)) {
        out_http_status = (cancel_flag && cancel_flag->load(std::memory_order_acquire)) ? 499 : 500;
        return false;
      }
      const auto& st = eng->stats();
      const auto flash = eng->flash_kv_stats();
      const auto soft = eng->soft_moe_stats();
      active_mmproj_path = compatible_projector(model, blob_path, eng->hidden_dim());
      qwen4 = std::move(eng);
      active_model = model;
      active_arch = arch;
      active_blob_path = blob_path;
      active_enable_ngram = opts.enable_ngram;
      load_guard.succeeded = true;
      {
        std::lock_guard<std::mutex> lk(status_mu);
        status.loaded_model = model;
        status.arch = arch;
        status.vision_capable = !active_mmproj_path.empty();
        status.mmproj_name = std::filesystem::path(active_mmproj_path).filename().string();
        status.external_volume = st.external_volume;
        status.warm_done_bytes = st.prewarm_target_bytes;
        status.warm_total_bytes = st.prewarm_target_bytes;
        status.warm_bps = static_cast<uint64_t>(st.prewarm_read_bps);
        status.mtp_enabled = st.mtp_enabled;
        status.dflash_enabled = st.dflash_enabled;
        status.spec_mode = compute_spec_mode(st.dflash_enabled, opts.enable_ngram, st.mtp_enabled);
        status.mean_accept_len = 0.0;
        status.draft_accept_rate = 0.0;
        status.gpu_bytes = compute_qwen4_gpu_bytes(
            st.gpu_zerocopy_bytes, st.gpu_repacked_bytes, st.expert_cache, soft, 0);
        status.expert_cache = st.expert_cache;
        status.soft_moe = soft;
        status.flash_kv = flash;
        status.slim = st.slim_readiness;
        status.model_fingerprint = st.model_fingerprint;
        status.cpu_mmap_bytes = st.cpu_ple_mmap_bytes;
        status.state_kv_bytes = st.state_kv_bytes;
      }
      // Warm GPU tensors first, skipping already-resident pages via mincore(), and only warm
      // the 13.11 GiB CPU PLE table when Mach VM headroom comfortably fits the full model.
      start_warmer(blob_path, qwen4->mapped_base(), qwen4->mapped_size(),
                   st.cpu_ple_file_offset, st.cpu_ple_mmap_bytes,
                   st.expert_cache.active || soft.active, st.non_dynamic_warm_ranges);
      touch_activity();
      return true;
    }

    if (is_embed) {
      if (!shader_dir.empty()) {
        ::setenv("MAKO_SHADER_DIR", shader_dir.c_str(), 0);
      }
      GgufFile gguf;
      if (!gguf.open(blob_path, err)) {
        out_http_status = 500;
        return false;
      }
      auto eng = std::make_unique<NativeEmbedEngine>();
      if (!eng->load(gguf, &err)) {
        out_http_status = (cancel_flag && cancel_flag->load(std::memory_order_acquire)) ? 499 : 500;
        return false;
      }
      const uint64_t res_bytes = eng->resident_bytes();
      embed_eng = std::move(eng);
      active_model = model;
      active_arch = arch;
      active_blob_path = blob_path;
      active_enable_ngram = false;
      load_guard.succeeded = true;
      {
        std::lock_guard<std::mutex> lk(status_mu);
        status.loaded_model = model;
        status.arch = arch;
        status.external_volume = is_ext_vol;
        status.warm_done_bytes = res_bytes;
        status.warm_total_bytes = res_bytes;
        status.warm_bps = 0;
        status.mtp_enabled = false;
        status.dflash_enabled = false;
        status.spec_mode = "none";
        status.mean_accept_len = 0.0;
        status.draft_accept_rate = 0.0;
        status.gpu_bytes = res_bytes;
        status.cpu_mmap_bytes = 0;
        status.state_kv_bytes = 0;
        status.expert_cache = {};
      }
      touch_activity();
      return true;
    }

    auto eng = std::make_unique<NativeLlmEngine>();
    LlmLoadOptions opts;
    opts.kv_config = kv;
    opts.max_seq_len = seq_len;
    opts.repack_q4k = true;
    opts.memory_mode = config.memory_mode;
    opts.memory_budget_bytes = config.memory_budget_bytes;
    opts.shader_path = shader_dir + "/md_llm_kernels.metal";
    opts.cache_path = cache_dir + "/md_llm_kernels.binarchive";
    opts.cancel_flag = cancel_flag;
    opts.progress_cb = on_load_progress;
    opts.stage_cb = on_load_stage;
    if (!eng->load(blob_path, opts, err)) {
      out_http_status = (cancel_flag && cancel_flag->load(std::memory_order_acquire)) ? 499 : 500;
      return false;
    }
    const auto& st = eng->stats();
    const auto ecache = eng->expert_cache_stats();
    const auto flash = eng->flash_kv_stats();
    llm = std::move(eng);
    active_model = model;
    active_arch = arch;
    active_blob_path = blob_path;
    active_enable_ngram = false;
    load_guard.succeeded = true;
    {
      std::lock_guard<std::mutex> lk(status_mu);
      status.loaded_model = model;
      status.arch = arch;
      status.external_volume = st.external_volume;
      status.warm_done_bytes = st.prewarm_target_bytes;
      status.warm_total_bytes = st.prewarm_target_bytes;
      status.warm_bps = static_cast<uint64_t>(st.prewarm_read_bps);
      status.mtp_enabled = false;
      status.dflash_enabled = false;
      status.spec_mode = "none";
      status.mean_accept_len = 0.0;
      status.draft_accept_rate = 0.0;
      status.gpu_bytes = st.zerocopy_bytes + st.repacked_bytes + ecache.capacity_bytes;
      status.expert_cache = ecache;
      status.flash_kv = flash;
      status.cpu_mmap_bytes = 0;
      status.state_kv_bytes = st.kv_cache_bytes;
    }
    start_warmer(blob_path, llm->mapped_base(), llm->mapped_size(), 0, 0, ecache.active);
    touch_activity();
    return true;
#endif
  }

#ifndef MD_SERVE_MOCK_ONLY
  dispatch_queue_t trim_queue = nil;
  std::atomic<bool> pending_trim{false};

  void trim_if_pending() {
    if (!pending_trim.exchange(false)) return;
    release_vision_locked();
    if (qwen4) {
      qwen4->clear_prefix_cache();
      qwen4->trim_expert_cache(0.60);
      refresh_expert_status();
    } else if (llm && llm->is_flash_moe_active()) {
      llm->trim_expert_cache(0.60);
      refresh_expert_status();
    }
  }
#endif

  void install_memory_pressure_monitor() {
#ifndef MD_SERVE_MOCK_ONLY
    trim_queue = dispatch_queue_create("dev.mako.serve.trim", DISPATCH_QUEUE_SERIAL);
#endif
    mp_queue = dispatch_queue_create("dev.mako.serve.mempressure", DISPATCH_QUEUE_SERIAL);
    mp_source = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN |
            DISPATCH_MEMORYPRESSURE_CRITICAL,
        mp_queue);
    if (!mp_source) return;

    Impl* self = this;
    dispatch_source_set_event_handler(mp_source, ^{
      if (self->stop_requested.load(std::memory_order_acquire)) return;
      unsigned long flags = dispatch_source_get_data(self->mp_source);
      if (flags & DISPATCH_MEMORYPRESSURE_CRITICAL) {
        {
          std::lock_guard<std::mutex> lk(self->status_mu);
          self->status.memory_pressure = "critical";
        }
        if (self->config.unload_on_critical) {
          std::unique_lock<std::mutex> lk(self->infer_mu, std::try_to_lock);
          if (lk.owns_lock()) {
            self->unload_locked();
          } else {
            self->pending_critical_unload.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> clk(self->cancel_mu);
            if (self->active_cancel) {
              self->active_cancel->store(true, std::memory_order_release);
            }
          }
        }
#ifndef MD_SERVE_MOCK_ONLY
        else {
          dispatch_async(self->trim_queue, ^{
            std::lock_guard<std::mutex> lk(self->infer_mu);
            self->release_vision_locked();
          });
        }
#endif
      } else if (flags & DISPATCH_MEMORYPRESSURE_WARN) {
        {
          std::lock_guard<std::mutex> lk(self->status_mu);
          self->status.memory_pressure = "warn";
        }
#ifndef MD_SERVE_MOCK_ONLY
        // Wait for the GPU to finish without blocking delivery of critical pressure events.
        if (!self->pending_trim.exchange(true)) {
          dispatch_async(self->trim_queue, ^{
            std::lock_guard<std::mutex> lk(self->infer_mu);
            if (!self->stop_requested.load()) self->trim_if_pending();
          });
        }
#endif
      } else if (flags & DISPATCH_MEMORYPRESSURE_NORMAL) {
        std::lock_guard<std::mutex> lk(self->status_mu);
        self->status.memory_pressure = "normal";
      }
    });
    dispatch_resume(mp_source);
  }

  void teardown_memory_pressure_monitor() {
    if (mp_source) {
      dispatch_source_cancel(mp_source);
      if (mp_queue) {
        // Barrier ensures any in-flight event handler finishes before Impl is destroyed.
        dispatch_sync(mp_queue, ^{});
      }
      mp_source = nil;
    }
    mp_queue = nil;
#ifndef MD_SERVE_MOCK_ONLY
    // No more WARN callbacks can enqueue work once mp_queue has drained.
    if (trim_queue) dispatch_sync(trim_queue, ^{});
    trim_queue = nil;
    pending_trim.store(false);
#endif
  }

  void wake_accept_loop() {
    if (wake_pipe[1] >= 0) {
      char b = 'q';
      ssize_t ignored = ::write(wake_pipe[1], &b, 1);
      (void)ignored;
    }
  }

  bool start(std::string& err) {
    if (started.load(std::memory_order_acquire)) {
      err = "server already started";
      return false;
    }
    ::signal(SIGPIPE, SIG_IGN);

    shader_dir = resolve_shader_dir(config.shader_dir);
    cache_dir = resolve_cache_dir(config.cache_dir);

    if (::pipe(wake_pipe) != 0) {
      err = std::string("pipe() failed: ") + std::strerror(errno);
      return false;
    }
    ::fcntl(wake_pipe[0], F_SETFL, O_NONBLOCK);
    ::fcntl(wake_pipe[1], F_SETFL, O_NONBLOCK);

    struct addrinfo hints {};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    std::string port_str = std::to_string(config.port);
    struct addrinfo* res = nullptr;
    int gai = ::getaddrinfo(config.host.empty() ? "127.0.0.1" : config.host.c_str(),
                            port_str.c_str(), &hints, &res);
    if (gai != 0 || !res) {
      err = std::string("getaddrinfo failed: ") + ::gai_strerror(gai);
      close_pipes();
      return false;
    }

    int fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) {
      err = std::string("socket() failed: ") + std::strerror(errno);
      ::freeaddrinfo(res);
      close_pipes();
      return false;
    }
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    if (::bind(fd, res->ai_addr, res->ai_addrlen) != 0) {
      err = std::string("bind(") + config.host + ":" + port_str +
            ") failed: " + std::strerror(errno);
      ::close(fd);
      ::freeaddrinfo(res);
      close_pipes();
      return false;
    }
    ::freeaddrinfo(res);

    if (::listen(fd, 64) != 0) {
      err = std::string("listen() failed: ") + std::strerror(errno);
      ::close(fd);
      close_pipes();
      return false;
    }

    struct sockaddr_in bound_addr {};
    socklen_t addr_len = sizeof(bound_addr);
    if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&bound_addr), &addr_len) == 0) {
      bound_port = ntohs(bound_addr.sin_port);
      char ipbuf[INET_ADDRSTRLEN] = {};
      if (::inet_ntop(AF_INET, &bound_addr.sin_addr, ipbuf, sizeof(ipbuf))) {
        bound_host = ipbuf;
      } else {
        bound_host = config.host;
      }
    } else {
      bound_port = config.port;
      bound_host = config.host;
    }

    listen_fd = fd;
    stop_requested.store(false, std::memory_order_release);
    {
      std::lock_guard<std::mutex> wlk(wait_mu);
      accept_exited = false;
    }
    started.store(true, std::memory_order_release);

    install_memory_pressure_monitor();

    if (config.parent_pid > 0) {
      int ppid = config.parent_pid;
      watchdog_thread = std::thread([this, ppid]() {
        int ticks = 0;
        while (!stop_requested.load(std::memory_order_acquire)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
          if (++ticks >= 20) {  // check every 2 seconds
            ticks = 0;
            if (::kill(ppid, 0) != 0 && errno == ESRCH) {
              stop_requested.store(true, std::memory_order_release);
              cancel_active_generation();
              wake_accept_loop();
              break;
            }
          }
        }
      });
    }

    accept_thread = std::thread([this]() { accept_loop(); });
    idle_thread = std::thread([this]() {
      while (!stop_requested.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        if (stop_requested.load(std::memory_order_acquire)) break;
        uint32_t timeout_sec = 0;
        bool has_model = false;
        bool is_busy = false;
        {
          std::lock_guard<std::mutex> slk(status_mu);
          timeout_sec = status.idle_unload_sec;
          has_model = !status.loaded_model.empty();
          is_busy = status.busy;
        }
        if (timeout_sec == 0 || !has_model || is_busy) continue;
        const int64_t idle_ms = steady_now_ms() - last_activity_ms.load(std::memory_order_acquire);
        if (idle_ms < static_cast<int64_t>(timeout_sec) * 1000LL) continue;
        std::unique_lock<std::mutex> ilk(infer_mu, std::try_to_lock);
        if (!ilk.owns_lock()) continue;
        const int64_t recheck_ms = steady_now_ms() - last_activity_ms.load(std::memory_order_acquire);
        if (!active_model.empty() && recheck_ms >= static_cast<int64_t>(timeout_sec) * 1000LL) {
          unload_locked();
        }
      }
    });
    return true;
  }

  void wait() {
    std::unique_lock<std::mutex> lk(wait_mu);
    wait_cv.wait(lk, [this]() {
      return accept_exited || !started.load(std::memory_order_acquire);
    });
  }

  void cancel_active_generation() {
    std::lock_guard<std::mutex> lk(cancel_mu);
    if (active_cancel) {
      active_cancel->store(true, std::memory_order_release);
    }
  }

  void close_pipes() {
    if (wake_pipe[0] >= 0) { ::close(wake_pipe[0]); wake_pipe[0] = -1; }
    if (wake_pipe[1] >= 0) { ::close(wake_pipe[1]); wake_pipe[1] = -1; }
  }

  void stop() {
    std::lock_guard<std::mutex> life_lk(lifecycle_mu);
    bool was_started = started.exchange(false, std::memory_order_acq_rel);
    stop_requested.store(true, std::memory_order_release);
    cancel_active_generation();
    prune_cancel.store(true, std::memory_order_release);
    wake_accept_loop();

    if (accept_thread.joinable()) {
      accept_thread.join();
    }
    {
      std::lock_guard<std::mutex> wlk(wait_mu);
      accept_exited = true;
    }
    wait_cv.notify_all();

    if (watchdog_thread.joinable()) {
      watchdog_thread.join();
    }
    if (idle_thread.joinable()) {
      idle_thread.join();
    }
    if (listen_fd >= 0) {
      ::close(listen_fd);
      listen_fd = -1;
    }
    close_pipes();

    // Wait for all active client connection handlers to exit cleanly.
    {
      std::unique_lock<std::mutex> lk(conn_mu);
      conn_cv.wait(lk, [this]() { return active_conns == 0; });
    }

    prune_cancel.store(true);
    if (prune_thread.joinable()) prune_thread.join();
    teardown_memory_pressure_monitor();

    if (was_started) {
      std::lock_guard<std::mutex> lk(infer_mu);
      unload_locked();
    } else {
      stop_warmer();
    }
  }

  void accept_loop() {
    struct ExitNotifier {
      Impl* self;
      ~ExitNotifier() {
        {
          std::lock_guard<std::mutex> wlk(self->wait_mu);
          self->accept_exited = true;
        }
        self->wait_cv.notify_all();
      }
    } exit_notifier{this};

    while (!stop_requested.load(std::memory_order_acquire)) {
      struct pollfd pfds[2];
      pfds[0].fd = listen_fd;
      pfds[0].events = POLLIN;
      pfds[0].revents = 0;
      pfds[1].fd = wake_pipe[0];
      pfds[1].events = POLLIN;
      pfds[1].revents = 0;

      int pr = ::poll(pfds, 2, 500);
      if (pr < 0) {
        if (errno == EINTR) continue;
        break;
      }
      if (pr == 0) continue;
      if (pfds[1].revents & POLLIN) {
        break;
      }
      if (!(pfds[0].revents & POLLIN)) continue;

      struct sockaddr_storage peer {};
      socklen_t peer_len = sizeof(peer);
      int cfd = ::accept(listen_fd, reinterpret_cast<struct sockaddr*>(&peer), &peer_len);
      if (cfd < 0) {
        if (errno == EINTR || errno == EAGAIN) continue;
        if (stop_requested.load(std::memory_order_acquire)) break;
        continue;
      }

      int one = 1;
      ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
      ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

      struct timeval tv {};
      tv.tv_sec = 30;
      tv.tv_usec = 0;
      ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

      {
        std::lock_guard<std::mutex> lk(conn_mu);
        if (active_conns >= kMaxConcurrentConns) {
          send_error_response(cfd, 503, "too many concurrent connections", "server_error");
          ::close(cfd);
          continue;
        }
        ++active_conns;
      }

      std::thread([this, cfd]() {
        @autoreleasepool {
          handle_client(cfd);
        }
        ::close(cfd);
        {
          std::lock_guard<std::mutex> lk(conn_mu);
          --active_conns;
        }
        conn_cv.notify_all();
      }).detach();
    }
  }

  void handle_client(int fd) {
    HttpRequest req;
    int err_status = 400;
    std::string err;
    if (!read_http_request(fd, req, stop_requested, err_status, err)) {
      if (!stop_requested.load(std::memory_order_acquire)) {
        send_error_response(fd, err_status, err, "invalid_request_error");
      }
      return;
    }

    if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/engine/status")) {
      EngineStatus st;
      {
        std::lock_guard<std::mutex> lk(status_mu);
        st = status;
      }
      send_json_response(fd, 200, json::stringify(status_to_json(st)));
      return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
      handle_list_models(fd);
      return;
    }

    if (req.method == "POST" && req.path == "/v1/engine/load") {
      handle_engine_load(fd, req.body, false);
      return;
    }

    if (req.method == "POST" && req.path == "/v1/engine/autopilot") {
      handle_engine_load(fd, req.body, true);
      return;
    }

    if (req.method == "POST" && req.path == "/v1/engine/prune") {
      handle_prune_start(fd, req.body);
      return;
    }

    if ((req.method == "GET" && req.path == "/v1/engine/prune/status") ||
        (req.method == "DELETE" && req.path == "/v1/engine/prune")) {
      PruneJob snapshot;
      {
        std::lock_guard<std::mutex> lk(prune_mu);
        if (req.method == "DELETE" && prune_job.state == "running") {
          prune_cancel.store(true);
          prune_job.stage = "cancelling";
        }
        snapshot = prune_job;
      }
      send_json_response(fd, 200, json::stringify(snapshot.to_json()));
      return;
    }

    if (req.method == "POST" && req.path == "/v1/engine/unload") {
      handle_engine_unload(fd);
      return;
    }

    if (req.method == "POST" && req.path == "/v1/chat/completions") {
      handle_chat_completions(fd, req.body);
      return;
    }

    if (req.method == "POST" && req.path == "/v1/embeddings") {
      handle_embeddings(fd, req.body);
      return;
    }

    if (req.method == "OPTIONS") {
      send_str(fd,
               "HTTP/1.1 204 No Content\r\n"
               "Connection: close\r\n\r\n");
      return;
    }

    send_error_response(fd, 404, "unknown endpoint: " + req.method + " " + req.path,
                        "invalid_request_error");
  }

  void handle_list_models(int fd) {
    std::vector<LocalModelInfo> models;
    if (config.models_handler) {
      models = config.models_handler();
    } else {
#ifndef MD_SERVE_MOCK_ONLY
      models = list_local_gguf_models();
#endif
    }

    json::Value supported = json::Value::array();
    json::Value all_local = json::Value::array();
    for (const auto& m : models) {
      if (m.supported) {
        supported.arr.push_back(model_info_to_json(m));
      }
      all_local.arr.push_back(model_info_to_json(m));
    }

    json::Value root = json::Value::object();
    root.set("object", json::Value::string("list"));
    root.set("data", std::move(supported));
    root.set("all_local", std::move(all_local));
    send_json_response(fd, 200, json::stringify(root));
  }

  // Both endpoints update the defaults used by load_model_locked, including chat wakeups.
  void handle_engine_load(int fd, const std::string& body, bool autopilot) {
    json::Value parsed;
    std::string err;
    if (!json::parse(body, parsed, err) || !parsed.is_object()) {
      send_error_response(fd, 400, "expected JSON object", "invalid_request_error");
      return;
    }
    const auto* mv = parsed.get("model");
    const auto* mode = parsed.get("memory_mode");
    const auto* policy = parsed.get("soft_moe_policy");
    SoftMoePolicy parsed_policy = SoftMoePolicy::HYBRID;
    const auto* budget = parsed.get("memory_budget_bytes");
    const auto* profile = parsed.get("enable_expert_profile");
    const auto* reload = parsed.get("reload_if_loaded");
    const auto* idle_sec = parsed.get("idle_unload_sec");
    const auto* kv_mode = parsed.get("kv_mode");
    const auto* kv_quant = parsed.get("kv_quant");
    const auto* interval = parsed.get("kv_refresh_interval");
    const auto* persist = parsed.get("persist_prefix_disk");
    const auto* seq = parsed.get("max_seq_len");
    FlashKvMode parsed_mode;
    FlashKvQuant parsed_quant;
    if (!autopilot && (!mv || !mv->is_string() || mv->s.empty())) {
      send_error_response(fd, 400, "missing required string field: model", "invalid_request_error");
      return;
    }
    if ((mode && (!mode->is_string() || mode->s != expert_memory_mode_name(parse_expert_memory_mode(mode->s)))) ||
        (policy && (!policy->is_string() || !parse_soft_moe_policy(policy->s, parsed_policy))) ||
        (kv_mode && (!kv_mode->is_string() || !parse_flash_kv_mode(kv_mode->s, parsed_mode))) ||
        (kv_quant && (!kv_quant->is_string() || !parse_flash_kv_quant(kv_quant->s, parsed_quant))) ||
        (interval && (!interval->is_int() || interval->i < 1 || interval->i > 128)) ||
        (persist && !persist->is_bool()) ||
        (seq && (!seq->is_int() || (seq->i != 0 && seq->i < 256) || seq->i > 262144)) ||
        (budget && (!budget->is_int() || budget->i < 0)) ||
        (profile && !profile->is_bool()) || (reload && !reload->is_bool()) ||
        (idle_sec && (!idle_sec->is_int() || idle_sec->i < 0 || idle_sec->i > 86400 * 7))) {
      send_error_response(fd, 400, "invalid autopilot settings", "invalid_request_error");
      return;
    }

    std::unique_lock<std::mutex> lk(infer_mu);
    const bool load = !autopilot || (reload && reload->b && !active_model.empty());
    // Copy before unloading, which clears active_model.
    const std::string model = autopilot ? active_model : mv->s;
    uint32_t max_seq_len = autopilot ? active_max_seq_len : config.default_max_seq_len;
    bool enable_mtp = autopilot ? active_enable_mtp : config.default_enable_mtp;
    if (!autopilot) {
      if (const auto* ev = parsed.get("enable_mtp"); ev && ev->is_bool()) enable_mtp = ev->b;
    }
    const auto previous_seq = config.default_max_seq_len;
    if (seq) {
      max_seq_len = static_cast<uint32_t>(seq->i);
      if (autopilot) config.default_max_seq_len = max_seq_len;
    }
    if (kv_mode) config.kv_mode = flash_kv_mode_name(parsed_mode);
    if (kv_quant) config.kv_quant = flash_kv_quant_name(parsed_quant);
    if (interval) config.kv_refresh_interval = static_cast<uint32_t>(interval->i);
    if (persist) config.persist_prefix_disk = persist->b;
    if (mode) config.memory_mode = mode->s;
    if (policy) config.soft_moe_policy = soft_moe_policy_name(parsed_policy);
    if (budget) config.memory_budget_bytes = budget->i;
    if (profile) config.enable_expert_profile = profile->b;
    if (idle_sec) config.idle_unload_sec = static_cast<uint32_t>(idle_sec->i);
    if (load) {
      std::lock_guard<std::mutex> slk(status_mu);
      status.busy = true;
    }
    int http_status = 500;
    const bool ok = !load || load_model_locked(model, max_seq_len, enable_mtp, http_status, err);
    EngineStatus snapshot;
    {
      std::lock_guard<std::mutex> slk(status_mu);
      status.busy = false;
      if (ok) {
        publish_defaults();
      } else {
        config.default_max_seq_len = previous_seq;
        config.kv_mode = status.kv_mode;
        config.kv_quant = status.kv_quant;
        config.kv_refresh_interval = status.kv_refresh_interval;
        config.persist_prefix_disk = status.persist_prefix_disk;
        config.memory_mode = status.memory_mode;
        config.soft_moe_policy = status.soft_moe_policy;
        config.memory_budget_bytes = status.memory_budget_bytes;
        config.enable_expert_profile = status.enable_expert_profile;
        config.idle_unload_sec = status.idle_unload_sec;
      }
      snapshot = status;
    }
    lk.unlock();
    if (!ok) {
      send_error_response(fd, http_status, err, http_status == 500 ? "server_error" : "invalid_request_error");
      return;
    }
    send_json_response(fd, 200, json::stringify(status_to_json(snapshot)));
  }

  void handle_engine_unload(int fd) {
    {
      std::lock_guard<std::mutex> lk(infer_mu);
      unload_locked();
    }
    EngineStatus st;
    {
      std::lock_guard<std::mutex> lk(status_mu);
      st = status;
    }
    send_json_response(fd, 200, json::stringify(status_to_json(st)));
  }

  void handle_chat_completions(int fd, const std::string& body) {
    json::Value parsed;
    std::string err;
    if (!json::parse(body, parsed, err)) {
      send_error_response(fd, 400, "invalid JSON: " + err, "invalid_request_error");
      return;
    }
    ChatRequest req;
    if (!parse_chat_request(parsed, req, err)) {
      send_error_response(fd, 400, err, "invalid_request_error");
      return;
    }

    parsed = {};  // Release the base64 payload before queueing or loading weights.
    if (!req.images.empty() && config.chat_handler) {
      bool capable;
      {
        std::lock_guard<std::mutex> lk(status_mu);
        capable = status.loaded_model == req.model && status.vision_capable;
      }
      if (!capable) {
        send_error_response(fd, 400, kMediaError, "invalid_request_error");
        return;
      }
    }

    // Clear socket read timeout during generation so disconnect watcher uses poll cleanly.
    struct timeval no_to {};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &no_to, sizeof(no_to));

    // Pre-validate model path & GGUF architecture before committing SSE 200 OK headers so
    // missing models or unsupported architectures still return standard HTTP 404/400 JSON.
#ifndef MD_SERVE_MOCK_ONLY
    if (!config.chat_handler) {
      bool need_check = false;
      bool vision_capable = false;
      std::string loaded_arch;
      {
        std::lock_guard<std::mutex> slk(status_mu);
        need_check = (status.loaded_model != req.model);
        loaded_arch = status.arch;
        vision_capable = status.vision_capable;
      }
      if (!need_check && NativeEmbedEngine::is_supported_embed_arch(loaded_arch)) {
        send_error_response(
            fd, 400,
            "model '" + req.model + "' is an embedding model (arch '" + loaded_arch +
                "'); use /v1/embeddings",
            "invalid_request_error");
        return;
      }
      if (need_check) {
        std::string pre_arch, pre_blob, pre_err;
        if (!peek_gguf_arch(req.model, pre_arch, pre_blob, pre_err)) {
          send_error_response(fd, 404,
                              pre_err.empty() ? ("model not found: " + req.model) : pre_err,
                              "invalid_request_error");
          return;
        }
        if (NativeEmbedEngine::is_supported_embed_arch(pre_arch)) {
          send_error_response(
              fd, 400,
              "model '" + req.model + "' is an embedding model (arch '" + pre_arch +
                  "'); use /v1/embeddings",
              "invalid_request_error");
          return;
        }
        const bool is_qwen4 = (pre_arch == "qwen4exp");
        if (!req.images.empty() && is_qwen4) {
          GgufFile pre_g;
          std::string dim_err;
          const uint32_t pre_dim =
              pre_g.open(pre_blob, dim_err) ? uint32_t(pre_g.get_u64(pre_arch + ".embedding_length")) : 0u;
          vision_capable =
              (pre_dim == 2048u) && !compatible_projector(req.model, pre_blob, pre_dim).empty();
        }
        const bool is_std_llm = (pre_arch == "llama" || pre_arch == "qwen2" || pre_arch == "qwen3" ||
                                 pre_arch == "qwen3moe" || pre_arch == "qwen2moe");
        if (!is_qwen4 && !is_std_llm) {
          send_error_response(
              fd, 400,
              "unsupported GGUF architecture '" + pre_arch + "' for model '" + req.model + "'",
              "invalid_request_error");
          return;
        }
      }
      if (!req.images.empty() && !vision_capable) {
        send_error_response(fd, 400, kMediaError, "invalid_request_error");
        return;
      }
    }
#endif

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const uint64_t seq = req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::string comp_id =
        "chatcmpl-md-" + std::to_string(created) + "-" + std::to_string(seq);

    auto cancel_flag = std::make_shared<std::atomic<bool>>(false);
    std::mutex sse_mu;
    auto send_safe = [&](std::string_view sv) -> bool {
      std::lock_guard<std::mutex> lk(sse_mu);
      return send_str(fd, sv);
    };

    // Instant <20ms client disconnect detection thread (active through queue, load, prefill & decode).
    std::atomic<bool> watch_done{false};
    std::thread watcher([this, fd, cancel_flag, &watch_done]() {
      while (!watch_done.load(std::memory_order_acquire) &&
             !cancel_flag->load(std::memory_order_acquire)) {
        if (stop_requested.load(std::memory_order_acquire)) {
          cancel_flag->store(true, std::memory_order_release);
          break;
        }
        struct pollfd pfd {};
        pfd.fd = fd;
        pfd.events = POLLIN | POLLHUP | POLLERR;
        pfd.revents = 0;
        int pr = ::poll(&pfd, 1, 15);
        if (pr > 0) {
          if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) {
            cancel_flag->store(true, std::memory_order_release);
            break;
          }
          if (pfd.revents & POLLIN) {
            char peek_b = 0;
            ssize_t r = ::recv(fd, &peek_b, 1, MSG_PEEK | MSG_DONTWAIT);
            if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) {
              cancel_flag->store(true, std::memory_order_release);
              break;
            }
          }
        } else if (pr < 0 && errno != EINTR) {
          cancel_flag->store(true, std::memory_order_release);
          break;
        }
      }
    });
    struct WatcherGuard {
      std::atomic<bool>& done;
      std::thread& th;
      ~WatcherGuard() {
        done.store(true, std::memory_order_release);
        if (th.joinable()) th.join();
      }
    } watcher_guard{watch_done, watcher};

    struct StageHeartbeat {
      std::atomic<bool> done{false};
      std::thread th;
      void start(bool enabled, std::function<bool(int64_t)> tick_fn, int interval_ms = 1000) {
        if (!enabled) return;
        const int ticks = std::max(1, interval_ms / 50);
        th = std::thread([this, fn = std::move(tick_fn), ticks]() {
          auto t0 = std::chrono::steady_clock::now();
          while (!done.load(std::memory_order_acquire)) {
            for (int i = 0; i < ticks && !done.load(std::memory_order_acquire); ++i) {
              std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (done.load(std::memory_order_acquire)) break;
            int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
            if (!fn(ms)) break;
          }
        });
      }
      void stop() {
        done.store(true, std::memory_order_release);
        if (th.joinable()) th.join();
      }
      ~StageHeartbeat() { stop(); }
    };

    if (req.stream) {
      static constexpr std::string_view kSseHeaders =
          "HTTP/1.1 200 OK\r\n"
          "Content-Type: text/event-stream; charset=utf-8\r\n"
          "Cache-Control: no-store\r\n"
          "Connection: close\r\n\r\n";
      if (!send_safe(kSseHeaders) ||
          !send_safe(build_sse_delta_chunk(comp_id, created, req.model, "role", "assistant"))) {
        cancel_flag->store(true, std::memory_order_release);
        return;
      }
    }

    std::unique_lock<std::mutex> infer_lk(infer_mu, std::try_to_lock);
    if (!infer_lk.owns_lock()) {
      if (req.stream) {
        send_safe(build_sse_stage_chunk(comp_id, created, req.model, "queued", 0, 0));
      }
      infer_lk.lock();
    }
    if (cancel_flag->load(std::memory_order_acquire)) {
      return;
    }

    {
      std::lock_guard<std::mutex> clk(cancel_mu);
      active_cancel = cancel_flag;
    }
    struct CancelGuard {
      Impl* self;
      ~CancelGuard() {
        std::lock_guard<std::mutex> clk(self->cancel_mu);
        self->active_cancel.reset();
      }
    } cancel_guard{this};

    // Auto-load model if using real engine and requested model is not resident.
    if (!config.chat_handler) {
      if (active_model != req.model) {
        {
          std::lock_guard<std::mutex> slk(status_mu);
          status.busy = true;
        }
        StageHeartbeat load_hb;
        if (req.stream) {
          auto read_load_meta = [&]() -> StageLoadMeta {
            std::lock_guard<std::mutex> slk(status_mu);
            return StageLoadMeta{
                status.warm_done_bytes,
                status.warm_total_bytes,
                status.warm_bps,
                status.external_volume,
                status.load_subphase,
                status.load_done_layers,
                status.load_total_layers,
            };
          };
          send_safe(build_sse_stage_chunk(comp_id, created, req.model, "loading", 0, 0,
                                          read_load_meta()));
          load_hb.start(
              true,
              [&](int64_t ms) -> bool {
                if (cancel_flag->load(std::memory_order_acquire)) return false;
                return send_safe(build_sse_stage_chunk(comp_id, created, req.model, "loading", ms,
                                                       0, read_load_meta()));
              },
              350);
        }
        int load_http_status = 500;
        std::string load_err;
        bool ok = load_model_locked(req.model, config.default_max_seq_len,
                                    config.default_enable_mtp, load_http_status, load_err,
                                    cancel_flag.get());
        load_hb.stop();
        if (!ok) {
          {
            std::lock_guard<std::mutex> slk(status_mu);
            status.busy = false;
          }
          if (cancel_flag->load(std::memory_order_acquire)) {
            return;
          }
          if (req.stream) {
            send_safe(build_sse_error_chunk(load_err.empty() ? "model load failed" : load_err));
          } else {
            send_error_response(fd, load_http_status, load_err,
                                load_http_status == 500 ? "server_error" : "invalid_request_error");
          }
          return;
        }
      }
    }

#ifndef MD_SERVE_MOCK_ONLY
    trim_if_pending();
#endif
    // Mark engine busy with RAII restore + deferred critical memory unload check.
    {
      std::lock_guard<std::mutex> slk(status_mu);
      status.busy = true;
    }
    struct BusyGuard {
      Impl* self;
      ~BusyGuard() {
        self->touch_activity();
        if (self->pending_critical_unload.exchange(false, std::memory_order_acq_rel)) {
          self->unload_locked();
        }
#ifndef MD_SERVE_MOCK_ONLY
        self->trim_if_pending();
#endif
        std::lock_guard<std::mutex> slk(self->status_mu);
        self->status.busy = false;
      }
    } busy_guard{this};
    touch_activity();

    bool prompt_starts_in_think = false;
    std::unique_ptr<ThinkStreamSplitter> splitter;
    Utf8StreamBuffer utf8_reasoning;
    Utf8StreamBuffer utf8_content;
    StopSequenceFilter stop_filter(req.stop);
    const bool tools_active = !req.tools.empty() && req.tool_choice != "none";
    std::unique_ptr<ToolCallStreamParser> tool_parser =
        tools_active ? std::make_unique<ToolCallStreamParser>(req.tools, seq) : nullptr;
    std::string full_reasoning;
    std::string full_content;
    std::vector<ParsedToolCall> collected_tool_calls;
    size_t emitted_tool_calls = 0;
    bool hit_stop = false;
    uint64_t updated_state_kv_bytes = 0;

    auto emit_reasoning = [&](const std::string& text) -> bool {
      if (text.empty()) return true;
      if (req.stream) {
        if (!send_safe(build_sse_delta_chunk(comp_id, created, req.model,
                                             "reasoning_content", text))) {
          cancel_flag->store(true, std::memory_order_release);
          return false;
        }
      } else {
        full_reasoning.append(text);
      }
      return true;
    };

    auto emit_plain_content = [&](const std::string& text) -> bool {
      if (text.empty()) return true;
      if (req.stream) {
        if (!send_safe(build_sse_delta_chunk(comp_id, created, req.model, "content", text))) {
          cancel_flag->store(true, std::memory_order_release);
          return false;
        }
      } else {
        full_content.append(text);
      }
      return true;
    };

    auto emit_tool_call = [&](const ParsedToolCall& tc) -> bool {
      const size_t tc_idx = emitted_tool_calls++;
      if (req.stream) {
        if (!send_safe(build_sse_tool_call_chunk(comp_id, created, req.model, tc_idx, tc))) {
          cancel_flag->store(true, std::memory_order_release);
          return false;
        }
      } else {
        collected_tool_calls.push_back(tc);
      }
      return true;
    };

    auto emit_after_stop = [&](const std::string& text) -> bool {
      if (text.empty()) return true;
      if (!tool_parser) {
        return emit_plain_content(text);
      }
      ToolCallStreamDelta tcd = tool_parser->feed(text);
      if (!tcd.content.empty() && !emit_plain_content(tcd.content)) return false;
      for (const auto& tc : tcd.tool_calls) {
        if (!emit_tool_call(tc)) return false;
      }
      return true;
    };

    auto emit_content = [&](const std::string& text) -> bool {
      if (text.empty()) return true;
      std::string safe_out;
      bool matched = stop_filter.feed(text, safe_out);
      if (!safe_out.empty() && !emit_after_stop(safe_out)) {
        return false;
      }
      if (matched) {
        hit_stop = true;
        return false;
      }
      return true;
    };

    std::atomic<bool> first_piece_seen{false};
    auto on_raw_piece = [&](const std::string& piece) -> bool {
      first_piece_seen.store(true, std::memory_order_release);
      if (cancel_flag->load(std::memory_order_acquire)) return false;
      if (!splitter) {
        splitter = std::make_unique<ThinkStreamSplitter>(prompt_starts_in_think);
      }
      SplitDelta delta = splitter->feed(piece);
      if (!delta.reasoning.empty()) {
        std::string r_u8 = utf8_reasoning.push(delta.reasoning);
        if (!emit_reasoning(r_u8)) return false;
      }
      if (!delta.content.empty()) {
        std::string c_u8 = utf8_content.push(delta.content);
        if (!emit_content(c_u8)) return false;
      }
      return !cancel_flag->load(std::memory_order_acquire);
    };

    ChatCompletionStats stats;
    std::string gen_err;
    bool gen_ok = false;

    auto vision_error = [&](int code, const std::string& message) {
      if (req.stream) send_safe(build_sse_error_chunk(message));
      else send_error_response(fd, code, message, code == 400 ? "invalid_request_error" : "server_error");
    };
    if (!req.images.empty()) {
      // The resident model may have changed while waiting for infer_mu.
      bool capable = active_model == req.model;
#ifndef MD_SERVE_MOCK_ONLY
      if (!config.chat_handler) capable = capable && qwen4 && !active_mmproj_path.empty();
#endif
      if (config.chat_handler) {
        std::lock_guard<std::mutex> lk(status_mu);
        capable = capable && status.vision_capable;
      }
      if (!capable) return vision_error(400, kMediaError);
      stats.image_count = static_cast<uint32_t>(req.images.size());
      if (req.stream && !send_safe(build_sse_stage_chunk(comp_id, created, req.model, "vision_encode", 0, 0)))
        return;
    }

    if (config.chat_handler) {
      gen_ok = config.chat_handler(req, *cancel_flag, prompt_starts_in_think, on_raw_piece,
                                   stats, gen_err);
    } else {
#ifdef MD_SERVE_MOCK_ONLY
      gen_err = "native Metal engine disabled in MD_SERVE_MOCK_ONLY build";
      gen_ok = false;
#else
      ChatFormatOptions fmt_opts;
      fmt_opts.arch = active_arch;
      fmt_opts.reasoning_effort = req.reasoning_effort;
      fmt_opts.enable_thinking = req.enable_thinking;
      fmt_opts.add_generation_prompt = true;
      fmt_opts.tool_choice = req.tool_choice;
      fmt_opts.tools_json.reserve(req.tools.size());
      for (const auto& td : req.tools) {
        fmt_opts.tools_json.push_back(td.normalized_json);
      }

      if (qwen4) {
        // Keep the backing storage alive through synchronous prefill and generation.
        std::vector<VisionEmbedding> features(req.images.size());
        if (!features.empty()) {
          if (cancel_flag->load()) return;
          if (!load_vision_locked(gen_err)) return vision_error(500, "vision projector load failed");
          VisionEncodeOptions opts;
          opts.max_image_tokens = req.max_image_tokens;
          const uint32_t llm_dim = qwen4->hidden_dim();
          for (size_t i = 0; i < features.size(); ++i) {
            if (cancel_flag->load()) return;
            auto& feature = features[i];
            const auto& bytes = req.images[i];
            if (!vision_proj->encode_image_bytes(bytes.data(), bytes.size(), opts, feature, gen_err))
              return vision_error(400, gen_err.empty() ? "image encoding failed" : gen_err);
            const uint64_t count = uint64_t(feature.nx) * feature.ny;
            if (!count || count > 2116 || !feature.image_hash || !llm_dim ||
                feature.embeddings.size() != count * llm_dim)
              return vision_error(500, "invalid vision embedding");
            fmt_opts.image_token_counts.push_back(feature.num_tokens());
            stats.image_tokens += feature.num_tokens();
            stats.vision_ms += feature.decode_resize_ms + feature.vit_gpu_ms;
          }
          refresh_expert_status();
          if (cancel_flag->load()) return;
        }
        FormattedChatPrompt prompt = qwen4->tokenizer().encode_chat_messages(req.messages, fmt_opts);
        prompt_starts_in_think = prompt.prompt_starts_in_think;

        Qwen4GenerateParams gp;
        if (prompt.image_spans.size() != features.size())
          return vision_error(500, "image count does not match prompt");
        for (const auto& span : prompt.image_spans) {
          if (span.image_index >= features.size() || span.num_tokens != features[span.image_index].num_tokens())
            return vision_error(500, "invalid prompt image span");
          const auto& feature = features[span.image_index];
          gp.vision_spans.push_back({span.start_token_pos, feature.nx, feature.ny,
                                     feature.image_hash, feature.embeddings.data()});
        }
        const uint32_t prompt_tok_cnt = static_cast<uint32_t>(prompt.token_ids.size());
        const uint32_t seq_cap = active_max_seq_len > 0u ? active_max_seq_len : 32768u;
        const uint32_t rem_ctx = (seq_cap > prompt_tok_cnt + 2u) ? (seq_cap - prompt_tok_cnt - 2u) : 1u;
        const uint32_t eff_max_tokens =
            req.has_explicit_max_tokens ? std::min<uint32_t>(req.max_tokens, rem_ctx) : rem_ctx;

        uint32_t think_budget = 0u;
        if (prompt_starts_in_think && !req.has_explicit_max_tokens && eff_max_tokens >= 1024u) {
          think_budget = std::min<uint32_t>(6144u, (eff_max_tokens * 2u) / 3u);
          if (const char* tb_env = std::getenv("MAKO_THINK_BUDGET"); tb_env && tb_env[0] != '\0') {
            char* endp = nullptr;
            long v = std::strtol(tb_env, &endp, 10);
            if (endp && *endp == '\0' && v >= 64 && v <= 32768) {
              think_budget = std::min<uint32_t>(static_cast<uint32_t>(v), eff_max_tokens - 64u);
            }
          }
        }

        gp.max_tokens = eff_max_tokens;
        gp.temperature = req.temperature;
        gp.top_k = req.top_k;
        gp.top_p = req.top_p;
        gp.repeat_penalty = req.repeat_penalty;
        gp.seed = req.seed;
        gp.checkpoint_pos = prompt.prefix_checkpoint_pos;
        gp.reuse_prefix_cache = true;
        gp.cancel_flag = cancel_flag.get();

        const double io_wait_before =
            (qwen4->stats().external_volume && qwen4->expert_cache_stats().active)
                ? qwen4->expert_cache_stats().io_wait_ms
                : 0.0;

        std::atomic<uint32_t> prefill_done{0};
        std::atomic<uint32_t> prefill_cached{0};
        auto prefill_t0 = std::chrono::steady_clock::now();
        auto last_prefill_push = prefill_t0 - std::chrono::milliseconds(200);
        if (req.stream) {
          gp.prefill_cb = [&](uint32_t done, uint32_t total, uint32_t cached) {
            prefill_done.store(done, std::memory_order_release);
            prefill_cached.store(cached, std::memory_order_release);
            if (first_piece_seen.load(std::memory_order_acquire) ||
                cancel_flag->load(std::memory_order_acquire)) {
              return;
            }
            auto now = std::chrono::steady_clock::now();
            if (done == total ||
                std::chrono::duration_cast<std::chrono::milliseconds>(now - last_prefill_push).count() >= 120) {
              last_prefill_push = now;
              int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - prefill_t0).count();
              send_safe(build_sse_stage_chunk(comp_id, created, req.model, "prefill", ms, prompt_tok_cnt,
                                              {}, done, cached));
            }
          };
        }
        StageHeartbeat prefill_hb;
        if (req.stream) {
          send_safe(build_sse_stage_chunk(comp_id, created, req.model, "prefill", 0, prompt_tok_cnt));
          prefill_hb.start(true, [&](int64_t ms) -> bool {
            if (first_piece_seen.load(std::memory_order_acquire) ||
                cancel_flag->load(std::memory_order_acquire)) {
              return false;
            }
            return send_safe(build_sse_stage_chunk(comp_id, created, req.model, "prefill", ms, prompt_tok_cnt,
                                                   {}, prefill_done.load(std::memory_order_acquire),
                                                   prefill_cached.load(std::memory_order_acquire)));
          });
        }

        std::vector<int32_t> gen_ids;
        if (think_budget > 0u) gen_ids.reserve(std::min<uint32_t>(think_budget + 16u, 8192u));
        TokenLoopDetector loop_det;
        bool force_close_think = false;
        Qwen4Stats qst;
        gen_ok = qwen4->generate(
            prompt.token_ids, gp,
            [&](int32_t token_id, const std::string& text) -> bool {
              if (prompt_starts_in_think) gen_ids.push_back(token_id);
              const bool in_think_before = !splitter || splitter->in_think();
              if (!on_raw_piece(text)) return false;
              const bool still_in_think = splitter && splitter->in_think();
              const bool loop_now = loop_det.observe(token_id, text);
              if (prompt_starts_in_think && in_think_before && still_in_think &&
                  eff_max_tokens > gen_ids.size() + 64u &&
                  (loop_now || (think_budget > 0u && gen_ids.size() >= think_budget))) {
                force_close_think = true;
                return false;
              }
              if (loop_now) {
                stats.loop_terminated = true;
                return false;
              }
              return true;
            },
            qst, gen_err);
        prefill_hb.stop();

        // Phase 2 graceful think-close: inject "\n</think>\n\n" onto the KV-cached prefix so the model
        // writes a complete final answer instead of terminating with empty content.
        if (gen_ok && !qst.cancelled && !hit_stop && !cancel_flag->load() && force_close_think) {
          const std::string bridge = "\n</think>\n\n";
          std::vector<int32_t> bridge_ids = qwen4->tokenizer().encode(bridge, false, true);
          if (!bridge_ids.empty() && on_raw_piece(bridge)) {
            stats.think_budget_closed = true;
            std::vector<int32_t> cont_ids;
            cont_ids.reserve(prompt.token_ids.size() + gen_ids.size() + bridge_ids.size());
            cont_ids.insert(cont_ids.end(), prompt.token_ids.begin(), prompt.token_ids.end());
            cont_ids.insert(cont_ids.end(), gen_ids.begin(), gen_ids.end());
            cont_ids.insert(cont_ids.end(), bridge_ids.begin(), bridge_ids.end());
            const uint32_t used_with_bridge =
                static_cast<uint32_t>(gen_ids.size() + bridge_ids.size());
            if (eff_max_tokens > used_with_bridge) {
              Qwen4GenerateParams gp2 = gp;
              gp2.max_tokens = eff_max_tokens - used_with_bridge;
              gp2.prefill_cb = nullptr;
              gp2.checkpoint_pos = 0;
              TokenLoopDetector loop_det2;
              Qwen4Stats qst2;
              gen_ok = qwen4->generate(
                  cont_ids, gp2,
                  [&](int32_t token_id, const std::string& text) -> bool {
                    if (!on_raw_piece(text)) return false;
                    if (loop_det2.observe(token_id, text)) {
                      stats.loop_terminated = true;
                      return false;
                    }
                    return true;
                  },
                  qst2, gen_err);
              qst.generated_tokens += qst2.generated_tokens;
              qst.decode_ms += qst2.prefill_ms + qst2.decode_ms;
              qst.mtp_drafted += qst2.mtp_drafted;
              qst.mtp_accepted += qst2.mtp_accepted;
              qst.dflash_drafted += qst2.dflash_drafted;
              qst.dflash_accepted += qst2.dflash_accepted;
              qst.ngram_drafted += qst2.ngram_drafted;
              qst.ngram_accepted += qst2.ngram_accepted;
              qst.spec_cycles += qst2.spec_cycles;
              qst.cancelled = qst.cancelled || qst2.cancelled;
            }
          }
        }

        const bool dflash_on = qst.dflash_enabled;
        const bool mtp_on = qst.mtp_enabled || qwen4->stats().mtp_enabled;
        stats.prompt_tokens = qst.prompt_tokens;
        stats.cached_prefix_tokens = qst.cached_prefix_tokens;
        stats.generated_tokens = qst.generated_tokens;
        stats.prefill_ms = qst.prefill_ms;
        stats.decode_ms = qst.decode_ms;
        stats.ttft_ms = qst.ttft_ms;
        stats.prefill_tps = qst.prefill_tps();
        stats.decode_tps = qst.decode_tps();
        stats.mtp_accept_rate = qst.mtp_accept_rate();
        stats.dflash_enabled = dflash_on;
        stats.spec_mode = compute_spec_mode(dflash_on, active_enable_ngram, mtp_on);
        stats.mean_accept_len = qst.mean_accept_len();
        stats.draft_accept_rate = qst.draft_accept_rate();
        stats.dflash_drafted = qst.dflash_drafted;
        stats.dflash_accepted = qst.dflash_accepted;
        stats.ngram_drafted = qst.ngram_drafted;
        stats.ngram_accepted = qst.ngram_accepted;
        stats.cancelled = qst.cancelled;
        stats.hit_max_tokens =
            (!hit_stop && !qst.cancelled && !stats.loop_terminated && qst.generated_tokens >= eff_max_tokens);
        if (qwen4->stats().external_volume && qwen4->expert_cache_stats().active) {
          stats.external_io_wait_ms =
              std::max(0.0, qwen4->expert_cache_stats().io_wait_ms - io_wait_before);
        }
        updated_state_kv_bytes = qwen4->stats().state_kv_bytes;
      } else if (llm) {
        FormattedChatPrompt prompt = llm->tokenizer().encode_chat_messages(req.messages, fmt_opts);
        prompt_starts_in_think = prompt.prompt_starts_in_think;

        const uint32_t prompt_tok_cnt = static_cast<uint32_t>(prompt.token_ids.size());
        const uint32_t seq_cap = active_max_seq_len > 0u ? active_max_seq_len : 32768u;
        const uint32_t rem_ctx = (seq_cap > prompt_tok_cnt + 1u) ? (seq_cap - prompt_tok_cnt - 1u) : 1u;
        const uint32_t eff_max_tokens =
            req.has_explicit_max_tokens ? std::min<uint32_t>(req.max_tokens, rem_ctx) : rem_ctx;

        LlmGenerateParams gp;
        gp.max_tokens = eff_max_tokens;
        gp.temperature = req.temperature;
        gp.top_k = req.top_k;
        gp.top_p = req.top_p;
        gp.repeat_penalty = req.repeat_penalty;
        gp.seed = req.seed;
        gp.cancel_flag = cancel_flag.get();

        std::atomic<uint32_t> prefill_done{0};
        std::atomic<uint32_t> prefill_cached{0};
        auto prefill_t0 = std::chrono::steady_clock::now();
        auto last_prefill_push = prefill_t0 - std::chrono::milliseconds(200);
        if (req.stream) {
          gp.prefill_cb = [&](uint32_t done, uint32_t total, uint32_t cached) {
            prefill_done.store(done, std::memory_order_release);
            prefill_cached.store(cached, std::memory_order_release);
            if (first_piece_seen.load(std::memory_order_acquire) ||
                cancel_flag->load(std::memory_order_acquire)) {
              return;
            }
            auto now = std::chrono::steady_clock::now();
            if (done == total ||
                std::chrono::duration_cast<std::chrono::milliseconds>(now - last_prefill_push).count() >= 120) {
              last_prefill_push = now;
              int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - prefill_t0).count();
              send_safe(build_sse_stage_chunk(comp_id, created, req.model, "prefill", ms, prompt_tok_cnt,
                                              {}, done, cached));
            }
          };
        }
        StageHeartbeat prefill_hb;
        if (req.stream) {
          send_safe(build_sse_stage_chunk(comp_id, created, req.model, "prefill", 0, prompt_tok_cnt));
          prefill_hb.start(true, [&](int64_t ms) -> bool {
            if (first_piece_seen.load(std::memory_order_acquire) ||
                cancel_flag->load(std::memory_order_acquire)) {
              return false;
            }
            return send_safe(build_sse_stage_chunk(comp_id, created, req.model, "prefill", ms, prompt_tok_cnt,
                                                   {}, prefill_done.load(std::memory_order_acquire),
                                                   prefill_cached.load(std::memory_order_acquire)));
          });
        }

        TokenLoopDetector loop_det;
        LlmStats lst;
        gen_ok = llm->generate(
            prompt.token_ids, gp,
            [&](int32_t token_id, const std::string& text) -> bool {
              if (!on_raw_piece(text)) return false;
              if (loop_det.observe(token_id, text)) {
                stats.loop_terminated = true;
                return false;
              }
              return true;
            },
            lst, gen_err);
        prefill_hb.stop();

        stats.prompt_tokens = lst.prompt_tokens;
        stats.cached_prefix_tokens = lst.cached_prefix_tokens;
        stats.generated_tokens = lst.generated_tokens;
        stats.prefill_ms = lst.prefill_ms;
        stats.decode_ms = lst.decode_ms;
        stats.ttft_ms = lst.ttft_ms;
        stats.prefill_tps = lst.prefill_tps();
        stats.decode_tps = lst.decode_tps();
        stats.mtp_accept_rate = 0.0;
        stats.dflash_enabled = false;
        stats.spec_mode = "none";
        stats.mean_accept_len = 0.0;
        stats.draft_accept_rate = 0.0;
        stats.cancelled = lst.cancelled;
        stats.hit_max_tokens =
            (!hit_stop && !lst.cancelled && !stats.loop_terminated && lst.generated_tokens >= eff_max_tokens);
      } else {
        gen_err = "no model loaded";
        gen_ok = false;
      }
#endif
    }

#ifndef MD_SERVE_MOCK_ONLY
    refresh_expert_status();
#endif
    // Record latest engine stats even on partial/cancelled runs if any work happened.
    if (stats.prompt_tokens > 0 || stats.generated_tokens > 0 || stats.image_count > 0) {
      std::lock_guard<std::mutex> slk(status_mu);
      status.last_stats.image_count = stats.image_count;
      status.last_stats.image_tokens = stats.image_tokens;
      status.last_stats.vision_ms = stats.vision_ms;
      status.last_stats.external_io_wait_ms = stats.external_io_wait_ms;
      status.last_stats.loop_terminated = stats.loop_terminated;
      status.last_stats.think_budget_closed = stats.think_budget_closed;
      status.last_stats.prompt_tokens = stats.prompt_tokens;
      status.last_stats.cached_prefix_tokens = stats.cached_prefix_tokens;
      status.last_stats.generated_tokens = stats.generated_tokens;
      status.last_stats.prefill_ms = stats.prefill_ms;
      status.last_stats.decode_ms = stats.decode_ms;
      status.last_stats.ttft_ms = stats.ttft_ms;
      status.last_stats.prefill_tps = stats.prefill_tps;
      status.last_stats.decode_tps = stats.decode_tps;
      status.last_stats.mtp_accept_rate = stats.mtp_accept_rate;
      status.last_stats.mean_accept_len = stats.mean_accept_len;
      status.last_stats.draft_accept_rate = stats.draft_accept_rate;
      status.last_stats.dflash_drafted = stats.dflash_drafted;
      status.last_stats.dflash_accepted = stats.dflash_accepted;
      status.last_stats.ngram_drafted = stats.ngram_drafted;
      status.last_stats.ngram_accepted = stats.ngram_accepted;
      status.mean_accept_len = stats.mean_accept_len;
      status.draft_accept_rate = stats.draft_accept_rate;
      if (!stats.spec_mode.empty()) {
        status.dflash_enabled = stats.dflash_enabled;
        status.spec_mode = stats.spec_mode;
      }
      if (updated_state_kv_bytes > 0) {
        status.state_kv_bytes = updated_state_kv_bytes;
      }
    }

    if (cancel_flag->load(std::memory_order_acquire) || stats.cancelled) {
      return;
    }

    if (!gen_ok && !hit_stop) {
      if (!req.stream) {
        send_error_response(fd, 500, gen_err.empty() ? "generation failed" : gen_err,
                            "server_error");
      } else {
        send_safe(build_sse_error_chunk(gen_err.empty() ? "generation failed" : gen_err));
      }
      return;
    }

    // Flush buffered partial tags / UTF-8 / stop-sequence suffix.
    if (splitter) {
      SplitDelta tail = splitter->flush();
      if (!tail.reasoning.empty()) {
        std::string r_u8 = utf8_reasoning.push(tail.reasoning);
        if (!emit_reasoning(r_u8)) return;
      }
      if (!tail.content.empty() && !hit_stop) {
        std::string c_u8 = utf8_content.push(tail.content);
        emit_content(c_u8);
      }
    }
    if (!emit_reasoning(utf8_reasoning.flush())) return;
    if (!hit_stop) {
      std::string c_rem = utf8_content.flush();
      if (!c_rem.empty()) {
        emit_content(c_rem);
      }
      std::string stop_rem = stop_filter.flush();
      if (!stop_rem.empty()) {
        if (!emit_after_stop(stop_rem)) {
          return;
        }
      }
    }
    if (tool_parser) {
      ToolCallStreamDelta tail_tc = tool_parser->flush();
      if (!tail_tc.content.empty() && !emit_plain_content(tail_tc.content)) {
        return;
      }
      for (const auto& tc : tail_tc.tool_calls) {
        if (!emit_tool_call(tc)) return;
      }
    }

    const std::string finish_reason =
        (emitted_tool_calls > 0)
            ? "tool_calls"
            : ((!hit_stop && !stats.loop_terminated &&
                (stats.hit_max_tokens ||
                 (req.has_explicit_max_tokens && stats.generated_tokens >= req.max_tokens)))
                   ? "length"
                   : "stop");

    if (req.stream) {
      if (!send_safe(build_sse_final_chunk(comp_id, created, req.model, finish_reason, stats,
                                           req.include_usage))) {
        return;
      }
      send_safe("data: [DONE]\n\n");
      return;
    }

    json::Value msg = json::Value::object();
    msg.set("role", json::Value::string("assistant"));
    if (!collected_tool_calls.empty()) {
      if (full_content.empty()) {
        msg.set("content", json::Value::null());
      } else {
        msg.set("content", json::Value::string(full_content));
      }
      json::Value tc_arr = json::Value::array();
      for (const auto& tc : collected_tool_calls) {
        json::Value fn = json::Value::object();
        fn.set("name", json::Value::string(tc.name));
        fn.set("arguments", json::Value::string(tc.arguments_json));
        json::Value tc_obj = json::Value::object();
        tc_obj.set("id", json::Value::string(tc.id));
        tc_obj.set("type", json::Value::string("function"));
        tc_obj.set("function", std::move(fn));
        tc_arr.arr.push_back(std::move(tc_obj));
      }
      msg.set("tool_calls", std::move(tc_arr));
    } else {
      msg.set("content", json::Value::string(full_content));
    }
    if (!full_reasoning.empty()) {
      msg.set("reasoning_content", json::Value::string(full_reasoning));
    }

    json::Value choice = json::Value::object();
    choice.set("index", json::Value::integer(0));
    choice.set("message", std::move(msg));
    choice.set("finish_reason", json::Value::string(finish_reason));

    json::Value choices = json::Value::array();
    choices.arr.push_back(std::move(choice));

    json::Value resp = json::Value::object();
    resp.set("id", json::Value::string(comp_id));
    resp.set("object", json::Value::string("chat.completion"));
    resp.set("created", json::Value::integer(created));
    resp.set("model", json::Value::string(req.model));
    resp.set("choices", std::move(choices));
    resp.set("usage", build_usage_json(stats));
    resp.set("x_mako_native", build_native_ext_json(stats));

    send_json_response(fd, 200, json::stringify(resp));
  }

  void handle_embeddings(int fd, const std::string& body) {
    json::Value parsed;
    std::string err;
    if (!json::parse(body, parsed, err)) {
      send_error_response(fd, 400, "invalid JSON: " + err, "invalid_request_error");
      return;
    }
    EmbedRequest req;
    if (!parse_embed_request(parsed, req, err)) {
      send_error_response(fd, 400, err, "invalid_request_error");
      return;
    }

    std::unique_lock<std::mutex> infer_lk(infer_mu);
    {
      std::lock_guard<std::mutex> slk(status_mu);
      status.busy = true;
    }
    struct EmbedBusyGuard {
      Impl* self;
      ~EmbedBusyGuard() {
        self->touch_activity();
        if (self->pending_critical_unload.exchange(false, std::memory_order_acq_rel)) {
          self->unload_locked();
        }
        std::lock_guard<std::mutex> slk(self->status_mu);
        self->status.busy = false;
      }
    } busy_guard{this};
    touch_activity();

    std::vector<EmbedResponseItem> items;
    int http_status = 500;
    bool ok = false;

    if (config.embed_handler) {
      ok = config.embed_handler(req, items, http_status, err);
    } else {
#ifdef MD_SERVE_MOCK_ONLY
      http_status = 500;
      err = "native Metal engine disabled in MD_SERVE_MOCK_ONLY build";
      ok = false;
#else
      if (active_model != req.model) {
        std::string pre_arch, pre_blob, pre_err;
        if (!peek_gguf_arch(req.model, pre_arch, pre_blob, pre_err)) {
          infer_lk.unlock();
          send_error_response(fd, 404,
                              pre_err.empty() ? ("model not found: " + req.model) : pre_err,
                              "invalid_request_error");
          return;
        }
        const bool can_embed =
            NativeEmbedEngine::is_supported_embed_arch(pre_arch) ||
            pre_arch == "llama" || pre_arch == "qwen2" || pre_arch == "qwen3" ||
            pre_arch == "qwen3moe" || pre_arch == "qwen2moe";
        if (!can_embed) {
          infer_lk.unlock();
          send_error_response(
              fd, 400,
              "model '" + req.model + "' (arch '" + pre_arch +
                  "') does not support /v1/embeddings",
              "invalid_request_error");
          return;
        }
        if (!load_model_locked(req.model, config.default_max_seq_len, config.default_enable_mtp,
                               http_status, err)) {
          infer_lk.unlock();
          send_error_response(fd, http_status, err,
                              http_status == 500 ? "server_error" : "invalid_request_error");
          return;
        }
      }

      if (embed_eng) {
        items.reserve(req.inputs.size());
        ok = true;
        for (const auto& text : req.inputs) {
          EmbedResult res = embed_eng->embed(text, /*normalize=*/req.dimensions <= 0);
          if (!res.ok()) {
            ok = false;
            http_status = 500;
            err = res.error.empty() ? "embedding failed" : res.error;
            break;
          }
          items.push_back(EmbedResponseItem{std::move(res.embedding), res.prompt_tokens});
        }
      } else if (llm) {
        items.reserve(req.inputs.size());
        ok = true;
        for (const auto& text : req.inputs) {
          EmbedResponseItem item;
          if (!llm->embed(text, &item.embedding, &item.prompt_tokens, &err,
                          /*normalize=*/req.dimensions <= 0)) {
            ok = false;
            http_status = 500;
            if (err.empty()) err = "embedding failed";
            break;
          }
          items.push_back(std::move(item));
        }
      } else {
        http_status = 400;
        err = "loaded model '" + active_model + "' (arch '" + active_arch +
              "') does not support /v1/embeddings";
        ok = false;
      }
#endif
    }

    if (!ok) {
      infer_lk.unlock();
      send_error_response(fd, http_status, err.empty() ? "embedding failed" : err,
                          http_status == 500 ? "server_error" : "invalid_request_error");
      return;
    }

    int64_t total_tokens = 0;
    json::Value data_arr = json::Value::array();
    data_arr.arr.reserve(items.size());
    for (size_t idx = 0; idx < items.size(); ++idx) {
      auto& vec = items[idx].embedding;
      if (req.dimensions > 0 && static_cast<size_t>(req.dimensions) < vec.size()) {
        vec.resize(static_cast<size_t>(req.dimensions));
        double sq = 0.0;
        for (float v : vec) sq += double(v) * double(v);
        const double inv = (sq > 1e-24) ? (1.0 / std::sqrt(sq)) : 0.0;
        for (float& v : vec) v = static_cast<float>(double(v) * inv);
      }
      total_tokens += items[idx].prompt_tokens;

      json::Value entry = json::Value::object();
      entry.set("object", json::Value::string("embedding"));
      entry.set("index", json::Value::integer(static_cast<int64_t>(idx)));
      if (req.encoding_format == "base64") {
        std::string b64 = base64_encode_bytes(
            reinterpret_cast<const uint8_t*>(vec.data()), vec.size() * sizeof(float));
        entry.set("embedding", json::Value::string(std::move(b64)));
      } else {
        json::Value emb_arr = json::Value::array();
        emb_arr.arr.reserve(vec.size());
        for (float v : vec) {
          emb_arr.arr.push_back(json::Value::number(static_cast<double>(v)));
        }
        entry.set("embedding", std::move(emb_arr));
      }
      data_arr.arr.push_back(std::move(entry));
    }

    json::Value usage = json::Value::object();
    usage.set("prompt_tokens", json::Value::integer(total_tokens));
    usage.set("total_tokens", json::Value::integer(total_tokens));

    json::Value resp = json::Value::object();
    resp.set("object", json::Value::string("list"));
    resp.set("data", std::move(data_arr));
    resp.set("model", json::Value::string(req.model));
    resp.set("usage", std::move(usage));
    send_json_response(fd, 200, json::stringify(resp));
  }
};

// ============================================================================
// 7. ServeServer Public Wrappers
// ============================================================================
ServeServer::ServeServer(ServeConfig config) : impl_(new Impl(std::move(config))) {}

ServeServer::~ServeServer() {
  delete impl_;
}

bool ServeServer::start(std::string& err) {
  return impl_->start(err);
}

void ServeServer::wait() {
  impl_->wait();
}

void ServeServer::stop() {
  impl_->stop();
}

int ServeServer::bound_port() const {
  return impl_->bound_port;
}

std::string ServeServer::bound_host() const {
  return impl_->bound_host;
}

bool ServeServer::load_model(const std::string& model, uint32_t max_seq_len, bool enable_mtp,
                             std::string& err) {
  std::lock_guard<std::mutex> lk(impl_->infer_mu);
  {
    std::lock_guard<std::mutex> slk(impl_->status_mu);
    impl_->status.busy = true;
  }
  int http_status = 500;
  bool ok = impl_->load_model_locked(model, max_seq_len, enable_mtp, http_status, err);
  {
    std::lock_guard<std::mutex> slk(impl_->status_mu);
    impl_->status.busy = false;
  }
  return ok;
}

void ServeServer::unload_model() {
  std::lock_guard<std::mutex> lk(impl_->infer_mu);
  impl_->unload_locked();
}

EngineStatus ServeServer::status() const {
  std::lock_guard<std::mutex> lk(impl_->status_mu);
  return impl_->status;
}

}  // namespace mdock
