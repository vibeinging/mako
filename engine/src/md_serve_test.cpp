#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

// The frozen md_expert.h references ExpertProfile before its definition.
namespace mdock { class ExpertProfile; }

#include "md_serve.h"

#ifdef MD_SERVE_MOCK_ONLY
namespace mdock {
json::Value test_load_stage_snapshot(EngineStatus&, const char*, uint32_t, uint32_t);
}
#endif

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                                \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));            \
      ++g_failed;                                                                       \
      return;                                                                           \
    }                                                                                   \
  } while (0)

#define RUN_TEST(fn)                                          \
  do {                                                        \
    int before = g_failed;                                    \
    fn();                                                     \
    if (g_failed == before) {                                 \
      ++g_passed;                                             \
      std::printf("PASS: %s\n", #fn);                         \
    } else {                                                  \
      std::printf("FAIL: %s\n", #fn);                         \
    }                                                         \
  } while (0)

// Simple blocking TCP helper for loopback tests.
int connect_loopback(int port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  struct sockaddr_in addr {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

bool send_raw(int fd, const std::string& data) {
  size_t off = 0;
  while (off < data.size()) {
    ssize_t n = ::send(fd, data.data() + off, data.size() - off, 0);
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

std::string recv_all(int fd) {
  std::string out;
  char buf[4096];
  while (true) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n > 0) {
      out.append(buf, static_cast<size_t>(n));
    } else {
      break;
    }
  }
  return out;
}

struct HttpResp {
  int status = 0;
  std::string headers;
  std::string body;
};

HttpResp http_roundtrip(int port, const std::string& raw_request) {
  HttpResp r;
  int fd = connect_loopback(port);
  if (fd < 0) return r;
  if (!send_raw(fd, raw_request)) {
    ::close(fd);
    return r;
  }
  std::string raw = recv_all(fd);
  ::close(fd);
  size_t sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) return r;
  r.headers = raw.substr(0, sep);
  r.body = raw.substr(sep + 4);
  size_t sp1 = r.headers.find(' ');
  if (sp1 != std::string::npos) {
    r.status = std::atoi(r.headers.c_str() + sp1 + 1);
  }
  return r;
}

// ----------------------------------------------------------------------------
// Test 1: Dependency-Free JSON Parser & Writer
// ----------------------------------------------------------------------------
void test_json_parser_and_writer() {
  using namespace mdock::json;
  std::string err;
  Value v;

  const std::string sample =
      R"({"str":"hello \"world\"\n\t\\","cn":"苹果统一内存","u_bmp":"\u4e2d\u6587","emoji":"\uD83D\uDE80","int":-42,"big":9007199254740991,"flt":3.14159,"sci":1.5e-3,"t":true,"f":false,"n":null,"arr":[1,"two",{"nested":true}]})";

  CHECK(parse(sample, v, err), ("parse failed: " + err).c_str());
  CHECK(v.is_object(), "root is object");
  CHECK(v.get("str")->as_string() == "hello \"world\"\n\t\\", "escaped string");
  CHECK(v.get("cn")->as_string() == "苹果统一内存", "UTF-8 Chinese preserved");
  CHECK(v.get("u_bmp")->as_string() == "中文", "\\uXXXX BMP decoded to UTF-8");
  CHECK(v.get("emoji")->as_string() == "\xF0\x9F\x9A\x80", "UTF-16 surrogate pair decoded to UTF-8 🚀");
  CHECK(v.get("int")->as_int() == -42, "negative int");
  CHECK(v.get("big")->as_int() == 9007199254740991LL, "64-bit int");
  CHECK(v.get("flt")->as_double() > 3.14 && v.get("flt")->as_double() < 3.15, "double");
  CHECK(v.get("sci")->as_double() > 0.0014 && v.get("sci")->as_double() < 0.0016, "scientific");
  CHECK(v.get("t")->as_bool() == true, "bool true");
  CHECK(v.get("f")->as_bool() == false, "bool false");
  CHECK(v.get("n")->is_null(), "null");
  CHECK(v.get("arr")->is_array() && v.get("arr")->arr.size() == 3, "nested array");
  CHECK(v.get("arr")->arr[2].get("nested")->as_bool() == true, "nested object inside array");

  // Round-trip serialization
  std::string dumped = stringify(v);
  Value v2;
  CHECK(parse(dumped, v2, err), ("round-trip parse failed: " + err).c_str());
  CHECK(v2.get("cn")->as_string() == "苹果统一内存", "round-trip Chinese");
  CHECK(v2.get("emoji")->as_string() == "\xF0\x9F\x9A\x80", "round-trip emoji");
  CHECK(v2.get("str")->as_string() == "hello \"world\"\n\t\\", "round-trip escapes");

  // Control char escaping
  std::string ctrl;
  ctrl.push_back('\x01');
  ctrl.push_back('\x1f');
  CHECK(escape_string(ctrl) == "\\u0001\\u001f", "control chars escaped");

  // Malformed JSON rejection
  const char* bad_inputs[] = {
      "",
      "{",
      R"({"a":1,})",
      R"({"a":01})",
      R"({"a":"unterminated)",
      R"({"a":"\uD83D"})",           // unpaired high surrogate
      R"({"a":"\uDE80"})",           // lone low surrogate
      R"({"a":"\uD83D\u0041"})",     // invalid low surrogate
      "{\"a\":\"raw\nnewline\"}",    // unescaped control char
      R"({"a":1} trailing)",         // trailing garbage
      "[1, 2, ]",
  };
  for (const char* bad : bad_inputs) {
    Value tmp;
    std::string berr;
    CHECK(!parse(bad, tmp, berr), (std::string("should reject malformed JSON: ") + bad).c_str());
  }
}

// ----------------------------------------------------------------------------
// Test 2: ThinkStreamSplitter
// ----------------------------------------------------------------------------
void test_think_splitter_starts_in_think_byte_by_byte() {
  mdock::ThinkStreamSplitter sp(/*prompt_starts_in_think=*/true);
  const std::string raw = "Let me check a < b and </thx> first.</think>\n\nFinal answer: 42!";

  std::string reasoning;
  std::string content;
  for (char c : raw) {
    auto d = sp.feed(std::string(1, c));
    // Verify partial tag never leaked into reasoning or content mid-stream.
    CHECK(d.reasoning.find("</think>") == std::string::npos, "no close tag in reasoning delta");
    CHECK(d.content.find("</think>") == std::string::npos, "no close tag in content delta");
    reasoning.append(d.reasoning);
    content.append(d.content);
  }
  auto tail = sp.flush();
  reasoning.append(tail.reasoning);
  content.append(tail.content);

  CHECK(reasoning == "Let me check a < b and </thx> first.",
        ("unexpected reasoning: " + reasoning).c_str());
  CHECK(content == "Final answer: 42!", ("unexpected content: " + content).c_str());
}

void test_think_splitter_pre_think_random_chunks() {
  const std::string raw = "<think>Step 1: analyze <tag>.\nStep 2: verify.</think>\nHello 世界!";
  std::mt19937 rng(12345);

  for (int trial = 0; trial < 50; ++trial) {
    mdock::ThinkStreamSplitter sp(/*prompt_starts_in_think=*/false);
    std::string reasoning;
    std::string content;
    size_t pos = 0;
    while (pos < raw.size()) {
      size_t step = (trial == 0) ? 1 : (1 + (rng() % 3));
      std::string piece = raw.substr(pos, std::min(step, raw.size() - pos));
      pos += piece.size();
      auto d = sp.feed(piece);
      reasoning.append(d.reasoning);
      content.append(d.content);
    }
    auto tail = sp.flush();
    reasoning.append(tail.reasoning);
    content.append(tail.content);

    CHECK(reasoning == "Step 1: analyze <tag>.\nStep 2: verify.",
          ("trial reasoning mismatch: " + reasoning).c_str());
    CHECK(content == "Hello 世界!", ("trial content mismatch: " + content).c_str());
  }
}

void test_think_splitter_plain_text_with_angle_brackets() {
  const std::string raw = "if (a < b && c < d) { return a < c; }";
  // Single-byte feeding
  {
    mdock::ThinkStreamSplitter sp(/*prompt_starts_in_think=*/false);
    std::string reasoning, content;
    for (char c : raw) {
      auto d = sp.feed(std::string(1, c));
      reasoning.append(d.reasoning);
      content.append(d.content);
    }
    auto tail = sp.flush();
    reasoning.append(tail.reasoning);
    content.append(tail.content);
    CHECK(reasoning.empty(), "plain text must not emit reasoning");
    CHECK(content == raw, ("plain text altered: " + content).c_str());
  }
  // Starts with '<' that is NOT '<think>'
  {
    mdock::ThinkStreamSplitter sp(/*prompt_starts_in_think=*/false);
    std::string reasoning, content;
    for (const char* chunk : {"<", "t", "h", "i", "s", ">", " ok"}) {
      auto d = sp.feed(chunk);
      reasoning.append(d.reasoning);
      content.append(d.content);
    }
    auto tail = sp.flush();
    reasoning.append(tail.reasoning);
    content.append(tail.content);
    CHECK(reasoning.empty(), "non-think tag must not emit reasoning");
    CHECK(content == "<this> ok", ("non-think tag swallowed: " + content).c_str());
  }
}

// ----------------------------------------------------------------------------
// Test 3: Bundle-Safe Path Resolution
// ----------------------------------------------------------------------------
void test_path_resolution() {
  namespace fs = std::filesystem;
  const std::string tmp_root =
      "/tmp/mako-v10-s3-serve_path_test_" + std::to_string(static_cast<int>(::getpid()));
  fs::remove_all(tmp_root);

  // Explicit shader dir
  const fs::path explicit_shader = fs::path(tmp_root) / "custom_metal";
  fs::create_directories(explicit_shader);
  {
    std::ofstream ofs(explicit_shader / "md_qwen4_kernels.metal");
    ofs << "// stub\n";
  }
  std::string resolved_shader = mdock::resolve_shader_dir(explicit_shader.string());
  CHECK(fs::exists(fs::path(resolved_shader) / "md_qwen4_kernels.metal"),
        ("explicit shader dir resolution failed: " + resolved_shader).c_str());

  // Workspace relative shader dir (when run from repo root)
  if (fs::exists("./engine/metal/md_qwen4_kernels.metal")) {
    std::string auto_shader = mdock::resolve_shader_dir("");
    CHECK(fs::exists(fs::path(auto_shader) / "md_qwen4_kernels.metal"),
          ("auto shader dir resolution failed: " + auto_shader).c_str());
  }

  // Cache dir creation with 0700 permissions
  const fs::path custom_cache = fs::path(tmp_root) / "cache_a" / "metal";
  std::string resolved_cache = mdock::resolve_cache_dir(custom_cache.string());
  CHECK(fs::is_directory(resolved_cache), "cache dir created");
  struct stat st {};
  CHECK(::stat(resolved_cache.c_str(), &st) == 0, "stat cache dir");
  CHECK((st.st_mode & 0777) == 0700, "cache dir permissions must be 0700");

  // Default cache dir under $HOME/Library/Caches/Mako/metal
  const char* home = std::getenv("HOME");
  if (home && home[0] != '\0') {
    std::string def_cache = mdock::resolve_cache_dir("");
    CHECK(def_cache.find("/Library/Caches/Mako/metal") != std::string::npos,
          ("unexpected default cache dir: " + def_cache).c_str());
  }

  fs::remove_all(tmp_root);
}

// ----------------------------------------------------------------------------
// Test 4: Live Loopback HTTP/SSE Server + Disconnect Cancellation
// ----------------------------------------------------------------------------
void test_loopback_http_sse_and_cancel() {
  std::atomic<bool> saw_cancel{false};
  std::atomic<int64_t> cancel_observed_ms{0};
  std::atomic<bool> cancel_stream_started{false};

  mdock::ServeConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;  // ephemeral free port
  cfg.enable_page_warmer = false;

  cfg.models_handler = []() {
    std::vector<mdock::LocalModelInfo> list;
    mdock::LocalModelInfo m1;
    m1.id = "qwen4:35b-a3b-q4_K_M";
    m1.name = "Qwen4-35B-A3B";
    m1.arch = "qwen4exp";
    m1.size_label = "35B-A3B";
    m1.source = "ollama";
    m1.size_bytes = 21000000000ULL;
    m1.supported = true;
    list.push_back(m1);

    mdock::LocalModelInfo m2;
    m2.id = "unsupported:1b";
    m2.name = "Unsupported-1B";
    m2.arch = "gemma99";
    m2.size_label = "1B";
    m2.source = "lmstudio";
    m2.size_bytes = 1000000000ULL;
    m2.supported = false;
    list.push_back(m2);
    return list;
  };

  cfg.chat_handler = [&](const mdock::ChatRequest& req,
                         const std::atomic<bool>& cancel_flag,
                         bool& out_prompt_starts_in_think,
                         const std::function<bool(const std::string& piece)>& on_piece,
                         mdock::ChatCompletionStats& out_stats,
                         std::string& /*err*/) -> bool {
    out_stats.prompt_tokens = 24;
    out_stats.cached_prefix_tokens = 12;
    out_stats.prefill_ms = 50.0;
    out_stats.decode_ms = 120.0;
    out_stats.ttft_ms = 52.0;
    out_stats.prefill_tps = 240.0;
    out_stats.decode_tps = 95.5;
    out_stats.mtp_accept_rate = 68.5;

    if (req.model == "cancel-test-model") {
      out_prompt_starts_in_think = false;
      on_piece("first ");
      on_piece("chunk ");
      cancel_stream_started.store(true, std::memory_order_release);
      auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
      while (std::chrono::steady_clock::now() < deadline) {
        if (cancel_flag.load(std::memory_order_acquire)) {
          auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
          cancel_observed_ms.store(now_ms, std::memory_order_release);
          saw_cancel.store(true, std::memory_order_release);
          out_stats.cancelled = true;
          return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      return true;
    }

    if (req.model == "qwen4:mock-think") {
      out_prompt_starts_in_think = true;
      // Split </think> byte-by-byte across pieces to verify live SSE zero-leakage.
      const std::vector<std::string> pieces = {
          "thinking ", "step 1", "<", "/", "t", "h", "i", "n", "k", ">", "\n",
          "Hello ", "世界", " STOP_HERE ignored tail"};
      uint32_t gen = 0;
      for (const auto& p : pieces) {
        if (cancel_flag.load(std::memory_order_acquire)) {
          out_stats.cancelled = true;
          return true;
        }
        ++gen;
        if (!on_piece(p)) break;
      }
      out_stats.generated_tokens = gen;
      return true;
    }

    out_prompt_starts_in_think = false;
    on_piece("echo:" + (req.messages.empty() ? "" : req.messages.back().content));
    out_stats.generated_tokens = 3;
    return true;
  };

  mdock::ServeServer server(cfg);
  std::string err;
  CHECK(server.start(err), ("server start failed: " + err).c_str());
  const int port = server.bound_port();
  CHECK(port > 0, "ephemeral bound port > 0");

  // 4a. GET /health
  {
    auto r = http_roundtrip(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    CHECK(r.status == 200, "GET /health -> 200");
    mdock::json::Value j;
    CHECK(mdock::json::parse(r.body, j, err), "health valid JSON");
    CHECK(j.get("ok")->as_bool() == true, "health ok == true");
    CHECK(j.get("engine")->as_string() == "mako-native-metal", "engine name");
    CHECK(j.get("memory_pressure")->as_string() == "normal", "memory_pressure normal");
    CHECK(j.get("last_stats") && j.get("last_stats")->is_object(), "last_stats object present");
  }

  // 4b. GET /v1/models
  {
    auto r = http_roundtrip(port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    CHECK(r.status == 200, "GET /v1/models -> 200");
    mdock::json::Value j;
    CHECK(mdock::json::parse(r.body, j, err), "models valid JSON");
    CHECK(j.get("object")->as_string() == "list", "object == list");
    CHECK(j.get("data")->arr.size() == 1, "only supported model in data");
    CHECK(j.get("all_local")->arr.size() == 2, "all models in all_local");
    CHECK(j.get("data")->arr[0].get("owned_by")->as_string() == "mako-native", "owned_by");
  }

  // 4c. POST /v1/chat/completions streaming SSE (reasoning + content + usage + x_mako_native + [DONE])
  {
    const std::string body =
        R"({"model":"qwen4:mock-think","stream":true,"stop":" STOP_HERE","messages":[{"role":"user","content":"hi"}]})";
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    auto r = http_roundtrip(port, req);
    CHECK(r.status == 200, "streaming chat -> 200");
    CHECK(r.headers.find("text/event-stream") != std::string::npos, "SSE content-type");

    // Parse all SSE data lines
    std::string agg_reasoning;
    std::string agg_content;
    bool saw_role = false;
    bool saw_usage = false;
    bool saw_ext = false;
    bool saw_done = false;
    std::string finish_reason;

    size_t pos = 0;
    while (pos < r.body.size()) {
      size_t nl = r.body.find('\n', pos);
      std::string line = (nl == std::string::npos) ? r.body.substr(pos) : r.body.substr(pos, nl - pos);
      pos = (nl == std::string::npos) ? r.body.size() : nl + 1;
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.rfind("data: ", 0) != 0) continue;
      std::string payload = line.substr(6);
      if (payload == "[DONE]") {
        saw_done = true;
        continue;
      }
      mdock::json::Value chunk;
      CHECK(mdock::json::parse(payload, chunk, err), ("SSE chunk invalid JSON: " + payload).c_str());
      if (const auto* chs = chunk.get("choices"); chs && chs->is_array() && !chs->arr.empty()) {
        const auto& c0 = chs->arr[0];
        if (const auto* d = c0.get("delta"); d && d->is_object()) {
          if (const auto* role = d->get("role"); role && role->as_string() == "assistant") {
            saw_role = true;
          }
          if (const auto* rc = d->get("reasoning_content"); rc && rc->is_string()) {
            agg_reasoning.append(rc->s);
          }
          if (const auto* ct = d->get("content"); ct && ct->is_string()) {
            agg_content.append(ct->s);
          }
        }
        if (const auto* fr = c0.get("finish_reason"); fr && fr->is_string()) {
          finish_reason = fr->s;
        }
      }
      if (const auto* u = chunk.get("usage"); u && u->is_object()) {
        saw_usage = (u->get("prompt_tokens")->as_int() == 24 &&
                     u->get("prompt_tokens_details")->get("cached_tokens")->as_int() == 12);
      }
      if (const auto* x = chunk.get("x_mako_native"); x && x->is_object()) {
        saw_ext = (x->get("decode_tps")->as_double() > 95.0 &&
                   x->get("mtp_accept_rate")->as_double() > 68.0);
      }
    }

    CHECK(saw_role, "SSE emitted initial assistant role chunk");
    CHECK(agg_reasoning == "thinking step 1", ("SSE reasoning mismatch: " + agg_reasoning).c_str());
    CHECK(agg_content == "Hello 世界", ("SSE content/stop mismatch: " + agg_content).c_str());
    CHECK(finish_reason == "stop", "SSE finish_reason == stop");
    CHECK(saw_usage, "SSE final chunk includes usage + cached_tokens");
    CHECK(saw_ext, "SSE final chunk includes x_mako_native");
    CHECK(saw_done, "SSE ends with [DONE]");
  }

  // 4d. GET /v1/engine/status verifies last_stats updated
  {
    auto r = http_roundtrip(port, "GET /v1/engine/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    CHECK(r.status == 200, "GET /v1/engine/status -> 200");
    mdock::json::Value j;
    CHECK(mdock::json::parse(r.body, j, err), "status valid JSON");
    CHECK(j.get("last_stats")->get("cached_prefix_tokens")->as_int() == 12, "last_stats updated");
    CHECK(j.get("last_stats")->get("decode_tps")->as_double() > 95.0, "last_stats decode_tps");
  }

  // 4e. Non-streaming JSON with content parts array + chunked transfer-encoding
  {
    const std::string body =
        R"({"model":"qwen4:mock-think","stream":false,"stop":[" STOP_HERE"],"messages":[{"role":"user","content":[{"type":"text","text":"part1 "},{"type":"text","text":"part2"}]}]})";
    // Send body using Transfer-Encoding: chunked split into 2 chunks
    const size_t mid = body.size() / 2;
    char h1[32], h2[32];
    std::snprintf(h1, sizeof(h1), "%zx\r\n", mid);
    std::snprintf(h2, sizeof(h2), "%zx\r\n", body.size() - mid);
    std::string req =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        "Transfer-Encoding: chunked\r\n\r\n" +
        std::string(h1) + body.substr(0, mid) + "\r\n" +
        std::string(h2) + body.substr(mid) + "\r\n0\r\n\r\n";

    auto r = http_roundtrip(port, req);
    CHECK(r.status == 200, "non-streaming chunked chat -> 200");
    mdock::json::Value j;
    CHECK(mdock::json::parse(r.body, j, err), "non-streaming response valid JSON");
    CHECK(j.get("object")->as_string() == "chat.completion", "object == chat.completion");
    const auto& msg = j.get("choices")->arr[0].get("message");
    CHECK(msg->get("content")->as_string() == "Hello 世界", "non-stream content");
    CHECK(msg->get("reasoning_content")->as_string() == "thinking step 1", "non-stream reasoning");
    CHECK(j.get("usage")->get("prompt_tokens")->as_int() == 24, "non-stream usage");
    CHECK(j.get("x_mako_native")->get("cached_prefix_tokens")->as_int() == 12, "non-stream ext");
  }

  // 4f. Malformed JSON -> 400 error JSON
  {
    const std::string bad = "{not valid json";
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Content-Length: " + std::to_string(bad.size()) + "\r\n\r\n" + bad;
    auto r = http_roundtrip(port, req);
    CHECK(r.status == 400, "malformed JSON -> 400");
    mdock::json::Value j;
    CHECK(mdock::json::parse(r.body, j, err), "400 error valid JSON");
    CHECK(j.get("error") && j.get("error")->get("type")->as_string() == "invalid_request_error",
          "400 error.type == invalid_request_error");
  }

  // 4g. Client disconnect mid-stream -> cancel_flag flips true in <100ms, server survives SIGPIPE
  {
    int fd = connect_loopback(port);
    CHECK(fd >= 0, "connect for cancel test");
    const std::string body =
        R"({"model":"cancel-test-model","stream":true,"messages":[{"role":"user","content":"go"}]})";
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    CHECK(send_raw(fd, req), "send cancel-test request");

    // Wait until server has started streaming chunks
    char buf[1024];
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    CHECK(n > 0, "received initial SSE bytes before disconnect");
    auto wait_start = std::chrono::steady_clock::now();
    while (!cancel_stream_started.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() - wait_start < std::chrono::milliseconds(500)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    // Abruptly close client socket mid-stream!
    auto close_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    ::close(fd);

    // Wait for mock handler to observe cancel_flag
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (!saw_cancel.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(saw_cancel.load(std::memory_order_acquire), "mock handler observed cancel_flag == true");
    int64_t latency_ms = cancel_observed_ms.load(std::memory_order_acquire) - close_ms;
    std::printf("  [info] client disconnect cancel latency = %lld ms\n",
                static_cast<long long>(latency_ms));
    CHECK(latency_ms < 100, "cancel latency must be < 100 ms");

    // Verify server is still healthy after abrupt client disconnect (no SIGPIPE crash)
    auto r = http_roundtrip(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    CHECK(r.status == 200, "server still alive and healthy after client disconnect");
  }

  server.stop();
}

void test_think_splitter_qwen4_special_close_tag() {
  mdock::ThinkStreamSplitter sp(/*prompt_starts_in_think=*/true);
  const std::vector<std::string> pieces = {
      "The user greeted me.",
      "</think>",
      "\n\n你好！很高兴见到你",
  };
  std::string reasoning;
  std::string content;
  for (const auto& p : pieces) {
    auto d = sp.feed(p);
    reasoning.append(d.reasoning);
    content.append(d.content);
  }
  auto tail = sp.flush();
  reasoning.append(tail.reasoning);
  content.append(tail.content);
  CHECK(reasoning == "The user greeted me.", ("unexpected reasoning: " + reasoning).c_str());
  CHECK(content == "你好！很高兴见到你", ("unexpected content: " + content).c_str());
}

void test_sse_error_propagation_mid_stream() {
  mdock::ServeConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.enable_page_warmer = false;
  cfg.chat_handler = [](const mdock::ChatRequest& /*req*/,
                        const std::atomic<bool>& /*cancel*/,
                        bool& out_in_think,
                        const std::function<bool(const std::string&)>& /*on_piece*/,
                        mdock::ChatCompletionStats& /*stats*/,
                        std::string& err) -> bool {
    out_in_think = false;
    err = "simulated mid-stream native failure";
    return false;
  };
  mdock::ServeServer server(cfg);
  std::string err;
  CHECK(server.start(err), ("server start failed: " + err).c_str());
  const int port = server.bound_port();

  const std::string body =
      R"({"model":"mock-fail","stream":true,"messages":[{"role":"user","content":"hi"}]})";
  std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    "Content-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body;
  auto r = http_roundtrip(port, req);
  CHECK(r.status == 200, "SSE error stream returns 200 headers");
  CHECK(r.body.find("simulated mid-stream native failure") != std::string::npos,
        "SSE stream emits structured error payload");
  CHECK(r.body.find("data: [DONE]") != std::string::npos,
        "SSE error stream closes cleanly with [DONE]");
  server.stop();
}

// ----------------------------------------------------------------------------
// Test 5: ToolCallStreamParser — Qwen4 XML (Single, Parallel, Schema Typing, Fallback)
// ----------------------------------------------------------------------------
void test_tool_call_parser_qwen4_xml() {
  using namespace mdock;
  std::vector<ToolDefinition> tools;
  {
    ToolDefinition td;
    td.name = "search_items";
    td.param_types["code"] = "string";
    td.param_types["limit"] = "integer";
    td.param_types["score"] = "number";
    td.param_types["active"] = "boolean";
    td.param_types["filter"] = "object";
    td.param_types["tags"] = "array";
    td.param_types["bad_int"] = "integer";
    tools.push_back(std::move(td));
  }
  {
    ToolDefinition td;
    td.name = "get_weather";
    td.param_types["city"] = "string";
    td.param_types["days"] = "integer";
    tools.push_back(std::move(td));
  }

  // 5a. Parallel XML tool calls fed byte-by-byte, verifying schema typing + "007" string preservation
  {
    const std::string raw =
        "<tool_call>\n"
        "<function=search_items>\n"
        "<parameter=code>\n007\n</parameter>\n"
        "<parameter=limit>\n-7\n</parameter>\n"
        "<parameter=score>\n3.5\n</parameter>\n"
        "<parameter=active>\ntrue\n</parameter>\n"
        "<parameter=filter>\n{\"region\":\"ap\",\"min\":2}\n</parameter>\n"
        "<parameter=tags>\n[\"fast\",1,false]\n</parameter>\n"
        "<parameter=bad_int>\nnot_a_num\n</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=get_weather>\n"
        "<parameter=city>\n\nTokyo\n\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "</function>\n"
        "</tool_call>\n";

    ToolCallStreamParser parser(tools, /*call_seq=*/7);
    std::string content;
    std::vector<ParsedToolCall> calls;
    for (char c : raw) {
      auto d = parser.feed(std::string(1, c));
      content.append(d.content);
      for (auto& tc : d.tool_calls) calls.push_back(std::move(tc));
    }
    auto tail = parser.flush();
    content.append(tail.content);
    for (auto& tc : tail.tool_calls) calls.push_back(std::move(tc));

    CHECK(content.empty(), ("parallel tool calls should not leak whitespace content: [" + content + "]").c_str());
    CHECK(calls.size() == 2, "expected 2 parallel XML tool calls");

    CHECK(calls[0].id == "call_md_7_0", ("unexpected id 0: " + calls[0].id).c_str());
    CHECK(calls[0].name == "search_items", "tool 0 name");
    json::Value a0;
    std::string jerr;
    CHECK(json::parse(calls[0].arguments_json, a0, jerr) && a0.is_object(),
          ("tool 0 invalid JSON args: " + calls[0].arguments_json).c_str());
    CHECK(a0.get("code") && a0.get("code")->is_string() && a0.get("code")->s == "007",
          "numeric string '007' must stay string when schema says string");
    CHECK(a0.get("limit") && a0.get("limit")->is_int() && a0.get("limit")->i == -7, "integer schema");
    CHECK(a0.get("score") && a0.get("score")->is_number() && a0.get("score")->as_double() == 3.5, "number schema");
    CHECK(a0.get("active") && a0.get("active")->is_bool() && a0.get("active")->b == true, "boolean schema");
    CHECK(a0.get("filter") && a0.get("filter")->is_object() &&
              a0.get("filter")->get("region")->as_string() == "ap",
          "object schema");
    CHECK(a0.get("tags") && a0.get("tags")->is_array() && a0.get("tags")->arr.size() == 3, "array schema");
    CHECK(a0.get("bad_int") && a0.get("bad_int")->is_string() && a0.get("bad_int")->s == "not_a_num",
          "invalid integer falls back to string");

    CHECK(calls[1].id == "call_md_7_1", ("unexpected id 1: " + calls[1].id).c_str());
    CHECK(calls[1].name == "get_weather", "tool 1 name");
    json::Value a1;
    CHECK(json::parse(calls[1].arguments_json, a1, jerr) && a1.is_object(), "tool 1 valid JSON");
    // Only ONE leading and ONE trailing newline trimmed -> inner "\nTokyo\n" preserved.
    CHECK(a1.get("city") && a1.get("city")->is_string() && a1.get("city")->s == "\nTokyo\n",
          ("only one leading/trailing newline should be trimmed, got: " + a1.get("city")->s).c_str());
    CHECK(a1.get("days") && a1.get("days")->is_int() && a1.get("days")->i == 3, "days int");
  }

  // 5b. Unknown tool schema fallback: "007" stays string, true/object/array decoded
  {
    ToolCallStreamParser parser(tools, /*call_seq=*/9);
    const std::string raw =
        "<tool_call>\n<function=unlisted_fn>\n"
        "<parameter=id>\n007\n</parameter>\n"
        "<parameter=flag>\nfalse\n</parameter>\n"
        "<parameter=arr>\n[1,2]\n</parameter>\n"
        "</function>\n</tool_call>";
    auto d = parser.feed(raw);
    auto t = parser.flush();
    CHECK(d.content.empty() && t.content.empty(), "no stray content");
    CHECK(d.tool_calls.size() == 1, "parsed unlisted_fn");
    json::Value a;
    std::string jerr;
    CHECK(json::parse(d.tool_calls[0].arguments_json, a, jerr), "valid JSON");
    CHECK(a.get("id")->is_string() && a.get("id")->s == "007", "unknown schema preserves '007' as string");
    CHECK(a.get("flag")->is_bool() && a.get("flag")->b == false, "unknown schema decodes boolean");
    CHECK(a.get("arr")->is_array() && a.get("arr")->arr.size() == 2, "unknown schema decodes array");
  }

  // 5c. Malformed and unclosed <tool_call> fall back to plain content without dropping bytes
  {
    ToolCallStreamParser parser(tools, /*call_seq=*/10);
    auto d1 = parser.feed("before <tool_call>not valid payload</tool_call> middle <tool_call><function=cut");
    auto d2 = parser.flush();
    std::string total = d1.content + d2.content;
    CHECK(d1.tool_calls.empty() && d2.tool_calls.empty(), "malformed/unclosed must not emit tool calls");
    CHECK(total == "before <tool_call>not valid payload</tool_call> middle <tool_call><function=cut",
          ("fallback text mismatch: " + total).c_str());
  }
}

// ----------------------------------------------------------------------------
// Test 6: ToolCallStreamParser — Qwen3 / Hermes JSON + Immediate Streaming Before Tag
// ----------------------------------------------------------------------------
void test_tool_call_parser_qwen3_hermes_json() {
  using namespace mdock;
  std::vector<ToolDefinition> tools;
  ToolCallStreamParser parser(tools, /*call_seq=*/3);

  // Verify text BEFORE <tool_call> streams immediately (not buffered until end).
  auto d_lead = parser.feed("Checking weather now. ");
  CHECK(d_lead.content == "Checking weather now. ", "leading prose must stream immediately");
  CHECK(d_lead.tool_calls.empty(), "no tool call yet");

  const std::string rest =
      "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"units\": \"c\"}}\n</tool_call>\n"
      "<tool_call>\n{\"name\": \"ping\", \"arguments\": \"{\\\"host\\\":\\\"127.0.0.1\\\"}\"}\n</tool_call>";

  std::string content = d_lead.content;
  std::vector<ParsedToolCall> calls;
  for (char c : rest) {
    auto d = parser.feed(std::string(1, c));
    content.append(d.content);
    for (auto& tc : d.tool_calls) calls.push_back(std::move(tc));
  }
  auto tail = parser.flush();
  content.append(tail.content);
  for (auto& tc : tail.tool_calls) calls.push_back(std::move(tc));

  CHECK(content == "Checking weather now. ", ("unexpected content: [" + content + "]").c_str());
  CHECK(calls.size() == 2, "expected 2 JSON tool calls");
  CHECK(calls[0].id == "call_md_3_0" && calls[0].name == "get_weather", "call 0 name/id");
  CHECK(calls[0].arguments_json == R"({"city":"Paris","units":"c"})",
        ("call 0 args: " + calls[0].arguments_json).c_str());
  CHECK(calls[1].id == "call_md_3_1" && calls[1].name == "ping", "call 1 name/id");
  CHECK(calls[1].arguments_json == R"({"host":"127.0.0.1"})",
        ("call 1 args: " + calls[1].arguments_json).c_str());
}

// ----------------------------------------------------------------------------
// Test 7: Loopback HTTP SSE & Non-Streaming Tool Calling End-to-End
// ----------------------------------------------------------------------------
void test_loopback_tool_calling_http_and_sse() {
  using namespace mdock;
  ChatRequest captured_history_req;
  bool captured_history = false;

  ServeConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.enable_page_warmer = false;
  cfg.chat_handler = [&](const ChatRequest& req,
                         const std::atomic<bool>& /*cancel_flag*/,
                         bool& out_prompt_starts_in_think,
                         const std::function<bool(const std::string& piece)>& on_piece,
                         ChatCompletionStats& out_stats,
                         std::string& /*err*/) -> bool {
    out_stats.prompt_tokens = 40;
    out_stats.cached_prefix_tokens = 20;
    out_stats.generated_tokens = 15;

    if (req.model == "tool-stream-xml") {
      out_prompt_starts_in_think = true;
      const std::vector<std::string> pieces = {
          "Need weather and agent.", "</think>", "\n",
          "Let me check. ",
          "<tool_", "call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n"
          "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n",
          "<tool_call>\n<function=lookup_agent>\n<parameter=code>\n007\n</parameter>\n</function>\n</tool_call>"
      };
      for (const auto& p : pieces) {
        if (!on_piece(p)) break;
      }
      return true;
    }

    if (req.model == "tool-nonstream-only") {
      out_prompt_starts_in_think = false;
      on_piece("<tool_call>\n<function=get_weather>\n<parameter=city>\nOsaka\n</parameter>\n"
               "<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>");
      return true;
    }

    if (req.model == "tool-history-check") {
      captured_history_req = req;
      captured_history = true;
      out_prompt_starts_in_think = false;
      on_piece("Tokyo is sunny, 22C.");
      return true;
    }

    if (req.model == "tool-choice-none") {
      out_prompt_starts_in_think = false;
      on_piece("<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"LA\"}}\n</tool_call>");
      return true;
    }

    out_prompt_starts_in_think = false;
    on_piece("ok");
    return true;
  };

  ServeServer server(cfg);
  std::string err;
  CHECK(server.start(err), ("tool server start failed: " + err).c_str());
  const int port = server.bound_port();

  const std::string tools_json =
      R"([{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}},{"type":"function","function":{"name":"lookup_agent","description":"Lookup agent","parameters":{"type":"object","properties":{"code":{"type":"string"}}}}}])";

  // 7a. Streaming SSE: reasoning + leading content + 2 parallel tool calls + finish_reason=="tool_calls"
  {
    const std::string body =
        std::string(R"({"model":"tool-stream-xml","stream":true,"tools":)") + tools_json +
        R"(,"messages":[{"role":"user","content":"weather and agent?"}]})";
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    auto r = http_roundtrip(port, req);
    CHECK(r.status == 200, "SSE tool stream -> 200");

    std::string agg_reasoning;
    std::string agg_content;
    std::vector<json::Value> seen_tcs;
    std::string finish_reason;
    bool saw_done = false;

    size_t pos = 0;
    while (pos < r.body.size()) {
      size_t nl = r.body.find('\n', pos);
      std::string line = (nl == std::string::npos) ? r.body.substr(pos) : r.body.substr(pos, nl - pos);
      pos = (nl == std::string::npos) ? r.body.size() : nl + 1;
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.rfind("data: ", 0) != 0) continue;
      std::string payload = line.substr(6);
      if (payload == "[DONE]") { saw_done = true; continue; }
      json::Value chunk;
      CHECK(json::parse(payload, chunk, err), ("SSE tool chunk invalid JSON: " + payload).c_str());
      const auto& c0 = chunk.get("choices")->arr[0];
      if (const auto* d = c0.get("delta"); d && d->is_object()) {
        if (const auto* rc = d->get("reasoning_content"); rc && rc->is_string()) agg_reasoning += rc->s;
        if (const auto* ct = d->get("content"); ct && ct->is_string()) agg_content += ct->s;
        if (const auto* tcs = d->get("tool_calls"); tcs && tcs->is_array()) {
          for (const auto& tc : tcs->arr) seen_tcs.push_back(tc);
        }
      }
      if (const auto* fr = c0.get("finish_reason"); fr && fr->is_string()) finish_reason = fr->s;
    }

    CHECK(agg_reasoning == "Need weather and agent.", ("SSE tool reasoning: " + agg_reasoning).c_str());
    CHECK(agg_content == "Let me check. ", ("SSE tool leading content: " + agg_content).c_str());
    CHECK(seen_tcs.size() == 2, "SSE emitted 2 delta.tool_calls entries");
    CHECK(seen_tcs[0].get("index")->as_int() == 0 &&
              seen_tcs[0].get("type")->as_string() == "function" &&
              seen_tcs[0].get("function")->get("name")->as_string() == "get_weather" &&
              seen_tcs[0].get("function")->get("arguments")->as_string() == R"({"city":"Tokyo","days":3})",
          "SSE tool_call 0 payload");
    CHECK(seen_tcs[1].get("index")->as_int() == 1 &&
              seen_tcs[1].get("function")->get("name")->as_string() == "lookup_agent" &&
              seen_tcs[1].get("function")->get("arguments")->as_string() == R"({"code":"007"})",
          "SSE tool_call 1 payload preserves string '007'");
    CHECK(finish_reason == "tool_calls", ("SSE finish_reason expected tool_calls, got: " + finish_reason).c_str());
    CHECK(saw_done, "SSE ended with [DONE]");
  }

  // 7b. Non-streaming tool-only response -> message.content == null, message.tool_calls populated, finish_reason == "tool_calls"
  {
    const std::string body =
        std::string(R"({"model":"tool-nonstream-only","stream":false,"tools":)") + tools_json +
        R"(,"messages":[{"role":"user","content":"weather in Osaka"}]})";
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    auto r = http_roundtrip(port, req);
    CHECK(r.status == 200, "non-stream tool call -> 200");
    json::Value j;
    CHECK(json::parse(r.body, j, err), "non-stream tool response valid JSON");
    const auto& c0 = j.get("choices")->arr[0];
    CHECK(c0.get("finish_reason")->as_string() == "tool_calls", "non-stream finish_reason == tool_calls");
    const auto* msg = c0.get("message");
    CHECK(msg->get("content") && msg->get("content")->is_null(), "tool-only content must be null");
    const auto* tcs = msg->get("tool_calls");
    CHECK(tcs && tcs->is_array() && tcs->arr.size() == 1, "1 tool_call in message");
    CHECK(tcs->arr[0].get("function")->get("name")->as_string() == "get_weather", "fn name");
    CHECK(tcs->arr[0].get("function")->get("arguments")->as_string() == R"({"city":"Osaka","days":2})",
          "fn args");
  }

  // 7c. Multi-turn request with assistant content:null + tool_calls + role:"tool" + object tool_choice
  {
    const std::string body =
        std::string(R"({"model":"tool-history-check","stream":false,"tools":)") + tools_json +
        R"(,"tool_choice":{"type":"function","function":{"name":"get_weather"}},)"
        R"("messages":[)"
        R"({"role":"user","content":"weather in Tokyo?"},)"
        R"({"role":"assistant","content":null,"tool_calls":[{"id":"call_abc","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Tokyo\",\"days\":3}"}}]},)"
        R"({"role":"tool","tool_call_id":"call_abc","name":"get_weather","content":"{\"temp\":22}"})"
        R"(]})";
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    auto r = http_roundtrip(port, req);
    CHECK(r.status == 200, "multi-turn tool history -> 200");
    CHECK(captured_history, "history handler invoked");
    CHECK(captured_history_req.tool_choice == "function:get_weather", "object tool_choice parsed");
    CHECK(captured_history_req.tools.size() == 2, "parsed 2 tools");
    CHECK(captured_history_req.tools[0].param_types.at("days") == "integer", "extracted schema param_types");
    CHECK(captured_history_req.messages.size() == 3, "3 messages parsed");
    const auto& asst = captured_history_req.messages[1];
    CHECK(asst.role == "assistant" && asst.content.empty() && asst.tool_calls.size() == 1,
          "assistant content:null with tool_calls accepted");
    CHECK(asst.tool_calls[0].id == "call_abc" && asst.tool_calls[0].name == "get_weather", "assistant tc id/name");
    CHECK(asst.tool_calls[0].params.size() == 2 &&
              asst.tool_calls[0].params[0].name == "city" && asst.tool_calls[0].params[0].value == "Tokyo" &&
              asst.tool_calls[0].params[1].name == "days" && asst.tool_calls[0].params[1].value == "3",
          "assistant tc ordered params unquoted string / stringified int");
    const auto& tool_msg = captured_history_req.messages[2];
    CHECK(tool_msg.role == "tool" && tool_msg.tool_call_id == "call_abc" &&
              tool_msg.tool_name == "get_weather" && tool_msg.content == R"({"temp":22})",
          "tool turn fields parsed");
  }

  // 7d. tool_choice: "none" passthrough -> raw <tool_call> stays in content, finish_reason == "stop"
  {
    const std::string body =
        std::string(R"({"model":"tool-choice-none","stream":false,"tools":)") + tools_json +
        R"(,"tool_choice":"none","messages":[{"role":"user","content":"do not call"}]})";
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    auto r = http_roundtrip(port, req);
    CHECK(r.status == 200, "tool_choice none -> 200");
    json::Value j;
    CHECK(json::parse(r.body, j, err), "tool_choice none valid JSON");
    const auto& c0 = j.get("choices")->arr[0];
    CHECK(c0.get("finish_reason")->as_string() == "stop", "tool_choice none finish_reason == stop");
    const auto* msg = c0.get("message");
    CHECK(msg->get("tool_calls") == nullptr, "tool_choice none must not emit tool_calls");
    CHECK(msg->get("content")->as_string().find("<tool_call>") != std::string::npos,
          "tool_choice none passes raw text through content");
  }

  server.stop();
}

#ifdef MD_SERVE_MOCK_ONLY
struct EngineClient {
  int port;
  int status = 0;
  mdock::json::Value json;

  bool request(const std::string& method, const std::string& path, const std::string& body = "") {
    auto resp = http_roundtrip(port, method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body);
    status = resp.status;
    std::string err;
    return mdock::json::parse(resp.body, json, err) && json.is_object();
  }

  bool wait_for(const std::string& state) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline) {
      if (!request("GET", "/v1/engine/prune/status") || status != 200 || !json.get("state")) return false;
      if (json.get("state")->as_string() == state) return true;
      if (json.get("state")->as_string() != "running") return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
  }
};

void test_content_parts() {
  std::atomic<int> calls{0};
  mdock::ServeConfig cfg;
  cfg.port = 0;
  cfg.chat_handler = [&](const mdock::ChatRequest& req, const std::atomic<bool>&, bool& thinking,
                         const auto& emit, mdock::ChatCompletionStats&, std::string&) {
    ++calls;
    thinking = false;
    return req.messages.size() == 1 && req.messages.front().content == "123" && emit("1");
  };
  mdock::ServeServer server(cfg);
  std::string err;
  CHECK(server.start(err), "start content parts server");
  EngineClient c{server.bound_port(), 0, {}};
  auto post = [&](const std::string& parts) {
    return c.request("POST", "/v1/chat/completions",
                     R"({"model":"test","stream":false,"messages":[{"role":"user","content":[{"type":"text","text":"1"},)"
                     + parts + "]}]}");
  };
  auto rejected = [&](const std::string& part, const std::string& reason) {
    if (!post(part) || c.status != 400) return false;
    const auto* error = c.json.get("error");
    return error && error->get("message") && error->get("message")->as_string() == reason &&
           error->get("type") && error->get("type")->as_string() == "invalid_request_error";
  };
  const char* media_error =
      "image/audio content blocks are not supported by text-only models without an active vision projector";
  for (const std::string type : {"image_url", "input_image", "image", "input_audio", "audio_url", "video_url"}) {
    CHECK(rejected(R"({"type":")" + type + R"(","text":"2"})", media_error), "reject media types");
    CHECK(rejected(R"({"type":"text","text":"2",")" + type + R"(":null})", media_error), "reject media keys");
  }
  CHECK(rejected(R"({"type":"image_url","image_url":{"url":"data:image/png;base64,AQ=="}})", media_error),
        "text-only model rejects a well-formed image");
  CHECK(rejected(R"({"text":"2","image":{}})", media_error), "reject untyped image");
  CHECK(rejected(R"({"type":"other","text":"2"})", "unsupported message content part type: other"),
        "reject unknown type");
  CHECK(rejected("null", "each content part must be an object"), "reject non-object");
  CHECK(rejected(R"({"type":0,"text":"2"})", "message content part type must be a string"), "reject numeric type");
  for (const char* part : {"{}", R"({"type":"text"})", R"({"text":0})"})
    CHECK(rejected(part, "message content part text must be a string"), "reject malformed text");
  CHECK(calls == 0, "invalid parts never reach inference");
  for (int i = 1; i <= 2; ++i) {
    CHECK(post(R"({"type":"input_text","text":"2"},{"text":"3"})") && c.status == 200 && calls == i,
          "concatenate typed and untyped text once per request");
  }
  uint32_t seen_default_max = 0, seen_explicit_max = 0;
  bool seen_default_explicit = true, seen_override_explicit = false;
  cfg.chat_handler = [&](const mdock::ChatRequest& req, const std::atomic<bool>&, bool& thinking,
                         const auto& emit, mdock::ChatCompletionStats&, std::string&) {
    thinking = false;
    if (!req.has_explicit_max_tokens) {
      seen_default_max = req.max_tokens;
      seen_default_explicit = req.has_explicit_max_tokens;
    } else {
      seen_explicit_max = req.max_tokens;
      seen_override_explicit = req.has_explicit_max_tokens;
    }
    return emit("ok");
  };
  mdock::ServeServer s2(cfg);
  CHECK(s2.start(err), "start default max_tokens test");
  EngineClient c2{s2.bound_port(), 0, {}};
  CHECK(c2.request("POST", "/v1/chat/completions",
                   R"({"model":"test","stream":false,"messages":[{"role":"user","content":"hi"}]})") &&
        c2.status == 200 && seen_default_max == 32768 && !seen_default_explicit,
        "default max_tokens is 32768 and marked implicit");
  CHECK(c2.request("POST", "/v1/chat/completions",
                   R"({"model":"test","stream":false,"max_tokens":64,"messages":[{"role":"user","content":"hi"}]})") &&
        c2.status == 200 && seen_explicit_max == 64 && seen_override_explicit,
        "explicit max_tokens overrides default");
}

void test_token_loop_detector_and_think_state() {
  mdock::ThinkStreamSplitter sp(true);
  CHECK(sp.in_think(), "starts in think");
  (void)sp.feed("thinking...");
  CHECK(sp.in_think(), "still in think before close tag");
  (void)sp.feed("</think>\n\nanswer");
  CHECK(!sp.in_think(), "exited think after close tag");

  mdock::TokenLoopDetector det;
  for (int32_t i = 0; i < 500; ++i) {
    CHECK(!det.observe(i, "tok"), "varied tokens never trigger loop");
  }
  det.reset();
  for (int32_t i = 0; i < 120; ++i) {
    CHECK(!det.observe(42, "    "), "120 indentation space tokens do not false-trigger");
  }
  det.reset();
  for (int row = 0; row < 30; ++row) {
    for (int col = 0; col < 6; ++col) {
      CHECK(!det.observe(1000 + col, "|"), "table sep");
      CHECK(!det.observe(2000 + row * 10 + col, "cell"), "table cell varies");
    }
  }
  det.reset();
  bool fired_p1 = false;
  for (int i = 0; i < 120 && !fired_p1; ++i) {
    fired_p1 = det.observe(777, "again");
  }
  CHECK(fired_p1 && det.triggered(), "P=1 single-token stutter triggers loop detector");

  det.reset();
  bool fired_p20 = false;
  for (int cycle = 0; cycle < 10 && !fired_p20; ++cycle) {
    for (int j = 0; j < 20 && !fired_p20; ++j) {
      fired_p20 = det.observe(500 + j, "word");
    }
  }
  CHECK(fired_p20 && det.triggered(), "P=20 exact periodic phrase loop triggers detector");
}

void test_vision_content_parts() {
  using namespace mdock;
  ServeConfig cfg;
  cfg.port = 0;
  cfg.models_handler = [] {
    LocalModelInfo model;
    model.id = "vision";
    model.arch = "qwen4exp";
    model.vision = model.supported = true;
    model.mmproj_path = "private/dir/projector.gguf";
    return std::vector<LocalModelInfo>{model};
  };
  std::atomic<int> calls{0};
  cfg.chat_handler = [&](const ChatRequest& req, const std::atomic<bool>&, bool& thinking,
                         const auto& emit, ChatCompletionStats& stats, std::string&) {
    ++calls;
    thinking = false;
    if (req.messages.size() != 1 || req.images.empty()) return false;
    const auto& turn = req.messages.front();
    if (req.images.size() == 3) {
      using Kind = ChatContentPart::Kind;
      if (turn.content != "ab" || turn.parts.size() != 5 ||
          turn.parts[0].kind != Kind::Text || turn.parts[0].text != "a" ||
          turn.parts[2].kind != Kind::Text || turn.parts[2].text != "b" ||
          req.images != std::vector<std::vector<uint8_t>>{{1}, {2, 3}, {4, 5, 6}} ||
          req.max_image_tokens != 64) return false;
      uint32_t idx = 0;
      for (auto pos : {1, 3, 4}) {
        const auto& part = turn.parts[pos];
        if (part.kind != Kind::Image || part.image_index != idx++) return false;
      }
    } else if (req.max_image_tokens != (req.images.size() == 16 ? 2116u : 1280u)) {
      return false;
    }
    stats.prompt_tokens = 32;
    stats.image_tokens = 24;
    stats.vision_ms = 1.5;
    return emit("ok");
  };
  ServeServer server(cfg);
  std::string err;
  CHECK(server.start(err), "start vision mock");
  EngineClient c{server.bound_port(), 0, {}};
  CHECK(c.request("GET", "/v1/models") && c.status == 200 && c.json.get("data") &&
        !c.json.get("data")->arr.empty() && c.json.get("data")->arr.front().get("vision") &&
        c.json.get("data")->arr.front().get("vision")->as_bool(), "discover vision model");
  CHECK(c.request("POST", "/v1/engine/load", R"({"model":"vision"})") && c.status == 200, "load vision model");
  CHECK(c.request("GET", "/v1/engine/status") && c.json.get("vision_capable") &&
        c.json.get("vision_capable")->as_bool() && c.json.get("vision_loaded") &&
        !c.json.get("vision_loaded")->as_bool(true) && c.json.get("vision_gpu_bytes") &&
        c.json.get("vision_gpu_bytes")->as_int(-1) == 0 && c.json.get("mmproj_name") &&
        c.json.get("mmproj_name")->as_string() == "projector.gguf", "lazy vision status and basename");
  auto body = [](const std::string& parts, const std::string& options) {
    return R"({"model":"vision",)" + options + R"("messages":[{"role":"user","content":[)" + parts + "]}]}";
  };
  auto post = [&](const std::string& parts, const std::string& options = "") {
    return c.request("POST", "/v1/chat/completions", body(parts, options)) ? c.status : 0;
  };
  const std::string one = R"({"type":"image","data":"AQ=="})";
  const std::string mixed =
      R"({"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"DATA:IMAGE/png;BASE64,AQ=="}},)"
      R"({"type":"input_text","text":"b"},{"type":"input_image","image_url":"data:image/png;base64,Ag M="},)"
      R"({"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"BAUG"}})";
  CHECK(post(mixed, R"("max_image_tokens":64,)") == 200, "mixed blocks in order with decoded bytes");
  CHECK(c.request("GET", "/v1/engine/status") && c.json.get("last_stats"), "read vision stats");
  const auto& stats = *c.json.get("last_stats");
  CHECK(stats.get("image_count") && stats.get("image_count")->as_int() == 3 &&
        stats.get("image_tokens") && stats.get("image_tokens")->as_int() == 24 &&
        stats.get("vision_ms") && stats.get("vision_ms")->as_double() == 1.5, "image telemetry");
  CHECK(post(R"({"type":"image_url","image_url":"data:image/png;base64,AQ=="})") == 200,
        "string image URL and default token limit");
  std::string many = one;
  for (int i = 1; i < 16; ++i) many += "," + one;
  CHECK(post(many, R"("max_image_tokens":2116,)") == 200, "accept 16 images and upper token limit");
  auto stream = body(one, R"("stream":true,)");
  auto resp = http_roundtrip(c.port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                             std::to_string(stream.size()) + "\r\n\r\n" + stream);
  CHECK(resp.status == 200 && resp.body.find(R"("content":"ok")") != std::string::npos &&
        resp.body.find(R"("phase":"vision_encode")") < resp.body.find(R"("content":"ok")") &&
        resp.body.find("data: [DONE]") != std::string::npos, "vision stage precedes streamed response");
  CHECK(post(std::string(R"({"type":"image","data":")") + std::string(16u << 20, 'A') + "\"}") == 200,
        "accept image request larger than 16 MiB");
  for (const char* framing : {"Content-Length: 67108865\r\n\r\n", "Transfer-Encoding: chunked\r\n\r\n4000001\r\n"}) {
    auto oversized = http_roundtrip(c.port, std::string("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n") +
                                            framing);
    CHECK(oversized.status == 413 && oversized.body.find("64 MiB") != std::string::npos,
          "reject declared body above 64 MiB");
  }
  CHECK(post(many + "," + one) == 400, "reject 17 images");
  for (const char* n : {"63", "2117", "64.5", "true", "\"64\""})
    CHECK(post(one, std::string("\"max_image_tokens\":") + n + ",") == 400, "reject invalid image limit");
  for (const char* url : {"https://example.invalid", "http://example.invalid", "file:///image", "AQ==",
                          "data:text/plain;base64,AQ==", "data:image/;base64,AQ==", "data:image/png,AQ==",
                          "data:image/png;bad;base64,AQ==",
                          "data:image/png;base64,", "data:image/png;base64,A!A=", "data:image/png;base64,A=Q=",
                          "data:image/png;base64,AQ==="})
    CHECK(post(std::string(R"({"type":"image_url","image_url":")") + url + "\"}") == 400, "reject invalid URL");
  for (const char* type : {"input_audio", "audio_url", "video_url", "video"})
    CHECK(post(std::string(R"({"type":")") + type + "\"}") == 400, "reject audio and video");
  CHECK(post(R"({"type":"image","source":{"type":"base64","media_type":"text/plain","data":"AQ=="}})") == 400,
        "reject non-image source");
  server.unload_model();
  CHECK(!server.status().vision_capable && server.status().mmproj_name.empty() && post(one) == 400,
        "unload clears vision capability");
  CHECK(calls == 5, "invalid requests never reach vision handler");
}

void test_soft_moe_load_progress() {
  mdock::EngineStatus st;
  for (const char* phase : {"soft_moe_transcode", "soft_moe_bind"}) {
    for (uint32_t done : {0u, 17u, 40u}) {
      const auto j = mdock::test_load_stage_snapshot(st, phase, done, 40);
      CHECK(j.get("load_subphase") && j.get("load_subphase")->as_string() == phase, "load phase");
      CHECK(j.get("load_done_layers") && j.get("load_done_layers")->as_int(-1) == done, "done layers");
      CHECK(j.get("load_total_layers") && j.get("load_total_layers")->as_int() == 40, "total layers");
    }
  }
  const auto j = mdock::test_load_stage_snapshot(st, nullptr, 0, 0);
  CHECK(!j.get("load_subphase") && !j.get("load_done_layers") && !j.get("load_total_layers"),
        "idle status omits load progress");
}

void test_engine_environment_defaults() {
  // Run before starting any HTTP workers and restore the process environment.
  const std::vector<std::string> names = {
      "MAKO_KV_MODE", "MAKO_KV_QUANT", "MAKO_KV_REFRESH_INTERVAL", "MAKO_KV_PERSIST_DISK",
      "MAKO_SOFT_MOE_POLICY"};
  std::vector<std::pair<bool, std::string>> saved;
  for (const auto& name : names) {
    const char* value = std::getenv(name.c_str());
    saved.emplace_back(value != nullptr, value ? value : "");
  }
  auto defaults = [&](const std::vector<std::string>& values) {
    for (size_t i = 0; i < names.size(); ++i) ::setenv(names[i].c_str(), values[i].c_str(), 1);
    mdock::ServeServer server(mdock::ServeConfig{});
    return server.status();
  };
  const auto valid = defaults({"Flash-KV", "Q8", "1", "off", "QERR"});
  const auto invalid = defaults({"unknown", "unknown", "12x", "unknown", "unknown"});
  for (size_t i = 0; i < names.size(); ++i) {
    if (saved[i].first) ::setenv(names[i].c_str(), saved[i].second.c_str(), 1);
    else ::unsetenv(names[i].c_str());
  }
  CHECK(valid.kv_mode == "flash_kv" && valid.kv_quant == "q8_0" && valid.kv_refresh_interval == 1 &&
        !valid.persist_prefix_disk && valid.soft_moe_policy == "qerr", "environment defaults");
  CHECK(invalid.kv_mode == "auto" && invalid.kv_quant == "fp16" && invalid.kv_refresh_interval == 16 &&
        invalid.persist_prefix_disk && invalid.soft_moe_policy == "hybrid", "invalid environment values ignored");
}

void test_autopilot_defaults_and_reload() {
  mdock::ServeConfig cfg;
  cfg.port = 0;
  cfg.models_handler = [] {
    mdock::LocalModelInfo item;
    item.id = "test";
    item.arch = "qwen4exp";
    item.supported = true;
    return std::vector<mdock::LocalModelInfo>{item};
  };
  mdock::ServeServer server(cfg);
  std::string err;
  CHECK(server.start(err), "start autopilot server");
  EngineClient c{server.bound_port(), 0, {}};
  for (const auto* path : {"/health", "/v1/engine/status"}) {
    CHECK(c.request("GET", path) && c.status == 200, "status endpoint");
    CHECK(c.json.get("memory_mode") && c.json.get("memory_mode")->as_string() == "auto", "auto default");
    CHECK(c.json.get("memory_budget_bytes") && c.json.get("memory_budget_bytes")->as_int(-1) == 0, "auto budget");
    const auto* kv = c.json.get("flash_kv");
    CHECK(kv && kv->is_object() && kv->obj.size() == 19, "complete KV stats");
    CHECK(kv->get("active") && kv->get("active")->is_bool(), "active");
    CHECK(kv->get("mode") && kv->get("mode")->is_string(), "mode");
    CHECK(kv->get("quant") && kv->get("quant")->is_string(), "quant");
    CHECK(kv->get("encrypted") && kv->get("encrypted")->is_bool(), "encrypted");
    CHECK(kv->get("async_prefetch") && kv->get("async_prefetch")->is_bool(), "async_prefetch");
    CHECK(kv->get("max_seq_len") && kv->get("max_seq_len")->is_number(), "max_seq_len");
    CHECK(kv->get("phys_gpu_tokens") && kv->get("phys_gpu_tokens")->is_number(), "phys_gpu_tokens");
    CHECK(kv->get("refresh_interval") && kv->get("refresh_interval")->is_number(), "refresh_interval");
    CHECK(kv->get("gpu_kv_bytes") && kv->get("gpu_kv_bytes")->is_number(), "gpu_kv_bytes");
    CHECK(kv->get("full_equiv_kv_bytes") && kv->get("full_equiv_kv_bytes")->is_number(), "full_equiv_kv_bytes");
    CHECK(kv->get("nvme_kv_bytes") && kv->get("nvme_kv_bytes")->is_number(), "nvme_kv_bytes");
    CHECK(kv->get("nvme_write_bytes") && kv->get("nvme_write_bytes")->is_number(), "nvme_write_bytes");
    CHECK(kv->get("nvme_read_bytes") && kv->get("nvme_read_bytes")->is_number(), "nvme_read_bytes");
    CHECK(kv->get("refreshes") && kv->get("refreshes")->is_number(), "refreshes");
    CHECK(kv->get("async_prefetch_hits") && kv->get("async_prefetch_hits")->is_number(), "async_prefetch_hits");
    CHECK(kv->get("io_wait_ms") && kv->get("io_wait_ms")->is_number(), "io_wait_ms");
    CHECK(kv->get("disk_prefix_hits") && kv->get("disk_prefix_hits")->is_number(), "disk_prefix_hits");
    CHECK(kv->get("disk_prefix_saves") && kv->get("disk_prefix_saves")->is_number(), "disk_prefix_saves");
    CHECK(kv->get("disk_prefix_bytes") && kv->get("disk_prefix_bytes")->is_number(), "disk_prefix_bytes");
    const auto* cache = c.json.get("expert_cache");
    const auto* slim = c.json.get("slim");
    CHECK(cache && cache->get("active") && !cache->get("active")->as_bool(true), "inactive cache");
    for (auto key : {"capacity_bytes", "resident_bytes", "expert_hit_rate", "layer_hit_rate",
                     "layer_traps", "ssd_read_bytes", "nvme_mirror_bytes", "l2_nvme_hits",
                     "l2_nvme_read_bytes", "l2_written_bytes", "l3_external_read_bytes", "io_wait_ms"}) {
      CHECK(cache->get(key) && cache->get(key)->is_number() && cache->get(key)->as_double() == 0, key);
    }
    CHECK(slim && slim->get("ready") && !slim->get("ready")->as_bool(true), "not ready");
    CHECK(slim->get("min_required_tokens") && slim->get("min_required_tokens")->as_int() == 16384, "threshold");
    CHECK(slim->get("model_fingerprint") && slim->get("model_fingerprint")->as_string("missing").empty(), "no fingerprint");
    for (auto key : {"observed_tokens", "retained_coverage", "current_gpu_bytes", "est_slim_gpu_bytes",
                     "est_standalone_file_bytes", "est_ext_ple_file_bytes"}) {
      CHECK(slim->get(key) && slim->get(key)->is_number() && slim->get(key)->as_double() == 0, key);
    }
  }
  const std::string path = "/v1/engine/autopilot";
  for (auto bad : {R"("kv_mode":"invalid")", R"("kv_quant":"bad")", R"("kv_refresh_interval":0)",
                   R"("kv_refresh_interval":129)", R"("kv_refresh_interval":1.5)", R"("persist_prefix_disk":0)",
                   R"("max_seq_len":-1)", R"("max_seq_len":262145)", R"("max_seq_len":"256")"}) {
    const std::string body = std::string(R"({"model":"test",)") + bad + "}";
    CHECK(c.request("POST", path, body) && c.status == 400, "invalid KV defaults");
    CHECK(c.request("POST", "/v1/engine/load", body) && c.status == 400, "invalid KV load");
  }
  CHECK(c.request("POST", path, R"({"kv_mode":"flash_kv","kv_quant":"q8_0","kv_refresh_interval":128,"persist_prefix_disk":false,"max_seq_len":262144})")
        && c.status == 200 && c.json.get("kv_mode")->as_string() == "flash_kv" &&
        c.json.get("kv_quant")->as_string() == "q8_0" && c.json.get("kv_refresh_interval")->as_int() == 128 &&
        !c.json.get("persist_prefix_disk")->as_bool(true), "apply KV defaults");
  CHECK(c.request("POST", "/v1/engine/load", R"({"model":"absent","kv_mode":"full","persist_prefix_disk":true})")
        && c.status == 404 && server.status().kv_mode == "flash_kv" && !server.status().persist_prefix_disk,
        "restore KV defaults after failure");
  CHECK(c.request("POST", path, R"({"memory_mode":"budget","memory_budget_bytes":12884901888,"enable_expert_profile":false,"reload_if_loaded":true})")
        && c.status == 200, "configure without resident model");
  CHECK(c.json.get("memory_budget_bytes")->as_int() == 12884901888LL && !server.status().enable_expert_profile,
        "64-bit budget and disabled profile");
  for (auto bad : {R"({"memory_mode":"bad"})", R"({"memory_mode":"full","memory_budget_bytes":-1})",
                   R"({"memory_budget_bytes":1.5})", R"({"enable_expert_profile":1})", R"({"reload_if_loaded":"yes"})"}) {
    CHECK(c.request("POST", path, bad) && c.status == 400, "reject invalid autopilot option");
  }
  CHECK(c.request("POST", "/v1/engine/load", R"({"model":"test","enable_mtp":false,"kv_refresh_interval":1,"max_seq_len":256})") && c.status == 200,
        "mock explicit load");
  CHECK(server.status().kv_refresh_interval == 1 && server.status().kv_quant == "q8_0" &&
        !server.status().persist_prefix_disk, "partial KV load inherits defaults");
  CHECK(c.json.get("external_volume") && c.json.get("external_volume")->is_bool(), "status has external_volume");
  CHECK(c.json.get("loading_model") && c.json.get("loading_model")->as_string("x").empty(), "loading_model cleared after load");
  CHECK(c.json.get("warm_done_bytes") && c.json.get("warm_done_bytes")->is_number(), "status has warm_done_bytes");
  CHECK(c.json.get("warm_total_bytes") && c.json.get("warm_total_bytes")->is_number(), "status has warm_total_bytes");
  CHECK(c.json.get("warm_bps") && c.json.get("warm_bps")->is_number(), "status has warm_bps");
  CHECK(c.request("GET", "/v1/models") && c.status == 200, "list models");
  CHECK(c.json.get("data") && c.json.get("data")->is_array() && !c.json.get("data")->arr.empty() &&
        c.json.get("data")->arr[0].get("external_volume") &&
        c.json.get("data")->arr[0].get("external_volume")->is_bool(), "model entry has external_volume");
  CHECK(server.status().memory_mode == "budget" && server.status().memory_budget_bytes == 12884901888ULL,
        "load inherits budget");
  CHECK(c.request("POST", path, R"({"memory_mode":"full","memory_budget_bytes":0,"reload_if_loaded":true})")
        && c.status == 200, "reload resident model");
  CHECK(server.status().loaded_model == "test" && !server.status().mtp_enabled &&
        !server.status().enable_expert_profile && server.status().memory_mode == "full", "reload preserves options");
  CHECK(c.request("POST", "/v1/engine/load", R"({"model":"absent","memory_mode":"auto"})") &&
        c.status == 404 && server.status().memory_mode == "full", "failed load preserves defaults");
  CHECK(c.request("POST", "/v1/engine/load", R"({"model":"test","memory_mode":"budget","memory_budget_bytes":8589934592,"enable_expert_profile":true})")
        && c.status == 200, "load overrides defaults");
  CHECK(c.request("POST", "/v1/engine/unload") && c.status == 200, "unload");
  CHECK(c.request("GET", "/v1/engine/status") && c.json.get("memory_mode")->as_string() == "budget" &&
        c.json.get("memory_budget_bytes")->as_int() == 8589934592LL && server.status().enable_expert_profile,
        "defaults survive unload");

  for (const std::string policy : {"uniform_q2", "random", "reap", "qerr", "hybrid"}) {
    CHECK(c.request("POST", path, R"({"memory_mode":"soft_moe","soft_moe_policy":")" + policy + R"("})") &&
          c.status == 200 && server.status().soft_moe_policy == policy, "accept SoftMoE policies");
  }
  const std::string load = "/v1/engine/load";
  CHECK(c.request("POST", load, R"({"model":"test","memory_mode":"soft_moe","soft_moe_policy":"q2"})") &&
        c.status == 200 && server.status().soft_moe_policy == "uniform_q2", "load normalizes policy");
  for (const auto& endpoint : {path, load}) {
    for (const auto* bad : {R"({"model":"test","soft_moe_policy":"bad","memory_mode":"full"})",
                            R"({"model":"test","soft_moe_policy":null})",
                            R"({"model":"test","soft_moe_policy":1})",
                            R"({"model":"test","memory_mode":"unknown","soft_moe_policy":"random"})"}) {
      CHECK(c.request("POST", endpoint, bad) && c.status == 400, "reject invalid mode or policy");
    }
  }
  CHECK(c.request("POST", load, R"({"model":"absent","memory_mode":"full","soft_moe_policy":"random"})") &&
        c.status == 404, "failed load with policy override");
  CHECK(c.request("POST", path, R"({"reload_if_loaded":true})") && c.status == 200, "reload with preserved defaults");
  CHECK(c.request("GET", "/v1/engine/status") && c.status == 200 &&
        c.json.get("memory_mode") && c.json.get("memory_mode")->as_string() == "soft_moe" &&
        c.json.get("soft_moe_policy") && c.json.get("soft_moe_policy")->as_string() == "uniform_q2",
        "invalid updates and failed load preserve policy and mode");
  const auto* sm = c.json.get("soft_moe");
  CHECK(sm && sm->is_object() && sm->obj.size() == 12, "complete SoftMoE stats");
  CHECK(sm->get("policy") && sm->get("policy")->is_string(), "runtime policy");
  for (auto key : {"active", "q2cache_hit"})
    CHECK(sm->get(key) && sm->get(key)->is_bool() && !sm->get(key)->b, "mock SoftMoE inactive");
  for (auto key : {"total_experts", "hot_native_experts", "cold_q2_experts", "hot_native_bytes",
                   "cold_q2_bytes", "orig_routed_bytes", "transcode_ms", "total_qerr_frob2", "retained_qerr_fraction"})
    CHECK(sm->get(key) && sm->get(key)->is_number() && sm->get(key)->as_double(-1) == 0, "mock SoftMoE counters");
  CHECK(c.request("POST", "/v1/engine/unload") && c.status == 200 &&
        server.status().soft_moe_policy == "uniform_q2" && !server.status().soft_moe.active,
        "unload retains configured policy");
}

void test_prune_lifecycle() {
  mdock::ServeConfig cfg;
  cfg.port = 0;
  mdock::ServeServer server(cfg);
  std::string err;
  CHECK(server.start(err), "start prune server");
  EngineClient c{server.bound_port(), 0, {}};
  const std::string path = "/v1/engine/prune";
  const std::string body = R"({"model":"mock","keep_ratio":0.5,"external_ple":false,"output_name":"test"})";
  CHECK(c.wait_for("idle"), "initially idle");
  for (auto bad : {"{}", R"({"model":"mock","keep_ratio":0})", R"({"model":"mock","keep_ratio":1.2})",
                   R"({"model":"mock","output_name":"../escape"})", R"({"model":"mock","external_ple":0})"}) {
    CHECK(c.request("POST", path, bad) && c.status == 400, "reject invalid prune");
  }
  CHECK(c.request("POST", path, body) && c.status == 202, "prune accepted");
  CHECK(c.json.get("id") && c.json.get("id")->as_string() == "prune-1" &&
        c.json.get("state")->as_string() == "running" && c.json.get("stage")->as_string() == "planning" &&
        c.json.get("source_model")->as_string() == "mock" && !c.json.get("external_ple")->as_bool(), "job snapshot");
  CHECK(c.request("POST", path, body) && c.status == 409, "reject overlapping job");
  CHECK(c.request("DELETE", path) && c.status == 200 && c.json.get("id")->as_string() == "prune-1", "cancel");
  CHECK(c.wait_for("cancelled") && c.json.get("output_model_id")->as_string().empty(), "cancel without output");
  CHECK(c.request("POST", path, body) && c.status == 202, "restart");
  CHECK(c.wait_for("done") && c.json.get("id")->as_string() == "prune-2", "completed second job");
  CHECK(c.json.get("progress")->as_double() == 1 && !c.json.get("output_model_id")->as_string().empty() &&
        !c.json.get("output_path")->as_string().empty() && c.json.get("error")->as_string().empty(), "published output");
  CHECK(c.json.get("orig_gpu_bytes")->as_int() == 2 * c.json.get("est_gpu_bytes")->as_int() &&
        c.json.get("est_file_bytes")->as_int() > c.json.get("est_gpu_bytes")->as_int(), "standalone estimates");
  CHECK(c.request("DELETE", path) && c.json.get("state")->as_string() == "done", "late cancel preserves done");
  CHECK(c.request("POST", path, body) && c.status == 202, "start before shutdown");
  server.stop();
  CHECK(server.start(err), "restart after shutdown");
  c.port = server.bound_port();
  CHECK(c.wait_for("cancelled"), "shutdown joined active job");
}

void test_embeddings_endpoint_float_base64_and_errors() {
  mdock::ServeConfig cfg;
  cfg.port = 0;
  cfg.embed_handler = [](const mdock::EmbedRequest& req,
                         std::vector<mdock::EmbedResponseItem>& out,
                         int& out_http_status, std::string& err) -> bool {
    if (req.model == "bad-arch") {
      out_http_status = 400;
      err = "unsupported embedding arch";
      return false;
    }
    for (size_t i = 0; i < req.inputs.size(); ++i) {
      mdock::EmbedResponseItem item;
      item.prompt_tokens = static_cast<int32_t>(req.inputs[i].size());
      item.embedding = {1.0f, 0.0f, static_cast<float>(i), 0.5f};
      out.push_back(std::move(item));
    }
    return true;
  };
  mdock::ServeServer server(cfg);
  std::string err;
  CHECK(server.start(err), "start embed server");
  EngineClient c{server.bound_port(), 0, {}};

  // Error cases
  for (auto bad : {"{}", R"({"model":"bge-m3"})", R"({"model":"bge-m3","input":[]})",
                   R"({"model":"bge-m3","input":[123]})",
                   R"({"model":"bge-m3","input":"hi","encoding_format":"xml"})",
                   R"({"model":"bge-m3","input":"hi","dimensions":0})",
                   R"({"model":"bad-arch","input":"hi"})"}) {
    CHECK(c.request("POST", "/v1/embeddings", bad) && c.status == 400, "reject invalid embed req");
  }

  // Single string float
  CHECK(c.request("POST", "/v1/embeddings", R"({"model":"bge-m3","input":"hello"})") && c.status == 200,
        "single float embed");
  CHECK(c.json.get("object")->as_string() == "list" &&
        c.json.get("data")->arr.size() == 1 &&
        c.json.get("data")->arr[0].get("embedding")->arr.size() == 4 &&
        c.json.get("usage")->get("prompt_tokens")->as_int() == 5,
        "single float embed payload");

  // Batch + dimensions truncation & L2 renorm
  CHECK(c.request("POST", "/v1/embeddings",
                  R"({"model":"bge-m3","input":["a","bb"],"dimensions":2})") && c.status == 200,
        "batch dim embed");
  CHECK(c.json.get("data")->arr.size() == 2 &&
        c.json.get("data")->arr[0].get("embedding")->arr.size() == 2 &&
        std::fabs(c.json.get("data")->arr[0].get("embedding")->arr[0].as_double() - 1.0) < 1e-6 &&
        c.json.get("usage")->get("total_tokens")->as_int() == 3,
        "batch dim payload");

  // Base64 encoding of {1.0f, 0.0f} -> 8 bytes -> 12 base64 chars ("AACAPwAAAAA=")
  CHECK(c.request("POST", "/v1/embeddings",
                  R"({"model":"bge-m3","input":"hi","dimensions":2,"encoding_format":"base64"})") &&
            c.status == 200,
        "base64 embed");
  CHECK(c.json.get("data")->arr[0].get("embedding")->is_string() &&
        c.json.get("data")->arr[0].get("embedding")->as_string() == "AACAPwAAAAA=",
        "base64 exact IEEE754 bytes");
}

void test_idle_unload_watchdog() {
  mdock::ServeConfig cfg;
  cfg.port = 0;
  cfg.idle_unload_sec = 1;
  cfg.models_handler = [] {
    mdock::LocalModelInfo item;
    item.id = "idle-test";
    item.arch = "qwen3";
    item.supported = true;
    return std::vector<mdock::LocalModelInfo>{item};
  };
  mdock::ServeServer server(cfg);
  std::string err;
  CHECK(server.start(err), "start idle watchdog server");
  EngineClient c{server.bound_port(), 0, {}};
  CHECK(c.request("POST", "/v1/engine/load", R"({"model":"idle-test"})") && c.status == 200,
        "load model for idle test");
  CHECK(server.status().loaded_model == "idle-test" && server.status().idle_unload_sec == 1,
        "loaded before timeout");
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  CHECK(server.status().loaded_model.empty(), "auto-unloaded after idle timeout");
  CHECK(c.request("POST", "/v1/engine/autopilot", R"({"idle_unload_sec":0})") && c.status == 200 &&
        c.json.get("idle_unload_sec")->as_int(-1) == 0,
        "disable idle timeout via autopilot");
}
#endif

void test_compute_qwen4_gpu_bytes_includes_soft_moe() {
  mdock::ExpertCacheStats cache{};
  cache.capacity_bytes = 2ULL << 30;
  mdock::SoftMoeStats soft{};
  soft.active = false;
  soft.hot_native_bytes = 7ULL << 30;
  soft.cold_q2_bytes = 6ULL << 30;
  const uint64_t dense = 2564100000ULL;
  const uint64_t repacked = 0ULL;
  const uint64_t vision = 1053935552ULL;

  CHECK(mdock::compute_qwen4_gpu_bytes(dense, repacked, cache, soft, vision) ==
            dense + cache.capacity_bytes + vision,
        "inactive soft_moe excluded from gpu_bytes");

  cache.capacity_bytes = 0;
  soft.active = true;
  CHECK(mdock::compute_qwen4_gpu_bytes(dense, repacked, cache, soft, 0) ==
            dense + soft.hot_native_bytes + soft.cold_q2_bytes,
        "active soft_moe hot+cold bytes included in gpu_bytes");
  CHECK(mdock::compute_qwen4_gpu_bytes(dense, repacked, cache, soft, vision) ==
            dense + soft.hot_native_bytes + soft.cold_q2_bytes + vision,
        "active soft_moe + vision_bytes summed without double counting");
}

}  // namespace

int main() {
  char home[] = "/tmp/mako-v10-s3-serve_test.XXXXXX";
  if (!::mkdtemp(home) || ::setenv("HOME", home, 1) != 0 ||
      ::setenv("MAKO_DATA_DIR", home, 1) != 0 || ::setenv("MAKO_MODELS_DIR", home, 1) != 0) return 1;
#ifdef MD_SERVE_MOCK_ONLY
  RUN_TEST(test_engine_environment_defaults);
  RUN_TEST(test_soft_moe_load_progress);
#endif
  RUN_TEST(test_json_parser_and_writer);
  RUN_TEST(test_think_splitter_starts_in_think_byte_by_byte);
  RUN_TEST(test_think_splitter_pre_think_random_chunks);
  RUN_TEST(test_think_splitter_plain_text_with_angle_brackets);
  RUN_TEST(test_think_splitter_qwen4_special_close_tag);
  RUN_TEST(test_token_loop_detector_and_think_state);
  RUN_TEST(test_compute_qwen4_gpu_bytes_includes_soft_moe);
  RUN_TEST(test_path_resolution);
  RUN_TEST(test_loopback_http_sse_and_cancel);
  RUN_TEST(test_sse_error_propagation_mid_stream);
  RUN_TEST(test_tool_call_parser_qwen4_xml);
  RUN_TEST(test_tool_call_parser_qwen3_hermes_json);
  RUN_TEST(test_loopback_tool_calling_http_and_sse);
#ifdef MD_SERVE_MOCK_ONLY
  RUN_TEST(test_content_parts);
  RUN_TEST(test_vision_content_parts);
  RUN_TEST(test_autopilot_defaults_and_reload);
  RUN_TEST(test_prune_lifecycle);
  RUN_TEST(test_embeddings_endpoint_float_base64_and_errors);
  RUN_TEST(test_idle_unload_watchdog);
#endif
  std::filesystem::remove_all(home);

  std::printf("\nSummary: %d passed, %d failed\n", g_passed, g_failed);
  return g_failed == 0 ? 0 : 1;
}
