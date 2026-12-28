#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <unistd.h>

// The frozen md_expert.h references ExpertProfile before its definition.
namespace mdock { class ExpertProfile; }

#include "md_serve.h"

namespace {

int g_sig_pipe[2] = {-1, -1};

void handle_termination_signal(int /*sig*/) {
  if (g_sig_pipe[1] >= 0) {
    char b = 'x';
    ssize_t ignored = ::write(g_sig_pipe[1], &b, 1);
    (void)ignored;
  }
}

void print_usage(const char* prog) {
  std::fprintf(stderr,
               "Usage: %s [options]\n"
               "  --host <addr>             Bind host (default: 127.0.0.1)\n"
               "  --port <port>             Bind port (default: 17322, 0 for ephemeral)\n"
               "  --parent <pid>            Exit cleanly if parent PID dies\n"
               "  --shader-dir <dir>        Override Metal shader directory\n"
               "  --cache-dir <dir>         Override Metal binary archive cache directory\n"
               "  --max-seq <n>             Default max_seq_len (default: 8192)\n"
               "  --memory-mode <auto|full|budget|soft_moe> (default: auto)\n"
               "  --soft-moe-policy <hybrid|uniform_q2|random|reap|qerr> (default: hybrid)\n"
               "  --preload <model>         Preload a model after starting listener\n"
               "  --no-mtp                  Disable Qwen4 blk.40 MTP speculative decoding\n"
               "  --no-unload-on-critical   Keep model loaded on macOS CRITICAL memory pressure\n"
               "  --help                    Show this help message\n",
               prog);
}

}  // namespace

int main(int argc, char** argv) {
  mdock::ServeConfig cfg;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--host" && i + 1 < argc) {
      cfg.host = argv[++i];
    } else if (a == "--port" && i + 1 < argc) {
      cfg.port = std::atoi(argv[++i]);
    } else if (a == "--parent" && i + 1 < argc) {
      cfg.parent_pid = std::atoi(argv[++i]);
    } else if (a == "--shader-dir" && i + 1 < argc) {
      cfg.shader_dir = argv[++i];
    } else if (a == "--cache-dir" && i + 1 < argc) {
      cfg.cache_dir = argv[++i];
    } else if (a == "--max-seq" && i + 1 < argc) {
      int v = std::atoi(argv[++i]);
      if (v >= 256) cfg.default_max_seq_len = static_cast<uint32_t>(v);
    } else if (a == "--memory-mode" && i + 1 < argc) {
      cfg.memory_mode = argv[++i];
      if (cfg.memory_mode != mdock::expert_memory_mode_name(mdock::parse_expert_memory_mode(cfg.memory_mode))) {
        std::fprintf(stderr, "Invalid --memory-mode\n");
        return 2;
      }
    } else if (a == "--soft-moe-policy" && i + 1 < argc) {
      mdock::SoftMoePolicy policy;
      if (!mdock::parse_soft_moe_policy(argv[++i], policy)) {
        std::fprintf(stderr, "Invalid --soft-moe-policy\n");
        return 2;
      }
      cfg.soft_moe_policy = mdock::soft_moe_policy_name(policy);
    } else if (a == "--preload" && i + 1 < argc) {
      cfg.preload_model = argv[++i];
    } else if (a == "--no-mtp") {
      cfg.default_enable_mtp = false;
    } else if (a == "--no-unload-on-critical") {
      cfg.unload_on_critical = false;
    } else if (a == "--help" || a == "-h") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
      print_usage(argv[0]);
      return 2;
    }
  }

  if (::pipe(g_sig_pipe) != 0) {
    std::fprintf(stderr, "Failed to initialize signal pipe\n");
    return 1;
  }

  struct sigaction sa {};
  sa.sa_handler = handle_termination_signal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  ::sigaction(SIGINT, &sa, nullptr);
  ::sigaction(SIGTERM, &sa, nullptr);
  ::signal(SIGPIPE, SIG_IGN);

  mdock::ServeServer server(cfg);
  std::string err;
  if (!server.start(err)) {
    std::fprintf(stderr, "{\"ok\":false,\"error\":%s}\n", mdock::json::quote_string(err).c_str());
    ::close(g_sig_pipe[0]);
    ::close(g_sig_pipe[1]);
    return 1;
  }

  // Emit single startup JSON line and flush stdout once listening.
  std::printf("{\"ok\":true,\"host\":%s,\"port\":%d,\"pid\":%d}\n",
              mdock::json::quote_string(server.bound_host()).c_str(),
              server.bound_port(),
              static_cast<int>(::getpid()));
  std::fflush(stdout);

  // Signal watcher converts SIGINT/SIGTERM into clean async-safe server.stop().
  std::thread sig_thread([&server]() {
    char b = 0;
    while (::read(g_sig_pipe[0], &b, 1) < 0) {
      if (errno != EINTR) break;
    }
    if (b == 'x') {
      server.stop();
    }
  });

  // Optional background preload after listener is live so /health responds immediately.
  std::thread preload_thread;
  if (!cfg.preload_model.empty()) {
    std::string model = cfg.preload_model;
    uint32_t seq_len = cfg.default_max_seq_len;
    bool enable_mtp = cfg.default_enable_mtp;
    preload_thread = std::thread([&server, model, seq_len, enable_mtp]() {
      std::string load_err;
      if (!server.load_model(model, seq_len, enable_mtp, load_err)) {
        std::fprintf(stderr, "[md_serve] preload '%s' failed: %s\n", model.c_str(),
                     load_err.c_str());
      } else {
        std::fprintf(stderr, "[md_serve] preloaded '%s'\n", model.c_str());
      }
    });
  }

  server.wait();

  if (preload_thread.joinable()) {
    preload_thread.join();
  }

  // Wake signal watcher if exit came from parent watchdog rather than SIGINT/SIGTERM.
  char done_byte = 'd';
  ssize_t ignored = ::write(g_sig_pipe[1], &done_byte, 1);
  (void)ignored;
  if (sig_thread.joinable()) {
    sig_thread.join();
  }

  server.stop();
  ::close(g_sig_pipe[0]);
  ::close(g_sig_pipe[1]);
  return 0;
}
