#ifdef NDEBUG
#undef NDEBUG
#endif
#include "md_flash_kv.h"
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sys/stat.h>
#include <unistd.h>
using namespace mdock;
namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;
using Words = std::vector<uint16_t>;

static Bytes hex(const char* p) {
  Bytes v;
  while (*p) {
    unsigned x;
    assert(sscanf(p, "%2x", &x) == 1);
    v.push_back(x);
    p += 2;
  }
  return v;
}

static void test_env() {
  setenv("MAKO_KV_MODE", "FLASH-KV", 1);
  setenv("MAKO_KV_QUANT", "Q8_0", 1);
  setenv("MAKO_KV_REFRESH_INTERVAL", "128", 1);
  setenv("MAKO_KV_TAIL_EXACT", "0", 1);
  setenv("MAKO_KV_ASYNC_PREFETCH", "false", 1);
  setenv("MAKO_KV_PREFILL_EXACT", "on", 1);
  setenv("MAKO_KV_PERSIST_DISK", "0", 1);
  setenv("MAKO_KV_ENCRYPT", "off", 1);
  setenv("MAKO_KV_DISK_MAX_MIB", "77", 1);
  setenv("MAKO_KV_CACHE_DIR", "kv-test", 1);
  FlashKvConfig cfg;
  apply_flash_kv_env_overrides(cfg);
  assert(cfg.mode == FlashKvMode::FLASH_KV && cfg.quant == FlashKvQuant::Q8_0 &&
         cfg.refresh_interval == 128 && cfg.tail_exact_tokens == 0);
  assert(!cfg.async_prefetch && cfg.prefill_exact_all && !cfg.persist_prefix_disk && !cfg.encrypt_spill);
  assert(cfg.disk_cap_bytes == (77ull << 20) && cfg.cache_dir == "kv-test");
  setenv("MAKO_KV_REFRESH_INTERVAL", "129", 1);
  setenv("MAKO_KV_DISK_MAX_MIB", "-1", 1);
  apply_flash_kv_env_overrides(cfg);
  assert(cfg.refresh_interval == 128 && cfg.disk_cap_bytes == (77ull << 20));
  assert(QuestTieredKvManager::should_activate(cfg, 4096, false, 0));
  cfg.mode = FlashKvMode::FULL;
  assert(!QsaTieredKvManager::should_activate(cfg, 262144, true, 1));
}

static void test_gcm() {
  AesGcmSessionCipher cipher;
  std::string err;
  assert(cipher.init_ephemeral(err));
  std::array<uint8_t, 12> iv0, iv1;
  cipher.derive_nonce(4, 0, 0, 1, iv0.data());
  for (auto input : {std::array<uint32_t, 4>{4, 0, 0, 2}, {16, 0, 0, 1}, {4, 1, 0, 1}, {4, 0, 1, 1}}) {
    cipher.derive_nonce(input[0], input[1], input[2], input[3], iv1.data());
    assert(iv0 != iv1);
  }
  cipher.derive_nonce(4, 0, 0, (1ull << 32) + 1, iv1.data());
  assert(iv0 != iv1);
  auto check = [&](Bytes key, Bytes nonce, Bytes p, Bytes aad, Bytes expected, Bytes tag) {
    assert(cipher.init_from_key(key.data()));
    Bytes c(p.size()), t(16), out(p.size(), 17);
    assert(cipher.seal(nonce.data(), aad.data(), aad.size(), p.data(), p.size(), c.data(), t.data()));
    assert(c == expected && t == tag);
    t[15] ^= 1;
    assert(!cipher.open(nonce.data(), aad.data(), aad.size(), c.data(), c.size(), t.data(), out.data()));
    assert(out == Bytes(p.size(), 17));
    assert(
        cipher.open(nonce.data(), aad.data(), aad.size(), c.data(), c.size(), tag.data(), out.data()) &&
        out == p);
    cipher.shred();
    assert(!cipher.is_initialized() &&
           !cipher.seal(nonce.data(), nullptr, 0, nullptr, 0, nullptr, t.data()));
  };
  // GCM specification, cases 13 through 16. Public test inputs only.
  check(Bytes(32), Bytes(12), {}, {}, {}, hex("530f8afbc74536b9a963b4f1c4cb738b"));
  check(Bytes(32), Bytes(12), Bytes(16), {}, hex("cea7403d4d606b6e074ec5d3baf39d18"),
        hex("d0d1c8a799996bf0265b98b5d48ab919"));
  auto k = hex("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308"),
       iv = hex("cafebabefacedbaddecaf888");
  auto p =
      hex("d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72"
          "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255");
  auto c =
      hex("522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa"
          "8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662898015ad");
  check(k, iv, p, {}, c, hex("b094dac5d93471bdec1a502270e3cc6c"));
  p.resize(60);
  c.resize(60);
  check(k, iv, p, hex("feedfacedeadbeeffeedfacedeadbeefabaddad2"), c,
        hex("76fc6ece0f4e1768cddf8853bb2d551b"));
}

namespace mdock {
double quest_box_score(const uint16_t*, const uint16_t*, const uint16_t*, uint32_t);
}

static uint16_t half_bits(float f) {
  return std::bit_cast<uint16_t>(_Float16(f));
}

static double fp(uint16_t h) {
  return double(std::bit_cast<_Float16>(h));
}

static Words samples(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  Words v(n);
  for (auto& h : v) h = half_bits(float(int(rng() % 4097) - 2048) / 1024);
  return v;
}

static void quality(const Words& expected, const Words& got) {
  assert(expected.size() == got.size());
  double a = 0, b = 0, c = 0, m = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    double x = fp(expected[i]), y = fp(got[i]);
    m = std::max(m, std::abs(x - y));
    a += x * x;
    b += y * y;
    c += x * y;
  }
  double cosine = c / sqrt(a * b);
  printf("Q8 max_abs %.8f cosine %.9f\n", m, cosine);
  assert(m < 0.02 && cosine > 0.9999);
}

static void simulate_write(Words& gpu, const Words& src, uint32_t seq, uint32_t dim, uint32_t start,
                           uint32_t count) {
  for (unsigned h = 0; h < 2; ++h)
    for (unsigned pos = start; pos < start + count; ++pos) {
      auto in = src.data() + (h * seq + pos) * dim;
      auto dst = gpu.data() + h * 4160 * dim;
      memcpy(dst + (pos % 2048) * dim, in, dim * 2);
      if (pos < 64) memcpy(dst + (2048 + pos) * dim, in, dim * 2);
    }
}

static void qsa(FlashKvConfig cfg, uint32_t seed) {
  using M = QsaTieredKvManager;
  M m;
  std::string err;
  constexpr unsigned n = 8192, d = 256;
  assert(m.init(cfg, 1, n, 123, nullptr, err));
  assert(m.block_to_phys_buf(0) && m.max_blocks() == 2048 && m.n_attn_layers() == 1);
  auto map = m.block_to_phys_ptr(0);
  Words k(2 * 4160 * d), v(k.size()), sk = samples(n * 2 * d, seed), sv = samples(n * 2 * d, seed + 1),
                                      a, b;
  assert(map[0] == M::kUnmappedBlock && !m.prepare_write_range(0, 0, 0, 2049, k.data(), v.data(), err));
  for (unsigned pos = 0; pos < n;) {
    unsigned batch = std::min(n - pos, 128u);
    if (pos == 2176) {
      assert(m.prepare_write_range(0, pos, pos, 8, k.data(), v.data(), err));
      auto written = m.stats().nvme_write_bytes;
      assert(m.prepare_write_range(0, pos, pos, 8, k.data(), v.data(), err) &&
             written == m.stats().nvme_write_bytes);
      for (unsigned h = 0; h < 2; ++h) std::fill_n(k.data() + (h * 4160 + 128) * d, 8 * d, 0xffff);
      m.commit_tokens(0, pos, pos + 8);
      assert(map[544] == M::kUnmappedBlock && map[545] == M::kUnmappedBlock);
      batch = 3;
    }
    assert(m.prepare_write_range(0, pos, pos, batch, k.data(), v.data(), err));
    simulate_write(k, sk, n, d, pos, batch);
    simulate_write(v, sv, n, d, pos, batch);
    pos += batch;
    m.commit_tokens(0, pos, pos);
    assert(map[0] == 512 && map[15] == 527);
    if (pos == 2176) assert(map[16] == M::kUnmappedBlock && map[512] == 0);
  }
  auto st = m.stats();
  assert(st.nvme_kv_bytes ==
         1536ull * ((cfg.quant == FlashKvQuant::FP16 ? 8192 : 4352) + (cfg.encrypt_spill ? 16 : 0)));
  assert(st.encrypted == cfg.encrypt_spill && st.phys_gpu_tokens == 4160 &&
         st.gpu_kv_bytes == 4ull * 4160 * 512 + 4096);
  assert(m.should_trigger_refresh(0, 0, n) && !m.should_trigger_refresh(0, 1, n));
  std::array<uint32_t, 512> wanted;
  for (unsigned i = 0; i < 512; ++i) wanted[i] = i + 16;
  m.enqueue_async_prefetch(0, wanted.data(), 512);
  assert(m.has_inflight_prefetch(0));
  m.wait_all_async();
  assert(map[16] == M::kUnmappedBlock);
  assert(m.apply_completed_prefetch(0, k.data(), v.data(), false, err) && !m.has_inflight_prefetch(0));
  assert(m.stats().async_prefetch_hits == unsigned(cfg.async_prefetch));
  for (unsigned i = 1; i < 512; ++i) wanted[i] += 512;
  assert(m.ensure_blocks_resident_sync(0, wanted.data(), 512, k.data(), v.data(), err));
  for (auto logical : wanted) assert(map[logical] >= 528 && map[logical] < 1040);
  assert(map[17] == M::kUnmappedBlock);
  if (cfg.quant == FlashKvQuant::Q8_0) {
    Words cold, source;
    for (auto logical : wanted)
      for (unsigned h = 0; h < 2; ++h) {
        auto start = k.data() + (h * 4160 + map[logical] * 4) * d;
        auto original = sk.data() + (h * n + logical * 4) * d;
        cold.insert(cold.end(), start, start + 4 * d);
        source.insert(source.end(), original, original + 4 * d);
      }
    quality(source, cold);
  }
  assert(m.export_layer_kv(0, n, k.data(), v.data(), a, b, err));
  if (cfg.quant == FlashKvQuant::FP16) {
    assert(a == sk && b == sv);
  } else {
    quality(sk, a);
    quality(sv, b);
  }
  m.reset_session();
  assert(map[16] == M::kUnmappedBlock && m.stats().nvme_kv_bytes == 0);
  std::fill(k.begin(), k.end(), 0);
  std::fill(v.begin(), v.end(), 0);
  assert(m.import_layer_kv(0, n, sk.data(), sv.data(), k.data(), v.data(), err));
  Words ra, rb;
  assert(m.export_layer_kv(0, n, k.data(), v.data(), ra, rb, err) && ra == a && rb == b);
  m.enqueue_async_prefetch(0, wanted.data(), 512);
  m.close_and_shred();
  assert(!m.is_active());
}

static void quest(FlashKvConfig cfg) {
  QuestTieredKvManager m;
  std::string err;
  constexpr unsigned d = 64, n = 5003;
  assert(m.init(cfg, 1, 4, 2, d, n, nullptr, err));
  auto sk = samples(n * 2 * d, 71), sv = samples(n * 2 * d, 72), q = samples(8 * d, 73);
  Words k(2 * 4160 * d), v(k.size());
  uint32_t positions[4160];
  for (unsigned pos = 0; pos < n;) {
    unsigned count = std::min(129u, n - pos);
    assert(m.prepare_write_range(0, pos, pos, count, k.data(), v.data(), err));
    auto active = m.build_active_positions(0, pos, positions);
    assert(active <= 2112);
    for (unsigned i = 0; i < active; ++i) {
      auto p = positions[i];
      assert(p >= 2048 || ((p + 2048 - pos % 2048) % 2048) >= count);
    }
    simulate_write(k, sk, n, d, pos, count);
    simulate_write(v, sv, n, d, pos, count);
    pos += count;
    m.commit_tokens(0, pos, k.data());
  }
  std::vector<uint32_t> top;
  m.score_top_blocks(0, q.data(), 2, n / 16, top);
  std::vector<std::pair<double, unsigned>> expected;
  unsigned checked = 0;
  for (unsigned b = 4; b * 16 + 2048 < n; ++b) {
    double best = -INFINITY;
    for (unsigned h = 0; h < 8; ++h) {
      auto src = sk.data() + ((h % 4 / 2) * n + b * 16) * d;
      auto query = q.data() + h * d;
      uint16_t lo[d], hi[d];
      double reference = 0;
      for (unsigned j = 0; j < d; ++j) {
        double mn = INFINITY, mx = -INFINITY;
        for (unsigned t = 0; t < 16; ++t) {
          double x = fp(src[t * d + j]);
          mn = std::min(mn, x);
          mx = std::max(mx, x);
        }
        lo[j] = half_bits(mn);
        hi[j] = half_bits(mx);
        reference += std::max(fp(query[j]) * mn, fp(query[j]) * mx);
      }
      double score = quest_box_score(query, lo, hi, d);
      assert(score == reference);
      best = std::max(best, score);
      for (unsigned t = 0; t < 16; ++t) {
        double dot = 0;
        for (unsigned j = 0; j < d; ++j) dot += fp(query[j]) * fp(src[t * d + j]);
        assert(dot <= score);
        ++checked;
      }
    }
    expected.emplace_back(-best, b);
  }
  assert(checked >= 10000);
  printf("Quest %u pairs, zero violations\n", checked);
  std::sort(expected.begin(), expected.end());
  assert(top.size() == 128);
  for (unsigned i = 0; i < 128; ++i) assert(top[i] == expected[i].second);
  m.enqueue_async_prefetch(0, top.data(), top.size());
  assert(m.apply_completed_prefetch(0, k.data(), v.data(), true, err));
  unsigned active = m.build_active_positions(0, n, positions);
  assert(active == 4160 - (16 - n % 16));
  std::sort(positions, positions + active);
  assert(positions[active - 1] < 4160 &&
         std::adjacent_find(positions, positions + active) == positions + active);
  size_t stride = n * d * 2 + 7;
  Bytes a(stride * 2, 77), b(stride * 2, 77);
  assert(m.export_layer_kv(0, n, k.data(), v.data(), a.data(), b.data(), stride, err));
  for (unsigned i = 0; i < 2; ++i) {
    assert(!memcmp(a.data() + i * stride, sk.data() + i * n * d, n * d * 2));
    assert(!memcmp(b.data() + i * stride, sv.data() + i * n * d, n * d * 2));
  }
  m.reset_session();
  assert(m.import_layer_kv(0, n, a.data(), b.data(), stride, k.data(), v.data(), err));
  Bytes c(a.size(), 77), e(b.size(), 77);
  assert(m.export_layer_kv(0, n, k.data(), v.data(), c.data(), e.data(), stride, err) && c == a &&
         e == b);
}

static void snapshots(const fs::path& dir, FlashKvQuant quant) {
  std::string err;
  HybridDiskSnapshot s, out;
  s.model_fingerprint = 42;
  for (int i = 0; i < 80; ++i) s.tokens.push_back(141733 + i * 13);
  s.last_res_hc = {1, 2, 3};
  s.ple_conv_hist = {4, 5};
  s.gdn_state = {{}};
  s.gdn_state[0].resize(524288, 0.75f);
  s.gdn_conv_hist = {{6}};
  s.attn_kv.resize(1);
  auto& l = s.attn_kv[0];
  l.k_fp16 = samples(512 * 80, 44);
  l.v_fp16 = samples(512 * 80, 45);
  l.idx_k_pool = samples(20 * 128, 46);
  s.has_mtp_kv = true;
  s.mtp_kv = l;
  auto ids = s.tokens;
  ids.push_back(398);
  uint64_t first = 0;
  {
    PersistentHybridPrefixStore store;
    assert(store.init(dir, 0, quant, err) && store.save_snapshot(s, err));
    first = store.total_disk_bytes();
    assert(first > 2 * 1024 * 1024 && store.saves() == 1);
  }
  fs::path original;
  for (auto& f : fs::directory_iterator(dir)) {
    struct stat st{};
    assert(!stat(f.path().c_str(), &st) && (st.st_mode & 0777) == 0600);
    if (f.path().extension() != ".mkvc") continue;
    original = f.path();
    assert(original.filename().string().size() == 69);
    std::ifstream in(original, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), {});
    assert(bytes.size() == first && bytes.find(std::string((const char*)s.tokens.data(),
                                                           s.tokens.size() * 4)) == std::string::npos);
  }
  PersistentHybridPrefixStore store;
  assert(store.init(dir, first * 2, quant, err));
  struct stat st{};
  assert(!stat(dir.c_str(), &st) && (st.st_mode & 0777) == 0700);
  auto repeated = s;
  repeated.last_res_hc.resize(2 * first);
  assert(!store.save_snapshot(repeated, err) && store.total_disk_bytes() == first);
  auto load = [&](unsigned len, bool mtp) {
    return store.load_longest_prefix(42, ids, len, mtp, out, err);
  };
  assert(!load(79, false) && !store.load_longest_prefix(43, ids, 81, false, out, err));
  assert(load(81, true) && out.tokens == s.tokens && out.gdn_state == s.gdn_state &&
         out.mtp_kv.idx_k_pool == l.idx_k_pool);
  if (quant == FlashKvQuant::FP16)
    assert(out.attn_kv[0].v_fp16 == l.v_fp16 && out.mtp_kv.k_fp16 == l.k_fp16);
  else
    quality(l.k_fp16, out.attn_kv[0].k_fp16);
  s.has_mtp_kv = false;
  s.tokens.resize(64);
  l.k_fp16.resize(64 * 512);
  l.v_fp16.resize(64 * 512);
  l.idx_k_pool.resize(16 * 128);
  assert(store.save_snapshot(s, err) && load(79, false) && out.tokens.size() == 64 && !load(79, true));
  assert(load(81, false) && out.tokens.size() == 80);
  s.tokens[0] += 7;
  assert(store.save_snapshot(s, err) && store.total_disk_bytes() <= 2 * first);
  assert(!load(79, false) && load(81, true));
  auto tamper = [&](size_t offset) {
    std::fstream file(original, std::ios::binary | std::ios::in | std::ios::out);
    file.seekg(offset);
    char ch;
    file.get(ch);
    file.seekp(offset);
    file.put(ch ^ 1);
    assert(file.good());
  };
  tamper(first - 1);
  assert(!load(81, true) && !err.empty());
  tamper(first - 1);
  tamper(32);
  assert(!load(81, true) && !err.empty());
  auto bytes = store.total_disk_bytes();
  assert(store.clear_all() == bytes && store.total_disk_bytes() == 0);
}

int main() {
  test_env();
  test_gcm();
  puts("GCM OK");
  char path[] = "/tmp/mako-kv-test-XXXXXX";
  assert(mkdtemp(path));
  FlashKvConfig cfg;
  cfg.cache_dir = path;
  cfg.mode = FlashKvMode::FLASH_KV;
  for (auto quant : {FlashKvQuant::FP16, FlashKvQuant::Q8_0}) {
    cfg.quant = quant;
    qsa(cfg, 17);
    snapshots(path, quant);
  }
  cfg.quant = FlashKvQuant::FP16;
  quest(cfg);
  cfg.async_prefetch = false;
  qsa(cfg, 17);
  cfg.encrypt_spill = false;
  qsa(cfg, 17);
  cfg.encrypt_spill = true;
  cfg.async_prefetch = true;
  cfg.quant = FlashKvQuant::Q8_0;
  for (unsigned seed : {29, 41}) qsa(cfg, seed);
  fs::remove_all(path);
  puts("Flash KV tests passed");
}
