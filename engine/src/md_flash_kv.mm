#define __STDC_WANT_LIB_EXT1__ 1
#include "md_flash_kv.h"
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <CommonCrypto/CommonHMAC.h>
#include <Security/SecRandom.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <atomic>
#include <bit>
#include <cstring>
#include <cstdlib>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_set>

namespace mdock {
namespace {
namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;
using Words = std::vector<uint16_t>;

bool fail(std::string& err, const char* msg) {
  err = msg;
  return false;
}

struct File {
  int fd = -1;

  explicit File(int f = -1) : fd(f) {}

  File(const File&) = delete;

  ~File() {
    if (fd >= 0) close(fd);
  }

  bool lock() { return fd >= 0 && flock(fd, LOCK_EX) == 0; }
};

bool transfer(int fd, bool write, void* buf, size_t len, off_t offset) {
  auto p = static_cast<uint8_t*>(buf);
  while (len) {
    ssize_t n = write ? pwrite(fd, p, len, offset) : pread(fd, p, len, offset);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    p += n;
    len -= n;
    offset += n;
  }
  return true;
}

template <class T>
void wipe(T& x) {
  memset_s(&x, sizeof x, 0, sizeof x);
}

bool random_bytes(void* p, size_t n) {
  return SecRandomCopyBytes(kSecRandomDefault, n, static_cast<uint8_t*>(p)) == 0;
}

std::string env(const char* key) {
  const char* s = getenv(key);
  return s ? s : "";
}
}  // namespace

void apply_flash_kv_env_overrides(FlashKvConfig& c) {
  parse_flash_kv_mode(env("MAKO_KV_MODE"), c.mode);
  parse_flash_kv_quant(env("MAKO_KV_QUANT"), c.quant);
  auto number = [](const char* key, uint64_t lo, uint64_t hi, uint64_t fallback) {
    auto s = env(key);
    uint64_t n = 0;
    auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size() && n >= lo && n <= hi ? n : fallback;
  };
  c.refresh_interval = number("MAKO_KV_REFRESH_INTERVAL", 1, 128, c.refresh_interval);
  c.tail_exact_tokens = number("MAKO_KV_TAIL_EXACT", 0, UINT32_MAX, c.tail_exact_tokens);
  auto mib = number("MAKO_KV_DISK_MAX_MIB", 0, UINT64_MAX >> 20, UINT64_MAX);
  if (mib != UINT64_MAX) c.disk_cap_bytes = mib << 20;
  auto flag = [](const char* key, bool& v) {
    auto s = env(key);
    for (char& ch : s) ch = std::tolower((unsigned char)ch);
    if (s == "1" || s == "true" || s == "on" || s == "yes") v = true;
    if (s == "0" || s == "false" || s == "off" || s == "no") v = false;
  };
  flag("MAKO_KV_ASYNC_PREFETCH", c.async_prefetch);
  flag("MAKO_KV_PREFILL_EXACT", c.prefill_exact_all);
  flag("MAKO_KV_ENCRYPT", c.encrypt_spill);
  flag("MAKO_KV_PERSIST_DISK", c.persist_prefix_disk);
  auto dir = env("MAKO_KV_CACHE_DIR");
  if (!dir.empty()) c.cache_dir = dir;
}

std::string resolve_flash_kv_cache_dir(const std::string& path) {
  fs::path dir = path;
  if (dir.empty()) {
    auto home = env("HOME");
    if (home.empty()) return {};
    dir = fs::path(home) / "Library/Caches/Mako/kv_cache";
  }
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (ec) return {};
  File folder(open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  struct stat st{};
  if (folder.fd < 0 || fstat(folder.fd, &st) || st.st_uid != geteuid()) return {};
  if ((st.st_mode & 0777) != 0700) {
    // Never change permissions on a populated, unrelated directory.
    if (!fs::is_empty(dir, ec) || ec || fchmod(folder.fd, 0700)) return {};
  }
  return dir.string();
}

namespace {
using Block = uint8x16_t;
using Poly = unsigned __int128;

// Reflect bits within bytes so coefficient zero occupies the low bit on ARM64.
Poly reflect(Block b) {
  return std::bit_cast<Poly>(vrbitq_u8(b));
}

Poly multiply(Poly x, Poly y) {
  uint64_t a = x, b = x >> 64, c = y, d = y >> 64;
  Poly lo = vmull_p64(a, c), hi = vmull_p64(b, d);
  Poly mid = vmull_p64(a ^ b, c ^ d) ^ lo ^ hi;
  lo ^= mid << 64;
  hi ^= mid >> 64;
  // x^128 = x^7 + x^2 + x + 1. Fold the remaining seven high bits once more.
  Poly upper = vmull_p64(hi >> 64, 0x87);
  return lo ^ vmull_p64(uint64_t(hi), 0x87) ^ (upper << 64) ^ vmull_p64(upper >> 64, 0x87);
}

void mac(const uint8_t* key, const void* data, size_t len, uint8_t* out) {
  CCHmac(kCCHmacAlgSHA256, key, 32, data, len, out);
}
}  // namespace

struct AesGcmSessionCipher::Impl {
  Block rk[15]{};
  Poly h = 0;
  uint8_t name_key[32]{}, nonce_key[32]{};
  bool ready = false;

  Block encrypt(Block x) const {
    for (int i = 0; i < 13; ++i) x = vaesmcq_u8(vaeseq_u8(x, rk[i]));
    return vaeseq_u8(x, rk[13]) ^ rk[14];
  }

  bool setup(const uint8_t* key) {
    uint32_t w[60];
    memcpy(w, key, 32);
    unsigned rc = 1;
    for (int i = 8; i < 60; ++i) {
      uint32_t t = w[i - 1];
      if (i % 4 == 0) {
        // Equal columns make ShiftRows a no-op in the hardware SubWord.
        Block u = vaeseq_u8(vreinterpretq_u8_u32(vdupq_n_u32(t)), vdupq_n_u8(0));
        t = vgetq_lane_u32(vreinterpretq_u32_u8(u), 0);
        if (i % 8 == 0) {
          t = std::rotr(t, 8) ^ rc;
          rc <<= 1;
        }
      }
      w[i] = w[i - 8] ^ t;
    }
    memcpy(rk, w, sizeof w);
    wipe(w);
    Block zero = vdupq_n_u8(0), check = encrypt(zero);
    h = reflect(check);
    // Verify the expanded schedule in both directions before enabling the session.
    check = vaesimcq_u8(vaesdq_u8(check, rk[14]));
    for (int i = 13; i > 1; --i) check = vaesimcq_u8(vaesdq_u8(check, vaesimcq_u8(rk[i])));
    check = vaesdq_u8(check, vaesimcq_u8(rk[1])) ^ rk[0];
    if (vmaxvq_u8(check)) return false;
    uint8_t salt[32], prk[32];
    constexpr char label[] = "Mako Flash KV v1";
    CC_SHA256(label, sizeof(label) - 1, salt);
    mac(salt, key, 32, prk);
    mac(prk, "name\1", 5, name_key);
    mac(prk, "nonce\1", 6, nonce_key);
    wipe(prk);
    return ready = true;
  }

  Block tag(const uint8_t* nonce, const void* aad, size_t al, const void* ct, size_t n) const {
    Poly s = 0;
    auto update = [&](const void* data, size_t len) {
      auto p = static_cast<const uint8_t*>(data);
      while (len >= 16) {
        s = multiply(s ^ reflect(vld1q_u8(p)), h);
        p += 16;
        len -= 16;
      }
      if (len) {
        Block tail{};
        memcpy(&tail, p, len);
        s = multiply(s ^ reflect(tail), h);
      }
    };
    update(aad, al);
    update(ct, n);
    uint64_t lengths[] = {__builtin_bswap64(al * 8), __builtin_bswap64(n * 8)};
    update(lengths, 16);
    Block j{};
    memcpy(&j, nonce, 12);
    j[15] = 1;
    return encrypt(j) ^ vrbitq_u8(std::bit_cast<Block>(s));
  }

  void ctr(const uint8_t* nonce, const void* src, void* dst, size_t n) const {
    auto p = static_cast<const uint8_t*>(src);
    auto q = static_cast<uint8_t*>(dst);
    uint32x4_t counter{};
    memcpy(&counter, nonce, 12);
    for (uint32_t i = 2; n; ++i) {
      counter[3] = __builtin_bswap32(i);
      Block pad = encrypt(vreinterpretq_u8_u32(counter));
      if (n < 16) {
        for (size_t j = 0; j < n; ++j) q[j] = p[j] ^ pad[j];
        break;
      }
      vst1q_u8(q, pad ^ vld1q_u8(p));
      p += 16;
      q += 16;
      n -= 16;
    }
  }

  bool valid(const void* nonce, const void* aad, size_t al, const void* src, size_t n, const void* dst,
             const void* tag) const {
    return ready && nonce && tag && (!al || aad) && (!n || (src && dst)) && al <= UINT64_MAX / 8 &&
           n <= (1ull << 36) - 32;
  }
};

using Cipher = AesGcmSessionCipher;

AesGcmSessionCipher::AesGcmSessionCipher() : impl_(new Impl) {}

AesGcmSessionCipher::~AesGcmSessionCipher() {
  shred();
}

void Cipher::shred() {
  wipe(*impl_);
}

bool Cipher::is_initialized() const {
  return impl_->ready;
}

bool Cipher::init_from_key(const uint8_t key[32]) {
  shred();
  if (key && impl_->setup(key)) return true;
  shred();
  return false;
}

bool Cipher::init_ephemeral(std::string& err) {
  shred();
  uint8_t k[32];
  bool ok = random_bytes(k, 32) && init_from_key(k);
  wipe(k);
  return ok || fail(err, "KV session key initialization failed");
}

bool Cipher::init_or_create_keyfile(const std::string& path, std::string& err) {
  shred();
  File f(::open(path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 0600));
  struct stat st{};
  if (!f.lock() || fstat(f.fd, &st) || !S_ISREG(st.st_mode) || st.st_nlink != 1 ||
      st.st_uid != geteuid() || (st.st_mode & 0777) != 0600)
    return fail(err, "Invalid KV key file or permissions");
  uint8_t k[32];
  bool ok = st.st_size == 0 ? (random_bytes(k, 32) && transfer(f.fd, true, k, 32, 0) && !fsync(f.fd))
                            : (st.st_size == 32 && transfer(f.fd, false, k, 32, 0));
  ok = ok && init_from_key(k);
  wipe(k);
  return ok || fail(err, "KV key file initialization failed");
}

void Cipher::hmac_sha256(const void* data, size_t len, uint8_t out[32]) const {
  if (impl_->ready)
    mac(impl_->name_key, data, len, out);
  else
    memset(out, 0, 32);
}

void Cipher::derive_nonce(uint32_t d, uint32_t l, uint32_t b, uint64_t e, uint8_t out[12]) const {
  uint32_t input[] = {d, l, b, uint32_t(e), uint32_t(e >> 32)};
  uint8_t digest[32]{};
  if (impl_->ready) mac(impl_->nonce_key, input, sizeof input, digest);
  memcpy(out, digest, 12);
  wipe(digest);
}

bool Cipher::seal(const uint8_t nonce[12], const void* a, size_t al, const void* p, size_t n, void* c,
                  uint8_t tag[16]) const {
  if (!impl_->valid(nonce, a, al, p, n, c, tag)) return false;
  impl_->ctr(nonce, p, c, n);
  vst1q_u8(tag, impl_->tag(nonce, a, al, c, n));
  return true;
}

bool Cipher::open(const uint8_t nonce[12], const void* a, size_t al, const void* c, size_t n,
                  const uint8_t tag[16], void* p) const {
  if (!impl_->valid(nonce, a, al, c, n, p, tag)) return false;
  Block computed = impl_->tag(nonce, a, al, c, n);
  if (timingsafe_bcmp(&computed, tag, 16)) return false;
  impl_->ctr(nonce, c, p, n);
  return true;
}

namespace {
float fp(uint16_t x) {
  return float(std::bit_cast<_Float16>(x));
}

uint16_t half_bits(float x) {
  return std::bit_cast<uint16_t>(_Float16(x));
}

using Quant = FlashKvQuant;

size_t packed_size(size_t n, Quant q) {
  return q == Quant::FP16 ? n * 2 : (n + 31) / 32 * 34;
}

bool pack(const uint16_t* src, size_t n, Quant q, uint8_t* dst) {
  if (q == Quant::FP16) {
    memcpy(dst, src, n * 2);
    return true;
  }
  for (size_t i = 0; i < n; i += 32, dst += 34) {
    size_t count = std::min(n - i, size_t(32));
    float m = 0;
    for (size_t j = 0; j < count; ++j) {
      float x = fp(src[i + j]);
      if (!std::isfinite(x)) return false;
      m = std::max(m, std::abs(x));
    }
    float scale = m / 127;
    uint16_t d = half_bits(scale);
    memcpy(dst, &d, 2);
    for (size_t j = 0; j < 32; ++j)
      dst[j + 2] = j < count && m ? int8_t(std::round(fp(src[i + j]) / scale)) : 0;
  }
  return true;
}

void unpack(const uint8_t* src, size_t n, Quant q, uint16_t* dst) {
  if (q == Quant::FP16) {
    memcpy(dst, src, n * 2);
    return;
  }
  for (size_t i = 0; i < n; i += 32, src += 34) {
    uint16_t d;
    memcpy(&d, src, 2);
    for (size_t j = 0; j < std::min(n - i, size_t(32)); ++j)
      dst[i + j] = half_bits(std::clamp(fp(d) * int8_t(src[2 + j]), -65504.f, 65504.f));
  }
}

// Fixed little-endian header. The random file id binds the authenticated
// metadata to each numbered chunk, including when replacing the same prefix.
struct Header {
  char magic[4] = {'M', 'K', 'V', 'C'};
  uint32_t version = 1;
  uint8_t id[24]{};
  uint64_t model = 0, token_bytes = 0, state_bytes = 0, kv_bytes = 0;
  uint32_t quant = 0, seq = 0, recr = 0, attn = 0, mtp = 0, reserved = 0;
};

static_assert(offsetof(Header, model) == 32 && sizeof(Header) == 88);
constexpr size_t chunk = 1 << 20;
constexpr size_t header_size = sizeof(Header) + 16;

uint64_t disk_size(const Header& h) {
  uint64_t n = h.token_bytes + h.state_bytes + h.kv_bytes;
  return header_size + n + 16 * ((n + chunk - 1) / chunk);
}

struct Stream {
  Cipher& cipher;
  int fd;
  Header header;
  uint64_t offset = 0;
  uint32_t counter = 0;
  Bytes buf{};
  size_t pos = 0, available = 0;

  bool crypt(bool writing, size_t n) {
    uint8_t digest[32], tag[16];

    struct {
      Header h;
      uint64_t index;
    } aad{header, counter++};

    cipher.hmac_sha256(&aad, sizeof aad, digest);
    if (buf.empty()) buf.resize(chunk);
    if (writing) {
      if (!cipher.seal(digest, &aad, sizeof aad, buf.data(), n, buf.data(), tag) ||
          !transfer(fd, true, buf.data(), n, offset) || !transfer(fd, true, tag, 16, offset + n))
        return false;
    } else if (!transfer(fd, false, buf.data(), n, offset) ||
               !transfer(fd, false, tag, 16, offset + n) ||
               !cipher.open(digest, &aad, sizeof aad, buf.data(), n, tag, buf.data()))
      return false;
    offset += n + 16;
    pos = 0;
    available = n;
    return true;
  }

  bool begin(bool writing) {
    // Keep magic, format version and random file id public. Encrypt the
    // model, length, flags and section sizes before indexing the snapshot.
    constexpr size_t prefix = offsetof(Header, model);
    constexpr size_t body = sizeof(Header) - prefix;
    Header wire = header;
    uint8_t digest[32], tag[16];
    if (!writing &&
        (!transfer(fd, false, &wire, sizeof wire, 0) || !transfer(fd, false, tag, 16, sizeof wire)))
      return false;
    cipher.hmac_sha256(&wire, prefix, digest);
    auto metadata = reinterpret_cast<uint8_t*>(&wire) + prefix;
    if (writing) {
      if (!cipher.seal(digest, &wire, prefix, metadata, body, metadata, tag) ||
          !transfer(fd, true, &wire, sizeof wire, 0) || !transfer(fd, true, tag, 16, sizeof wire))
        return false;
    } else {
      if (!cipher.open(digest, &wire, prefix, metadata, body, tag, metadata)) return false;
      header = wire;
    }
    counter = 1;
    offset = header_size;
    return true;
  }

  bool write(const void* data, size_t n) {
    auto p = static_cast<const uint8_t*>(data);
    if (buf.empty()) buf.resize(chunk);
    while (n) {
      size_t take = std::min(chunk - pos, n);
      memcpy(buf.data() + pos, p, take);
      pos += take;
      p += take;
      n -= take;
      if (pos == chunk && !crypt(true, chunk)) return false;
    }
    return true;
  }

  uint64_t remaining() const {
    uint64_t total = header.token_bytes + header.state_bytes + header.kv_bytes;
    return total - (offset - header_size - 16ull * (counter - 1)) + (available - pos);
  }

  bool read(void* data, size_t n) {
    auto p = static_cast<uint8_t*>(data);
    if (n > remaining()) return false;
    while (n) {
      if (pos == available && !crypt(false, std::min<uint64_t>(chunk, remaining()))) return false;
      size_t take = std::min(available - pos, n);
      memcpy(p, buf.data() + pos, take);
      pos += take;
      p += take;
      n -= take;
    }
    return true;
  }
};
// Serialize in bounded segments so a long prefix never needs a second full
// snapshot in memory. A sizing pass uses the same field order as read/write.
enum class Pass { Size, Write, Read };

template <Pass P, class Snapshot>
bool payload(Snapshot& s, Header& h, Stream* io) {
  using Size = uint64_t;
  auto field = [&](auto& v, bool quantize = false) {
    using T = typename std::decay_t<decltype(v)>::value_type;
    Size n = v.size();
    auto q = quantize ? Quant(h.quant) : Quant::FP16;
    auto bytes = [&](Size count) { return quantize ? packed_size(count, q) : count * sizeof(T); };
    if constexpr (P == Pass::Size) {
      if (quantize)
        h.kv_bytes += 8 + bytes(n);
      else
        h.state_bytes += 8 + bytes(n);
      return true;
    } else if constexpr (P == Pass::Read) {
      if (!io->read(&n, 8) || n > (1ull << 32) || bytes(n) > io->remaining()) return false;
      v.resize(n);
    } else if (!io->write(&n, 8))
      return false;
    if constexpr (sizeof(T) == 2) {
      if (q == Quant::Q8_0) {
        uint8_t piece[34 * 128];
        for (size_t i = 0; i < n; i += 4096) {
          size_t count = std::min<size_t>(4096, n - i);
          if constexpr (P == Pass::Read) {
            if (!io->read(piece, bytes(count))) return false;
            unpack(piece, count, q, v.data() + i);
          } else if (!pack(v.data() + i, count, q, piece) || !io->write(piece, bytes(count)))
            return false;
        }
        return true;
      }
    }
    if constexpr (P == Pass::Read)
      return io->read(v.data(), bytes(n));
    else
      return io->write(v.data(), bytes(n));
  };
  if constexpr (P == Pass::Read) {
    s.model_fingerprint = h.model;
    s.has_mtp_kv = h.mtp;
    s.tokens.resize(h.seq);
    s.attn_kv.resize(h.attn);
    s.gdn_conv_hist.resize(h.recr);
    s.gdn_state.resize(h.recr);
    if (!io->read(s.tokens.data(), h.token_bytes)) return false;
  } else if constexpr (P == Pass::Write) {
    if (!io->write(s.tokens.data(), h.token_bytes)) return false;
  }
  if (!field(s.last_res_hc) || !field(s.ple_conv_hist)) return false;
  for (auto& v : s.gdn_conv_hist)
    if (!field(v)) return false;
  for (auto& v : s.gdn_state)
    if (!field(v)) return false;
  auto layer = [&](auto& l) {
    return field(l.k_fp16, true) && field(l.v_fp16, true) && field(l.idx_k_pool) &&
           field(l.idx_k_tail_raw);
  };
  for (auto& l : s.attn_kv)
    if (!layer(l)) return false;
  return !s.has_mtp_kv || layer(s.mtp_kv);
}

struct Entry {
  fs::path path;
  uint64_t bytes;
  fs::file_time_type time;
};
}  // namespace

struct PersistentHybridPrefixStore::Impl {
  Cipher cipher;
  fs::path dir;
  uint64_t cap = 0, hit = 0, saved = 0;
  Quant quant{};
  mutable std::mutex mutex;

  std::string name(uint64_t model, const std::vector<int32_t>& tokens, size_t n) const {
    Bytes data(8 + n * 4);
    memcpy(data.data(), &model, 8);
    memcpy(data.data() + 8, tokens.data(), n * 4);
    uint8_t hash[32];
    cipher.hmac_sha256(data.data(), data.size(), hash);
    std::string result;
    constexpr char digits[] = "0123456789abcdef";
    for (auto b : hash) {
      result += digits[b >> 4];
      result += digits[b & 15];
    }
    return result + ".mkvc";
  }

  bool list(std::vector<Entry>& files, uint64_t& total) const {
    total = 0;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
      auto p = it->path();
      auto s = p.filename().string();
      if (s.size() != 69 || p.extension() != ".mkvc" || s.find_first_not_of("0123456789abcdef") != 64)
        continue;
      if (!fs::is_regular_file(it->symlink_status(ec))) continue;
      auto size = it->file_size(ec);
      if (ec) return false;
      auto time = it->last_write_time(ec);
      if (ec) return false;
      files.push_back({p, size, time});
      total += size;
    }
    return !ec;
  }

  bool prune(const fs::path& keep = {}, bool all = false, uint64_t* removed = nullptr) {
    std::vector<Entry> files;
    uint64_t total;
    if (!list(files, total)) return false;
    std::sort(files.begin(), files.end(), [](auto& a, auto& b) { return a.time < b.time; });
    for (auto& f : files) {
      if (!all && total <= cap) break;
      if (f.path == keep) continue;
      if (unlink(f.path.c_str())) return false;
      total -= f.bytes;
      if (removed) *removed += f.bytes;
    }
    return total <= cap;
  }
};

using Store = PersistentHybridPrefixStore;

PersistentHybridPrefixStore::PersistentHybridPrefixStore() : impl_(new Impl) {}

PersistentHybridPrefixStore::~PersistentHybridPrefixStore() = default;

bool Store::is_initialized() const {
  return impl_->cipher.is_initialized();
}

bool Store::init(const std::string& dir, uint64_t cap, Quant q, std::string& err) {
  impl_.reset(new Impl);
  auto& x = *impl_;
  x.dir = resolve_flash_kv_cache_dir(dir);
  if (x.dir.empty()) return fail(err, "Cannot open private KV directory");
  File lock(open(x.dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (!lock.lock()) return fail(err, "Cannot lock KV directory");
  std::error_code ec;
  x.cap = cap ? cap : std::min<uint64_t>(16ull << 30, fs::space(x.dir, ec).available / 4);
  x.quant = q;
  if (ec || !x.cap) return fail(err, "Cannot determine KV disk limit");
  if (!x.cipher.init_or_create_keyfile(x.dir / "kv_store.key", err)) return false;
  if (!x.prune()) {
    x.cipher.shred();
    return fail(err, "Cannot enforce KV disk limit");
  }
  return true;
}

bool Store::save_snapshot(const HybridDiskSnapshot& s, std::string& err) {
  auto& x = *impl_;
  std::lock_guard guard(x.mutex);
  if (!is_initialized() || s.tokens.empty() || s.tokens.size() > UINT32_MAX ||
      s.gdn_conv_hist.size() != s.gdn_state.size() || s.attn_kv.size() > UINT32_MAX ||
      s.gdn_state.size() > UINT32_MAX)
    return fail(err, "Invalid KV snapshot");
  Header h;
  h.model = s.model_fingerprint;
  h.seq = s.tokens.size();
  h.token_bytes = 4ull * h.seq;
  h.recr = s.gdn_state.size();
  h.attn = s.attn_kv.size();
  h.mtp = s.has_mtp_kv;
  h.quant = uint32_t(x.quant);
  payload<Pass::Size>(s, h, nullptr);
  if (disk_size(h) > x.cap) return fail(err, "KV snapshot exceeds disk limit");
  if (!random_bytes(h.id, sizeof h.id)) return fail(err, "KV file id generation failed");
  auto path = x.dir / x.name(h.model, s.tokens, h.seq);
  File lock(open(x.dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (!lock.lock()) return fail(err, "Cannot lock KV directory");
  std::string tmp = path.string() + ".XXXXXX.tmp";
  File f(mkostemps(tmp.data(), 4, O_CLOEXEC));
  if (f.fd < 0) return fail(err, "Cannot create KV snapshot");
  Stream io{x.cipher, f.fd, h};
  if (!io.begin(true) || !payload<Pass::Write>(s, h, &io) || (io.pos && !io.crypt(true, io.pos)) ||
      io.offset != disk_size(h) || fsync(f.fd) || rename(tmp.c_str(), path.c_str())) {
    unlink(tmp.c_str());
    return fail(err, "Cannot save KV snapshot");
  }
  if (!x.prune(path)) return fail(err, "Cannot evict KV snapshots");
  ++x.saved;
  return true;
}

bool Store::load_longest_prefix(uint64_t model, const std::vector<int32_t>& ids, uint32_t max_len,
                                bool mtp, HybridDiskSnapshot& out, std::string& err) {
  auto& x = *impl_;
  std::lock_guard guard(x.mutex);
  err.clear();
  if (!is_initialized()) return fail(err, "KV store not initialized");
  File lock(open(x.dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  std::vector<Entry> files;
  uint64_t total;
  if (!lock.lock() || !x.list(files, total)) return fail(err, "Cannot scan KV snapshots");

  struct Candidate {
    fs::path p;
    uint32_t n;
  };

  std::vector<Candidate> choices;
  for (auto& f : files) {
    File fd(open(f.path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC));
    Stream io{x.cipher, fd.fd, {}};
    auto& h = io.header;
    if (!io.begin(false) || memcmp(h.magic, "MKVC", 4) || h.version != 1 || disk_size(h) != f.bytes) {
      err = "Invalid KV snapshot header";
      continue;
    }
    if (h.model == model && h.quant == uint32_t(x.quant) && h.seq && h.seq <= max_len &&
        h.seq <= ids.size() && (!mtp || h.mtp))
      choices.push_back({f.path, h.seq});
  }
  std::sort(choices.begin(), choices.end(), [](auto& a, auto& b) { return a.n > b.n; });
  uint32_t last = 0;
  std::string expected;
  for (auto& c : choices) {
    if (c.n != last) {
      last = c.n;
      expected = x.name(model, ids, c.n);
    }
    if (c.p.filename() != expected) continue;
    File fd(open(c.p.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC));
    Stream io{x.cipher, fd.fd, {}};
    auto& h = io.header;
    HybridDiskSnapshot s;
    if (!io.begin(false) || h.seq != c.n || h.model != model || h.token_bytes != 4ull * c.n ||
        h.quant != uint32_t(x.quant) || (mtp && !h.mtp) || !payload<Pass::Read>(s, h, &io) ||
        io.remaining() || !std::equal(s.tokens.begin(), s.tokens.end(), ids.begin())) {
      err = "Invalid KV snapshot payload";
      continue;
    }
    futimens(fd.fd, nullptr);
    out = std::move(s);
    ++x.hit;
    err.clear();
    return true;
  }
  return false;
}

uint64_t Store::clear_all() {
  auto& x = *impl_;
  std::lock_guard guard(x.mutex);
  if (!is_initialized()) return 0;
  File lock(open(x.dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  uint64_t removed = 0;
  if (lock.lock()) x.prune({}, true, &removed);
  return removed;
}

uint64_t Store::total_disk_bytes() const {
  auto& x = *impl_;
  std::lock_guard guard(x.mutex);
  if (!is_initialized()) return 0;
  std::vector<Entry> files;
  uint64_t total;
  return x.list(files, total) ? total : 0;
}

uint64_t Store::hits() const {
  std::lock_guard guard(impl_->mutex);
  return impl_->hit;
}

uint64_t Store::saves() const {
  std::lock_guard guard(impl_->mutex);
  return impl_->saved;
}

namespace {
using Qsa = QsaTieredKvManager;
using Quest = QuestTieredKvManager;
constexpr uint32_t none = UINT32_MAX;

struct Page {
  uint32_t block;
  uint64_t epoch;
  Words data;
};

struct Request {
  std::vector<uint32_t> wanted;
  std::vector<Page> pages;
  std::string error;
  bool done = false;
};

struct Slot {
  uint32_t block = none;
  bool used = false;
};

struct Layer {
  id<MTLBuffer> mapping = nil;
  Words cpu;
  uint16_t* map = nullptr;
  std::vector<uint32_t> hot;
  std::vector<Slot> work;
  std::vector<uint64_t> epochs;
  Words bounds;
  uint32_t end = 0, hand = 0;
  std::shared_ptr<Request> pending;
};

using Clock = std::chrono::steady_clock;

struct Counters {
  std::atomic<uint64_t> reads{}, writes{}, wait_ns{}, hits{}, refreshes{}, disk{};

  void elapsed(Clock::time_point t) {
    wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count();
  }
};

// The caller owns GPU buffers and residency. The worker receives immutable
// (layer, block, epoch) descriptors and writes only its private staging pages.
template <class Layout>
struct Tier {
  static constexpr bool quest = std::is_same_v<Layout, Quest>;
  static constexpr uint32_t B = Layout::kBlockTokens, H = Layout::kHotBlocks, S = Layout::kSinkBlocks,
                            W = Layout::kWorkBlocks, P = Layout::kPhysTokens, U = Layout::kUnmappedBlock;
  FlashKvConfig cfg;
  uint32_t maxseq = 0, blocks = 0, heads = 0, dim = 0, qheads = 0;
  uint64_t model = 0, serial = 0;
  size_t elements = 0, record = 0;
  std::vector<Layer> layers;
  File file;
  Cipher cipher;
  Counters stats;
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<std::pair<uint32_t, std::shared_ptr<Request>>> queue;
  std::thread worker;
  bool stopping = false;

  ~Tier() {
    if (worker.joinable()) {
      {
        std::lock_guard guard(mutex);
        stopping = true;
        queue.clear();
      }
      cv.notify_all();
      worker.join();
    }
  }

  bool init(const FlashKvConfig& c, uint32_t n, uint32_t q, uint32_t k, uint32_t d, uint32_t seq,
            uint64_t fingerprint, void* device, std::string& err) {
    if (!n || !seq || !k || !q || q % k || !d || !c.refresh_interval ||
        uint64_t(k) * d > UINT32_MAX / (4 * B))
      return fail(err, "Invalid KV geometry");
    cfg = c;
    heads = k;
    qheads = q;
    dim = d;
    maxseq = seq;
    model = fingerprint;
    blocks = 1 + (seq - 1) / B;
    elements = 2ull * k * d * B;
    record = packed_size(elements, c.quant) + (c.encrypt_spill ? 16 : 0);
    if (record > INT64_MAX / uint64_t(blocks) / n) return fail(err, "KV spill offset overflow");
    auto dir = resolve_flash_kv_cache_dir(c.cache_dir);
    if (dir.empty()) return fail(err, "Cannot open KV cache directory");
    auto tmp = dir + "/spill.XXXXXX";
    file.fd = mkostemp(tmp.data(), O_CLOEXEC);
    if (file.fd < 0 || unlink(tmp.c_str()) || fcntl(file.fd, F_NOCACHE, 1) < 0)
      return fail(err, "Cannot initialize private uncached KV spill file");
    if (c.encrypt_spill && !cipher.init_ephemeral(err)) return false;
    layers.resize(n);
    for (auto& l : layers) {
      if constexpr (!quest) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        if (!dev) dev = MTLCreateSystemDefaultDevice();
        l.mapping = [dev newBufferWithLength:size_t(blocks) * 2 options:MTLResourceStorageModeShared];
        l.map = static_cast<uint16_t*>(l.mapping.contents);
        if (!l.map) return fail(err, "Cannot allocate shared KV mapping");
      } else {
        l.cpu.resize(blocks);
        l.map = l.cpu.data();
      }
      clear(l);
    }
    if (cfg.async_prefetch) {
      try {
        worker = std::thread([this] { run(); });
      } catch (const std::system_error&) {
        return fail(err, "Cannot start KV prefetch worker");
      }
    }
    return true;
  }

  void clear(Layer& l) {
    std::fill_n(l.map, blocks, U);
    l.work.assign(W, {});
    l.hot.assign(H, none);
    l.epochs.assign(blocks, 0);
    l.end = l.hand = 0;
    l.pending.reset();
    l.bounds.clear();
  }

  void reset() {
    wait();
    for (auto& l : layers) clear(l);
    if (file.fd >= 0 && ftruncate(file.fd, 0) == 0) stats.disk = 0;
    // Keep the monotonically increasing epoch across resets and imports.
  }

  off_t offset(uint32_t layer, uint32_t b) const { return (uint64_t(layer) * blocks + b) * record; }

  // Contiguous page format [K/V][head][token][dim]. Copy only committed
  // rows on a partial tail. Byte strides also support unaligned snapshots.
  void copy(Words& page, void* k, void* v, size_t stride, uint32_t token, uint32_t count,
            bool to_page) const {
    for (size_t i = 0; i < 2ull * heads; ++i) {
      auto base =
          static_cast<uint8_t*>(i < heads ? k : v) + (i % heads) * stride + size_t(token) * dim * 2;
      auto row = page.data() + i * B * dim;
      if (to_page)
        memcpy(row, base, count * dim * 2);
      else
        memcpy(base, row, count * dim * 2);
    }
  }

  void index(Layer& l, uint32_t b, const uint16_t* k, size_t stride, bool extend = false) {
    if constexpr (quest) {
      size_t width = size_t(heads) * dim;
      if (l.bounds.size() < (b + 1) * 2 * width) l.bounds.resize((b + 1) * 2 * width);
      auto lo = l.bounds.data() + b * 2 * width;
      auto hi = lo + width;
      for (uint32_t h = 0; h < heads; ++h)
        for (uint32_t j = 0; j < dim; ++j) {
          size_t i = size_t(h) * dim + j;
          float mn = extend ? fp(lo[i]) : INFINITY, mx = extend ? fp(hi[i]) : -INFINITY;
          for (uint32_t t = 0; t < B; ++t) {
            float x = fp(k[h * stride + t * dim + j]);
            mn = std::min(mn, x);
            mx = std::max(mx, x);
          }
          // Extrema of FP16 samples are exactly representable. Keep directed
          // rounding explicit for any future higher-precision input.
          lo[i] = half_bits(mn);
          hi[i] = half_bits(mx);
          if (fp(lo[i]) > mn) lo[i] += (lo[i] & 0x8000) ? 1 : -1;
          if (fp(hi[i]) < mx) hi[i] += (hi[i] & 0x8000) ? -1 : 1;
        }
    }
  }

  bool spill(uint32_t layer, uint32_t b, Words& page, std::string& err) {
    auto& l = layers[layer];
    Bytes data(record);
    size_t bytes = packed_size(elements, cfg.quant);
    if (!pack(page.data(), elements, cfg.quant, data.data())) return fail(err, "Non-finite Q8 KV input");
    if constexpr (quest) {
      index(l, b, page.data(), B * dim);
      if (cfg.quant == Quant::Q8_0) {
        unpack(data.data(), elements, cfg.quant, page.data());
        index(l, b, page.data(), B * dim, true);
      }
    }
    if (serial == UINT64_MAX) return fail(err, "KV epoch exhausted");
    auto epoch = ++serial;
    if (cfg.encrypt_spill) {
      uint8_t iv[12];
      cipher.derive_nonce(B, layer, b, epoch, iv);
      if (!cipher.seal(iv, &model, sizeof model, data.data(), bytes, data.data(), data.data() + bytes))
        return fail(err, "Cannot seal KV block");
    }
    auto start = Clock::now();
    bool ok = transfer(file.fd, true, data.data(), record, offset(layer, b));
    stats.elapsed(start);
    if (!ok) return fail(err, "KV spill write failed");
    if (!l.epochs[b]) stats.disk += record;
    l.epochs[b] = epoch;
    stats.writes += record;
    return true;
  }

  bool fetch(uint32_t layer, Page& p, std::string& err) {
    Bytes data(record);
    if (!p.epoch || !transfer(file.fd, false, data.data(), record, offset(layer, p.block)))
      return fail(err, "KV spill read failed");
    stats.reads += record;
    if (cfg.encrypt_spill) {
      uint8_t iv[12];
      cipher.derive_nonce(B, layer, p.block, p.epoch, iv);
      if (!cipher.open(iv, &model, sizeof model, data.data(), record - 16, data.data() + record - 16,
                       data.data()))
        return fail(err, "KV spill authentication failed");
    }
    p.data.resize(elements);
    unpack(data.data(), elements, cfg.quant, p.data.data());
    return true;
  }

  bool prepare(uint32_t layer, uint32_t committed, uint32_t pos, uint32_t count, const uint16_t* k,
               const uint16_t* v, std::string& err) {
    if (layer >= layers.size() || pos > maxseq || count > maxseq - pos || count > H * B ||
        committed > pos || !k || !v)
      return fail(err, "Invalid KV write range");
    if (!count) return true;
    auto& l = layers[layer];
    struct Evict {
      uint32_t old_blk;
      uint32_t hot_slot;
      uint64_t epoch;
      Words page;
    };
    std::vector<Evict> evicts;
    for (uint32_t b = pos / B; b <= (pos + count - 1) / B; ++b) {
      auto& old = l.hot[b % H];
      if (old == none || old == b) continue;
      if (old >= committed / B) return fail(err, "KV write overlaps an incomplete block");
      if (serial == UINT64_MAX) return fail(err, "KV epoch exhausted");
      evicts.push_back({old, b % H, ++serial, {}});
    }
    if (evicts.empty()) return true;

    const size_t n_ev = evicts.size();
    const size_t payload_bytes = packed_size(elements, cfg.quant);
    // Stage contiguous encrypted records in sorted block order so adjacent blocks coalesce into 1 pwrite.
    std::sort(evicts.begin(), evicts.end(), [](const Evict& a, const Evict& b) {
      return a.old_blk < b.old_blk;
    });
    Bytes packed(n_ev * record);
    std::atomic<bool> ok_all{true};
    std::mutex err_mu;
    std::string first_err;
    auto fail_once = [&](const char* msg) {
      ok_all.store(false, std::memory_order_relaxed);
      std::lock_guard<std::mutex> lk(err_mu);
      if (first_err.empty()) first_err = msg;
    };
    const size_t stride_bytes = size_t(P) * dim * 2;
    auto pack_one = [&](size_t i) {
      if (!ok_all.load(std::memory_order_relaxed)) return;
      auto& ev = evicts[i];
      Words page(elements);
      copy(page, const_cast<uint16_t*>(k), const_cast<uint16_t*>(v), stride_bytes,
           ev.hot_slot * B, B, true);
      uint8_t* dst = packed.data() + i * record;
      if (!pack(page.data(), elements, cfg.quant, dst)) {
        fail_once("Non-finite Q8 KV input");
        return;
      }
      if constexpr (quest) ev.page = std::move(page);
      if (cfg.encrypt_spill) {
        uint8_t iv[12];
        cipher.derive_nonce(B, layer, ev.old_blk, ev.epoch, iv);
        if (!cipher.seal(iv, &model, sizeof model, dst, payload_bytes, dst, dst + payload_bytes)) {
          fail_once("Cannot seal KV block");
          return;
        }
      }
    };
    if (n_ev > 1) {
      dispatch_apply(n_ev, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        pack_one(i);
      });
    } else {
      pack_one(0);
    }
    if (!ok_all.load(std::memory_order_relaxed)) {
      err = first_err.empty() ? "KV spill pack failed" : first_err;
      return false;
    }

    if constexpr (quest) {
      for (auto& ev : evicts) {
        index(l, ev.old_blk, ev.page.data(), B * dim);
        if (cfg.quant == Quant::Q8_0) {
          uint8_t* dst = packed.data() + (&ev - evicts.data()) * record;
          Bytes tmp(payload_bytes);
          if (cfg.encrypt_spill) {
            uint8_t iv[12];
            cipher.derive_nonce(B, layer, ev.old_blk, ev.epoch, iv);
            cipher.open(iv, &model, sizeof model, dst, payload_bytes, dst + payload_bytes, tmp.data());
          } else {
            memcpy(tmp.data(), dst, payload_bytes);
          }
          unpack(tmp.data(), elements, cfg.quant, ev.page.data());
          index(l, ev.old_blk, ev.page.data(), B * dim, true);
        }
      }
    }

    struct Run { size_t start, count; };
    std::vector<Run> runs;
    runs.push_back({0, 1});
    for (size_t i = 1; i < n_ev; ++i) {
      if (evicts[i].old_blk == evicts[i - 1].old_blk + 1) runs.back().count++;
      else runs.push_back({i, 1});
    }
    auto start = Clock::now();
    auto write_run = [&](size_t ri) {
      if (!ok_all.load(std::memory_order_relaxed)) return;
      const auto& r = runs[ri];
      if (!transfer(file.fd, true, packed.data() + r.start * record, r.count * record,
                    offset(layer, evicts[r.start].old_blk))) {
        fail_once("KV spill write failed");
      }
    };
    if (runs.size() > 1) {
      dispatch_apply(runs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ri) {
        write_run(ri);
      });
    } else {
      write_run(0);
    }
    stats.elapsed(start);
    if (!ok_all.load(std::memory_order_relaxed)) {
      err = first_err.empty() ? "KV spill write failed" : first_err;
      return false;
    }
    for (const auto& ev : evicts) {
      if (!l.epochs[ev.old_blk]) stats.disk += record;
      l.epochs[ev.old_blk] = ev.epoch;
      stats.writes += record;
      if (l.map[ev.old_blk] == ev.hot_slot) l.map[ev.old_blk] = U;
      l.hot[ev.hot_slot] = none;
    }
    return true;
  }

  void commit(uint32_t layer, uint32_t end, uint32_t tentative, const uint16_t* k) {
    if (layer >= layers.size() || end > maxseq) return;
    auto& l = layers[layer];
    auto limit = std::min(maxseq, std::max(l.end, tentative));
    for (uint32_t b = (uint64_t(end) + B - 1) / B; b < (uint64_t(limit) + B - 1) / B; ++b) {
      if (l.hot[b % H] == b) l.hot[b % H] = none;
      l.map[b] = U;
    }
    for (uint32_t b = l.end / B; b < (uint64_t(end) + B - 1) / B; ++b) {
      l.hot[b % H] = b;
      l.map[b] = b < S ? H + b : b % H;
      if (k && b < end / B) index(l, b, k + size_t(b % H) * B * dim, size_t(P) * dim);
    }
    l.end = end;
  }

  std::shared_ptr<Request> plan(uint32_t layer, const uint32_t* wanted, uint32_t n) {
    auto& l = layers[layer];
    auto task = std::make_shared<Request>();
    std::unordered_set<uint32_t> unique;
    for (uint32_t i = 0; i < n && task->wanted.size() < W; ++i) {
      auto b = wanted[i];
      if (b >= l.end / B || b < S || !l.epochs[b] || !unique.insert(b).second) continue;
      task->wanted.push_back(b);
      if (l.map[b] == U) task->pages.push_back({b, l.epochs[b], {}});
    }
    ++stats.refreshes;
    return task;
  }

  bool read_pages(uint32_t layer, Request& task) {
    const size_t n = task.pages.size();
    if (n == 0) return true;
    if (n == 1) return fetch(layer, task.pages[0], task.error);

    std::sort(task.pages.begin(), task.pages.end(), [](const Page& a, const Page& b) {
      return a.block < b.block;
    });
    struct Run { size_t start, count; };
    std::vector<Run> runs;
    runs.reserve(n);
    runs.push_back({0, 1});
    for (size_t i = 1; i < n; ++i) {
      if (task.pages[i].block == task.pages[i - 1].block + 1 &&
          task.pages[i].epoch && task.pages[i - 1].epoch) {
        runs.back().count++;
      } else {
        runs.push_back({i, 1});
      }
    }
    std::atomic<bool> ok_all{true};
    std::mutex err_mu;
    std::string first_err;
    auto fail_once = [&](const char* msg) {
      ok_all.store(false, std::memory_order_relaxed);
      std::lock_guard<std::mutex> lk(err_mu);
      if (first_err.empty()) first_err = msg;
    };
    const size_t payload_bytes = record - (cfg.encrypt_spill ? 16 : 0);
    // Keep parallel NVMe queue depth bounded while coalescing contiguous blocks into 1 pread/run.
    auto exec_run = [&](size_t ri) {
      if (!ok_all.load(std::memory_order_relaxed)) return;
      const auto& r = runs[ri];
      Bytes raw(r.count * record);
      if (!task.pages[r.start].epoch ||
          !transfer(file.fd, false, raw.data(), raw.size(), offset(layer, task.pages[r.start].block))) {
        fail_once("KV spill read failed");
        return;
      }
      stats.reads += raw.size();
      for (size_t k = 0; k < r.count; ++k) {
        auto& p = task.pages[r.start + k];
        if (!p.epoch) {
          fail_once("KV spill read failed");
          return;
        }
        uint8_t* slot = raw.data() + k * record;
        if (cfg.encrypt_spill) {
          uint8_t iv[12];
          cipher.derive_nonce(B, layer, p.block, p.epoch, iv);
          if (!cipher.open(iv, &model, sizeof model, slot, payload_bytes, slot + payload_bytes, slot)) {
            fail_once("KV spill authentication failed");
            return;
          }
        }
        p.data.resize(elements);
        unpack(slot, elements, cfg.quant, p.data.data());
      }
    };
    if (runs.size() > 1) {
      dispatch_apply(runs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ri) {
        exec_run(ri);
      });
    } else {
      exec_run(0);
    }
    if (!ok_all.load(std::memory_order_relaxed)) {
      task.error = first_err.empty() ? "KV spill read failed" : first_err;
      return false;
    }
    return true;
  }

  bool install(uint32_t layer, Request& task, uint16_t* k, uint16_t* v, std::string& err) {
    if (!task.error.empty()) {
      err = task.error;
      return false;
    }
    auto& l = layers[layer];
    // Protect all hits in this gather, even when the clock wraps twice.
    bool pinned[W]{};
    for (auto b : task.wanted) {
      auto phys = l.map[b];
      if (phys >= H + S && phys < P / B) {
        pinned[phys - H - S] = true;
        l.work[phys - H - S].used = true;
      }
    }
    for (auto& p : task.pages) {
      if (l.map[p.block] != U || l.epochs[p.block] != p.epoch) continue;
      for (;;) {
        uint32_t ws = l.hand;
        l.hand = (ws + 1) % W;
        if (pinned[ws]) continue;
        auto& slot = l.work[ws];
        if (slot.used) {
          slot.used = false;
          continue;
        }
        uint32_t phys = H + S + ws;
        if (slot.block != none && l.map[slot.block] == phys) l.map[slot.block] = U;
        copy(p.data, k, v, size_t(P) * dim * 2, phys * B, B, false);
        l.map[p.block] = phys;
        slot = {p.block, true};
        pinned[ws] = true;
        break;
      }
    }
    return true;
  }

  void run() {
    for (;;) {
      std::unique_lock lock(mutex);
      cv.wait(lock, [&] { return stopping || !queue.empty(); });
      if (stopping) return;
      auto [layer, task] = std::move(queue.front());
      queue.pop_front();
      lock.unlock();
      try {
        read_pages(layer, *task);
      } catch (const std::bad_alloc&) {
        task->error = "KV staging OOM";
      }
      lock.lock();
      task->done = true;
      cv.notify_all();
    }
  }

  void wait() {
    std::unique_lock lock(mutex);
    cv.wait(lock, [&] {
      return std::all_of(layers.begin(), layers.end(),
                         [](auto& l) { return !l.pending || l.pending->done; });
    });
  }

  void enqueue(uint32_t layer, const uint32_t* w, uint32_t n) {
    if (layer >= layers.size() || !w || !n) return;
    auto& l = layers[layer];
    if (l.pending) return;
    auto task = plan(layer, w, n);
    l.pending = task;
    if (!cfg.async_prefetch || task->pages.empty()) {
      auto start = Clock::now();
      read_pages(layer, *task);
      if (!task->pages.empty()) stats.elapsed(start);
      task->done = true;
      return;
    }
    std::lock_guard guard(mutex);
    queue.emplace_back(layer, task);
    cv.notify_one();
  }

  bool apply(uint32_t layer, uint16_t* k, uint16_t* v, bool block, std::string& err) {
    if (layer >= layers.size() || !k || !v) return fail(err, "Invalid KV prefetch destination");
    auto& pending = layers[layer].pending;
    if (!pending) return true;
    std::unique_lock lock(mutex);
    if (!pending->done && !block) return true;
    if (!pending->done) {
      auto start = Clock::now();
      cv.wait(lock, [&] { return pending->done; });
      stats.elapsed(start);
    }
    auto task = std::move(pending);
    lock.unlock();
    if (!install(layer, *task, k, v, err)) return false;
    if (cfg.async_prefetch && !task->pages.empty()) ++stats.hits;
    return true;
  }

  bool ensure(uint32_t layer, const uint32_t* w, uint32_t n, uint16_t* k, uint16_t* v,
              std::string& err) {
    if (n && !w) return fail(err, "Missing KV block list");
    if (!apply(layer, k, v, true, err)) return false;
    auto task = plan(layer, w, n);
    auto start = Clock::now();
    read_pages(layer, *task);
    stats.elapsed(start);
    return install(layer, *task, k, v, err);
  }

  bool snapshot(uint32_t layer, uint32_t seq, void* k, void* v, void* sk, void* sv, size_t stride,
                bool importing, std::string& err) {
    if (layer >= layers.size() || seq > maxseq || stride < uint64_t(seq) * dim * 2 ||
        stride > SIZE_MAX / heads || (seq && (!k || !v || !sk || !sv)))
      return fail(err, "Invalid KV snapshot buffers");
    auto& l = layers[layer];
    if (importing) {
      wait();
      for (auto e : l.epochs)
        if (e) stats.disk -= record;
      clear(l);
    } else if (seq > l.end)
      return fail(err, "KV export exceeds committed prefix");
    Page page{0, 0, Words(elements)};
    auto gpu_stride = size_t(P) * dim * 2;
    for (uint32_t b = 0; b < (uint64_t(seq) + B - 1) / B; ++b) {
      uint32_t count = std::min(B, seq - b * B);
      if (importing) {
        copy(page.data, sk, sv, stride, b * B, count, true);
        if (b < S) copy(page.data, k, v, gpu_stride, (H + b) * B, count, false);
        if (uint64_t(b + H) * B < seq) {
          if (!spill(layer, b, page.data, err)) return false;
          if (b < S) l.map[b] = H + b;
        } else {
          copy(page.data, k, v, gpu_stride, b % H * B, count, false);
          l.hot[b % H] = b;
          l.map[b] = b < S ? H + b : b % H;
          if (count == B) index(l, b, page.data.data(), B * dim);
        }
      } else {
        if (l.map[b] == U) {
          page.block = b;
          page.epoch = l.epochs[b];
          auto t = Clock::now();
          if (!fetch(layer, page, err)) return false;
          stats.elapsed(t);
        } else
          copy(page.data, k, v, gpu_stride, l.map[b] * B, count, true);
        copy(page.data, sk, sv, stride, b * B, count, false);
      }
    }
    if (importing) l.end = seq;
    return true;
  }

  bool refresh(uint32_t l, uint32_t step, uint32_t seq) const {
    return l < layers.size() && seq > H * B &&
           (uint64_t(step) + (cfg.stagger_layers ? l : 0)) % cfg.refresh_interval == 0;
  }

  FlashKvStats report(uint64_t extra, uint64_t full) const {
    FlashKvStats r;
    r.active = !layers.empty();
    r.mode = r.active ? "flash_kv" : flash_kv_mode_name(cfg.mode);
    r.quant = flash_kv_quant_name(cfg.quant);
    r.encrypted = r.active && cfg.encrypt_spill;
    r.async_prefetch = cfg.async_prefetch;
    r.max_seq_len = maxseq;
    r.phys_gpu_tokens = r.active ? P : 0;
    r.refresh_interval = cfg.refresh_interval;
    auto per = 4ull * heads * dim * layers.size();
    r.gpu_kv_bytes = per * P + extra + (quest ? 0 : layers.size() * blocks * 2);
    r.full_equiv_kv_bytes = full ? full : per * maxseq;
    r.nvme_kv_bytes = stats.disk;
    r.nvme_write_bytes = stats.writes;
    r.nvme_read_bytes = stats.reads;
    r.refreshes = stats.refreshes;
    r.async_prefetch_hits = stats.hits;
    r.io_wait_ms = stats.wait_ns.load() / 1e6;
    return r;
  }
};
}  // namespace

struct QsaTieredKvManager::Impl : Tier<Qsa> {};

struct QuestTieredKvManager::Impl : Tier<Quest> {};

namespace {
// AUTO leaves short contexts resident. With no model dimensions in the
// policy API, use context length and memory pressure as conservative hints.
bool activate(const FlashKvConfig& cfg, uint32_t seq, bool moe, uint64_t budget) {
  if (cfg.mode != FlashKvMode::AUTO) return cfg.mode == FlashKvMode::FLASH_KV;
  return seq > Quest::kPhysTokens &&
         (moe || seq > 65536 || (budget && budget <= 8ull << 30 && seq >= 16384));
}
}  // namespace

QsaTieredKvManager::QsaTieredKvManager() : impl_(new Impl) {}

QsaTieredKvManager::~QsaTieredKvManager() = default;

bool Qsa::should_activate(const FlashKvConfig& cfg, uint32_t seq, bool moe, uint64_t budget) {
  return activate(cfg, seq, moe, budget);
}

bool Qsa::init(const FlashKvConfig& cfg, uint32_t n, uint32_t seq, uint64_t model, void* device,
               std::string& err) {
  auto x = std::make_unique<Impl>();
  if (!x->init(cfg, n, kNumKvHeads, kNumKvHeads, kHeadDim, seq, model, device, err)) return false;
  impl_ = std::move(x);
  return true;
}

void Qsa::reset_session() {
  impl_->reset();
}

void Qsa::close_and_shred() {
  impl_.reset(new Impl);
}

bool Qsa::is_active() const {
  return !impl_->layers.empty();
}

uint32_t Qsa::n_attn_layers() const {
  return impl_->layers.size();
}

uint32_t Qsa::max_seq_len() const {
  return impl_->maxseq;
}

uint32_t Qsa::max_blocks() const {
  return impl_->blocks;
}

const FlashKvConfig& Qsa::config() const {
  return impl_->cfg;
}

bool Qsa::prepare_write_range(uint32_t l, uint32_t committed, uint32_t pos, uint32_t n,
                              const uint16_t* k, const uint16_t* v, std::string& err) {
  return impl_->prepare(l, committed, pos, n, k, v, err);
}

void Qsa::commit_tokens(uint32_t l, uint32_t end, uint32_t tentative) {
  impl_->commit(l, end, tentative, nullptr);
}

bool Qsa::ensure_blocks_resident_sync(uint32_t l, const uint32_t* w, uint32_t n, uint16_t* k,
                                      uint16_t* v, std::string& err) {
  return impl_->ensure(l, w, n, k, v, err);
}

bool Qsa::should_trigger_refresh(uint32_t l, uint32_t step, uint32_t seq) const {
  return impl_->refresh(l, step, seq);
}

void Qsa::enqueue_async_prefetch(uint32_t l, const uint32_t* w, uint32_t n) {
  impl_->enqueue(l, w, n);
}

bool Qsa::has_inflight_prefetch(uint32_t l) const {
  return l < impl_->layers.size() && bool(impl_->layers[l].pending);
}

bool Qsa::apply_completed_prefetch(uint32_t l, uint16_t* k, uint16_t* v, bool wait, std::string& err) {
  return impl_->apply(l, k, v, wait, err);
}

void Qsa::wait_all_async() {
  impl_->wait();
}

FlashKvStats Qsa::stats(uint64_t extra, uint64_t full) const {
  return impl_->report(extra, full);
}

QuestTieredKvManager::QuestTieredKvManager() : impl_(new Impl) {}

QuestTieredKvManager::~QuestTieredKvManager() = default;

bool Quest::should_activate(const FlashKvConfig& cfg, uint32_t seq, bool moe, uint64_t budget) {
  return activate(cfg, seq, moe, budget);
}

bool Quest::init(const FlashKvConfig& cfg, uint32_t n, uint32_t q, uint32_t k, uint32_t d, uint32_t seq,
                 void* device, std::string& err) {
  auto x = std::make_unique<Impl>();
  if (!x->init(cfg, n, q, k, d, seq, 0, device, err)) return false;
  impl_ = std::move(x);
  return true;
}

void Quest::reset_session() {
  impl_->reset();
}

void Quest::close_and_shred() {
  impl_.reset(new Impl);
}

bool Quest::is_active() const {
  return !impl_->layers.empty();
}

uint32_t Quest::n_layers() const {
  return impl_->layers.size();
}

uint32_t Quest::max_seq_len() const {
  return impl_->maxseq;
}

uint32_t Quest::max_blocks() const {
  return impl_->blocks;
}

const FlashKvConfig& Quest::config() const {
  return impl_->cfg;
}

bool Quest::prepare_write_range(uint32_t l, uint32_t committed, uint32_t pos, uint32_t n,
                                const uint16_t* k, const uint16_t* v, std::string& err) {
  return impl_->prepare(l, committed, pos, n, k, v, err);
}

void Quest::commit_tokens(uint32_t l, uint32_t end, const uint16_t* k) {
  impl_->commit(l, end, end, k);
}

bool Quest::ensure_blocks_resident_sync(uint32_t l, const uint32_t* w, uint32_t n, uint16_t* k,
                                        uint16_t* v, std::string& err) {
  return impl_->ensure(l, w, n, k, v, err);
}

bool Quest::should_trigger_refresh(uint32_t l, uint32_t step, uint32_t seq) const {
  return impl_->refresh(l, step, seq);
}

void Quest::enqueue_async_prefetch(uint32_t l, const uint32_t* w, uint32_t n) {
  impl_->enqueue(l, w, n);
}

bool Quest::has_inflight_prefetch(uint32_t l) const {
  return l < impl_->layers.size() && bool(impl_->layers[l].pending);
}

bool Quest::apply_completed_prefetch(uint32_t l, uint16_t* k, uint16_t* v, bool wait, std::string& err) {
  return impl_->apply(l, k, v, wait, err);
}

void Quest::wait_all_async() {
  impl_->wait();
}

FlashKvStats Quest::stats(uint64_t full) const {
  return impl_->report(0, full);
}

void* Qsa::block_to_phys_buf(uint32_t l) const {
  return l < n_attn_layers() ? (__bridge void*)impl_->layers[l].mapping : nullptr;
}

uint16_t* Qsa::block_to_phys_ptr(uint32_t l) {
  return l < n_attn_layers() ? impl_->layers[l].map : nullptr;
}

bool Qsa::export_layer_kv(uint32_t l, uint32_t seq, const uint16_t* k, const uint16_t* v, Words& sk,
                          Words& sv, std::string& err) {
  if (l >= n_attn_layers() || seq > impl_->layers[l].end || &sk == &sv)
    return fail(err, "Invalid QSA export");
  size_t stride = size_t(seq) * kHeadDim;
  sk.resize(stride * kNumKvHeads);
  sv.resize(sk.size());
  return impl_->snapshot(l, seq, const_cast<uint16_t*>(k), const_cast<uint16_t*>(v), sk.data(),
                         sv.data(), stride * 2, false, err);
}

bool Qsa::import_layer_kv(uint32_t l, uint32_t seq, const uint16_t* sk, const uint16_t* sv, uint16_t* k,
                          uint16_t* v, std::string& err) {
  return impl_->snapshot(l, seq, k, v, const_cast<uint16_t*>(sk), const_cast<uint16_t*>(sv),
                         size_t(seq) * kHeadDim * 2, true, err);
}

bool Quest::export_layer_kv(uint32_t l, uint32_t seq, const uint16_t* k, const uint16_t* v, uint8_t* sk,
                            uint8_t* sv, uint64_t stride, std::string& err) {
  return impl_->snapshot(l, seq, const_cast<uint16_t*>(k), const_cast<uint16_t*>(v), sk, sv, stride,
                         false, err);
}

bool Quest::import_layer_kv(uint32_t l, uint32_t seq, const uint8_t* sk, const uint8_t* sv,
                            uint64_t stride, uint16_t* k, uint16_t* v, std::string& err) {
  return impl_->snapshot(l, seq, k, v, const_cast<uint8_t*>(sk), const_cast<uint8_t*>(sv), stride, true,
                         err);
}

uint32_t Quest::build_active_positions(uint32_t layer, uint32_t seq, uint32_t* out) const {
  if (!out || layer >= n_layers()) return 0;
  auto& l = impl_->layers[layer];
  seq = std::min(seq, l.end);
  uint32_t n = 0;
  auto add = [&](uint32_t b) {
    if (b == none || b * kBlockTokens >= seq || l.map[b] == kUnmappedBlock) return;
    uint32_t count = std::min(kBlockTokens, seq - b * kBlockTokens);
    for (uint32_t j = 0; j < count; ++j) out[n++] = l.map[b] * kBlockTokens + j;
  };
  for (uint32_t b = 0; b < kSinkBlocks; ++b) add(b);
  for (auto& slot : l.work) add(slot.block);
  for (auto b : l.hot)
    if (b >= kSinkBlocks) add(b);
  return n;
}

// Internal linkage boundary for the numeric regression test. FP16 products
// are exact in FP32. Accumulate in FP64 to limit cancellation for long heads.
__attribute__((visibility("hidden"))) double quest_box_score(const uint16_t* q, const uint16_t* lo,
                                                             const uint16_t* hi, uint32_t d) {
  auto load = [](const uint16_t* p) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))); };
  float64x2_t a{}, b{};
  uint32_t j = 0;
  for (; j + 4 <= d; j += 4) {
    auto x = load(q + j);
    auto y = vmaxq_f32(vmulq_f32(x, load(lo + j)), vmulq_f32(x, load(hi + j)));
    a = vaddq_f64(a, vcvt_f64_f32(vget_low_f32(y)));
    b = vaddq_f64(b, vcvt_f64_f32(vget_high_f32(y)));
  }
  double sum = vaddvq_f64(vaddq_f64(a, b));
  for (; j < d; ++j) sum += std::max(fp(q[j]) * fp(lo[j]), fp(q[j]) * fp(hi[j]));
  return sum;
}

void Quest::score_top_blocks(uint32_t layer, const uint16_t* q, uint32_t queries, uint32_t limit,
                             std::vector<uint32_t>& out) const {
  out.clear();
  if (!q || !queries || layer >= n_layers()) return;
  auto& x = *impl_;
  auto& l = x.layers[layer];
  size_t width = size_t(x.heads) * x.dim;
  std::vector<std::pair<double, uint32_t>> scores;
  limit = std::min(limit, l.end / kBlockTokens);
  for (uint32_t b = kSinkBlocks; b < limit; ++b) {
    if (!l.epochs[b]) continue;
    auto box = l.bounds.data() + size_t(b) * 2 * width;
    double best = -INFINITY;
    for (size_t i = 0; i < size_t(queries) * x.qheads; ++i) {
      auto lo = box + ((i % x.qheads) / (x.qheads / x.heads)) * x.dim;
      best = std::max(best, quest_box_score(q + i * x.dim, lo, lo + width, x.dim));
    }
    scores.emplace_back(-best, b);
  }
  auto n = std::min<size_t>(kWorkBlocks, scores.size());
  std::partial_sort(scores.begin(), scores.begin() + n, scores.end());
  for (size_t i = 0; i < n; ++i) out.push_back(scores[i].second);
}
}  // namespace mdock
