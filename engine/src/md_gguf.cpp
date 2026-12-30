#include "md_gguf.h"

#include <fcntl.h>
#include <pthread/qos.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <bit>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string_view>
#include <strings.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace mdock {

const char* ggml_type_name(GgmlType t) {
  switch (t) {
    case GgmlType::F32: return "F32";
    case GgmlType::F16: return "F16";
    case GgmlType::BF16: return "BF16";
    case GgmlType::Q4_0: return "Q4_0";
    case GgmlType::Q4_1: return "Q4_1";
    case GgmlType::Q5_0: return "Q5_0";
    case GgmlType::Q5_1: return "Q5_1";
    case GgmlType::Q8_0: return "Q8_0";
    case GgmlType::Q8_1: return "Q8_1";
    case GgmlType::Q2_K: return "Q2_K";
    case GgmlType::Q3_K: return "Q3_K";
    case GgmlType::Q4_K: return "Q4_K";
    case GgmlType::Q5_K: return "Q5_K";
    case GgmlType::Q6_K: return "Q6_K";
    case GgmlType::Q8_K: return "Q8_K";
    case GgmlType::IQ2_XXS: return "IQ2_XXS";
    case GgmlType::IQ2_XS: return "IQ2_XS";
    case GgmlType::IQ3_XXS: return "IQ3_XXS";
    case GgmlType::IQ1_S: return "IQ1_S";
    case GgmlType::IQ4_NL: return "IQ4_NL";
    case GgmlType::IQ3_S: return "IQ3_S";
    case GgmlType::IQ2_S: return "IQ2_S";
    case GgmlType::IQ4_XS: return "IQ4_XS";
    case GgmlType::IQ1_M: return "IQ1_M";
    case GgmlType::MXFP4: return "MXFP4";
    case GgmlType::I8: return "I8";
    case GgmlType::I16: return "I16";
    case GgmlType::I32: return "I32";
    case GgmlType::I64: return "I64";
    case GgmlType::F64: return "F64";
    case GgmlType::TQ1_0: return "TQ1_0";
    case GgmlType::TQ2_0: return "TQ2_0";
    default: return "OTHER";
  }
}

size_t ggml_type_block_size(GgmlType t) {
  switch (t) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16:
    case GgmlType::I8:
    case GgmlType::I16:
    case GgmlType::I32:
    case GgmlType::I64:
    case GgmlType::F64: return 1;
    case GgmlType::Q4_0:
    case GgmlType::Q4_1:
    case GgmlType::Q5_0:
    case GgmlType::Q5_1:
    case GgmlType::Q8_0:
    case GgmlType::Q8_1:
    case GgmlType::IQ4_NL:
    case GgmlType::MXFP4: return 32;
    default: return ggml_type_byte_size(t) ? 256 : 0;
  }
}

size_t ggml_type_byte_size(GgmlType t) {
  switch (t) {
    case GgmlType::F32: return 4;
    case GgmlType::F16:
    case GgmlType::BF16: return 2;
    case GgmlType::Q4_0: return 18;
    case GgmlType::Q4_1: return 20;
    case GgmlType::Q5_0: return 22;
    case GgmlType::Q5_1: return 24;
    case GgmlType::Q8_0: return 34;
    case GgmlType::Q8_1: return 36;
    case GgmlType::Q2_K: return 84;
    case GgmlType::Q3_K: return 110;
    case GgmlType::Q4_K: return 144;
    case GgmlType::Q5_K: return 176;
    case GgmlType::Q6_K: return 210;
    case GgmlType::Q8_K: return 292;
    case GgmlType::IQ4_NL: return 18;
    case GgmlType::IQ4_XS: return 136;
    case GgmlType::IQ2_XXS: return 66;
    case GgmlType::IQ2_XS: return 74;
    case GgmlType::IQ3_XXS: return 98;
    case GgmlType::IQ1_S: return 50;
    case GgmlType::IQ3_S: return 110;
    case GgmlType::IQ2_S: return 82;
    case GgmlType::IQ1_M: return 56;
    case GgmlType::TQ1_0: return 54;
    case GgmlType::TQ2_0: return 66;
    case GgmlType::MXFP4: return 17;
    case GgmlType::I8: return 1;
    case GgmlType::I16: return 2;
    case GgmlType::I32: return 4;
    case GgmlType::I64:
    case GgmlType::F64: return 8;
    default: return 0;
  }
}

namespace {
// GGUF is little endian. A Q3_K block need not start on a word boundary.
template <typename T>
T load_scalar(const uint8_t* p) {
  T value;
  std::memcpy(&value, p, sizeof value);
  return value;
}
float load_half(const uint8_t* p) { return load_scalar<_Float16>(p); }
constexpr int8_t iq4_values[] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                 1, 13, 25, 38, 53, 69, 89, 113};
}  // namespace

bool ggml_dequantize_row_f32(GgmlType t, const void* src, float* dst, uint64_t count) {
  const size_t block = ggml_type_block_size(t), bytes = ggml_type_byte_size(t);
  if (!src || !dst || !block || !count || count % block || count > SIZE_MAX / sizeof(float)) return false;
  auto p = static_cast<const uint8_t*>(src);
  if (t == GgmlType::F32) {
    std::memmove(dst, p, count * sizeof(float));
    return true;
  }
  for (; count; count -= block, p += bytes, dst += block) {
    switch (t) {
      case GgmlType::F16: *dst = load_half(p); break;
      case GgmlType::BF16: *dst = std::bit_cast<float>(uint32_t(load_scalar<uint16_t>(p)) << 16); break;
      case GgmlType::Q8_0:
        for (int i = 0; i < 32; ++i) dst[i] = load_half(p) * int8_t(p[2 + i]);
        break;
      case GgmlType::Q4_0:
      case GgmlType::Q4_1:
      case GgmlType::Q5_0:
      case GgmlType::Q5_1: {
        const bool five = t == GgmlType::Q5_0 || t == GgmlType::Q5_1;
        const bool affine = t == GgmlType::Q4_1 || t == GgmlType::Q5_1;
        const float d = load_half(p), m = affine ? load_half(p + 2) : 0;
        const int bias = affine ? 0 : (five ? 16 : 8);
        const auto q = p + bytes - 16;
        const uint32_t high = five ? load_scalar<uint32_t>(q - 4) : 0;
        for (int i = 0; i < 32; ++i) {
          const int v = ((q[i % 16] >> (4 * (i / 16))) & 15) | (((high >> i) & 1) << 4);
          dst[i] = d * (v - bias) + m;
        }
        break;
      }
      case GgmlType::IQ4_NL:
      case GgmlType::IQ4_XS: {
        const bool xs = t == GgmlType::IQ4_XS;
        const auto q = p + (xs ? 8 : 2);
        for (int g = 0; g < (xs ? 8 : 1); ++g) {
          float d = load_half(p);
          if (xs) {
            int scale = (p[4 + g / 2] >> (4 * (g % 2))) & 15;
            scale |= ((load_scalar<uint16_t>(p + 2) >> (2 * g)) & 3) << 4;
            d *= scale - 32;
          }
          for (int j = 0; j < 16; ++j) {
            const auto v = q[g * 16 + j];
            dst[g * 32 + j] = d * iq4_values[v & 15];
            dst[g * 32 + j + 16] = d * iq4_values[v >> 4];
          }
        }
        break;
      }
      case GgmlType::Q2_K:
      case GgmlType::Q3_K: {
        const bool q3 = t == GgmlType::Q3_K;
        const auto s = p + (q3 ? 96 : 0);
        for (int g = 0; g < 16; ++g) {
          const int lane = (g % 2) * 16;
          const auto q = p + (q3 ? 32 : 16) + (g / 8) * 32 + lane;
          const int shift = (g / 2 % 4) * 2;
          if (q3) {
            const int lo = (s[g % 8] >> (4 * (g / 8))) & 15;
            const int hi = (s[8 + g % 4] >> (2 * (g / 4))) & 3;
            const float d = load_half(p + 108) * (lo + 16 * hi - 32);
            for (int j = 0; j < 16; ++j) {
              const int sign = (p[lane + j] & (1 << (g / 2))) ? 0 : 4;
              dst[g * 16 + j] = d * (((q[j] >> shift) & 3) - sign);
            }
          } else {
            const float d = load_half(p + 80) * (s[g] & 15), m = load_half(p + 82) * (s[g] >> 4);
            for (int j = 0; j < 16; ++j) dst[g * 16 + j] = d * ((q[j] >> shift) & 3) - m;
          }
        }
        break;
      }
      case GgmlType::Q4_K:
      case GgmlType::Q5_K: {
        const auto s = p + 4;
        const auto q = p + bytes - 128;
        for (int g = 0; g < 8; ++g) {
          const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
          const int min = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
          const float d = load_half(p) * scale, m = load_half(p + 2) * min;
          for (int j = 0; j < 32; ++j) {
            int v = (q[(g / 2) * 32 + j] >> (4 * (g % 2))) & 15;
            if (t == GgmlType::Q5_K) v |= ((p[16 + j] >> g) & 1) << 4;
            dst[g * 32 + j] = d * v - m;
          }
        }
        break;
      }
      case GgmlType::Q6_K:
        for (int i = 0; i < 256; ++i) {
          const int g = i / 32 % 4, j = i % 32;
          const int lo = (p[i / 128 * 64 + g % 2 * 32 + j] >> (4 * (g / 2))) & 15;
          const int hi = (p[128 + i / 128 * 32 + j] >> (2 * g)) & 3;
          dst[i] = load_half(p + 208) * int8_t(p[192 + i / 16]) * (lo + 16 * hi - 32);
        }
        break;
      default: return false;
    }
  }
  return true;
}

namespace {
// Fit x ~= scale * code - min for 16 weights. As in GGML Q2_K, use |x|
// weights and select the affine fit with least weighted absolute error.
void fit_q2_group(const float* x, float& scale, float& min) {
  const auto [low, high] = std::minmax_element(x, x + 16);
  min = std::max(0.f, -*low);
  const float range = *high + min;
  scale = range / 3.f;
  if (range == 0) return;
  float sw = 0, sx = 0, best = 0;
  for (int i = 0; i < 16; ++i) {
    const float w = std::abs(x[i]);
    sw += w;
    sx += w * x[i];
    best += w * std::abs(scale * std::nearbyint((x[i] + min) * (3.f / range)) - min - x[i]);
  }
  const float base = min;
  for (int step = 0; step <= 15 && best > 0; ++step) {
    const float inv = (2.5f + step * 0.1f) / range;
    float codes[16], sq = 0, sqq = 0, sxq = 0;
    for (int i = 0; i < 16; ++i) {
      const float q = codes[i] = std::min(3.f, std::nearbyint(inv * (x[i] + base)));
      const float wq = std::abs(x[i]) * q;
      sq += wq;
      sqq += wq * q;
      sxq += wq * x[i];
    }
    const float det = sw * sqq - sq * sq;
    if (!(det > 0)) continue;
    float d = (sw * sxq - sq * sx) / det;
    float m = (sq * sxq - sqq * sx) / det;
    if (m < 0) { m = 0; d = sxq / sqq; }
    float error = 0;
    for (int i = 0; i < 16; ++i) error += std::abs(x[i]) * std::abs(d * codes[i] - m - x[i]);
    if (error < best && d >= 0) { best = error; scale = d; min = m; }
  }
}
}  // namespace

void ggml_quantize_row_q2_k(const float* src, void* dst, uint64_t count) {
  if (!src || !dst || count % 256) return;
  auto p = static_cast<uint8_t*>(dst);
  for (; count; count -= 256, src += 256, p += 84) {
    // Avoid converting non-finite codes to integers in this void API.
    for (int i = 0; i < 256; ++i)
      if (!std::isfinite(src[i])) return;
    float scales[16], mins[16];
    for (int g = 0; g < 16; ++g) fit_q2_group(src + 16 * g, scales[g], mins[g]);
    std::memset(p, 0, 84);
    auto pack = [&](const float* values, int shift, int offset) {
      const float peak = *std::max_element(values, values + 16);
      const _Float16 d = std::min(65504.f, peak / 15);
      std::memcpy(p + offset, &d, sizeof d);
      if (peak > 0) {
        for (int g = 0; g < 16; ++g) {
          const float ratio = values[g] == peak ? 1.f : values[g] / peak;
          p[g] |= int(std::nearbyint(15.f * ratio)) << shift;
        }
      }
      return float(d);
    };
    const float d = pack(scales, 0, 80), m = pack(mins, 4, 82);
    // Recompute codes with the stored FP16 scales, including constant groups.
    for (int g = 0; g < 16; ++g) {
      const float step = d * (p[g] & 15), bias = m * (p[g] >> 4);
      if (!step) continue;
      for (int j = 0; j < 16; ++j) {
        const float q = std::nearbyint((src[16 * g + j] + bias) / step);
        p[16 + g / 8 * 32 + g % 2 * 16 + j] |= int(std::clamp(q, 0.f, 3.f)) << (2 * (g / 2 % 4));
      }
    }
  }
}

namespace {

struct Cursor {
  const uint8_t* base;
  uint64_t size;
  uint64_t pos = 0;

  bool has(uint64_t n) const { return n <= size && pos <= size - n; }

  template <typename T>
  bool read(T& out) {
    if (!has(sizeof(T))) return false;
    std::memcpy(&out, base + pos, sizeof(T));
    pos += sizeof(T);
    return true;
  }

  bool read_str(std::string& out) {
    uint64_t len = 0;
    if (!read(len) || len > (64ULL << 20) || !has(len)) return false;
    out.assign(reinterpret_cast<const char*>(base + pos), static_cast<size_t>(len));
    pos += len;
    return true;
  }

  bool skip_str() {
    uint64_t len = 0;
    if (!read(len) || !has(len)) return false;
    pos += len;
    return true;
  }

  bool skip_value(uint32_t vtype, int depth = 0) {
    if (depth > 8) return false;
    switch (vtype) {
      case 0: case 1: case 7: return has(1) && ((pos += 1), true);
      case 2: case 3: return has(2) && ((pos += 2), true);
      case 4: case 5: case 6: return has(4) && ((pos += 4), true);
      case 10: case 11: case 12: return has(8) && ((pos += 8), true);
      case 8: return skip_str();
      case 9: {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!read(et) || !read(cnt)) return false;
        if (et == 8 || et == 9) {
          if (cnt > (1ULL << 24)) return false;
          for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_value(et, depth + 1)) return false;
          }
          return true;
        }
        uint64_t elem_sz = 0;
        if (et == 0 || et == 1 || et == 7) elem_sz = 1;
        else if (et == 2 || et == 3) elem_sz = 2;
        else if (et == 4 || et == 5 || et == 6) elem_sz = 4;
        else if (et == 10 || et == 11 || et == 12) elem_sz = 8;
        else return false;
        if (cnt > (size - pos) / elem_sz) return false;
        pos += cnt * elem_sz;
        return true;
      }
      default: return false;
    }
  }

  bool read_value(uint32_t vtype, GgufValue& out) {
    switch (vtype) {
      case 0: { uint8_t v; if (!read(v)) return false; out.kind = GgufValue::UINT; out.u64 = v; return true; }
      case 1: { int8_t v; if (!read(v)) return false; out.kind = GgufValue::INT; out.i64 = v; return true; }
      case 2: { uint16_t v; if (!read(v)) return false; out.kind = GgufValue::UINT; out.u64 = v; return true; }
      case 3: { int16_t v; if (!read(v)) return false; out.kind = GgufValue::INT; out.i64 = v; return true; }
      case 4: { uint32_t v; if (!read(v)) return false; out.kind = GgufValue::UINT; out.u64 = v; return true; }
      case 5: { int32_t v; if (!read(v)) return false; out.kind = GgufValue::INT; out.i64 = v; return true; }
      case 6: { float v; if (!read(v)) return false; out.kind = GgufValue::FLOAT; out.f64 = v; return true; }
      case 7: { uint8_t v; if (!read(v)) return false; out.kind = GgufValue::BOOL; out.b = (v != 0); return true; }
      case 8: { out.kind = GgufValue::STRING; return read_str(out.str); }
      case 10: { uint64_t v; if (!read(v)) return false; out.kind = GgufValue::UINT; out.u64 = v; return true; }
      case 11: { int64_t v; if (!read(v)) return false; out.kind = GgufValue::INT; out.i64 = v; return true; }
      case 12: { double v; if (!read(v)) return false; out.kind = GgufValue::FLOAT; out.f64 = v; return true; }
      case 9: {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!read(et) || !read(cnt)) return false;
        out.kind = GgufValue::ARRAY_SUMMARY;
        out.array_elem_type = et;
        out.array_len = cnt;
        out.array_data_offset = pos;
        // Skip array payload fast (avoid allocating huge vocab arrays during inspection)
        if (et == 8 || et == 9) {
          if (cnt > (1ULL << 24)) return false;
          for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_value(et, 1)) return false;
          }
          return true;
        }
        uint64_t elem_sz = 0;
        if (et == 0 || et == 1 || et == 7) elem_sz = 1;
        else if (et == 2 || et == 3) elem_sz = 2;
        else if (et == 4 || et == 5 || et == 6) elem_sz = 4;
        else if (et == 10 || et == 11 || et == 12) elem_sz = 8;
        else return false;
        if (cnt > (size - pos) / elem_sz) return false;
        pos += cnt * elem_sz;
        return true;
      }
      default: return false;
    }
  }
};

}  // namespace

GgufFile::~GgufFile() { close(); }

void GgufFile::close() {
  if (base_) {
    munmap(const_cast<uint8_t*>(base_), static_cast<size_t>(file_size_));
    base_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  file_size_ = 0;
  kv_.clear();
  tensors_.clear();
  tensor_index_.clear();
}

bool GgufFile::open(const std::string& path, std::string& err) {
  close();
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    err = "Cannot open GGUF file: " + path;
    return false;
  }
  struct stat st {};
  if (fstat(fd_, &st) != 0 || st.st_size < 24) {
    err = "Invalid GGUF file size: " + path;
    close();
    return false;
  }
  file_size_ = static_cast<uint64_t>(st.st_size);
  void* ptr = mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ, MAP_SHARED, fd_, 0);
  if (ptr == MAP_FAILED) {
    err = "mmap failed for: " + path;
    close();
    return false;
  }
  base_ = static_cast<const uint8_t*>(ptr);
  path_ = path;

  Cursor c{base_, file_size_, 0};
  uint32_t magic = 0;
  uint64_t tensor_count = 0, kv_count = 0;
  if (!c.read(magic) || magic != 0x46554747u /* 'GGUF' */) {
    err = "Not a GGUF file (bad magic): " + path;
    close();
    return false;
  }
  if (!c.read(version_) || version_ < 2 || version_ > 3) {
    err = "Unsupported GGUF version: " + std::to_string(version_);
    close();
    return false;
  }
  if (!c.read(tensor_count) || !c.read(kv_count)) {
    err = "Truncated GGUF header";
    close();
    return false;
  }
  if (tensor_count > 1000000ULL || kv_count > 1000000ULL) {
    err = "GGUF header counts exceed safety bounds";
    close();
    return false;
  }

  kv_.reserve(static_cast<size_t>(kv_count));
  for (uint64_t i = 0; i < kv_count; ++i) {
    std::string key;
    uint32_t vtype = 0;
    GgufValue val;
    val.record_offset = c.pos;
    if (!c.read_str(key) || !c.read(vtype) || !c.read_value(vtype, val)) {
      err = "Failed parsing GGUF KV #" + std::to_string(i);
      close();
      return false;
    }
    val.record_bytes = c.pos - val.record_offset;
    kv_[std::move(key)] = std::move(val);
  }

  alignment_ = get_u64("general.alignment", 32);
  if (alignment_ == 0 || (alignment_ & (alignment_ - 1)) != 0 || alignment_ > (1ULL << 20)) {
    alignment_ = 32;
  }

  tensors_.resize(static_cast<size_t>(tensor_count));
  tensor_index_.reserve(static_cast<size_t>(tensor_count));
  for (uint64_t i = 0; i < tensor_count; ++i) {
    auto& t = tensors_[static_cast<size_t>(i)];
    uint32_t type_raw = 0;
    if (!c.read_str(t.name) || !c.read(t.n_dims) || t.n_dims == 0 || t.n_dims > 4) {
      err = "Failed parsing tensor header #" + std::to_string(i);
      close();
      return false;
    }
    t.n_elements = 1;
    for (uint32_t d = 0; d < t.n_dims; ++d) {
      if (!c.read(t.dims[d]) || t.dims[d] == 0) {
        err = "Invalid tensor dims";
        close();
        return false;
      }
      if (t.n_elements > UINT64_MAX / t.dims[d]) {
        err = "Tensor element count overflow";
        close();
        return false;
      }
      t.n_elements *= t.dims[d];
    }
    if (!c.read(type_raw) || !c.read(t.rel_offset)) {
      err = "Truncated tensor type/offset";
      close();
      return false;
    }
    t.type = static_cast<GgmlType>(type_raw);
    size_t bs = ggml_type_block_size(t.type);
    size_t bsz = ggml_type_byte_size(t.type);
    if (bs > 0 && bsz > 0) {
      uint64_t n_blocks = 1 + (t.n_elements - 1) / bs;
      if (n_blocks > UINT64_MAX / bsz) {
        err = "Tensor byte size overflow";
        close();
        return false;
      }
      t.n_bytes = n_blocks * bsz;
    } else {
      t.n_bytes = 0;
    }
    tensor_index_[t.name] = static_cast<size_t>(i);
  }

  if (c.pos > file_size_ || c.pos > UINT64_MAX - alignment_) {
    err = "Invalid GGUF data offset";
    close();
    return false;
  }
  data_offset_ = (c.pos + alignment_ - 1) / alignment_ * alignment_;
  if (data_offset_ > file_size_) {
    err = "GGUF data offset exceeds file size";
    close();
    return false;
  }
  for (auto& t : tensors_) {
    if (t.rel_offset > file_size_ - data_offset_) {
      err = "Tensor offset out of bounds: " + t.name;
      close();
      return false;
    }
    t.file_offset = data_offset_ + t.rel_offset;
    if (t.n_bytes > file_size_ - t.file_offset) {
      err = "Tensor payload exceeds file size: " + t.name;
      close();
      return false;
    }
  }
  return true;
}

const GgufTensorInfo* GgufFile::find_tensor(const std::string& name) const {
  auto it = tensor_index_.find(name);
  if (it == tensor_index_.end()) return nullptr;
  return &tensors_[it->second];
}

std::string GgufFile::get_string(const std::string& key, const std::string& fallback) const {
  auto it = kv_.find(key);
  if (it == kv_.end() || it->second.kind != GgufValue::STRING) return fallback;
  return it->second.str;
}

uint64_t GgufFile::get_u64(const std::string& key, uint64_t fallback) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) return fallback;
  if (it->second.kind == GgufValue::UINT) return it->second.u64;
  if (it->second.kind == GgufValue::INT && it->second.i64 >= 0) return static_cast<uint64_t>(it->second.i64);
  return fallback;
}

double GgufFile::get_f64(const std::string& key, double fallback) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) return fallback;
  if (it->second.kind == GgufValue::FLOAT) return it->second.f64;
  if (it->second.kind == GgufValue::UINT) return static_cast<double>(it->second.u64);
  if (it->second.kind == GgufValue::INT) return static_cast<double>(it->second.i64);
  return fallback;
}

bool GgufFile::get_bool(const std::string& key, bool fallback) const {
  auto it = kv_.find(key);
  if (it == kv_.end() || it->second.kind != GgufValue::BOOL) return fallback;
  return it->second.b;
}

bool GgufFile::get_string_array(const std::string& key, std::vector<std::string>& out) const {
  auto it = kv_.find(key);
  if (it == kv_.end() || it->second.kind != GgufValue::ARRAY_SUMMARY || it->second.array_elem_type != 8u || !base_) {
    return false;
  }
  const uint64_t cnt = it->second.array_len;
  if (cnt > (1ULL << 24)) return false;
  Cursor c{base_, file_size_, it->second.array_data_offset};
  out.clear();
  out.reserve(static_cast<size_t>(cnt));
  for (uint64_t i = 0; i < cnt; ++i) {
    std::string s;
    if (!c.read_str(s)) {
      out.clear();
      return false;
    }
    out.push_back(std::move(s));
  }
  return true;
}

bool GgufFile::get_i32_array(const std::string& key, std::vector<int32_t>& out) const {
  auto it = kv_.find(key);
  if (it == kv_.end() || it->second.kind != GgufValue::ARRAY_SUMMARY || !base_) {
    return false;
  }
  const uint32_t et = it->second.array_elem_type;
  if (et != 4u && et != 5u) return false; // UINT32 or INT32
  const uint64_t cnt = it->second.array_len;
  if (cnt > (1ULL << 24)) return false;
  Cursor c{base_, file_size_, it->second.array_data_offset};
  out.clear();
  out.reserve(static_cast<size_t>(cnt));
  for (uint64_t i = 0; i < cnt; ++i) {
    int32_t v = 0;
    if (!c.read(v)) {
      out.clear();
      return false;
    }
    out.push_back(v);
  }
  return true;
}

bool GgufFile::get_u64_array(const std::string& key, std::vector<uint64_t>& out) const {
  auto it = kv_.find(key);
  if (it == kv_.end() || it->second.kind != GgufValue::ARRAY_SUMMARY || !base_) {
    return false;
  }
  const uint32_t et = it->second.array_elem_type;
  const uint64_t cnt = it->second.array_len;
  if (cnt > (1ULL << 24)) return false;
  Cursor c{base_, file_size_, it->second.array_data_offset};
  out.clear();
  out.reserve(static_cast<size_t>(cnt));
  for (uint64_t i = 0; i < cnt; ++i) {
    if (et == 10u || et == 11u) {
      uint64_t v = 0;
      if (!c.read(v)) { out.clear(); return false; }
      out.push_back(v);
    } else if (et == 4u || et == 5u) {
      uint32_t v = 0;
      if (!c.read(v)) { out.clear(); return false; }
      out.push_back(v);
    } else {
      return false;
    }
  }
  return true;
}

static bool parse_ollama_manifest_file(const std::string& manifest_path,
                                       const std::string& blobs_dir,
                                       std::vector<std::string>& out_paths) {
  FILE* f = std::fopen(manifest_path.c_str(), "rb");
  if (!f) return false;
  std::string json;
  char buf[4096];
  size_t n = 0;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
    if (json.size() + n > (1U << 20)) break;
    json.append(buf, n);
  }
  std::fclose(f);

  // Extract digests for model & projector layers directly without needing ollama daemon
  const char* targets[] = {
      "application/vnd.ollama.image.model",
      "application/vnd.ollama.image.projector",
  };
  struct stat st {};
  for (const char* media : targets) {
    size_t pos = 0;
    while ((pos = json.find(media, pos)) != std::string::npos) {
      size_t obj_end = json.find('}', pos);
      size_t dig_pos = json.find("\"digest\"", pos);
      if (dig_pos != std::string::npos && (obj_end == std::string::npos || dig_pos < obj_end)) {
        size_t q1 = json.find('"', dig_pos + 8);
        size_t q2 = (q1 != std::string::npos) ? json.find('"', q1 + 1) : std::string::npos;
        if (q1 != std::string::npos && q2 != std::string::npos) {
          std::string digest = json.substr(q1 + 1, q2 - q1 - 1);
          if (digest.rfind("sha256:", 0) == 0) {
            std::string blob = blobs_dir + "/sha256-" + digest.substr(7);
            if (stat(blob.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
              out_paths.push_back(blob);
            }
          }
        }
      }
      pos += std::strlen(media);
    }
  }
  return !out_paths.empty();
}

static std::string find_ollama_binary() {
  static const char* kCandidates[] = {
      "/opt/homebrew/bin/ollama",
      "/usr/local/bin/ollama",
      "/Applications/Ollama.app/Contents/Resources/ollama",
  };
  for (const char* p : kCandidates) {
    if (access(p, X_OK) == 0) return std::string(p);
  }
  return "ollama";
}

static bool has_gguf_extension(const std::filesystem::path& p);

// Bounded non-blocking check for external/removable volume readability.
// When macOS TCC ("access files on a removable volume") is awaiting user approval
// or an external mount is wedged, kernel ::open() blocks the calling thread until
// answered. Coalescing one background probe per external mount root keeps /v1/models
// responsive for internal-disk models and automatically picks up external models
// as soon as the user approves the macOS TCC prompt.
static bool can_read_external_path_bounded(const std::string& raw_path) {
  if (!is_external_volume_path(raw_path)) return true;

  std::string probe_root = raw_path;
  constexpr std::string_view kVolPrefix = "/Volumes/";
  if (std::string_view(raw_path).substr(0, kVolPrefix.size()) == kVolPrefix) {
    size_t slash = raw_path.find('/', kVolPrefix.size());
    probe_root = (slash == std::string::npos) ? raw_path : raw_path.substr(0, slash);
  }

  struct ExtProbeState {
    std::mutex mu;
    std::condition_variable cv;
    bool in_flight = false;
    bool has_result = false;
    bool last_ok = false;
    std::chrono::steady_clock::time_point finished_at{};
  };

  static std::mutex s_map_mu;
  static std::unordered_map<std::string, std::shared_ptr<ExtProbeState>> s_probes;

  std::shared_ptr<ExtProbeState> st;
  {
    std::lock_guard<std::mutex> g(s_map_mu);
    auto& slot = s_probes[probe_root];
    if (!slot) slot = std::make_shared<ExtProbeState>();
    st = slot;
  }

  std::unique_lock<std::mutex> lk(st->mu);
  const auto now = std::chrono::steady_clock::now();
  if (!st->in_flight && st->has_result && st->last_ok &&
      (now - st->finished_at) < std::chrono::seconds(5)) {
    return true;
  }

  int wait_ms = 200;
  if (!st->in_flight) {
    st->in_flight = true;
    wait_ms = 1200;
    std::thread([st, probe_root]() {
      int fd = ::open(probe_root.c_str(), O_RDONLY);
      bool ok = (fd >= 0);
      if (fd >= 0) ::close(fd);
      std::lock_guard<std::mutex> g(st->mu);
      st->in_flight = false;
      st->has_result = true;
      st->last_ok = ok;
      st->finished_at = std::chrono::steady_clock::now();
      st->cv.notify_all();
    }).detach();
  }

  st->cv.wait_for(lk, std::chrono::milliseconds(wait_ms), [&]() { return !st->in_flight; });
  if (st->in_flight) return false;
  return st->last_ok;
}

static std::vector<std::filesystem::path> mako_files() {
  namespace fs = std::filesystem;
  std::vector<fs::path> roots, files;
  std::unordered_set<std::string> seen_roots;
  auto add_root = [&](const fs::path& p) {
    if (p.empty()) return;
    std::string s = p.lexically_normal().string();
    if (seen_roots.insert(s).second) roots.push_back(p);
  };
  if (const char* dir = std::getenv("MAKO_MODELS_DIR"); dir && *dir) add_root(fs::path(dir));
  if (const char* home = std::getenv("HOME"); home && *home)
    add_root(fs::path(home) / "Library/Application Support/Mako/models");

  fs::path conf_path;
  if (const char* data_dir = std::getenv("MAKO_DATA_DIR"); data_dir && *data_dir) {
    conf_path = fs::path(data_dir) / "model_dirs.conf";
  } else if (const char* home = std::getenv("HOME"); home && *home) {
    conf_path = fs::path(home) / "Library/Application Support/Mako/model_dirs.conf";
  }
  if (!conf_path.empty()) {
    if (FILE* f = std::fopen(conf_path.c_str(), "rb")) {
      std::string content;
      char buf[4096];
      size_t n = 0;
      while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
        if (content.size() + n > (256U << 10)) {
          content.append(buf, (256U << 10) - content.size());
          break;
        }
        content.append(buf, n);
      }
      std::fclose(f);
      size_t pos = 0;
      while (pos <= content.size()) {
        size_t nl = content.find('\n', pos);
        std::string_view line = (nl == std::string::npos)
                                    ? std::string_view(content).substr(pos)
                                    : std::string_view(content).substr(pos, nl - pos);
        while (!line.empty() &&
               (line.front() == ' ' || line.front() == '\t' || line.front() == '\r' ||
                line.front() == '\v' || line.front() == '\f')) {
          line.remove_prefix(1);
        }
        while (!line.empty() &&
               (line.back() == ' ' || line.back() == '\t' || line.back() == '\r' ||
                line.back() == '\v' || line.back() == '\f')) {
          line.remove_suffix(1);
        }
        if (!line.empty() && line.front() != '#' && line.front() == '/' && line.size() > 1) {
          add_root(fs::path(std::string(line)));
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
      }
    }
  }

  std::unordered_set<std::string> seen;
  for (const auto& root : roots) {
    if (!can_read_external_path_bounded(root.string())) continue;
    std::error_code ec;
    fs::directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end;
    for (; !ec && it != end; it.increment(ec)) {
      const auto& p = it->path();
      std::error_code fec;
      if (!has_gguf_extension(p) || p.filename().string().starts_with(".") ||
          !it->is_regular_file(fec)) continue;
      auto canon = fs::canonical(p, fec);
      if (!fec && seen.insert(canon.string()).second) files.push_back(p);
    }
  }
  return files;
}

static std::vector<std::string> discover_ollama_roots() {
  namespace fs = std::filesystem;
  std::vector<std::string> roots;
  std::unordered_set<std::string> seen;
  auto push_unique = [&](const std::string& raw) {
    if (raw.empty()) return;
    std::string norm = fs::path(raw).lexically_normal().string();
    while (norm.size() > 1 && norm.back() == '/') norm.pop_back();
    if (seen.insert(norm).second) roots.push_back(norm);
  };

  const char* home = std::getenv("HOME");
  const std::string home_str = (home && *home) ? std::string(home) : std::string();

  if (const char* env_dir = std::getenv("OLLAMA_MODELS"); env_dir && *env_dir) {
    push_unique(env_dir);
    if (!home_str.empty()) push_unique(home_str + "/.ollama/models");
    return roots;
  }

  // macOS GUI apps launched via LaunchServices do not source shell dotfiles.
  // Parse OLLAMA_MODELS assignments read-only without spawning a shell.
  if (!home_str.empty()) {
    static const char* kDotfiles[] = {
        ".zshenv", ".zprofile", ".zshrc", ".profile", ".bash_profile", ".bashrc",
    };
    std::string found_from_rc;
    for (const char* rc : kDotfiles) {
      std::ifstream in(fs::path(home_str) / rc, std::ios::binary);
      if (!in.is_open()) continue;
      std::string line;
      size_t total = 0;
      while (total < (256U << 10) && std::getline(in, line)) {
        total += line.size() + 1;
        size_t i = 0;
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) ++i;
        if (i >= line.size() || line[i] == '#') continue;
        std::string_view sv(line.data() + i, line.size() - i);
        if (sv.starts_with("export")) {
          if (sv.size() <= 6 || (sv[6] != ' ' && sv[6] != '\t')) continue;
          sv.remove_prefix(6);
          while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
        }
        if (!sv.starts_with("OLLAMA_MODELS=")) continue;
        sv.remove_prefix(14);
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
        std::string val;
        if (!sv.empty() && (sv.front() == '"' || sv.front() == '\'')) {
          char q = sv.front();
          sv.remove_prefix(1);
          size_t endq = sv.find(q);
          if (endq == std::string_view::npos) continue;
          val.assign(sv.substr(0, endq));
        } else {
          size_t cut = sv.find_first_of(" \t\r;#");
          val.assign(cut == std::string_view::npos ? sv : sv.substr(0, cut));
        }
        if (val.starts_with("~/")) val = home_str + val.substr(1);
        else if (val.starts_with("$HOME/")) val = home_str + val.substr(5);
        else if (val.starts_with("${HOME}/")) val = home_str + val.substr(7);
        if (!val.empty() && val.front() == '/') found_from_rc = val;
      }
    }
    if (!found_from_rc.empty() && can_read_external_path_bounded(found_from_rc)) {
      std::error_code ec;
      if (fs::is_directory(found_from_rc, ec)) push_unique(found_from_rc);
    }
    push_unique(home_str + "/.ollama/models");
  }

  // Also check common Ollama model stores on mounted external volumes (bounded, non-blocking).
  std::error_code vec;
  for (fs::directory_iterator it("/Volumes", fs::directory_options::skip_permission_denied, vec), end;
       !vec && it != end; it.increment(vec)) {
    const auto name = it->path().filename().string();
    if (name.empty() || name.front() == '.' || name == "Macintosh HD") continue;
    const std::string vol_str = it->path().string();
    if (!can_read_external_path_bounded(vol_str)) continue;
    for (const char* rel : {"ollama-models", ".ollama/models"}) {
      fs::path cand = it->path() / rel;
      std::error_code ec;
      if (fs::is_directory(cand / "manifests", ec) || fs::is_directory(cand / "manifests-v2", ec)) {
        push_unique(cand.string());
      }
    }
  }
  return roots;
}

bool resolve_ollama_model_blobs(const std::string& model_or_path,
                                std::vector<std::string>& out_paths,
                                std::string& err) {
  out_paths.clear();
  struct stat st {};
  if (stat(model_or_path.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
    out_paths.push_back(model_or_path);
    return true;
  }
  const bool prefixed = model_or_path.starts_with("mako/");
  const auto stem = prefixed ? model_or_path.substr(5) : model_or_path;
  std::string mako;
  bool ambiguous = false;
  if (stem.find('/') == std::string::npos) {
    for (const auto& p : mako_files()) {
      if (p.stem() != stem) continue;
      if (prefixed) {
        out_paths.push_back(p.string());
        return true;
      }
      ambiguous |= !mako.empty();
      mako = p.string();
    }
  }
  if (prefixed || ambiguous) {
    err = prefixed ? "Unknown Mako model" : "Ambiguous model name, use mako/<stem>";
    return false;
  }
  // Safe validation: Ollama model name characters only
  for (char ch : model_or_path) {
    bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
              (ch >= '0' && ch <= '9') || ch == ':' || ch == '-' ||
              ch == '_' || ch == '.' || ch == '/';
    if (!ok && mako.empty()) {
      err = "Invalid model name: " + model_or_path;
      return false;
    }
  }

  // 1. Direct filesystem manifest lookup (supports both manifests and Ollama 0.14+ manifests-v2 offline!)
  std::string repo = model_or_path;
  std::string tag = "latest";
  size_t colon = model_or_path.rfind(':');
  if (colon != std::string::npos) {
    repo = model_or_path.substr(0, colon);
    tag = model_or_path.substr(colon + 1);
  }
  std::string sub_path = (repo.find('/') == std::string::npos) ? ("library/" + repo + "/" + tag) : (repo + "/" + tag);
  const char* kManifestBases[] = {
      "manifests/registry.ollama.ai/",
      "manifests-v2/ollama.com/",
      "manifests-v2/registry.ollama.ai/",
  };
  const std::vector<std::string> roots = discover_ollama_roots();
  for (const auto& root : roots) {
    for (const char* base : kManifestBases) {
      if (parse_ollama_manifest_file(root + "/" + base + sub_path, root + "/blobs", out_paths)) {
        return true;
      }
    }
  }

  if (!mako.empty()) {
    out_paths.push_back(mako);
    return true;
  }

  // 2. Fallback to `ollama show --modelfile` when user stores models on a custom volume outside OLLAMA_MODELS
  std::string ollama_bin = find_ollama_binary();
  std::string cmd = "'" + ollama_bin + "' show --modelfile '" + model_or_path + "' 2>/dev/null";
  FILE* fp = popen(cmd.c_str(), "r");
  if (!fp) {
    err = "Failed to resolve model blobs (set OLLAMA_MODELS or pass direct .gguf path)";
    return false;
  }
  char line[2048];
  while (fgets(line, sizeof(line), fp)) {
    if (std::strncmp(line, "FROM ", 5) == 0) {
      std::string p(line + 5);
      while (!p.empty() && (p.back() == '\n' || p.back() == '\r' || p.back() == ' ')) p.pop_back();
      if (!p.empty() && p[0] == '/') {
        if (stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
          out_paths.push_back(p);
        }
      }
    }
  }
  pclose(fp);
  if (out_paths.empty()) {
    err = "Could not resolve any local GGUF blobs for: " + model_or_path;
    return false;
  }
  return true;
}

bool is_external_volume_path(const std::string& path) {
  if (path.empty()) return false;
  if (path.starts_with("/Volumes/")) return true;
  struct statfs vol {};
  if (::statfs(path.c_str(), &vol) != 0) return false;
  if (std::string_view(vol.f_mntonname).starts_with("/Volumes/")) return true;
  return (vol.f_flags & MNT_LOCAL) == 0;
}

static int query_vm_pressure_level() {
  int level = 1;
  size_t sz = sizeof(level);
  if (::sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &sz, nullptr, 0) != 0) {
    return 1;
  }
  return level;
}

bool prewarm_file_ranges_to_ubc(
    const std::string& path,
    const uint8_t* mapped_base,
    uint64_t file_size,
    const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
    uint32_t num_threads,
    const std::atomic<bool>* cancel_flag,
    const UbcPrewarmProgressFn& on_progress,
    UbcPrewarmStats& out_stats) {
  out_stats = {};
  const auto t0 = std::chrono::steady_clock::now();

  if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
    out_stats.cancelled = true;
    return false;
  }

  if (const char* env = std::getenv("MAKO_PREWARM_WEIGHTS");
      env && (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
    return true;
  }

  if (path.empty() || file_size == 0 || ranges.empty()) {
    return true;
  }

  uint32_t eff_threads = (num_threads > 0u) ? num_threads : 4u;
  if (const char* env_t = std::getenv("MAKO_PREWARM_THREADS"); env_t && env_t[0] != '\0') {
    char* endp = nullptr;
    long parsed = std::strtol(env_t, &endp, 10);
    if (endp && *endp == '\0' && parsed >= 1 && parsed <= 16) {
      eff_threads = static_cast<uint32_t>(parsed);
    }
  }

  const uint64_t page_sz = static_cast<uint64_t>(getpagesize());
  constexpr uint64_t kCoalesceGap = 64ULL << 10;
  constexpr uint64_t kChunkBytes = 4ULL << 20;

  // Clamp, sort, and coalesce adjacent intervals without crossing large excluded regions (e.g. PLE).
  std::vector<std::pair<uint64_t, uint64_t>> intervals;
  intervals.reserve(ranges.size());
  for (const auto& [off, len] : ranges) {
    if (len == 0 || off >= file_size) continue;
    const uint64_t end = off + std::min<uint64_t>(len, file_size - off);
    if (end > off) intervals.emplace_back(off, end);
  }
  if (intervals.empty()) return true;

  std::sort(intervals.begin(), intervals.end());
  std::vector<std::pair<uint64_t, uint64_t>> merged;
  merged.reserve(intervals.size());
  for (const auto& [s, e] : intervals) {
    if (!merged.empty() && s <= merged.back().second + kCoalesceGap) {
      merged.back().second = std::max(merged.back().second, e);
    } else {
      merged.emplace_back(s, e);
    }
  }

  // Page-align merged intervals and split into 4 MiB chunks.
  struct Chunk {
    uint64_t begin;
    uint64_t end;
  };
  std::vector<Chunk> all_chunks;
  uint64_t prev_end = 0;
  for (const auto& [s, e] : merged) {
    uint64_t ab = (s / page_sz) * page_sz;
    uint64_t ae = std::min<uint64_t>(file_size, ((e + page_sz - 1u) / page_sz) * page_sz);
    if (ab < prev_end) ab = prev_end;
    if (ae <= ab) continue;
    prev_end = ae;
    for (uint64_t cur = ab; cur < ae; cur += kChunkBytes) {
      all_chunks.push_back(Chunk{cur, std::min<uint64_t>(ae, cur + kChunkBytes)});
    }
  }
  if (all_chunks.empty()) return true;

  // Fast mincore() scan: skip already-resident 4 MiB chunks with zero disk I/O.
  std::vector<Chunk> cold_chunks;
  cold_chunks.reserve(all_chunks.size());
  std::vector<char> core_vec;
  volatile uint8_t active_sink = 0;
  uint64_t total_bytes = 0;
  uint64_t resident_bytes = 0;

  for (const auto& ch : all_chunks) {
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      out_stats.cancelled = true;
      return false;
    }
    const uint64_t clen = ch.end - ch.begin;
    total_bytes += clen;
    bool all_resident = false;
    if (mapped_base != nullptr) {
      const size_t n_pages = static_cast<size_t>((clen + page_sz - 1u) / page_sz);
      if (core_vec.size() < n_pages) core_vec.resize(n_pages);
      if (::mincore(mapped_base + ch.begin, static_cast<size_t>(clen), core_vec.data()) == 0) {
        all_resident = true;
        for (size_t p = 0; p < n_pages; ++p) {
          if ((core_vec[p] & 1) == 0) {
            all_resident = false;
            break;
          }
        }
        if (all_resident) {
          uint8_t acc = 0;
          for (size_t p = 0; p < n_pages; ++p) {
            acc ^= mapped_base[ch.begin + static_cast<uint64_t>(p) * page_sz];
          }
          active_sink = static_cast<uint8_t>(active_sink ^ acc);
        }
      }
    }
    if (all_resident) {
      resident_bytes += clen;
    } else {
      cold_chunks.push_back(ch);
    }
  }

  out_stats.target_bytes = total_bytes;
  out_stats.resident_bytes = resident_bytes;

  if (cold_chunks.empty()) {
    out_stats.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (on_progress) on_progress(total_bytes, total_bytes, 0u);
    return true;
  }

  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return true;  // Graceful fallback to mmap demand paging.
  }
  ::fcntl(fd, F_RDAHEAD, 1);

  if (on_progress) on_progress(resident_bytes, total_bytes, 0u);

  const auto t_io0 = std::chrono::steady_clock::now();
  const size_t n_workers = std::min<size_t>(eff_threads, cold_chunks.size());
  std::atomic<size_t> next_idx{0};
  std::atomic<uint64_t> read_done{0};
  std::atomic<bool> cancelled{false};
  std::atomic<bool> pressure_stop{false};
  std::mutex progress_mu;
  auto last_report = t_io0;

  auto worker_fn = [&]() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    std::vector<uint8_t> buf(static_cast<size_t>(kChunkBytes));
    volatile uint8_t pte_sink = 0;
    while (true) {
      if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        cancelled.store(true, std::memory_order_release);
        break;
      }
      if (pressure_stop.load(std::memory_order_acquire)) break;
      const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
      if (idx >= cold_chunks.size()) break;

      if ((idx & 15u) == 0u && query_vm_pressure_level() >= 2) {
        pressure_stop.store(true, std::memory_order_release);
        break;
      }

      const Chunk ch = cold_chunks[idx];
      const uint64_t clen = ch.end - ch.begin;
      uint64_t off = 0;
      bool io_ok = true;
      while (off < clen) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
          cancelled.store(true, std::memory_order_release);
          io_ok = false;
          break;
        }
        const size_t want = static_cast<size_t>(clen - off);
        ssize_t r = ::pread(fd, buf.data() + off, want, static_cast<off_t>(ch.begin + off));
        if (r < 0) {
          if (errno == EINTR) continue;
          io_ok = false;
          break;
        }
        if (r == 0) {
          io_ok = false;
          break;
        }
        off += static_cast<uint64_t>(r);
      }
      if (!io_ok) break;

      // Soft-populate process PTEs in parallel across worker cores while pages are hot in SLC/L2.
      if (mapped_base != nullptr) {
        uint8_t acc = 0;
        for (uint64_t p = ch.begin; p < ch.end; p += page_sz) {
          acc ^= mapped_base[p];
        }
        pte_sink = static_cast<uint8_t>(pte_sink ^ acc);
      }

      const uint64_t done_cold = read_done.fetch_add(clen, std::memory_order_relaxed) + clen;
      if (on_progress) {
        std::unique_lock<std::mutex> lk(progress_mu, std::try_to_lock);
        if (lk.owns_lock()) {
          const auto now = std::chrono::steady_clock::now();
          if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_report).count() >= 120) {
            last_report = now;
            const double sec = std::chrono::duration<double>(now - t_io0).count();
            const uint64_t bps = (sec > 1e-4) ? static_cast<uint64_t>(done_cold / sec) : 0u;
            on_progress(std::min(total_bytes, resident_bytes + done_cold), total_bytes, bps);
          }
        }
      }
    }
  };

  std::vector<std::thread> workers;
  workers.reserve(n_workers);
  for (size_t i = 0; i < n_workers; ++i) {
    workers.emplace_back(worker_fn);
  }
  for (auto& w : workers) {
    if (w.joinable()) w.join();
  }
  ::close(fd);

  const auto t_end = std::chrono::steady_clock::now();
  const uint64_t total_read = read_done.load(std::memory_order_relaxed);
  const double io_sec = std::chrono::duration<double>(t_end - t_io0).count();
  out_stats.read_bytes = total_read;
  out_stats.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
  out_stats.read_bps = (total_read > 0 && io_sec > 1e-6) ? (static_cast<double>(total_read) / io_sec) : 0.0;
  out_stats.cancelled = cancelled.load(std::memory_order_acquire) ||
                        (cancel_flag && cancel_flag->load(std::memory_order_acquire));

  if (out_stats.cancelled) {
    return false;
  }
  if (on_progress) {
    on_progress(std::min(total_bytes, resident_bytes + total_read), total_bytes,
                static_cast<uint64_t>(out_stats.read_bps));
  }
  return true;
}

bool peek_gguf_arch(const std::string& model_or_path,
                    std::string& out_arch,
                    std::string& out_blob_path,
                    std::string& err) {
  out_arch.clear();
  out_blob_path.clear();
  std::vector<std::string> blobs;
  if (!resolve_ollama_model_blobs(model_or_path, blobs, err)) return false;
  if (blobs.empty()) {
    err = "No GGUF blobs found for: " + model_or_path;
    return false;
  }
  GgufFile g;
  if (!g.open(blobs[0], err)) return false;
  out_arch = g.get_string("general.architecture", "");
  out_blob_path = blobs[0];
  return true;
}

static bool is_supported_arch(const std::string& arch) {
  return arch == "qwen4exp" || arch == "llama" || arch == "qwen2" || arch == "qwen3" ||
         arch == "qwen3moe" || arch == "qwen2moe" || arch == "bert";
}

static bool has_gguf_extension(const std::filesystem::path& p) {
  std::string ext = p.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return ext == ".gguf";
}

bool is_mmproj_gguf(const GgufFile& g) {
  return g.get_string("general.type") == "mmproj" ||
         (g.get_string("general.architecture") == "clip" && g.get_bool("clip.has_vision_encoder"));
}

std::string resolve_mmproj_path(const std::string& model_or_path,
                                const std::string& primary_blob_path,
                                uint32_t expected_proj_dim) {
  namespace fs = std::filesystem;
  std::string err;
  auto compatible = [&](const fs::path& path, GgufFile& g) {
    std::error_code ec;
    return fs::is_regular_file(path, ec) && g.open(path.string(), err) && is_mmproj_gguf(g) &&
           (!expected_proj_dim || g.get_u64("clip.vision.projection_dim") == expected_proj_dim);
  };
  if (const char* path = std::getenv("MAKO_MMPROJ_PATH"); path && *path) {
    GgufFile g;
    if (compatible(path, g)) return path;
  }
  std::vector<std::string> blobs;
  if (resolve_ollama_model_blobs(model_or_path, blobs, err)) {
    for (size_t i = 1; i < blobs.size(); ++i) {
      GgufFile g;
      if (compatible(blobs[i], g)) return blobs[i];
    }
  }
  if (primary_blob_path.empty()) return {};

  // Count each shared name component once, regardless of separators or case.
  auto components = [](const std::string& name) {
    std::unordered_set<std::string> words;
    std::string word;
    for (unsigned char c : name) {
      if (std::isalnum(c) || c >= 128) word.push_back(static_cast<char>(std::tolower(c)));
      else if (!word.empty()) {
        words.insert(word);
        word.clear();
      }
    }
    if (!word.empty()) words.insert(word);
    return words;
  };
  const fs::path primary(primary_blob_path);
  const auto dir = primary.has_parent_path() ? primary.parent_path() : fs::path(".");
  const bool in_blobs_dir = (dir.filename() == "blobs");
  std::vector<std::pair<std::string, std::string>> matches;
  std::error_code ec;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    const auto& path = it->path();
    const auto fname = path.filename().string();
    if (fname.empty() || fname.starts_with('.') || path.filename() == primary.filename()) continue;
    bool candidate = has_gguf_extension(path);
    if (!candidate && in_blobs_dir && fname.starts_with("sha256-")) {
      std::error_code sec;
      const auto sz = it->file_size(sec);
      if (!sec && sz >= 256ULL && sz <= (4ULL << 30)) candidate = true;
    }
    if (!candidate) continue;
    GgufFile g;
    if (compatible(path, g)) matches.emplace_back(path.string(), g.get_string("general.name"));
  }
  if (matches.empty()) return {};
  if (matches.size() == 1) return matches.front().first;
  GgufFile model;
  std::string name = primary.stem().string();
  if (model.open(primary_blob_path, err)) name += " " + model.get_string("general.name");
  const auto words = components(name);
  std::string best;
  size_t best_score = 0;
  for (const auto& [path, label] : matches) {
    size_t score = 0;
    for (const auto& word : components(label + " " + fs::path(path).stem().string()))
      if (words.contains(word)) score += word.size();
    if (best.empty() || score > best_score || (score == best_score && path < best)) {
      best = path;
      best_score = score;
    }
  }
  return best;
}

namespace {
constexpr size_t split_suffix_length = sizeof("-00001-of-00002.gguf") - 1;
bool split_suffix(const std::string& path, unsigned& index, unsigned& count) {
  if (path.size() < split_suffix_length) return false;
  const auto tail = std::string_view(path).substr(path.size() - split_suffix_length);
  if (tail[0] != '-' || tail.substr(6, 4) != "-of-" || strcasecmp(path.data() + path.size() - 5, ".gguf"))
    return false;
  index = count = 0;
  for (int i = 0; i < 5; ++i) {
    unsigned a = tail[1 + i] - '0', b = tail[10 + i] - '0';
    if (a > 9 || b > 9) return false;
    index = index * 10 + a;
    count = count * 10 + b;
  }
  return true;
}
}  // namespace

bool resolve_gguf_split_shards(const std::string& path, std::vector<std::string>& out, std::string& err) {
  err.clear();
  out.clear();
  unsigned index, count;
  if (!split_suffix(path, index, count)) {
    out.push_back(path);
    return true;
  }
  if (!index || index > count) {
    err = "Invalid GGUF shard index: " + path;
    return false;
  }
  std::string sibling = path;
  for (unsigned i = 1; i <= count; ++i) {
    char digits[6];
    snprintf(digits, sizeof digits, "%05u", i);
    sibling.replace(path.size() - split_suffix_length + 1, 5, digits);
    struct stat st{};
    if (stat(sibling.c_str(), &st) || !S_ISREG(st.st_mode)) {
      err = "Missing GGUF shard: " + sibling;
      out.clear();
      return false;
    }
    out.push_back(sibling);
  }
  return true;
}

std::vector<LocalModelInfo> list_local_gguf_models() {
  namespace fs = std::filesystem;
  std::vector<LocalModelInfo> results;
  std::unordered_set<std::string> seen_ids;
  std::unordered_set<std::string> seen_blobs;

  auto add_candidate = [&](const std::string& id, const std::string& blob_path, const std::string& source) {
    if (id.empty() || blob_path.empty()) return;
    if (seen_ids.count(id)) return;
    unsigned index, count;
    if (split_suffix(blob_path, index, count) && index != 1) return;
    if (!can_read_external_path_bounded(blob_path)) return;

    std::error_code ec;
    fs::path canon = fs::weakly_canonical(fs::path(blob_path), ec);
    std::string blob_key = ec ? blob_path : canon.string();
    if (seen_blobs.count(blob_key)) return;

    GgufFile g;
    std::string err;
    std::vector<std::string> shards;
    if (!resolve_gguf_split_shards(blob_path, shards, err)) return;
    uint64_t total = 0;
    for (const auto& shard : shards) {
      struct stat st{};
      if (stat(shard.c_str(), &st) || !S_ISREG(st.st_mode) || uint64_t(st.st_size) > UINT64_MAX - total) return;
      total += st.st_size;
    }
    if (!g.open(blob_path, err) || is_mmproj_gguf(g)) return;

    LocalModelInfo info;
    info.id = id;
    info.arch = g.get_string("general.architecture", "");
    info.name = g.get_string("general.name", "");
    if (info.name.empty()) info.name = id;
    info.size_label = g.get_string("general.size_label", "");
    info.blob_path = blob_path;
    info.source = source;
    info.size_bytes = total;
    info.supported = is_supported_arch(info.arch);
    if (info.supported && info.arch == "qwen4exp") {
      const auto emb = uint32_t(g.get_u64(info.arch + ".embedding_length"));
      if (emb == 2048u) {
        info.mmproj_path = resolve_mmproj_path(id, blob_path, emb);
        info.vision = !info.mmproj_path.empty();
      }
    }
    info.external_volume = is_external_volume_path(blob_path);

    seen_ids.insert(id);
    seen_blobs.insert(blob_key);
    results.push_back(std::move(info));
  };

  for (const auto& p : mako_files())
    add_candidate("mako/" + p.stem().string(), p.string(), "mako");

  // 1. Scan Ollama roots: $OLLAMA_MODELS (or GUI-safe shell rc / external volumes) and ~/.ollama/models
  const std::vector<std::string> ollama_roots = discover_ollama_roots();

  const char* kRegRelPaths[] = {
      "manifests/registry.ollama.ai",
      "manifests-v2/ollama.com",
      "manifests-v2/registry.ollama.ai",
  };
  for (const auto& root : ollama_roots) {
    for (const char* rel_reg : kRegRelPaths) {
      std::error_code ec;
      fs::path reg_dir = fs::path(root) / rel_reg;
      if (!fs::is_directory(reg_dir, ec)) continue;

      fs::recursive_directory_iterator it(reg_dir, fs::directory_options::skip_permission_denied, ec);
      fs::recursive_directory_iterator end;
      for (; !ec && it != end; it.increment(ec)) {
        std::error_code fec;
        if (!it->is_regular_file(fec)) continue;
        std::string fname = it->path().filename().string();
        if (fname.empty() || fname[0] == '.') continue;

        fs::path rel = it->path().lexically_relative(reg_dir);
        if (rel.empty() || rel.begin()->string() == "..") continue;
        std::vector<std::string> parts;
        for (const auto& comp : rel) {
          parts.push_back(comp.string());
        }
        if (parts.size() < 2) continue;

        const std::string& tag = parts.back();
        size_t start_idx = (parts[0] == "library" && parts.size() >= 3) ? 1u : 0u;
        std::string repo;
        for (size_t i = start_idx; i + 1 < parts.size(); ++i) {
          if (!repo.empty()) repo.push_back('/');
          repo += parts[i];
        }
        if (repo.empty()) continue;
        std::string id = repo + ":" + tag;

        std::vector<std::string> blobs;
        if (parse_ollama_manifest_file(it->path().string(), root + "/blobs", blobs) && !blobs.empty()) {
          add_candidate(id, blobs[0], "ollama");
        }
      }
    }
  }

  // 1b. Discover models managed by local Ollama daemon on custom external volumes (GUI PATH-safe)
  {
    std::string ollama_bin = find_ollama_binary();
    std::string cmd = "'" + ollama_bin + "' list 2>/dev/null";
    if (FILE* fp = popen(cmd.c_str(), "r")) {
      char line[1024];
      bool first = true;
      while (fgets(line, sizeof(line), fp)) {
        if (first) { first = false; continue; } // skip "NAME ID SIZE MODIFIED"
        char* p = line;
        while (*p == ' ' || *p == '\t') ++p;
        char* q = p;
        while (*q && *q != ' ' && *q != '\t' && *q != '\n' && *q != '\r') ++q;
        if (q > p) {
          std::string id(p, static_cast<size_t>(q - p));
          if (!seen_ids.count(id)) {
            std::vector<std::string> blobs;
            std::string err;
            if (resolve_ollama_model_blobs(id, blobs, err) && !blobs.empty()) {
              add_candidate(id, blobs[0], "ollama");
            }
          }
        }
      }
      pclose(fp);
    }
  }

  // 2. Scan LM Studio models recursively under ~/.lmstudio/models
  if (const char* home = std::getenv("HOME"); home && *home) {
    std::error_code ec;
    fs::path lms_dir = fs::path(home) / ".lmstudio" / "models";
    if (fs::is_directory(lms_dir, ec)) {
      fs::recursive_directory_iterator it(lms_dir, fs::directory_options::skip_permission_denied, ec);
      fs::recursive_directory_iterator end;
      for (; !ec && it != end; it.increment(ec)) {
        std::error_code fec;
        if (!it->is_regular_file(fec)) continue;
        if (!has_gguf_extension(it->path())) continue;
        fs::path rel = fs::relative(it->path(), lms_dir, fec);
        if (fec) continue;
        std::string id = "lmstudio/" + rel.generic_string();
        add_candidate(id, it->path().string(), "lmstudio");
      }
    }
  }

  std::sort(results.begin(), results.end(), [](const LocalModelInfo& a, const LocalModelInfo& b) {
    if (a.supported != b.supported) return a.supported > b.supported;
    return a.id < b.id;
  });
  return results;
}

}  // namespace mdock

#ifdef MD_GGUF_MMPROJ_TEST
#include <cassert>
#include <fstream>

int main() {
  namespace fs = std::filesystem;
  using namespace mdock;
  char tmp[] = "/tmp/mako-v10-s2-gguf-XXXXXX";
  if (!mkdtemp(tmp)) return 1;
  const fs::path root(tmp), models = root / "models", blobs = root / "blobs";
  fs::create_directories(models);
  fs::create_directories(blobs);
  setenv("HOME", tmp, 1);
  setenv("MAKO_DATA_DIR", tmp, 1);
  setenv("MAKO_MODELS_DIR", models.c_str(), 1);
  setenv("OLLAMA_MODELS", tmp, 1);
  setenv("OLLAMA_HOST", "127.0.0.1:1", 1);
  unsetenv("MAKO_MMPROJ_PATH");

  // Header-only GGUF v3 with no tensors.
  auto write = [](const fs::path& path, std::string name, std::string arch, uint32_t dim) {
    std::ofstream file(path, std::ios::binary);
    auto number = [&](auto v) { file.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto str = [&](const std::string& s) { number(uint64_t(s.size())); file << s; };
    file << "GGUF";
    number(3u);
    number(uint64_t(0));
    number(uint64_t(arch == "clip" ? 4 : 3));
    str("general.name"); number(8u); str(name);
    str(arch == "mmproj" ? "general.type" : "general.architecture"); number(8u); str(arch);
    if (arch == "clip") {
      str("clip.has_vision_encoder"); number(7u); number(uint8_t(1));
    }
    str(arch == "qwen4exp" ? "qwen4exp.embedding_length" : "clip.vision.projection_dim");
    number(4u); number(dim);
    while (file.tellp() % 32) file.put(0);
    assert(file.good());
  };
  const auto model = models / "base.gguf", good = models / "z.GGUF", other = models / "a.gguf";
  const auto wrong = models / "wrong.gguf";
  write(model, "Alpha 35B", "qwen4exp", 2048);
  write(wrong, "Alpha", "clip", 4096);
  write(models / ".hidden.gguf", "Alpha", "clip", 2048);
  assert(resolve_mmproj_path(model, model, 2048).empty());
  assert(resolve_mmproj_path(model, model) == wrong);
  write(good, "ALPHA-35b", "clip", 2048);
  write(other, "Beta", "mmproj", 2048);
  setenv("MAKO_MMPROJ_PATH", wrong.c_str(), 1);
  assert(resolve_mmproj_path(model, model, 2048) == good);
  const auto local = list_local_gguf_models();
  assert(local.size() == 1 && local.front().vision && local.front().mmproj_path == good);

  const auto manifest = root / "manifests/registry.ollama.ai/library/fixture/latest";
  fs::create_directories(manifest.parent_path());
  fs::copy_file(model, blobs / "sha256-base");
  fs::copy_file(other, blobs / "sha256-projector");
  fs::copy_file(good, blobs / "sibling.gguf");
  std::ofstream(manifest) << R"({"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:base"},{"mediaType":"application/vnd.ollama.image.projector","digest":"sha256:projector"}]})";
  assert(resolve_mmproj_path("fixture", blobs / "sha256-base", 2048) == blobs / "sha256-projector");
  // Also verify sibling sha256-* projector blob fallback when a model manifest omits the projector layer.
  const auto no_proj_manifest = root / "manifests/registry.ollama.ai/library/fixture/noproj";
  std::ofstream(no_proj_manifest) << R"({"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:base"}]})";
  assert(resolve_mmproj_path("fixture:noproj", blobs / "sha256-base", 2048) == blobs / "sha256-projector" ||
         resolve_mmproj_path("fixture:noproj", blobs / "sha256-base", 2048) == blobs / "sibling.gguf");
  fs::remove(blobs / "sibling.gguf");
  assert(resolve_mmproj_path("fixture:noproj", blobs / "sha256-base", 2048) == blobs / "sha256-projector");
  setenv("MAKO_MMPROJ_PATH", good.c_str(), 1);
  assert(resolve_mmproj_path("fixture", blobs / "sha256-base", 2048) == good);
  fs::remove_all(root);
  std::puts("GGUF projector filtering, dimensions, name scoring and precedence passed");
}
#endif
