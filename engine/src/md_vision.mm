#include "md_vision.h"
#include "md_gguf.h"

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <type_traits>
#include <chrono>
#include <cmath>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <unistd.h>

namespace mdock {
namespace {
using Clock = std::chrono::steady_clock;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
constexpr size_t kMaxBytes = 32u << 20;
constexpr size_t kCacheBytes = 128u << 20;
constexpr size_t kMaxCacheEntries = 16u;

bool fail(std::string& err, const std::string& reason) {
  err = reason;
  return false;
}

bool metadata(const GgufFile& g, uint32_t expected, VisionModelInfo& m, std::string& err) {
  m.file_size_bytes = g.file_size();
  m.projector_type = g.get_string("clip.projector_type");
  if (g.get_string("general.architecture") != "clip" || !g.get_bool("clip.has_vision_encoder") ||
      m.projector_type != "qwen3vl_merger")
    return fail(err, "Expected a CLIP qwen3vl_merger vision encoder");
  const std::string prefix = "clip.vision.";
  auto number = [&](const char* name, uint32_t fallback = 0) -> uint32_t {
    auto v = g.get_u64(prefix + name, fallback);
    return v <= UINT32_MAX ? v : 0;
  };
  m.spatial_merge_size = number("spatial_merge_size");
  m.projection_dim = number("projection_dim");
  m.n_embd = number("embedding_length");
  m.n_ff = number("feed_forward_length");
  m.n_heads = number("attention.head_count");
  m.n_layers = number("block_count");
  m.patch_size = number("patch_size");
  m.image_size = number("image_size", m.image_size);
  m.ln_eps = g.get_f64(prefix + "attention.layer_norm_epsilon", m.ln_eps);
  m.use_gelu = g.get_bool("clip.use_gelu", true);
  m.temporal_patch_size = g.find_tensor("v.patch_embd.weight.1") ? 2 : 1;
  if (!m.projection_dim || (expected && m.projection_dim != expected))
    return fail(err, "Vision projection dimension mismatch");
  if (m.spatial_merge_size != 2 || !m.n_heads || !m.n_embd || m.n_embd % m.n_heads ||
      !m.n_ff || !m.n_layers || !m.patch_size || !(m.ln_eps > 0) || !std::isfinite(m.ln_eps))
    return fail(err, "Invalid vision dimensions or normalization epsilon");
  m.head_dim = m.n_embd / m.n_heads;
  // Two equal axes of pairs. Keep tensor indices and pixel budgets representable.
  constexpr uint64_t max_grid = 4u * 2116;
  if (m.head_dim % 4 || uint64_t(m.patch_size)*m.patch_size > UINT32_MAX/max_grid ||
      uint64_t(m.n_embd)*m.n_embd > UINT32_MAX/16 ||
      uint64_t(m.n_ff)*m.n_embd > UINT32_MAX ||
      uint64_t(m.projection_dim)*m.n_embd > UINT32_MAX/4)
    return fail(err, "Unsupported vision tensor dimensions");
  for (auto key : {"image_mean", "image_std", "is_deepstack_layers"}) {
    auto it = g.metadata().find(prefix + key);
    if (it == g.metadata().end()) continue;
    const auto& v = it->second;
    bool deep = it->first == prefix + "is_deepstack_layers";
    if (v.kind != GgufValue::ARRAY_SUMMARY || v.array_elem_type != (deep ? 7u : 6u) ||
        (!deep && v.array_len < 3) || v.array_data_offset > g.file_size() ||
        v.array_len > (g.file_size() - v.array_data_offset) / (deep ? 1 : 4))
      return fail(err, "Invalid vision array: " + it->first);
    auto data = g.mapped_base() + v.array_data_offset;
    if (deep) {
      m.has_deepstack = std::any_of(data, data + v.array_len, [](uint8_t b){ return b != 0; });
      if (m.has_deepstack)
        return fail(err, "DeepStack mmproj is not compatible with non-DeepStack trunk");
    } else {
      memcpy(it->first == prefix + "image_mean" ? m.image_mean : m.image_std, data, 3*sizeof(float));
    }
  }
  for (int c = 0; c < 3; ++c)
    if (!std::isfinite(m.image_mean[c]) || !std::isfinite(m.image_std[c]) || m.image_std[c] <= 0)
      return fail(err, "Invalid vision normalization values");
  m.valid = true;
  return true;
}

struct Binding {
  Buffer buffer = nil;
  NSUInteger offset = 0;
};
struct Pair { Binding weight, bias; };
struct Block { Pair ln1, qkv, out, ln2, up, down; };

struct Model {
  GgufFile file;  // Must outlive all Metal views.
  VisionModelInfo info;
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  Pipeline patchify, position, gemm, gemm_fast, norm, rope, flash, flash_d72;
  Pair patch, post, merge, project;
  Binding positions;
  std::vector<Block> blocks;
  uint32_t side = 0;
  uint64_t bytes = 0;
  mutable Buffer ws_x = nil, ws_a = nil, ws_b = nil, ws_wide = nil;

  uint64_t workspace_bytes() const {
    return uint64_t(ws_x ? ws_x.length : 0) + uint64_t(ws_a ? ws_a.length : 0) +
           uint64_t(ws_b ? ws_b.length : 0) + uint64_t(ws_wide ? ws_wide.length : 0);
  }

  bool compile(const std::string& shader, const std::string& cache, std::string& err) {
    device = MTLCreateSystemDefaultDevice();
    queue = [device newCommandQueue];
    if (!queue) return fail(err, "Metal command queue unavailable");
    NSError* error = nil;
    NSString* src = [NSString stringWithContentsOfFile:@(shader.c_str())
                                               encoding:NSUTF8StringEncoding error:&error];
    auto lib = src ? [device newLibraryWithSource:src options:nil error:&error] : nil;
    if (!lib) return fail(err, error.localizedDescription.UTF8String ?: "Vision shader load failed");
    id<MTLBinaryArchive> archive = nil;
    NSURL* url = nil;
    if (!cache.empty()) {
      url = [NSURL fileURLWithPath:@(cache.c_str())];
      auto desc = [MTLBinaryArchiveDescriptor new];
      desc.url = url;
      archive = [device newBinaryArchiveWithDescriptor:desc error:nil];
      if (!archive) {
        desc.url = nil;
        archive = [device newBinaryArchiveWithDescriptor:desc error:nil];
      }
    }
    auto build = [&](NSString* name, __strong Pipeline& pipeline) {
      auto fn = [lib newFunctionWithName:name];
      if (!fn) return fail(err, "Missing shader: " + std::string(name.UTF8String));
      auto desc = [MTLComputePipelineDescriptor new];
      desc.computeFunction = fn;
      if (archive) desc.binaryArchives = @[archive];
      pipeline = [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone
                                                    reflection:nil error:&error];
      if (!pipeline) return fail(err, error.localizedDescription.UTF8String ?: "Vision pipeline failed");
      if (archive) [archive addComputePipelineFunctionsWithDescriptor:desc error:nil];
      return true;
    };
    if (!build(@"vis_patch", patchify) || !build(@"vis_position", position) ||
        !build(@"vis_gemm", gemm) || !build(@"vis_gemm_fast", gemm_fast) ||
        !build(@"vis_norm", norm) || !build(@"vis_rope", rope) ||
        !build(@"vis_flash_attn", flash) || !build(@"vis_flash_attn_d72", flash_d72)) return false;
    if (flash.threadExecutionWidth != 32 || flash.maxTotalThreadsPerThreadgroup < 256 ||
        flash_d72.maxTotalThreadsPerThreadgroup < 128 || gemm.maxTotalThreadsPerThreadgroup < 128 ||
        gemm_fast.maxTotalThreadsPerThreadgroup < 128)
      return fail(err, "Unsupported Metal threadgroup size");
    if (archive) [archive serializeToURL:url error:nil];
    return true;
  }

  const GgufTensorInfo* tensor(const std::string& name, std::initializer_list<uint64_t> dims,
                               bool allow_half, std::string& err) const {
    auto t = file.find_tensor(name);
    if (!t || t->n_dims != dims.size() || !std::equal(dims.begin(), dims.end(), t->dims) ||
        (t->type != GgmlType::F32 && !(allow_half && t->type == GgmlType::F16)) ||
        !t->n_elements || t->n_elements > UINT32_MAX) {
      err = "Missing or incompatible vision tensor: " + name;
      return nullptr;
    }
    return t;
  }

  float value(const GgufTensorInfo& t, size_t i) const {
    auto data = file.tensor_data(t);
    if (t.type == GgmlType::F32) {
      float x;
      memcpy(&x, data + i*4, 4);
      return x;
    }
    _Float16 x;
    memcpy(&x, data + i*2, 2);
    return x;
  }

  bool bind(Binding& b, const std::string& name, std::initializer_list<uint64_t> dims,
            bool matrix, std::string& err) {
    auto t = tensor(name, dims, matrix, err);
    if (!t) return false;
    bool convert = matrix && t->type == GgmlType::F32;
    size_t len = matrix ? 2*t->n_elements : t->n_bytes;
    if (len > device.maxBufferLength) return fail(err, "Vision tensor exceeds Metal buffer limit");
    if (!convert && t->file_offset % 4 == 0) {
      size_t page = getpagesize(), delta = t->file_offset % page;
      size_t mapped = ((delta + len + page - 1) / page) * page;
      void* base = const_cast<uint8_t*>(file.tensor_data(*t) - delta);
      if (mapped <= device.maxBufferLength)
        b.buffer = [device newBufferWithBytesNoCopy:base length:mapped
                                            options:MTLResourceStorageModeShared deallocator:nil];
      if (b.buffer) b.offset = delta;
    }
    if (!b.buffer) {
      b.buffer = [device newBufferWithLength:len options:MTLResourceStorageModeShared];
      if (!b.buffer) return fail(err, "Vision weight allocation failed: " + name);
      if (convert) {
        auto dst = static_cast<_Float16*>(b.buffer.contents);
        for (size_t i = 0; i < t->n_elements; ++i) dst[i] = value(*t, i);
      } else memcpy(b.buffer.contents, file.tensor_data(*t), len);
    }
    bytes += len;
    return true;
  }

  bool weights(std::string& err) {
    uint32_t p = info.patch_size, d = info.n_embd, f = info.n_ff;
    auto w = tensor("v.patch_embd.weight", {p,p,3,d}, true, err);
    if (!w) return false;
    const GgufTensorInfo* second = nullptr;
    if (info.temporal_patch_size == 2) {
      second = tensor("v.patch_embd.weight.1", {p,p,3,d}, true, err);
      if (!second) return false;
    }
    size_t len = w->n_elements*2;
    if (len > device.maxBufferLength) return fail(err, "Patch tensor too large");
    patch.weight.buffer = [device newBufferWithLength:len options:MTLResourceStorageModeShared];
    if (!patch.weight.buffer) return fail(err, "Patch weight allocation failed");
    auto dst = static_cast<_Float16*>(patch.weight.buffer.contents);
    for (size_t i = 0; i < w->n_elements; ++i)
      dst[i] = value(*w, i) + (second ? value(*second, i) : 0.0f);
    bytes += len;
    auto pos = file.find_tensor("v.position_embd.weight");
    if (!pos || !pos->dims[1] || pos->dims[1] > UINT32_MAX)
      return fail(err, "Missing or invalid position grid");
    side = std::sqrt(double(pos->dims[1]));
    if (uint64_t(side)*side != pos->dims[1]) return fail(err, "Non-square position grid");
    if (!bind(patch.bias, "v.patch_embd.bias", {d}, false, err) ||
        !bind(positions, pos->name, {d,pos->dims[1]}, false, err)) return false;
    auto pair = [&](Pair& pair, const std::string& name, uint32_t in, uint32_t out = 0) {
      bool ok = out ? bind(pair.weight, name+".weight", {in,out}, true, err)
                    : bind(pair.weight, name+".weight", {in}, false, err);
      return ok && bind(pair.bias, name+".bias", {out ? out : in}, false, err);
    };
    for (uint32_t i = 0; i < info.n_layers; ++i) {
      auto& b = blocks.emplace_back();
      auto prefix = "v.blk." + std::to_string(i) + ".";
      if (!pair(b.ln1, prefix+"ln1", d) || !pair(b.qkv, prefix+"attn_qkv", d, 3*d) ||
          !pair(b.out, prefix+"attn_out", d, d) || !pair(b.ln2, prefix+"ln2", d) ||
          !pair(b.up, prefix+"ffn_up", d, f) || !pair(b.down, prefix+"ffn_down", f, d)) return false;
    }
    return pair(post, "v.post_ln", d) && pair(merge, "mm.0", 4*d, 4*d) &&
           pair(project, "mm.2", 4*d, info.projection_dim);
  }

  bool forward(const float* rgb, uint32_t width, uint32_t height, uint64_t hash,
               VisionEmbedding& out, std::string& err) const;
};

bool Model::forward(const float* rgb, uint32_t width, uint32_t height, uint64_t hash,
                    VisionEmbedding& out, std::string& err) const {
  uint32_t p = info.patch_size, d = info.n_embd, f = info.n_ff, proj = info.projection_dim;
  if (!rgb || !width || !height || width%(2*p) || height%(2*p))
    return fail(err, "Expected aligned nonempty RGB input");
  uint32_t pw = width/p, ph = height/p, k = 3*p*p;
  uint64_t rows = uint64_t(pw)*ph;
  if (rows > UINT32_MAX / std::max({k, 3*d, f}) || rows/4 > UINT32_MAX/proj)
    return fail(err, "Vision grid exceeds Metal indexing range");
  uint32_t n = rows;
  struct Grid {
    uint32_t pw, ph, patch, side, channels, heads, dim;
    float eps;
  } grid{pw,ph,p,side,d,info.n_heads,info.head_dim,info.ln_eps};
  auto ensure_ws = [&](__strong Buffer& buf, size_t count) -> bool {
    if (count > device.maxBufferLength / 4) return false;
    const size_t need = count * 4;
    if (!buf || buf.length < need) {
      buf = [device newBufferWithLength:need options:MTLResourceStorageModeShared];
    }
    return buf != nil;
  };
  // Reuse persistent workspace buffers across calls (serialized by VisionProjector::Impl::mutex).
  if (!ensure_ws(ws_x, rows * d) ||
      !ensure_ws(ws_a, std::max({rows * k, rows * d, rows / 4 * proj})) ||
      !ensure_ws(ws_b, rows * std::max(k, d)) ||
      !ensure_ws(ws_wide, rows * std::max(3 * d, f)))
    return fail(err, "Vision workspace allocation failed");
  Buffer x = ws_x, a = ws_a, b = ws_b, wide = ws_wide;
  memcpy(a.contents, rgb, rows*k*4);
  auto cmd = [queue commandBuffer];
  auto enc = [cmd computeCommandEncoder];
  if (!enc) return fail(err, "Vision command encoder unavailable");
  auto setup = [&](Pipeline pipeline, std::initializer_list<Binding> buffers) {
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&grid length:sizeof(grid) atIndex:0];
    NSUInteger i = 1;
    for (const auto& v : buffers) [enc setBuffer:v.buffer offset:v.offset atIndex:i++];
  };
  auto dispatch = [&](uint32_t cols) {
    [enc dispatchThreads:MTLSizeMake(cols,n,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
  };
  auto linear = [&](Buffer src, const Pair& pair, Buffer dst, uint32_t m, uint32_t in,
                    uint32_t cols, bool residual = false, uint32_t activation = 0) {
    uint32_t args[] = {m,cols,in,1,residual,activation};
    Pipeline pso = (m >= 64u && (in % 4u == 0u)) ? gemm_fast : gemm;
    setup(pso, {{src}, pair.weight, pair.bias, {dst}});
    [enc setBytes:args length:sizeof(args) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1+(cols-1)/32,1+(m-1)/32,1)
        threadsPerThreadgroup:MTLSizeMake(128,1,1)];
  };
  auto normalize = [&](const Pair& pair) {
    setup(norm, {{x}, pair.weight, pair.bias, {a}});
    [enc dispatchThreadgroups:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
  };

  setup(patchify, {{a},{b}});
  dispatch(k);
  linear(b, patch, x, n, k, d);
  setup(position, {{x},positions});
  dispatch(d);
  for (const auto& block : blocks) {
    normalize(block.ln1);
    linear(a, block.qkv, wide, n, d, 3*d);
    setup(rope, {{wide}});
    dispatch(d/2);
    if (grid.dim == 72u) {
      setup(flash_d72, {{wide},{b}});
      [enc dispatchThreadgroups:MTLSizeMake((n+31)/32,grid.heads,1)
          threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    } else {
      setup(flash, {{wide},{b}});
      [enc setThreadgroupMemoryLength:2*32*std::min(128u,grid.dim)*sizeof(float) atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake((n+7)/8,grid.heads,(grid.dim+127)/128)
          threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    }
    linear(b, block.out, x, n, d, d, true);
    normalize(block.ln2);
    linear(a, block.up, wide, n, d, f, false, info.use_gelu ? 1 : 2);
    linear(wide, block.down, x, n, f, d, true);
  }
  normalize(post);
  linear(a, merge, b, n/4, 4*d, 4*d, false, 1);
  linear(b, project, a, n/4, 4*d, proj);
  [enc endEncoding];
  [cmd commit];
  [cmd waitUntilCompleted];
  if (cmd.status != MTLCommandBufferStatusCompleted)
    return fail(err, cmd.error.localizedDescription.UTF8String ?: "Vision GPU execution failed");
  out.image_width = width;
  out.image_height = height;
  out.nx = pw/2;
  out.ny = ph/2;
  out.image_hash = hash;
  out.vit_gpu_ms = (cmd.GPUEndTime - cmd.GPUStartTime)*1000;
  auto result = static_cast<const float*>(a.contents);
  out.embeddings.assign(result, result + rows/4*proj);
  return true;
}

template<class T> auto owned(T ref) {
  auto release = [](T p) { CFRelease(p); };
  return std::unique_ptr<std::remove_pointer_t<T>, decltype(release)>(ref, release);
}

bool decode(const uint8_t* bytes, size_t len, const VisionModelInfo& info,
            const VisionEncodeOptions& opts, uint32_t& width, uint32_t& height,
            std::vector<float>& chw, std::string& err) {
  auto data = owned(CFDataCreateWithBytesNoCopy(nullptr, bytes, len, kCFAllocatorNull));
  if (!data) return fail(err, "Image data unavailable");
  auto src = owned(CGImageSourceCreateWithData(data.get(), nullptr));
  if (!src || !CGImageSourceGetCount(src.get())) return fail(err, "Invalid image data");
  NSDictionary* no_cache = @{
    (__bridge NSString*)kCGImageSourceShouldCache: @NO,
    (__bridge NSString*)kCGImageSourceShouldCacheImmediately: @NO,
  };
  NSDictionary* props = CFBridgingRelease(
      CGImageSourceCopyPropertiesAtIndex(src.get(), 0, (__bridge CFDictionaryRef)no_cache));
  NSUInteger w = [props[(__bridge NSString*)kCGImagePropertyPixelWidth] unsignedIntegerValue];
  NSUInteger h = [props[(__bridge NSString*)kCGImagePropertyPixelHeight] unsignedIntegerValue];
  NSUInteger orientation = [props[(__bridge NSString*)kCGImagePropertyOrientation] unsignedIntegerValue];
  if (!w || !h || w > 16384 || h > 16384) return fail(err, "Invalid image size");
  if (!orientation || orientation > 8) orientation = 1;
  if (orientation >= 5) std::swap(w,h);
  uint32_t align = info.patch_size*2;
  uint32_t lo = std::clamp(opts.min_image_tokens, 8u, 2116u);
  uint32_t hi = std::clamp(opts.max_image_tokens, lo, 2116u);
  VisionProjector::compute_smart_resize(w,h,align,lo*align*align,hi*align*align,width,height);
  size_t pixels = size_t(width)*height;
  if (!pixels || pixels > UINT32_MAX/12) return fail(err, "Resized image too large");
  auto image = owned(CGImageSourceCreateImageAtIndex(src.get(), 0, (__bridge CFDictionaryRef)no_cache));
  auto color = owned(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
  if (!image || !color) return fail(err, "Image decode failed");
  std::vector<uint8_t> rgba(pixels*4);
  auto ctx = owned(CGBitmapContextCreate(rgba.data(), width, height, 8, width*4, color.get(),
                   uint32_t(kCGImageAlphaPremultipliedLast) | uint32_t(kCGBitmapByteOrder32Big)));
  if (!ctx) return fail(err, "Image bitmap allocation failed");
  CGContextSetRGBFillColor(ctx.get(),1,1,1,1);
  CGContextFillRect(ctx.get(),CGRectMake(0,0,width,height));
  // Source -> destination in the CoreGraphics unit square (origin bottom left).
  static constexpr CGAffineTransform transforms[] = {
    {1,0,0,1,0,0}, {-1,0,0,1,1,0}, {-1,0,0,-1,1,1}, {1,0,0,-1,0,1},
    {0,-1,-1,0,1,1}, {0,-1,1,0,0,1}, {0,1,1,0,0,0}, {0,1,-1,0,1,0}
  };
  CGContextScaleCTM(ctx.get(),width,height);
  CGContextConcatCTM(ctx.get(),transforms[orientation-1]);
  CGContextSetInterpolationQuality(ctx.get(),kCGInterpolationHigh);
  CGContextDrawImage(ctx.get(),CGRectMake(0,0,1,1),image.get());
  chw.resize(pixels*3);
  for (size_t c = 0; c < 3; ++c)
    for (size_t i = 0; i < pixels; ++i)
      chw[c*pixels+i] = (rgba[i*4+c]/255.0f - info.image_mean[c])/info.image_std[c];
  return true;
}
}  // namespace

void VisionProjector::compute_smart_resize(uint32_t w, uint32_t h, uint32_t a,
                                            uint32_t lo, uint32_t hi, uint32_t& x, uint32_t& y) {
  if (!w || !h || !a || !hi) { x = y = 0; return; }
  auto aligned = [a](double units) {
    return uint32_t(std::clamp(units, 1.0, double(UINT32_MAX/a)))*a;
  };
  x = aligned(std::nearbyint(double(w)/a));
  y = aligned(std::nearbyint(double(h)/a));
  if (uint64_t(x)*y > hi) {
    double beta = std::sqrt(double(w)*h/hi);
    x = aligned(std::floor(w/beta/a));
    y = aligned(std::floor(h/beta/a));
    if (uint64_t(x)*y > hi) {
      if (x >= y) x = aligned(hi/y/a);
      else y = aligned(hi/x/a);
    }
  } else if (uint64_t(x)*y < lo) {
    double beta = std::sqrt(double(lo)/(double(w)*h));
    x = aligned(std::ceil(w*beta/a));
    y = aligned(std::ceil(h*beta/a));
  }
}

bool VisionProjector::decode_image_data_url(std::string_view s, std::vector<uint8_t>& out,
                                             std::string& err, bool raw) {
  out.clear();
  err.clear();
  auto equal = [](std::string_view a, std::string_view lower) {
    return a.size() == lower.size() && std::equal(a.begin(), a.end(), lower.begin(),
      [](char c, char l) { return (c >= 'A' && c <= 'Z' ? c+32 : c) == l; });
  };
  if (equal(s.substr(0,11), "data:image/")) {
    size_t comma = s.find(',');
    if (comma == s.npos || comma < 19 || !equal(s.substr(comma-7,7), ";base64"))
      return fail(err, "Expected base64 image data URL");
    auto mime = s.substr(11,comma-18);
    auto subtype = mime.substr(0,mime.find(';'));
    if (subtype.empty() || subtype.find_first_not_of(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$&^_.+-") != s.npos)
      return fail(err, "Invalid image MIME subtype");
    while (mime.size() > subtype.size()) {
      mime.remove_prefix(subtype.size()+1);
      subtype = mime.substr(0,mime.find(';'));
      auto eq = subtype.find('=');
      if (!eq || eq == s.npos || eq+1 == subtype.size() ||
          std::any_of(subtype.begin(),subtype.end(),[](unsigned char c){return c<33 || c>126;}))
        return fail(err, "Invalid image MIME parameter");
    }
    s.remove_prefix(comma+1);
  } else if (!raw) return fail(err, "Only base64 image data URLs are supported");
  std::vector<uint8_t> decoded;
  decoded.reserve(std::min(kMaxBytes, s.size()/4*3));
  unsigned acc = 0, bits = 0, pad = 0;
  for (unsigned char c : s) {
    if (c == ' ' || (c >= 9 && c <= 13)) continue;
    if (c == '=' && pad < 2) { ++pad; continue; }
    if (pad) return fail(err, "Invalid base64 padding");
    unsigned v;
    if (c >= 'A' && c <= 'Z') v = c-'A';
    else if (c >= 'a' && c <= 'z') v = c-'a'+26;
    else if (c >= '0' && c <= '9') v = c-'0'+52;
    else if (c == '+') v = 62;
    else if (c == '/') v = 63;
    else return fail(err, "Invalid base64 character");
    acc = (acc<<6) | v;
    bits += 6;
    if (bits >= 8) {
      if (decoded.size() == kMaxBytes) return fail(err, "Image exceeds 32 MiB");
      bits -= 8;
      decoded.push_back(uint8_t(acc >> bits));
    }
  }
  if (decoded.empty() || bits != pad*2 || (acc & ((1u<<bits)-1)))
    return fail(err, "Empty or malformed base64 image");
  out.swap(decoded);
  return true;
}

struct VisionProjector::Impl {
  struct CacheEntry {
    std::array<uint8_t, CC_SHA256_DIGEST_LENGTH> digest{};
    VisionEmbedding emb;
  };
  std::mutex mutex;
  std::unique_ptr<Model> model;
  std::list<CacheEntry> cache;
  size_t cached_bytes = 0;
  void clear() { cache.clear(); cached_bytes = 0; }
};

VisionProjector::VisionProjector() : impl_(new Impl) {}
VisionProjector::~VisionProjector() { delete impl_; }

bool VisionProjector::probe_metadata(const std::string& path, uint32_t expected,
                                     VisionModelInfo& info, std::string& err) {
  GgufFile g;
  info = {};
  err.clear();
  return g.open(path,err) && metadata(g,expected,info,err);
}

bool VisionProjector::load(const std::string& path, const std::string& shader,
                           const std::string& cache, uint32_t expected, std::string& err) {
  std::lock_guard lock(impl_->mutex);
  @autoreleasepool {
    impl_->clear();
    impl_->model.reset();
    err.clear();
    auto m = std::make_unique<Model>();
    if (!m->file.open(path,err) || !metadata(m->file,expected,m->info,err) ||
        !m->compile(shader,cache,err) || !m->weights(err)) return false;
    impl_->model = std::move(m);
    return true;
  }
}

void VisionProjector::unload() {
  std::lock_guard lock(impl_->mutex);
  impl_->clear();
  impl_->model.reset();
}
void VisionProjector::clear_feature_cache() {
  std::lock_guard lock(impl_->mutex);
  impl_->clear();
}
bool VisionProjector::is_loaded() const {
  std::lock_guard lock(impl_->mutex);
  return bool(impl_->model);
}
uint64_t VisionProjector::gpu_bytes() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->model ? (impl_->model->bytes + impl_->model->workspace_bytes()) : 0;
}
const VisionModelInfo& VisionProjector::info() const {
  static const VisionModelInfo empty;
  std::lock_guard lock(impl_->mutex);
  return impl_->model ? impl_->model->info : empty;
}

bool VisionProjector::encode_rgb_f32(const float* rgb, uint32_t w, uint32_t h, uint64_t hash,
                                     VisionEmbedding& out, std::string& err) {
  std::lock_guard lock(impl_->mutex);
  @autoreleasepool {
    out = {};
    err.clear();
    if (!impl_->model) return fail(err, "Vision projector is not loaded");
    return impl_->model->forward(rgb,w,h,hash,out,err);
  }
}

bool VisionProjector::encode_image_bytes(const uint8_t* bytes, size_t len,
                                         const VisionEncodeOptions& opts,
                                         VisionEmbedding& out, std::string& err) {
  std::lock_guard lock(impl_->mutex);
  @autoreleasepool {
    err.clear();
    out = {};
    if (!impl_->model) return fail(err, "Vision projector is not loaded");
    if (!bytes || !len || len > kMaxBytes) return fail(err, "Invalid image byte count");
    auto start = Clock::now();
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    CC_SHA256_Update(&ctx, bytes, CC_LONG(len));
    CC_SHA256_Update(&ctx, &len, sizeof(len));
    CC_SHA256_Update(&ctx, &opts.min_image_tokens, sizeof(opts.min_image_tokens));
    CC_SHA256_Update(&ctx, &opts.max_image_tokens, sizeof(opts.max_image_tokens));
    std::array<uint8_t, CC_SHA256_DIGEST_LENGTH> digest{};
    CC_SHA256_Final(digest.data(), &ctx);
    uint64_t hash;
    memcpy(&hash, digest.data(), sizeof(hash));
    if (!hash) hash = 1;
    auto& cache = impl_->cache;
    if (opts.use_cache) {
      for (auto it = cache.begin(); it != cache.end(); ++it) {
        if (it->digest != digest) continue;
        cache.splice(cache.begin(), cache, it);
        out = cache.front().emb;
        out.cache_hit = true;
        out.decode_resize_ms = out.vit_gpu_ms = 0;
        return true;
      }
    }
    uint32_t w,h;
    std::vector<float> rgb;
    if (!decode(bytes,len,impl_->model->info,opts,w,h,rgb,err)) return false;
    auto elapsed = std::chrono::duration<double,std::milli>(Clock::now()-start);
    if (!impl_->model->forward(rgb.data(),w,h,hash,out,err)) return false;
    out.decode_resize_ms = elapsed.count();
    size_t size = out.embeddings.size()*sizeof(float);
    if (opts.use_cache && size <= kCacheBytes) {
      while (cache.size() >= kMaxCacheEntries || impl_->cached_bytes + size > kCacheBytes) {
        impl_->cached_bytes -= cache.back().emb.embeddings.size()*sizeof(float);
        cache.pop_back();
      }
      cache.push_front({digest, out});
      impl_->cached_bytes += size;
    }
    return true;
  }
}
}  // namespace mdock
