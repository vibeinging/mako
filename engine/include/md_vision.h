#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mdock {

struct VisionModelInfo {
  bool valid = false;
  std::string projector_type;
  uint32_t patch_size = 16;
  uint32_t image_size = 768;
  uint32_t n_embd = 1152;
  uint32_t n_ff = 4304;
  uint32_t n_heads = 16;
  uint32_t head_dim = 72;
  uint32_t n_layers = 27;
  uint32_t projection_dim = 2048;
  uint32_t spatial_merge_size = 2;
  uint32_t temporal_patch_size = 2;
  float ln_eps = 1e-6f;
  float image_mean[3] = {0.5f, 0.5f, 0.5f};
  float image_std[3] = {0.5f, 0.5f, 0.5f};
  bool use_gelu = true;
  bool has_deepstack = false;
  uint64_t file_size_bytes = 0;
};

struct VisionEncodeOptions {
  uint32_t min_image_tokens = 8;
  uint32_t max_image_tokens = 1280;  // merged tokens (range 8..2116)
  bool use_cache = true;
};

struct VisionEmbedding {
  uint32_t image_width = 0;       // resized pixel width (multiple of patch_size * spatial_merge_size)
  uint32_t image_height = 0;      // resized pixel height (multiple of patch_size * spatial_merge_size)
  uint32_t nx = 0;                // merged grid width
  uint32_t ny = 0;                // merged grid height
  uint64_t image_hash = 0;        // non-zero 64-bit SHA-256 tag of (raw bytes, min_tokens, max_tokens)
  bool cache_hit = false;
  double decode_resize_ms = 0.0;
  double vit_gpu_ms = 0.0;
  std::vector<float> embeddings;  // [nx * ny * projection_dim] row-major (ty, tx)

  uint32_t num_tokens() const { return nx * ny; }
};

class VisionProjector {
 public:
  VisionProjector();
  ~VisionProjector();
  VisionProjector(const VisionProjector&) = delete;
  VisionProjector& operator=(const VisionProjector&) = delete;

  // Fast header-only validation (<2ms) without allocating GPU buffers.
  static bool probe_metadata(const std::string& mmproj_path,
                             uint32_t expected_proj_dim,
                             VisionModelInfo& out_info,
                             std::string& err);

  // Strict data:image/<subtype>;base64,<payload> decoder (or raw base64 when allow_raw_base64=true).
  // Rejects http://, https://, file://, non-image MIME, malformed base64, and payloads > 32 MiB.
  static bool decode_image_data_url(std::string_view url_or_b64,
                                    std::vector<uint8_t>& out_bytes,
                                    std::string& err,
                                    bool allow_raw_base64 = false);

  // Qwen3-VL smart_resize preserving aspect ratio aligned to align_size (patch_size * spatial_merge_size).
  static void compute_smart_resize(uint32_t orig_w,
                                   uint32_t orig_h,
                                   uint32_t align_size,
                                   uint32_t min_pixels,
                                   uint32_t max_pixels,
                                   uint32_t& out_w,
                                   uint32_t& out_h);

  // Loads and binds mmproj GGUF tensors to Metal (zero-copy mmap where alignment permits).
  bool load(const std::string& mmproj_path,
            const std::string& shader_path,
            const std::string& cache_path,
            uint32_t expected_proj_dim,
            std::string& err);

  void unload();
  bool is_loaded() const;
  uint64_t gpu_bytes() const;
  const VisionModelInfo& info() const;
  void clear_feature_cache();

  // Decodes PNG/JPEG/WebP/HEIC/TIFF/BMP/GIF via macOS ImageIO/CoreGraphics (EXIF-oriented,
  // alpha composited over white), resizes, runs Metal ViT + qwen3vl_merger, and caches by SHA-256.
  bool encode_image_bytes(const uint8_t* bytes,
                          size_t len,
                          const VisionEncodeOptions& opts,
                          VisionEmbedding& out,
                          std::string& err);

  // Deterministic entry point for unit tests taking pre-normalized planar CHW FP32 pixels
  // [3, height, width] where width and height are multiples of (patch_size * spatial_merge_size).
  bool encode_rgb_f32(const float* chw_rgb_norm,
                      uint32_t width,
                      uint32_t height,
                      uint64_t image_hash,
                      VisionEmbedding& out,
                      std::string& err);

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace mdock
