#include "md_vision.h"
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fcntl.h>
#include <unistd.h>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <thread>

namespace {
using namespace mdock;
using Vec = std::vector<float>;
using Bytes = std::vector<uint8_t>;
constexpr int D = 144, H = 72, F = 191, P = 16, O = 37, S = 5;
std::string path = "/tmp/mako-v10-s1-synth.gguf";
std::string archive;

// Never truncate a fixture still mapped by another test process.
struct TemporaryModel {
  TemporaryModel() {
    int fd = open(path.c_str(),O_CREAT|O_EXCL|O_WRONLY,0600);
    if (fd < 0) {
      char unique[] = "/tmp/mako-v10-s1-synth-XXXXXX.gguf";
      fd = mkstemps(unique,5);
      if (fd < 0) throw std::runtime_error("Cannot create temporary vision model");
      path = unique;
    }
    close(fd);
    archive = path + ".binarchive";
  }
  ~TemporaryModel() {
    std::remove(archive.c_str());
    std::remove(path.c_str());
  }
};
std::string err;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::to_string(__LINE__) + ": " #expr " " + err); } while (0)

struct Writer {
  Bytes buf;
  template<class T> void put(T x) {
    auto ptr = reinterpret_cast<const uint8_t*>(&x);
    buf.insert(buf.end(),ptr,ptr+sizeof(x));
  }
  void str(const std::string& s) {
    put(uint64_t(s.size()));
    buf.insert(buf.end(),s.begin(),s.end());
  }
  void pad() { while (buf.size()%32) buf.push_back(0); }
};

struct Fixture {
  std::map<std::string, Vec> weights;
  bool tanh_gelu;
  Vec patch;
  explicit Fixture(bool gelu, bool temporal, bool deep = false, float ffn_bias_base = 0.0f) : tanh_gelu(gelu) {
    Writer kv, tensors, data;
    uint64_t count = 0;
    auto key = [&](std::string name, uint32_t type) {
      ++count;
      kv.str(name);
      kv.put(type);
    };
    key("general.architecture",8); kv.str("clip");
    key("clip.projector_type",8); kv.str("qwen3vl_merger");
    key("clip.has_vision_encoder",7); kv.put(uint8_t(1));
    key("clip.use_gelu",7); kv.put(uint8_t(gelu));
    auto number = [&](std::string name, uint32_t v) { key("clip.vision."+name,4); kv.put(v); };
    number("embedding_length",D);
    number("attention.head_count",D/H);
    number("block_count",2);
    number("spatial_merge_size",2);
    number("patch_size",P);
    number("image_size",P*S);
    number("feed_forward_length",F);
    number("projection_dim",O);
    key("clip.vision.attention.layer_norm_epsilon",6); kv.put(1e-5f);
    key("clip.vision.image_mean",9); kv.put(6u); kv.put(uint64_t(3));
    kv.put(.25f); kv.put(.5f); kv.put(.75f);
    key("clip.vision.image_std",9); kv.put(6u); kv.put(uint64_t(3));
    kv.put(.5f); kv.put(.25f); kv.put(.5f);
    key("clip.vision.is_deepstack_layers",9); kv.put(7u); kv.put(uint64_t(2));
    kv.put(uint8_t(0)); kv.put(uint8_t(deep));

    std::mt19937 rng(389);
    std::uniform_real_distribution<float> random(-1,1);
    auto tensor = [&](std::string name, std::initializer_list<int> dims, float scale,
                      bool half = false, float base = 0) {
      data.pad();
      tensors.str(name);
      tensors.put(uint32_t(dims.size()));
      size_t n = 1;
      for (int size : dims) { tensors.put(uint64_t(size)); n *= size; }
      tensors.put(uint32_t(half));
      tensors.put(uint64_t(data.buf.size()));
      auto& values = weights[name];
      values.resize(n);
      for (float& v : values) {
        v = base + scale*random(rng);
        if (half) { v = _Float16(v); data.put(_Float16(v)); }
        else data.put(v);
        if (dims.size() == 2 && name != "v.position_embd.weight") v = _Float16(v);
      }
    };
    tensor("v.patch_embd.weight",{P,P,3,D},.04f,true);
    patch = weights.at("v.patch_embd.weight");
    if (temporal) {
      tensor("v.patch_embd.weight.1",{P,P,3,D},.025f);
      auto& second = weights.at("v.patch_embd.weight.1");
      for (size_t i=0; i<patch.size(); ++i) patch[i] = _Float16(patch[i]+second[i]);
    }
    tensor("v.patch_embd.bias",{D},.1f);
    tensor("v.position_embd.weight",{D,S*S},.35f);
    auto norm = [&](std::string name) {
      tensor(name+".weight",{D},.15f,false,1);
      tensor(name+".bias",{D},.1f);
    };
    auto linear = [&](std::string name, int in, int out, bool half, float bias_base = 0.0f) {
      tensor(name+".weight",{in,out},1.3f/std::sqrt(float(in)),half);
      tensor(name+".bias",{out},.08f,false,bias_base);
    };
    for (int i=0; i<2; ++i) {
      auto s = "v.blk."+std::to_string(i)+".";
      norm(s+"ln1");
      linear(s+"attn_qkv",D,3*D,true);
      linear(s+"attn_out",D,D,false);
      norm(s+"ln2");
      linear(s+"ffn_up",D,F,true, (i==0) ? ffn_bias_base : -ffn_bias_base);
      linear(s+"ffn_down",F,D,false);
    }
    norm("v.post_ln");
    linear("mm.0",4*D,4*D,true, ffn_bias_base);
    linear("mm.2",4*D,O,false);
    Writer header;
    header.put(0x46554747u); header.put(3u);
    header.put(uint64_t(weights.size())); header.put(count);
    for (auto writer : {&kv,&tensors})
      header.buf.insert(header.buf.end(),writer->buf.begin(),writer->buf.end());
    header.pad();
    std::ofstream file(path,std::ios::binary);
    for (auto writer : {&header,&data})
      file.write(reinterpret_cast<const char*>(writer->buf.data()),writer->buf.size());
    file.close();
    CHECK(file.good());
  }

  Vec linear(const Vec& input, const std::string& name, int act = 0) const {
    auto& bias = weights.at(name+".bias");
    auto& w = name == "v.patch_embd" ? patch : weights.at(name+".weight");
    size_t k = w.size()/bias.size();
    Vec out(input.size()/k*bias.size());
    for (size_t i=0; i<out.size(); ++i) {
      size_t col = i%bias.size();
      double v = bias[col];
      for (size_t j=0; j<k; ++j) v += double(input[i/bias.size()*k+j])*w[col*k+j];
      if (act == 1) v *= .5*(1+std::tanh(std::sqrt(2/M_PI)*(v+.044715*v*v*v)));
      if (act == 2) v /= 1+std::exp(-1.702*v);
      out[i] = v;
    }
    return out;
  }

  Vec norm(Vec x, const std::string& name) const {
    auto& w = weights.at(name+".weight");
    auto& b = weights.at(name+".bias");
    for (size_t i=0; i<x.size(); i+=D) {
      double mean=0, var=0;
      for (int j=0; j<D; ++j) mean += x[i+j]/double(D);
      for (int j=0; j<D; ++j) var += std::pow(x[i+j]-mean,2)/D;
      for (int j=0; j<D; ++j) x[i+j] = (x[i+j]-mean)/std::sqrt(var+1e-5)*w[j]+b[j];
    }
    return x;
  }

  Vec reference(const Vec& pixels, int width, int height) const {
    int pw=width/P, ph=height/P, n=pw*ph;
    Vec patches;
    std::vector<std::pair<int,int>> xy;
    for (int y=0; y<ph; y+=2) for (int x=0; x<pw; x+=2)
      for (int dy : {0,1}) for (int dx : {0,1}) {
        xy.emplace_back(x+dx,y+dy);
        for (int c=0; c<3; ++c) for (int v=0; v<P; ++v) for (int u=0; u<P; ++u)
          patches.push_back(pixels[(c*height+(y+dy)*P+v)*width+(x+dx)*P+u]);
      }
    Vec state = linear(patches,"v.patch_embd");
    auto& pos = weights.at("v.position_embd.weight");
    for (int r=0; r<n; ++r) {
      double u=xy[r].first*double(S-1)/(pw-1), v=xy[r].second*double(S-1)/(ph-1);
      for (int y=0; y<S; ++y) for (int x=0; x<S; ++x) {
        double weight=std::max(0.,1-std::abs(x-u))*std::max(0.,1-std::abs(y-v));
        for (int j=0; j<D; ++j) state[r*D+j]+=weight*pos[(y*S+x)*D+j];
      }
    }
    auto residual = [&](const Vec& delta) {
      for (size_t i=0; i<state.size(); ++i) state[i]+=delta[i];
    };
    for (int layer=0; layer<2; ++layer) {
      auto s="v.blk."+std::to_string(layer)+".";
      Vec qkv=linear(norm(state,s+"ln1"),s+"attn_qkv");
      Vec attention(n*D);
      for (int head=0; head<D; head+=H) {
        for (int r=0; r<n; ++r) for (int offset : {0,D}) {
          float* a=qkv.data()+r*3*D+head+offset;
          for (int j=0; j<36; ++j) {
            double t=(j<18 ? xy[r].second : xy[r].first)*std::pow(10000.,-(j%18)/18.);
            double x=a[j], y=a[j+36];
            a[j]=x*std::cos(t)-y*std::sin(t);
            a[j+36]=x*std::sin(t)+y*std::cos(t);
          }
        }
        for (int r=0; r<n; ++r) {
          std::vector<double> scores(n);
          for (int j=0; j<n; ++j) {
            for (int k=0; k<H; ++k)
              scores[j]+=double(qkv[r*3*D+head+k])*qkv[j*3*D+D+head+k];
            scores[j]/=std::sqrt(double(H));
          }
          double peak=*std::max_element(scores.begin(),scores.end()), total=0;
          for (auto& v : scores) total+=(v=std::exp(v-peak));
          for (int k=0; k<H; ++k) {
            double sum=0;
            for (int j=0; j<n; ++j) sum+=scores[j]*qkv[j*3*D+2*D+head+k];
            attention[r*D+head+k]=sum/total;
          }
        }
      }
      residual(linear(attention,s+"attn_out"));
      residual(linear(linear(norm(state,s+"ln2"),s+"ffn_up",tanh_gelu ? 1 : 2),s+"ffn_down"));
    }
    return linear(linear(norm(state,"v.post_ln"),"mm.0",1),"mm.2");
  }
};

void compare(const Vec& gpu, const Vec& cpu) {
  CHECK(gpu.size()==cpu.size() && !gpu.empty());
  double dot=0, a=0, b=0, maxerr=0;
  for (size_t i=0; i<cpu.size(); ++i) {
    double x=gpu[i], y=cpu[i];
    CHECK(std::isfinite(x) && std::isfinite(y));
    dot+=x*y; a+=x*x; b+=y*y;
    maxerr=std::max(maxerr,std::abs(x-y));
  }
  double cosine=dot/std::sqrt(a*b);
  std::printf("values=%zu max_abs=%.8g cosine=%.12f\n",cpu.size(),maxerr,cosine);
  CHECK(maxerr<1.5e-3 && cosine>0.99999);
}

constexpr int W=128, L=64;
Bytes make_image(int orientation, Vec& expected) {
  Bytes pixels;
  expected.resize(W*L*3);
  for (int y=0; y<L; ++y) for (int x=0; x<W; ++x) {
    bool transparent = x<40 && y<35;
    uint8_t rgb[] = {uint8_t(x*2),uint8_t(y*4),uint8_t(x+y)};
    for (auto v : rgb) pixels.push_back(transparent ? 0 : v);
    pixels.push_back(transparent ? 0 : 255);
    int u=x,v=y;
    if (orientation==2 || orientation==3 || orientation==7 || orientation==8) u=W-1-x;
    if (orientation==3 || orientation==4 || orientation==6 || orientation==7) v=L-1-y;
    int index=orientation>=5 ? u*L+v : v*W+u;
    for (int c=0; c<3; ++c)
      expected[c*W*L+index]=((transparent ? 1.f : rgb[c]/255.f)-.25f*(c+1))/(c==1 ? .25f : .5f);
  }
  auto cs=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  auto ctx=CGBitmapContextCreate(pixels.data(),W,L,8,W*4,cs,
      uint32_t(kCGImageAlphaPremultipliedLast)|uint32_t(kCGBitmapByteOrder32Big));
  auto image=CGBitmapContextCreateImage(ctx);
  auto data=CFDataCreateMutable(nullptr,0);
  auto dst=CGImageDestinationCreateWithData(data,orientation==1 ? CFSTR("public.png") : CFSTR("public.tiff"),1,nullptr);
  auto props=CFDictionaryCreateMutable(nullptr,0,&kCFTypeDictionaryKeyCallBacks,&kCFTypeDictionaryValueCallBacks);
  auto tag=CFNumberCreate(nullptr,kCFNumberIntType,&orientation);
  CFDictionarySetValue(props,kCGImagePropertyOrientation,tag);
  CGImageDestinationAddImage(dst,image,props);
  CHECK(CGImageDestinationFinalize(dst));
  Bytes result(CFDataGetBytePtr(data),CFDataGetBytePtr(data)+CFDataGetLength(data));
  CFRelease(props); CFRelease(tag); CFRelease(dst); CFRelease(data);
  CGImageRelease(image); CGContextRelease(ctx); CGColorSpaceRelease(cs);
  return result;
}

void images(VisionProjector& model, const Fixture& fixture) {
  VisionEmbedding out;
  Bytes png;
  for (int i=1; i<=8; ++i) {
    Vec expected;
    auto data=make_image(i,expected);
    if (i==1) png=data;
    CHECK(model.encode_image_bytes(data.data(),data.size(),{},out,err));
    int w=i>=5 ? L : W, h=i>=5 ? W : L;
    CHECK(out.image_width==unsigned(w) && out.image_height==unsigned(h));
    CHECK(!out.cache_hit && out.image_hash && out.num_tokens()==8);
    compare(out.embeddings,fixture.reference(expected,w,h));
    auto first=out;
    CHECK(model.encode_image_bytes(data.data(),data.size(),{},out,err));
    CHECK(out.cache_hit && out.vit_gpu_ms==0 && out.image_hash==first.image_hash &&
          out.embeddings==first.embeddings);
  }
  auto encode = [&](VisionEncodeOptions opts) {
    CHECK(model.encode_image_bytes(png.data(),png.size(),opts,out,err));
  };
  encode({});
  CHECK(out.cache_hit);
  auto hash=out.image_hash;
  encode({8,64,true});
  CHECK(!out.cache_hit && out.image_hash!=hash);
  encode({9,1280,true});
  CHECK(!out.cache_hit && out.image_hash!=hash && out.nx==5 && out.ny==3);
  encode({8,1280,false});
  CHECK(!out.cache_hit && out.image_hash==hash);
  encode({});
  CHECK(out.cache_hit);
  model.clear_feature_cache();
  std::atomic<int> hits=0;
  std::vector<std::thread> threads;
  for (int i=0; i<4; ++i) threads.emplace_back([&] {
    std::string error;
    VisionEmbedding result;
    if (model.encode_image_bytes(png.data(),png.size(),{},result,error) && result.image_hash==hash)
      hits+=result.cache_hit ? 1 : 10;
  });
  for (auto& t : threads) t.join();
  CHECK(hits==13);
  for (uint32_t max=64; max<76; ++max) encode({8,max,true});
  encode({});
  CHECK(out.cache_hit && out.vit_gpu_ms==0);
  // Re-encoding the 12 cached variants must all hit without eviction (16-entry cache).
  for (uint32_t max=64; max<76; ++max) {
    encode({8,max,true});
    CHECK(out.cache_hit && out.vit_gpu_ms==0);
  }
  for (uint32_t max=76; max<80; ++max) encode({8,max,true});
  encode({});
  CHECK(!out.cache_hit);
  CHECK(!model.encode_image_bytes(png.data(),4,{},out,err));
}

void inputs() {
  Bytes out;
  auto decode=VisionProjector::decode_image_data_url;
  for (auto s : {"","https://example.com","http://x","ftp://x","file:///a","data:text/plain;base64,TQ==",
                 "data:image/;base64,TQ==","data:image/png,TQ==","data:image/png;base64,",
                 "data:image/png;base64,TQ=?","data:image/png;base64,AB==","TQ=="})
    CHECK(!decode(s,out,err,false) && out.empty());
  for (auto s : {"file://x","https://x","!","A","a===","TQ=","AA==AAA=","AAAA="})
    CHECK(!decode(s,out,err,true) && out.empty());
  CHECK(decode("DATA:IMAGE/png;charset=utf-8;BASE64,T Q=\n=",out,err,false) && out==Bytes{'M'});
  CHECK(decode("TWE=",out,err,true) && out.size()==2 && out[1]=='a');
  std::string large(((32u<<20)/3+1)*4,'A');
  CHECK(!decode(large,out,err,true) && out.empty());
  large.back()='=';
  CHECK(decode(large,out,err,true) && out.size()==(32u<<20));
  uint32_t x,y;
  VisionProjector::compute_smart_resize(80,112,32,0,100000,x,y);
  CHECK(x==64 && y==128);
  VisionProjector::compute_smart_resize(1,1,32,8192,100000,x,y);
  CHECK(x==96 && y==96);
  VisionProjector::compute_smart_resize(16384,1,32,8192,8192,x,y);
  CHECK(x==256 && y==32);
  VisionProjector::compute_smart_resize(512,256,32,8192,32768,x,y);
  CHECK(x==256 && y==128);
}

void run(const std::string& shader) {
  inputs();
  VisionProjector model;
  VisionModelInfo info;
  VisionEmbedding out;
  Fixture rejected(true,true,true);
  CHECK(!model.probe_metadata(path,O,info,err) && info.has_deepstack && !info.valid);
  CHECK(err=="DeepStack mmproj is not compatible with non-DeepStack trunk");
  CHECK(!model.load(path,shader,archive,O,err) && !model.is_loaded());
  for (auto [gelu,temporal] : {std::pair{true,true}, {false,true}, {true,false}}) {
    Fixture fixture(gelu,temporal);
    CHECK(!model.probe_metadata(path,O+1,info,err));
    CHECK(model.probe_metadata(path,O,info,err) && info.valid && info.head_dim==H);
    CHECK(model.load(path,shader,archive,O,err));
    const uint64_t weights_only_bytes = model.gpu_bytes();
    CHECK(model.is_loaded() && weights_only_bytes>0 && model.info().use_gelu==gelu);
    CHECK(model.info().temporal_patch_size==(temporal ? 2u : 1u));
    CHECK(std::filesystem::file_size(archive)>0);
    for (auto [w, h] : {std::pair{64,64}, std::pair{96,64}, std::pair{160,96}, std::pair{128,128}}) {
      Vec rgb(3*w*h);
      std::mt19937 random(w*13 + h);
      for (float& v : rgb) v=std::uniform_real_distribution<float>(-1,1)(random);
      CHECK(!model.encode_rgb_f32(rgb.data(),w-1,h,42,out,err));
      CHECK(model.encode_rgb_f32(rgb.data(),w,h,42,out,err));
      CHECK(out.image_hash==42 && out.nx==unsigned(w/32) && out.ny==unsigned(h/32));
      compare(out.embeddings,fixture.reference(rgb,w,h));
    }
    CHECK(model.gpu_bytes() > weights_only_bytes);
    if (gelu && temporal) images(model,fixture);
    model.unload();
    CHECK(!model.is_loaded() && !model.gpu_bytes());
    CHECK(!model.encode_rgb_f32(nullptr,64,64,0,out,err));
    if (!temporal) {
      // A structurally valid GGUF with a missing required weight must fail closed.
      std::fstream file(path,std::ios::in|std::ios::out|std::ios::binary);
      std::string content((std::istreambuf_iterator<char>(file)),{});
      auto offset=content.find("mm.2.weight");
      CHECK(offset!=std::string::npos);
      file.seekp(offset);
      file.put('x');
      file.close();
      CHECK(!model.load(path,shader,archive,O,err) && err.find("mm.2.weight")!=std::string::npos);
      CHECK(!model.is_loaded() && model.gpu_bytes()==0);
    }
  }
  // Regression test for Metal fast-math tanh(z) overflow (|v| >= 11 -> exp(2z)=INF -> INF/INF=NaN).
  for (bool gelu : {true, false}) {
    Fixture large_act(gelu, true, false, 30.0f);
    CHECK(model.load(path, shader, archive, O, err));
    Vec rgb(3 * 128 * 128);
    std::mt19937 random(gelu ? 777 : 888);
    for (float& v : rgb) v = std::uniform_real_distribution<float>(-1, 1)(random);
    CHECK(model.encode_rgb_f32(rgb.data(), 128, 128, 999, out, err));
    Vec cpu = large_act.reference(rgb, 128, 128);
    CHECK(out.embeddings.size() == cpu.size() && !cpu.empty());
    double dot = 0, a = 0, b = 0, max_rel = 0;
    for (size_t i = 0; i < cpu.size(); ++i) {
      CHECK(std::isfinite(out.embeddings[i]) && std::isfinite(cpu[i]));
      dot += double(out.embeddings[i]) * cpu[i];
      a += double(out.embeddings[i]) * out.embeddings[i];
      b += double(cpu[i]) * cpu[i];
      max_rel = std::max(max_rel, std::abs(double(out.embeddings[i]) - cpu[i]) / std::max(1.0, std::abs(double(cpu[i]))));
    }
    double cosine = dot / std::sqrt(a * b);
    std::printf("large_act gelu=%d max_rel=%.6g cosine=%.12f\n", int(gelu), max_rel, cosine);
    CHECK(max_rel < 2e-3 && cosine > 0.99999);
    model.unload();
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    TemporaryModel files;
    run(argc>1 ? argv[1] : "engine/metal/md_vision_kernels.metal");
    std::puts("md_vision_test passed");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr,"md_vision_test failed: %s\n",e.what());
    return 1;
  }
}
