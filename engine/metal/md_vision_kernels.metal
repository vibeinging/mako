#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Grid {
    uint pw, ph, patch, side, channels, heads, dim;
    float eps;
};

inline uint2 spatial(uint row, uint pw) {
    uint tile = row / 4;
    return uint2(2 * (tile % (pw / 2)) + row % 2,
                 2 * (tile / (pw / 2)) + (row / 2) % 2);
}

inline float vis_gelu_tanh(float v) {
    // Clamp tanh argument to [-15, 15] so Metal fast-math exp(2*z) never overflows to INF/INF = NaN.
    // Note: 1 - tanh(15) = 1.87e-13 << FLT_EPSILON, so FP32 result is bit-exact.
    float z = clamp(0.7978845608028654f * v * (1.0f + 0.044715f * v * v), -15.0f, 15.0f);
    return 0.5f * v * (1.0f + tanh(z));
}

inline float vis_gelu_quick(float v) {
    return v / (1.0f + exp(clamp(-1.702f * v, -80.0f, 80.0f)));
}

kernel void vis_patch(constant Grid& g [[buffer(0)]],
                      device const float* image [[buffer(1)]],
                      device float* patches [[buffer(2)]],
                      uint2 i [[thread_position_in_grid]]) {
    uint p = g.patch, n = g.pw * g.ph;
    if (i.x >= 3u * p * p || i.y >= n) return;
    uint2 xy = spatial(i.y, g.pw) * p + uint2(i.x % p, (i.x / p) % p);
    uint channel = i.x / (p*p);
    patches[i.y * (3*p*p) + i.x] = image[(channel*g.ph*p + xy.y)*g.pw*p + xy.x];
}

kernel void vis_position(constant Grid& g [[buffer(0)]],
                         device float* x [[buffer(1)]],
                         device const float* pos [[buffer(2)]],
                         uint2 i [[thread_position_in_grid]]) {
    uint n = g.pw * g.ph;
    if (i.x >= g.channels || i.y >= n) return;
    uint2 sp = spatial(i.y, g.pw);
    float sx = (g.pw > 1u) ? (float(sp.x) * float(g.side - 1u) / float(g.pw - 1u)) : 0.0f;
    float sy = (g.ph > 1u) ? (float(sp.y) * float(g.side - 1u) / float(g.ph - 1u)) : 0.0f;
    float2 src = float2(sx, sy);
    uint2 a = min(uint2(src), uint2(g.side-1)), b = min(a+1, uint2(g.side-1));
    float2 f = src - float2(a);
    pos += i.x;
    float top = mix(pos[(a.y*g.side+a.x)*g.channels], pos[(a.y*g.side+b.x)*g.channels], f.x);
    float bot = mix(pos[(b.y*g.side+a.x)*g.channels], pos[(b.y*g.side+b.x)*g.channels], f.x);
    x[i.y*g.channels+i.x] += mix(top, bot, f.y);
}

// Each of four SIMD groups computes a 16x16 quadrant. Pad both inputs
// before collective loads so that edge tiles follow the same control flow.
struct Gemm { uint m, n, k, bias, residual, activation; };
kernel void vis_gemm(constant Gemm& p [[buffer(0)]],
                     device const float* x [[buffer(1)]],
                     device const half* w [[buffer(2)]],
                     device const float* bias [[buffer(3)]],
                     device float* dst [[buffer(4)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float a[32*32];
    threadgroup half b[32*32];
    uint m0 = group.y*32, n0 = group.x*32;
    uint r = (sg/2)*16, c = (sg%2)*16;
    simdgroup_float8x8 acc[2][2];
    for (uint i=0; i<2; ++i)
        for (uint j=0; j<2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint k=0; k<p.k; k+=32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t=tid; t<1024; t+=128) {
            uint row = t/32, col = k+t%32;
            a[t] = m0+row<p.m && col<p.k ? x[(m0+row)*p.k+col] : 0.0f;
            b[t] = n0+row<p.n && col<p.k ? w[(n0+row)*p.k+col] : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s=0; s<32; s+=8) {
            simdgroup_float8x8 lhs[2];
            for (uint i=0; i<2; ++i) simdgroup_load(lhs[i], a+(r+8*i)*32+s, 32);
            for (uint j=0; j<2; ++j) {
                simdgroup_half8x8 rhs;
                simdgroup_load(rhs, b+(c+8*j)*32+s, 32, ulong2(0), true);
                for (uint i=0; i<2; ++i)
                    simdgroup_multiply_accumulate(acc[i][j], lhs[i], rhs, acc[i][j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=0; i<2; ++i)
        for (uint j=0; j<2; ++j)
            simdgroup_store(acc[i][j], a+(r+8*i)*32+c+8*j, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t=tid; t<1024; t+=128) {
        uint row=m0+t/32, col=n0+t%32;
        if (row>=p.m || col>=p.n) continue;
        uint idx=row*p.n+col;
        float v=a[t] + (p.bias ? bias[col] : 0.0f);
        if (p.activation==1) v=vis_gelu_tanh(v);
        if (p.activation==2) v=vis_gelu_quick(v);
        dst[idx]=v+(p.residual ? dst[idx] : 0.0f);
    }
}

// High-throughput hardware simdgroup_half8x8 x simdgroup_half8x8 -> simdgroup_float8x8 GEMM
// (32x32 output tile, BK=32, padded stride 36 to avoid bank conflicts, vectorized float4/half4 loads when k%4==0).
kernel void vis_gemm_fast(constant Gemm& p [[buffer(0)]],
                          device const float* x [[buffer(1)]],
                          device const half* w [[buffer(2)]],
                          device const float* bias [[buffer(3)]],
                          device float* dst [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint STRIDE = 36u;
    threadgroup half a_smem[32 * STRIDE];
    threadgroup half b_smem[32 * STRIDE];
    threadgroup float c_smem[32 * 32];

    const uint m0 = group.y * 32u, n0 = group.x * 32u;
    const uint r = (sg / 2u) * 16u, c = (sg % 2u) * 16u;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2u; ++i)
        for (uint j = 0; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 128 threads x 2 vec4 loads = 256 vec4 = 32 rows x 8 vec4 (32 elements per row)
    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
        for (uint v = tid; v < 256u; v += 128u) {
            const uint row = v >> 3;
            const uint col4 = (v & 7u) << 2;
            const uint col = k0 + col4;
            if (m0 + row < p.m && col + 3u < p.k) {
                float4 xv = *(device const float4*)(x + (m0 + row) * p.k + col);
                xv = clamp(xv, float4(-65504.0f), float4(65504.0f));
                *(threadgroup half4*)(a_smem + row * STRIDE + col4) = half4(xv);
            } else {
                half4 z = half4(0);
                if (m0 + row < p.m) {
                    for (uint u = 0; u < 4u; ++u)
                        if (col + u < p.k) z[u] = half(clamp(x[(m0 + row) * p.k + col + u], -65504.0f, 65504.0f));
                }
                *(threadgroup half4*)(a_smem + row * STRIDE + col4) = z;
            }
            if (n0 + row < p.n && col + 3u < p.k) {
                *(threadgroup half4*)(b_smem + row * STRIDE + col4) = *(device const half4*)(w + (n0 + row) * p.k + col);
            } else {
                half4 z = half4(0);
                if (n0 + row < p.n) {
                    for (uint u = 0; u < 4u; ++u)
                        if (col + u < p.k) z[u] = w[(n0 + row) * p.k + col + u];
                }
                *(threadgroup half4*)(b_smem + row * STRIDE + col4) = z;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 0; s < 32u; s += 8u) {
            simdgroup_half8x8 lhs[2];
            simdgroup_half8x8 rhs[2];
            for (uint i = 0; i < 2u; ++i)
                simdgroup_load(lhs[i], a_smem + (r + 8u * i) * STRIDE + s, STRIDE);
            for (uint j = 0; j < 2u; ++j)
                simdgroup_load(rhs[j], b_smem + (c + 8u * j) * STRIDE + s, STRIDE, ulong2(0), true);
            for (uint i = 0; i < 2u; ++i)
                for (uint j = 0; j < 2u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], lhs[i], rhs[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 2u; ++i)
        for (uint j = 0; j < 2u; ++j)
            simdgroup_store(acc[i][j], c_smem + (r + 8u * i) * 32u + c + 8u * j, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = tid; t < 1024u; t += 128u) {
        const uint row = m0 + (t >> 5);
        const uint col = n0 + (t & 31u);
        if (row >= p.m || col >= p.n) continue;
        const uint idx = row * p.n + col;
        float v = c_smem[t] + (p.bias ? bias[col] : 0.0f);
        if (p.activation == 1u) v = vis_gelu_tanh(v);
        if (p.activation == 2u) v = vis_gelu_quick(v);
        dst[idx] = v + (p.residual ? dst[idx] : 0.0f);
    }
}

kernel void vis_norm(constant Grid& g [[buffer(0)]],
                     device const float* x [[buffer(1)]],
                     device const float* w [[buffer(2)]],
                     device const float* b [[buffer(3)]],
                     device float* dst [[buffer(4)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    x += row*g.channels;
    dst += row*g.channels;
    float sum=0, sq=0;
    for (uint i=lane; i<g.channels; i+=32) sum+=x[i];
    float mean=simd_sum(sum)/g.channels;
    for (uint i=lane; i<g.channels; i+=32) {
        float v=x[i]-mean;
        sq+=v*v;
    }
    float inv=rsqrt(simd_sum(sq)/g.channels+g.eps);
    for (uint i=lane; i<g.channels; i+=32) dst[i]=(x[i]-mean)*inv*w[i]+b[i];
}

kernel void vis_rope(constant Grid& g [[buffer(0)]],
                     device float* qkv [[buffer(1)]],
                     uint2 i [[thread_position_in_grid]]) {
    if (i.x >= g.channels / 2u || i.y >= g.pw * g.ph) return;
    uint h=g.dim/2, k=i.x%h;
    uint2 xy=spatial(i.y,g.pw);
    uint axis=k<h/2 ? xy.y : xy.x;
    float theta=float(axis)*pow(10000.0f,-2.0f*float(k%(h/2))/float(h));
    float cs=cos(theta), sn=sin(theta);
    qkv+=i.y*3*g.channels+(i.x/h)*g.dim+k;
    for (uint j=0; j<2; ++j) {
        float a=qkv[0], b=qkv[h];
        qkv[0]=a*cs-b*sn;
        qkv[h]=a*sn+b*cs;
        qkv+=g.channels;
    }
}

// Eight queries share a 32-key tile. General fallback for head_dim != 72.
kernel void vis_flash_attn(constant Grid& g [[buffer(0)]],
                           device const float* qkv [[buffer(1)]],
                           device float* dst [[buffer(2)]],
                           threadgroup float* tile [[threadgroup(0)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint n=g.pw*g.ph, row=group.x*8+sg, head=group.y*g.dim;
    uint d0=group.z*128, width=min(128u,g.dim-d0), stride=3*g.channels;
    device const float* q=qkv+min(row,n-1)*stride+head;
    device const float* keys=qkv+g.channels+head;
    threadgroup float* values=tile+32*width;
    float peak=-INFINITY, total=0;
    float sums[4]={0,0,0,0};
    for (uint base=0; base<n; base+=32) {
        uint count=min(32u,n-base);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t=tid; t<count*width; t+=256) {
            uint j=t/width, d=t%width;
            uint idx=(base+j)*stride+d0+d;
            tile[d*32+j]=keys[idx];
            values[t]=keys[idx+g.channels];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score=0;
        if (lane<count) {
            for (uint d=0; d<g.dim; ++d) {
                float key=g.dim<=128 ? tile[d*32+lane] : keys[(base+lane)*stride+d];
                score+=q[d]*key;
            }
            score*=rsqrt(float(g.dim));
        } else score=-INFINITY;
        float next=max(peak,simd_max(score));
        float correction=exp(peak-next), prob=exp(score-next);
        total=total*correction+simd_sum(prob);
        peak=next;
        for (uint i=0; i<4; ++i) sums[i]*=correction;
        for (uint j=0; j<count; ++j) {
            float p=simd_shuffle(prob,ushort(j));
            for (uint i=0; i<4; ++i) {
                uint d=i*32+lane;
                if (d<width) sums[i]+=p*values[j*width+d];
            }
        }
    }
    if (row<n)
        for (uint i=0; i<4; ++i)
            if (i*32+lane<width) dst[row*g.channels+head+d0+i*32+lane]=sums[i]/total;
}

// High-occupancy Br=32 (4 SGs x 8 queries), Bc=32 hardware simdgroup_half8x8 -> float8x8 Flash Attention for head_dim == 72.
// Threadgroup memory: k_smem (32*76*2=4864 B) + v_smem (4864 B) + s_smem (4*256*4=4096 B) + p_smem (2048 B) + d_smem (1024 B) = 16.9 KB.
kernel void vis_flash_attn_d72(constant Grid& g [[buffer(0)]],
                               device const float* qkv [[buffer(1)]],
                               device float* dst [[buffer(2)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 72u;
    constexpr uint D4 = 18u;    // 72 / 4 = 18 float4s per row
    constexpr uint D_PAD = 76u; // 72 + 4 -> bank-conflict-free stride & 4-element aligned
    constexpr uint BC = 32u;
    threadgroup half k_smem[BC * D_PAD];
    threadgroup half v_smem[BC * D_PAD];
    threadgroup float s_smem[4][8 * 32];
    threadgroup half p_smem[4][8 * 32];
    threadgroup float d_smem[4][64];

    const uint n = g.pw * g.ph;
    const uint head_off = group.y * D;
    const uint stride = 3u * g.channels;
    const uint q_base = group.x * 32u + sg * 8u;
    const float q_scale = rsqrt(float(D)) * 1.4426950408889634f; // log2(e) / sqrt(72)

    threadgroup float* my_s = s_smem[sg];
    threadgroup half*  my_p = p_smem[sg];
    threadgroup float* my_d = d_smem[sg];

    // Vectorized float4 load of Q [8, 72] into k_smem slice [sg*8 .. sg*8+7] once before loop
    for (uint idx4 = lane; idx4 < 8u * D4; idx4 += 32u) {
        const uint r = idx4 / D4;
        const uint c4 = (idx4 - r * D4) << 2;
        const uint qrow = q_base + r;
        half4 qh = half4(0);
        if (qrow < n) {
            float4 qv = *(device const float4*)(qkv + qrow * stride + head_off + c4) * q_scale;
            qh = half4(clamp(qv, float4(-65504.0f), float4(65504.0f)));
        }
        *(threadgroup half4*)(k_smem + (sg * 8u + r) * D_PAD + c4) = qh;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_reg[9];
    simdgroup_float8x8 o_reg[9];
    for (uint dt = 0; dt < 9u; ++dt) {
        simdgroup_load(q_reg[dt], k_smem + (sg * 8u) * D_PAD + dt * 8u, D_PAD);
        o_reg[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_m[8];
    float row_l[8];
    for (uint r = 0; r < 8u; ++r) { row_m[r] = -1e30f; row_l[r] = 0.0f; }

    for (uint base = 0; base < n; base += BC) {
        const uint count = min(BC, n - base);
        // 32 * 18 = 576 float4 loads across 128 threads (~4.5 iterations/thread)
        for (uint idx4 = tid; idx4 < BC * D4; idx4 += 128u) {
            const uint j = idx4 / D4;
            const uint c4 = (idx4 - j * D4) << 2;
            if (j < count) {
                const uint goff = (base + j) * stride + g.channels + head_off + c4;
                float4 kv = *(device const float4*)(qkv + goff);
                float4 vv = *(device const float4*)(qkv + goff + g.channels);
                *(threadgroup half4*)(k_smem + j * D_PAD + c4) = half4(clamp(kv, float4(-65504.0f), float4(65504.0f)));
                *(threadgroup half4*)(v_smem + j * D_PAD + c4) = half4(clamp(vv, float4(-65504.0f), float4(65504.0f)));
            } else {
                *(threadgroup half4*)(k_smem + j * D_PAD + c4) = half4(0);
                *(threadgroup half4*)(v_smem + j * D_PAD + c4) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_tile[4];
        for (uint ct = 0; ct < 4u; ++ct)
            s_tile[ct] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint dt = 0; dt < 9u; ++dt) {
            for (uint ct = 0; ct < 4u; ++ct) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, k_smem + (ct * 8u) * D_PAD + dt * 8u, D_PAD, ulong2(0), true);
                simdgroup_multiply_accumulate(s_tile[ct], q_reg[dt], kt, s_tile[ct]);
            }
        }
        for (uint ct = 0; ct < 4u; ++ct)
            simdgroup_store(s_tile[ct], my_s + ct * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        my_d[lane] = 0.0f;
        my_d[lane + 32u] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0; r < 8u; ++r) {
            float sc = (lane < count) ? my_s[r * 32u + lane] : -1e30f;
            float m_new = max(row_m[r], simd_max(sc));
            float corr = exp2(row_m[r] - m_new);
            float p = (lane < count) ? exp2(sc - m_new) : 0.0f;
            row_l[r] = row_l[r] * corr + simd_sum(p);
            row_m[r] = m_new;
            my_p[r * 32u + lane] = half(p);
            if (lane == r) my_d[r * 8u + r] = corr;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 corr_mat;
        simdgroup_load(corr_mat, my_d, 8u);
        for (uint dt = 0; dt < 9u; ++dt) {
            simdgroup_float8x8 tmp;
            simdgroup_multiply(tmp, corr_mat, o_reg[dt]);
            o_reg[dt] = tmp;
        }

        simdgroup_half8x8 p_tile[4];
        for (uint ct = 0; ct < 4u; ++ct)
            simdgroup_load(p_tile[ct], my_p + ct * 8u, 32u);

        for (uint dt = 0; dt < 9u; ++dt) {
            for (uint ct = 0; ct < 4u; ++ct) {
                simdgroup_half8x8 vt;
                simdgroup_load(vt, v_smem + (ct * 8u) * D_PAD + dt * 8u, D_PAD);
                simdgroup_multiply_accumulate(o_reg[dt], p_tile[ct], vt, o_reg[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final normalization and FP32 store (using private my_d per 8x8 tile so zero extra smem needed)
    my_d[lane] = 0.0f;
    my_d[lane + 32u] = 0.0f;
    if (lane < 8u) my_d[lane * 8u + lane] = (row_l[lane] > 0.0f) ? (1.0f / row_l[lane]) : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv_mat;
    simdgroup_load(inv_mat, my_d, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint dt = 0; dt < 9u; ++dt) {
        simdgroup_float8x8 out_tile;
        simdgroup_multiply(out_tile, inv_mat, o_reg[dt]);
        simdgroup_store(out_tile, my_d, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint qrow = q_base + (idx >> 3);
            const uint dcol = dt * 8u + (idx & 7u);
            if (qrow < n) dst[qrow * g.channels + head_off + dcol] = my_d[idx];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
