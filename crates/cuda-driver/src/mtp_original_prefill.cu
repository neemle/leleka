#include "leleka_geometry.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/kv_stream.hpp"
constexpr int N=LK_N_EMBD,HC=4,D=N*HC,LR=LK_HC_LR;
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ uint16_t bf_lo(float f, uint16_t hi) { return bf(f - __uint_as_float((uint32_t) hi << 16)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
__device__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}
extern "C" __global__ void mtp_prefill_rms(float* __restrict__ x, const float* __restrict__ w, int64_t cols, int64_t ld, float eps) {
    __shared__ float sh[32];
    float* r = x + (int64_t) blockIdx.x * ld;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss += r[c] * r[c];
    const float s = rsqrtf(block_sum(ss, sh) / (float) cols + eps);
    __syncthreads();
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) r[c] = s * r[c] * w[c];
}
extern "C" __global__ void mtp_prefill_gr_norm(const float* __restrict__ R, const float* __restrict__ w, float eps,
                                  float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                  uint16_t* __restrict__ xn16_lo) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        const uint16_t h = bf(v);
        xn16[row * N + d] = h;
        if (xn16_lo) xn16_lo[row * N + d] = bf_lo(v, h);
    }
}
extern "C" __global__ void mtp_prefill_gr_silu(const float* __restrict__ lo, uint16_t* __restrict__ lo16, uint16_t* __restrict__ lo16_lo,
                               int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] / (float) HC;
    const float v = x / (1.0f + __expf(-x));
    const uint16_t h = bf(v);
    lo16[i] = h;
    if (lo16_lo) lo16_lo[i] = bf_lo(v, h);
}
extern "C" __global__ void mtp_prefill_gr_mix(const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                                const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                int64_t T, uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float x = R[j] * rs[t * HC + c] * w[c * N + d];   // gr_norm_kernel's value, bit for bit
        s = fmaf(x, sigm(g[j]), s);
    }
    s /= (float) HC;
    mixed[i] = s;
    if (mixed16) {
        const uint16_t h = bf(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
extern "C" __global__ void mtp_prefill_broadcast(const float* __restrict__ h, const float* __restrict__ e,
                                             float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = h[(size_t) t * n * hc + i] + e[(size_t) t * n + i % n];
}
extern "C" __global__ void mtp_prefill_embedding(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                                            const float* __restrict__ offsets, const int32_t* __restrict__ tokens,
                                            int64_t n, int code_bits, int code_bias, int group_elems,
                                            unsigned long long row_codes, unsigned long long row_groups,
                                            float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long token = (unsigned long long) tokens[t];
    const uint8_t* c = codes + token * row_codes;
    const float* sc = scales + token * row_groups;
    const float* of = offsets ? offsets + token * row_groups : nullptr;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (c[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), sc[group]);
    out[(size_t) t * n + i] = __fadd_rn(product, of ? of[group] : 0.0f);
}
extern "C" __global__ void mtp_prefill_rope(float* __restrict__ x, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
                            float theta_scale, float freq_scale, float corr_low, float corr_high,
                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                            strata::kernels::RopeTab rt) {
    const int64_t row = blockIdx.x;             // t * heads + h
    const int pair = threadIdx.x;               // 0..31
    const int64_t t = row / heads, h = row % heads;
    float* p = x + t * ld + h * dim;
    float c, s;
    if (!(false && strata::kernels::rope_tab_cs(rt, strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair, c,
                                              s))) {
        const float theta_extrap =
            (float) strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
        strata::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                           pair, c, s);
    }
    const float a = p[pair], b = p[pair + 32];
    p[pair] = a * c - b * s;
    p[pair + 32] = a * s + b * c;
}
extern "C" __global__ void mtp_prefill_append(const float* __restrict__ K, const float* __restrict__ V, int64_t pos0,
                                 const int32_t* __restrict__ table, int64_t page_size, uint16_t* k_pool,
                                 uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                 strata::kernels::KvHostPools host, strata::kernels::KvHostPools stage) {
    const int64_t t = blockIdx.x;
    const bool value_only = k_pool == nullptr && k_q == nullptr;
    const int kvh = blockIdx.y, g = value_only ? blockIdx.z : blockIdx.z >> 1;
    const bool is_v = value_only || (blockIdx.z & 1) != 0;
    const int d = g * 64 + threadIdx.x;
    const float x = (is_v ? V : K)[t * 512 + kvh * 256 + d];
    const int64_t pos = pos0 + t;
    const int64_t page = table[pos / page_size];
    const int64_t row = (page * 2 + kvh) * page_size + pos % page_size;
    const int64_t row_id = ((pos / page_size) * 2 + kvh) * page_size + pos % page_size;
    if (k_pool != nullptr) {
        const uint16_t h = hf(x);
        if (page >= 0) (is_v ? v_pool : k_pool)[row * 256 + d] = h;
        if (host.k_pool != nullptr) (is_v ? host.v_pool : host.k_pool)[row_id * 256 + d] = h;
        if (stage.k_pool != nullptr) (is_v ? stage.v_pool : stage.k_pool)[row_id * 256 + d] = h;
        return;
    }
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float wm[2];
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(wm[0], wm[1]);
    const uint16_t sb = hf(amax / 127.0f);
    const float sf = __half2float(__ushort_as_half(sb));
    int q = 0;
    if (sf > 0.0f) { q = __float2int_rn(x / sf); q = q < -127 ? -127 : (q > 127 ? 127 : q); }
    if (page >= 0) {
        (is_v ? v_q : k_q)[row * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? v_scale : k_scale)[row * 4 + g] = sb;
    }
    if ((is_v ? host.v_q : host.k_q) != nullptr) {
        (is_v ? host.v_q : host.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? host.v_scale : host.k_scale)[row_id * 4 + g] = sb;
    }
    if ((is_v ? stage.v_q : stage.k_q) != nullptr) {
        (is_v ? stage.v_q : stage.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? stage.v_scale : stage.k_scale)[row_id * 4 + g] = sb;
    }
}
extern "C" __global__ void mtp_prefill_finite(const unsigned* x,unsigned n,unsigned* s){unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n&&(x[i]&0x7f800000u)==0x7f800000u)atomicOr(s,1u);}
extern "C" __global__ void mtp_prefill_iota(int* x,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[i]=i;}

extern "C" __global__ void mtp_prefill_zero(uint8_t* p,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)p[i]=0;}
extern "C" __global__ void mtp_prefill_encoded(const uint16_t* k,const uint16_t* v,const int32_t* table,int64_t pos0,int n,unsigned* flag){
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n*8;i+=blockDim.x*gridDim.x){
  const int64_t pos=pos0+i/8;const int head=(i%8)/4,g=i%4;
  const int64_t row=((int64_t)table[pos/4]*2+head)*4+pos%4;
  if((k[row*4+g]&0x7c00u)==0x7c00u||(v[row*4+g]&0x7c00u)==0x7c00u)atomicOr(flag,1u);
 }
}
extern "C" __global__ void mtp_prefill_bf16_scan(const uint16_t* p,int n,unsigned* flag){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n&&(p[i]&0x7f80u)==0x7f80u)atomicOr(flag,1u);}
extern "C" __global__ void mtp_prefill_q8_scan(const uint8_t* p,int blocks,unsigned* flag){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<blocks){const unsigned* d=(const unsigned*)(p+(size_t)i*144);for(int j=0;j<4;++j)if((d[j]&0x7f800000u)==0x7f800000u)atomicOr(flag,1u);}}

extern "C" __global__ void mtp_prefill_gr_norm_scan(const float* R,const float* rs,const float* w,
                                      uint32_t* flags,int64_t T) {
    const int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=T*D) return;
    const int64_t t=i/D,c=(i%D)/N,d=i%N;
    const float x=R[i]*rs[t*HC+c]*w[c*N+d];
    if ((__float_as_uint(x)&0x7f800000u)==0x7f800000u) atomicOr(flags,1u);
}

extern "C" __global__ void mtp_prefill_gr_silu_scan(const float* lo,uint32_t* flags,int64_t T) {
    const int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=T*LR) return;
    const float x=lo[i]/(float)HC;
    const float v=x/(1.0f+__expf(-x));
    if((__float_as_uint(v)&0x7f800000u)==0x7f800000u) atomicOr(flags,1u);
}

extern "C" __global__ void mtp_prefill_gr_product_scan(const float* R,const float* rs,const float* w,
                                         const float* g,uint32_t* flags,int64_t T) {
    const int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=T*D) return;
    const int64_t t=i/D,c=(i%D)/N,d=i%N;
    const float x=R[i]*rs[t*HC+c]*w[c*N+d];
    const float product=x*sigm(g[i]);
    if((__float_as_uint(product)&0x7f800000u)==0x7f800000u) atomicOr(flags,1u);
}
