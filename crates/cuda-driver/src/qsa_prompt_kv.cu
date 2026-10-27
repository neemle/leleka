// Literal Original prefill/kernels.cu kv_append_kernel, closed INT8 ABI.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
struct KvHostPools{int8_t*k_q=nullptr,*v_q=nullptr;uint16_t*k_scale=nullptr,*v_scale=nullptr;uint16_t*k_pool=nullptr,*v_pool=nullptr;};
__device__ __forceinline__ uint16_t hf(float f){return __half_as_ushort(__float2half_rn(f));}
extern "C" __global__ void leleka_qsa_kv_append(const float* __restrict__ K, const float* __restrict__ V, int64_t pos0,
                                 const int32_t* __restrict__ table, int64_t page_size, int8_t* k_q,int8_t* v_q,uint16_t* k_scale,uint16_t* v_scale,
 int8_t* stage_k,int8_t*stage_v,uint16_t*stage_ks,uint16_t*stage_vs,int8_t*host_k,int8_t*host_v,uint16_t*host_ks,uint16_t*host_vs) {
    uint16_t*k_pool=nullptr,*v_pool=nullptr;
    const KvHostPools host{host_k,host_v,host_ks,host_vs},stage{stage_k,stage_v,stage_ks,stage_vs};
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

extern "C" __global__ void leleka_qsa_kv_guard(const float*K,const float*V,int n,int*status){
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){if(!isfinite(K[i]))atomicOr(status,1);if(!isfinite(V[i]))atomicOr(status,2);}
}
extern "C" __global__ void leleka_qsa_kv_scale_guard(const uint16_t*K,const uint16_t*V,int first,int end,int*status){
 for(int pos=first+blockIdx.x*blockDim.x+threadIdx.x;pos<end;pos+=gridDim.x*blockDim.x){
  for(int h=0;h<2;++h)for(int g=0;g<4;++g){int i=(((pos/4)*2+h)*4+pos%4)*4+g;
   if((K[i]&0x7c00)==0x7c00||(V[i]&0x7c00)==0x7c00)atomicOr(status,4);
  }
 }
}
