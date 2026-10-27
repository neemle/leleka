// Original kernels.cu bf/bf_lo/hf formulas and gate_attn expf/FP16 order.
// Flat gate is the actual extracted second half of each original Qf head.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u=__float_as_uint(f); u+=0x7fffu+((u>>16)&1u); return (uint16_t)(u>>16);
}
__device__ __forceinline__ uint16_t bf_lo(float f,uint16_t hi) {return bf(f-__uint_as_float((uint32_t)hi<<16));}
__device__ __forceinline__ uint16_t hf(float f) {return __half_as_ushort(__float2half_rn(f));}
extern "C" __global__ void qsa_pack(const float* x,uint16_t* half,uint16_t* high,uint16_t* low,int64_t n) {
    int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){half[i]=hf(x[i]);const uint16_t h=bf(x[i]);high[i]=h;low[i]=bf_lo(x[i],h);}
}
extern "C" __global__ void qsa_gate_pack(const float* a,const float* gate,uint16_t* out,int64_t n) {
    int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=hf(a[i]*(1.0f/(1.0f+expf(-gate[i]))));
}
extern "C" __global__ void qsa_scan_half(const uint16_t* x,uint32_t* status,int64_t n,uint32_t stage,uint32_t mask) {
    int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n&&(x[i]&mask)==mask)atomicOr(status+stage,1u);
}
