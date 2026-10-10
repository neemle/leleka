// Offline compilation source; not a runtime/toolkit dependency.
// Original offline_ple_kernel.cu SHA256:
// 910ab42d0170ebddc9a5f2fbb31466f3d2cf0d5a254103c1dbc68ed0b4094e6d.
// Original Strata ple.cu oracle SHA256:
// afcd6efac591acf6c7ff95d8c756a782cfa6dbb4490146f924cb32a55d9d6262.
// Only the entry name and row ownership differ from the original Value body.
// NVCC 12.8.93: -std=c++17 -O3 -ptx -arch=sm_120 --ftz=false
// --prec-div=true --prec-sqrt=true --fmad=true.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
constexpr int N=2560;
__device__ float finite(float x) { return isfinite(x)?x:__int_as_float(0x7fc00000); }
__device__ double finite64(double x) { return isfinite(x)?x:(double)__int_as_float(0x7fc00000); }
__device__ float bf16(uint16_t h) { return __uint_as_float((uint32_t)h<<16); }
__device__ uint16_t round_bf16(float x) {
    uint32_t i=__float_as_uint(x);
    return (uint16_t)((i+((i>>16)&1u)+0x7fffu)>>16);
}
extern "C" __global__ void leleka_ple_value_full_bf16_f32(
    const float* __restrict__ x,const uint16_t* __restrict__ w,float* __restrict__ out) {
    if(threadIdx.x>=64) return;
    const int row=64*blockIdx.x+threadIdx.x;
    double acc=0.0;
    for(int i=0;i<N;++i) {
        const float a=finite(bf16(round_bf16(finite(x[i]))));
        const float b=finite(bf16(w[row*N+i]));
        acc=finite64(acc+(double)a*(double)b);
    }
    out[row]=finite((float)acc);
}
