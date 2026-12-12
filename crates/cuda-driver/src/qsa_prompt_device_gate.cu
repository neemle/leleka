// Exact Original gate_attn_kernel; precise flags as strata_prefill.
#include "leleka_geometry.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
__device__ __forceinline__ uint16_t hf(float f){return __half_as_ushort(__float2half_rn(f));}
extern "C" __global__ void qsa_prompt_device_gate(const float* __restrict__ a, const float* __restrict__ qf, uint16_t* __restrict__ o16,
                                 int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * LK_N_HEAD * 256) return;
    const int64_t t = i / (LK_N_HEAD * 256), h = (i / 256) % LK_N_HEAD, d = i % 256;
    o16[i] = hf(a[i] * (1.0f / (1.0f + expf(-qf[t * LK_N_HEAD * 512 + h * 512 + 256 + d]))));
}
