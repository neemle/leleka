#include "leleka_geometry.cuh"
#include <cuda_runtime.h>
// Literal prefill/moe_mmq.cu swiglu_kernel; only export name changes.
extern "C" __global__ void leleka_original_mmq_swiglu(const float* __restrict__ gu, float* __restrict__ h, int64_t rows, int64_t n_ff, bool interleaved) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_ff) return;
    const int64_t r = i / n_ff, k = i % n_ff;
    const float* row = gu + r * 2 * n_ff;
    const float g = interleaved ? row[2 * k] : row[k], u = interleaved ? row[2 * k + 1] : row[n_ff + k];
    h[i] = g / (1.0f + __expf(-g)) * u;
}

// Literal Original gather_native aligned branch (copy16_kernel export only).
extern "C" __global__ void leleka_original_mmq_gather(const uint4* __restrict__ a, int64_t na,
 const uint4* __restrict__ b, int64_t nb, uint4* __restrict__ ab_dst,
 const uint4* __restrict__ c, int64_t nc, uint4* __restrict__ c_dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < na) ab_dst[i] = a[i];
    else if (i < na + nb) ab_dst[i] = b[i - na];
    else if (i < na + nb + nc) c_dst[i - na - nb] = c[i - na - nb];
}

// Required whole numerical guard: no arithmetic, no masks or sampling.
// Separate Gate/Up bits preserve source-order numerical refusal precedence.
extern "C" __global__ void leleka_original_mmq_gu_finite(const unsigned* source,
 unsigned* status,unsigned mode,unsigned amount,unsigned tail) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<amount && (source[i]&0x7f800000u)==0x7f800000u)
        atomicOr(status,i%(2u*LK_N_FF)<unsigned(LK_N_FF)?1u:2u);
}
