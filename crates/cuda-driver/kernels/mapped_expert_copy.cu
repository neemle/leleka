// Original Strata fetch_blobs_kernel; arithmetic-free uint4 copy.
// Strata 41cf05a0, src/kernels/cuda/verify_kernels.cu, pinned upstream provenance.
#include <cuda_runtime.h>
#include <cstdint>
extern "C" __global__ void fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                   uint4* __restrict__ dst, long long per) {
    const long long total = (long long) *n * per;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        dst[i] = ((const uint4*) src[k])[off];
    }
}
