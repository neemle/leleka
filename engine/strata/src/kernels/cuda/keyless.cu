#include "strata/core/keyless.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
namespace strata::kernels {
namespace {
__global__ void route_kernel(float* q, const float* matrices, int heads) {
    __shared__ float row[256];
    const int d = threadIdx.x, h = blockIdx.x % heads;
    float* query = q + (size_t)blockIdx.x * 256;
    row[d] = query[d];
    __syncthreads();
    const float* weight = matrices + ((size_t)h * 256 + d) * 256;
    float sum = 0;
    for (int i = 0; i < 256; ++i) sum = fmaf(row[i], weight[i], sum);
    query[d] = sum;
}
}
void keyless_route_query(float* q, const float* matrices, int64_t tokens, int heads, int dim, void* stream) {
    if (!q || !matrices || tokens < 1 || heads < 1 || dim != 256 || tokens > INT32_MAX / heads)
        throw std::runtime_error("invalid keyless query routing geometry or artifact");
    route_kernel<<<(unsigned)(tokens*heads),256,0,(cudaStream_t)stream>>>(q, matrices, heads);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
