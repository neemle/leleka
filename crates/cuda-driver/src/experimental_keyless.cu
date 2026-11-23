// Offline compilation source; not a runtime/toolkit dependency.
// EXPERIMENTAL keyless query routing (`STRATA_KEYLESS_ROUTING`, charter G7 / STRA-11): each query head's 256-wide
// query is multiplied in place by that head's explicit 256x256 routing matrix (output-major rows), so attention
// scores can be taken against the rotated V cache and no K is stored. The pretrained-model retrofit FAILED its
// model-quality gate (docs/keyless-runtime.md): this is an unqualified experiment, off by default, and the driver
// refuses the program without an explicit ExperimentalOptIn (experimental.rs).
//
// LITERAL PORT of Strata 41cf05a0, src/kernels/cuda/keyless.cu: the kernel BODY is byte-identical to the Original's
// (experimental_attn.rs::literal_bodies_match_the_original). Edits: `__global__ route_kernel` became the
// `__device__ route_kernel_body` function called by the `extern "C" __global__` entry; the host wrapper
// `keyless_route_query` (argument checks and launch geometry) is Rust.
//
// Entry (grid / block): leleka_keyless_route_query  tokens * heads / 256
//
// STATUS: NOT COMPILED OR RUN (no nvcc here). PTX pin is zero until Root freezes it. Intended offline compile:
// nvcc 12.8.93 -ptx -O3 -arch=sm_120, precise math (the Original builds keyless.cu with default flags).
#include <cstddef>
#include <cstdint>

namespace {

__device__ __forceinline__ void route_kernel_body(float* q, const float* matrices, int heads) {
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

}  // namespace

extern "C" __global__ void __launch_bounds__(256) leleka_keyless_route_query(float* q, const float* matrices, int heads) {
    route_kernel_body(q, matrices, heads);
}
