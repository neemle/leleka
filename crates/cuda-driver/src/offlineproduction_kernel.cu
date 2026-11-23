// Adapted from the pinned native operation:
// Strata 41cf05a0, src/kernels/cuda/native_bf16.cu
// SHA-256 70b44795528fb73d636be5914d60f0adaa849a48cc38f309d327a2976c3ed3da
// and exact BF16 bit expansion in bf16_bits.hpp
// SHA-256 813b51f17c5c264d642f4d77b3d6e5f35e7ea7310ba87b18b3a2a5bc9185198f.
// The native implementation is adapted from llama.cpp commit
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/mmvf.cu.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Offline regeneration source only; Cargo never compiles or links this file.
// The retained hand-written PTX is not claimed to be compiler output from this
// source. Both candidates require independent native numeric qualification.
// Frozen offline compiler profile: CUDA 13.0.88, Linux x86_64, sm_120:
// nvcc --ptx -std=c++17 -O3 -arch=sm_120 --use_fast_math --ftz=true
//      --fmad=true offlineproduction_kernel.cu -o PRIVATE_OUTPUT
// Keep generated PTX and compiler logs in an ignored/private output directory.
//
// Fixed ABI/order: weights:u64, activation:u64, output:u64, rows:u32, columns:u32.
// The safe Rust facade admits positive i32 M/N, even N, exact whole allocations,
// W4/X8/Y4 alignment, owned live handles, checked address/grid bounds and no alias.
// It chooses B in 32,64,...,256 by the first strictly smaller ceil(N/(2*B));
// ties retain the earlier B. Launch grid=(M,1,1), block=(B,1,1), no device scratch.
// This source exposes neither a host wrapper nor a production Toolkit dependency.

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

__device__ __forceinline__ float pair_sum(const uint32_t* weights2,
                                         const float2* inputs2,
                                         uint32_t columns) {
    float accumulator = 0.0f;
    for (uint32_t pair = threadIdx.x; pair < columns / 2; pair += blockDim.x) {
        const uint32_t weight = weights2[pair];
        const float2 input = inputs2[pair];
        // BF16 expansion is exact bit placement, never numeric conversion.
        const float low = __uint_as_float(weight << 16);
        const float high = __uint_as_float(weight & 0xffff0000u);
        accumulator = __fmaf_rn(low, input.x, accumulator);
        accumulator = __fmaf_rn(high, input.y, accumulator);
    }
    return accumulator;
}

__device__ __forceinline__ void initialize_partials(float* partials) {
    if (blockDim.x > 32) {
        if (threadIdx.x < 32) partials[threadIdx.x] = 0.0f;
        __syncthreads();
    }
}

__device__ __forceinline__ float block_sum(float value, float* partials) {
    value = warp_sum(value);
    if (blockDim.x > 32) {
        if ((threadIdx.x & 31) == 0) partials[threadIdx.x / 32] = value;
        __syncthreads();
        if (threadIdx.x < 32) value = warp_sum(partials[threadIdx.x]);
    }
    return value;
}

}  // namespace

extern "C" __global__ __launch_bounds__(256)
void leleka_bf16_f32_mmvf(const uint16_t* __restrict__ weights,
                         const float* __restrict__ activation,
                         float* __restrict__ output,
                         uint32_t rows, uint32_t columns) {
    // This guard is uniform for the entire CTA and precedes every memory read.
    if (blockIdx.x >= rows) return;
    __shared__ float partials[32];
    initialize_partials(partials);
    const uint16_t* row = weights + (size_t) blockIdx.x * columns;
    const auto* weights2 = reinterpret_cast<const uint32_t*>(row);
    const auto* inputs2 = reinterpret_cast<const float2*>(activation);
    const float accumulator = pair_sum(weights2, inputs2, columns);
    const float result = block_sum(accumulator, partials);
    if (threadIdx.x == 0) output[blockIdx.x] = result;
}
