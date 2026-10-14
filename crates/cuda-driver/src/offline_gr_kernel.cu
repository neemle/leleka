// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{norm.cu,common.cuh}. Scope: contiguous weighted F32 RMSNorm.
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

// Fixed GR assets derived from these pinned imported sources:
// native_gr_norm.cu SHA256 494cb16ddcaf345972c1c05c406e2f4377733975ae35bfe0587bfe91bb75b228
// native_gr_postops.cu SHA256 8c10274e8693bf8c3ddc85073731841d62a8467308f5a29ed3b07e441f63ca28
// This is candidate regeneration source, never the independent native oracle.
// Offline only: nvcc --ptx -std=c++17 -O3 -arch=sm_120 --use_fast_math
//   --ftz=true --fmad=true offline_gr_kernel.cu -o PRIVATE_OUTPUT
// Cargo neither compiles nor links this file; no Toolkit serving dependency.
// Fixed topology N2560/HC4/H320. Norm grid4/block1024; other entries block256.
// All pointers are aligned4, exact owned extents; no output/input overlap except
// exact residual/output alias for inject. Runtime stage must validate finite
// inputs/intermediates/candidates before publishing. Only source-defined
// sigmoid/SiLU exp and denominator saturation may be +Inf. No status ABI.
// No asset is admitted solely by this source or its generated PTX.
// Failure-only canonical qNaN guards keep invalid intermediates from being
// hidden in finite outputs; the stage rejects all candidates atomically.

#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr unsigned N = 2560, HC = 4, H = 320;
// Private fixed storage: no symbol lookup/write API. Volatile prevents literal
// reciprocal folding; original d080 SASS converts actual runtime ncols first.
__device__ const volatile int leleka_gr_norm_columns = 2560;

__device__ __forceinline__ float finite_candidate(float value) {
    return (__float_as_uint(value) & 0x7f800000u) == 0x7f800000u
        ? __uint_as_float(0x7fc00000u) : value;
}
__device__ __forceinline__ float positive_candidate(float value) {
    value = finite_candidate(value);
    return value > 0.0f ? value : __uint_as_float(0x7fc00000u);
}
__device__ __forceinline__ float checked_exp(float value) {
    // A finite source operand can legitimately saturate __expf (including
    // its internal log2(e) scaling) to +Inf or +0. Preserve that native result.
    // Raw nonfinite operands still become qNaN before the original operation.
    const float result = __expf(finite_candidate(value));
    return result >= 0.0f ? result : __uint_as_float(0x7fc00000u);
}
__device__ __forceinline__ float exp_denominator(float value) {
    const float denominator = __fadd_rn(1.0f, checked_exp(-value));
    // +Inf is a defined native sigmoid/SiLU denominator, producing signed zero.
    return denominator > 0.0f ? denominator : __uint_as_float(0x7fc00000u);
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value = finite_candidate(value + __shfl_xor_sync(0xffffffffu, value, offset, 32));
    return value;
}
__device__ __forceinline__ float sigmoid(float value) {
    return finite_candidate(__fdividef(1.0f, exp_denominator(finite_candidate(value))));
}
__device__ __forceinline__ float scale_zero_bias(float value, float scale) {
    return finite_candidate(__fmaf_rn(scale, finite_candidate(value), 0.0f));
}
__device__ __forceinline__ float norm_sum(const float* input, float* sums) {
    float partial = 0.0f;
    for (unsigned col = threadIdx.x; col < N; col += 1024) {
        const float value = finite_candidate(input[col]);
        // Native partial += value*value contracts under the frozen fmad=true.
        partial = finite_candidate(__fmaf_rn(value, value, partial));
    }
    partial = warp_sum(partial);
    const unsigned lane = threadIdx.x & 31;
    if (lane == 0) sums[threadIdx.x / 32] = partial;
    __syncthreads();
    // Every warp performs the final XOR tree, exactly as the pinned norm.
    return warp_sum(finite_candidate(sums[lane]));
}
template<bool Fused>
__device__ __forceinline__ void gate_mean(const float* xn, const float* gates,
                                         float* products, float* mixed) {
    const unsigned d = blockIdx.x * 256 + threadIdx.x;
    if (d >= N) return;
    float sum = 0.0f;
#pragma unroll
    for (unsigned c = 0; c < HC; ++c) {
        const unsigned i = c * N + d;
        const float x = finite_candidate(xn[i]), weight = sigmoid(gates[i]);
        const float product = finite_candidate(__fmul_rn(x, weight));
        products[i] = product;
        if constexpr (Fused) sum = finite_candidate(__fmaf_rn(x, weight, sum));
        else sum = c == 0 ? product : finite_candidate(__fadd_rn(sum, product));
    }
    if constexpr (Fused) mixed[d] = finite_candidate(__fmul_rn(0.25f, sum));
    else mixed[d] = scale_zero_bias(sum, 0.25f);
}
}  // namespace

// ABI: residual:u64,gamma:u64,output:u64,epsilon:f32; grid4/block1024.
extern "C" __global__ __launch_bounds__(1024)
void leleka_gr_norm_f32(const float* __restrict__ residual,
                        const float* __restrict__ gamma,
                        float* __restrict__ output, float epsilon) {
    if (blockIdx.x >= HC || blockDim.x != 1024) return;
    __shared__ float sums[32];
    const unsigned row = blockIdx.x * N;
    const float total = norm_sum(residual + row, sums);
    const float mean = finite_candidate(__fdividef(total, float(N)));
    epsilon = finite_candidate(epsilon);
    if (epsilon < 0.0f) epsilon = __uint_as_float(0x7fc00000u);
    const int columns = leleka_gr_norm_columns;
    float reciprocal;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(reciprocal) : "f"(float(columns)));
    const float guarded_total = isfinite(mean) ? total : __uint_as_float(0x7fc00000u);
    float fused_denominator;
    asm volatile("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(fused_denominator)
        : "f"(guarded_total), "f"(reciprocal), "f"(epsilon));
    const float denominator = positive_candidate(fused_denominator);
    const float scale = finite_candidate(rsqrtf(denominator));
    for (unsigned col = threadIdx.x; col < N; col += 1024) {
        const unsigned i = row + col;
        const float scaled = finite_candidate(__fmul_rn(scale, finite_candidate(residual[i])));
        output[i] = finite_candidate(__fmul_rn(scaled, finite_candidate(gamma[i])));
    }
}
// ABI: down:u64,output:u64; grid2/block256; HC division inside SiLU.
extern "C" __global__ __launch_bounds__(256)
void leleka_gr_down_silu_hc_f32(const float* __restrict__ down,
                               float* __restrict__ output) {
    const unsigned i = blockIdx.x * 256 + threadIdx.x;
    if (i >= H) return;
    const float x = scale_zero_bias(down[i], 0.25f);
    output[i] = finite_candidate(__fdividef(x, exp_denominator(x)));
}
// ABI for both gate variants: xn:u64,gates:u64,products:u64,mixed:u64.
// grid10/block256; four ascending stream products and source-specific sums.
extern "C" __global__ __launch_bounds__(256)
void leleka_gr_gate_mean_layer_fused_f32(const float* __restrict__ xn,
                                        const float* __restrict__ gates,
                                        float* __restrict__ products,
                                        float* __restrict__ mixed) {
    gate_mean<true>(xn, gates, products, mixed);
}
extern "C" __global__ __launch_bounds__(256)
void leleka_gr_gate_mean_final_unfused_f32(const float* __restrict__ xn,
                                          const float* __restrict__ gates,
                                          float* __restrict__ products,
                                          float* __restrict__ mixed) {
    gate_mean<false>(xn, gates, products, mixed);
}
// ABI: residual:u64,block_output:u64,inject:u64,output:u64; grid40/block256.
// residual/output intentionally lack restrict: exact same-element alias allowed.
extern "C" __global__ __launch_bounds__(256)
void leleka_gr_inject_residual_f32(const float* residual,
                                  const float* __restrict__ block_output,
                                  const float* __restrict__ inject,
                                  float* output) {
    const unsigned i = blockIdx.x * 256 + threadIdx.x;
    if (i >= HC * N) return;
    const unsigned c = i / N, d = i % N;
    const float scaled = scale_zero_bias(inject[c], 0.25f);
    const float weight = scale_zero_bias(sigmoid(scaled), 2.0f);
    output[i] = finite_candidate(__fmaf_rn(finite_candidate(block_output[d]), weight,
                                         finite_candidate(residual[i])));
}
