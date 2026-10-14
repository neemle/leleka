// Specialized from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d,
// ggml/src/ggml-cuda/{fattn-vec.cuh,fattn-common.cuh,common.cuh}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Literal Original src/kernels/cuda/native_flash_attn.cu (the vector FlashAttention short-context kernel, F16/F16, Q24x256 /
// KV2x256, one query, scale = 1/16). Everything between the license header and the end of the kernel is verbatim except:
//   * the Strata headers (native_flash_attn.hpp, qsa.hpp) are replaced by the enumerators below;
//   * the kernel is `extern "C"` and named leleka_native_flash_attn_short; the anonymous namespace and the host launcher
//     (validate_spans + <<<24, dim3(32, 4)>>>, see native_flash_attn.rs) are not carried.
// Original build flags: --use_fast_math (native_flash_attn.cu is in CMakeLists' fast-math list); launch: grid 24,
// block (32, 4), no dynamic shared memory, grid.y = 1 (padded length 256 -> ntiles_KV = 1).
// STATUS: NOT COMPILED OR RUN (no nvcc here); executed on the host through oracle/shim (drivers/flash_attn.cpp).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstddef>
#include <cstdint>

// include/strata/kernels/qsa.hpp StepField and native_flash_attn.hpp NativeFlashAttnStatus.
enum { kStepPos = 0, kStepNKv = 1, kStepNBid = 2, kStepWidth = 3, kStepCount = 4 };
enum NativeFlashAttnStatus : int32_t {
    kNativeFlashAttnSuccess = 0,
    kNativeFlashAttnUnsupportedStep = 1,
};

template<int Width> __device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = Width / 2; offset; offset >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, offset, Width);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, offset, 32));
    return x;
}

// D=256,ncols=1,F16/F16; 128 threads, nthreads_KQ=nthreads_V=8,
// four values (float2) per load, four V columns per iteration. Padded length256
// gives ntiles_KV=ceil(256/D)=1, so the pinned launcher selects grid.y=1.
extern "C" __global__ void __launch_bounds__(128, 1) leleka_native_flash_attn_short(const float* __restrict__ q, const half* __restrict__ k,
                       const half* __restrict__ v, const int32_t* __restrict__ step,
                       int max_context, int padded_length, float scale, float* __restrict__ out, int32_t* __restrict__ status,
                       const half* __restrict__ mask) {
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int head = blockIdx.x, kv = head / 12;
    const int width = step[kStepWidth], nkv = step[kStepNKv];
    const bool valid = width >= 1 && width <= max_context && nkv == width &&
                       step[kStepPos] == width - 1 && step[kStepNBid] == width / 4;
    if (head == 0 && tid == 0)
        *status = valid ? kNativeFlashAttnSuccess : kNativeFlashAttnUnsupportedStep;
    if (!valid) {
        out[head * 256 + tid] = __int_as_float(0x7fc00000);
        out[head * 256 + tid + 128] = __int_as_float(0x7fc00000);
        return;
    }
    float2 qreg[16];
    float2 vkq[16] = {};
    __shared__ float tile[4 * 4 * 256];
    __shared__ float max_shared[32], sum_shared[32];
    float maximum = -FLT_MAX / 2.0f, sum = 0.0f;
#pragma unroll
    for (int i0 = 0; i0 < 128; i0 += 32) {
        const int i = i0 + (lane % 8) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = 2 * (i + j);
            qreg[i0 / 8 + j] = make_float2(q[head * 256 + d] * scale,
                                          q[head * 256 + d + 1] * scale);
        }
    }
    for (int base = 0; base < padded_length; base += 128) {
        float score = 0.0f, next_max = maximum;
#pragma unroll
        for (int row = 0; row < 8; ++row) {
            const int cell = base + warp * 32 + (lane & ~7) + row;
            float dot = 0.0f;
#pragma unroll
            for (int i0 = 0; i0 < 128; i0 += 32) {
                const int i = i0 + (lane % 8) * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = 2 * (i + j);
                    const float a = cell < width ? __half2float(k[(cell * 2 + kv) * 256 + d]) : 0.0f;
                    const float b = cell < width ? __half2float(k[(cell * 2 + kv) * 256 + d + 1]) : 0.0f;
                    dot += a * qreg[i0 / 8 + j].x;
                    dot += b * qreg[i0 / 8 + j].y;
                }
            }
            dot = warp_sum<8>(dot);
            dot += cell < width ? (mask ? __half2float(mask[cell]) : 0.0f) : __int_as_float(0xff800000u);
            next_max = fmaxf(next_max, dot + (3.0f * 0.6931f));
            if (lane % 8 == row) score = dot;
        }
#pragma unroll
        for (int offset = 8; offset < 32; offset <<= 1)
            next_max = fmaxf(next_max, __shfl_xor_sync(0xffffffffu, next_max, offset, 32));
        const float rescale = expf(maximum - next_max);
        maximum = next_max;
        score = expf(score - maximum);
        sum = sum * rescale + score;
        tile[tid] = score;
        __syncwarp();
#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 4) {
            const int local = warp * 32 + k0 + lane / 8, cell = base + local;
            const float weight = tile[local];
#pragma unroll
            for (int i0 = 0; i0 < 128; i0 += 32) {
                const int i = i0 + (lane % 8) * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = 2 * (i + j);
                    const float a = cell < width ? __half2float(v[(cell * 2 + kv) * 256 + d]) : 0.0f;
                    const float b = cell < width ? __half2float(v[(cell * 2 + kv) * 256 + d + 1]) : 0.0f;
                    // The pinned sm120a binary contracts the old-accumulator
                    // rescale with the FIRST addition: fma(rescale,old,round(V*w)).
                    // Later columns use fma(V,w,acc). Explicit intrinsics retain
                    // that order despite this adapter's masked-load branches.
                    if (k0 == 0) {
                        vkq[i0 / 8 + j].x = __fmaf_rn(rescale, vkq[i0 / 8 + j].x, __fmul_rn(a, weight));
                        vkq[i0 / 8 + j].y = __fmaf_rn(rescale, vkq[i0 / 8 + j].y, __fmul_rn(b, weight));
                    } else {
                        vkq[i0 / 8 + j].x = __fmaf_rn(a, weight, vkq[i0 / 8 + j].x);
                        vkq[i0 / 8 + j].y = __fmaf_rn(b, weight, vkq[i0 / 8 + j].y);
                    }
                }
            }
        }
    }
    if (warp == 0) { max_shared[lane] = -FLT_MAX / 2.0f; sum_shared[lane] = 0.0f; }
    __syncthreads();
    if (lane == 0) max_shared[warp] = maximum;
    __syncthreads();
    const float global_max = warp_max(max_shared[lane]);
    const float rescale = expf(maximum - global_max);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        vkq[i].x = __fmul_rn(vkq[i].x, rescale);
        vkq[i].y = __fmul_rn(vkq[i].y, rescale);
    }
#pragma unroll
    for (int i0 = 0; i0 < 128; i0 += 32) {
        const int start = warp * 4 * 256 + (lane / 8) * 256 + 2 * (i0 + (lane % 8) * 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            tile[start + 2 * j] = vkq[i0 / 8 + j].x;
            tile[start + 2 * j + 1] = vkq[i0 / 8 + j].y;
        }
    }
    sum *= rescale;
    sum = warp_sum<32>(sum);
    if (lane == 0) sum_shared[warp] = sum;
    __syncthreads();
    sum = warp_sum<32>(sum_shared[lane]);
#pragma unroll
    for (int i0 = 0; i0 < 256; i0 += 128) {
        float result = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int group = 0; group < 4; ++group)
                result += tile[w * 4 * 256 + group * 256 + i0 + tid];
        }
        out[head * 256 + i0 + tid] = result / sum;
    }
}
