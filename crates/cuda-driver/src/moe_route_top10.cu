// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// Source snapshot: native_router.cu at b72b060d5dcea5efe202e1d34650de22de926cca
// SHA-256: 006cde3fa5bcdb721c8e8d8a7bdc1094b1d2ff09ec7bdc9b3a1855e494d8d39e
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
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    }
    return value;
}

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    }
    return value;
}
} // namespace

// Fixed ABI: [512 f32 logits, 10 i32 IDs, 10 f32 weights]. Launch exactly
// grid=(1,1,1), block=(32,8,1), dynamic shared memory=0. The inactive seven
// warps return; the active warp has no inter-warp dependency, so no block-wide
// barrier is used (a barrier after those returns would be invalid).
extern "C" __global__
void leleka_moe_route_top10(const float *__restrict__ logits,
                            int32_t *__restrict__ ids,
                            float *__restrict__ weights) {
    if (threadIdx.y != 0) {
        return;
    }

    const int lane = static_cast<int>(threadIdx.x);
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = logits[lane + i * 32];
    }

    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        maximum = fmaxf(maximum, values[i]);
    }
    maximum = warp_max(maximum);

    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) {
            values[i] = -FLT_MAX;
        }
    }

    float selected = 0.0f;
    float selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) {
                best = values[i];
                expert = lane + i * 32;
            }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) {
                best = other;
                expert = other_id;
            }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Preserve the source's per-winning-lane accumulation in rank order.
            selected_sum += best;
        }
        if (rank == lane) {
            selected = best;
        }
    }

    selected_sum = fmaxf(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) {
        weights[lane] = selected * inverse_selected_sum;
    }
}
