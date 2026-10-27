// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h. See docs/native-mmvq.md for exact scope.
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

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
constexpr int QUANT_THREADS = 256;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q20Block {
    half d;
    uint8_t qs[16];
};
struct Q3KBlock {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q40Block {
    half d;
    uint8_t qs[16];
};
struct Q50Block {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct IQ4NLBlock {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 &&
              offsetof(Q50Block, qh) == 2 && offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, WARP));
    }
    return x;
}

__global__ __launch_bounds__(QUANT_THREADS, 1) void native_quantize_q8_1_kernel(const float* __restrict__ x,
                                           Q81Block* __restrict__ y, int n_in) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606: q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__device__ __forceinline__ float q5_q8_dot(const Q5KBlock* __restrict__ bq5,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int vl[2];
    int vh[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q5_q8_dot_impl(vl, vh, u, sc, m, bq5->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__global__ __launch_bounds__(WARPS * WARP, 1) void native_q5_k_mmvq_kernel(const Q5KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.
// The weight block is only 2-byte aligned, so qs is intentionally loaded as
// int16_t, unlike the naturally 4-byte aligned activation codes.
__device__ __forceinline__ float q2_q8_dot(const Q20Block* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const float d2 = w->d;
    const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
    const Q81Block* chunk = x + iqs;
    const int* q8 = reinterpret_cast<const int*>(chunk->qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = q8[j * 2];
        const int v = q8[j * 2 + 1];
        const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
        const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = STRATA_DP4A(u, qx, sumi);
        sumi = STRATA_DP4A(v, qy, sumi);
    }
    const float d8 = __low2float(chunk->ds);
    return d2 * d8 * sumi;
}

// Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration.
// Preserve the same outer accumulation and cross-warp reduction as the oracle.
template<bool SmallK>
__global__ __launch_bounds__(WARPS * WARP, 1) void native_q2_0_mmvq_kernel(const Q20Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Q3_K's 110-byte stride gives alternate blocks only two-byte alignment.
// Preserve the pinned helper's pair of 16-bit loads and little-endian combine.
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __forceinline__ float q3_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const uint8_t* __restrict__ scales,
                                              int scale_offset, float d3,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % 8;
        const int sc_shift_low = 4 * (isc / 8);
        const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xf;
        const int isc_high = isc % 4;
        const int sc_shift_high = 2 * (isc / 4);
        const int sc_high = ((scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = __vsubss4(vil, vih);
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d3 * sumf;
}

__device__ __forceinline__ float q3_q8_dot(const Q3KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = w->d;
    const int vl = load_int_b2(w->qs, iqs);
    const int vh = ~load_int_b2(w->hmask, iqs % 8) >> bq8_offset;
    int u[4];
    float d8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + i].ds);
    }
    return q3_q8_dot_impl(vl, vh, u, w->scales, scale_offset, d, d8);
}

// Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration.
template<bool SmallK>
__global__ __launch_bounds__(WARPS * WARP, 1) void native_q3_k_mmvq_kernel(const Q3KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The pinned nonlinear IQ4 codebook and its CUDA two-stage byte lookup. The
// explicit alignment satisfies the four 32-bit table loads; values are unchanged.
__device__ __align__(4) int8_t iq4nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock,
// computes integer dot products, applies signed scale in the integer domain,
// then multiplies the two half scales and integer sum in the original order.
__device__ __forceinline__ float iq4_xs_q8_dot(const IQ4XSBlock* __restrict__ w,
                                              const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        const int2 v = iq4_table_lookup(aux_q4);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = STRATA_DP4A(v.x, u0, sumi);
        sumi = STRATA_DP4A(v.y, u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                   (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(w->d) * __low2float(x[iqs / 4].ds);
    return d * sumi;
}

// IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4,16 blocks per iteration.
template<bool SmallK>
__global__ __launch_bounds__(WARPS * WARP, 1) void native_iq4_xs_mmvq_kernel(const IQ4XSBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q4_q8_dot_impl(
    const int* __restrict__ v, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm4,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float q4_q8_dot(const Q4KBlock* __restrict__ bq4,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q4_q8_dot_impl(v, u, sc, m, bq4->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__global__ __launch_bounds__(WARPS * WARP, 1) void native_q4_k_mmvq_kernel(const Q4KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
__device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const int8_t* __restrict__ scales,
                                              float d, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

__device__ __forceinline__ float q6_q8_dot(const Q6KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}

// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.
template<bool SmallK>
__global__ __launch_bounds__(WARPS * WARP, 1) void native_q6_k_mmvq_kernel(const Q6KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the original-input sum stored in Q8_1, exactly
// as the pinned CUDA dot does; a signed-integer code substitution would differ.
__device__ __forceinline__ float small_q8_dot(const Q40Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = STRATA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = STRATA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 4 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q50Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2(w->qs, iqs + i);
        const int vh = load_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = STRATA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = STRATA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 8 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q80Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = STRATA_DP4A(v, u, sumi);
    }
    const float d0 = w->d;
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

__device__ __forceinline__ float small_q8_dot(const IQ4NLBlock* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        sumi = STRATA_DP4A(v.x, q8[i], sumi);
        sumi = STRATA_DP4A(v.y, q8[i + 4], sumi);
    }
    const float d = __half2float(w->d) * __low2float(x->ds);
    return d * sumi;
}

// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.
template<typename Weight, int Qi, bool SmallK>
__global__ __launch_bounds__(WARPS * WARP, 1) void native_small_mmvq_kernel(const Weight* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// ============================ plan v0.3 P3: ncols = 2..8 (speculative verify, small batches) ============================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by bench/micro/native_mmvq_multi.cpp). The ncols = 1 kernels are untouched.
constexpr int MAX_NCOLS = 8;

// Each format splits its dot product into `load` (everything that depends only on the weight block: codes,
// unpacked scales, block scale) and `apply` (the activation loads and the original *_impl expression). `load` runs
// once per (row, block) and `apply` once per column, so adding columns adds only activation work. `apply` calls
// the same impl functions, in the same order, with the same values as the ncols = 1 dot, which is what keeps
// every column bitwise equal to it.
struct Q5KTraits {
    using Block = Q5KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q5_q8_dot_impl(r.vl, r.vh, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q4_q8_dot_impl(r.v, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    __device__ static int kqs(int tid) { return tid % 2; }
    struct W { int qx[4], qy[4]; float d2; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
            const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const Q81Block* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = STRATA_DP4A(q8[j * 2], r.qx[j], sumi);
            sumi = STRATA_DP4A(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = __low2float(chunk->ds);
        return r.d2 * d8 * sumi;
    }
};
struct Q3KTraits {
    using Block = Q3KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    __device__ static int kqs(int tid) { return tid % 16; }
    struct W { int vl, vh; float d; const uint8_t* scales; int scale_offset, bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = w->d;
        r.vl = load_int_b2(w->qs, iqs);
        r.vh = ~load_int_b2(w->hmask, iqs % 8) >> r.bq8_offset;
        r.scales = w->scales;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        return q3_q8_dot_impl(r.vl, r.vh, u, r.scales, r.scale_offset, r.d, d8);
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh; float d; const int8_t* scales; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.scales = w->scales + scale_offset;
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_impl(r.vl, r.vh, u, r.scales, r.d, d8);
    }
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
            sumi = STRATA_DP4A(r.v[j].x, u0, sumi);
            sumi = STRATA_DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(x[iqs / 4].ds);
        return d * sumi;
    }
};
// The four 32-element formats: `load` keeps the block pointer (their decode is a few integer ops) and `apply` is
// the unchanged small_q8_dot. Their per-column cost is small; the win above is for the K and IQ formats.
template<typename Weight, int Qi>
struct SmallTraits {
    using Block = Weight;
    static constexpr int DIV = 32, T = Qi / 2, KBY = 1, BPI = 2 * WARPS * WARP / Qi;
    __device__ static int kqs(int tid) { return 2 * (tid % (Qi / 2)); }
    struct W { const Weight* w; };
    __device__ static W load(const Block* __restrict__ w, int) { return W{w}; }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int k) { return small_q8_dot(r.w, x, k); }
};

// NW warps per block and ROWS rows per block. The EXACT layout (NW = 4, ROWS = 1, or 4 for small K) is the
// ncols = 1 layout and keeps every column bitwise equal to a single-column call. The UPSTREAM layout is
// llama.cpp's generic multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows per block): faster,
// equal to ncols = 1 only to float rounding (the cross-warp reduction groups partial sums differently).


extern "C" __global__ __launch_bounds__(QUANT_THREADS, 1) void head_quant(const float* __restrict__ x,
                                           Q81Block* __restrict__ y, int n_in) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606: q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n2_s0(const Q40Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = false ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / 4;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (4 / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (4 / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n2_s1(const Q40Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = true ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / 4;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (4 / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (4 / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t2_large(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][1] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t2_small(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][4] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t2_upstream(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][2] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t3_large(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][1] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t3_small(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][4] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t3_upstream(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][2] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t4_large(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][1] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t4_small(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][4] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t4_upstream(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][2] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t5_large(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][1] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t5_small(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][4] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n2_t5_upstream(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][2] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][5][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t6_large(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][1] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t6_small(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][4] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n2_t6_upstream(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][2] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][6][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t7_large(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][1] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t7_small(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][4] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n2_t7_upstream(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][2] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][7][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t8_large(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][1] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n2_t8_small(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][4] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n2_t8_upstream(const typename SmallTraits<Q40Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q40Block, 4>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q40Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][2] = {};
    for (int kbx = tid / SmallTraits<Q40Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q40Block, 4>::KBY;
        const int kqs = SmallTraits<Q40Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q40Block, 4>::W wv = SmallTraits<Q40Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q40Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][8][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n6_s0(const Q50Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = false ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / 4;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (4 / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (4 / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n6_s1(const Q50Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = true ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / 4;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (4 / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (4 / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t2_large(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][1] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t2_small(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][4] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t2_upstream(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][2] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t3_large(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][1] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t3_small(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][4] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t3_upstream(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][2] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t4_large(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][1] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t4_small(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][4] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t4_upstream(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][2] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t5_large(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][1] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t5_small(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][4] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n6_t5_upstream(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][2] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][5][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t6_large(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][1] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t6_small(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][4] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n6_t6_upstream(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][2] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][6][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t7_large(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][1] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t7_small(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][4] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n6_t7_upstream(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][2] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][7][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t8_large(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][1] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n6_t8_small(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][4] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n6_t8_upstream(const typename SmallTraits<Q50Block, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q50Block, 4>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q50Block, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][2] = {};
    for (int kbx = tid / SmallTraits<Q50Block, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q50Block, 4>::KBY;
        const int kqs = SmallTraits<Q50Block, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q50Block, 4>::W wv = SmallTraits<Q50Block, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q50Block, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][8][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n8_s0(const Q80Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = false ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / 8;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (8 / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (8 / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n8_s1(const Q80Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = true ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / 8;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (8 / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (8 / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t2_large(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][1] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t2_small(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][4] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t2_upstream(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][2] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t3_large(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][1] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t3_small(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][4] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t3_upstream(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][2] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t4_large(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][1] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t4_small(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][4] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t4_upstream(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][2] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t5_large(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][1] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t5_small(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][4] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n8_t5_upstream(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][2] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][5][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t6_large(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][1] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t6_small(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][4] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n8_t6_upstream(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][2] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][6][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t7_large(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][1] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t7_small(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][4] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n8_t7_upstream(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][2] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][7][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t8_large(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][1] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n8_t8_small(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][4] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n8_t8_upstream(const typename SmallTraits<Q80Block, 8>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<Q80Block, 8>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<Q80Block, 8>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][2] = {};
    for (int kbx = tid / SmallTraits<Q80Block, 8>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<Q80Block, 8>::KBY;
        const int kqs = SmallTraits<Q80Block, 8>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<Q80Block, 8>::W wv = SmallTraits<Q80Block, 8>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<Q80Block, 8>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][8][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n20_s0(const IQ4NLBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = false ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / 4;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (4 / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (4 / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n20_s1(const IQ4NLBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = true ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / 4;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (4 / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (4 / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t2_large(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][1] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t2_small(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][4] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t2_upstream(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][2] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t3_large(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][1] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t3_small(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][4] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t3_upstream(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][2] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t4_large(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][1] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t4_small(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][4] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t4_upstream(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][2] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t5_large(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][1] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t5_small(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][4] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n20_t5_upstream(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][2] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][5][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t6_large(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][1] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t6_small(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][4] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n20_t6_upstream(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][2] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][6][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t7_large(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][1] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t7_small(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][4] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n20_t7_upstream(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][2] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][7][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t8_large(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][1] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n20_t8_small(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][4] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n20_t8_upstream(const typename SmallTraits<IQ4NLBlock, 4>::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = SmallTraits<IQ4NLBlock, 4>::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / SmallTraits<IQ4NLBlock, 4>::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][2] = {};
    for (int kbx = tid / SmallTraits<IQ4NLBlock, 4>::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * SmallTraits<IQ4NLBlock, 4>::KBY;
        const int kqs = SmallTraits<IQ4NLBlock, 4>::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename SmallTraits<IQ4NLBlock, 4>::W wv = SmallTraits<IQ4NLBlock, 4>::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += SmallTraits<IQ4NLBlock, 4>::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][8][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n11_s0(const Q3KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = false ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n11_s1(const Q3KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = true ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t2_large(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][1] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t2_small(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][4] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t2_upstream(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][2] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t3_large(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][1] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t3_small(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][4] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t3_upstream(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][2] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t4_large(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][1] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t4_small(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][4] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t4_upstream(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][2] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t5_large(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][1] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t5_small(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][4] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n11_t5_upstream(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][2] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][5][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t6_large(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][1] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t6_small(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][4] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n11_t6_upstream(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][2] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][6][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t7_large(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][1] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t7_small(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][4] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n11_t7_upstream(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][2] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][7][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t8_large(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][1] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n11_t8_small(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][4] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n11_t8_upstream(const typename Q3KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q3KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q3KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][2] = {};
    for (int kbx = tid / Q3KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q3KTraits::KBY;
        const int kqs = Q3KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q3KTraits::W wv = Q3KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q3KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][8][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n12_s0(const Q4KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = false ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n12_s1(const Q4KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = true ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t2_large(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][1] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t2_small(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][4] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t2_upstream(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][2] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t3_large(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][1] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t3_small(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][4] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t3_upstream(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][2] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t4_large(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][1] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t4_small(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][4] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t4_upstream(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][2] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t5_large(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][1] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t5_small(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][4] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n12_t5_upstream(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][2] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][5][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t6_large(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][1] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t6_small(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][4] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n12_t6_upstream(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][2] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][6][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t7_large(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][1] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t7_small(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][4] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n12_t7_upstream(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][2] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][7][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t8_large(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][1] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n12_t8_small(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][4] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n12_t8_upstream(const typename Q4KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q4KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q4KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][2] = {};
    for (int kbx = tid / Q4KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q4KTraits::KBY;
        const int kqs = Q4KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q4KTraits::W wv = Q4KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q4KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][8][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n13_s0(const Q5KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = false ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n13_s1(const Q5KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = true ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t2_large(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][1] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t2_small(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][4] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t2_upstream(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][2] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t3_large(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][1] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t3_small(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][4] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t3_upstream(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][2] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t4_large(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][1] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t4_small(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][4] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t4_upstream(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][2] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t5_large(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][1] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t5_small(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][4] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n13_t5_upstream(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][2] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][5][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t6_large(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][1] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t6_small(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][4] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n13_t6_upstream(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][2] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][6][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t7_large(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][1] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t7_small(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][4] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n13_t7_upstream(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][2] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][7][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t8_large(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][1] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n13_t8_small(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][4] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n13_t8_upstream(const typename Q5KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q5KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q5KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][2] = {};
    for (int kbx = tid / Q5KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q5KTraits::KBY;
        const int kqs = Q5KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q5KTraits::W wv = Q5KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q5KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][8][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n14_s0(const Q6KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = false ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n14_s1(const Q6KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = true ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t2_large(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][1] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t2_small(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][4] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t2_upstream(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][2] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t3_large(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][1] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t3_small(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][4] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t3_upstream(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][2] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t4_large(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][1] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t4_small(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][4] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t4_upstream(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][2] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t5_large(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][1] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t5_small(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][4] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n14_t5_upstream(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][2] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][5][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t6_large(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][1] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t6_small(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][4] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n14_t6_upstream(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][2] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][6][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t7_large(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][1] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t7_small(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][4] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n14_t7_upstream(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][2] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][7][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t8_large(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][1] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n14_t8_small(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][4] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n14_t8_upstream(const typename Q6KTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q6KTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q6KTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][2] = {};
    for (int kbx = tid / Q6KTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q6KTraits::KBY;
        const int kqs = Q6KTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q6KTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][8][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n23_s0(const IQ4XSBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = false ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n23_s1(const IQ4XSBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = true ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t2_large(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][1] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t2_small(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][4] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t2_upstream(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][2] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t3_large(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][1] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t3_small(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][4] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t3_upstream(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][2] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t4_large(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][1] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t4_small(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][4] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t4_upstream(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][2] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t5_large(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][1] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t5_small(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][4] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n23_t5_upstream(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][2] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][5][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t6_large(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][1] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t6_small(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][4] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n23_t6_upstream(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][2] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][6][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t7_large(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][1] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t7_small(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][4] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n23_t7_upstream(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][2] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][7][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t8_large(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][1] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n23_t8_small(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][4] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n23_t8_upstream(const typename IQ4XSTraits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = IQ4XSTraits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / IQ4XSTraits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][2] = {};
    for (int kbx = tid / IQ4XSTraits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * IQ4XSTraits::KBY;
        const int kqs = IQ4XSTraits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename IQ4XSTraits::W wv = IQ4XSTraits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += IQ4XSTraits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][8][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n42_s0(const Q20Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = false ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(WARPS * WARP, 1) void head_n42_s1(const Q20Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = true ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t2_large(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][1] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t2_small(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][4] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t2_upstream(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[2][2] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 2; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][2][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t3_large(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][1] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t3_small(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][4] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t3_upstream(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[3][2] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 3; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][3][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t4_large(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][1] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t4_small(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][4] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t4_upstream(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[4][2] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 4; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][4][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t5_large(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][1] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t5_small(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][4] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][5][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n42_t5_upstream(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[5][2] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 5; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][5][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t6_large(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][1] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t6_small(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][4] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][6][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n42_t6_upstream(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[6][2] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 6; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][6][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 6; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t7_large(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][1] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t7_small(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][4] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][7][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n42_t7_upstream(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[7][2] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 7; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][7][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 7; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t8_large(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 1 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][1] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 1; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 1; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 1; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(4 * WARP, 1) void head_n42_t8_small(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 4 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 4 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][4] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[4 - 1 > 0 ? 4 - 1 : 1][8][4][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int l = 0; l < 4 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(2 * WARP, 1) void head_n42_t8_upstream(const typename Q20Traits::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = Q20Traits::BPI * 2 / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = 2 * int(blockIdx.x);
    const int blocks_per_row = n_in / Q20Traits::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[8][2] = {};
    for (int kbx = tid / Q20Traits::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * Q20Traits::KBY;
        const int kqs = Q20Traits::kqs(tid);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename Q20Traits::W wv = Q20Traits::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < 8; ++j)                         // then per column
                    tmp[j][i] += Q20Traits::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[2 - 1 > 0 ? 2 - 1 : 1][8][2][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 0; l < 2 - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

} // namespace
} // namespace strata::kernels
