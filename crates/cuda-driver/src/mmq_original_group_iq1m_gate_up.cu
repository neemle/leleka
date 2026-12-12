// The grouped prompt Gate/Up projection of the IQ1_M experts of the GSQ-RCO Qwen4 files (layer 1).  IQ1_M has no ggml
// MMQ, as the other low-bit formats of those files have: llama.cpp runs it as a dequantized half matrix times half
// activations with float accumulation, and so does this kernel, one expert after the other and without tensor cores.
// Speed is not a goal (one layer of forty); the decode is ggml's dequantize_iq1_m, the order of the sums is not.
//
// One expert's matrix is `rows` rows of `columns` values, Gate rows then Up rows, in blocks of 256 values of 56 bytes;
// the staged experts follow one another.  Column c of the pair list is the activation row row_ids[c] of x, and expert e
// owns the columns bounds[e] .. bounds[e + 1]; the product of pair c lands in out[c * rows .. (c + 1) * rows].
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include <cuda_fp16.h>
#include <stdint.h>

#define TILE_ROWS 16
#define TILE_COLUMNS 16
#define BLOCK_VALUES 256
#define THREADS 256

// One value, rounded to half as the dequantized matrix of llama.cpp is.
static __device__ __forceinline__ float rounded(float v) {
    return __half2float(__float2half_rn(v));
}

// The 32 values `32 * ib .. 32 * ib + 31` of one block, as ggml's dequantize_iq1_m decodes them.
static __device__ __forceinline__ void decode_group(const block_iq1_m * block, const int ib, float * dst) {
    const uint16_t * sc = (const uint16_t *) block->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    for (int il = 0; il < 4; ++il) {
        const int ib16 = 2 * ib + il / 2;
        const float d = (float) scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
        const float delta = block->qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
        uint32_t grid32[2];
        const int8_t * q = (const int8_t *) grid32;
        grid32[0] = iq1s_grid_gpu[block->qs[4 * ib + il] | (((block->qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
        grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
        grid32[0] &= 0x0f0f0f0f;
        for (int j = 0; j < 8; ++j) {
            dst[8 * il + j] = rounded(d * (q[j] + delta));
        }
    }
}

extern "C" __global__ void __launch_bounds__(THREADS) leleka_iq1m_group_gate_up(
        const block_iq1_m * __restrict__ weights, const float * __restrict__ x, const int32_t * __restrict__ row_ids,
        const int32_t * __restrict__ bounds, float * __restrict__ out, const int rows, const int columns,
        const int experts) {
    const int expert = blockIdx.z;
    if (expert >= experts) {
        return;
    }
    const int first = bounds[expert];
    const int count = bounds[expert + 1] - first;
    const int tile_first = blockIdx.y * TILE_COLUMNS;
    if (tile_first >= count) {
        return;
    }
    __shared__ float w_tile[TILE_ROWS][BLOCK_VALUES + 1];
    __shared__ float x_tile[TILE_COLUMNS][BLOCK_VALUES + 1];
    const int blocks_per_row = columns / BLOCK_VALUES;
    const int t = threadIdx.x;
    const int row0 = blockIdx.x * TILE_ROWS;
    const block_iq1_m * matrix = weights + (size_t) expert * rows * blocks_per_row;
    float acc = 0.0f;
    for (int kb = 0; kb < blocks_per_row; ++kb) {
        // 16 rows of 8 groups of 32 values, one group a thread of the first half
        if (t < TILE_ROWS * 8) {
            const int wr = t / 8;
            const int ib = t % 8;
            decode_group(matrix + (size_t) (row0 + wr) * blocks_per_row + kb, ib, &w_tile[wr][32 * ib]);
        }
        // 16 columns of 16 groups of 16 values, one group a thread
        const int xc = t / 16;
        const int xk = (t % 16) * 16;
        const bool live = tile_first + xc < count;
        const float * source = x + (size_t) row_ids[first + (live ? tile_first + xc : 0)] * columns + kb * BLOCK_VALUES + xk;
        for (int j = 0; j < 16; ++j) {
            x_tile[xc][xk + j] = live ? rounded(source[j]) : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < BLOCK_VALUES; ++k) {
            acc += w_tile[t / TILE_COLUMNS][k] * x_tile[t % TILE_COLUMNS][k];
        }
        __syncthreads();
    }
    if (tile_first + t % TILE_COLUMNS < count) {
        out[(size_t) (first + tile_first + t % TILE_COLUMNS) * rows + row0 + t / TILE_COLUMNS] = acc;
    }
}
