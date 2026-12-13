// The grouped prompt MMQ of trellis routed experts (a bank of weight files kept as their codes, row by row): the
// pinned llama.cpp 3cf03257 IQ3_S mul_mat_q and stream-k fixup templates with ONE step replaced, the x tile load. The
// multiply, the write-back and the stream-k partitioning are the unchanged template bodies; the tile the loader writes
// is the IQ3_S tile (256 int8 per row and one f32 scale per 32 values). No f32 weight matrix exists at any point.
// A module of its own, so no other sealed image changes. Its kernels carry the IQ3_S symbol names.
// Build: nvcc -ptx -O3 -arch=sm_120 -std=c++17 --use_fast_math --extended-lambda, then seal the bytes in
// mmq/resident/original_group/trellis_module.rs.
#include "mmq.cuh"
#include "trellis_rows.cuh"
static_assert(int(GGML_TYPE_IQ3_S) == 21);

// x is the tile's weights as one array of rows of `stride` blocks; block b is column b % stride of row b / stride.
// Thread mapping as in the IQ3_S loader: 8 threads of a row cover one block, thread s the weights 32s .. 32s + 31,
// which start at code word 3s. Their last states reach into word 3s + 3, the first word of the next thread; it comes
// over by a warp shuffle (thread 7 takes it from thread 0, which is the wrap).
template <int J, bool fallback>
static __device__ __forceinline__ void trellis_load_tiles(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int threads     = ggml_cuda_mmq_get_nthreads(GGML_TYPE_IQ3_S, J, fallback);
    constexpr int nwarps      = threads / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(GGML_TYPE_IQ3_S, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(GGML_TYPE_IQ3_S, J, fallback);
    constexpr int threads_per_row = 8;
    constexpr int nrows = warp_size / threads_per_row;

    int   * x_qs = (int *) x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K * 2);
    const int s = threadIdx.x % threads_per_row;
    const int next_lane = (threadIdx.x & ~(threads_per_row - 1)) | ((s + 1) % threads_per_row);

    __shared__ uint32_t table[TRELLIS_TABLE_WORDS];
    trellis_share_table(table);

    const uint32_t column = (uint32_t) kbx0 % (uint32_t) stride;
    const size_t row_bytes = (size_t) stride * TRELLIS_BLOCK_BYTES;
    const char * first = x + (size_t) ((uint32_t) kbx0 / (uint32_t) stride) * row_bytes;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }
        const char * row = first + (size_t) i * row_bytes;
        const uint32_t * codes = (const uint32_t *) (row + (size_t) column * TRELLIS_CODE_BYTES) + 3 * s;
        uint32_t w[4];
        w[0] = codes[0];
        w[1] = codes[1];
        w[2] = codes[2];
        w[3] = __shfl_sync(0xFFFFFFFFu, w[0], next_lane);
        trellis_unpack(w, (const uint8_t *) table, x_qs + i * sram_stride + 8 * s);
        const half * scales = (const half *) (row + (size_t) stride * TRELLIS_CODE_BYTES);
        x_df[i * sram_stride + s] = __half2float(scales[column]);
    }
}

#define LELEKA_TRELLIS_LOADER(J, FALLBACK)                                                                           \
    template <>                                                                                                      \
    __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq3_s<GGML_TYPE_IQ3_S, J, FALLBACK>(                    \
            const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max,                 \
            const int stride) {                                                                                      \
        trellis_load_tiles<J, FALLBACK>(x, x_tile, kbx0, i_max, stride);                                             \
    }

#define LELEKA_TRELLIS_PROJECT(J)                                                                                    \
    template __global__ void mul_mat_q<GGML_TYPE_IQ3_S, J, false>(                                                   \
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,               \
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, float * __restrict__ tmp_fixup,        \
        const float * __restrict__ y_scale, const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst,     \
        const int stride_row_x, const int ncols_y, const int stride_col_dst, const uint3 channel_ratio,              \
        const uint3 nchannels_y, const int stride_channel_x, const int stride_channel_y,                             \
        const int stride_channel_dst, const uint3 sample_ratio, const uint3 nsamples_y, const int stride_sample_x,   \
        const int stride_sample_y, const int stride_sample_dst, const uint3 ntx);

#define LELEKA_TRELLIS_FIXUP(J)                                                                                      \
    template __global__ void mul_mat_q_stream_k_fixup<GGML_TYPE_IQ3_S, J, false>(                                    \
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds, float * __restrict__ dst,  \
        float * __restrict__ tmp_last_tile, const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst,     \
        const int stride_col_dst, const uint3 nchannels_y, const int stride_channel_dst, const uint3 nsamples_y,     \
        const int stride_sample_dst, const uint3 ntx);

#define LELEKA_TRELLIS_WIDTH(J)                                                                                      \
    LELEKA_TRELLIS_LOADER(J, false) LELEKA_TRELLIS_PROJECT(J) LELEKA_TRELLIS_FIXUP(J)

LELEKA_TRELLIS_WIDTH(8)
LELEKA_TRELLIS_WIDTH(16)
LELEKA_TRELLIS_WIDTH(24)
LELEKA_TRELLIS_WIDTH(32)
LELEKA_TRELLIS_WIDTH(40)
LELEKA_TRELLIS_WIDTH(48)
LELEKA_TRELLIS_WIDTH(64)
LELEKA_TRELLIS_WIDTH(80)
LELEKA_TRELLIS_WIDTH(96)
LELEKA_TRELLIS_WIDTH(112)
LELEKA_TRELLIS_WIDTH(128)
