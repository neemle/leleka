// The grouped prompt MMQ of Q8_0 routed experts (a bank built from expert weight files): explicit instantiations of
// the pinned llama.cpp 3cf03257 mul_mat_q and stream-k fixup templates, as mmq_original_group_mul.cu and
// mmq_original_group_fixup.cu have them for their formats. A module of its own, so no other sealed image changes.
// Build: nvcc -ptx -O3 -arch=sm_120 -std=c++17 --use_fast_math --extended-lambda, then seal the bytes in
// mmq/resident/original_group/q8_module.rs.
#include "mmq.cuh"
static_assert(int(GGML_TYPE_Q8_0) == 8);

#define LELEKA_Q8_PROJECT(J)                                                                                         \
    template __global__ void mul_mat_q<GGML_TYPE_Q8_0, J, false>(                                                    \
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,               \
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, float * __restrict__ tmp_fixup,        \
        const float * __restrict__ y_scale, const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst,     \
        const int stride_row_x, const int ncols_y, const int stride_col_dst, const uint3 channel_ratio,              \
        const uint3 nchannels_y, const int stride_channel_x, const int stride_channel_y,                             \
        const int stride_channel_dst, const uint3 sample_ratio, const uint3 nsamples_y, const int stride_sample_x,   \
        const int stride_sample_y, const int stride_sample_dst, const uint3 ntx);

#define LELEKA_Q8_FIXUP(J)                                                                                           \
    template __global__ void mul_mat_q_stream_k_fixup<GGML_TYPE_Q8_0, J, false>(                                     \
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds, float * __restrict__ dst,  \
        float * __restrict__ tmp_last_tile, const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst,     \
        const int stride_col_dst, const uint3 nchannels_y, const int stride_channel_dst, const uint3 nsamples_y,     \
        const int stride_sample_dst, const uint3 ntx);

#define LELEKA_Q8_WIDTH(J) LELEKA_Q8_PROJECT(J) LELEKA_Q8_FIXUP(J)

LELEKA_Q8_WIDTH(8)
LELEKA_Q8_WIDTH(16)
LELEKA_Q8_WIDTH(24)
LELEKA_Q8_WIDTH(32)
LELEKA_Q8_WIDTH(40)
LELEKA_Q8_WIDTH(48)
LELEKA_Q8_WIDTH(64)
LELEKA_Q8_WIDTH(80)
LELEKA_Q8_WIDTH(96)
LELEKA_Q8_WIDTH(112)
LELEKA_Q8_WIDTH(128)
