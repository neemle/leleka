// verify window, the graph tail after the last layer: the final residual write and the head's hyper-connection mix of
// ALL window rows in a handful of launches (docs/experiments/verify-tail-and-gaps.md): LELEKA_SM120_HEAD_CHAIN_BATCH.
//
// The literal tail launches, per window row t, `mtp_full_native_write` (the last layer's residual write) and the five
// kernels of `lm_head_mix`: `mtp_full_gr_norm`, `mtp_full_mmvf256`, `mtp_full_down_silu`, `mtp_full_mmvf160`,
// `mtp_full_pre_final` = 6 T launches, one dependent chain per row. The three kernels below are those kernels with the
// row as `blockIdx.y` and the per-row base offsets as launch arguments; the two gemv kernels and the silu are not
// here: the existing sealed `bf16_f32_mmvf_multi_kernel<block, 4|8>` runs the per-column fma chain of
// `mtp_full_mmvf256|160` (`acc[k] = fma(w, x, acc[k])` over the same pairs, the same warp tree) for 2..8 columns, and
// `mtp_full_down_silu` is element-wise over the rows' contiguous `lo` slots.
//
// Same value of every output element, element by element: each body below is the body of the kernel it batches, token
// by token, with `blockIdx.y` selecting the row and no other change. The row bases add `tk * stride` (in floats) to the
// pointers; everything else, including the order of the sums of the norm and the helper functions, is the text of
// mtp_original_full_gr_norm.cu / mtp_original_full_gr_post.cu (closed literal Original MTP exports). Compile with the
// flags those two were sealed with (extra-seal-plan.json, group reseal-fastmath): --fmad=true --use_fast_math, so
// `expf`, `rsqrtf` and the divisions lower to the same approximate PTX as the originals' (checked by the unit test
// `the_batched_kernels_use_the_arithmetic_of_the_kernels_they_batch`).
//
// Compile: nvcc --ptx -O3 -arch=sm_120 -std=c++17 --fmad=true --use_fast_math
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {
__device__ __forceinline__ float norm_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    }
    return value;
}
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
// ggml SCALE uses scale*x+bias, including its +0 bias. Retain this operation explicitly so compile-time zero does not
// change signed-zero behavior.
__device__ __forceinline__ float scale_zero_bias(float x, float scale) {
    return __fmaf_rn(scale, x, 0.0f);
}
}  // namespace

// mtp_full_native_write over `gridDim.y` rows: output = block_out * (2 * sigmoid(scale * inject[c])) + residual, in
// place (residual and output are the same row). Strides in floats.
extern "C" __global__ void leleka_verify_final_write_rows(float* residual_output, const float* __restrict__ block_out,
                                                          const float* __restrict__ inject, int n_embd, int hc,
                                                          float scale, int64_t residual_stride, int64_t block_stride,
                                                          int64_t inject_stride) {
    const int64_t tk = blockIdx.y;
    const float* residual = residual_output + tk * residual_stride;
    float* output = residual_output + tk * residual_stride;
    block_out += tk * block_stride;
    inject += tk * inject_stride;
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(n_embd) * hc) return;
    const int c = int(i / n_embd), d = int(i % n_embd);
    const float weight = scale_zero_bias(sigmoid(scale_zero_bias(inject[c], scale)), 2.0f);
    // Exact residual/output alias is supported; no other thread reads residual[i].
    output[i] = __fmaf_rn(block_out[d], weight, residual[i]);
}

// mtp_full_gr_norm over `gridDim.y` rows (grid.x = hc rows of the row's state): weighted RMS norm of block x of row
// tk. `gamma` is the head's norm weight, the same for every row. 1024 threads.
extern "C" __global__ void leleka_verify_head_norm_rows(const float* __restrict__ input,
                                                        const float* __restrict__ gamma, float* __restrict__ output,
                                                        int n_cols, float epsilon, int64_t input_stride,
                                                        int64_t output_stride) {
    const int tid = threadIdx.x;
    const int64_t tk = blockIdx.y;
    const std::size_t row_offset = std::size_t(blockIdx.x) * n_cols;
    input += tk * input_stride + row_offset;
    gamma += row_offset;
    output += tk * output_stride + row_offset;
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += 1024) {
        const float value = input[col];
        partial += value * value;
    }

    // Pinned block_reduce<SUM,1024>: every warp repeats the final XOR
    // reduction. There is no warp-0-only broadcast or downward-shuffle tree.
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < 1024 / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);

    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + epsilon);
    for (int col = tid; col < n_cols; col += 1024) {
        output[col] = scale * input[col] * gamma[col];
    }
}

// mtp_full_pre_final over `gridDim.y` rows: gate = xn * sigmoid(gate) per channel, mixed = scale * (the channel sum),
// as the final mixer (not the layer form). Strides in floats.
extern "C" __global__ void leleka_verify_head_pre_final_rows(const float* __restrict__ xn, float* __restrict__ gate,
                                                             float* __restrict__ mixed, int n_embd, int hc, float scale,
                                                             int64_t xn_stride, int64_t gate_stride,
                                                             int64_t mixed_stride) {
    const int64_t tk = blockIdx.y;
    xn += tk * xn_stride;
    gate += tk * gate_stride;
    mixed += tk * mixed_stride;
    const std::size_t d = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= std::size_t(n_embd)) return;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const std::size_t i = std::size_t(c) * n_embd + d;
        const float x = xn[i], w = sigmoid(gate[i]);
        const float product = __fmul_rn(x, w);
        gate[i] = product;
        sum = c == 0 ? product : __fadd_rn(sum, product);
    }
    mixed[d] = scale_zero_bias(sum, scale);
}
