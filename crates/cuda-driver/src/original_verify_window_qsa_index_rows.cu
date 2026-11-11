// verify-qsa-fused-prelude: the indexer half of the QSA prelude of the verify window graph, ONE launch per layer
// (docs/experiments/verify-qsa-fused-prelude.md).
//
// The window graph records, per QSA layer, `verify_copy_from_mapped_kernel` (the tail snapshot, first row group only)
// and then one `verify_qsa_append_analytic` launch per window row (original_verify_qsa.cu, TAB = false): 1 + n
// launches of one CTA each. Row r + 1 reads what row r wrote (the tail slots, `dead`, the pooled keys), so the rows are
// a chain; this kernel is that chain in one CTA of the same 256 threads: the snapshot copy, then the body of
// `verify_qsa_append_analytic` once per row, in row order. Every row is a verbatim copy of that body (same operations,
// same order, same shuffle reduction), so every output word is computed as the replaced launches compute it.
//
// Barriers: the snapshot reads the tail before any row writes it (one barrier). A row that only stores into the tail
// (pos % 4 != 3, pos != 0) touches no shared memory and only its own tail column, so it needs none; a row that closes
// a block ends with a barrier because the next row rewrites `values` and `partials`.
//
// Only the analytic RoPE variant is fused (the table variant, `verify_qsa_append_table`, is not: the Rust side records
// the per-row launches when the retained angle tables are present).
//
// Compile: nvcc --ptx -O3 -arch=sm_120 -std=c++17 --fmad=true --use_fast_math. This is the recipe of
// original_verify_qsa.cu and draft_commit_qsa.cu: the Original builds native_qsa_indexer with --use_fast_math, so powf,
// cosf and sinf are __powf / cos.approx / sin.approx and the keys are not those of a precise build.
//
// PTX built with nvcc 13.2.86 (server rnr5090, compile only) and sealed with scripts/gpu-bringup (extra-seal-plan.json,
// group verify-qsa-prelude, SHA-256 pin in original_verify_window_qsa/fused_prelude.rs).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>
#include <cmath>

constexpr int D = 128, R = 4, ROT = 64, THREADS = 256;

// by-value kernel parameter: u64 words, then the floats two per word (see original_verify_window_qsa/fused_prelude.rs)
struct IndexRowsArgs {
    uint64_t raw;        // float [rows][128]: the indexer key rows of this layer, from the first row of the launch
    uint64_t step;       // int32 [rows][4]: the step rows; word 0 of a row is the position of the new cell
    uint64_t tail;       // float [3 * 128]
    uint64_t dead;       // float [128]
    uint64_t pooled;     // float [blocks * 128]
    uint64_t block_pos;  // int32 [1]
    uint64_t gamma;      // float [128]
    uint64_t mtab;       // int32 [positions][3] (mrope), or 0
    uint64_t snapshot;   // float [3 * 128] destination of the tail snapshot, or 0: no snapshot
    uint64_t rows;
    uint64_t max_cells;
    float epsilon, theta_scale, freq_scale, corr_low;
    float corr_high, ext_factor, mscale, pad;
};

__device__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
__device__ __forceinline__ int mrope_pos(const int32_t* tab, int pos, int pair) {
    return tab ? __ldg(tab + (size_t) pos * 3 + pair % 3) : pos;
}
__host__ __device__ inline float rope_yarn_ramp(float low, float high, int pair) {
    const float y = ((float) pair - low) / (high - low > 0.001f ? high - low : 0.001f);
    const float clamped = y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y);
    return 1.0f - clamped;
}
__host__ __device__ inline void rope_scaled_angle(float theta_extrap, float freq_scale, float corr_low, float corr_high,
                                                  float ext_factor, float mscale_in, int pair, float& cos_out,
                                                  float& sin_out) {
    float theta = freq_scale * theta_extrap;
    float mscale = mscale_in;
    if (ext_factor != 0.0f) {
        const float ramp_mix = rope_yarn_ramp(corr_low, corr_high, pair) * ext_factor;
        theta = theta * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_out = cosf(theta) * mscale;
    sin_out = sinf(theta) * mscale;
}

// The rotated key of a completed block, written to pooled[b] (and the spare to pooled[b + 1]); the tail of
// verify_qsa_append_analytic after the block norm. `values` holds the norm output of all 128 lanes.
__device__ __forceinline__ void store_block(const IndexRowsArgs& a, const float* values, int pos, int d) {
    const int32_t* mtab = reinterpret_cast<const int32_t*>(a.mtab);
    float* pooled = reinterpret_cast<float*>(a.pooled);
    float* dead = reinterpret_cast<float*>(a.dead);
    const int b = pos / R;
    const int rope_pos = pos == 0 ? 0 : R * b;               // pos_base is 0 in the verify window
    float y = values[d];
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        float c, s;
        const float theta_extrap = (pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair)) * powf(a.theta_scale, float(pair));
        rope_scaled_angle(theta_extrap, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor, a.mscale, pair, c, s);
        const float av = values[pair], z = values[pair + ROT / 2];
        y = d < ROT / 2 ? av * c - z * s : av * s + z * c;
    }
    pooled[std::size_t(b) * D + d] = y;
    if (pos == 0) dead[d] = y;
    else pooled[std::size_t(b + 1) * D + d] = dead[d];
    if (d == 0 && pos != 0) *reinterpret_cast<int32_t*>(a.block_pos) = rope_pos;
}

// One row: verify_qsa_append_analytic for the row at `raw` / `pos`. Block uniform control flow; a row that does not
// close a block returns before any barrier.
__device__ __forceinline__ void append_row(const IndexRowsArgs& a, const float* raw, int pos, float* values,
                                           float* partials) {
    float* tail = reinterpret_cast<float*>(a.tail);
    const float* gamma = reinterpret_cast<const float*>(a.gamma);
    const int d = threadIdx.x;
    const int slot = pos % R;
    float incoming = 0.0f;
    if (d < D) {
        // SET_ROWS stores F16; GET_ROWS expands those exact values to F32.
        incoming = __half2float(__float2half_rn(raw[d]));
        if (slot < R - 1) tail[slot * D + d] = incoming;
    }
    if (pos != 0 && slot != R - 1) return;
    float mean = 0.0f;
    if (d < D) {
        float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tail[j * D + d]);
        mean = __fmaf_rn(0.25f, sum, 0.0f);                  // SCALE includes a zero bias.
    }
    float square_sum = 0.0f;
    if (d < D) square_sum += mean * mean;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    __syncthreads();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    const float scale = rsqrtf(square_sum / D + a.epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    if (d < D) store_block(a, values, pos, d);
    __syncthreads();                                         // values / partials are rewritten by the next row
}

// grid (1), block (256): the snapshot, then the rows in order
extern "C" __global__ void __launch_bounds__(THREADS) leleka_verify_qsa_index_rows(IndexRowsArgs a) {
    __shared__ float values[D];
    __shared__ float partials[32];
    if (a.snapshot != 0) {
        // verify_copy_from_mapped_kernel: 96 float4 (tail_snap <- the tail image)
        if (threadIdx.x < 96) {
            reinterpret_cast<float4*>(a.snapshot)[threadIdx.x] = reinterpret_cast<const float4*>(a.tail)[threadIdx.x];
        }
        __syncthreads();                                     // every read of the tail precedes the first row write
    }
    for (int row = 0; row < (int) a.rows; ++row) {
        const int pos = reinterpret_cast<const int32_t*>(a.step)[row * 4];
        if (pos < 0 || pos >= (int) a.max_cells) continue;   // block uniform, as the early return of the Original
        append_row(a, reinterpret_cast<const float*>(a.raw) + (std::size_t) row * D, pos, values, partials);
    }
}
