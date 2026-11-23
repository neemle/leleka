// draft-round: the verifier's accepted-prefix commit graph, QSA layers fused (docs/experiments/draft-round-5090.md). The GDN layers are draft_commit.cu.
//
// The commit graph's QSA part is, for each of the 12 QSA layers, one tail restore copy (verify_copy_from_mapped_kernel) and eight `verify_qsa_append_analytic` launches, one per
// window row (original_verify_qsa.cu). The layers are independent, so one block per layer runs the restore and the eight row appends in order (row r+1 reads what row r
// wrote, as consecutive launches would); each row is a copy of the body of `verify_qsa_append_analytic` (TAB = false). The kernel argument is a by-value struct of u64 words.
// Compile: nvcc --ptx -O3 -arch=sm_120 --fmad=true --use_fast_math (the RESEALED recipe of original_verify_qsa.cu: the Original builds native_qsa_indexer with --use_fast_math, so
// powf / cosf / sinf are __powf / cos.approx / sin.approx and the keys are not those of a precise build; docs/gpu-bringup.md D6).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>
#include <cmath>

constexpr int QSA_LAYERS = 12;
constexpr int S = 128, RG = 4;
constexpr int D = 128, R = 4, ROT = 64, THREADS = 256, MAX_ROWS = 8;

struct QsaCommitArgs {
    uint64_t tail[QSA_LAYERS];        // float* [3 * D]
    uint64_t dead[QSA_LAYERS];        // float* [D]
    uint64_t pooled[QSA_LAYERS];      // float* [blocks * D]
    uint64_t block_pos[QSA_LAYERS];   // int32*
    uint64_t gamma[QSA_LAYERS];       // float* [D]
    uint64_t raw_base;                // idx_raw_L: [12][max_t][128] f32
    uint64_t snap_base;               // tail_snap: [12][1536 bytes]
    uint64_t commit;                  // int32: row r position at [2 + r]
    uint64_t mtab;                    // int32 position table or 0
    uint64_t rows;                    // window rows to append (max_t)
    uint64_t max_cells;
    uint64_t pos_base;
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
__host__ __device__ inline void rope_scaled_angle(float theta_extrap, float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale_in,
                                                  int pair, float& cos_out, float& sin_out) {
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

// grid (12), block (128, 4) = 512 threads; threads 0..255 are the Original's 256
extern "C" __global__ void __launch_bounds__(S * RG) draft_commit_qsa_layers(QsaCommitArgs a) {
    __shared__ float values[D];
    __shared__ float partials[32];
    const int layer = blockIdx.x;
    const int d = threadIdx.y * S + threadIdx.x;
    const bool live = d < THREADS;             // the Original's block has 256 threads
    float* tail = reinterpret_cast<float*>(a.tail[layer]);
    float* dead = reinterpret_cast<float*>(a.dead[layer]);
    float* pooled = reinterpret_cast<float*>(a.pooled[layer]);
    int32_t* block_pos = reinterpret_cast<int32_t*>(a.block_pos[layer]);
    const float* gamma = reinterpret_cast<const float*>(a.gamma[layer]);
    // tail restore (verify_copy_from_mapped_kernel, 96 float4)
    {
        const float4* src = reinterpret_cast<const float4*>(a.snap_base + (uint64_t) layer * 1536);
        float4* dst = reinterpret_cast<float4*>(tail);
        if (d < 96) dst[d] = const_cast<const float4*>(src)[d];
    }
    __syncthreads();
    const int32_t* mtab = reinterpret_cast<const int32_t*>(a.mtab);
    for (int row = 0; row < (int) a.rows; ++row) {
        const float* raw = reinterpret_cast<const float*>(a.raw_base) + ((size_t) layer * a.rows + row) * D;
        const int pos = *(reinterpret_cast<const int32_t*>(a.commit) + 2 + row);
        if (pos < 0 || pos >= (int) a.max_cells) continue;      // block-uniform
        const int slot = pos % R;
        float incoming = 0.0f;
        if (d < D) {
            incoming = __half2float(__float2half_rn(raw[d]));
            if (slot < R - 1) tail[slot * D + d] = incoming;
        }
        if (pos != 0 && slot != R - 1) { __syncthreads(); continue; }    // block-uniform; the barrier closes the row for every thread
        float mean = 0.0f;
        if (d < D) {
            float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
            for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tail[j * D + d]);
            mean = __fmaf_rn(0.25f, sum, 0.0f);
        }
        float square_sum = 0.0f;
        if (d < D) square_sum += mean * mean;
        square_sum = warp_sum(square_sum);
        const int lane = d % 32;
        if (live && lane == 0) partials[d / 32] = square_sum;
        __syncthreads();
        square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
        square_sum = warp_sum(square_sum);
        const float scale = rsqrtf(square_sum / D + a.epsilon);
        if (d < D) values[d] = scale * mean * gamma[d];
        __syncthreads();
        if (d < D) {
            const int b = pos / R;
            const int rope_pos = pos == 0 ? 0 : (int) a.pos_base + R * b;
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
            if (d == 0 && pos != 0) *block_pos = rope_pos;
        }
        __syncthreads();                       // values / partials are reused by the next row
    }
}
