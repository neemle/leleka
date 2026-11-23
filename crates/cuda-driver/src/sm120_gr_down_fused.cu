// claude/u5a-gr-down-fused (step-ledger row U5a): the hyper-connection split and the down projection of the verify window as ONE launch.
//
// LELEKA_SM120_GR_DOWN_FUSED replaces, per layer half and window group,
//     chain_gr_split (grid [T, 4], one block per token and stream)  +  chain_gr_down_t2w8_nb4 (grid [41, ceil(T / 2)])
// by `leleka_gr_down_fused_t2w8` (grid [41, ceil(T / 2)], 256 threads), the shape of upstream's gr_down_v3_kernel (mask 133): the block stages
// the activation rows itself (R' = R + bo_prev * 2 sigmoid(inj_prev / hc), times w_norm), adds up the sum of squares of its two tokens and
// runs the dots in the same launch. The next kernel, chain_gr_up8, is unchanged: it reads `rs` (written here by the blocks with blockIdx.x == 0),
// `lo` and `inject_out`.
//
// Bitwise identity with the two kernels it replaces is the contract, so, unlike upstream's v3 (partial dots per stream, scaled afterwards, "ANOTHER
// SUMMATION ORDER"), every number is computed by the operations of chain_window.cu in the same order:
//  * R', the per-thread sum of squares (thread t, round mm, element i = 4 t + 1024 mm, one chain per stream, rounds ascending), the warp XOR
//    sum, the sequential sum over the 8 warps, rs = rsqrtf(sum / 2560 + eps): `chain_gr_split`;
//  * xn = (R' * w_norm) * rs, with the two roundings of chain_gr_split (the product is stored first and scaled when rs is known; this thread
//    scales exactly the elements it stored);
//  * the dot of a row with a token: acc += dot8v(...) over the 8 tiles of 1280 columns, 5 chunks of 32 lanes each, ascending, then the XOR
//    warp sum, silu(x / 4): `chain_gr_down_t2w8_nb4` (gr_down_tp_body<8, 4, 2>), reading the same float from shared memory instead of from xn.
// What changes is where xn lives (all 2 tokens x 10240 floats in shared memory, 81,920 B, instead of four cp.async tile buffers of 10,240 B), that
// every block recomputes the norm of its two tokens (41 blocks per token pair) and that nothing is written to `xn` any more.
//
// Written with the plain expressions of chain_window.cu on purpose: the contraction of mul + add into FFMA is decided from the expression, so the
// same text gives the same PTX shape (checked by a unit test that looks for the FMA chain of the sum of squares in the sealed PTX).
//
// Compile: nvcc -ptx -O3 -arch=sm_120 -std=c++17 --fmad=true --ftz=false (the recipe of chain_window.cu). Self-contained: the 112-byte FusedGrArgs
// layout the sealed chain kernels use is repeated here (the header in Strata 41cf05a0 include/ has later fields and is 168 bytes).
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>

namespace {

constexpr int N = 2560;
constexpr int HC = 4;
constexpr int D = N * HC;
constexpr int LR = 320;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int MAX_T = 8;
constexpr int TPB = 2;  // tokens per block

// The Original's FusedGrArgs, 14 words (112 bytes), and GrMulti as chain_window.cu declares them: the host fills the same words
// (original_verify_window_gr/assets.rs `multi_words`).
struct FusedGrArgs {
    const float* R;
    float* R_out;
    bool apply;
    const float* bo_prev;
    const float* inj_prev;
    const float* w_norm;
    const uint16_t* w_down;
    const uint16_t* w_up;
    const uint16_t* w_inject;
    float eps;
    float* lo;
    float* rs;
    float* inject_out;
    float* mixed;
};
struct GrMulti {
    FusedGrArgs a[MAX_T];
    float* xn;  // not used by this kernel
    int T;
};
static_assert(sizeof(FusedGrArgs) == 112, "Original FusedGrArgs ABI");
static_assert(sizeof(GrMulti) == 912, "Original GrMulti ABI");

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float dot8v(const uint4 w, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(__uint_as_float(w.x << 16), x0.x, acc);
    acc = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(w.y << 16), x0.z, acc);
    acc = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(w.z << 16), x1.x, acc);
    acc = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(w.w << 16), x1.z, acc);
    acc = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, acc);
    return acc;
}

constexpr int H_TILE = 1280;
constexpr int N_HTILES = D / H_TILE;           // 8
constexpr int HQ = H_TILE / 8 / 32;            // 5 chunks per lane per tile
constexpr int DOWN_ROWS = LR + HC;             // 320 down rows + 4 inject rows
constexpr int TILE_F4 = H_TILE / 4;            // 320 float4 per tile
constexpr int TOKEN_F4 = D / 4;                // 2560 float4 per token
constexpr int ROUNDS = D / (THREADS * 4);      // 10 rounds of the split's loop

// Where float4 number `f4` of a token (0..2559) sits in shared memory: the tile layout of the cp.async staging of chain_gr_down_t2w8_nb4 (the two
// float4 of a lane's 8 columns 160 apart, so that the 32 lanes of a warp read consecutive 16-byte words).
__device__ __forceinline__ int slot_of(int f4) {
    const int h = f4 / TILE_F4, s4 = f4 - h * TILE_F4;
    return h * TILE_F4 + (s4 & 1) * (H_TILE / 8) + (s4 >> 1);
}

// The element of thread `t` in round `mm`, when it belongs to stream `c` (the split kernel's `if (i / N != c) continue;`).
__device__ __forceinline__ bool in_stream(int t, int mm, int c) { return (t * 4 + mm * (THREADS * 4)) / N == c; }

// R' of one token's 4 elements (chain_gr_split): R + bo_prev * gw when the previous half's write is folded in.
__device__ __forceinline__ float4 folded_row(const FusedGrArgs& a, int i, int d, float gw) {
    float4 r = *reinterpret_cast<const float4*>(a.R + i);
    if (a.apply) {
        const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
        r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
        r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
    }
    return r;
}

// One element round of one token (chain_gr_split's loop body): R' of 4 elements, its sum of squares added to `ss`, and R' * w_norm to shared memory
// (unscaled until rs is known).
__device__ __forceinline__ void stage_round(const FusedGrArgs& a, int i, int d, float gw, float4 g, float4* row, float& ss) {
    const float4 r = folded_row(a, i, d, gw);
    const float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    ss += sq;
    row[slot_of(i >> 2)] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
}
__device__ __forceinline__ float folded_weight(const FusedGrArgs& a, int c) {
    return a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
}

// Phase 1: for every stream c, the block's tokens' rows to shared memory and the per-thread sum of squares of (token, stream), the warp XOR sum of it,
// written to part[warp][token * HC + c] (chain_gr_split: warp_sum of the thread sums, lane 0 stores). A thread's rounds of one stream ascend, one
// chain per (token, stream); all lanes of a warp are in the same stream in a round (the stream boundaries fall on warp boundaries), so the
// shuffles are executed by whole warps.
__device__ __forceinline__ void stage_rows_and_square(const GrMulti& m, int k0, int Tn, float4* xs4, float (*part)[TPB * HC]) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const FusedGrArgs& a0 = m.a[k0];
    const FusedGrArgs& a1 = m.a[k0 + (Tn > 1 ? 1 : 0)];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float gw0 = folded_weight(a0, c), gw1 = folded_weight(a1, c);
        float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
        for (int mm = 0; mm < ROUNDS; ++mm) {
            if (!in_stream(t, mm, c)) continue;
            const int i = t * 4 + mm * (THREADS * 4), d = i - c * N;
            stage_round(a0, i, d, gw0, *reinterpret_cast<const float4*>(a0.w_norm + i), xs4, ss0);
            if (Tn > 1) stage_round(a1, i, d, gw1, *reinterpret_cast<const float4*>(a1.w_norm + i), xs4 + TOKEN_F4, ss1);
        }
        const float v0 = warp_sum(ss0), v1 = warp_sum(ss1);
        if (lane == 0) {
            part[warp][c] = v0;
            part[warp][HC + c] = v1;
        }
    }
}

// Phase 2: rs of every (token, stream) of the block (chain_gr_split: the 8 warps in order); the blocks of column 0 publish it.
__device__ __forceinline__ void reduce_rs(const GrMulti& m, int k0, int Tn, float (*part)[TPB * HC], float* rs_s) {
    const int t = threadIdx.x;
    if (t < TPB * HC && t / HC < Tn) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        const float r = rsqrtf(s / (float) N + m.a[k0 + t / HC].eps);
        rs_s[t] = r;
        if (blockIdx.x == 0) m.a[k0 + t / HC].rs[t % HC] = r;
    }
    __syncthreads();
}

// Phase 3: xn = (R' * w_norm) * rs, over the elements this thread stored in phase 1 (chain_gr_split's second loop).
__device__ __forceinline__ void scale_rows(int Tn, float4* xs4, const float* rs_s) {
    const int t = threadIdx.x;
#pragma unroll
    for (int c = 0; c < HC; ++c)
#pragma unroll
        for (int mm = 0; mm < ROUNDS; ++mm) {
            if (!in_stream(t, mm, c)) continue;
            const int slot = slot_of((t * 4 + mm * (THREADS * 4)) >> 2);
#pragma unroll
            for (int k = 0; k < TPB; ++k) {
                if (k >= Tn) continue;
                const float rs = rs_s[k * HC + c];
                float4 p = xs4[k * TOKEN_F4 + slot];
                p.x = p.x * rs; p.y = p.y * rs; p.z = p.z * rs; p.w = p.w * rs;
                xs4[k * TOKEN_F4 + slot] = p;
            }
        }
    __syncthreads();
}

// The first row of this warp (one row a warp, 8 warps a block) and its weights: the whole weight row in registers before any staging.
struct RowWeights {
    int row;
    bool inject, active;
};
__device__ __forceinline__ RowWeights row_of_warp(const GrMulti& m) {
    RowWeights r;
    r.row = blockIdx.x * WARPS + (threadIdx.x >> 5);
    r.inject = r.row >= LR;
    r.active = r.row < DOWN_ROWS && !(r.inject && m.a[0].w_inject == nullptr);
    return r;
}

__device__ __forceinline__ void leleka_gr_down_fused_body(const GrMulti& m) {
    extern __shared__ __align__(16) float4 xs4[];  // [Tn][2560] float4, tile layout
    __shared__ float part[WARPS][TPB * HC];
    __shared__ float rs_s[TPB * HC];
    const int lane = threadIdx.x & 31;
    const int k0 = blockIdx.y * TPB;
    const int Tn = min(TPB, m.T - k0);
    const RowWeights rw = row_of_warp(m);
    const uint16_t* wrow = (rw.inject ? m.a[0].w_inject : m.a[0].w_down) +
                           (size_t) (rw.active ? (rw.inject ? rw.row - LR : rw.row) : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    uint4 wv[N_HTILES][HQ];
    if (rw.active) {
#pragma unroll
        for (int h = 0; h < N_HTILES; ++h)
#pragma unroll
            for (int q = 0; q < HQ; ++q) wv[h][q] = __ldg(w4 + h * (H_TILE / 8) + lane + 32 * q);
    }
    stage_rows_and_square(m, k0, Tn, xs4, part);
    __syncthreads();
    reduce_rs(m, k0, Tn, part, rs_s);
    scale_rows(Tn, xs4, rs_s);
    if (!rw.active) return;
    float acc[TPB];
#pragma unroll
    for (int k = 0; k < TPB; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int h = 0; h < N_HTILES; ++h)
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < TPB; ++k) {
                if (k < Tn) {
                    const float4* pk = xs4 + k * TOKEN_F4 + h * TILE_F4;
                    acc[k] += dot8v(wv[h][q], pk[j], pk[H_TILE / 8 + j]);
                }
            }
        }
    float s[TPB];
#pragma unroll
    for (int k = 0; k < TPB; ++k) s[k] = k < Tn ? warp_sum(acc[k]) : 0.0f;
#pragma unroll
    for (int k = 0; k < TPB; ++k) {
        if (k >= Tn || lane != k) continue;
        if (rw.inject) {
            m.a[k0 + k].inject_out[rw.row - LR] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k0 + k].lo[rw.row] = x / (1.0f + __expf(-x));
        }
    }
}

}  // namespace

// grid (41, ceil(T / 2)), 256 threads, dynamic shared memory Tn * 40,960 B (81,920 B for two tokens: the host raises the limit).
extern "C" __global__ void __launch_bounds__(THREADS) leleka_gr_down_fused_t2w8(GrMulti m) { leleka_gr_down_fused_body(m); }
