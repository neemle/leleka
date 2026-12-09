// verify window, routed-expert combine with the hit rows added inside it (docs/experiments/ffn-phase-loss-design.md,
// D2): LELEKA_SM120_HITS_IN_COMBINE.
//
// Upstream's `combine_k10_vec4_hits` (native_moe.cu, `native_moe_combine_multi_hits_added`) as an sm_120 entry of its
// own, on top of `leleka_verify_combine_k10_vec4` (sm120_combine_vec4.cu). The window launches, per layer,
//     moe_hit_add:   parts[row] += hit_out[row]      for the rows h < count listed in dst (add_hits_kernel)
//     combine:       output = ((p0 * w0) fma p1 w1 ... fma p9 w9) + shared      (mtp_full_combine or the vec4 entry)
// and this kernel is the two in one launch. `parts` is NOT written back: the combine is its only reader, and
// `add_hits` is the only writer of those rows after the CPU leg zeroed them.
//
// Same value of every output element, element by element:
//   * the hit row is added as `part + hit` (add_hits_kernel: `parts[row + i] += hit_out[row + i]`, one `add.f32` in
//     the sealed mtp_original_full_s2.ptx), in the same order relative to the multiply-add chain (before the part is
//     used as a multiplicand), so a zeroed part (+0.0) plus a hit of -0.0 gives +0.0 here exactly as there. The add is
//     done for a row that is in the hit list and never for another row (a row outside the list keeps its part
//     unchanged: adding +0.0 would turn a part of -0.0 into +0.0);
//   * the rest is leleka_verify_combine_k10_vec4: the first product rounded, nine explicit `fmaf` in expert order, one
//     add of the shared row. It equals the scalar `mtp_full_combine` per element (COMBINE_VEC4's argument), so this
//     kernel replaces the combine whether or not LELEKA_SM120_COMBINE_VEC4 is on.
//
// One block computes the hit mask of its token (bit e = expert slot e of the token is in the hit list): every thread
// scans a share of the list, `atomicOr` into shared memory. The list holds the window's (token * 10 + expert) rows
// RELATIVE to the first row of the launch, as in add_hits_kernel (which is launched with the group's first row as the
// base of `parts` and `hit_out`).
//
// Compile: nvcc --ptx -O3 -arch=sm_120 -std=c++17 --fmad=true --ftz=false (the recipe of original_verify.cu).
// Preconditions (checked by the host planner, which keeps the add_hits + combine launches otherwise): k = 10,
// n_embd % 4 == 0, the parts, hit, shared and output rows 16-byte aligned, a hit list without duplicate rows (as
// moe_hit_select builds it; the old kernel would add a duplicated row twice, this one once).
#include "leleka_geometry.cuh"
#include <cuda_runtime.h>
#include <cstdint>

extern "C" __global__ void __launch_bounds__(128) leleka_verify_combine_k10_vec4_hits(
    const float4* __restrict__ parts4, const float4* __restrict__ hits4, const int32_t* __restrict__ dst,
    const int32_t* __restrict__ count, const float* __restrict__ weights, const float4* __restrict__ shared4,
    float4* __restrict__ output4, int64_t n4) {
    const int64_t tk = blockIdx.y;  // the token of the launch
    __shared__ int hit_mask;
    if (threadIdx.x == 0) hit_mask = 0;
    __syncthreads();
    const int hits = *count;
    for (int h = threadIdx.x; h < hits; h += blockDim.x) {
        const int row = dst[h];
        if (row >= 0 && row / 10 == (int) tk) atomicOr(&hit_mask, 1 << (row % 10));
    }
    __syncthreads();
    const int mask = hit_mask;
    parts4 += tk * LK_N_EXPERT_USED * n4;
    hits4 += tk * LK_N_EXPERT_USED * n4;
    weights += tk * LK_N_EXPERT_USED;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float w0 = weights[0];
    float4 p0 = parts4[c4];
    if (mask & 1) {
        const float4 hit = hits4[c4];
        p0.x += hit.x;
        p0.y += hit.y;
        p0.z += hit.z;
        p0.w += hit.w;
    }
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < LK_N_EXPERT_USED; ++expert) {
        const float w = weights[expert];
        float4 p = parts4[int64_t(expert) * n4 + c4];
        if ((mask >> expert) & 1) {
            const float4 hit = hits4[int64_t(expert) * n4 + c4];
            p.x += hit.x;
            p.y += hit.y;
            p.z += hit.z;
            p.w += hit.w;
        }
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    sum.x += sh.x;
    sum.y += sh.y;
    sum.z += sh.z;
    sum.w += sh.w;
    output4[c4] = sum;
}
