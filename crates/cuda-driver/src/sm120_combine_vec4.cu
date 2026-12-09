// verify window, routed-expert combine (docs/experiments/verify-combine-and-head-mix.md): LELEKA_SM120_COMBINE_VEC4.
//
// Upstream's `combine_k10_vec4` (native_moe.cu 66-93, the non-hits form: our window adds the hits in their own launch,
// `moe_hit_add`) as an sm_120 entry of its own. It replaces `mtp_full_combine` (mtp_original_full_combine.cu, the
// literal Original `combine`: one thread a column, grid (n_embd / 256, tokens)) for k = 10 routed experts and a shared
// expert: one thread a COLUMN QUARTET, grid (n_embd / 4 / 128, tokens), float4 loads of the ten parts rows and of the
// shared row, one float4 store.
//
// Same value of every output element, element by element. The Original's loop per column is
//     sum = parts[0] * w[0];  for e in 1..10: sum += parts[e] * w[e];  sum += shared;
// and its sealed PTX (mtp_original_full_combine.ptx, entry mtp_full_combine) is: one `mul.f32` for the first product
// (rounded), then `fma.rn.f32` per expert in ascending order (the compiler contracted `sum += p * w`), then one
// `add.f32` of the shared row. This kernel spells exactly that, per component: the first product rounded, nine
// `fmaf` in expert order, one add. The four float4 components are independent columns, so the vector width changes
// no per-element arithmetic. The weights are the same ten floats of the token's row, read once per thread.
//
// Compile: nvcc --ptx -O3 -arch=sm_120 -std=c++17 --fmad=true --ftz=false (the recipe of original_verify.cu). The
// `mul.f32` of the first product feeds the addend of an explicit `fma.rn.f32`, which ptxas does not contract.
// Preconditions (checked by the host planner, which keeps the scalar kernel otherwise): k = 10, n_embd % 4 == 0, the
// parts, shared and output rows 16-byte aligned.
#include "leleka_geometry.cuh"
#include <cuda_runtime.h>
#include <cstdint>

extern "C" __global__ void __launch_bounds__(128) leleka_verify_combine_k10_vec4(
    const float4* __restrict__ parts4, const float* __restrict__ weights, const float4* __restrict__ shared4,
    float4* __restrict__ output4, int64_t n4) {
    const int64_t tk = blockIdx.y;  // the token of the window
    parts4 += tk * LK_N_EXPERT_USED * n4;
    weights += tk * LK_N_EXPERT_USED;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float w0 = weights[0];
    const float4 p0 = parts4[c4];
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < LK_N_EXPERT_USED; ++expert) {
        const float w = weights[expert];
        const float4 p = parts4[int64_t(expert) * n4 + c4];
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
