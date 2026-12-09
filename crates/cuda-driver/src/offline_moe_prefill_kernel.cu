// STRA-169 candidate source: the Strata PREFILL MoE router / shared-expert / combine dispatches, verbatim.
//
// Origin: Strata 41cf05a0, src/prefill/kernels.cu (Strata upstream commit recorded in third_party/strata/UPSTREAM.md):
//   route_kernel<16> (the 512-expert instantiation chosen by route()), swiglu_pair_kernel, moe_combine_kernel,
//   and the BF16/FP16 image tail of gr_mix_kernel (bf()/bf_lo()/hf()).
// The decode/T1 router asset (moe_route_top10.cu, one token per launch, native_router.cu arithmetic) stays untouched
// and keeps serving decode and MTP. The arithmetic here is the Original prompt path's: warp-per-token, plain expf,
// `1.0f / warp_sum(sum)`, no --use_fast_math.
//
// The ONLY edits against the original text:
//   * route_kernel<REG> is a __device__ template body called by an extern "C" __global__ entry (same statements);
//   * zero / finite_f32 / finite_f16 are integer-only complete finite witnesses (no inference arithmetic).
//   The combine's row map is validated on the host (a permutation of the routed rows) before it reaches the device.
//
// Offline only. Compiler policy of the original: default nvcc Release (-O3, fmad on), NO --use_fast_math:
//   nvcc -ptx -O3 -arch=sm_120 offline_moe_prefill_kernel.cu -o offline_moe_prefill.ptx
// The PTX, its length and sha256 are produced and pinned by the toolchain owner (see moe_prefill_batch.rs).
//
// Strata is MIT-licensed upstream code of its authors; see third_party/strata/UPSTREAM.md for the provenance record.

#include "leleka_geometry.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

constexpr int N = LK_N_EMBD;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ uint16_t bf_lo(float f, uint16_t hi) { return bf(f - __uint_as_float((uint32_t) hi << 16)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
// A SwiGLU product for an FP16 GEMM: saturated, so a token with a massive activation cannot turn into inf and then
// NaN in the down projection. A NaN stays NaN; finite values below 65504 round exactly as hf().
__device__ __forceinline__ uint16_t hf_sat(float f) { return hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)); }

template <int REG>
__device__ __forceinline__ void route_body(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                           float* __restrict__ wout, int64_t T) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * (REG * 32);
    float v[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) v[i] = lg[lane + i * 32];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) mx = fmaxf(mx, v[i]);
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    const float rcp = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] *= rcp; if (isnan(v[i])) v[i] = -FLT_MAX; }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < LK_N_EXPERT_USED; ++rank) {
        float best = v[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oi = __shfl_xor_sync(0xffffffffu, ex, m);
            if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
        }
        if ((ex & 31) == lane) { v[ex / 32] = -INFINITY; selected_sum += best; }
        if (lane == 0) ids[t * LK_N_EXPERT_USED + rank] = ex;
        if (rank == lane) selected = best;
    }
    selected_sum = fmaxf(warp_sum(selected_sum), 6.103515625e-5f);
    if (lane < LK_N_EXPERT_USED) wout[t * LK_N_EXPERT_USED + lane] = selected / selected_sum;
}

}  // namespace

// ---------------------------------------------------------------- MoE (kernels.cu, MoE section)
// Launch: grid ((T + 7) / 8), block 256 (route() for n_expert == 512).
extern "C" __global__ void leleka_moe_prefill_route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                                    float* __restrict__ wout, int64_t T) {
    route_body<LK_N_EXPERT / 32>(logits, ids, wout, T);
}

// Launch: blocks_for(n * 640) blocks of 256.
extern "C" __global__ void leleka_moe_prefill_swiglu_pair(const float* __restrict__ g, const float* __restrict__ u,
                                                          uint16_t* __restrict__ h16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * LK_N_FF) return;
    const float a = g[i];
    h16[i] = hf_sat(a / (1.0f + __expf(-a)) * u[i]);
}

// Launch: blocks_for(T * N) blocks of 256.
extern "C" __global__ void leleka_moe_prefill_combine(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                                      const float* __restrict__ w, const float* __restrict__ shared,
                                                      const float* __restrict__ sg, float* __restrict__ bo,
                                                      int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < LK_N_EXPERT_USED; ++k) s = fmaf(w[t * LK_N_EXPERT_USED + k], Dm[(int64_t) slot[t * LK_N_EXPERT_USED + k] * N + d], s);
    bo[i] = s + shared[i] * sigm(sg[t]);
}

// ---------------------------------------------------------------- tail of gr_mix_kernel (images of `mixed`)
// mixed_bf_lo may be null (the original passes a null mixed16_lo when STRATA_PREFILL_BF16X2 is off).
extern "C" __global__ void leleka_moe_prefill_mixed_pack(const float* __restrict__ mixed,
                                                         uint16_t* __restrict__ mixed_h,
                                                         uint16_t* __restrict__ mixed_bf,
                                                         uint16_t* __restrict__ mixed_bf_lo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const float s = mixed[i];
    const uint16_t h = bf(s);
    mixed_bf[i] = h;
    if (mixed_bf_lo) mixed_bf_lo[i] = bf_lo(s, h);
    mixed_h[i] = hf(s);
}

// ---------------------------------------------------------------- integer-only witnesses (no inference arithmetic)
extern "C" __global__ void leleka_moe_prefill_zero(unsigned* out, unsigned words) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) out[i] = 0u;
}
// status[0] |= 1 when any of `words` F32 words has an all-ones exponent (inf or NaN).
extern "C" __global__ void leleka_moe_prefill_finite_f32(const unsigned* source, unsigned* status, unsigned words) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    if ((source[i] & 0x7f800000u) == 0x7f800000u) atomicOr(status, 1u);
}
// status[0] |= 1 when any of `halves` FP16 values has an all-ones exponent (inf or NaN).
extern "C" __global__ void leleka_moe_prefill_finite_f16(const uint16_t* source, unsigned* status, unsigned halves) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= halves) return;
    if ((source[i] & 0x7c00u) == 0x7c00u) atomicOr(status, 1u);
}
