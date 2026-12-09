// STRA-169 candidate source: the Strata PREFILL GDN kernels, transcribed verbatim.
//
// Origin: Strata 41cf05a0, src/prefill/kernels.cu (Strata upstream commit recorded in third_party/strata/UPSTREAM.md):
//   gdn_gates_kernel, gdn_conv_kernel, gdn_conv_tiled_kernel, gdn_conv_hist_kernel, gdn_l2_kernel,
//   gdn_rec_cols_pipe_kernel, gdn_out_norm_kernel, and the BF16/FP16 image tail of gr_mix_kernel.
// This is NOT the pinned native/decode T1 arithmetic of offline_gdn_kernel.cu (that one stays untouched and keeps
// serving decode and MTP verification). Numerics here are the Original prefill's: no finite() guards inside the
// kernels, g = __expf(gate), recurrence rows in four 32-row groups summed red[0]+red[1]+red[2]+red[3].
//
// The ONLY edits against the original text are interface edits that keep prior state and history immutable:
//   * gdn_conv_kernel / gdn_conv_hist_kernel write the new history to `next_hist` instead of updating `hist`;
//   * gdn_rec_cols_pipe_kernel reads `state_in` and writes `state_out` instead of updating `state` in place.
//   * gdn_rec_cols_pipe_kernel additionally takes `witness` (a status word) and ORs 1 into it when the prior state or
//     any register state after any token's update has an all-ones exponent. Integer ops on the bit pattern only;
//     no floating-point expression, order or reduction of the original is touched.
// Every arithmetic expression, loop order, shared-memory reduction order and launch bound is unchanged.
// Extra kernels with NO inference arithmetic: leleka_gdn_prefill_zero / _finite_f32 / _finite_f16 (complete finite
// witnesses) and leleka_gdn_prefill_mixed_pack (integer rounding images of an f32 mixed row, with the original
// bf()/bf_lo()/hf() helpers, for a producer that delivers only the f32 `mixed` of gr_mix).
//
// Offline only. Compiler policy of the original: default nvcc Release (-O3, fmad on), NO --use_fast_math:
//   nvcc -ptx -O3 -arch=sm_120 offline_gdn_prefill_kernel.cu -o offline_gdn_prefill.ptx
// The PTX, its length and sha256 are produced and pinned by the toolchain owner (see gdn_native_batch.rs).
//
// Strata is MIT-licensed upstream code of its authors; see third_party/strata/UPSTREAM.md for the provenance record.

#include "leleka_geometry.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int N = LK_N_EMBD;
constexpr int S = 128, HK = 16, HV = LK_SSM_V_HEADS, C = LK_SSM_CONV_CHANNELS;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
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

constexpr int CONV_TILE = 64;
constexpr int RG = 4, RPG = S / RG;
constexpr int CB = 32, NCB = S / CB;

}  // namespace

// ---------------------------------------------------------------- GDN (kernels.cu, GDN section)
extern "C" __global__ void leleka_gdn_prefill_gates(const float* __restrict__ ab, const float* __restrict__ dt,
                                                    const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                    float* __restrict__ beta, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = sigm(ab[t * 2 * HV + HV + h]);
}

// gdn_conv_kernel (T <= CONV_TILE), history written to next_hist.
extern "C" __global__ void leleka_gdn_prefill_conv(const float* __restrict__ hist, float* __restrict__ next_hist,
                                                   const float* __restrict__ qkv, const float* __restrict__ w,
                                                   float* __restrict__ h, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = 0; t < T; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
    next_hist[c * 3] = v0; next_hist[c * 3 + 1] = v1; next_hist[c * 3 + 2] = v2;
}

extern "C" __global__ void leleka_gdn_prefill_conv_tiled(const float* __restrict__ hist,
                                                         const float* __restrict__ qkv,
                                                         const float* __restrict__ w, float* __restrict__ h,
                                                         int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
}

// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
extern "C" __global__ void leleka_gdn_prefill_conv_hist(float* __restrict__ next_hist,
                                                        const float* __restrict__ hist,
                                                        const float* __restrict__ qkv, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)];
    }
    next_hist[c * 3] = v[0]; next_hist[c * 3 + 1] = v[1]; next_hist[c * 3 + 2] = v[2];
}

extern "C" __global__ void leleka_gdn_prefill_l2(float* __restrict__ h, float eps) {
    // block (t, head) over the 32 q/k heads, 128 threads
    const int64_t t = blockIdx.y;
    const int head = blockIdx.x;
    float* x = h + t * C + head * S;
    const float v = x[threadIdx.x];
    float sq = warp_sum(v * v);
    __shared__ float part[4];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    x[threadIdx.x] = v * rsqrtf(ss + eps);
}

extern "C" __global__ void __launch_bounds__(CB * RG)
leleka_gdn_prefill_rec_cols_pipe(const float* __restrict__ state_in, float* __restrict__ state_out,
                                 const float* __restrict__ h, const float* __restrict__ gate,
                                 const float* __restrict__ beta, float* __restrict__ oc_out, int64_t T,
                                 unsigned* __restrict__ witness) {
    constexpr int NT = CB * RG, LPT = S / NT;   // threads, q/k rows loaded per thread
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    const size_t at = ((size_t) (rg * RPG) * HV + head) * S + col;
    const float* base_in = state_in + at;
    float* base_out = state_out + at;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base_in[r * rs];
    // Added integer-only witness (no arithmetic change): any register state value, the prior state and
    // every state after each token update, with an all-ones exponent sets status word `witness`.
    unsigned bad = 0;
#pragma unroll
    for (int r = 0; r < RPG; ++r) bad |= (__float_as_uint(s[r]) & 0x7f800000u) == 0x7f800000u;
    float nq[LPT], nk[LPT], nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * C;
#pragma unroll
        for (int u = 0; u < LPT; ++u) { nq[u] = ht[qh * S + tid + u * NT]; nk[u] = ht[HK * S + qh * S + tid + u * NT]; }
        nv = ht[2 * HK * S + head * S + col];
        ng = gate[t * HV + head];
        nb = beta[t * HV + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        float cq[LPT], ck[LPT];
#pragma unroll
        for (int u = 0; u < LPT; ++u) { cq[u] = nq[u]; ck[u] = nk[u]; }
        const float cv = nv, cg = ng, cbt = nb;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < LPT; ++u) { sq[tid + u * NT] = cq[u]; sk[tid + u * NT] = ck[u]; }
        __syncthreads();
        if (t + 1 < T) fetch(t + 1);
        const float g = __expf(cg);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
#pragma unroll
        for (int r = 0; r < RPG; ++r) bad |= (__float_as_uint(s[r]) & 0x7f800000u) == 0x7f800000u;
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) oc_out[t * HV * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base_out[r * rs] = s[r];
    if (bad) atomicOr(witness, 1u);
}

extern "C" __global__ void __launch_bounds__(S)
leleka_gdn_prefill_out_norm(const float* __restrict__ z, const float* __restrict__ gamma, float eps,
                            float* __restrict__ y, uint16_t* __restrict__ y16) {
    __shared__ float wsum[4];
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const size_t at = (size_t) t * HV * S + (size_t) head * S + col;
    const float oc = y[at];
    float sp = warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float v = oc * rsqrtf(ss / (float) S + eps) * gamma[col] * sigm(z[t * HV * S + head * S + col]);
    y[at] = v;
    y16[at] = hf(v);
}

// ---------------------------------------------------------------- tail of gr_mix_kernel (images of `mixed`)
// mixed_bf_lo may be null (the original passes a null mixed16_lo when STRATA_PREFILL_BF16X2 is off).
extern "C" __global__ void leleka_gdn_prefill_mixed_pack(const float* __restrict__ mixed,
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
extern "C" __global__ void leleka_gdn_prefill_zero(unsigned* out, unsigned words) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) out[i] = 0u;
}
// status[0] |= 1 when any of `words` F32 words has an all-ones exponent (inf or NaN).
extern "C" __global__ void leleka_gdn_prefill_finite_f32(const unsigned* source, unsigned* status, unsigned words) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    if ((source[i] & 0x7f800000u) == 0x7f800000u) atomicOr(status, 1u);
}
// status[0] |= 1 when any of `halves` FP16 values has an all-ones exponent (inf or NaN).
extern "C" __global__ void leleka_gdn_prefill_finite_f16(const uint16_t* source, unsigned* status, unsigned halves) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= halves) return;
    if ((source[i] & 0x7c00u) == 0x7c00u) atomicOr(status, 1u);
}
