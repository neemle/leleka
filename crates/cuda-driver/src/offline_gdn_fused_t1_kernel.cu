// STRA-169 candidate source: the selected T1 (single-token decode) fused GDN path of the Original Strata engine,
// verbatim. Default Original behaviour is `no_fused_gdn = false` (program/generate.cpp, core/layer.cpp 250/291/313/325),
// i.e. `fused_gdn_conv_l2` + `fused_gdn_ab` + `fused_gdn_step_norm` in place of the decomposed
// conv / L2 / alpha-beta / gate / step / out-norm launches.
//
// Origin: Strata 41cf05a0, src/kernels/cuda/fused_gdn.cu (Strata upstream commit recorded in third_party/strata/UPSTREAM.md):
//   gdn_conv_l2_kernel, gdn_ab_kernel, gdn_step_norm_kernel.
// The bodies below are the original statements unchanged. The ONLY edits:
//   * each original `__global__` kernel became a `__device__ __forceinline__` body of identical parameters and
//     statements, called by an `extern "C" __global__` entry that carries the original `__launch_bounds__`;
//   * the closed driver ABI carries at most eight scalar kernel parameters (gdn_native_batch_abi::MAX_ARGS), so the
//     entries bind the model constants that the original passed at run time (n_embd = 2560, h_k = 16, h_v = 48,
//     qk_heads = 2 * h_k = 32) and derive q/k/v from the single `h` operand exactly as the Original call site does
//     (`b.h`, `b.h + qk`, `b.h + 2 * qk`, qk = 128 * 16);
//   * zero / finite_f32 / copy_f32 are integer-only helpers (no inference arithmetic);
//   * two raw accumulator exponent classifications precede unchanged AB epilogues, with two private status words.
// Compile policy of the original: fused_gdn.cu is NOT in the --use_fast_math list of the Strata CMake (only the
// native_*.cu files are), so the default nvcc Release policy applies (-O3, fmad on):
//   nvcc -ptx -O3 -arch=sm_120 offline_gdn_fused_t1_kernel.cu -o offline_gdn_fused_t1.ptx
// The PTX, its length and sha256 are produced and pinned by the toolchain owner (see gdn_fused_t1.rs).
//
// Strata is MIT-licensed upstream code of its authors; see third_party/strata/UPSTREAM.md for the provenance record.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int S = 128;          // state size (rows = cols = 128)
constexpr int RG = 4;           // row groups
constexpr int RPG = S / RG;     // 32 rows per thread
constexpr int HK = 16;          // q/k heads
constexpr int HV = 48;          // value heads
constexpr int QK = S * HK;      // 2048: q at h[0..QK), k at h[QK..2QK), v at h[2QK..)
constexpr int N_EMBD = 2560;
constexpr int QK_HEADS = 2 * HK;  // fused_gdn_conv_l2(..., qk_heads = 2 * ssm_k_heads)

// ------------------------------------------------------------------------------------------ original bodies
__device__ __forceinline__ void gdn_step_norm_body(float* __restrict__ state, const float* __restrict__ q,
                                                   const float* __restrict__ k, const float* __restrict__ v,
                                                   const float* __restrict__ gate, const float* __restrict__ beta,
                                                   const float* __restrict__ z, const float* __restrict__ gamma,
                                                   float eps, float* __restrict__ y, int h_k, int h_v) {
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;          // 0..127
    const int rg = threadIdx.y;           // 0..3
    const int tid = rg * S + col;
    const int qh = head % h_k;
    if (tid < S) { sk[tid] = k[qh * S + tid]; sq[tid] = q[qh * S + tid]; }
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    __syncthreads();
    const float g = __expf(gate[head]);
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
    red[rg][col] = kv;
    __syncthreads();
    const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
    const float delta = (v[head * S + col] - g * kv_col) * beta[head];
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
        o = fmaf(s[r], sq[rg * RPG + r], o);
        base[r * row_stride] = s[r];
    }
    __syncthreads();                      // every thread has read red[] for kv_col
    red[rg][col] = o;
    __syncthreads();
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
        sq_part = oc * oc;
    }
    // RMS over the head's 128 outputs: warps of row group 0 are threads 0..127.
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = z[head * S + col];
        y[head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    }
}

__device__ __forceinline__ void gdn_conv_l2_body(float* __restrict__ hist, const float* __restrict__ qkv,
                                                 const float* __restrict__ w, float* __restrict__ h, int qk_heads,
                                                 float eps) {
    __shared__ float part[S / 32];
    const int c = blockIdx.x * S + threadIdx.x;
    const float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2], x = qkv[c];
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    hist[c * 3] = v1;
    hist[c * 3 + 1] = v2;
    hist[c * 3 + 2] = x;
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[c] = y;
}

__device__ __forceinline__ void gdn_ab_body(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                            const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                            const float* __restrict__ ssm_a, float* __restrict__ gate,
                                            float* __restrict__ beta, int n, int h_v, unsigned* raw_status) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float4 xa = *reinterpret_cast<const float4*>(x + j * 8);
        const float4 xb = *reinterpret_cast<const float4*>(x + j * 8 + 4);
        acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc); acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
        acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc); acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
        acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc); acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc); acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane != 0) return;
    // Integer-only safety guard: sigmoid can hide an infinite raw beta accumulator.
    if ((__float_as_uint(acc) & 0x7f800000u) == 0x7f800000u)
        atomicOr(raw_status + (is_beta ? 1 : 0), 1u);
    if (is_beta) {
        beta[r] = 1.0f / (1.0f + __expf(-acc));
    } else {
        const float v = acc + dt[r];
        const float sp = v > 20.0f ? v : log1pf(__expf(v));
        gate[r] = sp * ssm_a[r];
    }
}

}  // namespace

// ------------------------------------------------------------------------------------------ closed entries
// Launch: grid HV (48), block (S, RG) = (128, 4). `h` is the conv/L2 output [C]; q = h, k = h + QK, v = h + 2 QK.
extern "C" __global__ void __launch_bounds__(S * RG)
leleka_gdn_fused_step_norm(float* __restrict__ state, const float* __restrict__ h, const float* __restrict__ gate,
                           const float* __restrict__ beta, const float* __restrict__ z,
                           const float* __restrict__ gamma, float eps, float* __restrict__ y) {
    gdn_step_norm_body(state, h, h + QK, h + 2 * QK, gate, beta, z, gamma, eps, y, HK, HV);
}

// Launch: grid C / S (80), block S (128). `hist` is [channel][3] and is updated in place.
extern "C" __global__ void __launch_bounds__(S)
leleka_gdn_fused_conv_l2(float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                         float* __restrict__ h, float eps) {
    gdn_conv_l2_body(hist, qkv, w, h, QK_HEADS, eps);
}

// Launch: grid (2 * HV + 7) / 8 (12), block 256.
extern "C" __global__ void __launch_bounds__(256)
leleka_gdn_fused_ab(const float* __restrict__ x, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
                    const float* __restrict__ dt, const float* __restrict__ ssm_a, float* __restrict__ gate,
                    float* __restrict__ beta, unsigned* raw_status) {
    gdn_ab_body(x, wa, wb, dt, ssm_a, gate, beta, N_EMBD, HV, raw_status);
}

// ------------------------------------------------------------------------------------------ integer-only helpers
extern "C" __global__ void leleka_gdn_fused_zero(unsigned* out, unsigned words) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) out[i] = 0u;
}
// status[0] |= 1 when any of `words` F32 words has an all-ones exponent (inf or NaN).
extern "C" __global__ void leleka_gdn_fused_finite_f32(const unsigned* source, unsigned* status, unsigned words) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    if ((source[i] & 0x7f800000u) == 0x7f800000u) atomicOr(status, 1u);
}
// Bit-exact word copy (the immutable prior state seeds the in-place candidate state).
extern "C" __global__ void leleka_gdn_fused_copy_f32(const unsigned* source, unsigned* destination, unsigned words) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) destination[i] = source[i];
}

// Literal Original verify/fused per-token RG4 recurrence and raw oc readout.
// The same actual q/k values come from admitted normalized QK; v comes from H.
// Transport-only changes: immutable prior -> separate next and raw readout
// returned before the separately completed native norm; no floating operations
// of the Original recurrence/reduction are changed.
extern "C" __global__ void __launch_bounds__(S * RG)
leleka_gdn_fused_verify_replay_state(const float* state, const float* qk, const float* h,
                              const float* gate, const float* beta, float* next, float* y) {
    const float* q = qk; const float* k = qk + QK; const float* v = h + 2 * QK;
    constexpr int h_k = HK, h_v = HV;
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][S];
    const int head = blockIdx.x;
    const int col = threadIdx.x;          // 0..127
    const int rg = threadIdx.y;           // 0..3
    const int tid = rg * S + col;
    const int qh = head % h_k;
    if (tid < S) { sk[tid] = k[qh * S + tid]; sq[tid] = q[qh * S + tid]; }
    float s[RPG];
    const float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    __syncthreads();
    const float g = __expf(gate[head]);
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
    red[rg][col] = kv;
    __syncthreads();
    const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
    const float delta = (v[head * S + col] - g * kv_col) * beta[head];
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
        o = fmaf(s[r], sq[rg * RPG + r], o);
        next[((size_t) (rg * RPG + r) * HV + head) * S + col] = s[r];
    }
    __syncthreads();                      // every thread has read red[] for kv_col
    red[rg][col] = o;
    __syncthreads();
    if (rg == 0)
        y[head * S + col] = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
}
