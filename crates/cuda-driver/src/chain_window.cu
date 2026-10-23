// claude/chain-kernels: latency-hoisted, bit-identical variants of the verify-window kernels that sit on the decode chain
// (docs/chain-kernels.md).  Every kernel here computes EVERY output with the same operations in the same order as the
// kernel it replaces (original_verify.cu, mtp_original_full_fused_gr.cu); only the issue order of independent loads, the
// block shape and the number of launches change.  Selected at record time by LELEKA_CHAIN_* switches.
//
// Compile flags (same as the sources they derive from): -ptx -O3 -arch=sm_120 --fmad=true --ftz=false -std=c++17
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <cuda_fp16.h>
#include <cfloat>
#include "strata/kernels/fused_gr.hpp"

using strata::kernels::FusedGrArgs;
constexpr int kFusedGrMaxT = strata::kernels::kFusedGrMaxT;

namespace {

__device__ __forceinline__ void strata_spin_pause() {
    __nanosleep(100);
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// 8 bf16 packed in a uint4 against 8 floats (fused_gr.cu `dot8`).
__device__ __forceinline__ float dot8(const uint4 w, const float* x) {
    float acc = 0.0f;
    const uint32_t v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc = fmaf(__uint_as_float(v[j] << 16), x[2 * j], acc);
        acc = fmaf(__uint_as_float(v[j] & 0xffff0000u), x[2 * j + 1], acc);
    }
    return acc;
}

constexpr int N = 2560;
constexpr int HC = 4;
constexpr int D = N * HC;
constexpr int LR = 320;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
    float* xn;
    int T;
};

}  // namespace

static_assert(sizeof(FusedGrArgs) == 112, "Original FusedGrArgs ABI");
static_assert(sizeof(GrMulti) == 912, "Original GrMulti ABI");

// ------------------------------------------------------------------------------------------------------------------
// plan copy from mapped host memory: the Original's `verify_copy_i32_from_mapped_kernel` issued one volatile load per
// thread per round trip (648 words / 128 threads = 6 PCIe round trips).  Here all words of a round are loaded first.
// ------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void chain_copy_i32_from_mapped_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n) {
    // block of up to 1024 threads: n <= 8 * blockDim in one batch, anything larger loops over batches
    for (int base = 0; base < n; base += 8 * blockDim.x) {
        int32_t v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = base + k * blockDim.x + threadIdx.x;
            v[k] = i < n ? src[i] : 0;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = base + k * blockDim.x + threadIdx.x;
            if (i < n) dst[i] = v[k];
        }
    }
}

// `verify_wait_flag_ge_kernel` + `verify_copy_i32_from_mapped_kernel` in ONE launch (the plan block follows its flag).
extern "C" __global__ void chain_wait_copy_i32_kernel(const volatile uint32_t* flag, uint32_t value, int32_t* __restrict__ dst,
                                                       const volatile int32_t* src, int n) {
    if (threadIdx.x == 0) {
        while (*flag < value) strata_spin_pause();
        __threadfence_system();
    }
    __syncthreads();
    for (int base = 0; base < n; base += 8 * blockDim.x) {
        int32_t v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = base + k * blockDim.x + threadIdx.x;
            v[k] = i < n ? src[i] : 0;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = base + k * blockDim.x + threadIdx.x;
            if (i < n) dst[i] = v[k];
        }
    }
}

// `verify_copy_rows_from_mapped_kernel`: rows of the CPU leg's partial outputs, zero-filled where the row is a hit row.
// The hit test is spread over the block, and the row's float4 are loaded before any is stored (5 PCIe round trips -> 1).
extern "C" __global__ void chain_copy_rows_from_mapped_kernel(float4* __restrict__ dst, const volatile float4* src, int64_t row4,
                                                               const int32_t* __restrict__ hit_rows, const int32_t* __restrict__ count) {
    const int row = blockIdx.x;
    const int c = *count;
    int h = 0;
    for (int i = threadIdx.x; i < c; i += blockDim.x) h |= hit_rows[i] == row;
    const int hit = __syncthreads_or(h);
    float4* d = dst + (int64_t) row * row4;
    if (hit) {
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x) d[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        const volatile float4* sr = src + (int64_t) row * row4;
        for (int64_t base = 0; base < row4; base += 8 * (int64_t) blockDim.x) {
            float4 v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int64_t i = base + k * (int64_t) blockDim.x + threadIdx.x;
                if (i < row4) v[k] = const_cast<const float4*>(sr)[i];
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int64_t i = base + k * (int64_t) blockDim.x + threadIdx.x;
                if (i < row4) d[i] = v[k];
            }
        }
    }
}

// `verify_doorbell_publish_kernel` with the device reads of a round issued before the host-memory stores.
extern "C" __global__ void chain_doorbell_publish_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                                          const float* __restrict__ w, int n, int k, float* x_out, int32_t* ids_out,
                                                          float* w_out, uint32_t* seq) {
    for (int base = 0; base < n; base += 8 * blockDim.x) {
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = base + j * blockDim.x + threadIdx.x;
            if (i < n) v[j] = x[i];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = base + j * blockDim.x + threadIdx.x;
            if (i < n) x_out[i] = v[j];
        }
    }
    if ((int) threadIdx.x < k) { ids_out[threadIdx.x] = ids[threadIdx.x]; w_out[threadIdx.x] = w[threadIdx.x]; }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
    }
}

// ------------------------------------------------------------------------------------------------------------------
// GDN alpha / beta gates (`verify_gdn_ab_multi_kernel`): one warp per row; the ten weight chunks of a lane are loaded
// first (the Original loaded chunk j, then the activations of every token, then chunk j + 32 ...).  The per-lane
// accumulation order (chunk j ascending, token t independent) is unchanged.  n == 2560 is the fast path.
// ------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) chain_gdn_ab_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                                             const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                                                             const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                                             float* __restrict__ beta, int n, int h_v, int T) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int t = 0; t < kFusedGrMaxT; ++t) acc[t] = 0.0f;
    constexpr int CH = 2560 / 8 / 32;  // 10 chunks per lane
    if (n == 2560) {
        uint4 wv[CH];
#pragma unroll
        for (int q = 0; q < CH; ++q) wv[q] = __ldg(w4 + lane + 32 * q);
#pragma unroll
        for (int q = 0; q < CH; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int t = 0; t < kFusedGrMaxT; ++t) {
                if (t >= T) break;
                const float* xt = x + (size_t) t * n;
                const float4 xa = *reinterpret_cast<const float4*>(xt + j * 8);
                const float4 xb = *reinterpret_cast<const float4*>(xt + j * 8 + 4);
                float a = acc[t];
                a = fmaf(__uint_as_float(wv[q].x << 16), xa.x, a); a = fmaf(__uint_as_float(wv[q].x & 0xffff0000u), xa.y, a);
                a = fmaf(__uint_as_float(wv[q].y << 16), xa.z, a); a = fmaf(__uint_as_float(wv[q].y & 0xffff0000u), xa.w, a);
                a = fmaf(__uint_as_float(wv[q].z << 16), xb.x, a); a = fmaf(__uint_as_float(wv[q].z & 0xffff0000u), xb.y, a);
                a = fmaf(__uint_as_float(wv[q].w << 16), xb.z, a); a = fmaf(__uint_as_float(wv[q].w & 0xffff0000u), xb.w, a);
                acc[t] = a;
            }
        }
    } else {
        for (int j = lane; j < n / 8; j += 32) {
            const uint4 wv = __ldg(w4 + j);
#pragma unroll
            for (int t = 0; t < kFusedGrMaxT; ++t) {
                if (t >= T) break;
                const float* xt = x + (size_t) t * n;
                const float4 xa = *reinterpret_cast<const float4*>(xt + j * 8);
                const float4 xb = *reinterpret_cast<const float4*>(xt + j * 8 + 4);
                float a = acc[t];
                a = fmaf(__uint_as_float(wv.x << 16), xa.x, a); a = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, a);
                a = fmaf(__uint_as_float(wv.y << 16), xa.z, a); a = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, a);
                a = fmaf(__uint_as_float(wv.z << 16), xb.x, a); a = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, a);
                a = fmaf(__uint_as_float(wv.w << 16), xb.z, a); a = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, a);
                acc[t] = a;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kFusedGrMaxT; ++t) {
        if (t >= T) break;
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// hyper-connection read (staged variant of the Original): norm / down / up
// ------------------------------------------------------------------------------------------------------------------

// `gr_norm_split_kernel` (mtp_scalar_gr_split): the same per-thread elements in the same order for the sum of squares,
// but the R' values are kept in registers for the second pass instead of being re-read from global memory.
extern "C" __global__ void __launch_bounds__(THREADS) chain_gr_split(GrMulti m) {
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    const FusedGrArgs& a = m.a[blockIdx.x];
    const int c = blockIdx.y;
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    constexpr int NM = D / (THREADS * 4);  // 10 rounds of the original loop
    float4 rr[NM];
    float ss = 0.0f;
#pragma unroll
    for (int mm = 0; mm < NM; ++mm) {
        const int i = t * 4 + mm * (THREADS * 4);
        if (i / N != c) continue;
        const int d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        rr[mm] = r;
        const float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        ss += sq;
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    __syncthreads();
    const float rs = s_rs;
#pragma unroll
    for (int mm = 0; mm < NM; ++mm) {
        const int i = t * 4 + mm * (THREADS * 4);
        if (i / N != c) continue;
        const float4 r = rr[mm];
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        const float px = r.x * g.x, py = r.y * g.y, pz = r.z * g.z, pw = r.w * g.w;
        *reinterpret_cast<float4*>(xn + i) = make_float4(px * rs, py * rs, pz * rs, pw * rs);
    }
}

// `gr_up_multi_kernel`: COLS columns per block (x 4 streams).  The weight rows and epilogue inputs of ALL of a warp's rows
// are loaded before the first dot (the Original loaded them row by row behind the previous row's dependent reduction).
template <int COLS>
__device__ __forceinline__ void gr_up_body(const GrMulti& m) {
    constexpr int ROWS = HC * COLS;
    constexpr int RPW = ROWS / WARPS;
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int d0 = blockIdx.x * COLS;
    uint4 wa[RPW], wb[RPW];
    float rv[RPW], wn[RPW], rsc[RPW], bo[RPW], ip[RPW];
    bool apply = false;
    if (lane < T) apply = m.a[lane].apply;
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int r = warp + q * WARPS;
        const int c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        wa[q] = __ldg(w4 + lane);
        wb[q] = lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        rv[q] = wn[q] = rsc[q] = bo[q] = ip[q] = 0.0f;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv[q] = a.R[i];
            wn[q] = a.w_norm[i];
            rsc[q] = a.rs[c];
            if (apply) { bo[q] = a.bo_prev[d0 + dd]; ip[q] = a.inj_prev[c]; }
        }
    }
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int r = warp + q * WARPS;
        const int c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            float acc = dot8(wa[q], lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8(wb[q], lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            float rvq = rv[q];
            if (apply) {
                rvq = fmaf(bo[q], 2.0f * sigmoidf_(ip[q] / (float) HC), rvq);
                m.a[lane].R_out[i] = rvq;
            }
            const float x = rvq * wn[q] * rsc[q];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * COLS; i += THREADS) {
        const int k = i / COLS, col = i - k * COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}
extern "C" __global__ void __launch_bounds__(THREADS) chain_gr_up16(GrMulti m) { gr_up_body<16>(m); }
extern "C" __global__ void __launch_bounds__(THREADS) chain_gr_up8(GrMulti m) { gr_up_body<8>(m); }

// ------------------------------------------------------------------------------------------------------------------
// QSA decode attention chunk (`leleka_qsa_decode_chunk`, qsa_native_decode.cu, INT8 KV mode 1).  The Original walks a
// block's 64 cells one dependent global load at a time in both phases (~40 us for 64 cells); here the loads of a whole
// round (the warp's 8 key rows / the 8 value rows of the PV loop) are issued before the first FMA.  Every sum is formed
// in the same order as before (per head: lanes xor-reduced; PV: cells ascending, masked cells skipped), so the outputs
// are bit-identical.
// ------------------------------------------------------------------------------------------------------------------
namespace {
constexpr int Q_HD = 256, Q_G = 12, Q_CHUNK = 64, Q_THREADS = 256, Q_WARPS = Q_THREADS / 32, Q_GROUP = 64, kStepCount = 4, kStepWidth = 3;
__device__ __forceinline__ float warp_sum_q(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max_q(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
}  // namespace

extern "C" __global__ void __launch_bounds__(Q_THREADS) chain_qsa_decode_chunk(
    const float* __restrict__ q, const int8_t* kq, const int8_t* vq, const uint16_t* ks, const uint16_t* vs, const int32_t* table,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * Q_G) * Q_HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[Q_G][Q_HD];
    __shared__ float sp[Q_G][Q_CHUNK];
    __shared__ long long srow[Q_CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * Q_CHUNK;
    const int n_here = min(Q_CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < Q_G) { part_m[slot * Q_G + t] = -FLT_MAX; part_l[slot * Q_G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < Q_G * Q_HD; i += Q_THREADS) sq[i / Q_HD][i % Q_HD] = q[(size_t) (kvh * Q_G) * Q_HD + i];
    if (t < Q_CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: warp w takes cells w, w+8, ... (8 per warp); load every key row of the warp first.
    constexpr int CPW = Q_CHUNK / Q_WARPS;  // 8
    uint2 kraw[CPW];
    float ksc[CPW];
#pragma unroll
    for (int i = 0; i < CPW; ++i) {
        const int c = warp + i * Q_WARPS;
        kraw[i] = make_uint2(0, 0);
        ksc[i] = 0.0f;
        if (c < n_here && srow[c] >= 0) {
            const long long row = srow[c];
            const uint16_t sbits = ks[row * (Q_HD / Q_GROUP) + (lane * 8) / Q_GROUP];
            ksc[i] = __half2float(__ushort_as_half(sbits));
            kraw[i] = *reinterpret_cast<const uint2*>(kq + row * Q_HD + lane * 8);
        }
    }
#pragma unroll
    for (int i = 0; i < CPW; ++i) {
        const int c = warp + i * Q_WARPS;
        if (c >= n_here || srow[c] < 0) {
            if (lane < Q_G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        float k8[8];
        const int8_t* cc = reinterpret_cast<const int8_t*>(&kraw[i]);
#pragma unroll
        for (int j = 0; j < 8; ++j) k8[j] = (float) cc[j] * ksc[i];
#pragma unroll
        for (int h = 0; h < Q_G; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = warp_sum_q(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();
    for (int h = warp; h < Q_G; h += Q_WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_q(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum_q(ea + eb);
        if (lane == 0) { part_m[slot * Q_G + h] = m; part_l[slot * Q_G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads; rounds of 8 cells with all loads in flight.
    float acc[Q_G];
#pragma unroll
    for (int h = 0; h < Q_G; ++h) acc[h] = 0.0f;
    constexpr int R = 8;
    for (int cb = 0; cb < n_here; cb += R) {
        float v[R];
        bool ok[R];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const int c = cb + j;
            ok[j] = c < n_here && srow[c] >= 0;
            v[j] = 0.0f;
            if (ok[j]) {
                const float sc = __half2float(__ushort_as_half(vs[srow[c] * (Q_HD / Q_GROUP) + t / Q_GROUP]));
                v[j] = (float) vq[srow[c] * Q_HD + t] * sc;
            }
        }
#pragma unroll
        for (int j = 0; j < R; ++j) {
            if (!ok[j]) continue;
#pragma unroll
            for (int h = 0; h < Q_G; ++h) acc[h] = fmaf(sp[h][cb + j], v[j], acc[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < Q_G; ++h) part_acc[((size_t) slot * Q_G + h) * Q_HD + t] = acc[h];
}
