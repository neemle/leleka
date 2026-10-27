// Offline compilation source; not a runtime/toolkit dependency.
// EXPERIMENTAL fused split-K decode attention for the lossy / unqualified KV formats: KV_MODE 2 (Q4_0 K and V,
// rotated), 3 (hybrid K8V4: INT8 K, rotated Q4_0 V) and 4 (keyless: V-only INT8, positional key reconstruction
// from V with the rope tables, optionally M-RoPE positions). The caller rotates the query (mode 2) and rotates
// the output back (modes 2 and 3) with the FWHT kernel (experimental_kv_q4.cu); the Original does this in
// layer.cpp / verify.cpp / prefill.cpp. Off by default; the driver refuses this program without an explicit
// ExperimentalOptIn (experimental.rs). The fp16 and INT8 modes of the Original kernel are NOT instantiated here
// (INT8 is qsa_native_decode.cu; fp16 is not part of the Rust runtime).
//
// LITERAL PORT of engine/strata/src/kernels/cuda/qsa_decode_attn.cu: warp_sum, warp_max, load8_*, load8<>,
// attn_chunk_kernel<> and attn_merge_kernel BODIES are byte-identical to the Original's
// (experimental_attn.rs::literal_bodies_match_the_original), as are the constants and mrope_pos. Edits: the
// `__global__` kernels became `__device__ ..._body` functions with the same parameters, called by
// `extern "C" __global__` entries with a flat ABI that rebuilds QsaAttnPools from pointers (the unused pools
// stay null, exactly the Original's per-mode QsaAttnPools); the scale argument is the host wrapper's constant
// `1.0f / sqrtf((float) HD)`; geometry guards and scratch arithmetic (`qsa_decode_attn_batch`,
// `qsa_decode_attn_scratch_floats`) are Rust (experimental_attn.rs). A null pointer argument is a 64-bit zero.
//
// Entries (grid / block):
//   leleka_qsa_attn_chunk_m2 / _m3 / _m4   (n_chunks, n_head_kv, n_q) / 256
//   leleka_qsa_attn_merge                  (n_head, n_q) / 256
//
// STATUS: NOT COMPILED OR RUN (no nvcc here). PTX pin is zero until Root freezes it. Intended offline compile:
// nvcc 12.8.93 -ptx -O3 -arch=sm_120, precise math (the Original builds qsa_decode_attn.cu with default flags).
#include <cuda_fp16.h>

#include <cfloat>
#include <cstdint>
#include <cmath>
#include <cstring>

namespace strata {
namespace kernels {

enum QsaStep : int {
    kStepPos = 0,     // the new cell's sequence position
    kStepNKv = 1,
    kStepNBid = 2,
    kStepWidth = 3,   // how many cells the selection returns
    kStepCount = 4,
};

inline constexpr int KV_Q8_GROUP = 64;
inline constexpr int QK4_0 = 32;

#pragma pack(push, 1)
struct block_q4_0 {
    uint16_t d;             // scale (fp16 bits)
    uint8_t qs[QK4_0 / 2];  // 32 4-bit codes: element j in the low nibble of qs[j], j + 16 in the high one
};
#pragma pack(pop)

struct QsaAttnPools {
    bool without_key = false;
    const float* keyless_cos = nullptr;
    const float* keyless_sin = nullptr;
    int keyless_n_rot = 0;
    const int32_t* keyless_mrope = nullptr; // optional per-cell time/height/width positions
    const uint16_t* k_pool = nullptr;   ///< fp16 [page][kv_head][page_size][head_dim], or null when int8
    const uint16_t* v_pool = nullptr;
    const int8_t* k_q = nullptr;        ///< int8 codes, same layout
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;  ///< fp16 [page][kv_head][page_size][head_dim / 64]
    const uint16_t* v_scale = nullptr;
    const uint8_t* k_q4 = nullptr;      ///< q4_0 block_q4_0 [page][kv_head][page_size][head_dim / 32 * 18]
    const uint8_t* v_q4 = nullptr;
    const int32_t* page_table = nullptr;
};

/// ggml rope_multi, is_imrope, sections {11, 11, 10, 0}: sector = pair % 32; sector % 3 == 1 -> h (sector < 33),
/// == 2 -> w (sector < 30), == 0 -> t (sector < 33).  For pairs 0..31 all three bounds hold, so it is pair % 3.
__device__ __forceinline__ int mrope_pos(const int32_t* tab, int pos, int pair) {
    return tab ? __ldg(tab + (size_t) pos * 3 + pair % 3) : pos;
}

namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = 12;            // query heads per KV head (24 / 2)
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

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

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] >> 4) - 8) * d;
    }
}
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1 || KV_MODE == 4) load8_q8(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

template <int KV_MODE>
__device__ __forceinline__ void attn_chunk_kernel_body(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads
    __shared__ float sp[G][CHUNK];                // scores, then probabilities
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<KV_MODE>(p, KV_MODE == 4, srow[c], lane * 8, k8);
        if constexpr (KV_MODE == 4) {
            const int d0 = lane * 8, half = p.keyless_n_rot / 2;
            if (d0 < p.keyless_n_rot) {
                float paired[8];
                load8_q8(p, true, srow[c], d0 < half ? d0 + half : d0 - half, paired);
                const int cell = ids[c0 + c];
                for (int d = 0; d < 8; ++d) {
                    const int pair = (d0 + d) % half;
                    const int rotary_pos = mrope_pos(p.keyless_mrope, cell, pair);
                    const float co = p.keyless_cos[(size_t)rotary_pos * half + pair];
                    const float si = p.keyless_sin[(size_t)rotary_pos * half + pair];
                    k8[d] = d0 < half ? k8[d]*co - paired[d]*si : k8[d]*co + paired[d]*si;
                }
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = warp_sum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        float v;
        if constexpr (KV_MODE == 0) {
            v = __half2float(__ushort_as_half(p.v_pool[srow[c] * HD + t]));
        } else if constexpr (KV_MODE == 1 || KV_MODE == 4) {
            const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
            v = (float) p.v_q[srow[c] * HD + t] * sc;
        } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + srow[c] * bytes_per_head) + b;
            const float d = __half2float(__ushort_as_half(blk->d));
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = blk->qs[j];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            v = (float) nibble * d;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

__device__ __forceinline__ void attn_merge_kernel_body(const float* __restrict__ part_acc,
                                                        const float* __restrict__ part_m,
                                                        const float* __restrict__ part_l, int n_chunks,
                                                        float* __restrict__ attn, long long scratch_stride = 0) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

}  // namespace
}  // namespace kernels
}  // namespace strata

using namespace strata::kernels;

extern "C" __global__ void __launch_bounds__(256) leleka_qsa_attn_chunk_m2(
    const float* __restrict__ q, const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ step, int n_kv_heads, int page_size,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap,
    long long scratch_stride) {
    QsaAttnPools p;
    p.k_q4 = k_q4;
    p.v_q4 = v_q4;
    p.page_table = page_table;
    attn_chunk_kernel_body<2>(q, p, ids, step, n_kv_heads, page_size, 1.0f / sqrtf((float) HD), part_acc, part_m,
                              part_l, n_chunks, cap, scratch_stride);
}

extern "C" __global__ void __launch_bounds__(256) leleka_qsa_attn_chunk_m3(
    const float* __restrict__ q, const int8_t* k_q, const uint16_t* k_scale, const uint8_t* v_q4,
    const int32_t* page_table, const int32_t* __restrict__ ids, const int32_t* __restrict__ step, int n_kv_heads,
    int page_size, float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int cap, long long scratch_stride) {
    QsaAttnPools p;
    p.k_q = k_q;
    p.k_scale = k_scale;
    p.v_q4 = v_q4;
    p.page_table = page_table;
    attn_chunk_kernel_body<3>(q, p, ids, step, n_kv_heads, page_size, 1.0f / sqrtf((float) HD), part_acc, part_m,
                              part_l, n_chunks, cap, scratch_stride);
}

extern "C" __global__ void __launch_bounds__(256) leleka_qsa_attn_chunk_m4(
    const float* __restrict__ q, const int8_t* v_q, const uint16_t* v_scale, const int32_t* page_table,
    const float* keyless_cos, const float* keyless_sin, const int32_t* keyless_mrope, int keyless_n_rot,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ step, int n_kv_heads, int page_size,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap,
    long long scratch_stride) {
    QsaAttnPools p;
    p.without_key = true;
    p.v_q = v_q;
    p.v_scale = v_scale;
    p.page_table = page_table;
    p.keyless_cos = keyless_cos;
    p.keyless_sin = keyless_sin;
    p.keyless_mrope = keyless_mrope;
    p.keyless_n_rot = keyless_n_rot;
    attn_chunk_kernel_body<4>(q, p, ids, step, n_kv_heads, page_size, 1.0f / sqrtf((float) HD), part_acc, part_m,
                              part_l, n_chunks, cap, scratch_stride);
}

extern "C" __global__ void __launch_bounds__(256) leleka_qsa_attn_merge(
    const float* __restrict__ part_acc, const float* __restrict__ part_m, const float* __restrict__ part_l,
    int n_chunks, float* __restrict__ attn, long long scratch_stride) {
    attn_merge_kernel_body(part_acc, part_m, part_l, n_chunks, attn, scratch_stride);
}
