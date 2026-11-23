// Offline compilation source; not a runtime/toolkit dependency.
// INT8 KV cache append and gather kernels, in the forms the EXPERIMENTAL cache variants need:
//   * V-only (keyless, `STRATA_KEYLESS_ROUTING`): `k_q == nullptr` writes only V (`is_v` is forced) and the
//     launch uses z-extent 1;
//   * K8V4 hybrid (`--kv k8v4`): the INT8 K half, with the unused half's pointers folded onto the used pool
//     (`kv_append_q8_step(k_q, k_q, k_scale, k_scale, ..., kcur, kcur)`, layer.cpp), a bit-identical duplicate
//     write, so no kernel variants exist.
// Both are lossy/unqualified and off by default; the driver refuses this program without an explicit
// ExperimentalOptIn (experimental.rs). The production INT8 path of the Rust runtime does not use this file.
//
// LITERAL PORT of engine/strata/src/kernels/cuda/kv_q8.cu. Kernel BODIES are byte-identical to the Original's
// (experimental_kv.rs::literal_bodies_match_the_original). Edits: each `__global__` kernel became a
// `__device__ ..._body` function with the same parameters called by an `extern "C" __global__` entry with a
// flat pointer/integer ABI (KvHostPools rebuilt from pointers; a null pointer argument is a 64-bit zero);
// launch geometry and validate() live in Rust; KvHostPools/f16 conversions are copied from the Original headers.
//
// Entries (grid / block):
//   leleka_kv_append_q8_step  (n_head_kv, head_dim / 64, k_q ? 2 : 1) / 64
//   leleka_kv_gather_q8_step  ceil(max_ids * n_head_kv * (head_dim / 4) / 256) / 256
//
// RE-SYNC 2026-11-03 (Strata pin 41cf05a0): kv_append_q8_kernel became `template <bool MULTI>` with `step_stride` /
// `cur_stride` (the Original's S26 multi-token append); the body is copied verbatim and the entry instantiates the
// single-token form (MULTI = false, strides 0), the old behaviour bit for bit, with its ABI unchanged. The MULTI
// branch is therefore not instantiated here. The Original's 8-wide gather (kv_gather_q8_wide_kernel) exists only
// under STRATA_EXPERIMENTAL_SM60 and is not part of this sm_120 program (tests/literal_port.rs lists it as excluded).
// Not compiled after the re-sync (no nvcc on that host): the sealed PTX is the 2026-10-15 build of the previous source
// and experimental::PENDING_RESEAL makes the program refuse to open until the server reseals it.
// Sealed 2026-10-15 with nvcc 13.2.86 -ptx -O3 -arch=sm_120 -std=c++17, precise math (the Original builds kv_q8.cu with
// default flags); recipe in docs/cuda-seal-plan-additions-experimental.json.
#include <cstdint>
#include <cstring>

#define STRATA_HD __host__ __device__

namespace strata {
namespace kernels {

enum QsaStep : int {
    kStepPos = 0,     // the new cell's sequence position
    kStepNKv = 1,
    kStepNBid = 2,
    kStepWidth = 3,   // how many cells the selection returns
    kStepCount = 4,
};

struct KvHostPools {
    uint16_t* k_pool = nullptr;   ///< fp16 mode
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;        ///< int8 mode: codes
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;  ///< int8 mode: fp16 scale per 64 values
    uint16_t* v_scale = nullptr;
    uint8_t* k_q4 = nullptr;      ///< q4_0 mode (kv_q4.hpp): block_q4_0 codes, 144 B per cell and head
    uint8_t* v_q4 = nullptr;
    bool present() const { return k_pool != nullptr || k_q != nullptr || k_q4 != nullptr || v_q != nullptr; }
};

inline constexpr int KV_Q8_GROUP = 64;

/// Round-to-nearest-even f32 -> fp16, returned as raw bits.
STRATA_HD inline uint16_t f16_from_f32(float f) {
    uint32_t x;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&x, &f, 4);
#else
    std::memcpy(&x, &f, 4);
#endif
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    int exp = (int) rawexp - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    // TWO different things reach here and they must not be conflated: an f32 inf/NaN (raw exponent 255) stays
    // an inf/NaN, and a FINITE value too large for fp16 (1e30) SATURATES TO INF.  The version of this function
    // in quantize_act.cu and shared_expert.cu tests `if (exp >= 31) return sign | 0x7C00 | (man ? 0x200 : 0)`
    // and therefore returns a NaN for every overflowing finite value - which their own fixtures cannot see,
    // because all of their values are O(1).  Round 198's numpy oracle caught it here on the first run (1e30,
    // 65536, 1e45: numpy says inf, the conflated test said NaN).
    if (rawexp == 0xFFu) return (uint16_t) (sign | 0x7C00u | (man ? 0x200u : 0u));   // inf, or a quiet/NaN
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);                             // finite overflow -> inf
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;                                // underflows to a signed zero
        man |= 0x800000u;                                                     // restore the implicit 1
        const uint32_t sh = (uint32_t) (14 - exp);
        uint32_t h = (man >> sh) & 0x3FFu;
        const uint32_t rem = man & ((1u << sh) - 1u);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    uint16_t h = (uint16_t) (sign | ((uint32_t) exp << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;                   // the carry may bump the exponent
    return h;
}

/// Exact fp16 bits -> f32.  No rounding, no exceptions: every one of the 65,536 inputs maps to a value f32
/// represents exactly, including the subnormals (which is why the `ex == 0` case cannot be skipped).
STRATA_HD inline float f32_from_f16(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t out;
    if (ex == 0) {
        // Subnormal or zero.  The value is `man * 2^-24`, so after `s` left shifts the leading 1 reaches bit
        // 10 and the value is `(1 + frac) * 2^(-14-s)`: the f32 exponent field is 113 - s and `frac` is the low
        // ten bits.  Flushing these to zero - which the two private copies of this function in the tree do -
        // maps 0x0001 to 0.0 instead of 2^-24, a 100% relative error on any KL-quant scale that lands here.
        if (man == 0) {
            out = sign;
        } else {
            uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++s; }
            out = sign | ((uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&f, &out, 4);
#else
    std::memcpy(&f, &out, 4);
#endif
    return f;
}

namespace {

// One block = one 64-value group of one KV head of K (blockIdx.z = 0) or V (1); 64 threads, one value each.
// MULTI (S26 STRATA_LFUSE): blockIdx.z = 2 * token + (K / V); token j reads step + j * step_stride and its rows at
// kcur / vcur + j * cur_stride - every token's code is the single launch's
template <bool MULTI = false>
__device__ __forceinline__ void kv_append_q8_kernel_body(int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
                                    uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                    const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                                    int head_dim, int page_size, KvHostPools host, int step_stride = 0,
                                    int cur_stride = 0) {
    if constexpr (MULTI) {
        const int j = blockIdx.z >> 1;
        step += (size_t) j * step_stride; kcur += (size_t) j * cur_stride; vcur += (size_t) j * cur_stride;
    }
    const long long pos = (long long) __ldg(step + kStepPos);
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const bool is_v = k_q == nullptr || (MULTI ? (blockIdx.z & 1) == 1 : blockIdx.z == 1);   // k_q == nullptr: V-only (keyless) arm
    const int groups = head_dim / KV_Q8_GROUP;
    const float x = (is_v ? vcur : kcur)[h * head_dim + g * KV_Q8_GROUP + t];
    // max |x| over the 64 values: two warps, then combine through shared memory in a fixed order
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float warp_max[2];
    if ((t & 31) == 0) warp_max[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const uint16_t sbits = f16_from_f32(amax / 127.0f);
    const float sf = f32_from_f16(sbits);                          // quantize against the STORED scale
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    // KV streaming: the host copy (identity layout) always, the VRAM page only if the block is resident
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? v_q : k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
    }
    if ((is_v ? host.v_q : host.k_q) != nullptr) {
        const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? host.v_q : host.k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? host.v_scale : host.k_scale)[row * groups + g] = sbits;
    }
}

// One thread = 4 consecutive values of one cell and head (as the FP16 gather does with uint2).  This is the gather
// the ready-made engine runs; the experimental build's 8-wide kernel is below it.
__device__ __forceinline__ void kv_gather_q8_kernel_body(const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q,
                                    const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int per = head_dim / 4;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const int rem = (int) (i % (kv_heads * (long long) per));
    const int h = rem / per, q4 = rem - h * per;
    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
    const int d = q4 * 4;
    const int groups = head_dim / KV_Q8_GROUP;
    const float ks = f32_from_f16(k_scale[row * groups + d / KV_Q8_GROUP]);
    const float vs = f32_from_f16(v_scale[row * groups + d / KV_Q8_GROUP]);
    const char4 kc = reinterpret_cast<const char4*>(k_q + row * head_dim)[q4];
    const char4 vc = reinterpret_cast<const char4*>(v_q + row * head_dim)[q4];
    ushort4 ko, vo;
    ko.x = f16_from_f32((float) kc.x * ks); ko.y = f16_from_f32((float) kc.y * ks);
    ko.z = f16_from_f32((float) kc.z * ks); ko.w = f16_from_f32((float) kc.w * ks);
    vo.x = f16_from_f32((float) vc.x * vs); vo.y = f16_from_f32((float) vc.y * vs);
    vo.z = f16_from_f32((float) vc.z * vs); vo.w = f16_from_f32((float) vc.w * vs);
    const long long dst = (id * kv_heads + h) * (long long) per + q4;
    reinterpret_cast<ushort4*>(k_scratch)[dst] = ko;
    reinterpret_cast<ushort4*>(v_scratch)[dst] = vo;
}

}  // namespace
}  // namespace kernels
}  // namespace strata

using namespace strata::kernels;

extern "C" __global__ void __launch_bounds__(64) leleka_kv_append_q8_step(
    int8_t* __restrict__ k_q, int8_t* __restrict__ v_q, uint16_t* __restrict__ k_scale,
    uint16_t* __restrict__ v_scale, const int32_t* __restrict__ table, const int32_t* __restrict__ step,
    const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads, int head_dim, int page_size,
    int8_t* host_k_q, int8_t* host_v_q, uint16_t* host_k_scale, uint16_t* host_v_scale) {
    KvHostPools host{};
    host.k_q = host_k_q;
    host.v_q = host_v_q;
    host.k_scale = host_k_scale;
    host.v_scale = host_v_scale;
    kv_append_q8_kernel_body(k_q, v_q, k_scale, v_scale, table, step, kcur, vcur, kv_heads, head_dim, page_size, host);
}

extern "C" __global__ void __launch_bounds__(256) leleka_kv_gather_q8_step(
    const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q, const uint16_t* __restrict__ k_scale,
    const uint16_t* __restrict__ v_scale, const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size, uint16_t* __restrict__ k_scratch,
    uint16_t* __restrict__ v_scratch) {
    kv_gather_q8_kernel_body(k_q, v_q, k_scale, v_scale, table, ids, step, kv_heads, head_dim, page_size, k_scratch,
                             v_scratch);
}
