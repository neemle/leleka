// Offline compilation source; not a runtime/toolkit dependency.
// EXPERIMENTAL, LOSSY: Q4_0 KV cache kernels (`--kv q4_0`, hybrid `--kv k8v4`'s V half) and the orthonormal
// 256-point Walsh-Hadamard transform they rely on. Off by default; the driver refuses to open this program
// without an explicit ExperimentalOptIn for a mode that needs it (experimental.rs).
//
// LITERAL PORT of Strata 41cf05a0, src/kernels/cuda/kv_q4.cu (Original, PR #21). Every kernel BODY below is
// byte-identical to the Original's (experimental_kv.rs::literal_bodies_match_the_original compares them).
// The only edits:
//   1. each `__global__` kernel became a `__device__ ..._body` function with the same parameters, called by
//      an `extern "C" __global__` entry with a flat pointer/integer ABI (`KvHostPools` is rebuilt from
//      pointers inside the entry; fwht256's scale is the host wrapper's constant 1/16);
//   2. the host wrappers' launch geometry, `need_256` and `check` live in Rust (experimental_kv.rs);
//   3. KvHostPools, block_q4_0, f16_from_f32 and f32_from_f16 are copied from the Original headers.
//
// Entries (grid / block):
//   leleka_fwht256_f32        ceil(rows / 4)                       / (32, 4)
//   leleka_kv_append_q4_step  (n_head_kv, head_dim / 32, 2)        / 32
//   leleka_kv_append_q4_batch (T, n_head_kv, head_dim / 32) twice, is_v = 0 then 1 / 32
//   leleka_kv_gather_q4_step  ceil(max_ids * n_head_kv * (head_dim / 32) / 4) / (32, 4)
//
// RE-SYNC 2026-11-03 (Strata pin 41cf05a0): kv_append_q4_kernel gained `step_stride` and `planes` (the Original's
// multi-token append: blockIdx.z = step_idx * planes + plane); the body is copied verbatim and the entry keeps its
// ABI by passing step_stride 0 and planes 2, which is the single-step launch of the Original (kv_append_q4_step ->
// kv_append_q4_steps(..., 0, 1)) and the old behaviour bit for bit. Not compiled after the re-sync (no nvcc on that
// host): the sealed PTX is the 2026-10-15 build of the previous source and experimental::PENDING_RESEAL makes the
// program refuse to open until the server reseals it.
// Sealed 2026-10-15 with nvcc 13.2.86 -ptx -O3 -arch=sm_120 -std=c++17, precise math (no --use_fast_math; the Original
// compiles kv_q4.cu with the default flags); recipe in docs/cuda-seal-plan-additions-experimental.json.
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

inline constexpr int QK4_0 = 32;

#pragma pack(push, 1)
struct block_q4_0 {
    uint16_t d;             // scale (fp16 bits)
    uint8_t qs[QK4_0 / 2];  // 32 4-bit codes: element j in the low nibble of qs[j], j + 16 in the high one
};
#pragma pack(pop)

static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");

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

// Fast Walsh-Hadamard Transform for N = 256: one warp per row, 8 values per lane in registers.
// Orthonormal (scale 1/sqrt(256) = 1/16), so it is its own inverse.
__device__ __forceinline__ void fwht256_kernel_body(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows, float scale) {
    constexpr int warp_size = 32;
    constexpr int N = 256;
    constexpr int el_w = N / warp_size;   // 8

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;

    const float* row_src = src + r * N;
    float* row_dst = dst + r * N;

    float reg[el_w];
    const int lane = threadIdx.x;

#pragma unroll
    for (int i = 0; i < el_w; ++i) reg[i] = row_src[i * warp_size + lane] * scale;

    // the low 5 index bits live across lanes
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
    // the high 3 bits across each lane's registers
#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < el_w; ++i) row_dst[i * warp_size + lane] = reg[i];
}

// One 32-value group in one warp (lane = element), ggml's q4_0: d = (the value of largest |x|) / -8,
// q = clamp(trunc(x / d + 8.5), 0, 15). Returns the scale bits; `byte` is lane t's packed byte for t < 16
// (element t in the low nibble, t + 16 in the high one). Ties in |x| resolve to the larger value in EVERY lane,
// so all lanes agree on d (a plain `a > amax` could leave lanes with opposite signs and one block two scales).
__device__ __forceinline__ uint16_t q4_group(float x, int lane, uint8_t& byte) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    int q = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = (uint8_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = (uint8_t) (qc | (qhi << 4));
    (void) lane;
    return f16_from_f32(d);
}

__device__ __forceinline__ void q4_store(uint8_t* pool, long long row, int b, int lane, uint16_t d, uint8_t byte) {
    block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * (long long) sizeof(block_q4_0) * 8) + b;
    if (lane == 0) blk->d = d;
    if (lane < 16) blk->qs[lane] = byte;
}

// One block = one 32-value group of one KV head of K (plane 0) or V (plane 1) for token step_idx; 32 threads.
__device__ __forceinline__ void kv_append_q4_kernel_body(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                    int step_stride, int planes,
                                    const float* __restrict__ kcur, const float* __restrict__ vcur,
                                    int kv_heads, int head_dim, int page_size, KvHostPools host) {
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    const bool is_v = (blockIdx.z % (unsigned) planes) == 1u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float x = (is_v ? vcur : kcur)[step_off + h * head_dim + b * QK4_0 + t];
    uint8_t byte;
    const uint16_t d = q4_group(x, t, byte);
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, t, d, byte);
    if (host.k_q4 != nullptr)
        q4_store(is_v ? host.v_q4 : host.k_q4, ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size), b, t,
                 d, byte);
}

// The prompt path: grid (T, kv_heads, groups), K then V; also into the staging pool (identity layout) when given.
__device__ __forceinline__ void kv_append_q4_batch_kernel_body(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                          const int32_t* __restrict__ table, int64_t pos0,
                                          const float* __restrict__ K, const float* __restrict__ V,
                                          int kv_heads, int head_dim, int page_size, int is_v_grid, KvHostPools host,
                                          KvHostPools stage) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    const int h = blockIdx.y, b = blockIdx.z, th = threadIdx.x;
    const bool is_v = is_v_grid != 0;
    const float x = (is_v ? V : K)[t * (kv_heads * head_dim) + h * head_dim + b * QK4_0 + th];
    uint8_t byte;
    const uint16_t d = q4_group(x, th, byte);
    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, th, d, byte);
    if (host.k_q4 != nullptr) q4_store(is_v ? host.v_q4 : host.k_q4, row_id, b, th, d, byte);
    if (stage.k_q4 != nullptr) q4_store(is_v ? stage.v_q4 : stage.k_q4, row_id, b, th, d, byte);
}

// Gather step[kStepWidth] cells into FP16 scratch (the non-fused attention paths)
__device__ __forceinline__ void kv_gather_q4_kernel_body(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int blocks_per_head = head_dim / QK4_0;                        // 8
    const int bytes_per_head = blocks_per_head * sizeof(block_q4_0);    // 144
    const long long total_blocks = n_ids * kv_heads * blocks_per_head;

    const long long blk_idx = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;

    const int t = threadIdx.x;
    const long long id = blk_idx / (kv_heads * blocks_per_head);
    const int rem = (int) (blk_idx % (kv_heads * blocks_per_head));
    const int h = rem / blocks_per_head;
    const int b = rem % blocks_per_head;

    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);

    const block_q4_0* k_blk = reinterpret_cast<const block_q4_0*>(k_q4 + row * bytes_per_head) + b;
    const block_q4_0* v_blk = reinterpret_cast<const block_q4_0*>(v_q4 + row * bytes_per_head) + b;
    const float kd = f32_from_f16(k_blk->d);
    const float vd = f32_from_f16(v_blk->d);
    const int j = t < 16 ? t : (t - 16);
    const uint8_t k_byte = k_blk->qs[j];
    const uint8_t v_byte = v_blk->qs[j];
    const int kq = (t < 16) ? ((k_byte & 0x0F) - 8) : ((k_byte >> 4) - 8);
    const int vq = (t < 16) ? ((v_byte & 0x0F) - 8) : ((v_byte >> 4) - 8);
    const long long dst_offset = ((id * kv_heads + h) * head_dim) + (b * QK4_0 + t);
    k_scratch[dst_offset] = f16_from_f32((float) kq * kd);
    v_scratch[dst_offset] = f16_from_f32((float) vq * vd);
}

}  // namespace
}  // namespace kernels
}  // namespace strata

using namespace strata::kernels;

extern "C" __global__ void __launch_bounds__(128) leleka_fwht256_f32(const float* __restrict__ src, float* __restrict__ dst,
                                                                     long long n_rows) {
    fwht256_kernel_body(src, dst, (int64_t) n_rows, 1.0f / 16.0f);
}

extern "C" __global__ void __launch_bounds__(32) leleka_kv_append_q4_step(
    uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4, const int32_t* __restrict__ table,
    const int32_t* __restrict__ step, const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
    int head_dim, int page_size, uint8_t* host_k_q4, uint8_t* host_v_q4) {
    KvHostPools host{};
    host.k_q4 = host_k_q4;
    host.v_q4 = host_v_q4;
    // the Original's single-step wrapper (kv_append_q4_step -> kv_append_q4_steps(..., step_stride 0, n_steps 1)) with
    // both planes: the launch is (n_head_kv, head_dim / 32, 2), so blockIdx.z is the plane and step_idx is 0
    kv_append_q4_kernel_body(k_q4, v_q4, table, step, /*step_stride=*/0, /*planes=*/2, kcur, vcur, kv_heads, head_dim,
                             page_size, host);
}

extern "C" __global__ void __launch_bounds__(32) leleka_kv_append_q4_batch(
    uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4, const int32_t* __restrict__ table, long long pos0,
    const float* __restrict__ K, const float* __restrict__ V, int kv_heads, int head_dim, int page_size, int is_v_grid,
    uint8_t* host_k_q4, uint8_t* host_v_q4, uint8_t* stage_k_q4, uint8_t* stage_v_q4) {
    KvHostPools host{}, stage{};
    host.k_q4 = host_k_q4;
    host.v_q4 = host_v_q4;
    stage.k_q4 = stage_k_q4;
    stage.v_q4 = stage_v_q4;
    kv_append_q4_batch_kernel_body(k_q4, v_q4, table, (int64_t) pos0, K, V, kv_heads, head_dim, page_size, is_v_grid,
                                   host, stage);
}

extern "C" __global__ void __launch_bounds__(128) leleka_kv_gather_q4_step(
    const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4, const int32_t* __restrict__ table,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    kv_gather_q4_kernel_body(k_q4, v_q4, table, ids, step, kv_heads, head_dim, page_size, k_scratch, v_scratch);
}
