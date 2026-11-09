// verify-qsa-fused-prelude: the K/V half of the QSA prelude of the verify window graph, ONE launch per layer
// (docs/experiments/verify-qsa-fused-prelude.md).
//
// The window graph records, per QSA layer and window row, one `mtp_original_append` launch (mtp_original_kv.cu, the
// literal Original `kv_append_q8_kernel`): grid (kv_heads, head_dim / 64, 2), 64 threads, one 64-value group of K
// (z = 0) or V (z = 1) of one head. Rows do not depend on each other (every row writes its own cell of the pools: its
// own codes and its own scales), so the n launches are one launch with the rows along the grid. This is the Original
// own multi-token form (`kv_append_q8_kernel<true>`, S26 STRATA_LFUSE: token j reads step + j * step_stride and its
// K/V rows at kcur / vcur + j * cur_stride).
//
// One CTA of 256 threads is one (row, K or V, head): its four 64-thread quarters are four consecutive 64-value groups,
// so the group of 64 values, the two-warp maximum (a shuffle reduction in each warp, then the maximum of the two warp
// values; fmaxf is exact, so any association gives the same bits), the f16 scale, the code and the stores are the
// operations of the Original kernel on the same 64 values. head_dim / 64 may be any count: a CTA loops over the groups
// four at a time.
//
// Compile: PRECISE math, nvcc --ptx -O3 -arch=sm_120 -std=c++17 --fmad=true --ftz=false, like mtp_original_kv.cu (the
// Original builds kv_q8.cu with default flags): `amax / 127.0f` and `x / sf` are IEEE divisions.
//
// PTX built with nvcc 13.2.86 (server rnr5090, compile only) and sealed with scripts/gpu-bringup (extra-seal-plan.json,
// group verify-qsa-prelude, SHA-256 pin in original_verify_window_qsa/fused_prelude.rs).
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"
#include <cuda_runtime.h>

using namespace strata::kernels;

constexpr int KV_GROUP = 64;
constexpr int THREADS = 256;
constexpr int QUARTERS = THREADS / KV_GROUP;

// by-value kernel parameter: 12 addresses, then six 32-bit integers (three words)
struct KvRowsArgs {
    uint64_t k_q, v_q, k_scale, v_scale;      // resident pools (k_q is never null here: the keyless arm is refused)
    uint64_t table;                           // int32 page table
    uint64_t host_k_q, host_v_q, host_k_scale, host_v_scale;   // host copy (identity layout), each may be 0
    uint64_t step;                            // int32 [rows][step_stride]: word kStepPos is the position
    uint64_t kcur, vcur;                      // float [rows][cur_stride]: the K and V rows of the window
    int32_t kv_heads, head_dim, page_size, step_stride;
    int32_t cur_stride, rows;
};

// One group of 64 values of one head of K or V of one row: the body of kv_append_q8_kernel.
__device__ __forceinline__ void append_group(const KvRowsArgs& a, long long pos, bool is_v, int h, int g,
                                             float x, float amax) {
    const int t = threadIdx.x & (KV_GROUP - 1);
    const int groups = a.head_dim / KV_GROUP;
    const uint16_t sbits = f16_from_f32(amax / 127.0f);
    const float sf = f32_from_f16(sbits);                          // quantize against the STORED scale
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    // KV streaming: the host copy (identity layout) always, the VRAM page only if the block is resident
    const long long page = (long long) reinterpret_cast<const int32_t*>(a.table)[pos / a.page_size];
    if (page >= 0) {
        const long long row = (page * a.kv_heads + h) * a.page_size + (pos % a.page_size);
        int8_t* codes = reinterpret_cast<int8_t*>(is_v ? a.v_q : a.k_q);
        uint16_t* scales = reinterpret_cast<uint16_t*>(is_v ? a.v_scale : a.k_scale);
        codes[row * a.head_dim + g * KV_GROUP + t] = (int8_t) q;
        if (t == 0) scales[row * groups + g] = sbits;
    }
    const uint64_t host_codes = is_v ? a.host_v_q : a.host_k_q;
    if (host_codes != 0) {
        const long long row = ((pos / a.page_size) * a.kv_heads + h) * a.page_size + (pos % a.page_size);
        reinterpret_cast<int8_t*>(host_codes)[row * a.head_dim + g * KV_GROUP + t] = (int8_t) q;
        if (t == 0) reinterpret_cast<uint16_t*>(is_v ? a.host_v_scale : a.host_k_scale)[row * groups + g] = sbits;
    }
}

// grid (rows * 2 * kv_heads), block (256): block b = ((row * 2 + is_v) * kv_heads + head)
extern "C" __global__ void __launch_bounds__(THREADS) leleka_verify_qsa_kv_rows(KvRowsArgs a) {
    __shared__ float warp_max[THREADS / 32];
    const int h = blockIdx.x % a.kv_heads;
    const bool is_v = ((blockIdx.x / a.kv_heads) & 1) != 0;
    const int j = blockIdx.x / (2 * a.kv_heads);
    const long long pos = (long long) __ldg(reinterpret_cast<const int32_t*>(a.step) + (size_t) j * a.step_stride + kStepPos);
    const float* cur = reinterpret_cast<const float*>(is_v ? a.vcur : a.kcur) + (size_t) j * a.cur_stride;
    const int quarter = threadIdx.x / KV_GROUP, t = threadIdx.x % KV_GROUP;
    const int groups = a.head_dim / KV_GROUP;
    for (int g0 = 0; g0 < groups; g0 += QUARTERS) {
        const int g = g0 + quarter;
        const bool live = g < groups;
        const float x = live ? cur[h * a.head_dim + g * KV_GROUP + t] : 0.0f;
        // max |x| over the 64 values: two warps, then combine through shared memory in a fixed order
        float m = fabsf(x);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = m;
        __syncthreads();
        const float amax = fmaxf(warp_max[2 * quarter], warp_max[2 * quarter + 1]);
        if (live) append_group(a, pos, is_v, h, g, x, amax);
        __syncthreads();                                           // warp_max is reused by the next group quartet
    }
}
