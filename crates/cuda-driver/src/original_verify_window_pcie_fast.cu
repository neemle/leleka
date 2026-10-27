// Alternative PCIe staging copy kernels of the verify window (claude/decode-parity; `LELEKA_PCIE_KERNEL`), same
// arguments and result as `verify_fetch_spans_kernel` (original_verify_window_pcie.cu): `src[3 q + r]` is span r of PCIe
// group q (device alias of the registered bank), `w0`/`w1`/`w2` their lengths in 16-byte words, staging slot q receives
// gate|up|down contiguously at `dst + q * (w0 + w1 + w2)`.
//
// The sealed kernel reads one 16-byte word per thread per iteration behind 64-bit divides; a read of registered host
// memory costs a PCIe round trip, so a thread should have several loads in flight before it stores. These kernels issue
// U independent loads per thread first (`__ldcs`: streaming, nothing is reused from the L1/L2).
//   k1: spans in order, a grid-stride loop over U*blockDim-word chunks of one span at a time
//   k2: the chunks of every span are flattened into work items distributed over the grid
#include <cstdint>
#include <cuda_runtime.h>

template <int U>
__device__ __forceinline__ void fetch_k1(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                         uint4* __restrict__ dst, long long w0, long long w1, long long w2) {
    const long long per = w0 + w1 + w2;
    const long long wsz[3] = {w0, w1, w2};
    const int spans = *n * 3;
    const long long chunk = (long long) U * blockDim.x;
    for (int s = 0; s < spans; ++s) {
        const int q = s / 3, r = s - 3 * q;
        const long long w = wsz[r];
        const long long base_off = (r == 0) ? 0 : (r == 1 ? w0 : w0 + w1);
        const uint4* sp = (const uint4*) src[s];
        uint4* dp = dst + (long long) q * per + base_off;
        for (long long c0 = (long long) blockIdx.x * chunk; c0 < w; c0 += (long long) gridDim.x * chunk) {
            uint4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const long long i = c0 + (long long) u * blockDim.x + threadIdx.x;
                if (i < w) v[u] = __ldcs(sp + i);
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const long long i = c0 + (long long) u * blockDim.x + threadIdx.x;
                if (i < w) dp[i] = v[u];
            }
        }
    }
}

template <int U>
__device__ __forceinline__ void fetch_k2(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                         uint4* __restrict__ dst, long long w0, long long w1, long long w2) {
    const long long per = w0 + w1 + w2;
    const int chunk = U * blockDim.x;
    const int c0 = (int) ((w0 + chunk - 1) / chunk), c1 = (int) ((w1 + chunk - 1) / chunk), c2 = (int) ((w2 + chunk - 1) / chunk);
    const int per_items = c0 + c1 + c2;
    const int items = *n * per_items;
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int q = item / per_items;
        int rem = item - q * per_items;
        int r = 0;
        long long base = 0, w = w0;
        if (rem >= c0) {
            rem -= c0;
            r = 1;
            base = w0;
            w = w1;
            if (rem >= c1) {
                rem -= c1;
                r = 2;
                base = w0 + w1;
                w = w2;
            }
        }
        const uint4* sp = (const uint4*) src[3 * q + r];
        uint4* dp = dst + (long long) q * per + base;
        const long long start = (long long) rem * chunk;
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const long long i = start + (long long) u * blockDim.x + threadIdx.x;
            if (i < w) v[u] = __ldcs(sp + i);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const long long i = start + (long long) u * blockDim.x + threadIdx.x;
            if (i < w) dp[i] = v[u];
        }
    }
}

#define FETCH_ENTRY(NAME, FN, U)                                                                                      \
    extern "C" __global__ void NAME(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,        \
                                    uint4* __restrict__ dst, long long w0, long long w1, long long w2) {              \
        FN<U>(src, n, dst, w0, w1, w2);                                                                               \
    }

FETCH_ENTRY(verify_fetch_spans_k1u4_kernel, fetch_k1, 4)
FETCH_ENTRY(verify_fetch_spans_k1u8_kernel, fetch_k1, 8)
FETCH_ENTRY(verify_fetch_spans_k1u16_kernel, fetch_k1, 16)
FETCH_ENTRY(verify_fetch_spans_k2u4_kernel, fetch_k2, 4)
FETCH_ENTRY(verify_fetch_spans_k2u8_kernel, fetch_k2, 8)
FETCH_ENTRY(verify_fetch_spans_k2u16_kernel, fetch_k2, 16)
