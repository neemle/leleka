// The verify window's PCIe staging copy kernel over the port's three-span expert source.
//
// Original: verify_kernels.cu `fetch_blobs_kernel` (`--pcie-mode kernel`, generate.cpp's default) copies each PCIe
// expert's ONE contiguous pinned blob from its device alias into the group's staging slot, so the window needs no host
// CUDA call between flag A and flag B. The port's expert source keeps an expert as three registered spans
// (gate, up, down; one bank per tensor), so the same copy reads three aliases per expert: `src[3 q + r]` is span `r`
// of PCIe group `q`, `w0`/`w1`/`w2` their lengths in 16-byte words, and staging slot `q` receives gate|up|down
// contiguously at `dst + q * (w0 + w1 + w2)` - byte for byte the layout the DMA path writes. Arithmetic-free uint4
// copy with fetch_blobs_kernel's grid-stride loop; `rebase_ptrs_kernel` then points `ptr2[q]` at the slot.
#include <cstdint>
#include <cuda_runtime.h>

extern "C" __global__ void verify_fetch_spans_kernel(const unsigned long long* __restrict__ src,
                                                     const int32_t* __restrict__ n, uint4* __restrict__ dst,
                                                     long long w0, long long w1, long long w2) {
    const long long per = w0 + w1 + w2;
    const long long total = (long long) *n * per;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long q = i / per;
        long long off = i - q * per;
        int r = 0;
        if (off >= w0) {
            off -= w0;
            r = 1;
            if (off >= w1) {
                off -= w1;
                r = 2;
            }
        }
        dst[i] = ((const uint4*) src[3 * q + r])[off];
    }
}
