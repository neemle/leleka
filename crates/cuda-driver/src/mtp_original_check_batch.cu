// Batched numerical guard of the MTP draft step (LELEKA_DRAFT_CHECK_MERGE, off by default).
//
// One launch runs the guards of a run of ADJACENT check launches of the step program: grid.y selects the entry, and
// every entry is checked by exactly the loop and the predicate of the single-check kernels
// `mtp_original_finite` and `mtp_original_q8_guard` (mtp_original_tail.cu / mtp_original_full_checks.cu), and sets
// the same status word of its own with the same `atomicOr(status, 1)`. Nothing is read from device memory but the
// checked buffer, nothing is written but the entry's status word; the status words are therefore bit-identical to the
// ones the separate launches leave.
//
// The descriptor is ONE by-value parameter of 114 u64 words (the shape of the GrMulti parameter, so the host side
// reuses its argument type):
//   w[0]            number of entries (1..=28)
//   w[1 + 4*e]      address of the checked buffer of entry e
//   w[2 + 4*e]      low 32 bits: element count n (floats, or Q8_1 blocks); high 32 bits: kind (0 = f32 words, 1 = Q8_1
//                   block scales)
//   w[3 + 4*e]      address of the entry's status word
//   w[4 + 4*e]      reserved, zero
// Launch: grid (ceil(max n / 256), entries, 1), block (256, 1, 1). The grid-stride loop covers every element for any
// grid.x, so an entry shorter than the longest one simply has idle blocks.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace strata::kernels {
struct Q81Block { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81Block) == 36, "Q8_1 block layout");
struct CheckBatch { unsigned long long w[114]; };
static_assert(sizeof(CheckBatch) == 912, "the descriptor is the 912-byte by-value parameter of GrMulti");
extern "C" __global__ void mtp_original_check_batch(CheckBatch b) {
    const unsigned entry = blockIdx.y;
    if (entry >= static_cast<unsigned>(b.w[0])) return;
    const unsigned long long data = b.w[1 + 4 * entry];
    const unsigned long long meta = b.w[2 + 4 * entry];
    int* status = reinterpret_cast<int*>(b.w[3 + 4 * entry]);
    const int n = static_cast<int>(meta & 0xffffffffull);
    const int q8 = static_cast<int>(meta >> 32) == 1;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (!q8) {
            if (!isfinite(reinterpret_cast<const float*>(data)[i])) atomicOr(status, 1);
        } else {
            float2 ds = __half22float2(reinterpret_cast<const Q81Block*>(data)[i].ds);
            if (!isfinite(ds.x) || !isfinite(ds.y)) atomicOr(status, 1);
        }
    }
}
} // namespace strata::kernels
