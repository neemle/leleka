// verify window, FFN phase (docs/experiments/ffn-phase-loss-design.md, D3): LELEKA_SM120_WAIT_M_ROWS.
//
// The wait on flag M (the CPU leg's rows are in the mapped buffer) folded into the copy of those rows: upstream's
// `copy_rows_from_mapped_after` (Strata 41cf05a0, src/kernels/cuda/elementwise.cu 240-262, verify.cpp 2189), one kernel
// node fewer a layer. It replaces the pair
//     verify_wait_flag_ge_kernel (original_verify.cu: 1 block of 1 thread, `while (*flag < v) nanosleep(100);
//                                 __threadfence_system();`)
//     chain_copy_rows_from_mapped_kernel (chain_window.cu) / verify_copy_rows_from_mapped_kernel
// and keeps the copy of the second one word for word: the grid is the copy's (one block of 128 threads per row of
// parts, T x 10 blocks), a row listed in the plan's hit list (the rows the GPU computed itself) is zero-filled, any
// other row is loaded from the mapped buffer as float4 (the whole row before any store, one PCIe round trip) and
// stored. Both launches are pure copies, so the output bytes are the same whatever the order of the loads.
//
// Memory ordering is that of the separate wait kernel plus a barrier, the pattern `chain_wait_copy_i32_kernel`
// already runs (wait on flag A + plan copy): thread 0 of every block polls the flag, `__threadfence_system()`, the
// block barrier, and only then does any thread load the mapped rows. So every row load is issued after a read that saw
// the flag at its value, exactly as the rows kernel launched after the wait kernel. Every block polls, hit rows too:
// the kernel must not end before the flag does (the host re-arms the flag for the next run).
//
// Polling topology (the risk of this fold: upstream measured -1.5 % decode on a Turing card, "every row block polls the
// flag over PCIe"): T x 10 blocks are up to 80 pollers instead of one. A device-side release flag (one polling block)
// would need a word that is zero at every launch and reset by the kernel itself, and co-residency of the pollers;
// that is state the graph does not have, so it is not built. What this kernel does instead:
//   * only thread 0 of a block polls, the other 127 threads wait at the barrier (no more pollers than blocks);
//   * the hit scan (device reads of the plan words, ~1 us when cold) runs BEFORE the poll, hidden in the window in
//     which the flag has not risen yet and merged into the barrier (`__syncthreads_or`);
//   * the sleep between two polls is a launch argument. Block 0 (the leader) sleeps `kLeaderSleepNs`, every other block
//     `follower_sleep_ns`: with the same value (100 ns, the wait kernel's) this is upstream's fold; a larger
//     follower value cuts the PCIe read rate of the followers at the price of at most that much extra latency.
//
// Compile: nvcc --ptx -O3 -arch=sm_120 -std=c++17 --fmad=true --ftz=false (the recipe of original_verify.cu).
// Preconditions (checked by the host planner): row4 = n_embd / 4, dst and src 16-byte aligned, rows = blockIdx.x.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr unsigned kLeaderSleepNs = 100;  // the sleep of verify_wait_flag_ge_kernel (strata_spin_pause)

// The wait of `verify_wait_flag_ge_kernel`, for one thread.
__device__ __forceinline__ void wait_flag_ge(const volatile uint32_t* flag, uint32_t value, unsigned sleep_ns) {
    while (*flag < value) __nanosleep(sleep_ns);
    __threadfence_system();
}

// `chain_copy_rows_from_mapped_kernel` after the barrier: the row is a zero fill (hit) or the float4 copy of the
// mapped row, all loads of a round issued before its stores.
__device__ __forceinline__ void copy_row(float4* __restrict__ d, const volatile float4* sr, int64_t row4, bool hit) {
    if (hit) {
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x) d[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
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
}  // namespace

extern "C" __global__ void __launch_bounds__(128) leleka_verify_wait_copy_rows(
    float4* __restrict__ dst, const volatile float4* src, int64_t row4, const int32_t* __restrict__ hit_rows,
    const int32_t* __restrict__ count, const volatile uint32_t* flag, uint32_t value, uint32_t follower_sleep_ns) {
    const int row = blockIdx.x;
    const int c = *count;
    int h = 0;
    for (int i = threadIdx.x; i < c; i += blockDim.x) h |= hit_rows[i] == row;
    if (threadIdx.x == 0) wait_flag_ge(flag, value, blockIdx.x == 0 ? kLeaderSleepNs : follower_sleep_ns);
    const int hit = __syncthreads_or(h);  // the barrier that releases the block's threads after the poll
    copy_row(dst + (int64_t) row * row4, src + (int64_t) row * row4, row4, hit != 0);
}
