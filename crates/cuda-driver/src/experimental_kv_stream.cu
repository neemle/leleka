// Offline compilation source; not a runtime/toolkit dependency.
// EXPERIMENTAL KV streaming (`--kv-resident N`): the in-graph CLOCK residency resolver, the copy of missed
// blocks from the pinned host copy into VRAM slots, the reset of the map and the static ring table of the MTP
// drafter. Streaming changes where the cache lives, not what it holds (the Original proves streamed attention
// bitwise equal to resident attention), but it is unqualified in this port and off by default; the driver
// refuses this program without an explicit ExperimentalOptIn (experimental.rs).
//
// LITERAL PORT of Strata 41cf05a0, src/kernels/cuda/kv_stream.cu (resolve_kernel, copy_kernel, reset_kernel,
// ring_kernel, block_scan, Runs, RT). Bodies are byte-identical to the Original's
// (experimental_stream.rs::literal_bodies_match_the_original). Edits: `__global__` kernels became
// `__device__ ..._body` functions with the same parameters called by `extern "C" __global__` entries with a flat
// ABI (KvStreamMap / Runs rebuilt from pointers); the host wrappers (kv_stream_resolve's guards and launch
// geometry, runs_of, kv_block_bytes, kv_stream_counters) are Rust (experimental_stream.rs). Added: the one
// `leleka_kv_copy_u4` grid-stride copy that stands in for the Original's cudaMemcpyAsync in kv_ring_restore and
// kv_stage_from_host (same bytes over the same PCIe path; the closed program has no memcpy API).
//
// Entries (grid / block):
//   leleka_kv_stream_reset    128 / 256
//   leleka_kv_stream_resolve  1 / 1024                  (n_slots >= 1024 is a host guard, see Rust)
//   leleka_kv_stream_copy     96 / 128
//   leleka_kv_ring_table      64 / 256
//   leleka_kv_copy_u4         min(ceil(n_u4 / 128), 4096) / 128
//
// RE-SYNC 2026-11-03 (Strata pin 41cf05a0): resolve_kernel skips the shared atomicAdd of a thread that saw no lookup
// (`if (lookups > 0) atomicAdd(...)`, upstream #783), the same counter value. The Original's host side also grew a
// K8V4 (hybrid) block layout (runs_of, kv_block_bytes) and kv_unstage_to_host; those are host code and not part of
// this program (the copy entry already takes up to four runs). Not compiled after the re-sync (no nvcc on that host):
// the sealed PTX is the 2026-10-15 build of the previous source and experimental::PENDING_RESEAL makes the program
// refuse to open until the server reseals it.
// Sealed 2026-10-15 with nvcc 13.2.86 -ptx -O3 -arch=sm_120 -std=c++17, precise math (the Original builds kv_stream.cu
// with default flags); recipe in docs/cuda-seal-plan-additions-experimental.json.
#include <cstdint>

namespace strata {
namespace kernels {

enum QsaStep : int {
    kStepPos = 0,     // the new cell's sequence position
    kStepNKv = 1,
    kStepNBid = 2,
    kStepWidth = 3,   // how many cells the selection returns
    kStepCount = 4,
};

struct KvStreamMap {
    int32_t* page_table = nullptr;  ///< (n_blocks,) block -> slot, or -1
    int32_t* slot_block = nullptr;  ///< (n_slots,) slot -> block, or -1
    int32_t* slot_stamp = nullptr;  ///< (n_slots,) the resolve epoch that last used the slot
    int32_t* slot_ref = nullptr;    ///< (n_slots,) clock reference bit
    int32_t* ctl = nullptr;         ///< kKvCtlInts: epoch, hand, misses of the last call, overflow, u64 counters
    int32_t* miss_block = nullptr;  ///< (n_slots,)
    int32_t* miss_slot = nullptr;   ///< (n_slots,)
    int64_t n_blocks = 0;
    int64_t n_slots = 0;
};

inline constexpr int kKvCtlInts = 16;   ///< [0] epoch [1] hand [2] misses [3] overflow; u64 at [4] misses, [6] lookups, [8] calls

namespace {

constexpr int RT = 1024;   // the resolve block

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.
__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

__device__ __forceinline__ void resolve_kernel_body(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int n_q, int cap, int page_size) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi[i] / page_size;
            if (i > 0 && qi[i - 1] / page_size == b) continue;   // ids are ascending: one lookup per block
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                m.miss_block[atomicAdd(&s_nmiss, 1)] = b;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // (#783, stuchapin909) most threads see none: skip the shared atomic
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int need = s_nmiss, n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] = 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

// One block per missed block (grid-stride): copy its runs from the host copy into its slot, 16 B per thread.
__device__ __forceinline__ void copy_kernel_body(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

__device__ __forceinline__ void reset_kernel_body(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__device__ __forceinline__ void ring_kernel_body(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

}  // namespace
}  // namespace kernels
}  // namespace strata

using namespace strata::kernels;

extern "C" __global__ void __launch_bounds__(256) leleka_kv_stream_reset(
    int32_t* page_table, int32_t* slot_block, int32_t* slot_stamp, int32_t* slot_ref, int32_t* ctl,
    long long n_blocks, long long n_slots) {
    KvStreamMap m;
    m.page_table = page_table;
    m.slot_block = slot_block;
    m.slot_stamp = slot_stamp;
    m.slot_ref = slot_ref;
    m.ctl = ctl;
    m.n_blocks = n_blocks;
    m.n_slots = n_slots;
    reset_kernel_body(m);
}

extern "C" __global__ void __launch_bounds__(1024) leleka_kv_stream_resolve(
    int32_t* page_table, int32_t* slot_block, int32_t* slot_stamp, int32_t* slot_ref, int32_t* ctl,
    int32_t* miss_block, int32_t* miss_slot, long long n_slots, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_q, int cap, int page_size) {
    KvStreamMap m;
    m.page_table = page_table;
    m.slot_block = slot_block;
    m.slot_stamp = slot_stamp;
    m.slot_ref = slot_ref;
    m.ctl = ctl;
    m.miss_block = miss_block;
    m.miss_slot = miss_slot;
    m.n_slots = n_slots;
    resolve_kernel_body(m, ids, steps, n_q, cap, page_size);
}

extern "C" __global__ void __launch_bounds__(128) leleka_kv_stream_copy(
    int32_t* ctl, int32_t* miss_block, int32_t* miss_slot, const uint8_t* src0, const uint8_t* src1,
    const uint8_t* src2, const uint8_t* src3, uint8_t* dst0, uint8_t* dst1, uint8_t* dst2, uint8_t* dst3, int len0,
    int len1, int len2, int len3, int n_runs) {
    KvStreamMap m;
    m.ctl = ctl;
    m.miss_block = miss_block;
    m.miss_slot = miss_slot;
    Runs r{};
    r.src[0] = src0; r.src[1] = src1; r.src[2] = src2; r.src[3] = src3;
    r.dst[0] = dst0; r.dst[1] = dst1; r.dst[2] = dst2; r.dst[3] = dst3;
    r.len[0] = len0; r.len[1] = len1; r.len[2] = len2; r.len[3] = len3;
    r.n = n_runs;
    copy_kernel_body(m, r);
}

extern "C" __global__ void __launch_bounds__(256) leleka_kv_ring_table(int32_t* table, long long n_blocks,
                                                                       long long n_slots) {
    ring_kernel_body(table, n_blocks, n_slots);
}

// Added (not in the Original): contiguous 16-byte grid-stride copy, the closed program's stand-in for
// cudaMemcpyAsync(cudaMemcpyDefault) in kv_ring_restore / kv_stage_from_host.
extern "C" __global__ void __launch_bounds__(128) leleka_kv_copy_u4(const uint4* __restrict__ src,
                                                                    uint4* __restrict__ dst, long long n_u4) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < n_u4; i += st) dst[i] = src[i];
}
