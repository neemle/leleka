// Offline compilation source; not a runtime/toolkit dependency.
// Prompt QSA selection at long positions. Drop-in replacements for two launches of the prompt indexer whose cost grows with
// the position (the number of pooled index blocks a row scores), with identical results:
//
//  * leleka_qsa_topk_fast == qsa_topk_ref (qsa_prompt_select.cu, the Original's capacity-dispatched radix selection). The
//    original gives each of its 256 threads one contiguous chunk of a row's scores and walks it six times (four histogram
//    passes, a count pass, a write pass): a warp's lanes read 704 bytes apart at 180k tokens. Here the threads read
//    consecutive scores. The result is a function of the scores only -- the weighted radix threshold (integer sums, order
//    independent) and the selected cell ids in ascending index order, equal-key cells lowest index first up to the budget
//    -- so the ids are identical, in the same order.
//  * leleka_qsa_score_scan_fast == qsa_score_scan, over the `reach` blocks a tile can hold instead of max_blocks (a row's
//    blocks 0..n_bid all lie below `reach`); same flag.
//
// Integer and comparison arithmetic only (order_key adds 0.0f like the original). Recipe of the other precise assets.
#include <stdint.h>

namespace {
constexpr int TOPK_T = 256, R = 4, WARPS = TOPK_T / 32;

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
}  // namespace

extern "C" __global__ void __launch_bounds__(TOPK_T) leleka_qsa_topk_fast(
    const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks, int64_t cap,
    int32_t* __restrict__ ids) {
    __shared__ int hist[256];
    __shared__ int s_digit, s_above;
    __shared__ int warp_gt[2][WARPS], warp_eq[2][WARPS], warp_sel[2][WARPS];
    __shared__ int s_eq_left, s_base;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * 4;     // kStepCount = 4: position, n_kv, n_bid, width
    const int64_t n_kv = st[1], n_bid = st[2], width = st[3];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {                    // everything is selected: the identity, ascending
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;           // blocks 0..n_bid, the last possibly empty
    const int last_w = (int) (n_kv - n_bid * R);
    // ---- weighted radix select, 8 bits at a time (the original's digits and tie rule)
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = t; b < nb; b += TOPK_T) {
            const int w = b < n_bid ? R : last_w;
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    if (t == 0) { s_eq_left = (int) (width - above); s_base = 0; }
    __syncthreads();
    // ---- one coalesced pass, 256 blocks per step: ascending output positions from a block-wide scan; equal-key cells
    // are taken lowest index first while the budget lasts
    int par = 0;
    for (int64_t b0 = 0; b0 < nb; b0 += TOPK_T, par ^= 1) {
        const int64_t b = b0 + t;
        int gt = 0, eq = 0, w = 0;
        if (b < nb) {
            w = b < n_bid ? R : last_w;
            if (w != 0) {
                const uint32_t k = order_key(sc[b]);
                if (k > thr) gt = w;
                else if (k == thr) eq = w;
            }
        }
        // inclusive warp scans of (gt, eq)
        int ig = gt, ie = eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int g2 = __shfl_up_sync(0xffffffffu, ig, o), e2 = __shfl_up_sync(0xffffffffu, ie, o);
            if (lane >= o) { ig += g2; ie += e2; }
        }
        if (lane == 31) { warp_gt[par][warp] = ig; warp_eq[par][warp] = ie; }
        __syncthreads();
        int pg = 0, pe = 0, tg = 0, te = 0;
#pragma unroll
        for (int i = 0; i < WARPS; ++i) {
            const int g = warp_gt[par][i], e = warp_eq[par][i];
            if (i < warp) { pg += g; pe += e; }
            tg += g; te += e;
        }
        const int eq_before = pe + ie - eq;                    // equal-key cells of earlier blocks of this step
        const int eq_left = s_eq_left;
        int take = eq_left - eq_before;
        take = take < 0 ? 0 : (take > eq ? eq : take);
        const int tk_total = te < eq_left ? te : eq_left;      // equal-key cells taken in this step
        // output position: everything selected in earlier blocks of this step (gt cells + taken equal cells)
        // earlier-block taken eq cells = min(eq_before, eq_left)
        const int eb_taken = eq_before < eq_left ? eq_before : eq_left;
        int pos = s_base + (pg + ig - gt) + eb_taken;
        if (gt != 0) {
            for (int c = 0; c < gt; ++c) out[pos + c] = (int32_t) (b * R + c);
            pos += gt;
        }
        for (int c = 0; c < take; ++c) out[pos + c] = (int32_t) (b * R + c);
        // gt blocks and eq blocks are exclusive per block (a block has one key), so the order within a block is trivial
        __syncthreads();                                       // everyone has read s_base / s_eq_left
        if (t == 0) { s_base += tg + tk_total; s_eq_left = eq_left - tk_total; }
        __syncthreads();
    }
}

// qsa_score_scan over the blocks a tile can hold: flags `status[slot]` when a score of block b <= n_bid of any of the T rows is
// non-finite. `reach` > every row's n_bid.
extern "C" __global__ void __launch_bounds__(256) leleka_qsa_score_scan_fast(
    const float* __restrict__ scores, const int32_t* __restrict__ steps, int32_t T, int64_t max_blocks, int64_t reach,
    unsigned* __restrict__ status, unsigned slot) {
    const uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (uint64_t) T * (uint64_t) reach) return;
    const int64_t row = (int64_t) (i / (uint64_t) reach), b = (int64_t) (i % (uint64_t) reach);
    if (b <= steps[row * 4 + 2] && (__float_as_uint(scores[row * max_blocks + b]) & 0x7f800000u) == 0x7f800000u)
        atomicOr(status + slot, 1u);
}
