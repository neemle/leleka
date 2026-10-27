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

// =====================================================================================================================
// Row 2.5 (docs/upstream-port-plan.md): the position-dependent top-k kernels of Strata 41cf05a0 `src/kernels/cuda/qsa_select.cu`
// (upstream 586367cb, d05d26e9, 6ef23b89), copied with the step-array offsets spelled out (position, n_kv, n_bid, width = 0..3)
// and the two kernels turned into device bodies behind extern "C" entries. Every one of them selects the IDENTICAL ids of
// qsa_topk_ref (the weighted radix threshold, ties to the lowest index, cells in ascending order); qsa_late_gpu compares them with
// the Original's kernel and with leleka_qsa_topk_fast.
//   leleka_qsa_topk_wide         1,024 threads, per-warp histograms, each key read from memory on every pass (block_topk_wide_kernel)
//   leleka_qsa_topk_sample       one read of the scores: a sampled bound, the candidates in shared memory (block_topk_sample_kernel);
//                                a query it cannot take is flagged in g_tk_fail and run by leleka_qsa_topk_wide_failed
//   leleka_qsa_topk_wide_failed  block_topk_wide_kernel<true>: only the flagged queries
// =====================================================================================================================
namespace {
constexpr int TK_T = 1024;
constexpr int TS_MAXQ = 4096;
}  // namespace
__device__ int g_tk_fail[TS_MAXQ];   // leleka_qsa_topk_sample: 1 = the query is leleka_qsa_topk_wide_failed's
namespace {
// ---- a query with more blocks than the register kernel holds (contexts past 4 * 1024 * TK_PER cells): the register
// kernel's threads, per-warp histograms and warp scans, with each key read from memory again on every pass.  A
// histogram has no order, so on the four radix passes thread t reads blocks t, t + 1024, ...: a warp reads 32
// neighbours at a time.  The cells are emitted ascending in the order (warp, row, lane): warp w holds the `per` rows
// of 32 consecutive blocks from block w * 32 * per.  block_topk_kernel's selection rule (radix threshold, ties to the
// lowest index): identical ids.
// campaign3: also compiled on HIP (gfx11: plain shared/atomic code, no sm_90 features; the dispatch still needs
// reach > fit, i.e. the deep contexts where the ref radix was the only option on AMD).
template <bool ONLY_FAILED = false>
__device__ __forceinline__ void block_topk_wide_body(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               int64_t cap, int32_t* __restrict__ ids) {
    if (ONLY_FAILED && !g_tk_fail[blockIdx.x]) return;
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_gt[TK_T / 32], s_eq[TK_T / 32];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * 4;
    const int64_t n_kv = st[1], n_bid = st[2], width = st[3];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // rows of 32 blocks per warp
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = t; b < nb; b += TK_T) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int sum = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) sum += hist[w2][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[0][d] >= width) break;
                cum += hist[0][d];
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
    const int eq_budget = (int) (width - above);      // cells equal to thr that fit, lowest index first
    const int64_t w0 = (int64_t) warp * 32 * per;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < nb && b < w0 + 32 * per; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (t == 0) {                                     // per warp: the selected cells and the tied cells before it
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < TK_T / 32; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < nb && r0 < w0 + 32 * per; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < nb ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;   // a row without a selected block
        int pe = my_eq;                               // tied cells up to and with this lane
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}
// ---- the prompt path's top-k with one full read of the scores (Turing).  block_topk_wide_kernel reads a query's scores
// six times (four radix passes, a count, the emit); past ~90K cells that is DRAM traffic (256 queries at 400K: 0.6 GB a
// layer, ~1.5 ms on an RTX 2080 Ti).  Here a CTA first reads every 32nd block and takes the KS-th largest of those keys
// as a bound LB, then reads all blocks once and keeps the ones with key >= LB in shared memory.  When those hold at
// least `width` cells, the width-th largest cell key (block_topk_kernel's threshold) is >= LB, so every block at or
// above the threshold is a candidate: the threshold, `above` and the tie budget computed over the candidates with
// block_topk_kernel's rule are the reference's, and the candidates sorted by block emit the reference's cells in its
// order.  Otherwise (too few cells above LB, or more than SM_CAP candidates) the query is flagged and
// leleka_qsa_topk_wide_failed runs it.  STRATA_TOPK_SAMPLE=0 keeps the wide kernel alone.
constexpr int TS_STRIDE = 32, TS_CAP = 4096;

__device__ __forceinline__ int ts_block_scan(int v, int* s_w) {   // exclusive scan over the CTA's TK_T threads
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) s_w[w] = x;
    __syncthreads();
    if (w == 0) {
        int y = lane < TK_T / 32 ? s_w[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, y, o); if (lane >= o) y += z; }
        if (lane < TK_T / 32) s_w[lane] = y;   // inclusive warp totals
    }
    __syncthreads();
    const int base = w > 0 ? s_w[w - 1] : 0;
    const int r = base + x - v;
    __syncthreads();
    return r;
}

__device__ __forceinline__ void block_topk_sample_body(const float* __restrict__ scores,
                                                                 const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                 int64_t cap, int32_t* __restrict__ ids) {
    __shared__ uint32_t s_key[TS_CAP];
    __shared__ int32_t s_idx[TS_CAP];
    __shared__ int hist[256];
    __shared__ int s_w[TK_T / 32];
    __shared__ int s_cnt, s_cells, s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * 4;
    const int64_t n_kv = st[1], n_bid = st[2], width = st[3];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {
        if (t == 0) g_tk_fail[qi] = 0;
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    const int ns = (int) ((nb + TS_STRIDE - 1) / TS_STRIDE);
    if (ns > TS_CAP) { if (t == 0) g_tk_fail[qi] = 1; return; }
    // 1. the bound: the KS-th largest of every 32nd block's key (a block without cells counts as the smallest key)
    for (int i = t; i < ns; i += TK_T) {
        const int64_t b = (int64_t) i * TS_STRIDE;
        s_key[i] = weight(b) ? order_key(sc[b]) : 0u;
    }
    const int ks_want = (int) (2 * ((width + R * TS_STRIDE - 1) / (R * TS_STRIDE)) + 16);
    int need = ks_want < ns ? ks_want : ns;
    uint32_t prefix = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < ns; i += TK_T) {
            const uint32_t k = s_key[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (t == 0) {
            int cum = 0, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= need) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = need - cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        need = s_above;
        __syncthreads();
    }
    const uint32_t lb = prefix;
    // 2. one read of every block: the candidates (key >= LB) and their cells
    if (t == 0) { s_cnt = 0; s_cells = 0; }
    __syncthreads();
    for (int64_t b = t; b < nb; b += TK_T) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k >= lb) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < TS_CAP) { s_key[pos] = k; s_idx[pos] = (int32_t) b; }
            atomicAdd(&s_cells, w);
        }
    }
    __syncthreads();
    const int n = s_cnt;
    if (n > TS_CAP || s_cells < width) {   // the bound was too low or too high: the wide kernel takes this query
        if (t == 0) g_tk_fail[qi] = 1;
        return;
    }
    if (t == 0) g_tk_fail[qi] = 0;
    // 3. block_topk_kernel's threshold over the candidates (weighted)
    prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < n; i += TK_T) {
            const uint32_t k = s_key[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], weight(s_idx[i]));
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
    const int eq_budget = (int) (width - above);
    // 4. the candidates in block order (bitonic sort; padding sorts last)
    int n2 = 1;
    while (n2 < n) n2 <<= 1;
    for (int i = n + t; i < n2; i += TK_T) { s_idx[i] = 0x7fffffff; s_key[i] = 0u; }
    __syncthreads();
    for (int kk = 2; kk <= n2; kk <<= 1) {
        for (int j = kk >> 1; j > 0; j >>= 1) {
            for (int i = t; i < n2; i += TK_T) {
                const int p = i ^ j;
                if (p > i) {
                    const bool up = (i & kk) == 0;
                    const int a = s_idx[i], b = s_idx[p];
                    if ((a > b) == up) {
                        s_idx[i] = b; s_idx[p] = a;
                        const uint32_t ka = s_key[i]; s_key[i] = s_key[p]; s_key[p] = ka;
                    }
                }
            }
            __syncthreads();
        }
    }
    // 5. the emit: cells above thr, and the first eq_budget cells at thr, in block order
    constexpr int PER = TS_CAP / TK_T;              // candidates per thread, consecutive
    int eqc[PER], gtc[PER];
    int my_eq = 0;
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int i = t * PER + r;
        const int w = i < n ? weight(s_idx[i]) : 0;
        const uint32_t k = s_key[i < n ? i : 0];
        gtc[r] = (i < n && k > thr) ? w : 0;
        eqc[r] = (i < n && k == thr) ? w : 0;
        my_eq += eqc[r];
    }
    int eq_before = ts_block_scan(my_eq, s_w);
    int sel[PER], my_sel = 0;
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int left = eq_budget - eq_before;
        const int take = left < 0 ? 0 : (left > eqc[r] ? eqc[r] : left);
        sel[r] = gtc[r] + take;
        my_sel += sel[r];
        eq_before += eqc[r];
    }
    int pos = ts_block_scan(my_sel, s_w);
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int i = t * PER + r;
        if (sel[r] > 0) {
            const int64_t b = s_idx[i];
            for (int c = 0; c < sel[r]; ++c) out[pos + c] = (int32_t) (b * R + c);
        }
        pos += sel[r];
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(TK_T) leleka_qsa_topk_wide(
    const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    block_topk_wide_body<false>(scores, steps, max_blocks, cap, ids);
}
extern "C" __global__ void __launch_bounds__(TK_T) leleka_qsa_topk_wide_failed(
    const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    block_topk_wide_body<true>(scores, steps, max_blocks, cap, ids);
}
extern "C" __global__ void __launch_bounds__(TK_T) leleka_qsa_topk_sample(
    const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    block_topk_sample_body(scores, steps, max_blocks, cap, ids);
}
