// claude/ffn-down-sub16, switch DOWN_SUB16 (D1 of docs/experiments/ffn-phase-loss-design.md; upstream's default down kernel on a compute capability 12.0 card,
// Strata 41cf05a0, src/kernels/cuda/iq_kernels.cu `native_down_multi_kernel<TD, SUB_DOWN = true>`, the `hb == 20` branches).
//
// The window's grouped routed-expert down projection (`window_moe_down_<T>`: one 32-lane warp per output row, 8 rows a block, grid.y = one block row per
// possible group) is replaced for the two down formats the target uses, IQ4_NL (20) and Q2_0 (42), at n_ff 640 by upstream's sub-warp rows:
//   type 20: 8 lanes a row (`row_dot_40_sub8`), 32 rows a 256-thread block, grid.x = n_embd / 32 = 80 at n_embd 2560;
//   type 42: 16 lanes a row (`row_dot_20_sub16`), 16 rows a block, grid.x = n_embd / 16 = 160;
// 100 % of the lanes work (the warp-per-row kernel runs 40 / 20 dots a row over 32 lanes), the group's activations (GRP_NC = 4 entries at a time) are
// staged in shared memory once per block, and grid.y strides over the groups (`for g = blockIdx.y; g < ng; g += gridDim.y`) so the PCIe pass, which has
// a few groups at most, launches kPcieGroupRows = 4 block rows instead of one per possible group.
//
// Bitwise: each (row, entry) sum has the addition tree of `row_dot_multi` (the old kernel): lane L sums the calls k = L, L + 32 (< K) in that order,
// then warp_sum adds lane + 16, + 8, + 4, + 2, + 1. `row_dot_40_sub8` (K = 40) / `row_dot_20_sub16` (K = 20) reproduce that tree in 8 / 16 lanes, the
// terms of the lanes that no longer exist being added in the same positions (the comments in iq_kernels.cu give the derivation; the model-free
// probe tools/decode-sm120/sm120_probe.cpp `down` compares every output float of this kernel with `window_moe_down_<T>` byte for byte). The store is
// `s * sd` with sd = 1.0f (tail_off 0: no NVFP4 tail), which is exact.
//
// Source: Strata 41cf05a0, src/kernels/cuda/iq_kernels.cu at the pinned upstream (third_party/strata/UPSTREAM.md), textually included (sm120_iq_prefix.cuh, see
// sm120_gu_swiglu.cu): the traits, the two row dots and GRP_NC are upstream's. A `__global__` template cannot be called from another kernel, so the
// body is repeated below as a `__device__` template, and one extern "C" kernel per down format wraps it. Only n_ff == 640 (hb == 20) is covered; the
// planner keeps `window_moe_down_<T>` for any other layer.
//
// Entries: sm120_moe_down_20, sm120_moe_down_42. Parameters, in upstream's order: (grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); `L` is
// the 88-byte NativeExpertLayout by value (the planner appends the three zero words: tail_off, had_block + pad, d_signs).
//
// Compile flags (the recipe of original_verify_window_moe_experts.cu): -ptx -O3 -arch=sm_120 -std=c++17 --fmad=true --ftz=false
#include "sm120_iq_prefix.cuh"   // opens namespace strata::kernels { namespace {

// q8_1 blocks of one entry's hidden vector at n_ff 640, and their 32-bit words
constexpr int kDownHiddenBlocks = 20;
constexpr int kDownHiddenWords = kDownHiddenBlocks * 9;

// Lanes a row: IQ4_NL (K = 40) 8, Q2_0 (K = 20) 16.
template <int TD> inline constexpr int kDownLanesPerRow = TD == 20 ? 8 : 16;

// One row against NC staged entries, lane t of the row's sub-warp: row_dot_multi's sums, in every lane of the sub-warp.
template <int TD, int NC>
__device__ __forceinline__ void down_row_dot(const uint8_t* row, const block_q8_1* s_hq, int t, float (&s)[NC]) {
    int off[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) off[c] = c * kDownHiddenBlocks;
    if constexpr (TD == 20) row_dot_40_sub8<TD, NC, true, false>(row, s_hq, off, NC, t, s);
    else row_dot_20_sub16<TD, NC, true>(row, s_hq, off, NC, t, s);
}

// NC entries of one group against one row; sub-lane c stores entry c (every lane holds all NC sums after the butterfly).
template <int TD, int NC>
__device__ __forceinline__ void down_chunk(const uint8_t* row, const block_q8_1* s_hq, int t, bool valid_r,
                                           const int32_t* __restrict__ ent_dst, int r, float sd, long long n_embd,
                                           float* __restrict__ out) {
    float s[NC];
    down_row_dot<TD, NC>(row, s_hq, t, s);
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (valid_r && t == c) out[(size_t) ent_dst[c] * n_embd + r] = s[c] * sd;
}

// The group's n <= GRP_NC entries at e: their hq blocks into shared memory (a block-wide barrier on both sides).
__device__ __forceinline__ void down_stage_hidden(uint32_t* s_hq_buf, const block_q8_1* __restrict__ hq, int e, int n) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * kDownHiddenBlocks);
    const int words = n * kDownHiddenWords;
    __syncthreads();
    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
    __syncthreads();
}

template <int TD>
__device__ __forceinline__ void down_sub_body(const unsigned long long* __restrict__ grp_ptr,
                                              const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                              const int32_t* __restrict__ ent_dst, const block_q8_1* __restrict__ hq,
                                              const NativeExpertLayout& L, float* __restrict__ out) {
    static_assert(TD == 20 || TD == 42, "the 8-lane (IQ4_NL) and 16-lane (Q2_0) down rows");
    constexpr int lanes = kDownLanesPerRow<TD>;
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    __shared__ uint32_t s_hq_buf[GRP_NC * kDownHiddenWords];
    const int r = blockIdx.x * (256 / lanes) + (int) (threadIdx.x / lanes), t = (int) (threadIdx.x % lanes);
    const bool valid_r = r < (int) L.n_embd;
    const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* wr = blob + w_off;
        const float sd = L.tail_off ? ((const float*) (blob + L.tail_off))[2] : 1.0f;   // NVFP4: s_down
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            down_stage_hidden(s_hq_buf, hq, e, n);
            if (n == 1) down_chunk<TD, 1>(wr, s_hq, t, valid_r, ent_dst + e, r, sd, L.n_embd, out);
            else if (n == 2) down_chunk<TD, 2>(wr, s_hq, t, valid_r, ent_dst + e, r, sd, L.n_embd, out);
            else if (n == 3) down_chunk<TD, 3>(wr, s_hq, t, valid_r, ent_dst + e, r, sd, L.n_embd, out);
            else down_chunk<TD, 4>(wr, s_hq, t, valid_r, ent_dst + e, r, sd, L.n_embd, out);
        }
    }
}

}  // namespace (the anonymous one the prefix opened)

#define STRATA_SM120_DOWN_SUB(T)                                                                                       \
    extern "C" __global__ void __launch_bounds__(256) sm120_moe_down_##T(                                              \
        const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,                         \
        const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst, const block_q8_1* __restrict__ hq,  \
        NativeExpertLayout L, float* __restrict__ out) {                                                                \
        down_sub_body<T>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);                                            \
    }
STRATA_SM120_DOWN_SUB(20)
STRATA_SM120_DOWN_SUB(42)
#undef STRATA_SM120_DOWN_SUB

}  // namespace strata::kernels
