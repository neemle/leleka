// claude/decode-sm120-switches, switch GU_SWIGLU (upstream STRATA_GU_SWIGLU=1, one of the five bitwise switches that Strata 0.2.6 turns on by default on a
// compute capability 12.0 card, Strata 41cf05a0, include/strata/core/sm120_series.hpp; upstream commit 147-verify).
//
// The window's grouped routed-expert gate/up kernel (`window_moe_gu_<T>`, the old pin's native_gu_multi_kernel: one 32-lane warp per row), the entry-wise
// SwiGLU (`swiglu_entries_kernel`) and the q8_1 quantizer (`quantize_q8_1_kernel`) are replaced by ONE launch of upstream's `native_gu_swiglu_kernel<TG, STAGE>`:
// 16-lane sub-warp rows (`row_dot2_80_sub16`: a gate row and its up row at once, 100 % active lanes where the warp-per-row kernel idles half of them on its third
// pass), the SwiGLU product formed in the block and quantized there (`q8_1_store`), so the gate / up floats never round-trip through memory.
//
// Source: Strata 41cf05a0, src/kernels/cuda/iq_kernels.cu at the pinned upstream (third_party/strata/UPSTREAM.md), textually included (sm120_iq_prefix.cuh: the file up to the dequant
// banner, copied unchanged; the whole file's host launchers would instantiate ~60 MB of PTX) so every trait, row dot, q8_1_store and the
// grid staging are upstream's. A `__global__` template cannot be called from another kernel, so the body of native_gu_swiglu_kernel is repeated below as a
// `__device__` template, line for line, and one extern "C" kernel per gate/up format wraps it. The staging default is upstream's on a 12.0 card
// (`launch_gu_swiglu`: stage the codebook for 16 / 17 / 22 / 29, not for IQ3_XXS / IQ3_S (STRATA_IQ_STAGE_TABLES off), none for 23 / 42).
//
// Outputs are bit for bit the three kernels they replace: tools/decode-sm120/sm120_probe.cpp `gu` compares hq byte for byte against window_moe_gu_<T> +
// swiglu_entries_kernel + quantize_q8_1_kernel. Entries: sm120_moe_gu_swiglu_<T> for T in 16 17 18 21 22 23 (the split IQ formats with 80 dots a row at
// n_embd 2560 that the probe verified; 29 (IQ1_M) and 42 (Q2_0) would compile but are not probed, so they keep the three-kernel path, like every other gate/up format).
//
// Compile flags (the recipe of original_verify_window_moe_experts.cu): -ptx -O3 -arch=sm_120 -std=c++17 --fmad=true --ftz=false
#include "sm120_iq_prefix.cuh"   // opens namespace strata::kernels { namespace {


template <int TG, bool STAGE_GRID>
__device__ __forceinline__ void gu_swiglu_body(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                               const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                               const block_q8_1* __restrict__ xq, const NativeExpertLayout& L, block_q8_1* __restrict__ hq) {
    static_assert(kSplit<TG>, "native_gu_swiglu_kernel is for the split formats");
    static_assert((2560 / Fmt<TG>::qk) * Fmt<TG>::ipb == 80, "the 16-lane rows assume 80 dots a row at n_embd 2560");
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TG, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 512);
    __shared__ float sh[GRP_NC][32];
    const int sw = threadIdx.x >> 4, t = threadIdx.x & 15, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 32 + sw;                       // the hidden column (gate row r, up row r)
    const size_t g_off = (size_t) r * L.gu_row, u_off = L.up_off + (size_t) r * L.gu_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const float sg = L.tail_off ? ((const float*) (blob + L.tail_off))[0] : 1.0f;   // NVFP4: s_gate / s_up
        const float su = L.tail_off ? ((const float*) (blob + L.tail_off))[1] : 1.0f;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            float gv[GRP_NC], uv[GRP_NC];
            if (n == 1) {
                const int off1[1] = { ent_tok[e] * 80 };
                float a1[1], b1[1];
                row_dot2_80_sub16<TG, 1, true, STAGE_GRID>(blob + g_off, blob + u_off, xq, off1, 1, t, a1, b1, s_grid);
                gv[0] = a1[0]; uv[0] = b1[0];
            } else if (n == 2) {
                const int off2[2] = { ent_tok[e] * 80, ent_tok[e + 1] * 80 };
                float a2[2], b2[2];
                row_dot2_80_sub16<TG, 2, true, STAGE_GRID>(blob + g_off, blob + u_off, xq, off2, 2, t, a2, b2, s_grid);
#pragma unroll
                for (int c = 0; c < 2; ++c) { gv[c] = a2[c]; uv[c] = b2[c]; }
            } else if (n == 3) {
                const int off3[3] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80 };
                float a3[3], b3[3];
                row_dot2_80_sub16<TG, 3, true, STAGE_GRID>(blob + g_off, blob + u_off, xq, off3, 3, t, a3, b3, s_grid);
#pragma unroll
                for (int c = 0; c < 3; ++c) { gv[c] = a3[c]; uv[c] = b3[c]; }
            } else {
                const int off4[4] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80, ent_tok[e + 3] * 80 };
                float a4[4], b4[4];
                row_dot2_80_sub16<TG, 4, true, STAGE_GRID>(blob + g_off, blob + u_off, xq, off4, 4, t, a4, b4, s_grid);
#pragma unroll
                for (int c = 0; c < 4; ++c) { gv[c] = a4[c]; uv[c] = b4[c]; }
            }
            // sub-lane c holds entry c's sums (as the separate kernel's store): h of column r, entry c
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) {
                if (c < n && t == c) {
                    const float gg = gv[c] * sg, uu = uv[c] * su;
                    sh[c][sw] = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
                }
            }
            __syncthreads();
            if (warp < n) q8_1_store(sh[warp][lane], hq, (long long) (e + warp) * L.n_ff + (long long) blockIdx.x * 32 + lane);
            __syncthreads();
        }
    }
}

}  // namespace (the anonymous one the prefix opened)

// Kernel parameters, in upstream's order: (grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq); `L` is the 64-byte NativeExpertLayout by value.
// STAGE: upstream's default on a 12.0 card (see the header).
#define STRATA_SM120_GU_SWIGLU(T, STAGE)                                                                                  \
    extern "C" __global__ void __launch_bounds__(512) sm120_moe_gu_swiglu_##T(                                            \
        const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,                           \
        const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,    \
        NativeExpertLayout L, block_q8_1* __restrict__ hq) {                                                              \
        gu_swiglu_body<T, STAGE>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq);                                       \
    }
STRATA_SM120_GU_SWIGLU(16, true)
STRATA_SM120_GU_SWIGLU(17, true)
STRATA_SM120_GU_SWIGLU(18, false)
STRATA_SM120_GU_SWIGLU(21, false)
STRATA_SM120_GU_SWIGLU(22, true)
STRATA_SM120_GU_SWIGLU(23, false)
#undef STRATA_SM120_GU_SWIGLU

}  // namespace strata::kernels
