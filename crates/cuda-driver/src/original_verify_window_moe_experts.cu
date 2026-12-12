// src/original_verify_window_moe_experts.cu - the grouped native-expert gate/up and down kernels of the
// Verifier window (child of `original_verify`, producer family MoE / FFN).
//
// Original: Strata 41cf05a0, src/kernels/cuda/iq_kernels.cu, `native_expert_grouped`:
//
//     launch_gu<T>   -> native_gu_kernel<T> | native_gu_multi_kernel<T>      (kSplit<T> selects the second)
//     swiglu_entries_kernel, quantize_q8_1_kernel                            (sealed in mtp_original_full_head_iq.ptx)
//     launch_down<T> -> native_down_kernel<T> | native_down_multi_kernel<T>
//
// `native_gu_kernel<T>` and friends are TEMPLATES instantiated by the in-TU host wrapper, and no sealed PTX
// instantiates them for the target's expert formats (mtp_original_full_head_iq.ptx carries the swiglu and q8_1
// quantize kernels, the MMVQ heads and the dequantizers, but neither the gu nor the down grouped kernels). This
// translation unit textually includes the sealed copy of iq_kernels.cu (so every trait, `row_dot`, `row_dot_multi`,
// `Fmt`, `Split`, `kSplit`, `GU_ROWS`, `GRP_NC` and the STRATA_GU_FMTS / STRATA_D_FMTS lists are the Original's,
// unchanged) and adds one `extern "C"` kernel per format whose body is the Original kernel body, line for line
// (a `__global__` template cannot be called from another kernel, so the bodies are `__device__` templates here).
// The exports are named by ggml type: window_moe_gu_<T> (T in STRATA_GU_FMTS) and window_moe_down_<T> (T in
// STRATA_D_FMTS). The split/non-split choice of `launch_gu` / `launch_down` is made at compile time per type,
// exactly as in the Original with STRATA_OLD_IQ_MMVQ unset (the default).
//
// Build: precise flags (nvcc --ptx -std=c++17 -O3 -arch=sm_120 --fmad=true --ftz=false);
// Strata 41cf05a0, CMakeLists.txt gives iq_kernels.cu no per-source options (it is not in the --use_fast_math list).
#include "mtp_original_full_head_iq.cu"

namespace strata::kernels {
namespace {

// native_gu_kernel<TG> / native_gu_multi_kernel<TG>
template<int TG>
__device__ __forceinline__ void window_gu_body(const unsigned long long* __restrict__ grp_ptr,
                                               const int32_t* __restrict__ grp_start,
                                               const int32_t* __restrict__ n_groups,
                                               const int32_t* __restrict__ ent_tok,
                                               const block_q8_1* __restrict__ xq, const NativeExpertLayout& L,
                                               float* __restrict__ gate, float* __restrict__ up) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * GU_ROWS + warp;             // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr = blob + (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if constexpr (!kSplit<TG>) {
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
            if (lane == 0) (is_up ? up : gate)[(size_t) e * L.n_ff + r] = s;
        }
    } else {
        float* dst = is_up ? up : gate;
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            int off[GRP_NC];
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
            float s[GRP_NC];
            row_dot_multi<TG, GRP_NC>(wr, xq, off, n, nb, lane, s);
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c)
                if (c < n && lane == c) dst[(size_t) (e + c) * L.n_ff + r] = s[c];
        }
    }
}

// native_down_kernel<TD> / native_down_multi_kernel<TD>
template<int TD>
__device__ __forceinline__ void window_down_body(const unsigned long long* __restrict__ grp_ptr,
                                                 const int32_t* __restrict__ grp_start,
                                                 const int32_t* __restrict__ n_groups,
                                                 const int32_t* __restrict__ ent_dst,
                                                 const block_q8_1* __restrict__ hq, const NativeExpertLayout& L,
                                                 float* __restrict__ out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= L.n_embd) return;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr = blob + L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if constexpr (!kSplit<TD>) {
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TD>(wr, hq + (size_t) e * hb, nb, lane);
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s;
        }
    } else {
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            int off[GRP_NC];
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
            float s[GRP_NC];
            row_dot_multi<TD, GRP_NC>(wr, hq, off, n, nb, lane, s);
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c)
                if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
        }
    }
}

}  // namespace

// Kernel parameters, in the Original's order: (grp_ptr, grp_start, n_groups, ent_tok, xq, L, gate, up).
// `L` is the 64-byte NativeExpertLayout by value (gu_type, d_type, n_embd, n_ff, gu_row, d_row, up_off, down_off, bytes).
#define STRATA_WINDOW_GU(T)                                                                                          \
    extern "C" __global__ void __launch_bounds__(256) window_moe_gu_##T(                                              \
        const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,                       \
        const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,                                   \
        const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) { \
        window_gu_body<T>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, gate, up);                                   \
    }
STRATA_GU_FMTS(STRATA_WINDOW_GU)
#undef STRATA_WINDOW_GU

// Kernel parameters, in the Original's order: (grp_ptr, grp_start, n_groups, ent_dst, hq, L, out).
#define STRATA_WINDOW_DOWN(T)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256) window_moe_down_##T(                                            \
        const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,                       \
        const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,                                   \
        const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {                          \
        window_down_body<T>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);                                      \
    }
STRATA_D_FMTS(STRATA_WINDOW_DOWN)
#if defined(LELEKA_GEOMETRY_Q4_LITE)
// The IQ down formats of the GSQ-RCO Qwen4 files (upstream Strata carries them in its STRATA_D_FMTS); the decoders
// are the gate/up ones above.  Only the q4_lite kernel set has these entries.
STRATA_WINDOW_DOWN(16)
STRATA_WINDOW_DOWN(17)
STRATA_WINDOW_DOWN(18)
STRATA_WINDOW_DOWN(21)
STRATA_WINDOW_DOWN(22)
#endif
#undef STRATA_WINDOW_DOWN

}  // namespace strata::kernels
