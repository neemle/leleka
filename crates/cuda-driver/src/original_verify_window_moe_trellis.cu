// The grouped native-expert gate/up and down kernels of the verify window for trellis experts, their matrices held as
// the weight files hold them (`trellis_decode.cuh`): window_moe_gu_200 and window_moe_down_200, with the parameters
// of the window_moe_gu_<T> / window_moe_down_<T> kernels of `original_verify_window_moe_experts.cu`. Their shape is that of the Original's
// decode-once kernels: one warp per matrix row, the group's activations taken four at a time, each 32-weight part
// decoded once per pass, the activations in q8_1 and the products summed per warp.
//
// Build: precise flags as the other window experts (nvcc --ptx -std=c++17 -O3 -arch=sm_120 --fmad=true --ftz=false),
// then seal the bytes in original_verify/moe/trellis_experts.rs.
#include "common.cuh"
#include "trellis_decode.cuh"

namespace {

// Upstream's NativeExpertLayout, the 64-byte by-value kernel parameter.
struct NativeExpertLayout {
    int gu_type, d_type;
    long long n_embd, n_ff;
    size_t gu_row, d_row, up_off, down_off, bytes;
};
static_assert(sizeof(NativeExpertLayout) == 64, "expert layout");

constexpr int GU_ROWS = 8;  // rows per block, one warp each
constexpr int GRP_NC = 4;   // activations of a group taken per pass over a row
constexpr int PARTS = 8;    // 32-weight parts of a block, one q8_1 block each

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The codes and the scales of one row of nb blocks.
struct TrellisRow {
    const uint8_t * codes;
    const half * scales;
};

// Row r of a matrix of `rows` rows: the code blocks of the whole matrix come first, the scales of its blocks after.
__device__ __forceinline__ TrellisRow trellis_matrix_row(
        const uint8_t * matrix, const size_t rows, const size_t r, const size_t nb) {
    const half * scales = (const half *) (matrix + rows * nb * TRELLIS_CODE_BYTES);
    return {matrix + r * nb * TRELLIS_CODE_BYTES, scales + r * nb};
}

// One row of nb blocks against the n <= GRP_NC activations x + off[0..n), the whole warp: part k = (block, part of the
// block) is lane-strided.
__device__ __forceinline__ void trellis_row_dot(
        const TrellisRow row, const uint8_t * levels, const block_q8_1 * __restrict__ x, const int (&off)[GRP_NC],
        const int n, const int nb, const int lane, float (&s)[GRP_NC]) {
#pragma unroll
    for (int c = 0; c < GRP_NC; ++c) s[c] = 0.0f;
    for (int k = lane; k < nb * PARTS; k += 32) {
        const int kbx = k / PARTS, part = k % PARTS;
        const uint32_t * codes = (const uint32_t *) (row.codes + (size_t) kbx * TRELLIS_CODE_BYTES);
        uint32_t w[4];
        w[0] = codes[3 * part];
        w[1] = codes[3 * part + 1];
        w[2] = codes[3 * part + 2];
        w[3] = codes[(3 * part + 3) % TRELLIS_CODE_WORDS];
        int values[8];
        trellis_unpack(w, levels, values);
        const float scale = __half2float(row.scales[kbx]);
#pragma unroll
        for (int c = 0; c < GRP_NC; ++c) {
            if (c >= n) continue;
            const block_q8_1 * y = x + off[c] + kbx * PARTS + part;
            const int * ys = (const int *) y->qs;
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(values[j], ys[j], sumi);
            s[c] += scale * __low2float(y->ds) * sumi;
        }
    }
#pragma unroll
    for (int c = 0; c < GRP_NC; ++c)
        if (c < n) s[c] = warp_sum(s[c]);
}

}  // namespace

// (grp_ptr, grp_start, n_groups, ent_tok, xq, L, gate, up)
extern "C" __global__ void __launch_bounds__(256) window_moe_gu_200(
        const unsigned long long * __restrict__ grp_ptr, const int32_t * __restrict__ grp_start,
        const int32_t * __restrict__ n_groups, const int32_t * __restrict__ ent_tok,
        const block_q8_1 * __restrict__ xq, NativeExpertLayout L, float * __restrict__ gate, float * __restrict__ up) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * GU_ROWS + warp;  // 0 .. 2 * n_ff
    if (row >= 2 * L.n_ff) return;
    __shared__ uint32_t table[TRELLIS_TABLE_WORDS];
    trellis_share_table(table);
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const uint8_t * blob = (const uint8_t *) grp_ptr[g];
    const int nb = (int) (L.n_embd / 256), xb = (int) (L.n_embd / 32);
    const TrellisRow wr = trellis_matrix_row(blob + (is_up ? L.up_off : 0), L.n_ff, r, nb);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    float * dst = is_up ? up : gate;
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        int off[GRP_NC];
#pragma unroll
        for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
        float s[GRP_NC];
        trellis_row_dot(wr, (const uint8_t *) table, xq, off, n, nb, lane, s);
#pragma unroll
        for (int c = 0; c < GRP_NC; ++c)
            if (c < n && lane == c) dst[(size_t) (e + c) * L.n_ff + r] = s[c];
    }
}

// (grp_ptr, grp_start, n_groups, ent_dst, hq, L, out)
extern "C" __global__ void __launch_bounds__(256) window_moe_down_200(
        const unsigned long long * __restrict__ grp_ptr, const int32_t * __restrict__ grp_start,
        const int32_t * __restrict__ n_groups, const int32_t * __restrict__ ent_dst,
        const block_q8_1 * __restrict__ hq, NativeExpertLayout L, float * __restrict__ out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * GU_ROWS + warp;
    if (r >= L.n_embd) return;
    __shared__ uint32_t table[TRELLIS_TABLE_WORDS];
    trellis_share_table(table);
    const uint8_t * blob = (const uint8_t *) grp_ptr[g];
    const int nb = (int) (L.n_ff / 256), hb = (int) (L.n_ff / 32);
    const TrellisRow wr = trellis_matrix_row(blob + L.down_off, L.n_embd, r, nb);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        int off[GRP_NC];
#pragma unroll
        for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
        float s[GRP_NC];
        trellis_row_dot(wr, (const uint8_t *) table, hq, off, n, nb, lane, s);
#pragma unroll
        for (int c = 0; c < GRP_NC; ++c)
            if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
    }
}
