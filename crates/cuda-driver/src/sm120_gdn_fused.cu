// verify window, GDN layers (docs/experiments/verify-gdn-fused-kernels.md). Two switches, one asset, sm_120 only.
//
// LELEKA_SM120_FUSED_GDN: the three kernels of a GDN layer of the Original-literal verify window
//   verify_gdn_conv_l2_multi_kernel (grid 80 x T)  -> verify_gdn_ab_multi_kernel / chain_gdn_ab_multi_kernel -> verify_gdn_step_norm_multi_kernel (48 blocks of 128 x 4)
// as ONE launch of the Original's step loop (`leleka_verify_gdn_fused_step`, 48 blocks of 128 x 4, one block per value head):
//  * the conv prologue: the block convolves its head's q, k and v channels (three chunks of 128) for the NEW tokens [t_begin, t_end) into shared memory. The blocks of heads < 16 write q and k to `h`
//    (one writer per q/k chunk), every block writes its v chunk, because the commit graph (draft_commit.cu) and a later split-window group read `h`;
//  * the gates: with ab_x != 0 two warps (alpha row `head`, beta row `head`) compute gate and beta of the new tokens and write them to `gate` / `beta`; with ab_x == 0 (SIDE_MIXER: they came from
//    side stream 0 and the stream joined before this launch) they are read;
//  * the tokens before t_begin (a split window's earlier group) are read from h / gate / beta, as the Original reads them;
//  * the step loop: the Original's loop with its loads redirected to shared memory. A replayed token (t < t_begin) needs the state update only: its o dot product and the output path
//    never feed the state and are not computed (as draft_commit.cu).
// Every output word is computed by the same operations in the same order as by the kernels above. The arithmetic is written with the SAME plain C++ expressions as original_verify.cu
// and NOT with __fmul_rn / __fadd_rn intrinsics: ptxas contracts a plain `mul.f32` feeding an `add.f32` / `sub.f32` into one FFMA (checked with ptxas 13.2 on a two instruction kernel),
// the `.rn` forms it never contracts, so the loader's JIT of original_verify.ptx fuses `v - g * kv` (the sealed PTX has a plain mul.f32 + sub.f32) and an intrinsic version would not.
// The same expression shape gives the same PTX, hence the same contraction decisions (the PTX of every phase is compared with the sealed one by a unit test).
//
// LELEKA_SM120_GDN_AB_UNROLL: upstream STRATA_SMALL_UNR bit 1 (08b20b104, gdn_ab_body): the same a/b projection with the weight/activation loop at constant trip counts (ten passes of 32 lanes, a
// constant number of tokens for T <= 6), as its own entries `leleka_gdn_ab_unrolled_t*`. One warp a row (96 rows: alpha 0..47, beta 48..95), any block of 1 or 2 warps: the host launches
// 96 blocks of 32 threads (the shape of chain_gdn_ab_multi_kernel, which `LELEKA_CHAIN=all` records) or upstream's 48 blocks of 64.
//
// Compile: nvcc --ptx -O3 -arch=sm_120 -std=c++17 --fmad=true --ftz=false (the recipe of original_verify.cu / draft_commit.cu, which are not on the fast-math list).
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

constexpr int S = 128, RG = 4, RPG = S / RG;
constexpr int H_K = 16, H_V = 48, C_QKV = 10240, QK = S * H_K, VALUE_DIM = S * H_V;
constexpr int MAX_N = 8;                          // window rows (max_t)
constexpr int N_EMBD = 2560, AB_CHUNKS = N_EMBD / 8 / 32;   // ten passes of 32 lanes over a weight row of 320 uint4

// by-value kernel argument: u64 words (the host side is FusedGdnStep::words in original_verify_window_gdn_fused.rs)
struct FusedGdnArgs {
    uint64_t state;        // canonical state of the layer, f32 [128][48][128] (read only: the window never writes it)
    uint64_t hist;         // canonical conv history of the layer, f32 [10240][3] (read only)
    uint64_t qkv;          // qkv rows of the layer, f32 [max_t][10240]
    uint64_t conv_w;       // conv weights, f32 [10240][4]
    uint64_t h;            // conv + L2 rows of the layer, f32 [max_t][10240] (written for the new tokens)
    uint64_t gate;         // f32 [max_t][48]
    uint64_t beta;         // f32 [max_t][48]
    uint64_t z;            // gate projection rows, f32 [max_t][6144]
    uint64_t gamma;        // norm weights, f32 [128]
    uint64_t y;            // output rows, f32 [max_t][6144]
    uint64_t ab_x;         // activation row of token t_begin, f32 [m][2560]; 0: gate and beta are already in `gate` / `beta`
    uint64_t ab_alpha_w;   // bf16 [48][2560]
    uint64_t ab_beta_w;    // bf16 [48][2560]
    uint64_t ab_dt;        // f32 [48]
    uint64_t ab_a;         // f32 [48]
    uint64_t eps_bits;     // the f32 epsilon, bits in the low word
    uint64_t t_begin;      // first new token
    uint64_t t_end;        // window rows so far (<= 8)
};

struct FusedShared {
    float q[MAX_N][S], k[MAX_N][S], v[MAX_N][S];   // conv + L2 output (new tokens) or h rows (replayed tokens)
    float red_kv[2][RG][S];                        // double buffered by token parity: a replayed token has one barrier
    float red_o[RG][S];
    float l2[2][RG][S / 32];                       // per conv group, double buffered by iteration
    float wsum[S / 32];
    float gate[MAX_N], beta[MAX_N];
};

// ---- the conv of verify_gdn_conv_l2_multi_kernel for channel c of token t (the Original's expression) ----
__device__ __forceinline__ float conv_silu(const FusedGdnArgs& a, int c, int t) {
    const float* hist = reinterpret_cast<const float*>(a.hist);
    const float* qkv = reinterpret_cast<const float*>(a.qkv);
    const float* w = reinterpret_cast<const float*>(a.conv_w);
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;                  // index into [hist(3) | x...]
        win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C_QKV + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C_QKV + c];
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    return sum / (1.0f + __expf(-sum));
}

// ---- one conv task: (kind 0 q, 1 k, 2 v) x (new token). The barrier count is the same for every thread of the block. ----
__device__ __forceinline__ void conv_new_tokens(const FusedGdnArgs& a, FusedShared& sh, int head) {
    const int col = threadIdx.x, rg = threadIdx.y, lane = col & 31, warp = col >> 5;
    const int tb = (int) a.t_begin, tasks = 3 * ((int) a.t_end - tb), qh = head % H_K;
    const float eps = __uint_as_float((uint32_t) a.eps_bits);
    float* h = reinterpret_cast<float*>(a.h);
    for (int it = 0; it * RG < tasks; ++it) {
        const int task = it * RG + rg, kind = task % 3, t = tb + task / 3;
        const bool valid = task < tasks, l2 = valid && kind < 2;
        const int c = (kind == 0 ? qh : (kind == 1 ? H_K + qh : 2 * H_K + head)) * S + col;
        float y = valid ? conv_silu(a, c, t) : 0.0f;
        float sq = y * y;                 // the partials of a v task or an idle task are never read
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) sh.l2[it & 1][rg][warp] = sq;
        __syncthreads();
        if (l2) {
            const float ss = sh.l2[it & 1][rg][0] + sh.l2[it & 1][rg][1] + sh.l2[it & 1][rg][2] + sh.l2[it & 1][rg][3];
            y *= rsqrtf(ss + eps);
        }
        if (!valid) continue;
        (kind == 0 ? sh.q : (kind == 1 ? sh.k : sh.v))[t][col] = y;
        if (kind == 2 || head < H_K) h[(size_t) t * C_QKV + c] = y;
    }
    __syncthreads();
}

// ---- the tokens before t_begin come from h / gate / beta, as the Original reads them ----
__device__ __forceinline__ void load_replayed_tokens(const FusedGdnArgs& a, FusedShared& sh, int head) {
    const int tid = threadIdx.y * S + threadIdx.x, qh = head % H_K;
    const float* h = reinterpret_cast<const float*>(a.h);
    for (int t = 0; t < (int) a.t_begin; ++t) {
        if (tid < S) {
            sh.k[t][tid] = h[(size_t) t * C_QKV + QK + qh * S + tid];
            sh.v[t][tid] = h[(size_t) t * C_QKV + 2 * QK + head * S + tid];
        }
    }
}
__device__ __forceinline__ void load_gate_rows(const FusedGdnArgs& a, FusedShared& sh, int head) {
    const int tid = threadIdx.y * S + threadIdx.x;
    const int last = a.ab_x != 0 ? (int) a.t_begin : (int) a.t_end;   // the rows from t_begin on are written by the ab warps
    if (tid < last) {
        sh.gate[tid] = reinterpret_cast<const float*>(a.gate)[(size_t) tid * H_V + head];
        sh.beta[tid] = reinterpret_cast<const float*>(a.beta)[(size_t) tid * H_V + head];
    }
}

// ---- the alpha / beta projection of one row (verify_gdn_ab_multi_kernel / chain_gdn_ab_multi_kernel arithmetic) ----
struct AbRow { uint4 w[AB_CHUNKS]; };
__device__ __forceinline__ AbRow ab_load_row(const uint16_t* wa, const uint16_t* wb, int head, bool is_beta, int lane) {
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) head * N_EMBD);
    AbRow row;
#pragma unroll
    for (int q = 0; q < AB_CHUNKS; ++q) row.w[q] = __ldg(w4 + lane + 32 * q);
    return row;
}
// per-lane partial dot products: chunk ascending, token independent (the Original's order)
__device__ __forceinline__ void ab_partials(const AbRow& row, const float* x, int lane, int m, float (&acc)[MAX_N]) {
#pragma unroll
    for (int t = 0; t < MAX_N; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int q = 0; q < AB_CHUNKS; ++q) {
        const int j = lane + 32 * q;
#pragma unroll
        for (int t = 0; t < MAX_N; ++t) {
            if (t >= m) break;
            const float* xt = x + (size_t) t * N_EMBD;
            const float4 xa = *reinterpret_cast<const float4*>(xt + j * 8);
            const float4 xb = *reinterpret_cast<const float4*>(xt + j * 8 + 4);
            float v = acc[t];
            v = fmaf(__uint_as_float(row.w[q].x << 16), xa.x, v); v = fmaf(__uint_as_float(row.w[q].x & 0xffff0000u), xa.y, v);
            v = fmaf(__uint_as_float(row.w[q].y << 16), xa.z, v); v = fmaf(__uint_as_float(row.w[q].y & 0xffff0000u), xa.w, v);
            v = fmaf(__uint_as_float(row.w[q].z << 16), xb.x, v); v = fmaf(__uint_as_float(row.w[q].z & 0xffff0000u), xb.y, v);
            v = fmaf(__uint_as_float(row.w[q].w << 16), xb.z, v); v = fmaf(__uint_as_float(row.w[q].w & 0xffff0000u), xb.w, v);
            acc[t] = v;
        }
    }
}
// the gate (alpha row) or beta (beta row) of a reduced dot product
__device__ __forceinline__ float ab_value(float a, bool is_beta, float dt, float ssm_a) {
    if (is_beta) return 1.0f / (1.0f + __expf(-a));
    const float v = a + dt;
    const float sp = v > 20.0f ? v : log1pf(__expf(v));
    return sp * ssm_a;
}

__device__ __forceinline__ void ab_new_tokens(const FusedGdnArgs& a, FusedShared& sh, int head, const AbRow& row) {
    const int lane = threadIdx.x & 31, tb = (int) a.t_begin, m = (int) a.t_end - tb;
    const bool is_beta = (threadIdx.x >> 5) == 1;
    float acc[MAX_N];
    ab_partials(row, reinterpret_cast<const float*>(a.ab_x), lane, m, acc);
#pragma unroll
    for (int t = 0; t < MAX_N; ++t) {
        if (t >= m) break;
        float sum = acc[t];
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane != 0) continue;
        const float v = ab_value(sum, is_beta, reinterpret_cast<const float*>(a.ab_dt)[head], reinterpret_cast<const float*>(a.ab_a)[head]);
        (is_beta ? sh.beta : sh.gate)[tb + t] = v;
        (is_beta ? reinterpret_cast<float*>(a.beta) : reinterpret_cast<float*>(a.gate))[(size_t) (tb + t) * H_V + head] = v;
    }
}

// ---- the Original's step loop (verify_gdn_step_norm_multi_kernel) over shared memory ----
__device__ __forceinline__ void output_token(const FusedGdnArgs& a, FusedShared& sh, int head, int t, float o) {
    const int col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const float eps = __uint_as_float((uint32_t) a.eps_bits);
    sh.red_o[rg][col] = o;
    __syncthreads();
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = (sh.red_o[0][col] + sh.red_o[1][col] + sh.red_o[2][col] + sh.red_o[3][col]) * rsqrtf((float) S);
        sq_part = oc * oc;
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) sh.wsum[tid >> 5] = sq_part;
    }
    __syncthreads();
    if (rg != 0) return;
    const float ss = sh.wsum[0] + sh.wsum[1] + sh.wsum[2] + sh.wsum[3];
    const float scale = rsqrtf(ss / (float) S + eps);
    const float zz = reinterpret_cast<const float*>(a.z)[(size_t) t * VALUE_DIM + head * S + col];
    reinterpret_cast<float*>(a.y)[(size_t) t * VALUE_DIM + head * S + col] =
        oc * scale * reinterpret_cast<const float*>(a.gamma)[col] * (1.0f / (1.0f + __expf(-zz)));
}

__device__ __forceinline__ void recurrence(const FusedGdnArgs& a, FusedShared& sh, int head) {
    const int col = threadIdx.x, rg = threadIdx.y, n = (int) a.t_end, tb = (int) a.t_begin;
    const float* state = reinterpret_cast<const float*>(a.state) + ((size_t) (rg * RPG) * H_V + head) * S + col;
    float s[RPG];
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = state[(size_t) r * H_V * S];
    for (int t = 0; t < n; ++t) {
        const float g = __expf(sh.gate[t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sh.k[t][rg * RPG + r], kv);
        sh.red_kv[t & 1][rg][col] = kv;
        __syncthreads();
        const float kv_col = sh.red_kv[t & 1][0][col] + sh.red_kv[t & 1][1][col] + sh.red_kv[t & 1][2][col] + sh.red_kv[t & 1][3][col];
        const float delta = (sh.v[t][col] - g * kv_col) * sh.beta[t];
        if (t < tb) {                     // a replayed token: its state update is needed, its output is not
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sh.k[t][rg * RPG + r] * delta);
            continue;
        }
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sh.k[t][rg * RPG + r] * delta);
            o = fmaf(s[r], sh.q[t][rg * RPG + r], o);
        }
        output_token(a, sh, head, t, o);
    }
}

// grid (48), block (128, 4): one block per value head
extern "C" __global__ void __launch_bounds__(S * RG) leleka_verify_gdn_fused_step(FusedGdnArgs a) {
    __shared__ FusedShared sh;
    const int head = blockIdx.x, warp = (threadIdx.y * S + threadIdx.x) >> 5;
    AbRow row;
    if (a.ab_x != 0 && warp < 2) {        // the weight loads are in flight while the whole block convolves
        row = ab_load_row(reinterpret_cast<const uint16_t*>(a.ab_alpha_w), reinterpret_cast<const uint16_t*>(a.ab_beta_w), head, warp == 1,
                          threadIdx.x & 31);
    }
    load_replayed_tokens(a, sh, head);
    load_gate_rows(a, sh, head);
    conv_new_tokens(a, sh, head);
    if (a.ab_x != 0 && warp < 2) ab_new_tokens(a, sh, head, row);
    __syncthreads();
    recurrence(a, sh, head);
}

// ------------------------------------------------------------------------------------------------------------------
// LELEKA_SM120_GDN_AB_UNROLL: upstream gdn_ab_body (STRATA_SMALL_UNR bit 1) on the Original's arguments.
// ------------------------------------------------------------------------------------------------------------------
template <int MAX_T, bool EXACT_T>
__device__ __forceinline__ void ab_unrolled_body(const float* __restrict__ x, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
                                                 const float* __restrict__ dt, const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                 float* __restrict__ beta, int h_v, int T) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * N_EMBD);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int jj = 0; jj < AB_CHUNKS; ++jj) {   // the ten passes, j = lane + 32 jj, all < 320
        const int j = lane + 32 * jj;
        const uint4 wv = __ldg(w4 + j);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (!EXACT_T && t >= T) break;
            const float* xt = x + (size_t) t * N_EMBD;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
            float v = acc[t];
            v = fmaf(__uint_as_float(wv.x << 16), xa.x, v); v = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, v);
            v = fmaf(__uint_as_float(wv.y << 16), xa.z, v); v = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, v);
            v = fmaf(__uint_as_float(wv.z << 16), xb.x, v); v = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, v);
            v = fmaf(__uint_as_float(wv.w << 16), xb.z, v); v = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, v);
            acc[t] = v;
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (!EXACT_T && t >= T) break;
        float sum = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane != 0) continue;
        const float v = ab_value(sum, is_beta, dt[r], ssm_a[r]);
        (is_beta ? beta : gate)[(size_t) t * h_v + r] = v;
    }
}

// the Original's argument list (x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T); 2 h_v rows, one warp each
#define LELEKA_AB_UNROLLED(NAME, MAX_T, EXACT_T)                                                                                          \
    extern "C" __global__ void __launch_bounds__(64) NAME(const float* __restrict__ x, const uint16_t* __restrict__ wa,                   \
                                                          const uint16_t* __restrict__ wb, const float* __restrict__ dt,                  \
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,                      \
                                                          float* __restrict__ beta, int n, int h_v, int T) {                              \
        (void) n;  /* n == 2560: the host refuses any other width */                                                                      \
        ab_unrolled_body<MAX_T, EXACT_T>(x, wa, wb, dt, ssm_a, gate, beta, h_v, T);                                                       \
    }
LELEKA_AB_UNROLLED(leleka_gdn_ab_unrolled_t1, 1, true)
LELEKA_AB_UNROLLED(leleka_gdn_ab_unrolled_t2, 2, true)
LELEKA_AB_UNROLLED(leleka_gdn_ab_unrolled_t3, 3, true)
LELEKA_AB_UNROLLED(leleka_gdn_ab_unrolled_t4, 4, true)
LELEKA_AB_UNROLLED(leleka_gdn_ab_unrolled_t5, 5, true)
LELEKA_AB_UNROLLED(leleka_gdn_ab_unrolled_t6, 6, true)
LELEKA_AB_UNROLLED(leleka_gdn_ab_unrolled_t8, 8, false)   // T = 7 and 8: upstream's kVerifyNarrowT loop, the token count a run time argument
