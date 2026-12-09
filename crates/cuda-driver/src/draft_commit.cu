// draft-round: the verifier's accepted-prefix commit graph, GDN layers fused (docs/experiments/draft-round-5090.md). The QSA layers are draft_commit_qsa.cu (fast-math).
//
// The commit graph of the Original-literal verifier is 182 serial kernel nodes: for each of the 36 GDN layers `verify_gdn_conv_commit_kernel` +
// `verify_gdn_step_norm_multi_kernel` (the replay of the accepted tokens through the layer's recurrence) and for each of the 12 QSA layers one tail restore copy and
// eight `verify_qsa_append_analytic` launches, one per window row (original_verify.cu, original_verify_qsa.cu). The layers are independent of each other, so one launch
// per kind covers all of them. Every output word is computed by the same operations in the same order as by the kernels above:
//
//  * GDN: the recurrence state `s` of a (layer, head, column, row group) is updated token by token exactly as in `verify_gdn_step_norm_multi_kernel`
//    (same loads, same fmaf chain for kv, same red[] reduction order, same delta and fmaf update). The Original's replay also computes the layer's OUTPUT for every token
//    (the o dot products, the RMS norm, the gated y write into a scratch region called `y_dummy` that nothing reads); that part never feeds the state and is not computed here.
//  * the conv history update of `verify_gdn_conv_commit_kernel` runs as extra blocks of the same launch (it reads qkv and the old history, writes only the history).
//  * the state-independent loads of all accepted tokens (the key vector, the value, the gate and the beta of each token) are issued before the token loop instead of inside it.
//
// The kernel argument is a by-value struct of u64 words; the per-layer addresses of the GDN operands are affine in the layer (canonical state/history, qkv_L, h_L, gate_L, beta_L).
// Compile: nvcc --ptx -O3 -arch=sm_120 --fmad=true --ftz=false (the recipe of original_verify.cu, which is not on the fast-math list).
#include "leleka_geometry.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

constexpr int S = 128, RG = 4, RPG = S / RG;
constexpr int H_K = 16, H_V = LK_SSM_V_HEADS, C_QKV = LK_SSM_CONV_CHANNELS;
constexpr int MAX_N = 8;                  // window rows (max_t)

struct GdnCommitArgs {
    uint64_t state_base;   // canonical GDN allocation: layer i state at + i * layer_bytes, history at + i * layer_bytes + hist_off
    uint64_t layer_bytes;
    uint64_t hist_off;
    uint64_t qkv_base;     // [36][max_t][10240] f32
    uint64_t h_base;       // [36][max_t][10240] f32
    uint64_t gate_base;    // [36][max_t][48] f32
    uint64_t beta_base;    // [36][max_t][48] f32
    uint64_t commit;       // int32 [n_keep, ...]
    uint64_t max_t;
};

// grid (48 + 20, 36), block (128, 4): blocks x < 48 replay one head of one layer, the other 20 are the conv history commit of the layer (10240 channels / 512 threads)
extern "C" __global__ void __launch_bounds__(S * RG) draft_commit_gdn_layers(GdnCommitArgs a) {
    __shared__ float sk[MAX_N][S];
    __shared__ float red[2][RG][S];
    const int layer = blockIdx.y;
    int n = *reinterpret_cast<const int32_t*>(a.commit);
    if (n <= 0) return;                       // both Original kernels do nothing for an empty keep
    if (n > MAX_N) n = MAX_N;
    const size_t max_t = (size_t) a.max_t;
    if (blockIdx.x >= H_V) {                  // verify_gdn_conv_commit_kernel
        const int c = (blockIdx.x - H_V) * (S * RG) + threadIdx.y * S + threadIdx.x;
        if (c >= C_QKV) return;
        float* hist = reinterpret_cast<float*>(a.state_base + (uint64_t) layer * a.layer_bytes + a.hist_off);
        const float* qkv = reinterpret_cast<const float*>(a.qkv_base) + (size_t) layer * max_t * C_QKV;
        float seq[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int src = n + j;            // the last three of [hist(3) | x_0..x_{n-1}]
            seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C_QKV + c];
        }
        hist[c * 3] = seq[0];
        hist[c * 3 + 1] = seq[1];
        hist[c * 3 + 2] = seq[2];
        return;
    }
    // verify_gdn_step_norm_multi_kernel without the output path
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * S + col;
    const int qh = head % H_K;
    const int qk = S * H_K;                   // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
    const float* hbuf = reinterpret_cast<const float*>(a.h_base) + (size_t) layer * max_t * C_QKV;
    const float* gate = reinterpret_cast<const float*>(a.gate_base) + (size_t) layer * max_t * H_V;
    const float* beta = reinterpret_cast<const float*>(a.beta_base) + (size_t) layer * max_t * H_V;
    float* state = reinterpret_cast<float*>(a.state_base + (uint64_t) layer * a.layer_bytes);
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * H_V + head) * S + col;
    const size_t row_stride = (size_t) H_V * S;
    // everything that does not depend on the state, for all n tokens, before the recurrence
    float v[MAX_N], g[MAX_N], b[MAX_N];
#pragma unroll
    for (int t = 0; t < MAX_N; ++t) {
        if (t < n) {
            const float* ht = hbuf + (size_t) t * C_QKV;
            if (tid < S) sk[t][tid] = ht[qk + qh * S + tid];
            v[t] = ht[2 * qk + head * S + col];
            g[t] = __expf(gate[(size_t) t * H_V + head]);
            b[t] = beta[(size_t) t * H_V + head];
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    __syncthreads();
#pragma unroll
    for (int t = 0; t < MAX_N; ++t) {
        if (t < n) {
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[t][rg * RPG + r], kv);
            red[t & 1][rg][col] = kv;
            __syncthreads();                  // one barrier per token: red is double buffered, the next write goes to the other buffer
            const float kv_col = red[t & 1][0][col] + red[t & 1][1][col] + red[t & 1][2][col] + red[t & 1][3][col];
            const float delta = (v[t] - g[t] * kv_col) * b[t];
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = fmaf(g[t], s[r], sk[t][rg * RPG + r] * delta);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}
