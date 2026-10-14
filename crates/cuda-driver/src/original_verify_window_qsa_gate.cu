// Original native_qsa.cu `gate` (strata::kernels, anonymous namespace), exported under an extern "C" name for the
// literal Verifier window (verify.cpp `native_qsa_gate_apply`, QSA layer branch of `record_window`). Body unchanged.
//
// Original launch (native_qsa.cu): gate<<<(n_head*head_dim + 255) / 256, 256, 0, stream>>>(attn, q_full, output,
// n_head, head_dim) with q_full rows of [head][2][head_dim] (the gate is the second half of each head).
//
// COMPILE WITH --use_fast_math: CMakeLists.txt lists native_qsa.cu under COMPILE_OPTIONS "--use_fast_math", so the
// Original `expf` here is ex2.approx.ftz and the division is rcp.approx.ftz. The sealed `mtp_full_gate` (precise
// flags) and the single-token `leleka_qsa_native_gate` (fast math, flattened 24x256 gate, no head stride) are NOT
// this kernel.
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

extern "C" __global__ void verify_window_qsa_gate(const float* attn, const float* __restrict__ q_full, float* output,
                                                   int n_head, int head_dim) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(n_head) * head_dim) return;
    const std::size_t head = i / head_dim, channel = i % head_dim;
    const float raw = q_full[head * 2 * head_dim + head_dim + channel];
    const float sigmoid = 1.0f / (1.0f + expf(-raw));
    output[i] = attn[i] * sigmoid;
}
