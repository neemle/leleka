// Offline compilation source; not a runtime/toolkit dependency.
// EXPERIMENTAL control vector on the residual stream (`--control-vector-scaled`, llama.cpp's cvec with the
// `--cvec-mode project` extension): after layer l's FFN write, every hyper-connection stream h of every token
// becomes `h - s (h . v) v` (project, v unit, s = |d|) or `h + d` (add). Steering changes model output by design:
// it is off by default, switched per request through a device flag, and the driver refuses the program without
// an explicit ExperimentalOptIn (experimental.rs). With the flag off and no pending write the kernel is a no-op;
// with a pending write it applies the fused hyper-connection read's own arithmetic.
//
// LITERAL PORT of Strata 41cf05a0, src/kernels/cuda/cvec.cu: `cvec_kernel`'s BODY and `sigmoidf_` are
// byte-identical to the Original's (experimental_cvec.rs::literal_bodies_match_the_original). Edits:
// `__global__ cvec_kernel` became the `__device__ cvec_kernel_body` function called by the `extern "C" __global__`
// entry; the host tables (g_dev, cvec_upload, cvec_apply) are Rust. A null `bo`/`inj` is a 64-bit zero argument.
//
// Entry (grid / block): leleka_cvec_apply  (hc, T) / 256
//
// STATUS: NOT COMPILED OR RUN (no nvcc here). PTX pin is zero until Root freezes it. Intended offline compile:
// nvcc 12.8.93 -ptx -O3 -arch=sm_120, precise math (the Original builds cvec.cu with default flags); note that
// `__expf` in `sigmoidf_` is the fast intrinsic, exactly as in the Original.
#include <cstdint>

namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // n_embd up to 4096, held in registers between the dot and the update

// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// one block per (stream, token): the pending write, then h . v over the stream, then the update
// one block per (stream, token): the pending write, then h . v over the stream, then the update
__device__ __forceinline__ void cvec_kernel_body(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                            const int* __restrict__ on, int mode, int64_t layer, int n, int hc, int64_t r_ld,
                            const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                            int64_t inj_ld, int write) {
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const bool steer = *on != 0 && s != 0.0f;   // uniform over the block
    if (!steer && !write) return;
    const float* v = dir + layer * n;
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float x[MAXK];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = r[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (steer && mode == 0) dot = fmaf(xv, v[d], dot);
        }
    }
    if (steer && mode == 0) {
        __shared__ float part[THREADS / 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * s;   // s (h . v)
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (steer) xv = mode == 0 ? fmaf(-dot, v[d], xv) : xv + v[d];
            r[d] = xv;
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256) leleka_cvec_apply(
    float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l, const int* __restrict__ on,
    int mode, long long layer, int n, int hc, long long r_ld, const float* __restrict__ bo, long long bo_ld,
    const float* __restrict__ inj, long long inj_ld, int write) {
    cvec_kernel_body(R, dir, s_l, on, mode, (int64_t) layer, n, hc, (int64_t) r_ld, bo, (int64_t) bo_ld, inj,
                     (int64_t) inj_ld, write);
}
