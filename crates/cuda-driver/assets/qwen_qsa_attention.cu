// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{norm.cu,common.cuh,unary.cu}.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// STRA-165 selected qsa_attend candidate, NOT the split-K fast_decode profile.
// Ordinary -O3 -arch=sm_120 --fmad=true --ftz=false; no --use_fast_math.
// Independent expected source is original qsa.cu/qsa_parity.cpp, not this file.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
__device__ __forceinline__ float failure(){return __uint_as_float(0x7fc00000u);}
__device__ __forceinline__ float h2f(uint16_t x){return __half2float(__ushort_as_half(x));}
__device__ __forceinline__ float warp_max(float v){for(int o=16;o;o>>=1)v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,o));return v;}
__device__ __forceinline__ float warp_sum(float v){for(int o=16;o;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);return v;}
extern "C" __global__ void leleka_qsa_attend(const float* __restrict__ q,const uint16_t* __restrict__ k_scratch,const uint16_t* __restrict__ v_scratch,float* __restrict__ attn,uint32_t width){

    const long long n_ids = width; const int n_head=24,n_head_kv=2,head_dim=256; float* weights=nullptr;
    extern __shared__ float s_w[];       // CAPACITY floats (scores, then weights) + 32 for the reductions
    float* red = s_w;                    // red[0..31] live past the scores/weights: see the launch
    float* w = s_w + 32;
    const int h = blockIdx.x; __shared__ int bad; if(threadIdx.x==0)bad=0; __syncthreads();
    const int d = threadIdx.x;
    // AN EMPTY SELECTION IS HANDLED HERE, not by a host early return.  The wrapper used to check `n_ids == 0`
    // and `cudaMemsetAsync` the output, but `n_ids` is a device value now - so the branch has to be on the
    // device, and this is also the only form a graph can replay: the launch is unconditional and the kernel
    // decides.  Below the selection bound the selection is the IDENTITY, so `n_ids` is never 0 there; it is
    // reachable only for a genuinely empty cache, and the reference returns zeros for that.
    if (n_ids == 0) {
        for (int i = d; i < head_dim; i += blockDim.x) attn[(size_t) h * head_dim + i] = 0.0f;
        return;
    }
    const int kv = h / (n_head / n_head_kv);       // ops.cpp L8729: iv2 = iq2 / rv2, NOT h % n_head_kv
    const float scale = 1.0f / sqrtf((float) head_dim);
    const int lane = d & 31, wid = d >> 5, nwarp = (int) ((blockDim.x + 31) >> 5);

    for (long long j = d; j < n_ids; j += blockDim.x) {
        const uint16_t* krow = k_scratch + (j * n_head_kv + kv) * head_dim;
        float acc = 0.0f;
        for (int i = 0; i < head_dim; ++i) acc += h2f(krow[i]) * q[(size_t) h * head_dim + i];
        w[j] = acc * scale; if(!isfinite(acc)||!isfinite(w[j]))atomicOr(&bad,1);
    }
    __syncthreads();

    if(bad){attn[(size_t)h*head_dim+d]=failure();return;}
    float mx = -FLT_MAX;    // not -inf, whose double -> float conversion nvcc warns about
    for (long long j = d; j < n_ids; j += blockDim.x) mx = fmaxf(mx, w[j]);
    mx = warp_max(mx);
    if (lane == 0) red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < nwarp) ? red[lane] : -FLT_MAX;
        mx = warp_max(mx);
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();
    mx = red[0];
    __syncthreads();

    float sum = 0.0f;
    for (long long j = d; j < n_ids; j += blockDim.x) {
        const float delta=w[j]-mx; const float e = expf(delta); if(!isfinite(delta)||!isfinite(e))atomicOr(&bad,1);
        w[j] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarp) ? red[lane] : 0.0f;
        sum = warp_sum(sum);
        if (lane == 0) {red[0] = 1.0f / sum; if(!isfinite(sum)||sum<=0.0f||!isfinite(red[0]))atomicOr(&bad,1);}
    }
    __syncthreads();
    const float inv = red[0];
    __syncthreads();

    float acc = 0.0f;
    for (long long j = 0; j < n_ids; ++j)
        acc += (w[j] * inv) * h2f(v_scratch[(j * n_head_kv + kv) * head_dim + d]);
    attn[(size_t) h * head_dim + d] = bad||!isfinite(acc)?failure():acc;
    if (weights != nullptr) {
        for (long long j = d; j < n_ids; j += blockDim.x) weights[(size_t) h * n_ids + j] = w[j] * inv;
    }

}
