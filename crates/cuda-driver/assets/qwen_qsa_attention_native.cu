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

// Native_qsa.cu F32 sigmoid/multiply; -O3 -arch=sm_120 --use_fast_math.
// Independent oracle remains original native_qsa.cu, not this candidate.
#include <cuda_runtime.h>
#include <math.h>
extern "C" __global__ void leleka_qsa_gate_f32(const float*attn,const float*gate,float*out){
 size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
 float raw=gate[i];float sigmoid=1.0f/(1.0f+expf(-raw));float y=attn[i]*sigmoid;
 // exp(+large) == Inf legitimately saturates sigmoid to zero for finite raw.
 out[i]=isfinite(raw)&&isfinite(attn[i])&&isfinite(sigmoid)&&isfinite(y)?y:__uint_as_float(0x7fc00000u);
}
