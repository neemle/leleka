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

// STRA-164 standalone fixed geometry candidate; not an independent oracle.
// Compile native group only: -O3 -arch=sm_120 --use_fast_math.
// Source: native_qsa.cu/native_rope.cu/native_qsa_indexer.cu, unchanged upstream.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
// Native theta is a runtime kernel parameter. Preserve its hardware approximate
// LG2 lowering: a literal operand is constant-folded to a different float word.
// Private module storage has no product write path or caller-selectable value.
namespace {
__device__ volatile uint32_t qsa_theta_word = 0x3f1ab32bu;
__device__ __forceinline__ float runtime_theta_scale(){
 return __uint_as_float(qsa_theta_word);
}
}
__device__ __forceinline__ float failure(){return __uint_as_float(0x7fc00000u);}
__device__ __forceinline__ float warp_sum(float x){
#pragma unroll
 for(int o=16;o;o>>=1)x+=__shfl_xor_sync(0xffffffffu,x,o); return x;
}
extern "C" __global__ void leleka_qsa_split_q_gate(const float* full,float* q,float* gate){
 int h=blockIdx.x,d=threadIdx.x; q[h*256+d]=full[h*512+d];gate[h*256+d]=full[h*512+256+d];
}
template<int C> __device__ void norm_row(const float* input,const float* gamma,float* output){
 int tid=threadIdx.x;input+=size_t(blockIdx.x)*C;output+=size_t(blockIdx.x)*C;
 float partial=0.0f;
 for(size_t col=tid;col<C;col+=256){float x=input[col];partial+=x*x;}
 __shared__ float sums[32];__shared__ int bad;
 if(tid==0)bad=0;__syncthreads();
 if(!isfinite(partial))atomicOr(&bad,1);
 partial=warp_sum(partial);int lane=tid%32;
 if(lane==0)sums[tid/32]=partial;__syncthreads();
 partial=lane<8?sums[lane]:0.0f;partial=warp_sum(partial);
 float mean=partial/C;float denominator=mean+1.0e-6f;float scale=rsqrtf(denominator);
 if(!isfinite(partial)||!isfinite(mean)||!isfinite(denominator)||denominator<=0.0f||!isfinite(scale))atomicOr(&bad,1);
 __syncthreads();
 for(size_t col=tid;col<C;col+=256){float y=scale*input[col]*gamma[col];output[col]=bad||!isfinite(y)?failure():y;}
}
extern "C" __global__ void leleka_qsa_norm_q(const float*x,const float*g,float*y){norm_row<256>(x,g,y);}
extern "C" __global__ void leleka_qsa_norm_k(const float*x,const float*g,float*y){norm_row<256>(x,g,y);}
extern "C" __global__ void leleka_qsa_norm_index_q(const float*x,const float*g,float*y){norm_row<128>(x,g,y);}
template<int W> __device__ void rope_row(const float*x,uint32_t position,float*y){
 int row=blockIdx.y,pair=threadIdx.x;if(pair>=W/2)return;size_t start=size_t(row)*W;
 if(pair>=32){y[start+2*pair]=x[start+2*pair];y[start+2*pair+1]=x[start+2*pair+1];return;}
 // Original host powf(1e7f,-2.f/64): exact word independently checked in build receipt.
 const float theta_scale=runtime_theta_scale();
 float theta=float(position)*powf(theta_scale,float(pair));float c=cosf(theta),s=sinf(theta);
 float a=x[start+pair],b=x[start+pair+32];float lo=a*c-b*s,hi=a*s+b*c;
 y[start+pair]=isfinite(lo)?lo:failure();y[start+pair+32]=isfinite(hi)?hi:failure();
}
extern "C" __global__ void leleka_qsa_rope_q(const float*x,uint32_t p,float*y){rope_row<256>(x,p,y);}
extern "C" __global__ void leleka_qsa_rope_k(const float*x,uint32_t p,float*y){rope_row<256>(x,p,y);}
extern "C" __global__ void leleka_qsa_rope_index_q(const float*x,uint32_t p,float*y){rope_row<128>(x,p,y);}
extern "C" __global__ void leleka_qsa_pack_kv(const float*k,const float*v,uint16_t*kh,uint16_t*vh){
 int i=blockIdx.x*256+threadIdx.x;kh[i]=__half_as_ushort(__float2half_rn(k[i]));vh[i]=__half_as_ushort(__float2half_rn(v[i]));
}
extern "C" __global__ void leleka_qsa_index_append(const float*raw,const float*gamma,const float*prior,float*next,uint32_t pos){
 int d=threadIdx.x,slot=pos%4;
 for(int i=d;i<512;i+=256)next[i]=prior[i];
 if(d<128)next[512+d]=prior[384+d];
 __syncthreads();
 float incoming=0.0f;
 if(d<128){incoming=__half2float(__float2half_rn(raw[d]));if(slot<3)next[slot*128+d]=isfinite(incoming)?incoming:failure();}
 if(pos!=0&&slot!=3)return;
 __shared__ float values[128],partials[32];__shared__ int bad;
 if(d==0)bad=0;__syncthreads();
 float mean=0.0f;
 if(d<128){float sum=pos==0?incoming:prior[d];
#pragma unroll
 for(int j=1;j<4;++j)sum=__fadd_rn(sum,pos==0||j==3?incoming:prior[j*128+d]);
 mean=__fmaf_rn(0.25f,sum,0.0f);if(!isfinite(incoming)||!isfinite(sum)||!isfinite(mean))atomicOr(&bad,1);}
 float square_sum=0.0f;if(d<128)square_sum+=mean*mean;
 square_sum=warp_sum(square_sum);int lane=d%32;
 if(lane==0)partials[d/32]=square_sum;__syncthreads();
 square_sum=lane<8?partials[lane]:0.0f;square_sum=warp_sum(square_sum);
 float denominator=square_sum/128+1.0e-6f;float scale=rsqrtf(denominator);
 if(!isfinite(square_sum)||!isfinite(denominator)||denominator<=0.0f||!isfinite(scale))atomicOr(&bad,1);
 if(d<128){values[d]=scale*mean*gamma[d];if(!isfinite(values[d]))atomicOr(&bad,1);}
 __syncthreads();if(d>=128)return;
 float y=values[d];if(d<64){int pair=d%32;uint32_t rope_pos=pos==0?0:4*(pos/4);
 float theta=float(rope_pos)*powf(runtime_theta_scale(),float(pair));float c=cosf(theta),s=sinf(theta);
 float a=values[pair],z=values[pair+32];y=d<32?a*c-z*s:a*s+z*c;}
 y=bad||!isfinite(y)?failure():y;
 next[512+d]=y;if(pos==0)next[384+d]=y;
}
