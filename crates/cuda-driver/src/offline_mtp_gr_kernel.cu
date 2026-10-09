// MIT License
//
// Copyright (c) 2026 Niko1221 and the Strata contributors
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

// Fixed single-token MTP fused GR producer, original Strata fused_gr.cu
// SHA256 6a5547c0c58e41e964898a6b70b9a6cda8c3c3bd3462878eb732e6156dd14899
// Header SHA256 0506a16f95e4f0ab05dab62619d642598282677a126efa05303a8b278b712360
// MTP attention apply=false, MLP apply=true; source plain v1, not opt-in v3.
// HC4/N2560/H320, already-converted gamma, fixed epsilon1e-6.
// Offline only: nvcc --ptx -std=c++17 -O3 -arch=sm_120 --fmad=true
// NVCC12.8.93 ordinary defaults FTZ=false/precise div/sqrt. NO fastmath.
// Candidate regeneration source, not the independent original oracle.
// Four pointer-only entries; down grid41/block256/shared41104B;
// up grid80/block256/shared1792B; dynamic0. Exact whole disjoint allocations.
// R/norm/R_out40960B, bo/mixed10240B, inject/rs16B, lo1280B,
// BF16 down/up6553600B each, inject81920B. Vector bases align16.
// Raw/ordinary invalid arithmetic becomes qNaN, atomically refused by producer.
// Source exp saturation +Inf/denominator+Inf/signedzero remains admissible.
// No source/build success alone grants a production qualification.

#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int N=2560,HC=4,D=N*HC,LR=320,THREADS=256,WARPS=8;
constexpr int DOWN_BLOCKS=LR/WARPS,UP_COLS=32;
__device__ __forceinline__ bool finite(float x) {
    return (__float_as_uint(x)&0x7f800000u)!=0x7f800000u;
}
__device__ __forceinline__ float invalid() { return __uint_as_float(0x7fc00000u); }
__device__ __forceinline__ float checked(float x) { return finite(x)?x:invalid(); }
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for(int o=16;o>0;o>>=1)x=checked(x+__shfl_xor_sync(0xffffffffu,x,o));
    return x;
}
__device__ __forceinline__ float denominator(float x) {
    x=checked(x);
    const float result=1.0f+__expf(-x);
    // Finite x may saturate the original exponential (or its internal log2(e)
    // multiply) to +Inf. Ordinary division by this denominator preserves zero.
    return result>0.0f?result:invalid();
}
__device__ __forceinline__ float sigmoid(float x) { return checked(1.0f/denominator(x)); }
__device__ __forceinline__ float dot8(const uint4 w,const float* x) {
    float acc=0.0f;
    const uint32_t v[4]={w.x,w.y,w.z,w.w};
#pragma unroll
    for(int j=0;j<4;++j) {
        acc=checked(fmaf(checked(__uint_as_float(v[j]<<16)),checked(x[2*j]),acc));
        acc=checked(fmaf(checked(__uint_as_float(v[j]&0xffff0000u)),checked(x[2*j+1]),acc));
    }
    return acc;
}

template<bool Apply>
__device__ __forceinline__ void down(const float* R,const float* bo_prev,const float* inj_prev,
    const float* w_norm,const uint16_t* w_down,const uint16_t* w_inject,
    float* lo,float* rs,float* inject_out) {
    __shared__ __align__(16) float xn[D];
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const int t=threadIdx.x,lane=t&31,warp=t>>5;
    float gw[HC];
#pragma unroll
    for(int c=0;c<HC;++c)gw[c]=Apply?checked(2.0f*sigmoid(inj_prev[c]/float(HC))):0.0f;
    float ss[HC]={0.0f,0.0f,0.0f,0.0f};bool bad=false;
    for(int i=t*4;i<D;i+=THREADS*4) {
        const int c=i/N,d=i-c*N;
        float4 r=*reinterpret_cast<const float4*>(R+i);
        bad|=!finite(r.x)||!finite(r.y)||!finite(r.z)||!finite(r.w);
        if constexpr(Apply) {
            const float4 b=*reinterpret_cast<const float4*>(bo_prev+d);
            bad|=!finite(b.x)||!finite(b.y)||!finite(b.z)||!finite(b.w)||!finite(gw[c]);
            r.x=fmaf(b.x,gw[c],r.x);r.y=fmaf(b.y,gw[c],r.y);
            r.z=fmaf(b.z,gw[c],r.z);r.w=fmaf(b.w,gw[c],r.w);
            bad|=!finite(r.x)||!finite(r.y)||!finite(r.z)||!finite(r.w);
        }
        const float4 g=*reinterpret_cast<const float4*>(w_norm+i);
        bad|=!finite(g.x)||!finite(g.y)||!finite(g.z)||!finite(g.w);
        // Preserve this compound expression: observing a separately rounded
        // square/mean can inhibit the original ordinary-profile contraction.
        const float sq=r.x*r.x+r.y*r.y+r.z*r.z+r.w*r.w;
#pragma unroll
        for(int cc=0;cc<HC;++cc)if(cc==c)ss[cc]+=sq;
        *reinterpret_cast<float4*>(xn+i)=make_float4(r.x*g.x,r.y*g.y,r.z*g.z,r.w*g.w);
    }
#pragma unroll
    for(int c=0;c<HC;++c) {
        const float v=warp_sum(ss[c]);
        if(lane==0)part[warp][c]=v;
    }
    // No extra shared storage; any malformed raw/norm operand poisons scales.
    const bool bad_norm=__syncthreads_or(bad);
    if(t<HC) {
        float sum=0.0f;
        for(int w=0;w<WARPS;++w)sum+=part[w][t];
        // All square sums are nonnegative; overflow cannot be canceled. Checking
        // their final sum suffices without splitting the source arithmetic DAG.
        const float den=sum/float(N)+1e-6f;
        const float scale=rsqrtf(den);
        s_rs[t]=bad_norm||!finite(sum)||!finite(den)||!(den>0.0f)?invalid():checked(scale);
        if(blockIdx.x==0)rs[t]=s_rs[t];
    }
    __syncthreads();
    for(int i=t;i<D;i+=THREADS)xn[i]=checked(checked(xn[i])*s_rs[i/N]);
    __syncthreads();
    const bool inject_block=blockIdx.x==DOWN_BLOCKS;
    const int row=inject_block?warp:blockIdx.x*WARPS+warp;
    if(inject_block&&warp>=HC)return;
    const uint16_t* wrow=(inject_block?w_inject:w_down)+(size_t)row*D;
    const uint4* w4=reinterpret_cast<const uint4*>(wrow);
    float acc=0.0f;
#pragma unroll 4
    for(int j=lane;j<D/8;j+=32)acc=checked(acc+dot8(__ldg(w4+j),xn+j*8));
    acc=warp_sum(acc);
    if(lane!=0)return;
    if(inject_block)inject_out[row]=checked(acc);
    else {
        const float x=checked(acc/float(HC));
        lo[row]=checked(x/denominator(x));
    }
}

template<bool Apply>
__device__ __forceinline__ void up(const float* R,const float* bo_prev,const float* inj_prev,
    const float* w_norm,const uint16_t* w_up,const float* input_lo,const float* rs,
    float* R_out,float* mixed) {
    __shared__ __align__(16) float lo[LR];
    __shared__ float g[HC][UP_COLS];
    const int t=threadIdx.x,lane=t&31,warp=t>>5,d0=blockIdx.x*UP_COLS;
    for(int k=t;k<LR;k+=THREADS)lo[k]=checked(input_lo[k]);
    __syncthreads();
    for(int r=warp;r<HC*UP_COLS;r+=WARPS) {
        const int c=r/UP_COLS,dd=r-c*UP_COLS,i=c*N+d0+dd;
        const uint4* w4=reinterpret_cast<const uint4*>(w_up+(size_t)i*LR);
        float acc=dot8(__ldg(w4+lane),lo+lane*8);
        if(lane<LR/8-32)acc=checked(acc+dot8(__ldg(w4+32+lane),lo+(32+lane)*8));
        acc=warp_sum(acc);
        if(lane==0) {
            float rv=checked(R[i]);
            if constexpr(Apply) {
                rv=checked(fmaf(checked(bo_prev[d0+dd]),checked(2.0f*sigmoid(inj_prev[c]/float(HC))),rv));
                R_out[i]=rv;
            }
            const float x=checked(checked(rv*checked(w_norm[i]))*checked(rs[c]));
            g[c][dd]=checked(x*sigmoid(acc));
        }
    }
    __syncthreads();
    if(t<UP_COLS) {
        float sum=0.0f;
#pragma unroll
        for(int c=0;c<HC;++c)sum=checked(sum+g[c][t]);
        mixed[d0+t]=checked(sum/float(HC));
    }
}
}

extern "C" __global__ void __launch_bounds__(THREADS) leleka_mtp_gr_attention_down_f32_bf16(
    const float* r,const float* norm,const uint16_t* w_down,const uint16_t* inject,
    float* lo,float* rs,float* inject_out) {
    down<false>(r,nullptr,nullptr,norm,w_down,inject,lo,rs,inject_out);
}
extern "C" __global__ void __launch_bounds__(THREADS) leleka_mtp_gr_attention_up_f32_bf16(
    const float* r,const float* norm,const uint16_t* w_up,const float* lo,const float* rs,float* mixed) {
    up<false>(r,nullptr,nullptr,norm,w_up,lo,rs,nullptr,mixed);
}
extern "C" __global__ void __launch_bounds__(THREADS) leleka_mtp_gr_mlp_down_f32_bf16(
    const float* r,const float* bo_prev,const float* inj_prev,const float* norm,
    const uint16_t* w_down,const uint16_t* inject,float* lo,float* rs,float* inject_out) {
    down<true>(r,bo_prev,inj_prev,norm,w_down,inject,lo,rs,inject_out);
}
extern "C" __global__ void __launch_bounds__(THREADS) leleka_mtp_gr_mlp_up_f32_bf16(
    const float* r,const float* bo_prev,const float* inj_prev,const float* norm,
    const uint16_t* w_up,const float* lo,const float* rs,float* r_out,float* mixed) {
    up<true>(r,bo_prev,inj_prev,norm,w_up,lo,rs,r_out,mixed);
}
