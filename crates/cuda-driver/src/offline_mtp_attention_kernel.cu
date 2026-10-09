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

// Fixed MTP dense FP16 attention, derived from unchanged imported Strata:
// qsa_decode_attn.cu SHA256 42a5bee117efdd03eae5c110684f4e71fb290fe527db261386c4375c3f4fa5ba
// Original source lines84-247: chunk64, G12, HD256 and source-ordered merge.
// Lossless layout adapter: resident ascending causal cells [width][2][256].
// No pages, masks, arbitrary IDs, or batched query dimension in this closed ABI.
// Offline only: nvcc --ptx -std=c++17 -O3 -arch=sm_120 --fmad=true
// NVCC12.8.93 ordinary profile: default FTZ=false, precise div/sqrt; NO fastmath.
// Candidate regeneration source; never the independent original oracle.
// Chunk grid(chunks,2), block256; merge grid24, block256; dynamic shared0.
// Q/output24576B; K/V width*1024B; Q/K/V aligned16, all outputs disjoint.
// width1..32768, chunks=ceil(width/64)1..512; caller validates before launch.
// Scratch4*(chunks*24*(256+2)+64), including original64-float padding.
// Source-defined -FLT_MAX sentinel, masked tail and exp(-Inf)=+0 retained.
// Raw invalid operands/ordinary arithmetic overflow become qNaN. Runtime must
// refuse the complete candidate atomically; source/build is not qualification.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <stdint.h>

namespace {
constexpr int HD=256, G=12, CHUNK=64, THREADS=256, WARPS=8;
__device__ __forceinline__ bool finite(float x) {
    return (__float_as_uint(x)&0x7f800000u)!=0x7f800000u;
}
__device__ __forceinline__ float invalid() { return __uint_as_float(0x7fc00000u); }
__device__ __forceinline__ float checked(float x) { return finite(x)?x:invalid(); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for(int o=16;o>0;o>>=1) v=checked(v+__shfl_xor_sync(0xffffffffu,v,o));
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for(int o=16;o>0;o>>=1) v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,o));
    return v;
}
__device__ __forceinline__ void load8(const uint16_t* p,long long row,int d0,float* out) {
    const uint4 raw=*reinterpret_cast<const uint4*>(p+row*HD+d0);
    const __half2* h2=reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for(int j=0;j<4;++j) {
        const float2 f=__half22float2(h2[j]);
        out[2*j]=checked(f.x); out[2*j+1]=checked(f.y);
    }
}
// Match unchanged original NVCC12.8.93 lowering: round term1 first,
// fuse term0 into it, then ordered terms2..7. Source expression contraction
// is asymmetric in the first pair; reversing it changes finite output bits.
__device__ __forceinline__ float dot8(const float* k,const float4 a,const float4 b) {
    float s=checked(k[1]*a.y);
    s=checked(fmaf(k[0],a.x,s)); s=checked(fmaf(k[2],a.z,s));
    s=checked(fmaf(k[3],a.w,s)); s=checked(fmaf(k[4],b.x,s));
    s=checked(fmaf(k[5],b.y,s)); s=checked(fmaf(k[6],b.z,s));
    return checked(fmaf(k[7],b.w,s));
}
__device__ __forceinline__ float probability(float score,float maximum) {
    // Finite operands may subtract to -Inf. This original saturation is valid;
    // +Inf/NaN differences are not. __expf(-Inf) preserves native +0.
    const float difference=score-maximum;
    if (!(difference<=0.0f)) return invalid();
    const float e=__expf(difference);
    return finite(e)&&e>=0.0f?e:invalid();
}
}

extern "C" __global__ void __launch_bounds__(THREADS) leleka_mtp_attn_chunk_f16(
    const float* __restrict__ q,const uint16_t* __restrict__ k,const uint16_t* __restrict__ v,
    float* __restrict__ part_acc,float* __restrict__ part_m,float* __restrict__ part_l,
    unsigned width,unsigned n_chunks) {
    __shared__ __align__(16) float sq[G][HD];
    __shared__ float sp[G][CHUNK];
    __shared__ long long srow[CHUNK];
    const int chunk=blockIdx.x,kvh=blockIdx.y,t=threadIdx.x,lane=t&31,warp=t>>5;
    const int c0=chunk*CHUNK,n_here=min(CHUNK,int(width)-c0),slot=kvh*int(n_chunks)+chunk;
    if(n_here<=0) {
        if(t<G) {part_m[slot*G+t]=-FLT_MAX;part_l[slot*G+t]=0.0f;}
        return;
    }
    for(int i=t;i<G*HD;i+=THREADS) sq[i/HD][i%HD]=checked(q[(size_t)(kvh*G)*HD+i]);
    if(t<CHUNK) srow[t]=t<n_here?(long long)(c0+t)*2+kvh:-1;
    __syncthreads();
    for(int c=warp;c<CHUNK;c+=WARPS) {
        if(c>=n_here||srow[c]<0) {if(lane<G)sp[lane][c]=-FLT_MAX;continue;}
        float k8[8];load8(k,srow[c],lane*8,k8);
#pragma unroll
        for(int h=0;h<G;++h) {
            const float4 qa=*reinterpret_cast<const float4*>(&sq[h][lane*8]);
            const float4 qb=*reinterpret_cast<const float4*>(&sq[h][lane*8+4]);
            float s=dot8(k8,qa,qb);
            s=warp_sum(s);
            if(lane==0)sp[h][c]=checked(s*0.0625f);
        }
    }
    __syncthreads();
    for(int h=warp;h<G;h+=WARPS) {
        const float a=sp[h][lane],b=sp[h][lane+32];
        // fmaxf suppresses a lone NaN; track invalid real cells separately.
        const bool bad=__any_sync(0xffffffffu,
            (lane<n_here&&!finite(a))||(lane+32<n_here&&!finite(b)));
        const float m=warp_max(fmaxf(a,b));
        const float ea=lane<n_here?probability(a,m):0.0f;
        const float eb=lane+32<n_here?probability(b,m):0.0f;
        sp[h][lane]=bad?invalid():ea;
        sp[h][lane+32]=bad?invalid():eb;
        const float l=warp_sum(ea+eb);
        if(lane==0) {part_m[slot*G+h]=bad?invalid():m;part_l[slot*G+h]=bad?invalid():l;}
    }
    __syncthreads();
    float acc[G];bool invalid_values=false;
#pragma unroll
    for(int h=0;h<G;++h)acc[h]=0.0f;
    for(int c=0;c<n_here;++c) {
        if(srow[c]<0)continue;
        const float value=checked(__half2float(__ushort_as_half(v[srow[c]*HD+t])));
        invalid_values|=!finite(value);
#pragma unroll
        for(int h=0;h<G;++h)acc[h]=checked(fmaf(sp[h][c],value,acc[h]));
    }
#pragma unroll
    for(int h=0;h<G;++h) {
        part_acc[((size_t)slot*G+h)*HD+t]=acc[h];
        invalid_values|=!finite(acc[h]);
    }
    // Preserve empty/sentinel no-acc-read semantics while preventing a sentinel
    // from hiding invalid V or an ordinary value-FMA overflow. No extra shared
    // allocation: the block vote only affects malformed candidates.
    const bool bad_values=__syncthreads_or(invalid_values);
    if(bad_values&&t<G)part_m[slot*G+t]=invalid();
}

extern "C" __global__ void __launch_bounds__(HD) leleka_mtp_attn_merge_f32(
    const float* __restrict__ part_acc,const float* __restrict__ part_m,
    const float* __restrict__ part_l,float* __restrict__ output,unsigned n_chunks) {
    const int h=blockIdx.x,kvh=h/G,hl=h%G,d=threadIdx.x;
    float M=-FLT_MAX;bool bad=false;
    for(unsigned c=0;c<n_chunks;++c) {
        const float m=part_m[(kvh*n_chunks+c)*G+hl];
        bad|=!finite(m);M=fmaxf(M,m);
    }
    float L=0.0f,acc=0.0f;
    for(unsigned c=0;c<n_chunks;++c) {
        const unsigned slot=kvh*n_chunks+c;
        const float m=part_m[slot*G+hl];
        if(m==-FLT_MAX)continue;
        const float w=probability(m,M);
        const float l=checked(part_l[slot*G+hl]);
        const float a=checked(part_acc[((size_t)slot*G+hl)*HD+d]);
        L=checked(fmaf(l,w,L));acc=checked(fmaf(a,w,acc));
    }
    const float result=L>0.0f?acc/L:0.0f;
    output[(size_t)h*HD+d]=bad||!finite(L)||!finite(acc)?invalid():checked(result);
}
