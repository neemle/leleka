// Experimental source-only IQ3_XXS GU18, M640/K2560/T1..64. No StreamK/fixup.
// Native IQ3 codebook/sign decode: ggml 3cf03257f219afbe7334045ff7c6a06ac68c627d.
// Native arithmetic witness: grouped PTX SHA7882054865e555010d4d60fc21f1aebb97b10dc06af1afe3d09fce2196ac3767.
// MMA fragment layout follows ggml mma.cuh tile<16,8,int>/tile<16,8,half2>
// physical word mapping, equivalently PTX m16n8k32 signed int8 row.col layout.
// MIT License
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

#include <cuda_runtime.h>
#include <stdint.h>
__device__ __constant__ unsigned char iq3_native_grid[1024] = {4, 4, 4, 4, 20, 4, 4, 4, 36, 4, 4, 4, 12, 12, 4, 4, 28, 12, 4, 4, 62, 12, 4, 4, 4, 20, 4, 4, 20, 20, 4, 4, 12, 28, 4, 4, 20, 36, 4, 4, 28, 62, 4, 4, 44, 62, 4, 4, 12, 4, 12, 4, 28, 4, 12, 4, 4, 12, 12, 4, 20, 12, 12, 4, 12, 20, 12, 4, 44, 20, 12, 4, 4, 28, 12, 4, 20, 28, 12, 4, 12, 36, 12, 4, 36, 44, 12, 4, 4, 62, 12, 4, 4, 4, 20, 4, 20, 4, 20, 4, 36, 4, 20, 4, 12, 12, 20, 4, 4, 20, 20, 4, 20, 20, 20, 4, 12, 28, 20, 4, 28, 28, 20, 4, 62, 28, 20, 4, 12, 44, 20, 4, 62, 44, 20, 4, 44, 62, 20, 4, 12, 4, 28, 4, 62, 4, 28, 4, 4, 12, 28, 4, 20, 12, 28, 4, 44, 20, 28, 4, 4, 62, 28, 4, 28, 12, 36, 4, 62, 28, 36, 4, 36, 36, 36, 4, 62, 44, 36, 4, 28, 62, 36, 4, 44, 62, 36, 4, 12, 4, 44, 4, 62, 4, 44, 4, 20, 28, 44, 4, 20, 44, 44, 4, 44, 28, 52, 4, 36, 52, 52, 4, 4, 12, 62, 4, 36, 12, 62, 4, 52, 12, 62, 4, 28, 36, 62, 4, 12, 52, 62, 4, 12, 4, 4, 12, 28, 4, 4, 12, 4, 12, 4, 12, 20, 12, 4, 12, 12, 20, 4, 12, 28, 20, 4, 12, 4, 28, 4, 12, 20, 28, 4, 12, 36, 28, 4, 12, 62, 36, 4, 12, 4, 44, 4, 12, 4, 4, 12, 12, 20, 4, 12, 12, 12, 12, 12, 12, 4, 20, 12, 12, 20, 20, 12, 12, 12, 4, 20, 12, 28, 4, 20, 12, 4, 12, 20, 12, 20, 12, 20, 12, 12, 20, 20, 12, 4, 28, 20, 12, 20, 62, 20, 12, 4, 4, 28, 12, 20, 4, 28, 12, 4, 20, 28, 12, 12, 28, 28, 12, 52, 36, 28, 12, 52, 52, 28, 12, 12, 4, 36, 12, 44, 4, 36, 12, 4, 44, 36, 12, 4, 20, 44, 12, 36, 20, 44, 12, 52, 36, 44, 12, 12, 62, 44, 12, 44, 4, 52, 12, 20, 20, 62, 12, 4, 36, 62, 12, 4, 4, 4, 20, 20, 4, 4, 20, 12, 12, 4, 20, 28, 12, 4, 20, 4, 20, 4, 20, 20, 20, 4, 20, 52, 20, 4, 20, 12, 28, 4, 20, 20, 36, 4, 20, 12, 4, 12, 20, 28, 4, 12, 20, 44, 4, 12, 20, 4, 12, 12, 20, 20, 12, 12, 20, 12, 20, 12, 20, 4, 28, 12, 20, 28, 52, 12, 20, 62, 52, 12, 20, 4, 62, 12, 20, 4, 4, 20, 20, 20, 4, 20, 20, 12, 12, 20, 20, 62, 12, 20, 20, 4, 20, 20, 20, 20, 20, 20, 20, 62, 28, 20, 20, 4, 36, 20, 20, 44, 44, 20, 20, 12, 4, 28, 20, 4, 12, 28, 20, 36, 12, 28, 20, 4, 62, 28, 20, 36, 62, 28, 20, 44, 28, 36, 20, 28, 44, 36, 20, 28, 4, 44, 20, 62, 20, 44, 20, 12, 36, 44, 20, 36, 62, 44, 20, 12, 4, 62, 20, 28, 4, 62, 20, 52, 12, 62, 20, 44, 36, 62, 20, 12, 4, 4, 28, 4, 12, 4, 28, 20, 12, 4, 28, 12, 20, 4, 28, 28, 20, 4, 28, 4, 44, 4, 28, 44, 52, 4, 28, 20, 62, 4, 28, 4, 4, 12, 28, 20, 4, 12, 28, 4, 20, 12, 28, 12, 28, 12, 28, 36, 36, 12, 28, 52, 36, 12, 28, 12, 4, 20, 28, 28, 4, 20, 28, 4, 12, 20, 28, 44, 20, 20, 28, 20, 44, 20, 28, 20, 62, 20, 28, 12, 12, 28, 28, 28, 28, 28, 28, 4, 28, 36, 28, 62, 36, 36, 28, 20, 62, 36, 28, 4, 4, 44, 28, 52, 4, 44, 28, 20, 20, 44, 28, 44, 44, 44, 28, 36, 12, 52, 28, 52, 28, 52, 28, 28, 52, 52, 28, 28, 28, 62, 28, 4, 52, 62, 28, 36, 4, 4, 36, 62, 12, 4, 36, 44, 28, 4, 36, 62, 28, 4, 36, 28, 44, 4, 36, 62, 44, 4, 36, 36, 62, 12, 36, 4, 20, 20, 36, 62, 28, 20, 36, 4, 36, 20, 36, 4, 52, 20, 36, 52, 52, 20, 36, 62, 4, 28, 36, 44, 36, 28, 36, 36, 4, 36, 36, 12, 44, 36, 36, 36, 52, 36, 36, 44, 20, 44, 36, 28, 36, 44, 36, 4, 62, 44, 36, 44, 4, 62, 36, 4, 12, 62, 36, 20, 12, 62, 36, 4, 28, 62, 36, 20, 12, 4, 44, 12, 36, 4, 44, 4, 62, 4, 44, 4, 4, 12, 44, 52, 4, 12, 44, 52, 20, 12, 44, 44, 44, 12, 44, 36, 12, 20, 44, 20, 28, 20, 44, 20, 62, 20, 44, 20, 4, 28, 44, 28, 44, 28, 44, 4, 12, 36, 44, 28, 20, 36, 44, 62, 20, 36, 44, 20, 62, 36, 44, 20, 4, 44, 44, 12, 28, 44, 44, 4, 44, 52, 44, 36, 20, 62, 44, 20, 36, 62, 44, 36, 20, 4, 52, 36, 36, 4, 52, 52, 36, 4, 52, 36, 52, 4, 52, 12, 20, 12, 52, 12, 52, 12, 52, 62, 12, 20, 52, 36, 52, 20, 52, 4, 28, 28, 52, 52, 28, 28, 52, 36, 36, 36, 52, 44, 4, 44, 52, 20, 44, 44, 52, 28, 28, 52, 52, 28, 4, 62, 52, 12, 20, 62, 52, 28, 4, 4, 62, 44, 4, 4, 62, 62, 4, 4, 62, 4, 12, 4, 62, 20, 28, 4, 62, 20, 44, 4, 62, 52, 20, 12, 62, 4, 36, 12, 62, 20, 12, 20, 62, 44, 36, 20, 62, 20, 44, 20, 62, 4, 4, 28, 62, 44, 12, 28, 62, 28, 28, 28, 62, 4, 52, 28, 62, 12, 20, 36, 62, 12, 36, 36, 62, 4, 4, 44, 62, 20, 4, 44, 62, 36, 20, 44, 62, 4, 28, 52, 62};

__device__ __forceinline__ unsigned read_u32(const unsigned char* p) {
    return unsigned(p[0]) | (unsigned(p[1])<<8) | (unsigned(p[2])<<16) | (unsigned(p[3])<<24);
}
__device__ __forceinline__ unsigned signed_grid4(const unsigned char* weights,
                                                unsigned row, unsigned group, unsigned k) {
    const unsigned char* block=weights+(row*10u+group/8u)*98u;
    unsigned sub=group%8u;
    unsigned aux=read_u32(block+66u+sub*4u);
    unsigned s=(aux>>(7u*(k/8u)))&127u;
    s |= (__popc(s)&1u)<<7;
    unsigned code=block[2u+sub*8u+k/4u];
    unsigned out=0u;
#pragma unroll
    for(unsigned j=0;j<4u;++j) {
        int v=int(iq3_native_grid[code*4u+j]);
        if((s>>(k%8u+j))&1u) v=-v;
        out |= unsigned(static_cast<unsigned char>(v))<<(j*8u);
    }
    return out;
}
// D4 is integer-only transport from the exact certified native Q8_1 producer:
// block128-major/token-minor, four promoted HALF scales then 128 original codes.
__device__ __forceinline__ unsigned codes4(const unsigned* d4,unsigned token,
                                          unsigned tokens,unsigned group,unsigned k) {
    if(token>=tokens) return 0u; // Complete 8-column tile, bounded tail has no reads/writes.
    const unsigned* b=d4+(group/4u*tokens+token)*36u;
    return b[4u+(group%4u)*8u+k/4u];
}
extern "C" __global__ void leleka_iq3_native_integer_dot(
    const unsigned char* weights,const unsigned* d4,int* dots,unsigned tokens) {
    // Fixed launch: (40,ceil(T/8),80), block(32,1,1). One actual k32 per warp.
    if(tokens==0u||tokens>64u||blockDim.x!=32u||blockDim.y!=1u||blockDim.z!=1u
       ||blockIdx.x>=40u||blockIdx.y>=(tokens+7u)/8u||blockIdx.z>=80u) return;
    unsigned lane=threadIdx.x,r=blockIdx.x*16u+lane/4u,k=(lane%4u)*4u;
    unsigned token=blockIdx.y*8u+lane/4u,g=blockIdx.z;
    unsigned a0=signed_grid4(weights,r,g,k);
    unsigned a1=signed_grid4(weights,r+8u,g,k);
    unsigned a2=signed_grid4(weights,r,g,k+16u);
    unsigned a3=signed_grid4(weights,r+8u,g,k+16u);
    unsigned b0=codes4(d4,token,tokens,g,k),b1=codes4(d4,token,tokens,g,k+16u);
    int c0,c1,c2,c3;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(c0),"=r"(c1),"=r"(c2),"=r"(c3)
                 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(0));
    unsigned t0=blockIdx.y*8u+(lane%4u)*2u;
    if(t0<tokens) {dots[(t0*640u+r)*80u+g]=c0; dots[(t0*640u+r+8u)*80u+g]=c2;}
    if(t0+1u<tokens) {dots[((t0+1u)*640u+r)*80u+g]=c1; dots[((t0+1u)*640u+r+8u)*80u+g]=c3;}
}
__device__ __forceinline__ float native_half(const unsigned char* p) {
    unsigned short h=static_cast<unsigned short>(unsigned(p[0])|(unsigned(p[1])<<8));
    float f; asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"(h)); return f;
}
extern "C" __global__ void leleka_iq3_native_order_reduce(
    const unsigned char* weights,const unsigned* d4,const int* dots,float* out,unsigned tokens) {
    // Exactly original per-output warp lane g%32, ascending g+=32, XOR16/8/4/2/1.
    if(tokens==0u||tokens>64u||blockDim.x!=32u||blockDim.y!=4u||blockDim.z!=1u
       ||blockIdx.x>=160u||blockIdx.y>=tokens||blockIdx.z!=0u) return;
    unsigned row=blockIdx.x*4u+threadIdx.y,t=blockIdx.y,lane=threadIdx.x;
    float sum=0.0f;
    for(unsigned g=lane;g<80u;g+=32u) {
        const unsigned char* b=weights+(row*10u+g/8u)*98u;
        unsigned ls=read_u32(b+66u+(g%8u)*4u)>>28;
        int c=dots[(t*640u+row)*80u+g];
        // C/C++ signed division truncates toward zero, exactly both native PTX divisions.
        // |C|<=32*62*128=253952, |ls*C+C/2|<=3936256, no s32 overflow.
        int n=(int(ls)*c+c/2)/2;
        float dw=native_half(b),da=__uint_as_float(d4[(g/4u*tokens+t)*36u+g%4u]);
        float scale; asm("mul.ftz.f32 %0,%1,%2;" : "=f"(scale) : "f"(dw),"f"(da));
        float nf; asm("cvt.rn.f32.s32 %0,%1;" : "=f"(nf) : "r"(n));
        asm("fma.rn.ftz.f32 %0,%1,%2,%0;" : "+f"(sum) : "f"(scale),"f"(nf));
    }
#pragma unroll
    for(int shift=16;shift>0;shift/=2) {
        float other=__shfl_xor_sync(0xffffffffu,sum,shift,32);
        asm("add.ftz.f32 %0,%1,%2;" : "=f"(sum) : "f"(sum),"f"(other));
    }
    if(lane==0u) out[t*640u+row]=sum;
}
