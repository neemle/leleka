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

// Fixed T1/ne1 scaled-S2 MTP candidates, not an independent oracle.
// Source quantize_act.cu SHA256 29ef08b4cfe129dcc7e610d024a6546584d9e7216cc16b0779e15ab573bbf25d
// Source s2_expert_grouped.cu SHA256 7901a08dce54c98ed485d89a521d8a427beca9bfae9d7612cf16c161989c2917
// Source f16_bits.hpp SHA256 0f74e6dd832da427b681c9971265a0af1a91198694fdef3654d860b98863fc8c
// Source dp4a.hpp SHA256 05404993da1f077653a1dbf2dc54278b03821dfc3fe31ae1b963d30e94e95cf9
// Source mtp.cpp SHA256 71d8a93f6edc18916a5df9954cba372833f3cfd4efd952e2aedaed089a8d3fb4
// Regenerate offline only: NVCC12.8.93 -ptx -std=c++17 -O3 -arch=sm_120 --fmad=true.
// NO --use_fast_math / --ftz=true. Five legacy ABIs are pointer-only; the two
// full-bank ABIs have one fixed bounded expert scalar. Dynamic shared 0.
// Grid/block: quant1/128, GU1/256, SwiGLU3/256, quant1/128, down1/256.
// Full-bank GU/Down grid40/block256; fixed expert0..511, original bank bytes.
// Code8, half2, float/Q8base4 alignment; disjoint outputs, exact extents in AD169v9.
// Quant failure: canonical qNaN scale plus zero Q8 block; dot/postop failure: qNaN.
// FP16 Q8 headers are unused by dots; finite FP32 scale with Inf header is valid.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

namespace {
__device__ __forceinline__ bool finite_word(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}
__device__ __forceinline__ float failure() { return __uint_as_float(0x7fc00000u); }
__device__ __forceinline__ uint16_t f16_from_f32(float f) {
    uint32_t x;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&x, &f, 4);
#else
    std::memcpy(&x, &f, 4);
#endif
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    int exp = (int) rawexp - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    // TWO different things reach here and they must not be conflated: an f32 inf/NaN (raw exponent 255) stays
    // an inf/NaN, and a FINITE value too large for fp16 (1e30) SATURATES TO INF.  The version of this function
    // in quantize_act.cu and shared_expert.cu tests `if (exp >= 31) return sign | 0x7C00 | (man ? 0x200 : 0)`
    // and therefore returns a NaN for every overflowing finite value - which their own fixtures cannot see,
    // because all of their values are O(1).  Round 198's numpy oracle caught it here on the first run (1e30,
    // 65536, 1e45: numpy says inf, the conflated test said NaN).
    if (rawexp == 0xFFu) return (uint16_t) (sign | 0x7C00u | (man ? 0x200u : 0u));   // inf, or a quiet/NaN
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);                             // finite overflow -> inf
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;                                // underflows to a signed zero
        man |= 0x800000u;                                                     // restore the implicit 1
        const uint32_t sh = (uint32_t) (14 - exp);
        uint32_t h = (man >> sh) & 0x3FFu;
        const uint32_t rem = man & ((1u << sh) - 1u);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    uint16_t h = (uint16_t) (sign | ((uint32_t) exp << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;                   // the carry may bump the exponent
    return h;
}

__device__ __forceinline__ void expand_codes(uint2 cb, int m[8]) {
    const unsigned M = 0x03030303u;
    m[0] = (int) (cb.x & M);
    m[1] = (int) ((cb.x >> 2) & M);
    m[2] = (int) ((cb.x >> 4) & M);
    m[3] = (int) ((cb.x >> 6) & M);
    m[4] = (int) (cb.y & M);
    m[5] = (int) ((cb.y >> 2) & M);
    m[6] = (int) ((cb.y >> 4) & M);
    m[7] = (int) ((cb.y >> 6) & M);
}

// The 32 int8 of the `block_q8_0` at `xb` regrouped into `X[0..7]` (see above), and their sum `hx`.
//
// **NINE ALIGNED WORD LOADS INSTEAD OF 32 BYTE LOADS.**  The caller guarantees a 4-byte aligned activation row, so
// chunk `c`'s int8 start at `34c + 2`, i.e. 0 bytes (odd `c`) or 2 bytes (even `c`) into an aligned word; the
// words are read aligned and funnel-shifted into place.  The ninth word is read only in the 2-byte case, and then
// it lies inside block `c + 1` of the same row: both row lengths (80 and 20 chunks) are even, so an even chunk is
// never a row's last.
__device__ __forceinline__ int load_x_chunk(const uint8_t* __restrict__ xb, int X[8]) {
    const uint8_t* q = xb + 2;
    const int off = (int) ((uintptr_t) q & 3);
    const unsigned* p = (const unsigned*) (q - off);
    const unsigned sh = (unsigned) off * 8;
    unsigned v[9];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __ldg(p + j);
    v[8] = off != 0 ? __ldg(p + 8) : 0u;
    unsigned n[8];
    int hx = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        // natural word j: x[4j .. 4j+3]; a 64-bit shift (sh is 0, 8, 16 or 24) rather than __funnelshift_r, so the same
        // source needs no CUDA-only intrinsic.
        n[j] = (unsigned) ((((unsigned long long) v[j + 1] << 32) | v[j]) >> sh);
        hx = __dp4a(0x01010101, (int) n[j], hx);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const unsigned t0 = __byte_perm(n[4 * h], n[4 * h + 1], 0x5140);      // a0 b0 a1 b1
        const unsigned t1 = __byte_perm(n[4 * h], n[4 * h + 1], 0x7362);      // a2 b2 a3 b3
        const unsigned t2 = __byte_perm(n[4 * h + 2], n[4 * h + 3], 0x5140);  // c0 d0 c1 d1
        const unsigned t3 = __byte_perm(n[4 * h + 2], n[4 * h + 3], 0x7362);  // c2 d2 c3 d3
        X[4 * h + 0] = (int) __byte_perm(t0, t2, 0x5410);                    // a0 b0 c0 d0
        X[4 * h + 1] = (int) __byte_perm(t0, t2, 0x7632);                    // a1 b1 c1 d1
        X[4 * h + 2] = (int) __byte_perm(t1, t3, 0x5410);                    // a2 b2 c2 d2
        X[4 * h + 3] = (int) __byte_perm(t1, t3, 0x7632);                    // a3 b3 c3 d3
    }
    return hx;
}

// `s` for one chunk: the eight expanded code words against the eight regrouped activation words.
__device__ __forceinline__ int chunk_s(const int m[8], const int X[8]) {
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s = __dp4a(m[j], X[j], s);
    return s;
}
template<int NC>
__device__ __forceinline__ void quantize(const float* __restrict__ input,
                                       uint8_t* __restrict__ blocks,
                                       float* __restrict__ scales) {
    const int b = threadIdx.x;
    if (b >= NC) return;
    const float* xb = input + b * 32;
    uint8_t* out = blocks + b * 34;
    bool valid = true;
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) {
        valid &= finite_word(xb[i]);
        amax = fmaxf(amax, fabsf(xb[i]));
    }
    const float s = amax > 0.f ? amax / 127.f : 0.f;
    const float inv = s > 0.f ? 1.f / s : 0.f;
    valid &= finite_word(s) && finite_word(inv);
    uint8_t codes[32];
    for (int i = 0; i < 32; ++i) {
        const float t = xb[i] * inv;
        const float r = t + (t >= 0.f ? 0.5f : -0.5f);
        const bool cast_ok = finite_word(t) && finite_word(r)
                         && r >= -2147483648.f && r < 2147483648.f;
        valid &= cast_ok;
        int v = cast_ok ? (int)r : 0;
        v = v < -127 ? -127 : (v > 127 ? 127 : v);
        codes[i] = (uint8_t)(int8_t)v;
    }
    const uint16_t h = valid ? f16_from_f32(s) : 0;
    out[0] = (uint8_t)(h & 0xff);
    out[1] = (uint8_t)(h >> 8);
    for (int i = 0; i < 32; ++i) out[2+i] = valid ? codes[i] : 0;
    scales[b] = valid ? s : failure();
}

// Source shfl_DOWN order. Check only the reduction subtrees reaching lane0;
// high lanes self-shuffle after their values were consumed and are not outputs.
__device__ __forceinline__ float warp_sum(float x, bool& valid) {
    for (int d = 16; d > 0; d >>= 1) {
        x += __shfl_down_sync(0xffffffffu, x, d);
        valid &= (threadIdx.x & 31) >= d || finite_word(x);
    }
    return x;
}

// Preserve GMAX8 source word-major shared stride even though T1 group has ne1.
template<int NC, int PAIRS, int ROW_BYTES, int SCALE_COUNT, bool GU, int OUTPUT_PAIRS = PAIRS>
__device__ __forceinline__ void grouped(const uint8_t* __restrict__ codes,
                                       const uint16_t* __restrict__ halfscales,
                                       const uint8_t* __restrict__ q,
                                       const float* __restrict__ xscales,
                                       float* __restrict__ out) {
    __shared__ int words[8 * 8 * NC];
    __shared__ int2 dh[8 * NC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int c = t; c < NC; c += 256) {
        int X[8];
        const int hx = load_x_chunk(q + c * 34, X);
#pragma unroll
        for (int j = 0; j < 8; ++j) words[j * (8 * NC) + c] = X[j];
        dh[c] = make_int2(__float_as_int(xscales[c]), hx);
    }
    __syncthreads();
    for (int pp = warp; pp < PAIRS; pp += 8) {
        const int r = 2 * pp;
        float acc0 = 0.f, acc1 = 0.f;
        bool valid0 = true, valid1 = true;
#pragma unroll
        for (int step = 0; step < (NC+31)/32; ++step) {
            const int c = lane + 32 * step;
            if (c >= NC) break;
            int m0[8], m1[8], X[8];
            expand_codes(*(const uint2*)(codes + r * ROW_BYTES + c*8), m0);
            expand_codes(*(const uint2*)(codes + (r+1) * ROW_BYTES + c*8), m1);
            const uint16_t h0 = halfscales[r*SCALE_COUNT+(c>>1)];
            const uint16_t h1 = halfscales[(r+1)*SCALE_COUNT+(c>>1)];
            const float dw0 = __half2float(__ushort_as_half(h0));
            const float dw1 = __half2float(__ushort_as_half(h1));
#pragma unroll
            for (int j = 0; j < 8; ++j) X[j] = words[j*(8*NC)+c];
            const float dx = __int_as_float(dh[c].x);
            const float p0 = dw0*dx, p1 = dw1*dx;
            valid0 &= finite_word(dw0) && finite_word(dx) && finite_word(p0);
            valid1 &= finite_word(dw1) && finite_word(dx) && finite_word(p1);
            // Explicit source contracted second multiply-add; do not observe a
            // separately rounded contribution and thereby split its FFMA.
            acc0 = fmaf(p0, (float)(chunk_s(m0,X)-dh[c].y), acc0);
            acc1 = fmaf(p1, (float)(chunk_s(m1,X)-dh[c].y), acc1);
            valid0 &= finite_word(acc0);
            valid1 &= finite_word(acc1);
        }
        const float sum0 = warp_sum(acc0, valid0);
        const float sum1 = warp_sum(acc1, valid1);
        const bool bad0 = __any_sync(0xffffffffu, !valid0);
        const bool bad1 = __any_sync(0xffffffffu, !valid1);
        if (lane == 0) {
            out[GU ? pp : r] = bad0 ? failure() : sum0;
            out[GU ? OUTPUT_PAIRS+pp : r+1] = bad1 ? failure() : sum1;
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(128)
void leleka_mtp_quantize_scaled_2560(const float* input, uint8_t* q, float* scales) {
    quantize<80>(input,q,scales);
}
extern "C" __global__ __launch_bounds__(256)
void leleka_mtp_s2_gate_up_tile(const uint8_t* codes, const uint16_t* halfscales,
                              const uint8_t* q, const float* xscales, float* out) {
    grouped<80,16,640,40,true>(codes,halfscales,q,xscales,out);
}
extern "C" __global__ __launch_bounds__(256)
void leleka_mtp_swiglu_640(const float* gateup, float* out) {
    const int i = blockIdx.x*256+threadIdx.x;
    if (i >= 640) return;
    const float g = gateup[i], u = gateup[640+i];
    // Source-defined exp(+Inf) saturation from finite negative g is valid.
    const float y = (g / (1.f + __expf(-g))) * u;
    out[i] = finite_word(g) && finite_word(u) && finite_word(y) ? y : failure();
}
extern "C" __global__ __launch_bounds__(128)
void leleka_mtp_quantize_scaled_640(const float* input, uint8_t* q, float* scales) {
    quantize<20>(input,q,scales);
}
extern "C" __global__ __launch_bounds__(256)
void leleka_mtp_s2_down_tile(const uint8_t* codes, const uint16_t* halfscales,
                           const uint8_t* q, const float* xscales, float* out) {
    grouped<20,32,160,10,false>(codes,halfscales,q,xscales,out);
}

// Closed full-bank transport. The original per-tile arithmetic is unchanged;
// only bank input bases and disjoint output addresses differ. Exactly40 CTAs.
// Bank:512 original1382400B blobs, no host repacking/activation conversion.
extern "C" __global__ __launch_bounds__(256)
void leleka_mtp_s2_gate_up_full(const uint8_t* bank, uint32_t expert,
                              const uint8_t* q, const float* xscales, float* out) {
    if (expert >= 512 || blockIdx.x >= 40) return;
    const size_t base = (size_t)expert * 1382400u;
    const size_t tile = blockIdx.x;
    grouped<80,16,640,40,true,640>(bank + base + tile * 20480u,
        (const uint16_t*)(bank + base + 1228800u + tile * 2560u),
        q, xscales, out + tile * 16u);
}
extern "C" __global__ __launch_bounds__(256)
void leleka_mtp_s2_down_full(const uint8_t* bank, uint32_t expert,
                           const uint8_t* q, const float* xscales, float* out) {
    if (expert >= 512 || blockIdx.x >= 40) return;
    const size_t base = (size_t)expert * 1382400u;
    const size_t tile = blockIdx.x;
    grouped<20,32,160,10,false>(bank + base + 819200u + tile * 10240u,
        (const uint16_t*)(bank + base + 1331200u + tile * 1280u),
        q, xscales, out + tile * 64u);
}
