// Offline compilation source; not a runtime/toolkit dependency.
// EXPERIMENTAL, LOSSY (LELEKA_PREFILL_GDN_TC, off by default): the prompt GDN recurrence as a chunked scan on the tensor cores.
//
// Port of Strata upstream `src/prefill/gdn_tc.cuh` (strata-upstream/main 504b1433, history 8c2a84694 -> 06f212aef (the 99-KB
// split plan for sm_86 / sm_89 / sm_120) -> ee0511484 -> 51567de1a (two value tiles a head on cards with >= 96 SMs)), restricted
// to the plan the RTX 5090 (sm_120, 99 KB of shared memory a block, 170 SMs) runs: SPLIT shared-memory plan, three f16 passes a
// product (NP = 3), output norm NOT fused (our separate leleka_prefill_gdn_out_norm* kernel runs after the recurrence as before),
// one value tile (leleka_gdn_tc_scan_t1, 48 blocks) or two (leleka_gdn_tc_scan_t2, 96 blocks of 128 threads). The fused norm, the
// one-pass and 124-KB plans, and the NP experiments are not ported.
//
// What it replaces: leleka_prefill_gdn_rec / leleka_prefill_gdn_rec_kh (prefill_stage.cu), the token-serial recurrence of the
// Original. Same interface and layout: state_in -> state_out ([128 rows][48 heads][128 cols] f32), h = the convolved and L2-normalised
// qkv rows ([T][10240]: q | k | v), gate (log decay) and beta ([T][48]), the readout `oc_out` ([T][48][128], already x rsqrt(128))
// and the state witness (bit 0 of *witness raised when the FINAL state holds a non-finite value, as leleka_prefill_gdn_rec_kh).
//
// NOT BITWISE EQUAL to those kernels, by design: the recurrence is re-associated into the chunked WY form of
// gdn_chunk_scan_kernel and every product runs on f16 mma.sync with f16x3 splits (x = hi + lo, hi.hi + hi.lo + lo.hi, lo.lo dropped,
// operands scaled by powers of two so that lo stays normal): within 3 x 2^-22 |a||b| of each exact product, 1e-4 of the sequential
// kernel in the upstream harness. Upstream's end-to-end first-token KL against the sequential path: mean 0.0019, max 0.0125. The gate
// that decides is docs/quality-gate.md (first-token KL / q_tail_gate / logprob envelope), not an identity probe.
//
// Three kernels, a prompt chunk of T tokens runs in super-blocks of nch chunks (32 tokens each) held in a scratch the host provides:
//   leleka_gdn_tc_prep     grid nch * 16 (block b: chunk b / 16, key head b % 16), 256 threads, 43,264 B dynamic shared memory:
//                          A, T = (I + A)^-1 and P of the chunk, the k / q f16 hi / lo images, the token scalars, into the scratch
//   leleka_gdn_tc_scan_t1  grid 48 (a block per value head), 256 threads, 97,808 B
//   leleka_gdn_tc_scan_t2  grid 96 (value head x 2 column tiles), 128 threads, 97,808 B
// The scan launches of one prompt run in order and the second one on reads the state the first wrote (state_in == state_out is
// supported: a block reads and writes only its own columns).
//
// Scratch (bytes, a chunk of the super-block): T images 196,608 + T scales 192 + token scalars 24,576 + k / q images 524,288 + P images
// 196,608 = 942,272 B; 64 chunks (2048 tokens, upstream's GSB) are 60,305,408 B. Every sub-buffer starts on a 16-B boundary (cp.async).
//
// Intended offline compile (the recipe of the other precise assets): pinned NVCC 13.2.86, -std=c++17 -O3 -ptx -arch=sm_120
// --ftz=false --prec-div=true --prec-sqrt=true --fmad=true.
#include <cuda_fp16.h>
#include <stdint.h>

namespace {
constexpr int S = 128, HK = 16, HV = 48, C = 10240;   // head size, key heads, value heads, qkv row width
constexpr int VPK = HV / HK;                          // value heads a key head
constexpr int GCH = 32;                               // tokens a chunk (the prep's solve is a lane per token)
constexpr int GTP = GCH + 1;                          // padded T / P rows of the prep
static_assert(GCH == 32, "a lane per token of the chunk");
static_assert(C == 2 * HK * S + HV * S, "qkv row: q | k | v");

__device__ __forceinline__ void gdn_cp4(float* smem, const float* gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
}
__device__ __forceinline__ void gdn_cp16(float* smem, const float* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
}
__device__ __forceinline__ void gdn_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void gdn_cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::); }

constexpr int GTC_KP = S + 8;     // f16 k / q rows: a 272-B stride puts the 8 rows of a ldmatrix 8x8 on 8 distinct 16-B lanes
constexpr int GTC_VP = S + 4;     // f32 v rows: lane (gid, tig) reads word 264 tig + gid, 32 distinct banks
constexpr int GTC_PP = GCH + 8;   // f16 T / P rows: an 80-B stride, 8 rows on distinct 16-B lanes
constexpr int GTC_CW = S / 16;    // consumer warps a block: 16 value columns each
// The SPLIT shared-memory plan (the 99-KB cards): only k / q hi / lo and the token scalars stay double-buffered; v, T and P (one
// buffer) are staged for the next chunk after this chunk's last read of them, so that load overlaps the state update.
constexpr size_t kTcScanSmemSplit = 2 * (4 * GCH * GTC_KP * 2 + GCH * 16) + GCH * GTC_VP * 4 + 4 * GCH * GTC_PP * 2 + 16;
static_assert(kTcScanSmemSplit == 97808, "the split shared-memory plan");
constexpr size_t kTcPrepSmem = (size_t) 4 * GCH * GTC_KP * 2 + 2 * GCH * GTP * 4;   // the images, then k_t.k_i and q_t.k_i
static_assert(kTcPrepSmem == 43264, "the prep shared-memory plan");
static_assert(VPK * GCH * GTP * 4 <= 4 * GCH * GTC_KP * 2, "gdn_tc_prep: A fits where the images were");

// the warp's largest of non-negative floats: their bits order as unsigned integers, so one redux.sync. Under the full mask (the
// first call of the scan follows a lane-divergent branch, so __activemask() would not do).
__device__ __forceinline__ float gtc_warp_max(float v) {
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
}
__device__ __forceinline__ float gtc_pow2(int e) { return __int_as_float((e + 127) << 23); }   // 2^e, |e| < 127
// the power of two that puts m = max |x| >= 0 in [2^14, 2^15): f16 hi never overflows (65504) and the low part of every entry within
// 2^-17 of the max stays normal; clamped so that the compensating powers stay far from f32's range
__device__ __forceinline__ int gtc_scale_exp(float m) {
    if (m == 0.0f) return 0;
    const int e = 14 - ((__float_as_int(m) >> 23) - 127);
    return e < -40 ? -40 : (e > 40 ? 40 : e);
}

// ---- the tensor-core wrappers (PTX ISA "Matrix Fragments": lane = 4 gid + tig)
//   m16n8k16 f16: A a0 = (row gid, cols 2tig, 2tig+1) a1 = (gid+8, ..) a2 = (gid, 2tig+8..) a3 = (gid+8, 2tig+8..);
//                 B b0 = (k 2tig, 2tig+1; n gid) b1 = (k 2tig+8..; n gid); C/D c0 = (gid, 2tig) c1 = (gid, 2tig+1)
//                 c2 = (gid+8, 2tig) c3 = (gid+8, 2tig+1) - so two adjacent C tiles ARE the next product's A fragment
//   ldmatrix m8n8.x4.b16: lanes 8m..8m+7 give the row addresses of matrix m; a lane gets (row gid, cols 2tig, 2tig+1)
//                 of each matrix (the lower column in the low half), or with .trans (rows 2tig, 2tig+1; col gid)
__device__ __forceinline__ void gtc_ldsm_x4(uint32_t (&r)[4], const void* smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(smem)));
}
__device__ __forceinline__ void gtc_ldsm_x4_trans(uint32_t (&r)[4], const void* smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(smem)));
}
__device__ __forceinline__ void gtc_mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// the three passes of a split product, small terms first: lo.hi, hi.lo, hi.hi
__device__ __forceinline__ void gtc_mma3_f16(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0,
                                             uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    gtc_mma_f16(c, al, bh0, bh1);
    gtc_mma_f16(c, ah, bl0, bl1);
    gtc_mma_f16(c, ah, bh0, bh1);
}
// x0, x1 -> packed f16 hi (x0 in the low half) and lo = f16(x - hi): x - hi is exact in f32 (hi carries x's exponent)
__device__ __forceinline__ void gtc_split_f16x2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    union { __half2 h; uint32_t u; } cv;
    cv.h = __floats2half2_rn(x0, x1);
    hi = cv.u;
    const float2 r = __half22float2(cv.h);
    cv.h = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = cv.u;
}
// four consecutive elements of an f16 hi / lo row from a float4 x scale (an 8-byte store each)
__device__ __forceinline__ void gtc_split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    gtc_split_f16x2(v.x * scale, v.y * scale, h0, l0);
    gtc_split_f16x2(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}
// a float4 from shared memory the compiler does not keep: the per-token scalars are read in three phases of a chunk, a component
// each, and kept across them they cost 24 registers a thread
__device__ __forceinline__ float4 gtc_lds128(const float4* p) {
    float4 v;
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
    return v;
}

// ---- the products of a chunk, a warp each
// X^T = S^T K^T and QS^T = S^T Q^T: A = the state fragments x sA (= 2^es) split in f16 hi / lo just in time per k16-step (tiles 2kk and
// 2kk + 1 of S^T are that step's A fragment), B = the f16 hi / lo images of k and q ([GCH][GTC_KP] in shared memory, rows = tokens) by
// ldmatrix: matrices (n-tile 2hf + (lane >> 4), k-half (lane >> 3) & 1), a lane's row is token 8 n-tile + (lane & 7). The accumulators
// come out as 2^(8 + es) times the products. 2 x 96 mma.
__device__ __forceinline__ void gtc_prod_state(const float (&s)[16][4], float sA, const uint16_t* kh, const uint16_t* kl,
                                               const uint16_t* qh, const uint16_t* ql, float (&xt)[4][4], float (&qs)[4][4]) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        uint32_t ah[4], al[4];
        gtc_split_f16x2(s[2 * kk][0] * sA, s[2 * kk][1] * sA, ah[0], al[0]);
        gtc_split_f16x2(s[2 * kk][2] * sA, s[2 * kk][3] * sA, ah[1], al[1]);
        gtc_split_f16x2(s[2 * kk + 1][0] * sA, s[2 * kk + 1][1] * sA, ah[2], al[2]);
        gtc_split_f16x2(s[2 * kk + 1][2] * sA, s[2 * kk + 1][3] * sA, ah[3], al[3]);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int o = off + 16 * hf * GTC_KP + 16 * kk;
            uint32_t bh[4], bl[4];
            gtc_ldsm_x4(bh, kh + o);
            gtc_ldsm_x4(bl, kl + o);
            gtc_mma3_f16(xt[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mma3_f16(xt[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            gtc_ldsm_x4(bh, qh + o);
            gtc_ldsm_x4(bl, ql + o);
            gtc_mma3_f16(qs[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mma3_f16(qs[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}
// o^T += (sD D^T) (2^8 P^T) on f16x3: A = the D^T tiles x sD (= 2^ed) split per k16-step, B = the f16 hi / lo images of P x 2^8
// ([GCH][GTC_PP], rows = tokens t) by ldmatrix as in gtc_prod_state. The tiles above P's diagonal are left out: tokens t < 16 (n-tiles
// 0, 1) see no i >= 16 (k-step 1). 18 mma. D^T += (sY Y^T) (2^et T^T) is the same product on the T images (T is zero above its
// diagonal too), the accumulator x 2^(ey + et).
__device__ __forceinline__ void gtc_prod_dt(const float (&dt)[4][4], float sD, const uint16_t* ph, const uint16_t* pl,
                                            float (&ot)[4][4]) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * (lane >> 4) + (lane & 7)) * GTC_PP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t ah[4], al[4];
        gtc_split_f16x2(dt[2 * ks][0] * sD, dt[2 * ks][1] * sD, ah[0], al[0]);
        gtc_split_f16x2(dt[2 * ks][2] * sD, dt[2 * ks][3] * sD, ah[1], al[1]);
        gtc_split_f16x2(dt[2 * ks + 1][0] * sD, dt[2 * ks + 1][1] * sD, ah[2], al[2]);
        gtc_split_f16x2(dt[2 * ks + 1][2] * sD, dt[2 * ks + 1][3] * sD, ah[3], al[3]);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            if (ks == 1 && hf == 0) continue;
            const int o = off + 16 * hf * GTC_PP + 16 * ks;
            uint32_t bh[4], bl[4];
            gtc_ldsm_x4(bh, ph + o);
            gtc_ldsm_x4(bl, pl + o);
            gtc_mma3_f16(ot[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mma3_f16(ot[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}
// S^T += Dd^T (2^8 K) on f16x3: A = the (already scaled) Dd^T tiles split per k16-step, B = the same k images read the other way by
// ldmatrix.trans: matrices (n-tile 2hf + (lane >> 4), k-half (lane >> 3) & 1), a lane's row is token 16 ks + 8 k-half + (lane & 7), its
// 16-B piece state rows 8 n-tile.. 96 mma.
__device__ __forceinline__ void gtc_update_state(float (&s)[16][4], const float (&dd)[4][4], const uint16_t* kh,
                                                 const uint16_t* kl) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_KP + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t ah[4], al[4];
        gtc_split_f16x2(dd[2 * ks][0], dd[2 * ks][1], ah[0], al[0]);
        gtc_split_f16x2(dd[2 * ks][2], dd[2 * ks][3], ah[1], al[1]);
        gtc_split_f16x2(dd[2 * ks + 1][0], dd[2 * ks + 1][1], ah[2], al[2]);
        gtc_split_f16x2(dd[2 * ks + 1][2], dd[2 * ks + 1][3], ah[3], al[3]);
#pragma unroll
        for (int hf = 0; hf < S / 16; ++hf) {
            const int o = off + 16 * ks * GTC_KP + 16 * hf;
            uint32_t bh[4], bl[4];
            gtc_ldsm_x4_trans(bh, kh + o);
            gtc_ldsm_x4_trans(bl, kl + o);
            gtc_mma3_f16(s[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mma3_f16(s[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}

// ---- the scan of one super-block: a block per value head (or per head and column tile), warps of 16 value columns each walking
// every chunk with their state slice in registers, the prep's scratch staged by cp.async. NTL value tiles a head (a launch of HV x NTL
// blocks of GTC_CW / NTL warps): block (vh, tile) owns the state columns [tile S / NTL, (tile + 1) S / NTL). The k / q / T / P images
// are staged by every tile of the head, v only for its columns.
extern __shared__ __align__(16) unsigned char gtc_sm[];   // the scan's dynamic shared memory (97,808 B)

template <int NTL>
__device__ __forceinline__ void gtc_scan_body(const float* state_in, float* state_out, const float* __restrict__ h,
                                              const uint16_t* __restrict__ tig_, const float* __restrict__ teg,
                                              const float4* __restrict__ scg, const uint16_t* __restrict__ kqg,
                                              const uint16_t* __restrict__ pig, float* __restrict__ oc_out, int64_t t0,
                                              int nch, int64_t T, unsigned* witness) {
    static_assert(GTC_CW % NTL == 0, "tiles of whole warps");
    constexpr int NT = (GTC_CW / NTL) * 32;
    uint16_t* kh = reinterpret_cast<uint16_t*>(gtc_sm);                 // [2][GCH][GTC_KP]  f16 of k x 2^8 (hi)
    uint16_t* kl = kh + 2 * GCH * GTC_KP;                               // [2][GCH][GTC_KP]  what hi left out (lo)
    uint16_t* qh = kl + 2 * GCH * GTC_KP;                               // q likewise
    uint16_t* ql = qh + 2 * GCH * GTC_KP;
    float* sv = reinterpret_cast<float*>(ql + 2 * GCH * GTC_KP);        // [GCH][GTC_VP]  v (one buffer)
    uint16_t* th = reinterpret_cast<uint16_t*>(sv + GCH * GTC_VP);      // [GCH][GTC_PP]  T x 2^et hi / lo
    uint16_t* tl = th + GCH * GTC_PP;
    uint16_t* ph = tl + GCH * GTC_PP;                                   // [GCH][GTC_PP]  P x 2^8 hi / lo
    uint16_t* pl = ph + GCH * GTC_PP;
    float4* sc = reinterpret_cast<float4*>(pl + GCH * GTC_PP);          // [2][GCH]  (beta, exp(gamma), exp(gL - gamma), gamma)
    float* ste = reinterpret_cast<float*>(sc + 2 * GCH);                // [2]  2^-et
    const int vh = blockIdx.x / NTL, qhd = vh % HK, cb = (blockIdx.x % NTL) * (S / NTL);   // the tile's first column
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const size_t rs = (size_t) HV * S;
    // chunk ch into buffer b, this thread's 16-B pieces (one cp.async group): the four k / q images (4 x GCH rows of 16 pieces: 8 a
    // thread), v (4 a thread), the two T images (1), the two P images (1), the scalars (threads < GCH), T's scale (thread 0, 4 B)
    // parts: bit 0 = the k / q images, the scalars and T's scale (buffer b); bit 1 = v, T and P (the one buffer)
    auto stage = [&](int ch, int b, int parts) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
#pragma unroll
            for (int m = 0; m < 4 * GCH * S / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * S / 8), t = (pc % (GCH * S / 8)) / (S / 8), r = (pc % (S / 8)) * 8;
                uint16_t* dst = (im == 0 ? kh : im == 1 ? kl : im == 2 ? qh : ql) + (b * GCH + t) * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * S + r));
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + b * GCH + tid), reinterpret_cast<const float*>(scg + ((int64_t) ch * HV + vh) * GCH + tid));
            if (tid == 0) gdn_cp4(ste + b, teg + (int64_t) ch * HV + vh);
        }
        if (parts & 2) {
#pragma unroll
            for (int m = 0; m < GCH * (S / NTL) / 4 / NT; ++m) {
                const int p = tid + NT * m, t = p / (S / NTL / 4), r = (p % (S / NTL / 4)) * 4;
                float* dst = sv + t * GTC_VP + r;
                if (t < n) gdn_cp16(dst, h + (c_t0 + t) * C + 2 * HK * S + vh * S + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                const int64_t src = ((((int64_t) ch * HV + vh) * 2 + im) * GCH + t) * GCH + i;
                const int dst = t * GTC_PP + i;
                gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
            }
        }
        gdn_cp_commit();
    };
    const int c0 = 16 * warp;     // the warp's value columns c0 + gid and c0 + gid + 8 of the tile (v in shared memory)
    const int ca = cb + c0;       // the same in the head (state, output)
    // the state slice as S^T fragments: tile j = rows 8j..8j+7; s[j][0] = S[8j + 2tig][c0 + gid], [1] the row after, [2] column + 8, [3]
    // both (64 scalar loads a lane, 32-B runs, once a launch)
    float s[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float* p = state_in + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
        s[j][0] = p[0]; s[j][1] = p[rs]; s[j][2] = p[8]; s[j][3] = p[rs + 8];
    }
    stage(0, 0, 3);
    const float out_scale = rsqrtf((float) S);
    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1;
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        gdn_cp_wait_all();   // this thread's pieces of chunk ch
        __syncthreads();     // every thread's: chunk ch's buffer complete; every read of the other one done
        if (ch + 1 < nch) stage(ch + 1, b ^ 1, 1);
        const uint16_t* bkh = kh + b * GCH * GTC_KP;
        const uint16_t* bkl = kl + b * GCH * GTC_KP;
        const uint16_t* bqh = qh + b * GCH * GTC_KP;
        const uint16_t* bql = ql + b * GCH * GTC_KP;
        const float4* bsc = sc + b * GCH;
        // (a) X^T = S0^T K^T and QS^T = S0^T Q^T, the state x 2^es (its largest entry in [2^14, 2^15)). The lane's maximum over eight
        // chains (nvcc keeps the order written: one chain was 64 dependent FMNMX before the first mma)
        float m8[8] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) m8[(2 * j + (q >> 1)) & 7] = fmaxf(m8[(2 * j + (q >> 1)) & 7], fabsf(s[j][q]));
        const float m = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        const int es = gtc_scale_exp(gtc_warp_max(m));
        float xt[4][4] = {}, qs[4][4] = {};
        gtc_prod_state(s, gtc_pow2(es), bkh, bkl, bqh, bql, xt, qs);
        // (b) Y^T = beta_i (V^T - e'_i X^T), e'_i = exp(gamma_i) 2^-(8 + es): lane (gid, tig) holds tokens 8nt + 2tig and + 1, columns
        // c0 + gid and + 8
        const float eS = gtc_pow2(-(8 + es));
        float yt[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float4 s0 = gtc_lds128(bsc + 8 * nt + 2 * tig), s1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1);
            const float* v = sv + (8 * nt + 2 * tig) * GTC_VP + c0 + gid;
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            yt[nt][0] = s0.x * fmaf(-e0, xt[nt][0], v[0]);
            yt[nt][1] = s1.x * fmaf(-e1, xt[nt][1], v[GTC_VP]);
            yt[nt][2] = s0.x * fmaf(-e0, xt[nt][2], v[8]);
            yt[nt][3] = s1.x * fmaf(-e1, xt[nt][3], v[GTC_VP + 8]);
        }
        // (c) D^T = Y^T T^T on f16x3: Y^T x 2^ey (its largest entry in [2^14, 2^15)), T's images x 2^et from the prep; the accumulator
        // comes out x 2^(ey + et) (T above its diagonal skipped)
        float my4[4] = {};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(yt[nt][q]));
        const int ey = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3]))));
        float dt[4][4] = {};
        gtc_prod_dt(yt, gtc_pow2(ey), th, tl, dt);
        const float sYT = gtc_pow2(-ey) * ste[b];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) dt[nt][q] *= sYT;
        // (d) o^T = e_t QS^T + D^T P^T: the accumulator starts as 2^(ed + 8) e_t QS^T (QS^T came out x 2^(8 + es)), D^T goes in x 2^ed, P
        // x 2^8; the output is the accumulator x 2^-(ed + 8), then rsqrt(S)
        float md4[4] = {};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(dt[nt][q]));
        const int ed = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3]))));
        const float sD = gtc_pow2(ed), sO = gtc_pow2(ed + 8), sOi = gtc_pow2(-(ed + 8)), eO = gtc_pow2(ed - es);
        float ot[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float e0 = gtc_lds128(bsc + 8 * nt + 2 * tig).y * eO, e1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1).y * eO;
            ot[nt][0] = qs[nt][0] * e0; ot[nt][1] = qs[nt][1] * e1; ot[nt][2] = qs[nt][2] * e0; ot[nt][3] = qs[nt][3] * e1;
        }
        gtc_prod_dt(dt, sD, ph, pl, ot);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 8 * nt + 2 * tig + (q & 1);
                if (t < n) oc_out[(c_t0 + t) * rs + (size_t) vh * S + ca + gid + 8 * (q >> 1)] = (ot[nt][q] * sOi) * out_scale;
            }
        // v, T and P of this chunk are dead: every warp is past (d); the next chunk's land during (e)
        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1, 0, 2);
        // (e) S^T = eL S0^T + Dd^T K, Dd^T = f_i D^T: the accumulator x (eL 2^(ed + 8)) before (one rounding), Dd^T in x 2^ed, K x 2^8,
        // the accumulator x 2^-(ed + 8) after
        const float sPre = gtc_lds128(bsc + GCH - 1).y * sO;   // exp(gL)
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sPre;
        float dd[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float f0 = gtc_lds128(bsc + 8 * nt + 2 * tig).z * sD, f1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1).z * sD;
            dd[nt][0] = dt[nt][0] * f0; dd[nt][1] = dt[nt][1] * f1; dd[nt][2] = dt[nt][2] * f0; dd[nt][3] = dt[nt][3] * f1;
        }
        gtc_update_state(s, dd, bkh, bkl);
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sOi;
    }
    // the final state and its witness (a non-finite state value never becomes finite again, so the final state is enough)
    unsigned bad = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        float* p = state_out + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
        p[0] = s[j][0]; p[rs] = s[j][1]; p[8] = s[j][2]; p[rs + 8] = s[j][3];
#pragma unroll
        for (int q = 0; q < 4; ++q) bad |= (__float_as_uint(s[j][q]) & 0x7f800000u) == 0x7f800000u;
    }
    if (bad) atomicOr(witness, 1u);
}
}  // namespace

// ---- the prep, a block per (chunk, key head): the same A, solve, T and P as the chunk algebra, but the Gram products k_t.k_i and
// q_t.k_i on the tensor cores (f16x3 from the k and q hi / lo images x 2^8, which the block builds first in shared memory straight from
// the float4 registers the rows arrive in, rows past the chunk's end zero), and it writes what the scan stages by cp.async with no
// conversion of its own: the same k / q images, P as f16 hi / lo images x 2^8 and the token scalars (beta, exp(gamma), exp(gL - gamma),
// gamma) as a float4 a token, T as f16 hi / lo images x 2^et, et from the warp's largest |T| (2^-et beside them in te). The Gram
// entries are within 3 x 2^-22 of exact, so T and P differ from the sequential algebra's by that.
// Grid: nch * HK blocks, block b = chunk b / HK of the super-block, key head b % HK (a 1-D grid: KernelModule's contract).
extern "C" __global__ void __launch_bounds__(256) leleka_gdn_tc_prep(
    const float* __restrict__ h, const float* __restrict__ gate, const float* __restrict__ beta, uint16_t* __restrict__ ti,
    float* __restrict__ te, float4* __restrict__ sc, uint16_t* __restrict__ kq, uint16_t* __restrict__ pi, int64_t t0,
    int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    uint16_t* im = reinterpret_cast<uint16_t*>(gsm);   // [4][GCH][GTC_KP]  k hi, k lo, q hi, q lo (x 2^8)
    float* skk = gsm + 4 * GCH * GTC_KP / 2;           // [GCH][GTP]  k_t.k_i
    float* sqk = skk + GCH * GTP;                      // [GCH][GTP]  q_t.k_i
    float* sa = gsm;                                   // [VPK][GCH][GTP]  A, then T below the diagonal (over the images: read by then)
    const int qh = blockIdx.x % HK, ch = blockIdx.x / HK, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);
    // after the Gram: warps j and VPK + j take value head j (lane i: token i), the first A, the solve and T, the second P and the token
    // scalars; their beta and gate (past the end: gate 0, beta 0, no effect on S) are loaded now so that they are in by then
    const int j = warp % VPK, vh = qh + j * HK, i = lane;
    const bool pv = warp < 2 * VPK && i < n;
    const float b = pv ? beta[(tb + i) * HV + vh] : 0.0f;
    float gam = pv ? gate[(tb + i) * HV + vh] : 0.0f;
    {   // k and q as float4, every load issued before the first store; the images to shared and to global
        constexpr int NP = GCH * S / 4 / 256;   // float4 a thread, each of k and q
        float4 kv[NP], qv[NP];
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            kv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + HK * S + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        uint16_t* img = kq + ((size_t) ch * HK + qh) * 4 * GCH * S;
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            const int o = t * GTC_KP + r;
            gtc_split_store4(im + o, im + GCH * GTC_KP + o, kv[m], 256.0f);
            gtc_split_store4(im + 2 * GCH * GTC_KP + o, im + 3 * GCH * GTC_KP + o, qv[m], 256.0f);
            gtc_split_store4(img + t * S + r, img + GCH * S + t * S + r, kv[m], 256.0f);
            gtc_split_store4(img + 2 * GCH * S + t * S + r, img + 3 * GCH * S + t * S + r, qv[m], 256.0f);
        }
    }
    __syncthreads();
    {   // the Gram products: warp w takes product w >> 2 (k_t.k_i, q_t.k_i), rows 16 ((w >> 1) & 1).. (the A tile, by ldmatrix as a
        // row-major [t][r] 16 x 16), columns 16 (w & 1).. (two n-tiles: B = k^T, stored [n][k] = the k rows, by ldmatrix as the scan's
        // gtc_prod_state); the accumulators come out x 2^16
        const int pr = warp >> 2, mt = (warp >> 1) & 1, np = warp & 1;
        const uint16_t* ah_ = im + 2 * pr * GCH * GTC_KP + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * GTC_KP + 8 * (lane >> 4);
        const uint16_t* bh_ = im + (16 * np + 8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
        float c[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            uint32_t ah[4], al[4], bh[4], bl[4];
            gtc_ldsm_x4(ah, ah_ + 16 * kk);
            gtc_ldsm_x4(al, ah_ + GCH * GTC_KP + 16 * kk);
            gtc_ldsm_x4(bh, bh_ + 16 * kk);
            gtc_ldsm_x4(bl, bh_ + GCH * GTC_KP + 16 * kk);
            gtc_mma3_f16(c[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mma3_f16(c[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
        float* g = pr ? sqk : skk;
        const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 16 * mt + gid + 8 * (q >> 1), ii = 16 * np + 8 * jj + 2 * tig + (q & 1);
                g[t * GTP + ii] = ii <= t ? c[jj][q] * gtc_pow2(-16) : 0.0f;
            }
    }
    __syncthreads();
    if (warp >= 2 * VPK) return;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    if (warp >= VPK) {   // P = exp(gamma_t - gamma_i) q_t.k_i (i <= t) x 2^8 as f16 hi / lo; the scalars
        uint16_t* Ph = pi + ((int64_t) ch * HV + vh) * 2 * GCH * GCH;
        uint16_t* Pl = Ph + GCH * GCH;
#pragma unroll
        for (int t = 0; t < GCH; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gam, t);
            const float p = (i <= t ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f) * 256.0f;
            const __half hi = __float2half_rn(p);
            Ph[t * GCH + i] = __half_as_ushort(hi);
            Pl[t * GCH + i] = __half_as_ushort(__float2half_rn(p - __half2float(hi)));
        }
        const float gL = __shfl_sync(0xffffffffu, gam, GCH - 1);
        sc[((int64_t) ch * HV + vh) * GCH + i] = make_float4(b, expf(gam), expf(gL - gam), gam);
        return;
    }
    float* a = sa + j * GCH * GTP;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    // T = (I + A)^-1 by forward substitution, row by row: T[t][i] = -sum_{k < t} A[t][k] T[k][i] over the finished rows (diagonal 1,
    // zeros above it: the terms k < i add an exact 0, so the same bits as summing from k = i). Lane i keeps its column T[.][i] in
    // registers, so a row needs only A's row t (a broadcast load a term) and A is never written: no store and no __syncwarp a row
    float tv[GCH];
    tv[0] = i == 0 ? 1.0f : 0.0f;
#pragma unroll
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], tv[k], v);
        tv[t] = i < t ? v : (i == t ? 1.0f : 0.0f);
    }
    // T's images x 2^et (its largest entry in [2^14, 2^15), as the scan scales its own operands)
    float mt4[4] = {};
#pragma unroll
    for (int t = 0; t < GCH; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float sT = gtc_pow2(et);
    uint16_t* Th = ti + ((int64_t) ch * HV + vh) * 2 * GCH * GCH;
    uint16_t* Tl = Th + GCH * GCH;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float x = tv[t] * sT;
        const __half hi = __float2half_rn(x);
        Th[t * GCH + i] = __half_as_ushort(hi);
        Tl[t * GCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    if (i == 0) te[(int64_t) ch * HV + vh] = gtc_pow2(-et);
}

// ---- the two scan entries. Arguments: state_in, state_out, h, ti, te, sc, kq, pi, oc_out, t0 (first token of the super-block), nch (its
// chunks), T (tokens of the whole prompt chunk), witness.
extern "C" __global__ void __launch_bounds__(GTC_CW * 32, 1) leleka_gdn_tc_scan_t1(
    const float* state_in, float* state_out, const float* h, const uint16_t* ti, const float* te, const float4* sc,
    const uint16_t* kq, const uint16_t* pi, float* oc_out, int64_t t0, int nch, int64_t T, unsigned* witness) {
    gtc_scan_body<1>(state_in, state_out, h, ti, te, sc, kq, pi, oc_out, t0, nch, T, witness);
}
extern "C" __global__ void __launch_bounds__(GTC_CW * 32, 1) leleka_gdn_tc_scan_t2(
    const float* state_in, float* state_out, const float* h, const uint16_t* ti, const float* te, const float4* sc,
    const uint16_t* kq, const uint16_t* pi, float* oc_out, int64_t t0, int nch, int64_t T, unsigned* witness) {
    gtc_scan_body<2>(state_in, state_out, h, ti, te, sc, kq, pi, oc_out, t0, nch, T, witness);
}
