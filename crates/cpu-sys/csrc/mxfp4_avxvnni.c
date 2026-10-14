/* mxfp4_avxvnni.c - AVX2 + FMA + F16C + AVX-VNNI (VEX, 256-bit) MXFP4 x Q8_0. Built with
 * /arch:AVX2 (MSVC) or -mavx2 -mfma -mf16c -mavxvnni (GNU) by build.rs.
 *
 * Same algorithm as mxfp4_avx2.c; the multiply-add pair maddubs + madd is replaced by one
 * vpdpbusd (_mm256_dpbusd_avx_epi32), which MSVC and GCC 11+ both expose under this name. The
 * per-block integer sums are exact and equal to the other levels. Written for Leleka.
 * Activations must be in [-127, 127]. */
#include "leleka_cpu.h"
#include "leleka_mx.h"
#include <immintrin.h>

static inline __m256i block_p32(const uint8_t *x, const uint8_t *y, __m256i table, __m128i low_mask) {
    __m128i bits = _mm_loadu_si128((const __m128i *)(x + 1));
    __m128i lo = _mm_and_si128(bits, low_mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(bits, 4), low_mask);
    __m256i q4 = _mm256_shuffle_epi8(table, _mm256_set_m128i(hi, lo));
    __m256i q8 = _mm256_loadu_si256((const __m256i *)(y + 2));
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(q4, q4), _mm256_sign_epi8(q8, q4));
}

static inline float block_scale(const uint8_t *x, const uint8_t *y) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)leleka_load_u16(y)))) * leleka_e8m0_half(x[0]);
}

static inline float hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehl_ps(lo, lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_shuffle_ps(lo, lo, 1);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

static inline int32_t hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_hadd_epi32(lo, lo);
    lo = _mm_hadd_epi32(lo, lo);
    return _mm_cvtsi128_si32(lo);
}

float leleka_dot_mxfp4_q8_0_avxvnni(const uint8_t *x, const uint8_t *y, size_t nb) {
    const __m128i table128 = _mm_loadu_si128((const __m128i *)LELEKA_KVALUES_MXFP4);
    const __m256i table = _mm256_set_m128i(table128, table128);
    const __m128i low_mask = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    size_t ib = 0;
    for (; ib + 2 <= nb; ib += 2) {
        const uint8_t *x0 = x + ib * LELEKA_MXFP4_BLOCK_BYTES, *y0 = y + ib * LELEKA_Q8_0_BLOCK_BYTES;
        const uint8_t *x1 = x0 + LELEKA_MXFP4_BLOCK_BYTES, *y1 = y0 + LELEKA_Q8_0_BLOCK_BYTES;
        __m256i p0 = block_p32(x0, y0, table, low_mask);
        __m256i p1 = block_p32(x1, y1, table, low_mask);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(block_scale(x0, y0)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(block_scale(x1, y1)), acc1);
    }
    for (; ib < nb; ib++) {
        const uint8_t *xb = x + ib * LELEKA_MXFP4_BLOCK_BYTES, *yb = y + ib * LELEKA_Q8_0_BLOCK_BYTES;
        __m256i p = block_p32(xb, yb, table, low_mask);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(block_scale(xb, yb)), acc0);
    }
    return hsum_ps(_mm256_add_ps(acc0, acc1));
}

void leleka_mxfp4_q8_0_isums_avxvnni(const uint8_t *x, const uint8_t *y, size_t nb, int32_t *out) {
    const __m128i table128 = _mm_loadu_si128((const __m128i *)LELEKA_KVALUES_MXFP4);
    const __m256i table = _mm256_set_m128i(table128, table128);
    const __m128i low_mask = _mm_set1_epi8(0x0F);
    for (size_t ib = 0; ib < nb; ib++) {
        out[ib] = hsum_epi32(block_p32(x + ib * LELEKA_MXFP4_BLOCK_BYTES, y + ib * LELEKA_Q8_0_BLOCK_BYTES, table, low_mask));
    }
}

/* Leleka activation layout ("q8r"): f32 scales converted once, int8 quants contiguous. Four blocks and
 * four accumulators per iteration. The integer block sums are exact, so the result equals the AVX2
 * q8r4 kernel bit for bit (same accumulation structure). */
static inline __m256i block_p32_r(const uint8_t *x, const int8_t *yq, __m256i table, __m128i low_mask) {
    __m128i bits = _mm_loadu_si128((const __m128i *)(x + 1));
    __m128i lo = _mm_and_si128(bits, low_mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(bits, 4), low_mask);
    __m256i q4 = _mm256_shuffle_epi8(table, _mm256_set_m128i(hi, lo));
    __m256i q8 = _mm256_loadu_si256((const __m256i *)yq);
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(q4, q4), _mm256_sign_epi8(q8, q4));
}

float leleka_dot_mxfp4_q8r4_avxvnni(const uint8_t *x, const float *ys, const int8_t *yq, size_t nb) {
    const __m128i table128 = _mm_loadu_si128((const __m128i *)LELEKA_KVALUES_MXFP4);
    const __m256i table = _mm256_set_m128i(table128, table128);
    const __m128i low_mask = _mm_set1_epi8(0x0F);
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    size_t ib = 0;
    for (; ib + 4 <= nb; ib += 4) {
        const uint8_t *xb = x + ib * LELEKA_MXFP4_BLOCK_BYTES;
        const int8_t *q = yq + ib * 32;
        __m256i p0 = block_p32_r(xb, q, table, low_mask);
        __m256i p1 = block_p32_r(xb + 17, q + 32, table, low_mask);
        __m256i p2 = block_p32_r(xb + 34, q + 64, table, low_mask);
        __m256i p3 = block_p32_r(xb + 51, q + 96, table, low_mask);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(ys[ib] * leleka_e8m0_half(xb[0])), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(ys[ib + 1] * leleka_e8m0_half(xb[17])), a1);
        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(ys[ib + 2] * leleka_e8m0_half(xb[34])), a2);
        a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(ys[ib + 3] * leleka_e8m0_half(xb[51])), a3);
    }
    for (; ib < nb; ib++) {
        const uint8_t *xb = x + ib * LELEKA_MXFP4_BLOCK_BYTES;
        __m256i p = block_p32_r(xb, yq + ib * 32, table, low_mask);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(ys[ib] * leleka_e8m0_half(xb[0])), a0);
    }
    return hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}
