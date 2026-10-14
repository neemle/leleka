/* q8_avxvnni.c - AVX2 + FMA + F16C + AVX-VNNI Q8_0 x Q8_0 dot. Built with /arch:AVX2 (MSVC) or
 * -mavx2 -mfma -mf16c -mavxvnni (GNU) by build.rs. Same algorithm as q8_avx2.c with the maddubs+madd
 * pair replaced by one vpdpbusd (_mm256_dpbusd_avx_epi32). Written for Leleka. Activations must be
 * in [-127, 127]. */
#include "leleka_cpu.h"
#include "leleka_mx.h"
#include <immintrin.h>

static inline float block_scale(const uint8_t *x, const uint8_t *y) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)leleka_load_u16(x)))) *
           _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)leleka_load_u16(y))));
}

static inline __m256i block_p32(const uint8_t *x, const uint8_t *y) {
    __m256i a = _mm256_loadu_si256((const __m256i *)(x + 2));
    __m256i b = _mm256_loadu_si256((const __m256i *)(y + 2));
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a));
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

float leleka_dot_q8_0_q8_0_avxvnni(const uint8_t *x, const uint8_t *y, size_t nb) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    size_t ib = 0;
    for (; ib + 2 <= nb; ib += 2) {
        const uint8_t *x0 = x + ib * LELEKA_Q8_0_BLOCK_BYTES, *y0 = y + ib * LELEKA_Q8_0_BLOCK_BYTES;
        const uint8_t *x1 = x0 + LELEKA_Q8_0_BLOCK_BYTES, *y1 = y0 + LELEKA_Q8_0_BLOCK_BYTES;
        __m256i p0 = block_p32(x0, y0);
        __m256i p1 = block_p32(x1, y1);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(block_scale(x0, y0)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(block_scale(x1, y1)), acc1);
    }
    for (; ib < nb; ib++) {
        const uint8_t *xb = x + ib * LELEKA_Q8_0_BLOCK_BYTES, *yb = y + ib * LELEKA_Q8_0_BLOCK_BYTES;
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(block_p32(xb, yb)), _mm256_set1_ps(block_scale(xb, yb)), acc0);
    }
    return hsum_ps(_mm256_add_ps(acc0, acc1));
}

void leleka_q8_0_q8_0_isums_avxvnni(const uint8_t *x, const uint8_t *y, size_t nb, int32_t *out) {
    for (size_t ib = 0; ib < nb; ib++) {
        out[ib] = hsum_epi32(block_p32(x + ib * LELEKA_Q8_0_BLOCK_BYTES, y + ib * LELEKA_Q8_0_BLOCK_BYTES));
    }
}
