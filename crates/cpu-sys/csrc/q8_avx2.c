/* q8_avx2.c - AVX2 + FMA + F16C Q8_0 kernels: activation quantizer and Q8_0 x Q8_0 dot.
 * Built with /arch:AVX2 (MSVC) or -mavx2 -mfma -mf16c (GNU) by build.rs.
 *
 * Same algorithms as ggml's x86 quantizer and vec_dot for Q8_0 (MIT, llama.cpp commit
 * 3cf03257f219afbe7334045ff7c6a06ac68c627d): max-abs scan, round-to-nearest-even, saturating
 * packs and a lane fix-up permute; abs/sign multiply with maddubs. Written for Leleka. The scalar
 * file is the oracle; quantized values and scales are bit-identical to it, per-block integer sums
 * are exact, and float sums differ only by accumulation order. Activations in [-127, 127]. */
#include "leleka_cpu.h"
#include "leleka_mx.h"
#include <immintrin.h>

static inline uint16_t cvt_f32_f16(float f) {
    /* _cvtss_sh is not available in MSVC; the packed form is. */
    return (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), 0);
}

uint16_t leleka_f32_to_f16_f16c(float f) { return cvt_f32_f16(f); }

static inline float block_scale(const uint8_t *x, const uint8_t *y) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)leleka_load_u16(x)))) *
           _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)leleka_load_u16(y))));
}

static inline __m256i block_p32(const uint8_t *x, const uint8_t *y, __m256i ones) {
    __m256i a = _mm256_loadu_si256((const __m256i *)(x + 2));
    __m256i b = _mm256_loadu_si256((const __m256i *)(y + 2));
    __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a));
    return _mm256_madd_epi16(p16, ones);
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

float leleka_dot_q8_0_q8_0_avx2(const uint8_t *x, const uint8_t *y, size_t nb) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    size_t ib = 0;
    for (; ib + 2 <= nb; ib += 2) {
        const uint8_t *x0 = x + ib * LELEKA_Q8_0_BLOCK_BYTES, *y0 = y + ib * LELEKA_Q8_0_BLOCK_BYTES;
        const uint8_t *x1 = x0 + LELEKA_Q8_0_BLOCK_BYTES, *y1 = y0 + LELEKA_Q8_0_BLOCK_BYTES;
        __m256i p0 = block_p32(x0, y0, ones);
        __m256i p1 = block_p32(x1, y1, ones);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(block_scale(x0, y0)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(block_scale(x1, y1)), acc1);
    }
    for (; ib < nb; ib++) {
        const uint8_t *xb = x + ib * LELEKA_Q8_0_BLOCK_BYTES, *yb = y + ib * LELEKA_Q8_0_BLOCK_BYTES;
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(block_p32(xb, yb, ones)), _mm256_set1_ps(block_scale(xb, yb)), acc0);
    }
    return hsum_ps(_mm256_add_ps(acc0, acc1));
}

void leleka_q8_0_q8_0_isums_avx2(const uint8_t *x, const uint8_t *y, size_t nb, int32_t *out) {
    const __m256i ones = _mm256_set1_epi16(1);
    for (size_t ib = 0; ib < nb; ib++) {
        out[ib] = hsum_epi32(block_p32(x + ib * LELEKA_Q8_0_BLOCK_BYTES, y + ib * LELEKA_Q8_0_BLOCK_BYTES, ones));
    }
}

void leleka_quantize_q8_0_avx2(const float *x, uint8_t *y, size_t nb) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i lane_fix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i floor127 = _mm256_set1_epi8(-127);
    for (size_t ib = 0; ib < nb; ib++) {
        const float *xb = x + ib * 32;
        uint8_t *yb = y + ib * LELEKA_Q8_0_BLOCK_BYTES;
        __m256 v0 = _mm256_loadu_ps(xb), v1 = _mm256_loadu_ps(xb + 8), v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
        __m256 amax_v = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1)),
                                      _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3)));
        __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(amax_v, 1), _mm256_castps256_ps128(amax_v));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4);
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = cvt_f32_f16(d);
        memcpy(yb, &dh, sizeof dh);
        const __m256 mul = _mm256_set1_ps(id);
#define LELEKA_ROUND_MODE (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)
        __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, mul), LELEKA_ROUND_MODE));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, mul), LELEKA_ROUND_MODE));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, mul), LELEKA_ROUND_MODE));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, mul), LELEKA_ROUND_MODE));
        __m256i p01 = _mm256_packs_epi32(i0, i1);
        __m256i p23 = _mm256_packs_epi32(i2, i3);
        __m256i q = _mm256_packs_epi16(p01, p23);
        q = _mm256_permutevar8x32_epi32(q, lane_fix);
        q = _mm256_max_epi8(q, floor127);
        _mm256_storeu_si256((__m256i *)(yb + 2), q);
    }
}
