/* dot_avxvnni.c - AVX-VNNI (VEX, 128-bit) kernels. Built with /arch:AVX2 (MSVC) or
 * -mavx2 -mavxvnni (GNU) by build.rs.
 *
 * Adapted from the AVX-VNNI branches of dot_i8i8 and dot_i4i8 in Colibri c/idot.h
 * (commit bf2442915d6e3dd4cdfd2eb9c2a3d2aa44a25850), Apache-2.0, copyright 2026
 * Vincenzo Fornaro. Local changes: own translation unit for run-time dispatch; the
 * VEX-encoded intrinsic _mm_dpbusd_avx_epi32 replaces _mm_dpbusd_epi32, which MSVC does
 * not map to AVX-VNNI; size_t lengths. Four independent accumulators break the
 * dependency chain through vpdpbusd (upstream's reasoning; integer adds are associative
 * so the result is unchanged). x must be in [-127, 127] (see leleka_cpu.h). */
#include "leleka_cpu.h"
#include <immintrin.h>

static inline int32_t hsum128_i32(__m128i v) {
    v = _mm_hadd_epi32(v, v);
    v = _mm_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(v);
}

int32_t leleka_dot_i8i8_avxvnni(const int8_t *w, const int8_t *x, size_t n) {
    size_t i = 0;
    __m128i a0 = _mm_setzero_si128(), a1 = _mm_setzero_si128(), a2 = _mm_setzero_si128(), a3 = _mm_setzero_si128();
    for (; i + 64 <= n; i += 64) {
        __m128i w0 = _mm_loadu_si128((const __m128i *)(w + i)), x0 = _mm_loadu_si128((const __m128i *)(x + i));
        __m128i w1 = _mm_loadu_si128((const __m128i *)(w + i + 16)), x1 = _mm_loadu_si128((const __m128i *)(x + i + 16));
        __m128i w2 = _mm_loadu_si128((const __m128i *)(w + i + 32)), x2 = _mm_loadu_si128((const __m128i *)(x + i + 32));
        __m128i w3 = _mm_loadu_si128((const __m128i *)(w + i + 48)), x3 = _mm_loadu_si128((const __m128i *)(x + i + 48));
        a0 = _mm_dpbusd_avx_epi32(a0, _mm_abs_epi8(w0), _mm_sign_epi8(x0, w0));
        a1 = _mm_dpbusd_avx_epi32(a1, _mm_abs_epi8(w1), _mm_sign_epi8(x1, w1));
        a2 = _mm_dpbusd_avx_epi32(a2, _mm_abs_epi8(w2), _mm_sign_epi8(x2, w2));
        a3 = _mm_dpbusd_avx_epi32(a3, _mm_abs_epi8(w3), _mm_sign_epi8(x3, w3));
    }
    __m128i acc = _mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(a2, a3));
    for (; i + 16 <= n; i += 16) {
        __m128i wv = _mm_loadu_si128((const __m128i *)(w + i));
        __m128i xv = _mm_loadu_si128((const __m128i *)(x + i));
        acc = _mm_dpbusd_avx_epi32(acc, _mm_abs_epi8(wv), _mm_sign_epi8(xv, wv));
    }
    int32_t sum = hsum128_i32(acc);
    for (; i < n; i++) sum += (int32_t)w[i] * (int32_t)x[i];
    return sum;
}

int32_t leleka_dot_i4i8_avxvnni(const uint8_t *w4, const int8_t *x, size_t n) {
    size_t i = 0;
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i b8 = _mm_set1_epi8(8);
    __m128i a0 = _mm_setzero_si128(), a1 = _mm_setzero_si128(), a2 = _mm_setzero_si128(), a3 = _mm_setzero_si128();
    for (; i + 64 <= n; i += 64) {
        __m128i by0 = _mm_loadu_si128((const __m128i *)(w4 + (i >> 1)));
        __m128i by1 = _mm_loadu_si128((const __m128i *)(w4 + (i >> 1) + 16));
        __m128i lo0 = _mm_and_si128(by0, m4), hi0 = _mm_and_si128(_mm_srli_epi16(by0, 4), m4);
        __m128i lo1 = _mm_and_si128(by1, m4), hi1 = _mm_and_si128(_mm_srli_epi16(by1, 4), m4);
        __m128i w0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo0, hi0), b8), w1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo0, hi0), b8);
        __m128i w2 = _mm_sub_epi8(_mm_unpacklo_epi8(lo1, hi1), b8), w3 = _mm_sub_epi8(_mm_unpackhi_epi8(lo1, hi1), b8);
        __m128i x0 = _mm_loadu_si128((const __m128i *)(x + i)), x1 = _mm_loadu_si128((const __m128i *)(x + i + 16));
        __m128i x2 = _mm_loadu_si128((const __m128i *)(x + i + 32)), x3 = _mm_loadu_si128((const __m128i *)(x + i + 48));
        a0 = _mm_dpbusd_avx_epi32(a0, _mm_abs_epi8(w0), _mm_sign_epi8(x0, w0));
        a1 = _mm_dpbusd_avx_epi32(a1, _mm_abs_epi8(w1), _mm_sign_epi8(x1, w1));
        a2 = _mm_dpbusd_avx_epi32(a2, _mm_abs_epi8(w2), _mm_sign_epi8(x2, w2));
        a3 = _mm_dpbusd_avx_epi32(a3, _mm_abs_epi8(w3), _mm_sign_epi8(x3, w3));
    }
    __m128i acc = _mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(a2, a3));
    for (; i + 32 <= n; i += 32) {
        __m128i by = _mm_loadu_si128((const __m128i *)(w4 + (i >> 1)));
        __m128i lo = _mm_and_si128(by, m4), hi = _mm_and_si128(_mm_srli_epi16(by, 4), m4);
        __m128i w0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), b8), w1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), b8);
        __m128i x0 = _mm_loadu_si128((const __m128i *)(x + i));
        __m128i x1 = _mm_loadu_si128((const __m128i *)(x + i + 16));
        acc = _mm_dpbusd_avx_epi32(acc, _mm_abs_epi8(w0), _mm_sign_epi8(x0, w0));
        acc = _mm_dpbusd_avx_epi32(acc, _mm_abs_epi8(w1), _mm_sign_epi8(x1, w1));
    }
    int32_t sum = hsum128_i32(acc);
    for (; i + 1 < n; i += 2) {
        uint8_t b = w4[i >> 1];
        sum += ((int32_t)(b & 0xF) - 8) * (int32_t)x[i] + ((int32_t)(b >> 4) - 8) * (int32_t)x[i + 1];
    }
    if (i < n) {
        uint8_t b = w4[i >> 1];
        sum += ((int32_t)(b & 0xF) - 8) * (int32_t)x[i];
    }
    return sum;
}
