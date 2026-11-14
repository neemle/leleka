//! Horizontal sums, f16 loads, the int8 and int4 dot products and the MXFP4 lookup tables (AVX2 and AVX-VNNI).

use super::{
    __m128i, __m256, __m256i, _MM_FROUND_TO_NEAREST_INT, _mm_abs_epi8, _mm_add_epi32, _mm_add_ps, _mm_add_ss,
    _mm_and_si128, _mm_cvtph_ps, _mm_cvtps_ph, _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_cvtss_f32,
    _mm_dpbusd_avx_epi32, _mm_extract_epi16, _mm_hadd_epi32, _mm_loadu_si128, _mm_movehl_ps, _mm_set_ss, _mm_set1_epi8,
    _mm_setzero_si128, _mm_shuffle_ps, _mm_sign_epi8, _mm_srli_epi16, _mm_sub_epi8, _mm_unpackhi_epi8,
    _mm_unpacklo_epi8, _mm256_add_epi32, _mm256_castps256_ps128, _mm256_castsi256_si128, _mm256_extractf128_ps,
    _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set_m128i,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_sign_epi8, _mm256_sub_epi8,
    KVALUES_MXFP4,
};

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn hsum_epi32(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let mut s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s)
}

#[inline]
#[target_feature(enable = "avx")]
pub(super) unsafe fn hsum_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let mut s = _mm_add_ps(lo, hi);
    let sh = _mm_movehl_ps(s, s);
    s = _mm_add_ps(s, sh);
    let sh = _mm_shuffle_ps::<1>(s, s);
    s = _mm_add_ss(s, sh);
    _mm_cvtss_f32(s)
}

#[inline]
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn hsum128_epi32(v: __m128i) -> i32 {
    let mut s = _mm_hadd_epi32(v, v);
    s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s)
}

#[inline]
#[target_feature(enable = "f16c")]
pub(super) unsafe fn half_to_f32(p: *const u8) -> f32 {
    let h = u16::from_le_bytes([*p, *p.add(1)]);
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(h))))
}

#[inline]
#[target_feature(enable = "f16c")]
pub(super) unsafe fn cvt_f32_f16(f: f32) -> u16 {
    _mm_extract_epi16::<0>(_mm_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(_mm_set_ss(f))) as u16
}

// ---- int8 and int4 dot products (Colibri idot.h) ----

#[target_feature(enable = "avx2")]
pub unsafe fn dot_i8i8_avx2(w: &[i8], x: &[i8]) -> i32 {
    let n = w.len();
    let mut i = 0;
    let mut acc = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    while i + 32 <= n {
        let wv = _mm256_loadu_si256(w.as_ptr().add(i) as *const __m256i);
        let xv = _mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i);
        let p = _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(xv, wv));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones));
        i += 32;
    }
    let mut sum = hsum_epi32(acc);
    while i < n {
        sum += i32::from(w[i]) * i32::from(x[i]);
        i += 1;
    }
    sum
}

#[target_feature(enable = "avx2")]
pub unsafe fn dot_i4i8_avx2(w4: &[u8], x: &[i8]) -> i32 {
    let n = x.len();
    let mut i = 0;
    let m4 = _mm_set1_epi8(0x0F);
    let b8 = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    while i + 32 <= n {
        let by = _mm_loadu_si128(w4.as_ptr().add(i >> 1) as *const __m128i);
        let lo = _mm_and_si128(by, m4);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(by), m4);
        let n0 = _mm_unpacklo_epi8(lo, hi);
        let n1 = _mm_unpackhi_epi8(lo, hi);
        let wv = _mm256_sub_epi8(_mm256_set_m128i(n1, n0), b8);
        let xv = _mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i);
        let p = _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(xv, wv));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones));
        i += 32;
    }
    let mut sum = hsum_epi32(acc);
    sum += super::super::dot_i4i8_tail(w4, x, i);
    sum
}

#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn load_i8x16(p: &[i8], k: usize) -> __m128i {
    _mm_loadu_si128(p.as_ptr().add(k) as *const __m128i)
}

/// The blocks of 64 bytes of the int8 dot with four accumulators, returned as `(a0 + a1) + (a2 + a3)`; `i` is left
/// at the first byte not consumed.
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn dot_i8i8_vnni_blocks_of_64(w: &[i8], x: &[i8], i: &mut usize) -> __m128i {
    let n = w.len();
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm_setzero_si128(),
        _mm_setzero_si128(),
        _mm_setzero_si128(),
        _mm_setzero_si128(),
    );
    while *i + 64 <= n {
        let (w0, x0) = (load_i8x16(w, *i), load_i8x16(x, *i));
        let (w1, x1) = (load_i8x16(w, *i + 16), load_i8x16(x, *i + 16));
        let (w2, x2) = (load_i8x16(w, *i + 32), load_i8x16(x, *i + 32));
        let (w3, x3) = (load_i8x16(w, *i + 48), load_i8x16(x, *i + 48));
        a0 = _mm_dpbusd_avx_epi32(a0, _mm_abs_epi8(w0), _mm_sign_epi8(x0, w0));
        a1 = _mm_dpbusd_avx_epi32(a1, _mm_abs_epi8(w1), _mm_sign_epi8(x1, w1));
        a2 = _mm_dpbusd_avx_epi32(a2, _mm_abs_epi8(w2), _mm_sign_epi8(x2, w2));
        a3 = _mm_dpbusd_avx_epi32(a3, _mm_abs_epi8(w3), _mm_sign_epi8(x3, w3));
        *i += 64;
    }
    _mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(a2, a3))
}

#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn dot_i8i8_avxvnni(w: &[i8], x: &[i8]) -> i32 {
    let n = w.len();
    let mut i = 0;
    let mut acc = dot_i8i8_vnni_blocks_of_64(w, x, &mut i);
    while i + 16 <= n {
        let (wv, xv) = (load_i8x16(w, i), load_i8x16(x, i));
        acc = _mm_dpbusd_avx_epi32(acc, _mm_abs_epi8(wv), _mm_sign_epi8(xv, wv));
        i += 16;
    }
    let mut sum = hsum128_epi32(acc);
    while i < n {
        sum += i32::from(w[i]) * i32::from(x[i]);
        i += 1;
    }
    sum
}

/// 32 int4 weights from 16 packed bytes as two vectors of signed bytes (low nibbles interleaved with high nibbles,
/// biased by 8).
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn unpack_i4x32(by: __m128i, m4: __m128i, b8: __m128i) -> (__m128i, __m128i) {
    let lo = _mm_and_si128(by, m4);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(by), m4);
    (
        _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), b8),
        _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), b8),
    )
}

/// The blocks of 64 weights of the int4 dot with four accumulators, returned as `(a0 + a1) + (a2 + a3)`; `i` is left
/// at the first weight not consumed.
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn dot_i4i8_vnni_blocks_of_64(w4: &[u8], x: &[i8], (m4, b8): (__m128i, __m128i), i: &mut usize) -> __m128i {
    let n = x.len();
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm_setzero_si128(),
        _mm_setzero_si128(),
        _mm_setzero_si128(),
        _mm_setzero_si128(),
    );
    let ldb = |k: usize| _mm_loadu_si128(w4.as_ptr().add(k) as *const __m128i);
    while *i + 64 <= n {
        let (by0, by1) = (ldb(*i >> 1), ldb((*i >> 1) + 16));
        let (w0, w1) = unpack_i4x32(by0, m4, b8);
        let (w2, w3) = unpack_i4x32(by1, m4, b8);
        let (x0, x1, x2, x3) = (
            load_i8x16(x, *i),
            load_i8x16(x, *i + 16),
            load_i8x16(x, *i + 32),
            load_i8x16(x, *i + 48),
        );
        a0 = _mm_dpbusd_avx_epi32(a0, _mm_abs_epi8(w0), _mm_sign_epi8(x0, w0));
        a1 = _mm_dpbusd_avx_epi32(a1, _mm_abs_epi8(w1), _mm_sign_epi8(x1, w1));
        a2 = _mm_dpbusd_avx_epi32(a2, _mm_abs_epi8(w2), _mm_sign_epi8(x2, w2));
        a3 = _mm_dpbusd_avx_epi32(a3, _mm_abs_epi8(w3), _mm_sign_epi8(x3, w3));
        *i += 64;
    }
    _mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(a2, a3))
}

#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn dot_i4i8_avxvnni(w4: &[u8], x: &[i8]) -> i32 {
    let n = x.len();
    let mut i = 0;
    let masks = (_mm_set1_epi8(0x0F), _mm_set1_epi8(8));
    let mut acc = dot_i4i8_vnni_blocks_of_64(w4, x, masks, &mut i);
    while i + 32 <= n {
        let by = _mm_loadu_si128(w4.as_ptr().add(i >> 1) as *const __m128i);
        let (w0, w1) = unpack_i4x32(by, masks.0, masks.1);
        let (x0, x1) = (load_i8x16(x, i), load_i8x16(x, i + 16));
        acc = _mm_dpbusd_avx_epi32(acc, _mm_abs_epi8(w0), _mm_sign_epi8(x0, w0));
        acc = _mm_dpbusd_avx_epi32(acc, _mm_abs_epi8(w1), _mm_sign_epi8(x1, w1));
        i += 32;
    }
    let mut sum = hsum128_epi32(acc);
    sum += super::super::dot_i4i8_tail(w4, x, i);
    sum
}

// ---- MXFP4 x Q8_0, ggml layout ----

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn mx_table() -> __m256i {
    let t = _mm_loadu_si128(KVALUES_MXFP4.as_ptr() as *const __m128i);
    _mm256_set_m128i(t, t)
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn mx_values(x: *const u8, table: __m256i, low: __m128i) -> __m256i {
    let bits = _mm_loadu_si128(x.add(1) as *const __m128i);
    let lo = _mm_and_si128(bits, low);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(bits), low);
    _mm256_shuffle_epi8(table, _mm256_set_m128i(hi, lo))
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn block_p32_avx2(q4: __m256i, q8: *const u8, ones: __m256i) -> __m256i {
    let q8 = _mm256_loadu_si256(q8 as *const __m256i);
    let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(q4, q4), _mm256_sign_epi8(q8, q4));
    _mm256_madd_epi16(p16, ones)
}
