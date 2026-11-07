//! Literal Original and pinned GGML activation quantizers.
use super::rust_simd::to_half;
use super::rust_types::{ActQ, Q8K, Q8Zero};
use std::arch::x86_64::*;
// Bounds: q8_zero asserts x.len()==32*y.len() and stores 32 i8 per Q8Zero; q8_one_* assert x.len()<=2560 && %32==0, so
// every store lands in a.q[..x.len()] (H = 2560 i8) and a.scale/sum/hx[..x.len()/32] (80 entries); all vector accesses
// are unaligned (loadu/storeu). Gate: see rust_simd.rs SAFETY CONTRACT. The per-block helpers below are called only by
// the quantizer of the same name with a block slice of exactly 256 (q8_k) or 32 (q8_zero, q8_one_*) floats.
// ggml nearest_int: signed bit-bias rounding; inputs bounded by signed maximum.
fn nearest_int(x: f32) -> i32 {
    debug_assert!(x.abs() <= 4_194_303.0);
    let y = x + 12_582_912.0;
    (y.to_bits() & 0x007f_ffff) as i32 - 0x0040_0000
}
/// The 16 partial sums of a quantized Q8K block, as the scalar quantizer and its AVX2 form both define them.
fn fill_bsums(y: &mut Q8K) {
    for (sum, q) in y.bsums.iter_mut().zip(y.qs.chunks_exact(16)) {
        *sum = q.iter().map(|&v| v as i32).sum::<i32>() as i16;
    }
}
pub(super) fn q8_k(x: &[f32], y: &mut [Q8K]) {
    assert_eq!(x.len(), 256 * y.len());
    for (xb, y) in x.chunks_exact(256).zip(y) {
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &x in xb {
            let ax = x.abs();
            if ax > amax {
                amax = ax;
                max = x;
            }
        }
        if amax == 0.0 {
            y.d = 0.0;
            y.qs.fill(0);
            continue;
        }
        let iscale = -127.0 / max;
        for (q, &x) in y.qs.iter_mut().zip(xb) {
            *q = nearest_int(iscale * x).min(127) as i8;
        }
        fill_bsums(y);
        y.d = 1.0 / iscale;
    }
}
/// `LELEKA_Q8K=legacy` keeps the scalar `q8_k` on the borrowed-group path (A/B arm); the default there is `q8_k_avx2`.
pub(super) fn q8k_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LELEKA_Q8K").as_deref() != Ok("legacy"))
}
/// `q8_k` with the 256 products, roundings and the clamp in 256-bit lanes: the same IEEE multiply `iscale*x`, the same
/// magic-number `nearest_int` (add 12582912, mantissa bits), `min(127)`; the signed maximum is the FIRST element of
/// largest magnitude (the scalar loop's strict `>`), `d = 1/iscale`, `bsums` summed as before, and an all-zero block
/// leaves `bsums` as the scalar one does. Inputs must be finite (the caller's check), so no NaN reaches the maximum.
/// Bitwise `q8_k` (`q8_k_avx2_is_bitwise_q8_k`).
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q8_k_avx2(x: &[f32], y: &mut [Q8K]) {
    unsafe {
        assert_eq!(x.len(), 256 * y.len());
        for (xb, y) in x.chunks_exact(256).zip(y) {
            q8_k_avx2_block(xb, y);
        }
    }
}
/// One 256-float block of `q8_k_avx2`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q8_k_avx2_block(xb: &[f32], y: &mut Q8K) {
    // SAFETY: the module header gate; `xb` is a whole 256-float block, so every 8-float load below is in range.
    unsafe {
        let amax = q8_k_amax(xb);
        if amax == 0.0 {
            y.d = 0.0;
            y.qs.fill(0);
            return;
        }
        let max = *xb.iter().find(|v| v.abs() == amax).unwrap_or(&amax);
        let iscale = -127.0 / max;
        store_q8_k_codes(xb, y, iscale);
        fill_bsums(y);
        y.d = 1.0 / iscale;
    }
}
/// Largest magnitude of a 256-float block: running 256-bit maximum, then the 8-lane reduction.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q8_k_amax(xb: &[f32]) -> f32 {
    // SAFETY: the module header gate; `xb` holds 256 floats (32 loads of 8).
    unsafe {
        let sign = _mm256_set1_ps(-0.0);
        let mut m = _mm256_setzero_ps();
        for c in 0..32 {
            m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(xb.as_ptr().add(8 * c))));
        }
        reduce_max_high_first(m)
    }
}
/// The 8-lane maximum reduction of `q8_k_avx2` and `q8_zero`: the high half is the first operand of the first step.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
fn reduce_max_high_first(m: __m256) -> f32 {
    let mut h = _mm_max_ps(_mm256_extractf128_ps::<1>(m), _mm256_castps256_ps128(m));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    h = _mm_max_ss(h, _mm_movehdup_ps(h));
    _mm_cvtss_f32(h)
}
/// The 8-lane maximum reduction of `q8_one_avx2`: the low half is the first operand of the first step.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
fn reduce_max_low_first(m: __m256) -> f32 {
    let mut h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h)))
}
/// Quantize a 256-float block to `y.qs` with the inverse scale `iscale` (multiply, magic-number rounding, clamp 127).
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn store_q8_k_codes(xb: &[f32], y: &mut Q8K, iscale: f32) {
    // SAFETY: the module header gate; `xb` holds 256 floats and `y.qs` 256 bytes (8 stores of 32).
    unsafe {
        let vs = _mm256_set1_ps(iscale);
        let magic = _mm256_set1_ps(12_582_912.0);
        let mant = _mm256_set1_epi32(0x007f_ffff);
        let bias = _mm256_set1_epi32(0x0040_0000);
        let top = _mm256_set1_epi32(127);
        let q = |c: usize| {
            let v = _mm256_add_ps(_mm256_mul_ps(vs, _mm256_loadu_ps(xb.as_ptr().add(8 * c))), magic);
            _mm256_min_epi32(_mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(v), mant), bias), top)
        };
        for g in 0..8 {
            let a = _mm256_packs_epi32(q(4 * g), q(4 * g + 1));
            let b = _mm256_packs_epi32(q(4 * g + 2), q(4 * g + 3));
            let p = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256(y.qs.as_mut_ptr().add(32 * g).cast(), p);
        }
    }
}
/// Load a 32-float block as four 8-lane vectors.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn load_four(xb: &[f32]) -> [__m256; 4] {
    // SAFETY: the module header gate; `xb` holds 32 floats (4 loads of 8).
    unsafe { std::array::from_fn(|i| _mm256_loadu_ps(xb.as_ptr().add(8 * i))) }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q8_zero(x: &[f32], y: &mut [Q8Zero]) {
    unsafe {
        assert_eq!(x.len(), 32 * y.len());
        for (xb, y) in x.chunks_exact(32).zip(y) {
            q8_zero_block(xb, y);
        }
    }
}
/// One 32-float block of `q8_zero`: half-precision scale `amax / 127`, codes `round(v * 127 / amax)`, saturated.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q8_zero_block(xb: &[f32], y: &mut Q8Zero) {
    // SAFETY: the module header gate; `xb` holds 32 floats and `y.qs` 32 bytes.
    unsafe {
        let v = load_four(xb);
        let amax = q8_zero_amax(&v);
        let d = amax / 127.0;
        y.d = to_half(d);
        let inv = _mm256_set1_ps(if amax != 0.0 { 127.0 / amax } else { 0.0 });
        store_q8_zero_codes(&round_scaled(v, inv), y);
    }
}
/// Largest magnitude of four vectors, folded in order from the first vector.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
fn q8_zero_amax(v: &[__m256; 4]) -> f32 {
    let sign = _mm256_set1_ps(-0.0);
    let mut m = _mm256_andnot_ps(sign, v[0]);
    m = _mm256_max_ps(m, _mm256_andnot_ps(sign, v[1]));
    m = _mm256_max_ps(m, _mm256_andnot_ps(sign, v[2]));
    m = _mm256_max_ps(m, _mm256_andnot_ps(sign, v[3]));
    reduce_max_high_first(m)
}
/// `round_to_nearest_even(v * inv)` on four vectors.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
fn round_scaled(v: [__m256; 4], inv: __m256) -> [__m256; 4] {
    let mut r = v;
    for x in r.iter_mut() {
        *x = _mm256_round_ps::<_MM_FROUND_TO_NEAREST_INT>(_mm256_mul_ps(*x, inv));
    }
    r
}
/// Convert four rounded vectors to 32 saturated i8 codes and store them in lane order.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn store_q8_zero_codes(r: &[__m256; 4], y: &mut Q8Zero) {
    // SAFETY: the module header gate; `y.qs` holds 32 bytes, one 256-bit store.
    unsafe {
        let i0 = _mm256_packs_epi32(_mm256_cvtps_epi32(r[0]), _mm256_cvtps_epi32(r[1]));
        let i2 = _mm256_packs_epi32(_mm256_cvtps_epi32(r[2]), _mm256_cvtps_epi32(r[3]));
        let i0 = _mm256_packs_epi16(i0, i2);
        let i0 = _mm256_permutevar8x32_epi32(i0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(y.qs.as_mut_ptr().cast(), i0);
    }
}
/// Scale of a q8_one chunk and its inverse (zero for an all-zero chunk).
fn q8_one_scale(amax: f32) -> (f32, f32) {
    let s = if amax > 0.0 { amax / 127.0 } else { 0.0 };
    let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
    (s, inv)
}
/// Record the scale, the integer sum of the codes and their product for chunk `k` of a q8_one activation.
fn set_q8_one_chunk(a: &mut ActQ, k: usize, s: f32, total: i32) {
    a.scale[k] = s;
    a.sum[k] = total;
    a.hx[k] = s * total as f32;
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q8_one_avx2(x: &[f32], a: &mut ActQ) {
    unsafe {
        assert!(x.len() <= 2560 && x.len() % 32 == 0);
        a.nchunks = (x.len() / 32) as i32;
        for (k, xb) in x.chunks_exact(32).enumerate() {
            q8_one_avx2_chunk(xb, a, k);
        }
    }
}
/// Chunk `k` of `q8_one_avx2`: scale from the largest magnitude, codes rounded half away from zero and clamped at 127.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q8_one_avx2_chunk(xb: &[f32], a: &mut ActQ, k: usize) {
    // SAFETY: the module header gate; `xb` holds 32 floats and `k * 32 + 32 <= a.q.len()` (x.len() <= 2560).
    unsafe {
        let v = load_four(xb);
        let (s, inv) = q8_one_scale(q8_one_amax(&v));
        let q = round_clamp_four(&v, _mm256_set1_ps(inv));
        store_q8_one_codes(&q, a, k);
        set_q8_one_chunk(a, k, s, sum_lanes(add_four(&q)));
    }
}
/// Largest magnitude of four vectors, folded from zero.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
fn q8_one_amax(v: &[__m256; 4]) -> f32 {
    let absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    let mut m = _mm256_setzero_ps();
    for x in v {
        m = _mm256_max_ps(m, _mm256_and_ps(*x, absmask));
    }
    reduce_max_low_first(m)
}
/// `clamp(trunc(t + copysign(0.5, t)), -127, 127)` with `t = v * vinv`, on four vectors.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
fn round_clamp_four(v: &[__m256; 4], vinv: __m256) -> [__m256i; 4] {
    let half = _mm256_set1_ps(0.5);
    let mhalf = _mm256_set1_ps(-0.5);
    let zero = _mm256_setzero_ps();
    let lo = _mm256_set1_epi32(-127);
    let hi = _mm256_set1_epi32(127);
    std::array::from_fn(|i| {
        let t = _mm256_mul_ps(v[i], vinv);
        let r = _mm256_add_ps(t, _mm256_blendv_ps(mhalf, half, _mm256_cmp_ps::<_CMP_GE_OQ>(t, zero)));
        _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(r), lo), hi)
    })
}
/// The four code vectors added into one, in order from the first.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
fn add_four(q: &[__m256i; 4]) -> __m256i {
    q.iter().fold(_mm256_setzero_si256(), |sum, x| _mm256_add_epi32(sum, *x))
}
/// Store 32 i32 codes (each within -127..=127) as the i8 codes of chunk `k`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn store_q8_one_codes(q: &[__m256i; 4], a: &mut ActQ, k: usize) {
    // SAFETY: the module header gate; `qi` holds 32 i32, four 256-bit stores.
    unsafe {
        let mut qi = [0i32; 32];
        for (i, v) in q.iter().enumerate() {
            _mm256_storeu_si256(qi.as_mut_ptr().add(8 * i).cast(), *v);
        }
        for (j, &q) in qi.iter().enumerate() {
            a.q[k * 32 + j] = q as i8;
        }
    }
}
/// Sum of the eight i32 lanes.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
fn sum_lanes(sum: __m256i) -> i32 {
    let mut s4 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0x4e>(s4));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0xb1>(s4));
    _mm_cvtsi128_si32(s4)
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,f16c,fma")]
pub(super) unsafe fn q8_one_avx512(x: &[f32], a: &mut ActQ) {
    unsafe {
        assert!(x.len() <= 2560 && x.len() % 32 == 0);
        a.nchunks = (x.len() / 32) as i32;
        for (k, xb) in x.chunks_exact(32).enumerate() {
            q8_one_avx512_chunk(xb, a, k);
        }
    }
}
/// Chunk `k` of `q8_one_avx512`: the same rounding rule as `q8_one_avx2_chunk` on two 512-bit vectors.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,f16c,fma")]
#[inline]
unsafe fn q8_one_avx512_chunk(xb: &[f32], a: &mut ActQ, k: usize) {
    // SAFETY: the module header gate; `xb` holds 32 floats and `k * 32 + 32 <= a.q.len()` (x.len() <= 2560).
    unsafe {
        let absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
        let x0 = _mm512_loadu_ps(xb.as_ptr());
        let x1 = _mm512_loadu_ps(xb.as_ptr().add(16));
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(x0, absmask), _mm512_and_ps(x1, absmask)));
        let (s, inv) = q8_one_scale(amax);
        let vinv = _mm512_set1_ps(inv);
        let v0 = round_clamp_512(x0, vinv);
        let v1 = round_clamp_512(x1, vinv);
        _mm_storeu_si128(a.q.as_mut_ptr().add(k * 32).cast(), _mm512_cvtepi32_epi8(v0));
        _mm_storeu_si128(a.q.as_mut_ptr().add(k * 32 + 16).cast(), _mm512_cvtepi32_epi8(v1));
        set_q8_one_chunk(a, k, s, _mm512_reduce_add_epi32(_mm512_add_epi32(v0, v1)));
    }
}
/// `clamp(trunc(t + copysign(0.5, t)), -127, 127)` with `t = x * vinv`, on one 512-bit vector.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,f16c,fma")]
#[inline]
fn round_clamp_512(x: __m512, vinv: __m512) -> __m512i {
    let half = _mm512_set1_ps(0.5);
    let mhalf = _mm512_set1_ps(-0.5);
    let zero = _mm512_setzero_ps();
    let lo = _mm512_set1_epi32(-127);
    let hi = _mm512_set1_epi32(127);
    let t = _mm512_mul_ps(x, vinv);
    let r = _mm512_add_ps(t, _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_GE_OQ>(t, zero), mhalf, half));
    _mm512_min_epi32(_mm512_max_epi32(_mm512_cvttps_epi32(r), lo), hi)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod q8k_tests;
