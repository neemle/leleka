//! Q4_K helpers of `rust_kq`: scale/min unpack, nibble expansion, min correction, block sum, final reduction.
use super::*;

/// The expanded Q4_K weights of one block: the low and high nibbles of each 32 bytes (`ql`, `qh`) and the scales
/// broadcast to match them (`sl`, `sh`).
pub(super) struct Q4kBlock {
    ql: [__m256i; 4],
    qh: [__m256i; 4],
    sl: [__m256i; 4],
    sh: [__m256i; 4],
}
/// The 6-bit sub-block scales (both 128-bit lanes equal) and the eight 6-bit mins (as 16-bit lanes) of a Q4_K block.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn q4k_scales_mins(x: &[u8]) -> (__m256i, __m128i) {
    let mut u = [0u32; 4];
    for j in 0..3 {
        u[j] = u32::from_le_bytes(x[4 + j * 4..8 + j * 4].try_into().unwrap());
    }
    u[3] = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
    let aux = u[1] & 0x3f3f3f3f;
    u[1] = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
    u[2] = aux;
    u[0] &= 0x3f3f3f3f;
    let ms = _mm256_cvtepu8_epi16(_mm_set_epi32(u[3] as i32, u[2] as i32, u[1] as i32, u[0] as i32));
    let mins = _mm256_extracti128_si256::<1>(ms);
    let s128 = _mm256_castsi256_si128(ms);
    (_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(s128), s128), mins)
}
/// The scales of byte pairs `4j + off`, `4j + off + 1` spread over the 32 lanes (`off` 0 for the low nibbles, 2 for
/// the high ones).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q4k_spread_scales(scales: __m256i, j: usize, off: usize) -> __m256i {
    let mut idx = [0i8; 32];
    for (k, v) in idx.iter_mut().enumerate() {
        *v = (4 * j + off + k % 2) as i8;
    }
    // SAFETY: `idx` is 32 bytes, fully read by the 32-byte load.
    unsafe { _mm256_shuffle_epi8(scales, _mm256_loadu_si256(idx.as_ptr().cast())) }
}
/// Expands the 128 quant bytes at offset 16 of a 144-byte block `x` into nibble vectors and matching scales.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn q4k_expand(x: &[u8], scales: __m256i) -> Q4kBlock {
    // SAFETY: the target features of this fn cover the intrinsics and helpers below; loads stay inside whole arrays.
    unsafe {
        let zero = [_mm256_setzero_si256(); 4];
        let mut b = Q4kBlock { ql: zero, qh: zero, sl: zero, sh: zero };
        for j in 0..4 {
            b.sl[j] = q4k_spread_scales(scales, j, 0);
            b.sh[j] = q4k_spread_scales(scales, j, 2);
            let q = _mm256_loadu_si256(x.as_ptr().add(16 + j * 32).cast());
            b.ql[j] = _mm256_and_si256(q, _mm256_set1_epi8(15));
            b.qh[j] = _mm256_and_si256(_mm256_srli_epi16::<4>(q), _mm256_set1_epi8(15));
        }
        b
    }
}
/// `acc_m` plus the min correction `dm * sum(min * bsums)` of one activation block.
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) unsafe fn q4k_add_mins(mins: __m128i, y: &Q8K, dm: f32, acc_m: __m128) -> __m128 {
    // SAFETY: `y.bsums` is [i16; 16] (32 bytes), fully read by the load.
    let sums = unsafe { _mm256_loadu_si256(y.bsums.as_ptr().cast()) };
    let sums = _mm_hadd_epi16(_mm256_extracti128_si256::<0>(sums), _mm256_extracti128_si256::<1>(sums));
    let prod = _mm_madd_epi16(mins, sums);
    _mm_fmadd_ps(_mm_set1_ps(dm), _mm_cvtepi32_ps(prod), acc_m)
}
/// The exact i32 sum of one block's scaled nibble products against the activation block `y`.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn q4k_sum(b: &Q4kBlock, y: &Q8K) -> __m256i {
    // SAFETY: the target features of this fn cover the intrinsics and helpers below; loads stay inside whole arrays.
    unsafe {
        let mut sumi = _mm256_setzero_si256();
        for j in 0..4 {
            let lo = _mm256_madd_epi16(
                b.sl[j],
                _mm256_maddubs_epi16(b.ql[j], _mm256_loadu_si256(y.qs.as_ptr().add(j * 64).cast())),
            );
            let hi = _mm256_madd_epi16(
                b.sh[j],
                _mm256_maddubs_epi16(b.qh[j], _mm256_loadu_si256(y.qs.as_ptr().add(j * 64 + 32).cast())),
            );
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(lo, hi));
        }
        sumi
    }
}
/// One token's result: the reduced block accumulator plus the reduced min accumulator.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn q4k_reduce(acc: __m256, acc_m: __m128) -> f32 {
    let m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    let m = _mm_add_ss(m, _mm_movehdup_ps(m));
    // SAFETY: the target features of this fn include AVX2, which `hsum_ggml` requires; register-only otherwise.
    unsafe { hsum_ggml(acc) + _mm_cvtss_f32(m) }
}
