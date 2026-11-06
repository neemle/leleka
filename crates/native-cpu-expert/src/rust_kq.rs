//! Original kq_avx2.cpp KQ grouped kernels and BF16 router kernels.
//! The SIMD integer/FMA/reduction tree is unchanged; no scalar dot fallback.
use super::rust_simd::{half, hsum_ggml};
use super::rust_types::{Q8K, Q8Zero};
use super::{Error, Result};
use std::arch::x86_64::*;
// Bounds: every row walk is chunks_exact(block)/safe slicing with a `y[ib]` safe index; raw loads read 16 bytes of a
// block at offset (2|4|6|8) <= block-16, 32 bytes of Q8One/Q8Zero.qs ([i8;32]) or Q8K.qs/bsums ([i8;256]/[i16;16] = 32
// bytes). bf16_* are `pub` safe wrappers: shape-checked with checked_mul, then avx2_ok() (AVX2+FMA) before the unsafe
// leaf.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Q8One {
    pub d: u16,
    pub s: u16,
    pub qs: [i8; 32],
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn quant_one(x: &[f32], out: &mut [Q8One]) {
    unsafe {
        assert_eq!(x.len(), out.len() * 32);
        for (x, y) in x.chunks_exact(32).zip(out) {
            let mut q = Q8Zero::default();
            super::rust_quant::q8_zero(x, std::slice::from_mut(&mut q));
            let mut m = _mm256_andnot_ps(_mm256_set1_ps(-0.0), _mm256_loadu_ps(x.as_ptr()));
            for j in 1..4 {
                m = _mm256_max_ps(m, _mm256_andnot_ps(_mm256_set1_ps(-0.0), _mm256_loadu_ps(x.as_ptr().add(8 * j))));
            }
            let h = _mm_max_ps(_mm256_extractf128_ps::<1>(m), _mm256_castps256_ps128(m));
            let h = _mm_max_ps(h, _mm_movehl_ps(h, h));
            let d = _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h))) / 127.0;
            let sum = q.qs.iter().map(|&q| q as i32).sum::<i32>();
            y.d = q.d;
            y.s = super::rust_simd::to_half(d * sum as f32);
            y.qs = q.qs;
        }
    }
}
#[target_feature(enable = "avx2")]
unsafe fn nibbles(p: *const u8) -> __m256i {
    unsafe {
        let v = _mm_loadu_si128(p.cast());
        _mm256_and_si256(
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(v), _mm_srli_epi16::<4>(v)),
            _mm256_set1_epi8(15),
        )
    }
}
#[target_feature(enable = "avx2")]
unsafe fn bits(p: *const u8) -> __m256i {
    unsafe {
        let x = std::ptr::read_unaligned(p.cast::<u32>());
        let sh = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
        let v = _mm256_shuffle_epi8(_mm256_set1_epi32(x as i32), sh);
        _mm256_cmpeq_epi8(_mm256_or_si256(v, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeu64 as i64)), _mm256_set1_epi8(-1))
    }
}
#[target_feature(enable = "avx2")]
unsafe fn unsigned_dot(x: __m256i, y: __m256i) -> __m256 {
    unsafe { _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_maddubs_epi16(x, y))) }
}
#[target_feature(enable = "avx2")]
unsafe fn signed_dot(x: __m256i, y: __m256i) -> __m256 {
    unsafe { unsigned_dot(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x)) }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q8_zero_dot(row: &[u8], ys: &[&[Q8Zero]], res: &mut [f32]) {
    unsafe {
        let mut acc = [_mm256_setzero_ps(); 8];
        assert_eq!(row.len(), ys[0].len() * 34);
        for (ib, x) in row.chunks_exact(34).enumerate() {
            let xd = half(u16::from_le_bytes([x[0], x[1]]));
            let qx = _mm256_loadu_si256(x.as_ptr().add(2).cast());
            let ax = _mm256_sign_epi8(qx, qx);
            for t in 0..ys.len() {
                let y = ys[t][ib];
                let sy = _mm256_sign_epi8(_mm256_loadu_si256(y.qs.as_ptr().cast()), qx);
                let q = unsigned_dot(ax, sy);
                let d = _mm256_set1_ps(xd * half(y.d));
                acc[t] = _mm256_fmadd_ps(d, q, acc[t]);
            }
        }
        for t in 0..ys.len() {
            res[t] = hsum_ggml(acc[t]);
        }
    }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q5_one_dot(row: &[u8], ys: &[&[Q8One]], res: &mut [f32]) {
    unsafe {
        let mut acc = [_mm256_setzero_ps(); 8];
        let mut sums = [0.0f32; 8];
        assert_eq!(row.len(), ys[0].len() * 24);
        for (ib, x) in row.chunks_exact(24).enumerate() {
            let dx = _mm256_set1_ps(half(u16::from_le_bytes([x[0], x[1]])));
            let xm = half(u16::from_le_bytes([x[2], x[3]]));
            let qx = _mm256_or_si256(
                nibbles(x.as_ptr().add(8)),
                _mm256_and_si256(bits(x.as_ptr().add(4)), _mm256_set1_epi8(16)),
            );
            for t in 0..ys.len() {
                let y = ys[t][ib];
                sums[t] += xm * half(y.s);
                let dy = _mm256_set1_ps(half(y.d));
                let q = unsigned_dot(qx, _mm256_loadu_si256(y.qs.as_ptr().cast()));
                acc[t] = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc[t]);
            }
        }
        for t in 0..ys.len() {
            res[t] = hsum_ggml(acc[t]) + sums[t];
        }
    }
}
/// The expanded Q4_K weights of one block: the low and high nibbles of each 32 bytes (`ql`, `qh`) and the scales
/// broadcast to match them (`sl`, `sh`).
struct Q4kBlock {
    ql: [__m256i; 4],
    qh: [__m256i; 4],
    sl: [__m256i; 4],
    sh: [__m256i; 4],
}
/// The 6-bit sub-block scales (both 128-bit lanes equal) and the eight 6-bit mins (as 16-bit lanes) of a Q4_K block.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q4k_scales_mins(x: &[u8]) -> (__m256i, __m128i) {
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
unsafe fn q4k_expand(x: &[u8], scales: __m256i) -> Q4kBlock {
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
unsafe fn q4k_add_mins(mins: __m128i, y: &Q8K, dm: f32, acc_m: __m128) -> __m128 {
    // SAFETY: `y.bsums` is [i16; 16] (32 bytes), fully read by the load.
    let sums = unsafe { _mm256_loadu_si256(y.bsums.as_ptr().cast()) };
    let sums = _mm_hadd_epi16(_mm256_extracti128_si256::<0>(sums), _mm256_extracti128_si256::<1>(sums));
    let prod = _mm_madd_epi16(mins, sums);
    _mm_fmadd_ps(_mm_set1_ps(dm), _mm_cvtepi32_ps(prod), acc_m)
}
/// The exact i32 sum of one block's scaled nibble products against the activation block `y`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q4k_sum(b: &Q4kBlock, y: &Q8K) -> __m256i {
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
unsafe fn q4k_reduce(acc: __m256, acc_m: __m128) -> f32 {
    let m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    let m = _mm_add_ss(m, _mm_movehdup_ps(m));
    // SAFETY: the target features of this fn include AVX2, which `hsum_ggml` requires; register-only otherwise.
    unsafe { hsum_ggml(acc) + _mm_cvtss_f32(m) }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q4_k_dot(row: &[u8], ys: &[&[Q8K]], res: &mut [f32]) {
    // SAFETY: the target features of this fn cover the intrinsics and helpers below; loads stay inside whole arrays.
    unsafe {
        let mut acc = [_mm256_setzero_ps(); 8];
        let mut acc_m = [_mm_setzero_ps(); 8];
        assert_eq!(row.len(), ys[0].len() * 144);
        for (ib, x) in row.chunks_exact(144).enumerate() {
            let xd = half(u16::from_le_bytes([x[0], x[1]]));
            let xdmin = half(u16::from_le_bytes([x[2], x[3]]));
            let (scales, mins) = q4k_scales_mins(x);
            let block = q4k_expand(x, scales);
            for t in 0..ys.len() {
                let y = &ys[t][ib];
                let d = y.d * xd;
                let dm = -y.d * xdmin;
                acc_m[t] = q4k_add_mins(mins, y, dm, acc_m[t]);
                let sumi = q4k_sum(&block, y);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
            }
        }
        for t in 0..ys.len() {
            res[t] = q4k_reduce(acc[t], acc_m[t]);
        }
    }
}
fn small_block_bytes(kind: i32) -> usize {
    match kind {
        2 => 18,
        3 => 20,
        6 => 22,
        7 => 24,
        8 => 34,
        _ => unreachable!(),
    }
}
/// Activation block `ib`: its scale, its 32 quants and, for Q8One only, the weight-min x activation-sum term.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn small_activation(
    x: &[u8],
    zero: Option<&[Q8Zero]>,
    one: Option<&[Q8One]>,
    ib: usize,
) -> (f32, __m256i, Option<f32>) {
    // SAFETY: the 32-byte loads read the whole [i8; 32] `qs` of a safely indexed block.
    unsafe {
        if let Some(y) = zero {
            (half(y[ib].d), _mm256_loadu_si256(y[ib].qs.as_ptr().cast()), None)
        } else {
            let y = one.unwrap();
            let term = half(u16::from_le_bytes([x[2], x[3]])) * half(y[ib].s);
            (half(y[ib].d), _mm256_loadu_si256(y[ib].qs.as_ptr().cast()), Some(term))
        }
    }
}
/// The 32 signed weight quants of one block `x` of format `kind`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn small_weights(kind: i32, x: &[u8]) -> __m256i {
    // SAFETY: the target features of this fn cover the intrinsics and helpers below; loads stay inside whole arrays.
    unsafe {
        match kind {
            2 => _mm256_sub_epi8(nibbles(x.as_ptr().add(2)), _mm256_set1_epi8(8)),
            3 => nibbles(x.as_ptr().add(4)),
            6 => _mm256_or_si256(
                nibbles(x.as_ptr().add(6)),
                _mm256_andnot_si256(bits(x.as_ptr().add(2)), _mm256_set1_epi8(-16)),
            ),
            7 => _mm256_or_si256(
                nibbles(x.as_ptr().add(8)),
                _mm256_and_si256(bits(x.as_ptr().add(4)), _mm256_set1_epi8(16)),
            ),
            8 => _mm256_loadu_si256(x.as_ptr().add(2).cast()),
            _ => unreachable!(),
        }
    }
}
/// The 32 products summed in pairs: unsigned weights for the formats with a min (3, 7), signed for the others.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn small_products(kind: i32, qx: __m256i, qy: __m256i) -> __m256 {
    // SAFETY: the target features of this fn cover the intrinsics and helpers below; loads stay inside whole arrays.
    unsafe {
        if matches!(kind, 3 | 7) {
            super::rust_ggml_native::unsigned_pairs(qx, qy).unwrap_or_else(|| unsigned_dot(qx, qy))
        } else {
            super::rust_ggml_native::signed_pairs(qx, qy).unwrap_or_else(|| signed_dot(qx, qy))
        }
    }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn small_dot(kind: i32, row: &[u8], zero: Option<&[Q8Zero]>, one: Option<&[Q8One]>) -> f32 {
    // SAFETY: the target features of this fn cover the intrinsics and helpers below; loads stay inside whole arrays.
    unsafe {
        let block = small_block_bytes(kind);
        let mut acc = _mm256_setzero_ps();
        let mut sums = 0.0;
        for (ib, x) in row.chunks_exact(block).enumerate() {
            let xd = half(u16::from_le_bytes([x[0], x[1]]));
            let (yd, qy, term) = small_activation(x, zero, one, ib);
            if let Some(term) = term {
                sums += term;
            }
            let q = small_products(kind, small_weights(kind, x), qy);
            acc = if kind == 7 {
                _mm256_fmadd_ps(q, _mm256_set1_ps(xd * yd), acc)
            } else {
                _mm256_fmadd_ps(_mm256_set1_ps(xd * yd), q, acc)
            };
        }
        if matches!(kind, 3 | 7) { hsum_ggml(acc) + sums } else { hsum_ggml(acc) }
    }
}
pub fn bf16_rows(weights: &[u16], rows: usize, cols: usize, input: &[f32], out: &mut [f32]) -> Result<()> {
    if rows.checked_mul(cols) != Some(weights.len()) || input.len() != cols || out.len() != rows {
        return Err(Error::Shape);
    }
    if !super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    }
    // SAFETY: avx2_ok() proved AVX2+FMA; shapes checked above: weights.len()==rows*cols, input.len()==cols,
    // out.len()==rows, so every c+8<=cols load is in range.
    unsafe {
        bf16_single(weights, rows, cols, input, out);
    }
    Ok(())
}
#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_single(w: &[u16], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    unsafe {
        for r in 0..rows {
            let wr = &w[r * cols..(r + 1) * cols];
            let mut acc = _mm256_setzero_ps();
            let mut c = 0;
            while c + 8 <= cols {
                let h = _mm256_cvtepu16_epi32(_mm_loadu_si128(wr.as_ptr().add(c).cast()));
                let f = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(h));
                acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(x.as_ptr().add(c)), acc);
                c += 8;
            }
            let mut s = hsum_ggml(acc);
            while c < cols {
                s += f32::from_bits((wr[c] as u32) << 16) * x[c];
                c += 1;
            }
            out[r] = s;
        }
    }
}
pub fn bf16_rows_multi(
    weights: &[u16],
    rows: usize,
    cols: usize,
    input: &[f32],
    nt: usize,
    out: &mut [f32],
) -> Result<()> {
    if nt == 0
        || nt > 8
        || cols % 8 != 0
        || rows.checked_mul(cols) != Some(weights.len())
        || cols.checked_mul(nt) != Some(input.len())
        || rows.checked_mul(nt) != Some(out.len())
    {
        return Err(Error::Shape);
    }
    if !super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    }
    // SAFETY: avx2_ok() proved AVX2+FMA; cols%8==0, nt<=8 and the checked products pin w=rows*cols, x=nt*cols,
    // out=nt*rows.
    unsafe {
        bf16_multi(weights, rows, cols, input, nt, out);
    }
    Ok(())
}
#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_multi(w: &[u16], rows: usize, cols: usize, x: &[f32], nt: usize, out: &mut [f32]) {
    unsafe {
        for r in 0..rows {
            let mut acc = [_mm256_setzero_ps(); 8];
            for c in (0..cols).step_by(8) {
                let h = _mm256_cvtepu16_epi32(_mm_loadu_si128(w.as_ptr().add(r * cols + c).cast()));
                let f = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(h));
                for t in 0..nt {
                    acc[t] = _mm256_fmadd_ps(f, _mm256_loadu_ps(x.as_ptr().add(t * cols + c)), acc[t]);
                }
            }
            for t in 0..nt {
                out[t * rows + r] = hsum_ggml(acc[t]);
            }
        }
    }
}
