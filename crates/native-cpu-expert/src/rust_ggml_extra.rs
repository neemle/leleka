//! Literal pinned GGML AVX2 IQ1, ternary and FP4 row products; see LICENSE.ggml.
//! Only integer operand assembly is scalar; floating accumulation is unchanged.
use super::rust_iq1_grid::GRID;
use super::rust_simd::{half, hsum_ggml};
use super::rust_types::{Q8K, Q8Zero};
use std::arch::x86_64::*;
// Bounds: row blocks come from chunks_exact(size)/checked slicing (`row[j*17..(j+1)*17]`), activation blocks are
// safe-indexed; raw loads are 16 bytes at block offsets <= size-16 (fp4), 32 bytes of Q8Zero.qs / Q8K.qs[..256] /
// Q8K.bsums, and GRID[..] indices are (u8 | 11 bits) < 2048 = GRID.len(). Gate: avx2_ok().
const FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
#[target_feature(enable = "avx2")]
unsafe fn signed_pairs(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_maddubs_epi16(_mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a)) }
}
#[target_feature(enable = "avx2")]
unsafe fn fp4(p: *const u8) -> __m256i {
    unsafe {
        let q = _mm_loadu_si128(p.cast());
        let v = _mm_loadu_si128(FP4.as_ptr().cast());
        let lo = _mm_shuffle_epi8(v, _mm_and_si128(q, _mm_set1_epi8(15)));
        let hi = _mm_shuffle_epi8(v, _mm_and_si128(_mm_srli_epi16::<4>(q), _mm_set1_epi8(15)));
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
    }
}
fn e8_half(e: u8) -> f32 {
    f32::from_bits(if e < 2 { 0x00200000u32 << (e as u32) } else { ((e as u32) - 1) << 23 })
}
fn ue4(e: u8) -> f32 {
    if e == 0 || e == 127 {
        return 0.0;
    }
    let exp = (e >> 3) & 15;
    let m = e & 7;
    let raw = if exp == 0 {
        (m as f32) * f32::from_bits(118 << 23)
    } else {
        (1.0 + (m as f32) / 8.0) * f32::from_bits(((exp as i32 - 7 + 127) as u32) << 23)
    };
    raw * 0.5
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn mxfp4(row: &[u8], y: &[Q8Zero]) -> f32 {
    unsafe {
        let mut a = _mm256_setzero_ps();
        let mut b = a;
        let mut i = 0;
        while i + 1 < y.len() {
            for (j, acc) in [(i, &mut a), (i + 1, &mut b)] {
                let x = &row[j * 17..(j + 1) * 17];
                let p = _mm256_madd_epi16(
                    signed_pairs(fp4(x.as_ptr().add(1)), _mm256_loadu_si256(y[j].qs.as_ptr().cast())),
                    _mm256_set1_epi16(1),
                );
                *acc = _mm256_fmadd_ps(_mm256_set1_ps(half(y[j].d) * e8_half(x[0])), _mm256_cvtepi32_ps(p), *acc);
            }
            i += 2;
        }
        let mut s = hsum_ggml(_mm256_add_ps(a, b));
        if i < y.len() {
            let x = &row[i * 17..];
            let mut lo = 0i32;
            let mut hi = 0i32;
            for j in 0..16 {
                lo += y[i].qs[j] as i32 * FP4[(x[1 + j] & 15) as usize] as i32;
                hi += y[i].qs[j + 16] as i32 * FP4[(x[1 + j] >> 4) as usize] as i32;
            }
            s += (half(y[i].d) * e8_half(x[0])) * (lo + hi) as f32;
        }
        s
    }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn nvfp4(row: &[u8], y: &[Q8Zero]) -> f32 {
    unsafe {
        let mut a = _mm256_setzero_ps();
        for (i, x) in row.chunks_exact(36).enumerate() {
            for j in 0..2 {
                let q = fp4(x.as_ptr().add(4 + j * 16));
                let lo = _mm256_castsi256_si128(q);
                let hi = _mm256_extracti128_si256::<1>(q);
                let q = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_unpacklo_epi64(lo, hi)),
                    _mm_unpackhi_epi64(lo, hi),
                );
                let p = _mm256_madd_epi16(
                    signed_pairs(q, _mm256_loadu_si256(y[i * 2 + j].qs.as_ptr().cast())),
                    _mm256_set1_epi16(1),
                );
                let dy = half(y[i * 2 + j].d);
                let scales = _mm256_insertf128_ps::<1>(
                    _mm256_castps128_ps256(_mm_set1_ps(ue4(x[j * 2]) * dy)),
                    _mm_set1_ps(ue4(x[j * 2 + 1]) * dy),
                );
                a = _mm256_fmadd_ps(scales, _mm256_cvtepi32_ps(p), a);
            }
        }
        hsum_ggml(a)
    }
}
// Exactly the byte multiply/subs/avg/shift sequence in pinned tq1_0 AVX2.
fn trit(q: u8) -> u8 {
    let a = q.saturating_sub(1) as u16;
    let avg = (a + 1) / 2;
    (((a + avg + 1) / 2) >> 6) as u8 & 3
}
const TQ1_POWERS: [u8; 5] = [1, 3, 9, 27, 81];
/// TQ2_0: the two 16-bit partial sums of the 128 values at byte offset `j` of the block (quant pairs 0+1 and 2+3).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn tq2_half(x: &[u8], y: &Q8K, j: usize) -> (__m256i, __m256i) {
    let mut q = [[0u8; 32]; 4];
    for k in 0..4 {
        for b in 0..32 {
            q[k][b] = (x[j + b] >> (2 * k)) & 3;
        }
    }
    let mut p = [_mm256_setzero_si256(); 4];
    for k in 0..4 {
        // SAFETY: `q[k]` is 32 bytes and `y.qs` holds 256 bytes; the offset j * 4 + k * 32 is at most 224.
        p[k] = unsafe {
            _mm256_maddubs_epi16(
                _mm256_loadu_si256(q[k].as_ptr().cast()),
                _mm256_loadu_si256(y.qs.as_ptr().add(j * 4 + k * 32).cast()),
            )
        };
    }
    (_mm256_add_epi16(p[0], p[1]), _mm256_add_epi16(p[2], p[3]))
}
/// TQ2_0: the 16-bit lane sums of a whole block with the `-1` offset of the unsigned 2-bit quants removed.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn tq2_sums(x: &[u8], y: &Q8K) -> __m256i {
    // SAFETY: this fn's target features cover the helpers and intrinsics called below.
    unsafe {
        let mut sums = [_mm256_setzero_si256(); 2];
        for j in [0, 32] {
            let (lo, hi) = tq2_half(x, y, j);
            sums[0] = _mm256_add_epi16(sums[0], lo);
            sums[1] = _mm256_add_epi16(sums[1], hi);
        }
        // `y.bsums` is [i16; 16] (32 bytes), fully read by the load.
        let bsums = _mm256_loadu_si256(y.bsums.as_ptr().cast());
        _mm256_sub_epi16(_mm256_add_epi16(sums[0], sums[1]), bsums)
    }
}
/// TQ1_0: the five products of the 160 base-3 digits stored five per byte in the first 32 bytes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn tq1_main_products(x: &[u8], y: &Q8K) -> [__m256i; 5] {
    let mut p = [_mm256_setzero_si256(); 5];
    for k in 0..5 {
        let mut q = [0u8; 32];
        for b in 0..32 {
            q[b] = trit(x[b].wrapping_mul(TQ1_POWERS[k]));
        }
        // SAFETY: `q` is 32 bytes and `y.qs` holds 256 bytes; the offset k * 32 is at most 128.
        p[k] = unsafe {
            _mm256_maddubs_epi16(
                _mm256_loadu_si256(q.as_ptr().cast()),
                _mm256_loadu_si256(y.qs.as_ptr().add(k * 32).cast()),
            )
        };
    }
    p
}
/// TQ1_0: the product of the 96 digits stored in the last 16 + 4 bytes, for the 32 activations at `160 + k * 32`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn tq1_tail_product(x: &[u8], y: &Q8K, k: usize) -> __m256i {
    let mut q = [0u8; 32];
    for b in 0..32 {
        let group = k * 2 + b / 16;
        let v = if group < 5 {
            x[32 + b % 16].wrapping_mul(TQ1_POWERS[group])
        } else {
            x[48 + b % 4].wrapping_mul(TQ1_POWERS[(b % 16) / 4])
        };
        q[b] = trit(v);
    }
    // SAFETY: `q` is 32 bytes and `y.qs` holds 256 bytes; the offset 160 + k * 32 is at most 224.
    unsafe {
        _mm256_maddubs_epi16(
            _mm256_loadu_si256(q.as_ptr().cast()),
            _mm256_loadu_si256(y.qs.as_ptr().add(160 + k * 32).cast()),
        )
    }
}
/// TQ1_0: the 16-bit lane sums of a whole block with the `-1` offset of the unsigned digits removed.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn tq1_sums(x: &[u8], y: &Q8K) -> __m256i {
    // SAFETY: this fn's target features cover the helpers and intrinsics called below.
    unsafe {
        let mut sums = [_mm256_setzero_si256(); 3];
        let p = tq1_main_products(x, y);
        sums[0] = _mm256_add_epi16(sums[0], _mm256_add_epi16(p[0], p[1]));
        sums[1] = _mm256_add_epi16(sums[1], _mm256_add_epi16(p[2], p[3]));
        sums[2] = _mm256_add_epi16(sums[2], p[4]);
        for k in 0..3 {
            sums[k] = _mm256_add_epi16(sums[k], tq1_tail_product(x, y, k));
        }
        // `y.bsums` is [i16; 16] (32 bytes), fully read by the load.
        let bsums = _mm256_loadu_si256(y.bsums.as_ptr().cast());
        sums[0] = _mm256_sub_epi16(sums[0], bsums);
        _mm256_add_epi16(sums[0], _mm256_add_epi16(sums[1], sums[2]))
    }
}
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn ternary(kind: i32, row: &[u8], ys: &[Q8K]) -> f32 {
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let size = if kind == 34 { 54 } else { 66 };
        for (x, y) in row.chunks_exact(size).zip(ys) {
            let sums = if kind == 35 { tq2_sums(x, y) } else { tq1_sums(x, y) };
            let p = _mm256_madd_epi16(sums, _mm256_set1_epi16(1));
            let d = _mm256_set1_ps(y.d * half(u16::from_le_bytes([x[size - 2], x[size - 1]])));
            acc = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(p), d), acc);
        }
        hsum_ggml(acc)
    }
}
/// The operands of one 32-value IQ1 group: the grid bytes, the +-1 delta signs (IQ1_M), the 16-bit scale lanes and
/// the IQ1_S scalar correction term.
struct Iq1Group {
    grid: [u64; 4],
    signs: [i8; 32],
    ls: __m256i,
    corr: i32,
}
/// The block scale `d` and, for IQ1_M, the 3-bit sub-block scales as odd 16-bit lanes (zero for IQ1_S).
#[target_feature(enable = "avx2,f16c")]
#[inline]
unsafe fn iq1_block_scale(kind: i32, x: &[u8], y: &Q8K) -> (f32, __m256i) {
    // SAFETY: this fn's target features cover the helpers and intrinsics called below.
    unsafe {
        if kind == 19 {
            return (y.d * half(u16::from_le_bytes([x[0], x[1]])), _mm256_setzero_si256());
        }
        let sc: [u16; 4] = std::array::from_fn(|j| u16::from_le_bytes([x[48 + j * 2], x[49 + j * 2]]));
        let h = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        let raw = u64::from_le_bytes(x[48..56].try_into().unwrap());
        let mut scales = _mm256_srlv_epi64(_mm256_set1_epi64x(raw as i64), _mm256_set_epi64x(9, 3, 6, 0));
        scales = _mm256_add_epi16(
            _mm256_slli_epi16::<1>(_mm256_and_si256(scales, _mm256_set1_epi16(7))),
            _mm256_set1_epi16(1),
        );
        (y.d * half(h), scales)
    }
}
/// IQ1_S group `group`: grid from the 8-bit index plus 3 high bits, one scale for all lanes, and the sign/scale term
/// of the group's activation sums.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq1_group_s(x: &[u8], y: &Q8K, group: usize) -> Iq1Group {
    let h = u16::from_le_bytes([x[34 + group * 2], x[35 + group * 2]]);
    let mut grid = [0u64; 4];
    for j in 0..4 {
        let high = match j {
            0 => (h << 8) & 0x700,
            1 => (h << 5) & 0x700,
            2 => (h << 2) & 0x700,
            _ => (h >> 1) & 0x700,
        };
        grid[j] = GRID[x[2 + group * 4 + j] as usize | high as usize];
    }
    let corr = (y.bsums[group * 2] as i32 + y.bsums[group * 2 + 1] as i32)
        * if h & 0x8000 != 0 { -1 } else { 1 }
        * (2 * ((h >> 12) & 7) + 1) as i32;
    let ls = _mm256_set1_epi16((2 * ((h >> 12) & 7) + 1) as i16);
    Iq1Group { grid, signs: [1i8; 32], ls, corr }
}
/// The delta sign (+1 or -1) of quarter `j` of an IQ1_M group whose two quarters share the byte `h`.
fn iq1m_sign(h: u8, j: usize) -> i8 {
    if h & (if j.is_multiple_of(2) { 8 } else { 128 }) != 0 { -1 } else { 1 }
}
/// IQ1_M group `group`: grid from the 8-bit index plus 3 high bits, per-quarter delta signs, and the scale lanes
/// picked from `scales` by `idx`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq1_group_m(x: &[u8], group: usize, scales: __m256i, idx: __m256i) -> Iq1Group {
    let mut grid = [0u64; 4];
    let mut signs = [1i8; 32];
    for j in 0..4 {
        let h = x[32 + group * 2 + j / 2];
        let hi = if j % 2 == 0 { ((h as u16) << 8) & 0x700 } else { ((h as u16) << 4) & 0x700 };
        grid[j] = GRID[x[group * 4 + j] as usize | hi as usize];
        for v in &mut signs[j * 8..j * 8 + 8] {
            *v = iq1m_sign(h, j);
        }
    }
    Iq1Group { grid, signs, ls: _mm256_shuffle_epi8(scales, idx), corr: 0 }
}
/// The grid product of group `group` (and, for IQ1_M, its delta correction) against the activation block `y`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq1_group_terms(kind: i32, y: &Q8K, group: usize, g: &Iq1Group) -> (__m256i, __m256i) {
    // SAFETY: `y.qs` holds 256 bytes and group * 32 is at most 224; `g.grid` and `g.signs` are 32 bytes each.
    unsafe {
        let q = _mm256_loadu_si256(y.qs.as_ptr().add(group * 32).cast());
        let grid = _mm256_loadu_si256(g.grid.as_ptr().cast());
        let product = _mm256_madd_epi16(signed_pairs(grid, q), g.ls);
        if kind != 29 {
            return (product, _mm256_setzero_si256());
        }
        let delta = _mm256_loadu_si256(g.signs.as_ptr().cast());
        let c = _mm256_maddubs_epi16(_mm256_set1_epi8(1), _mm256_sign_epi8(q, delta));
        (product, _mm256_madd_epi16(c, g.ls))
    }
}
/// The sums of two consecutive groups `ib`, `ib + 1`: products, delta corrections and the IQ1_S scalar term.
struct Iq1Pair {
    products: __m256i,
    corrections: __m256i,
    corr: i32,
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq1_pair(kind: i32, x: &[u8], y: &Q8K, ib: usize, scales: __m256i, idx: [__m256i; 2]) -> Iq1Pair {
    // SAFETY: this fn's target features cover the helpers and intrinsics called below.
    unsafe {
        let mut products = [_mm256_setzero_si256(); 2];
        let mut corrections = products;
        let mut corr = 0i32;
        for k in 0..2 {
            let group = ib + k;
            let g = if kind == 19 { iq1_group_s(x, y, group) } else { iq1_group_m(x, group, scales, idx[k]) };
            corr += g.corr;
            (products[k], corrections[k]) = iq1_group_terms(kind, y, group, &g);
        }
        Iq1Pair {
            products: _mm256_add_epi32(products[0], products[1]),
            corrections: _mm256_add_epi32(corrections[0], corrections[1]),
            corr,
        }
    }
}
/// The exact integer sums of one block (`[0]` grid products, `[1]` IQ1_M delta corrections) and the IQ1_S scalar term.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq1_block_sums(kind: i32, x: &[u8], y: &Q8K, scales: __m256i) -> ([__m256i; 2], i32) {
    // SAFETY: this fn's target features cover the helpers and intrinsics called below.
    unsafe {
        let mut sums = [_mm256_setzero_si256(); 2];
        let mut corr = 0i32;
        let mut idx1 = _mm256_set1_epi16(0x0100);
        let mut idx2 = _mm256_add_epi8(idx1, _mm256_set1_epi8(8));
        for ib in (0..8).step_by(2) {
            let pair = iq1_pair(kind, x, y, ib, scales, [idx1, idx2]);
            corr += pair.corr;
            sums[0] = _mm256_add_epi32(sums[0], pair.products);
            sums[1] = _mm256_add_epi32(sums[1], pair.corrections);
            idx1 = _mm256_add_epi8(idx1, _mm256_set1_epi8(2));
            idx2 = _mm256_add_epi8(idx2, _mm256_set1_epi8(2));
        }
        (sums, corr)
    }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn iq1(kind: i32, row: &[u8], ys: &[Q8K]) -> f32 {
    unsafe {
        let mut accum1 = _mm256_setzero_ps();
        let mut accum2 = accum1;
        let mut scalar = 0.0;
        let size = if kind == 19 { 50 } else { 56 };
        for (x, y) in row.chunks_exact(size).zip(ys) {
            let (d, scales) = iq1_block_scale(kind, x, y);
            let (sums, corr) = iq1_block_sums(kind, x, y, scales);
            let dv = _mm256_set1_ps(d);
            accum1 = _mm256_fmadd_ps(dv, _mm256_cvtepi32_ps(sums[0]), accum1);
            if kind == 19 {
                scalar += d * corr as f32;
            } else {
                accum2 = _mm256_fmadd_ps(dv, _mm256_cvtepi32_ps(sums[1]), accum2);
            }
        }
        if kind == 19 { hsum_ggml(accum1) + 0.125 * scalar } else { hsum_ggml(accum1) + 0.125 * hsum_ggml(accum2) }
    }
}
