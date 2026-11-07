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
/// TQ2_0 block: 2-bit trits of both 32-byte halves against the activation bytes, minus the bsums bias.
#[target_feature(enable = "avx2,f16c")]
unsafe fn tq2_sums(x: &[u8], y: &Q8K) -> __m256i {
    unsafe {
        let mut sums = [_mm256_setzero_si256(); 2];
        for j in [0, 32] {
            let mut q = [[0u8; 32]; 4];
            for k in 0..4 {
                for b in 0..32 {
                    q[k][b] = (x[j + b] >> (2 * k)) & 3;
                }
            }
            let mut p = [_mm256_setzero_si256(); 4];
            for k in 0..4 {
                p[k] = _mm256_maddubs_epi16(
                    _mm256_loadu_si256(q[k].as_ptr().cast()),
                    _mm256_loadu_si256(y.qs.as_ptr().add(j * 4 + k * 32).cast()),
                );
            }
            sums[0] = _mm256_add_epi16(sums[0], _mm256_add_epi16(p[0], p[1]));
            sums[1] = _mm256_add_epi16(sums[1], _mm256_add_epi16(p[2], p[3]));
        }
        _mm256_sub_epi16(_mm256_add_epi16(sums[0], sums[1]), _mm256_loadu_si256(y.bsums.as_ptr().cast()))
    }
}
/// The five 32-trit planes of the TQ1_0 main bytes (`x[..32]` times 3^k) against `y.qs[..160]`.
#[target_feature(enable = "avx2,f16c")]
unsafe fn tq1_main_products(x: &[u8], y: &Q8K, powers: &[u8; 5]) -> [__m256i; 5] {
    unsafe {
        let mut p = [_mm256_setzero_si256(); 5];
        for k in 0..5 {
            let mut q = [0u8; 32];
            for b in 0..32 {
                q[b] = trit(x[b].wrapping_mul(powers[k]));
            }
            p[k] = _mm256_maddubs_epi16(
                _mm256_loadu_si256(q.as_ptr().cast()),
                _mm256_loadu_si256(y.qs.as_ptr().add(k * 32).cast()),
            );
        }
        p
    }
}
/// Trits of tail plane `k` of a TQ1_0 block (`x[32..64]`): 16 bytes x 5 powers, then 4 bytes x 4 powers.
fn tq1_tail_trits(x: &[u8], k: usize, powers: &[u8; 5]) -> [u8; 32] {
    let mut q = [0u8; 32];
    for b in 0..32 {
        let group = k * 2 + b / 16;
        let v = if group < 5 {
            x[32 + b % 16].wrapping_mul(powers[group])
        } else {
            x[48 + b % 4].wrapping_mul(powers[(b % 16) / 4])
        };
        q[b] = trit(v);
    }
    q
}
/// TQ1_0 block: main and tail trit planes against the activation bytes, minus the bsums bias.
#[target_feature(enable = "avx2,f16c")]
unsafe fn tq1_sums(x: &[u8], y: &Q8K) -> __m256i {
    unsafe {
        let powers = [1u8, 3, 9, 27, 81];
        let mut sums = [_mm256_setzero_si256(); 3];
        let p = tq1_main_products(x, y, &powers);
        sums[0] = _mm256_add_epi16(sums[0], _mm256_add_epi16(p[0], p[1]));
        sums[1] = _mm256_add_epi16(sums[1], _mm256_add_epi16(p[2], p[3]));
        sums[2] = _mm256_add_epi16(sums[2], p[4]);
        for k in 0..3 {
            let q = tq1_tail_trits(x, k, &powers);
            let p = _mm256_maddubs_epi16(
                _mm256_loadu_si256(q.as_ptr().cast()),
                _mm256_loadu_si256(y.qs.as_ptr().add(160 + k * 32).cast()),
            );
            sums[k] = _mm256_add_epi16(sums[k], p);
        }
        sums[0] = _mm256_sub_epi16(sums[0], _mm256_loadu_si256(y.bsums.as_ptr().cast()));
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
/// IQ1 block scale `d` (times the activation scale) and, for IQ1_M, the per-group 3-bit scales as 16-bit lanes.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq1_block_scale(kind: i32, x: &[u8], y: &Q8K) -> (f32, __m256i) {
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
/// IQ1_S group: grid product against the activation bytes; adds the delta correction term to `corr`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq1s_group(x: &[u8], y: &Q8K, group: usize, corr: &mut i32) -> __m256i {
    unsafe {
        let mut grid = [0u64; 4];
        let h = u16::from_le_bytes([x[34 + group * 2], x[35 + group * 2]]);
        for j in 0..4 {
            let high = match j {
                0 => (h << 8) & 0x700,
                1 => (h << 5) & 0x700,
                2 => (h << 2) & 0x700,
                _ => (h >> 1) & 0x700,
            };
            grid[j] = GRID[x[2 + group * 4 + j] as usize | high as usize];
        }
        let ls = _mm256_set1_epi16((2 * ((h >> 12) & 7) + 1) as i16);
        *corr += (y.bsums[group * 2] as i32 + y.bsums[group * 2 + 1] as i32)
            * if h & 0x8000 != 0 { -1 } else { 1 }
            * (2 * ((h >> 12) & 7) + 1) as i32;
        let q = _mm256_loadu_si256(y.qs.as_ptr().add(group * 32).cast());
        _mm256_madd_epi16(signed_pairs(_mm256_loadu_si256(grid.as_ptr().cast()), q), ls)
    }
}
/// IQ1_M group with scale lanes `ls`: the grid product and the delta correction.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq1m_group(x: &[u8], y: &Q8K, group: usize, ls: __m256i) -> (__m256i, __m256i) {
    unsafe {
        let mut grid = [0u64; 4];
        let mut signs = [1i8; 32];
        for j in 0..4 {
            let h = x[32 + group * 2 + j / 2];
            let hi = if j % 2 == 0 { ((h as u16) << 8) & 0x700 } else { ((h as u16) << 4) & 0x700 };
            grid[j] = GRID[x[group * 4 + j] as usize | hi as usize];
            for v in &mut signs[j * 8..j * 8 + 8] {
                *v = if h & (if j % 2 == 0 { 8 } else { 128 }) != 0 { -1 } else { 1 };
            }
        }
        let q = _mm256_loadu_si256(y.qs.as_ptr().add(group * 32).cast());
        let g = _mm256_loadu_si256(grid.as_ptr().cast());
        let delta = _mm256_loadu_si256(signs.as_ptr().cast());
        let c = _mm256_maddubs_epi16(_mm256_set1_epi8(1), _mm256_sign_epi8(q, delta));
        (_mm256_madd_epi16(signed_pairs(g, q), ls), _mm256_madd_epi16(c, ls))
    }
}
/// One IQ1 group: its product against the activations and (IQ1_M with delta) the correction, both zero otherwise.
/// `ls_index` selects the group's scale lanes of `scales` (IQ1_M).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq1_group(
    kind: i32,
    (x, y): (&[u8], &Q8K),
    group: usize,
    (scales, ls_index): (__m256i, __m256i),
    corr: &mut i32,
) -> (__m256i, __m256i) {
    unsafe {
        let zero = _mm256_setzero_si256();
        if kind == 19 {
            return (iq1s_group(x, y, group, corr), zero);
        }
        let (product, correction) = iq1m_group(x, y, group, _mm256_shuffle_epi8(scales, ls_index));
        (product, if kind == 29 { correction } else { zero })
    }
}
/// The grid-product and correction sums of one IQ1 block (`corr` accumulates the IQ1_S scalar correction).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq1_block_sums(kind: i32, x: &[u8], y: &Q8K, scales: __m256i, corr: &mut i32) -> [__m256i; 2] {
    unsafe {
        let mut sums = [_mm256_setzero_si256(); 2];
        let mut idx1 = _mm256_set1_epi16(0x0100);
        let mut idx2 = _mm256_add_epi8(idx1, _mm256_set1_epi8(8));
        for ib in (0..8).step_by(2) {
            let mut products = [_mm256_setzero_si256(); 2];
            let mut corrections = products;
            for k in 0..2 {
                let ls_index = if k == 0 { idx1 } else { idx2 };
                (products[k], corrections[k]) = iq1_group(kind, (x, y), ib + k, (scales, ls_index), corr);
            }
            sums[0] = _mm256_add_epi32(sums[0], _mm256_add_epi32(products[0], products[1]));
            sums[1] = _mm256_add_epi32(sums[1], _mm256_add_epi32(corrections[0], corrections[1]));
            idx1 = _mm256_add_epi8(idx1, _mm256_set1_epi8(2));
            idx2 = _mm256_add_epi8(idx2, _mm256_set1_epi8(2));
        }
        sums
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
            let mut corr = 0i32;
            let (d, scales) = iq1_block_scale(kind, x, y);
            let sums = iq1_block_sums(kind, x, y, scales, &mut corr);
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
