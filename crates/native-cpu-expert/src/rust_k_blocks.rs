//! Pinned ggml x86 AVX2 Q2_K/Q3_K/Q5_K/Q6_K row dot sequences.
//! Only integer operand unpack is scalarized; vector lane grouping and every
//! float FMA/correction/reduction follow the pinned AVX2 branch.
use super::rust_simd::{half, hsum_ggml};
use super::rust_types::Q8K;
use std::arch::x86_64::*;
// Bounds: `dot` asserts row.len()==ys.len()*block; all row bytes are read through safe indexing, and the only raw loads
// are 32-byte reads of local [i16;16]/[u8;256]/[i8;256] arrays at offsets <= 224 and of y.bsums ([i16;16]). Gate:
// avx2_ok().
fn h(x: &[u8], p: usize) -> f32 {
    /* SAFETY: private; reached only from `dot`, whose entry gate proved F16C. */
    unsafe { half(u16::from_le_bytes([x[p], x[p + 1]])) }
}
fn six_scales(x: &[u8]) -> [i16; 16] {
    let a = u32::from_le_bytes(x[..4].try_into().unwrap());
    let b = u32::from_le_bytes(x[4..8].try_into().unwrap());
    let c = u32::from_le_bytes(x[8..12].try_into().unwrap());
    let u = [
        (a & 0x0f0f0f0f) | ((c & 0x03030303) << 4),
        (b & 0x0f0f0f0f) | (((c >> 2) & 0x03030303) << 4),
        ((a >> 4) & 0x0f0f0f0f) | (((c >> 4) & 0x03030303) << 4),
        ((b >> 4) & 0x0f0f0f0f) | (((c >> 6) & 0x03030303) << 4),
    ];
    std::array::from_fn(|i| ((u[i / 4] >> (i % 4 * 8)) as u8 as i16) - 32)
}
fn k4(x: &[u8]) -> ([i16; 8], [i16; 8]) {
    let s =
        std::array::from_fn(
            |j| if j < 4 { (x[j] & 63) as i16 } else { ((x[j + 4] & 15) | ((x[j - 4] >> 6) << 4)) as i16 },
        );
    let m =
        std::array::from_fn(
            |j| if j < 4 { (x[j + 4] & 63) as i16 } else { ((x[j + 4] >> 4) | ((x[j] >> 6) << 4)) as i16 },
        );
    (s, m)
}
#[target_feature(enable = "avx2")]
unsafe fn pair_scale(a: i16, b: i16) -> __m256i {
    _mm256_setr_epi16(a, a, a, a, a, a, a, a, b, b, b, b, b, b, b, b)
}
#[target_feature(enable = "avx2")]
unsafe fn product(q: &[u8], high: Option<&[u8]>, y: &[i8], scales: __m256i) -> __m256i {
    unsafe {
        let p = _mm256_maddubs_epi16(_mm256_loadu_si256(q.as_ptr().cast()), _mm256_loadu_si256(y.as_ptr().cast()));
        let p = if let Some(hi) = high {
            _mm256_sub_epi16(
                p,
                _mm256_maddubs_epi16(_mm256_loadu_si256(hi.as_ptr().cast()), _mm256_loadu_si256(y.as_ptr().cast())),
            )
        } else {
            p
        };
        _mm256_madd_epi16(scales, p)
    }
}
/// Encoded bytes of one super-block of `kind` (10 Q2_K, 11 Q3_K, 13 Q5_K, 14 Q6_K).
fn block_size(kind: i32) -> usize {
    match kind {
        10 => 84,
        11 => 110,
        13 => 176,
        14 => 210,
        _ => unreachable!(),
    }
}
/// Q2_K block: unpack the 2-bit quants into `q`, fold the mins into `acc`; returns the scales and the block scale.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn decode_q2(x: &[u8], y: &Q8K, q: &mut [u8; 256], acc: &mut __m256) -> ([i16; 16], f32) {
    unsafe {
        for j in 0..256 {
            q[j] = (x[16 + (j / 128) * 32 + j % 32] >> ((j % 128 / 32) * 2)) & 3;
        }
        let sc = std::array::from_fn(|j| (x[j] & 15) as i16);
        let min: [i16; 16] = std::array::from_fn(|j| (x[j] >> 4) as i16);
        let prod =
            _mm256_madd_epi16(_mm256_loadu_si256(min.as_ptr().cast()), _mm256_loadu_si256(y.bsums.as_ptr().cast()));
        let dm = -y.d * h(x, 82);
        *acc = _mm256_fmadd_ps(_mm256_set1_ps(dm), _mm256_cvtepi32_ps(prod), *acc);
        (sc, y.d * h(x, 80))
    }
}
/// Q3_K block: unpack the low 2 bits into `q` and the high-bit correction into `hi`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn decode_q3(x: &[u8], y: &Q8K, q: &mut [u8; 256], hi: &mut [u8; 256]) -> ([i16; 16], f32) {
    for j in 0..256 {
        q[j] = (x[32 + (j / 128) * 32 + j % 32] >> ((j % 128 / 32) * 2)) & 3;
        hi[j] = if x[j % 32] & (1 << (j / 32)) == 0 { 4 } else { 0 };
    }
    (six_scales(&x[96..108]), y.d * h(x, 108))
}
/// Q5_K block: unpack the 5-bit quants into `q`, add the mins term to `mins_sum`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn decode_q5(x: &[u8], y: &Q8K, q: &mut [u8; 256], mins_sum: &mut f32) -> ([i16; 16], f32) {
    unsafe {
        let (s, m) = k4(&x[4..16]);
        for j in 0..256 {
            let chunk = j / 32;
            q[j] = (x[48 + (chunk / 2) * 32 + j % 32] >> ((chunk % 2) * 4)) & 15;
            q[j] += ((x[16 + j % 32] >> chunk) & 1) << 4;
        }
        let mins = _mm_setr_epi16(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]);
        let b = _mm256_loadu_si256(y.bsums.as_ptr().cast());
        let b = _mm_hadd_epi16(_mm256_extracti128_si256::<0>(b), _mm256_extracti128_si256::<1>(b));
        let prod = _mm_madd_epi16(mins, b);
        let hs = _mm_hadd_epi32(_mm_hadd_epi32(prod, _mm_setzero_si128()), _mm_setzero_si128());
        *mins_sum += (-y.d * h(x, 2)) * _mm_extract_epi32::<0>(hs) as f32;
        (std::array::from_fn(|j| s[j / 2]), y.d * h(x, 0))
    }
}
/// Q6_K block: unpack the 6-bit quants into `q`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn decode_q6(x: &[u8], y: &Q8K, q: &mut [u8; 256]) -> ([i16; 16], f32) {
    for j in 0..256 {
        let chunk = j % 128 / 32;
        q[j] = ((x[j / 128 * 64 + if chunk == 1 || chunk == 3 { 32 } else { 0 } + j % 32]
            >> (if chunk >= 2 { 4 } else { 0 }))
            & 15)
            | (((x[128 + j / 128 * 32 + j % 32] >> (chunk * 2)) & 3) << 4);
    }
    (std::array::from_fn(|j| x[192 + j] as i8 as i16), y.d * h(x, 208))
}
/// The unpacked quants of one block and, for Q3_K, the high bits that go with them.
#[derive(Clone, Copy)]
struct BlockQuants<'a> {
    q: &'a [u8; 256],
    hi: &'a [u8; 256],
}
/// The four 32-lane products of one 128-quant group starting at `at`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn group_products(kind: i32, quants: BlockQuants, y: &Q8K, sc: &[i16; 16], at: usize) -> [__m256i; 4] {
    let BlockQuants { q, hi } = quants;
    unsafe {
        let mut p = [_mm256_setzero_si256(); 4];
        for j in 0..4 {
            let offset = at + j * 32;
            p[j] = product(
                &q[offset..],
                if kind == 11 { Some(&hi[offset..]) } else { None },
                &y.qs[offset..],
                pair_scale(sc[offset / 16], sc[offset / 16 + 1]),
            );
        }
        p
    }
}
/// Integer dot of one block: both groups folded into `sum` (Q6_K pairs the adds differently), minus the Q6_K bias.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn block_sum(kind: i32, q: &[u8; 256], hi: &[u8; 256], y: &Q8K, sc: &[i16; 16]) -> __m256i {
    unsafe {
        let mut sum = _mm256_setzero_si256();
        for group in 0..2 {
            let p = group_products(kind, BlockQuants { q, hi }, y, sc, group * 128);
            if kind == 14 {
                sum = _mm256_add_epi32(sum, _mm256_add_epi32(p[0], p[1]));
                sum = _mm256_add_epi32(sum, _mm256_add_epi32(p[2], p[3]));
            } else {
                sum =
                    _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_add_epi32(p[0], p[1]), _mm256_add_epi32(p[2], p[3])));
            }
        }
        if kind == 14 {
            let sub = _mm256_slli_epi32::<5>(_mm256_madd_epi16(
                _mm256_loadu_si256(y.bsums.as_ptr().cast()),
                _mm256_loadu_si256(sc.as_ptr().cast()),
            ));
            sum = _mm256_sub_epi32(sum, sub);
        }
        sum
    }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot(kind: i32, row: &[u8], ys: &[Q8K]) -> f32 {
    unsafe {
        let size = block_size(kind);
        assert_eq!(row.len(), ys.len() * size);
        let mut acc = _mm256_setzero_ps();
        let mut mins_sum = 0.0f32;
        for (x, y) in row.chunks_exact(size).zip(ys) {
            let mut q = [0u8; 256];
            let mut hi = [0u8; 256];
            let (sc, d) = match kind {
                10 => decode_q2(x, y, &mut q, &mut acc),
                11 => decode_q3(x, y, &mut q, &mut hi),
                13 => decode_q5(x, y, &mut q, &mut mins_sum),
                14 => decode_q6(x, y, &mut q),
                _ => unreachable!(),
            };
            let sum = block_sum(kind, &q, &hi, y, &sc);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum), acc);
        }
        let total = hsum_ggml(acc);
        if kind == 13 { total + mins_sum } else { total }
    }
}
