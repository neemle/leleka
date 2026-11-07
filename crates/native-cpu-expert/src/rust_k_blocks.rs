//! Pinned ggml x86 AVX2 Q2_K/Q3_K/Q5_K/Q6_K row dot sequences.
//! Only integer operand unpack is scalarized; vector lane grouping and every
//! float FMA/correction/reduction follow the pinned AVX2 branch.
use super::rust_simd::{half, hsum_ggml};
use super::rust_types::Q8K;
use std::arch::x86_64::*;
// Bounds: `dot` asserts row.len()==ys.len()*block; all row bytes are read through safe indexing, and the only raw loads
// are 32-byte reads of local [i16;16]/[u8;256]/[i8;256] arrays at offsets <= 224 and of y.bsums ([i16;16]).
// Gate: avx2_ok().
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
/// The scalar-unpacked operands of one block: 8-bit quants, the Q3_K high-bit correction, the 16 sub-block scales
/// and the block scale already multiplied by the activation scale.
struct Unpacked {
    q: [u8; 256],
    hi: [u8; 256],
    sc: [i16; 16],
    d: f32,
}
fn block_bytes(kind: i32) -> usize {
    match kind {
        10 => 84,
        11 => 110,
        13 => 176,
        14 => 210,
        _ => unreachable!(),
    }
}
#[inline]
fn unpack_q2k(x: &[u8], y: &Q8K) -> Unpacked {
    let mut q = [0u8; 256];
    for j in 0..256 {
        q[j] = (x[16 + (j / 128) * 32 + j % 32] >> ((j % 128 / 32) * 2)) & 3;
    }
    Unpacked { q, hi: [0u8; 256], sc: std::array::from_fn(|j| (x[j] & 15) as i16), d: y.d * h(x, 80) }
}
#[inline]
fn unpack_q3k(x: &[u8], y: &Q8K) -> Unpacked {
    let mut q = [0u8; 256];
    let mut hi = [0u8; 256];
    for j in 0..256 {
        q[j] = (x[32 + (j / 128) * 32 + j % 32] >> ((j % 128 / 32) * 2)) & 3;
        hi[j] = if x[j % 32] & (1 << (j / 32)) == 0 { 4 } else { 0 };
    }
    Unpacked { q, hi, sc: six_scales(&x[96..108]), d: y.d * h(x, 108) }
}
#[inline]
fn unpack_q5k(x: &[u8], y: &Q8K) -> Unpacked {
    let (s, _) = k4(&x[4..16]);
    let mut q = [0u8; 256];
    for j in 0..256 {
        let chunk = j / 32;
        q[j] = (x[48 + (chunk / 2) * 32 + j % 32] >> ((chunk % 2) * 4)) & 15;
        q[j] += ((x[16 + j % 32] >> chunk) & 1) << 4;
    }
    Unpacked { q, hi: [0u8; 256], sc: std::array::from_fn(|j| s[j / 2]), d: y.d * h(x, 0) }
}
#[inline]
fn unpack_q6k(x: &[u8], y: &Q8K) -> Unpacked {
    let mut q = [0u8; 256];
    for j in 0..256 {
        let chunk = j % 128 / 32;
        q[j] = ((x[j / 128 * 64 + if chunk == 1 || chunk == 3 { 32 } else { 0 } + j % 32]
            >> (if chunk >= 2 { 4 } else { 0 }))
            & 15)
            | (((x[128 + j / 128 * 32 + j % 32] >> (chunk * 2)) & 3) << 4);
    }
    Unpacked { q, hi: [0u8; 256], sc: std::array::from_fn(|j| x[192 + j] as i8 as i16), d: y.d * h(x, 208) }
}
#[inline]
fn unpack(kind: i32, x: &[u8], y: &Q8K) -> Unpacked {
    match kind {
        10 => unpack_q2k(x, y),
        11 => unpack_q3k(x, y),
        13 => unpack_q5k(x, y),
        14 => unpack_q6k(x, y),
        _ => unreachable!(),
    }
}
/// Q2_K: the accumulator with the block's min correction `-d_y * dmin * sum(min * bsums)` fused into it.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn add_q2k_mins(x: &[u8], y: &Q8K, acc: __m256) -> __m256 {
    let min: [i16; 16] = std::array::from_fn(|j| (x[j] >> 4) as i16);
    // SAFETY: `min` is 16 i16 (32 bytes) and `y.bsums` is [i16; 16], both fully read by the 32-byte loads.
    let prod = unsafe {
        _mm256_madd_epi16(_mm256_loadu_si256(min.as_ptr().cast()), _mm256_loadu_si256(y.bsums.as_ptr().cast()))
    };
    let dm = -y.d * h(x, 82);
    _mm256_fmadd_ps(_mm256_set1_ps(dm), _mm256_cvtepi32_ps(prod), acc)
}
/// Q5_K: the block's min correction `-d_y * dmin * sum(min * bsums)` as a float term (added to a separate sum).
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q5k_mins_term(x: &[u8], y: &Q8K) -> f32 {
    let (_, m) = k4(&x[4..16]);
    let mins = _mm_setr_epi16(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]);
    // SAFETY: `y.bsums` is [i16; 16], fully read by the 32-byte load.
    let b = unsafe { _mm256_loadu_si256(y.bsums.as_ptr().cast()) };
    let b = _mm_hadd_epi16(_mm256_extracti128_si256::<0>(b), _mm256_extracti128_si256::<1>(b));
    let prod = _mm_madd_epi16(mins, b);
    let hs = _mm_hadd_epi32(_mm_hadd_epi32(prod, _mm_setzero_si128()), _mm_setzero_si128());
    (-y.d * h(x, 2)) * _mm_extract_epi32::<0>(hs) as f32
}
/// The four 32-lane integer products of the 128 values starting at `at`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn group_products(kind: i32, u: &Unpacked, y: &Q8K, at: usize) -> [__m256i; 4] {
    // SAFETY: this fn's target features cover the intrinsics and helpers below; the loads follow the Bounds note above.
    unsafe {
        let mut p = [_mm256_setzero_si256(); 4];
        for j in 0..4 {
            let offset = at + j * 32;
            p[j] = product(
                &u.q[offset..],
                if kind == 11 { Some(&u.hi[offset..]) } else { None },
                &y.qs[offset..],
                pair_scale(u.sc[offset / 16], u.sc[offset / 16 + 1]),
            );
        }
        p
    }
}
/// `sum` plus the four products of one group (Q6_K adds them as two pairs, the others as one balanced tree).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn add_group(kind: i32, sum: __m256i, p: &[__m256i; 4]) -> __m256i {
    if kind == 14 {
        let sum = _mm256_add_epi32(sum, _mm256_add_epi32(p[0], p[1]));
        _mm256_add_epi32(sum, _mm256_add_epi32(p[2], p[3]))
    } else {
        _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_add_epi32(p[0], p[1]), _mm256_add_epi32(p[2], p[3])))
    }
}
/// Q6_K: the `32 * sum(scale * bsums)` offset that the unsigned quants carry.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q6k_offset(y: &Q8K, sc: &[i16; 16]) -> __m256i {
    // SAFETY: `y.bsums` and `sc` are [i16; 16], both fully read by the 32-byte loads.
    unsafe {
        _mm256_slli_epi32::<5>(_mm256_madd_epi16(
            _mm256_loadu_si256(y.bsums.as_ptr().cast()),
            _mm256_loadu_si256(sc.as_ptr().cast()),
        ))
    }
}
/// The exact i32 sum of one block's scaled products.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sum_block(kind: i32, u: &Unpacked, y: &Q8K) -> __m256i {
    // SAFETY: this fn's target features cover the intrinsics and helpers below; the loads follow the Bounds note above.
    unsafe {
        let mut sum = _mm256_setzero_si256();
        for group in 0..2 {
            let p = group_products(kind, u, y, group * 128);
            sum = add_group(kind, sum, &p);
        }
        if kind == 14 {
            sum = _mm256_sub_epi32(sum, q6k_offset(y, &u.sc));
        }
        sum
    }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot(kind: i32, row: &[u8], ys: &[Q8K]) -> f32 {
    unsafe {
        let size = block_bytes(kind);
        assert_eq!(row.len(), ys.len() * size);
        let mut acc = _mm256_setzero_ps();
        let mut mins_sum = 0.0f32;
        for (x, y) in row.chunks_exact(size).zip(ys) {
            let u = unpack(kind, x, y);
            if kind == 10 {
                acc = add_q2k_mins(x, y, acc);
            }
            if kind == 13 {
                mins_sum += q5k_mins_term(x, y);
            }
            let sum = sum_block(kind, &u, y);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(u.d), _mm256_cvtepi32_ps(sum), acc);
        }
        let total = hsum_ggml(acc);
        if kind == 13 { total + mins_sum } else { total }
    }
}
