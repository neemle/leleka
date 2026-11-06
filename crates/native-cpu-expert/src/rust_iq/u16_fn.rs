//! Moved out of the parent module by STRA-338: fn u16, fn u32, fn format_bytes, fn factor, fn decode, fn decoded ....

#[allow(unused_imports)]
use super::*;

// Bounds: `row` is walked with chunks_exact/checked slicing and every activation block is safe-indexed (`y[i]`), so a
// short operand panics instead of reading past it. The raw loads are 32/64 bytes at 64*j+32*h (j<4,h<2) of a 256-byte
// Q8K.qs, 16 bytes inside a block (<= block size), and the only data-dependent address is the optional gather:
// idx <= 255 into IQ3XXS_GRID[u32;256] and idx <= 511 into IQ3S_GRID[u32;512]. Gate: avx2_ok() / avx512_ok()+dq_ok().
pub(super) fn u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
pub(super) fn u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
pub(in super::super) fn format_bytes(t: i32) -> usize {
    match t {
        16 => 66,
        17 => 74,
        18 => 98,
        21 => 110,
        22 => 82,
        23 => 136,
        _ => unreachable!(),
    }
}
pub(super) fn factor(t: i32) -> f32 {
    match t {
        16 | 17 | 22 => 0.125,
        18 => 0.25,
        21 | 23 => 1.0,
        _ => unreachable!(),
    }
}
/// One decoded 32-value half: magnitude bytes, literal sign word, and the integer scale of each 16-value quarter.
type HalfParts = ([u8; 32], u32, i16, i16);
// Whole 32-value half: magnitude bytes, literal signs and 16-value integer scales.
#[inline(always)]
pub(super) fn decode(t: i32, b: &[u8], j: usize, h: usize) -> ([u8; 32], u32, [i16; 16]) {
    let (g, signs, s0, s1) = match t {
        16 => decode_iq2xxs(b, j, h),
        17 => decode_iq2xs(b, j, h),
        22 => decode_iq2s(b, j, h),
        18 => decode_iq3xxs(b, j, h),
        21 => decode_iq3s(b, j, h),
        23 => decode_iq4xs(b, j, h),
        _ => unreachable!(),
    };
    let mut sc = [s0; 16];
    sc[8..].fill(s1);
    (g, signs, sc)
}
#[inline(always)]
fn decode_iq2xxs(b: &[u8], j: usize, h: usize) -> HalfParts {
    let mut g = [0u8; 32];
    let mut signs = 0u32;
    let a = u32(b, 2 + 16 * j + 8 * h);
    let w = u32(b, 6 + 16 * j + 8 * h);
    for l in 0..4 {
        g[l * 8..l * 8 + 8].copy_from_slice(&IQ2XXS_GRID[((a >> (8 * l)) & 255) as usize].to_le_bytes());
        signs |= (KSIGNS_IQ2XS[((w >> (7 * l)) & 127) as usize] as u32) << (8 * l);
    }
    let s = 2 * (w >> 28) as i16 + 1;
    (g, signs, s, s)
}
#[inline(always)]
fn decode_iq2xs(b: &[u8], j: usize, h: usize) -> HalfParts {
    let mut g = [0u8; 32];
    let mut signs = 0u32;
    for l in 0..4 {
        let v = u16(b, 2 + 16 * j + 8 * h + 2 * l);
        g[l * 8..l * 8 + 8].copy_from_slice(&IQ2XS_GRID[(v & 511) as usize].to_le_bytes());
        signs |= (KSIGNS_IQ2XS[(v >> 9) as usize] as u32) << (8 * l);
    }
    let s = b[66 + 2 * j + h];
    (g, signs, 2 * (s & 15) as i16 + 1, 2 * (s >> 4) as i16 + 1)
}
#[inline(always)]
fn decode_iq2s(b: &[u8], j: usize, h: usize) -> HalfParts {
    let mut g = [0u8; 32];
    let q = &b[2 + 8 * j + 4 * h..];
    let high = b[66 + 2 * j + h] as usize;
    for l in 0..4 {
        let idx = q[l] as usize | ((high << (8 - 2 * l)) & 0x300);
        g[l * 8..l * 8 + 8].copy_from_slice(&IQ2S_GRID[idx].to_le_bytes());
    }
    let signs = u32(b, 34 + 8 * j + 4 * h);
    let s = b[74 + 2 * j + h];
    (g, signs, 2 * (s & 15) as i16 + 1, 2 * (s >> 4) as i16 + 1)
}
#[inline(always)]
fn decode_iq3xxs(b: &[u8], j: usize, h: usize) -> HalfParts {
    let mut g = [0u8; 32];
    let mut signs = 0u32;
    let q = &b[2 + 16 * j + 8 * h..];
    for l in 0..8 {
        g[l * 4..l * 4 + 4].copy_from_slice(&IQ3XXS_GRID[q[l] as usize].to_le_bytes());
    }
    let w = u32(b, 66 + 8 * j + 4 * h);
    for l in 0..4 {
        signs |= (KSIGNS_IQ2XS[((w >> (7 * l)) & 127) as usize] as u32) << (8 * l);
    }
    let s0 = 2 * (w >> 28) as i16 + 1;
    (g, signs, s0, s0)
}
#[inline(always)]
fn decode_iq3s(b: &[u8], j: usize, h: usize) -> HalfParts {
    let mut g = [0u8; 32];
    let q = &b[2 + 16 * j + 8 * h..];
    let high = b[66 + 2 * j + h] as usize;
    for l in 0..8 {
        let idx = q[l] as usize | (((high >> l) & 1) << 8);
        g[l * 4..l * 4 + 4].copy_from_slice(&IQ3S_GRID[idx].to_le_bytes());
    }
    let signs = u32(b, 74 + 8 * j + 4 * h);
    let s = b[106 + j];
    let s0 = 2 * (if h == 0 { s & 15 } else { s >> 4 }) as i16 + 1;
    (g, signs, s0, s0)
}
// IQ4_XS (AVX2 multi-token tree only, STRA-324): iq_avx2.cpp Fmt32<23>::decode. `g` = |kvalues|, the sign bit =
// (kvalue<0) (no kvalue is 0), scale = the signed 6-bit sub-block scale ls-32 of sub-block 2j+h.
#[inline(always)]
fn decode_iq4xs(b: &[u8], j: usize, h: usize) -> HalfParts {
    let mut g = [0u8; 32];
    let mut signs = 0u32;
    let hh = 2 * j + h;
    let bits = &b[8 + 16 * hh..8 + 16 * hh + 16];
    for l in 0..16 {
        let lo = KVALUES_IQ4NL[(bits[l] & 15) as usize];
        let hi = KVALUES_IQ4NL[(bits[l] >> 4) as usize];
        g[l] = lo.unsigned_abs();
        g[16 + l] = hi.unsigned_abs();
        if lo < 0 {
            signs |= 1 << l;
        }
        if hi < 0 {
            signs |= 1 << (16 + l);
        }
    }
    let ls = ((b[4 + (hh >> 1)] >> (4 * (hh & 1))) & 15) as i16 | ((((u16(b, 2) >> (2 * hh)) & 3) as i16) << 4);
    let s0 = ls - 32;
    (g, signs, s0, s0)
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn decoded(t: i32, b: &[u8], j: usize, h: usize) -> (__m256i, __m256i, __m256i) {
    unsafe {
        let (g, s, sc) = decode(t, b, j, h);
        (_mm256_loadu_si256(g.as_ptr().cast()), signs32(s), _mm256_loadu_si256(sc.as_ptr().cast()))
    }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(in super::super) unsafe fn dot_multi256(t: i32, row: &[u8], ys: &[&[Q8K]], out: &mut [f32]) {
    unsafe {
        assert!(ys.len() <= 8 && ys.len() == out.len());
        let nb = ys[0].len();
        assert_eq!(row.len(), nb * format_bytes(t));
        let mut accf = [_mm256_setzero_ps(); 8];
        for i in 0..nb {
            let b = &row[i * format_bytes(t)..][..format_bytes(t)];
            prefetch(b.as_ptr());
            let ai = sum_block256(t, b, ys, i);
            let dx = half(u16(b, 0)) * factor(t);
            for (k, y) in ys.iter().enumerate() {
                accf[k] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[i].d), _mm256_cvtepi32_ps(ai[k]), accf[k]);
            }
        }
        for (k, r) in out.iter_mut().enumerate() {
            *r = hsum_original(accf[k]);
        }
    }
}
/// The exact i32 accumulators of one weight block `b` against block `i` of every token's activation row.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn sum_block256(t: i32, b: &[u8], ys: &[&[Q8K]], i: usize) -> [__m256i; 8] {
    // SAFETY: this fn's target features cover the intrinsics and helpers below; the loads follow the Bounds note above.
    unsafe {
        let mut ai = [_mm256_setzero_si256(); 8];
        for j in 0..4 {
            for h in 0..2 {
                let (g, sgn, sc) = decoded(t, b, j, h);
                for (k, y) in ys.iter().enumerate() {
                    let v = _mm256_loadu_si256(y[i].qs.as_ptr().add(64 * j + 32 * h).cast());
                    let sy = _mm256_sign_epi8(v, sgn);
                    ai[k] = _mm256_add_epi32(ai[k], _mm256_madd_epi16(_mm256_maddubs_epi16(g, sy), sc));
                }
            }
        }
        ai
    }
}
/// The multi-token IQ kernel, specialised on the format and the token count (iq_avx512.cpp templates its
/// `row_dot<TY, NT>` the same way): the same operations in the same order per token, so the same bits.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
pub(in super::super) unsafe fn dot_multi512(t: i32, row: &[u8], ys: &[&[Q8K]], out: &mut [f32]) {
    unsafe {
        match t {
            16 => dot_multi512_by_tokens::<16>(row, ys, out),
            17 => dot_multi512_by_tokens::<17>(row, ys, out),
            18 => dot_multi512_by_tokens::<18>(row, ys, out),
            21 => dot_multi512_by_tokens::<21>(row, ys, out),
            22 => dot_multi512_by_tokens::<22>(row, ys, out),
            _ => unreachable!(),
        }
    }
}
/// `dot_multi512` of one format: the token count (1..=8) picks the monomorphised kernel.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
unsafe fn dot_multi512_by_tokens<const T: i32>(row: &[u8], ys: &[&[Q8K]], out: &mut [f32]) {
    // SAFETY: this fn's target features cover the intrinsics and helpers below; the loads follow the Bounds note above.
    unsafe {
        match ys.len() {
            1 => dot_multi512_tn::<T, 1>(row, ys, out),
            2 => dot_multi512_tn::<T, 2>(row, ys, out),
            3 => dot_multi512_tn::<T, 3>(row, ys, out),
            4 => dot_multi512_tn::<T, 4>(row, ys, out),
            5 => dot_multi512_tn::<T, 5>(row, ys, out),
            6 => dot_multi512_tn::<T, 6>(row, ys, out),
            7 => dot_multi512_tn::<T, 7>(row, ys, out),
            8 => dot_multi512_tn::<T, 8>(row, ys, out),
            _ => panic!("dot_multi512: 1..=8 tokens"),
        }
    }
}
/// `LELEKA_IQ_MULTI=register` (opt-in, measured SLOWER on the 9950X3D: 2 tokens 36.2 against 29.4 us of gate/up drain
/// per expert in `cpu_service_bench`, runs/cpu-service2 bench out-b) builds the multi-token AVX-512 IQ3 halves in
/// registers; the default keeps the stack arrays.
pub(super) fn iq3_multi_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LELEKA_IQ_MULTI").as_deref() == Ok("register"))
}
/// One 32-weight half of an IQ3_S (21) / IQ3_XXS (18) block in a register: the eight grid words (lane l = word l,
/// `decode`'s bytes 4l..4l+4), the sign word `decode` returns and its (uniform) 16-bit scale.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn iq3_half<const T: i32>(b: &[u8], j: usize, h: usize) -> (__m256i, u32, i16) {
    let q = &b[2 + 16 * j + 8 * h..2 + 16 * j + 8 * h + 8];
    if T == 21 {
        let high = b[66 + 2 * j + h] as usize;
        let w = |l: usize| IQ3S_GRID[q[l] as usize | (((high >> l) & 1) << 8)] as i32;
        let sv = b[106 + j];
        (
            _mm256_setr_epi32(w(0), w(1), w(2), w(3), w(4), w(5), w(6), w(7)),
            u32(b, 74 + 8 * j + 4 * h),
            2 * (if h == 0 { sv & 15 } else { sv >> 4 }) as i16 + 1,
        )
    } else {
        let w = |l: usize| IQ3XXS_GRID[q[l] as usize] as i32;
        let ws = u32(b, 66 + 8 * j + 4 * h);
        let mut signs = 0u32;
        for l in 0..4 {
            signs |= (KSIGNS_IQ2XS[((ws >> (7 * l)) & 127) as usize] as u32) << (8 * l);
        }
        (_mm256_setr_epi32(w(0), w(1), w(2), w(3), w(4), w(5), w(6), w(7)), signs, 2 * (ws >> 28) as i16 + 1)
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vnni,avx2,fma,f16c")]
pub(super) unsafe fn dot_multi512_tn<const T: i32, const N: usize>(row: &[u8], ys: &[&[Q8K]], out: &mut [f32]) {
    unsafe { dot_multi512_impl::<T, N>(row, ys, out, iq3_multi_fast()) }
}
