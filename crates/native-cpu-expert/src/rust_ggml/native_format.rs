//! NativeFormat (a gate/up plus down kind pair with its blob layout and shape checks) and the AVX2 row dot
//! kernels against Q8_0-style, Q8_K and float activations (IQ4_NL, Q1, Q2 too), with the dispatching dot entry point.

use super::{
    __m256, _mm_loadu_si128, _mm256_add_ps, _mm256_castsi256_ps, _mm256_cvtepi32_ps, _mm256_cvtepu16_epi32,
    _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
    _mm256_mul_ps, _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_ps, _mm256_setzero_ps, _mm256_slli_epi32,
    _mm256_sub_epi8, _mm256_xor_si256, Activation, Error, Kind, NativeFormat, Q8K, Q8Zero, Result, Storage, half,
    hsum_ggml, hsum_original,
};

impl NativeFormat {
    /// Byte offsets of the up matrix, the down matrix and the whole blob for the given row sizes.
    fn offsets(gu_row: usize, down_row: usize, n_embd: usize, n_ff: usize) -> Result<(usize, usize, usize)> {
        let up_offset = gu_row.checked_mul(n_ff).ok_or(Error::Shape)?;
        let down_offset = up_offset.checked_mul(2).ok_or(Error::Shape)?;
        let bytes = down_row.checked_mul(n_embd).and_then(|b| b.checked_add(down_offset)).ok_or(Error::Shape)?;
        Ok((up_offset, down_offset, bytes))
    }
    pub fn new(gu: Kind, down: Kind, n_embd: usize, n_ff: usize) -> Result<Self> {
        if n_embd == 0 || n_ff == 0 {
            return Err(Error::Shape);
        }
        let gu_row = gu.row_bytes(n_embd)?;
        let down_row = down.row_bytes(n_ff)?;
        let activation_bytes = gu.act().bytes(n_embd)?;
        let hidden_bytes = down.act().bytes(n_ff)?;
        if activation_bytes > 4096 || hidden_bytes > 1024 {
            return Err(Error::Shape);
        }
        let (up_offset, down_offset, bytes) = Self::offsets(gu_row, down_row, n_embd, n_ff)?;
        Ok(Self {
            gu,
            down,
            n_embd,
            n_ff,
            gu_row,
            down_row,
            up_offset,
            down_offset,
            bytes,
            activation_bytes,
            hidden_bytes,
        })
    }
    pub fn validate(&self) -> Result<()> {
        let f = Self::new(self.gu, self.down, self.n_embd, self.n_ff)?;
        if self.gu_row != f.gu_row
            || self.down_row != f.down_row
            || self.up_offset != f.up_offset
            || self.down_offset != f.down_offset
            || self.bytes != f.bytes
            || self.activation_bytes != f.activation_bytes
            || self.hidden_bytes != f.hidden_bytes
        {
            return Err(Error::Shape);
        }
        Ok(())
    }
}
/// IQ4_NL row against a Q8_0 activation: the paired blocks through the SIMD kernel, an odd last block scalar.
///
/// # Safety
/// avx2_ok(); `row.len() == row_bytes(n)` for `v.len()` blocks.
pub(super) unsafe fn iq4nl_dot(row: &[u8], v: &[Q8Zero]) -> f32 {
    unsafe {
        let paired = v.len() / 2 * 2;
        let mut out = [0.0];
        super::super::rust_iq::iq4nl(&row[..paired * 18], &[&v[..paired]], &mut out, true);
        if paired < v.len() {
            let b = &row[paired * 18..];
            let y = v[paired];
            let values = &super::super::rust_codebooks::KVALUES_IQ4NL;
            let mut a = 0i32;
            let mut c = 0i32;
            for j in 0..16 {
                a += y.qs[j] as i32 * values[(b[2 + j] & 15) as usize] as i32;
                c += y.qs[j + 16] as i32 * values[(b[2 + j] >> 4) as usize] as i32;
            }
            out[0] += (half(y.d) * half(u16::from_le_bytes([b[0], b[1]]))) * (a + c) as f32;
        }
        out[0]
    }
}
/// Row product against a Q8_0-style (`Zero`) activation.
///
/// # Safety
/// As `dot`.
unsafe fn dot_zero(kind: Kind, row: &[u8], v: &[Q8Zero]) -> Result<f32> {
    unsafe {
        match kind {
            Kind::Iq4Nl => Ok(iq4nl_dot(row, v)),
            Kind::Q2Zero => Ok(q2_generic(row, v)),
            Kind::Q1Zero => Ok(q1_dot(row, v)),
            Kind::MxFp4 => Ok(super::super::rust_ggml_iq1_ternary_fp4::mxfp4(row, v)),
            Kind::NvFp4 => Ok(super::super::rust_ggml_iq1_ternary_fp4::nvfp4(row, v)),
            Kind::Q4Zero | Kind::Q5Zero | Kind::Q8Zero => {
                Ok(super::super::rust_kq::small_dot(kind.original_id(), row, Some(v), None))
            }
            _ => Err(Error::Unsupported),
        }
    }
}
/// Row product against a Q8_K (`K`) activation.
///
/// # Safety
/// As `dot`.
unsafe fn dot_k(kind: Kind, row: &[u8], v: &[Q8K]) -> Result<f32> {
    unsafe {
        match kind {
            Kind::Iq1S | Kind::Iq1M => Ok(super::super::rust_ggml_iq1_ternary_fp4::iq1(kind.original_id(), row, v)),
            Kind::Tq1 | Kind::Tq2 => Ok(super::super::rust_ggml_iq1_ternary_fp4::ternary(kind.original_id(), row, v)),
            Kind::Q4K => {
                let mut out = [0.0];
                super::super::rust_kq::q4_k_dot(row, &[v], &mut out);
                Ok(out[0])
            }
            Kind::Q2K | Kind::Q3K | Kind::Q5K | Kind::Q6K => {
                Ok(super::super::rust_k_blocks::dot(kind.original_id(), row, v))
            }
            Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq3Xxs | Kind::Iq3S | Kind::Iq2S | Kind::Iq4Xs => {
                Ok(super::super::rust_iq::dot_single(kind.original_id(), row, v))
            }
            _ => Err(Error::Unsupported),
        }
    }
}
pub fn dot(kind: Kind, row: &[u8], activation: &Activation) -> Result<f32> {
    if row.len() != kind.row_bytes(activation.n)? || activation.kind != kind.act() {
        return Err(Error::Shape);
    }
    if !super::super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    }
    // SAFETY: avx2_ok() above; `row.len() == row_bytes(n)` and `activation.kind == kind.act()` were checked, and
    // `activation.data` was built by quantize() for exactly n elements of that encoding, so every kernel below gets
    // whole, equal-count blocks.
    unsafe {
        match &activation.data {
            Storage::F32(v) => Ok(float_dot(kind, row, v, &[])),
            Storage::Half(v) => Ok(float_dot(kind, row, &[], v)),
            Storage::Zero(v) => dot_zero(kind, row, v),
            Storage::One(v) => Ok(super::super::rust_kq::small_dot(kind.original_id(), row, None, Some(v))),
            Storage::K(v) => dot_k(kind, row, v),
        }
    }
}
/// One 8-lane pair of operands of `float_dot`: the row's and the activation's elements `i..i + 8`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn float_lanes(kind: Kind, row: &[u8], f: &[f32], h: &[u16], i: usize) -> (__m256, __m256) {
    unsafe {
        match kind {
            Kind::F32 => (_mm256_loadu_ps(row.as_ptr().add(i * 4).cast()), _mm256_loadu_ps(f.as_ptr().add(i))),
            Kind::F16 => (
                _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(i * 2).cast())),
                _mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr().add(i).cast())),
            ),
            Kind::Bf16 => (
                _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                    row.as_ptr().add(i * 2).cast(),
                )))),
                _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                    h.as_ptr().add(i).cast(),
                )))),
            ),
            _ => unreachable!(),
        }
    }
}
/// The scalar tail `np..n` of a half/bf16 `float_dot`, added to `s` in double precision.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn float_tail_half(kind: Kind, row: &[u8], h: &[u16], (np, n): (usize, usize), mut s: f64) -> f32 {
    unsafe {
        for i in np..n {
            let a = u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]);
            let (a, b) = if kind == Kind::Bf16 {
                (f32::from_bits((a as u32) << 16), f32::from_bits((h[i] as u32) << 16))
            } else {
                (half(a), half(h[i]))
            };
            s += (a * b) as f64;
        }
        s as f32
    }
}
/// Reduce the lane sums and add the scalar tail `np..n` of `float_dot`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn float_finish(kind: Kind, row: &[u8], (f, h): (&[f32], &[u16]), sum: __m256, (np, n): (usize, usize)) -> f32 {
    unsafe {
        if kind == Kind::F32 {
            let mut s = hsum_original(sum);
            for i in np..n {
                s += f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap()) * f[i];
            }
            s
        } else {
            let s = if kind == Kind::Bf16 { hsum_ggml(sum) } else { hsum_original(sum) } as f64;
            float_tail_half(kind, row, h, (np, n), s)
        }
    }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn float_dot(kind: Kind, row: &[u8], f: &[f32], h: &[u16]) -> f32 {
    unsafe {
        let n = if kind == Kind::F32 { f.len() } else { h.len() };
        assert!(row.len() >= n * if kind == Kind::F32 { 4 } else { 2 });
        if let Some(value) = super::super::rust_ggml_native::float_dot(kind, row, f, h) {
            return value;
        }
        let np = n & !31;
        let mut acc = [_mm256_setzero_ps(); 4];
        for at in (0..np).step_by(32) {
            for j in 0..4 {
                let (x, y) = float_lanes(kind, row, f, h, at + j * 8);
                acc[j] = if kind == Kind::Bf16 {
                    _mm256_add_ps(_mm256_mul_ps(x, y), acc[j])
                } else {
                    _mm256_fmadd_ps(x, y, acc[j])
                };
            }
        }
        let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3]));
        float_finish(kind, row, (f, h), sum, (np, n))
    }
}
// SAFETY (the two `unsafe{half(..)}` below): private; reached only from dot()/dot_raw() after avx2_ok() proved F16C.
pub(super) fn q2_generic(row: &[u8], y: &[Q8Zero]) -> f32 {
    let mut total = 0.0;
    for (i, x) in row.chunks_exact(18).enumerate() {
        let mut sum = 0.0;
        for k in 0..2 {
            let y = y[i * 2 + k];
            let mut dot = 0i32;
            for b in 0..8 {
                let q = x[2 + k * 8 + b];
                for j in 0..4 {
                    dot += (((q >> (j * 2)) & 3) as i32 - 1) * y.qs[b * 4 + j] as i32;
                }
            }
            sum += unsafe { half(y.d) } * dot as f32;
        }
        total += unsafe { half(u16::from_le_bytes([x[0], x[1]])) } * sum;
    }
    total
}
/// The 32 per-lane sign masks (-1 for a clear bit, 0 for a set one) of Q1 sub-block `k` of a block `x`.
fn q1_signs(x: &[u8], k: usize) -> [i8; 32] {
    let mut signs = [0i8; 32];
    for j in 0..32 {
        signs[j] = if x[2 + k * 4 + j / 8] & (1 << (j % 8)) == 0 { -1 } else { 0 };
    }
    signs
}
/// `d * sum(sign * q)` of Q1 sub-block `k` of block `ib`, as 8 float lanes.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q1_lane(x: &[u8], y: &Q8Zero, k: usize) -> (__m256, __m256) {
    unsafe {
        let signs = q1_signs(x, k);
        let mask = _mm256_loadu_si256(signs.as_ptr().cast());
        let q = _mm256_loadu_si256(y.qs.as_ptr().cast());
        let sy = _mm256_sub_epi8(_mm256_xor_si256(q, mask), mask);
        let p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), sy), _mm256_set1_epi16(1));
        (_mm256_set1_ps(half(y.d)), _mm256_cvtepi32_ps(p))
    }
}
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q1_dot(row: &[u8], y: &[Q8Zero]) -> f32 {
    unsafe {
        let mut acc = _mm256_setzero_ps();
        for (ib, x) in row.chunks_exact(18).enumerate() {
            let mut block = _mm256_setzero_ps();
            for k in 0..4 {
                let (d, p) = q1_lane(x, &y[ib * 4 + k], k);
                block = if k == 0 { _mm256_mul_ps(d, p) } else { _mm256_fmadd_ps(d, p, block) };
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(half(u16::from_le_bytes([x[0], x[1]]))), block, acc);
        }
        hsum_ggml(acc)
    }
}
