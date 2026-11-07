//! Moved out of the parent module by STRA-338: impl NativeFormat, fn dot, fn float_dot, fn q2_generic, fn q1_dot.

#[allow(unused_imports)]
use super::*;

impl NativeFormat {
    pub fn new(gu: Kind, down: Kind, n_embd: usize, n_ff: usize) -> Result<Self> {
        if n_embd == 0 || n_ff == 0 {
            return Err(Error::Shape);
        }
        let gu_row = gu.row_bytes(n_embd)?;
        let down_row = down.row_bytes(n_ff)?;
        let (activation_bytes, hidden_bytes) = Self::activation_sizes(gu, down, n_embd, n_ff)?;
        let (up_offset, down_offset, bytes) = Self::bank_layout(gu_row, down_row, n_embd, n_ff)?;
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
    // The encoded input (`gu` side) and hidden (`down` side) sizes, refused when they exceed the pool's fixed buffers.
    fn activation_sizes(gu: Kind, down: Kind, n_embd: usize, n_ff: usize) -> Result<(usize, usize)> {
        let activation_bytes = gu.act().bytes(n_embd)?;
        let hidden_bytes = down.act().bytes(n_ff)?;
        if activation_bytes > 4096 || hidden_bytes > 1024 {
            return Err(Error::Shape);
        }
        Ok((activation_bytes, hidden_bytes))
    }
    // The (up_offset, down_offset, total bytes) of one expert bank: gate rows, up rows, then down rows.
    fn bank_layout(gu_row: usize, down_row: usize, n_embd: usize, n_ff: usize) -> Result<(usize, usize, usize)> {
        let up_offset = gu_row.checked_mul(n_ff).ok_or(Error::Shape)?;
        let down_offset = up_offset.checked_mul(2).ok_or(Error::Shape)?;
        let bytes = down_row.checked_mul(n_embd).and_then(|b| b.checked_add(down_offset)).ok_or(Error::Shape)?;
        Ok((up_offset, down_offset, bytes))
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
pub fn dot(kind: Kind, row: &[u8], activation: &Activation) -> Result<f32> {
    if row.len() != kind.row_bytes(activation.n)? || activation.kind != kind.act() {
        return Err(Error::Shape);
    }
    if !super::super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    }
    // SAFETY: avx2_ok() above; `row.len() == row_bytes(n)` and `activation.kind == kind.act()` were checked, and
    // `activation.data` was built by quantize() for exactly n elements of that encoding, so every kernel gets whole,
    // equal-count blocks.
    unsafe { dot_storage(kind, row, &activation.data) }
}
/// # Safety
/// The CPU gate (avx2_ok()); `row` is a whole weight row of `kind` and `data` its activation encoded with `kind.act()`
/// for the same element count.
unsafe fn dot_storage(kind: Kind, row: &[u8], data: &Storage) -> Result<f32> {
    unsafe {
        match data {
            Storage::F32(v) => Ok(float_dot(kind, row, v, &[])),
            Storage::Half(v) => Ok(float_dot(kind, row, &[], v)),
            Storage::Zero(v) => dot_zero_blocks(kind, row, v).ok_or(Error::Unsupported),
            Storage::One(v) => Ok(super::super::rust_kq::small_dot(kind.original_id(), row, None, Some(v))),
            Storage::K(v) => dot_k_blocks(kind, row, v).ok_or(Error::Unsupported),
        }
    }
}
/// The row product of a `Zero`-encoded activation; `None` for a kind that is not stored with it.
///
/// # Safety
/// The CPU gate (avx2_ok()); `row` is a whole weight row of `kind` and `y` its activation, one block per 32 elements.
pub(super) unsafe fn dot_zero_blocks(kind: Kind, row: &[u8], y: &[Q8Zero]) -> Option<f32> {
    unsafe {
        Some(match kind {
            Kind::Iq4Nl => iq4nl_dot(row, y),
            Kind::Q2Zero => q2_generic(row, y),
            Kind::Q1Zero => q1_dot(row, y),
            Kind::MxFp4 => super::super::rust_ggml_extra::mxfp4(row, y),
            Kind::NvFp4 => super::super::rust_ggml_extra::nvfp4(row, y),
            Kind::Q4Zero | Kind::Q5Zero | Kind::Q8Zero => {
                super::super::rust_kq::small_dot(kind.original_id(), row, Some(y), None)
            }
            _ => return None,
        })
    }
}
/// The row product of a `K`-encoded activation; `None` for a kind that is not stored with it.
///
/// # Safety
/// The CPU gate (avx2_ok()); `row` is a whole weight row of `kind` and `y` its activation, one block per 256 elements.
pub(super) unsafe fn dot_k_blocks(kind: Kind, row: &[u8], y: &[Q8K]) -> Option<f32> {
    unsafe {
        Some(match kind {
            Kind::Iq1S | Kind::Iq1M => super::super::rust_ggml_extra::iq1(kind.original_id(), row, y),
            Kind::Tq1 | Kind::Tq2 => super::super::rust_ggml_extra::ternary(kind.original_id(), row, y),
            Kind::Q4K => {
                let mut out = [0.0];
                super::super::rust_kq::q4_k_dot(row, &[y], &mut out);
                out[0]
            }
            Kind::Q2K | Kind::Q3K | Kind::Q5K | Kind::Q6K => {
                super::super::rust_k_blocks::dot(kind.original_id(), row, y)
            }
            Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq3Xxs | Kind::Iq3S | Kind::Iq2S | Kind::Iq4Xs => {
                super::super::rust_iq::dot_single(kind.original_id(), row, y)
            }
            _ => return None,
        })
    }
}
/// IQ4_NL row product: whole block pairs through the vector kernel, an odd last block through the scalar tail.
///
/// # Safety
/// The CPU gate (avx2_ok()); `row` holds `y.len()` IQ4_NL blocks of 18 bytes.
#[inline(always)]
unsafe fn iq4nl_dot(row: &[u8], y: &[Q8Zero]) -> f32 {
    unsafe {
        let paired = y.len() / 2 * 2;
        let mut out = [0.0];
        super::super::rust_iq::iq4nl(&row[..paired * 18], &[&y[..paired]], &mut out, true);
        if paired < y.len() {
            out[0] += iq4nl_tail(&row[paired * 18..], y[paired]);
        }
        out[0]
    }
}
/// The product of one IQ4_NL block `b` (2 scale bytes, 16 nibble bytes) with the activation block `y`.
///
/// # Safety
/// The CPU gate (avx2_ok(), F16C for `half`); `b` holds at least 18 bytes.
#[inline(always)]
unsafe fn iq4nl_tail(b: &[u8], y: Q8Zero) -> f32 {
    unsafe {
        let values = &super::super::rust_codebooks::KVALUES_IQ4NL;
        let mut a = 0i32;
        let mut c = 0i32;
        for j in 0..16 {
            a += y.qs[j] as i32 * values[(b[2 + j] & 15) as usize] as i32;
            c += y.qs[j + 16] as i32 * values[(b[2 + j] >> 4) as usize] as i32;
        }
        (half(y.d) * half(u16::from_le_bytes([b[0], b[1]]))) * (a + c) as f32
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
        let sum = float_vector_sum(kind, row, f, h, np);
        if kind == Kind::F32 { float_tail_f32(row, f, sum, np, n) } else { float_tail_half(kind, row, h, sum, np, n) }
    }
}
/// The eight-lane partial sums of the first `np` elements (a multiple of 32): four accumulators, combined (0+2)+(1+3).
///
/// # Safety
/// AVX2+FMA+F16C; `row` holds `np` elements of `kind` and the matching activation slice (`f` for F32, else `h`) too.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn float_vector_sum(kind: Kind, row: &[u8], f: &[f32], h: &[u16], np: usize) -> __m256 {
    unsafe {
        let mut acc = [_mm256_setzero_ps(); 4];
        for at in (0..np).step_by(32) {
            for j in 0..4 {
                let (x, y) = float_load_pair(kind, row, f, h, at + j * 8);
                acc[j] = float_accumulate(kind, x, y, acc[j]);
            }
        }
        _mm256_add_ps(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3]))
    }
}
/// Eight weights and the eight matching activations starting at element `i`.
///
/// # Safety
/// AVX2+FMA+F16C; elements `i..i + 8` exist in `row` and in `f` (F32) or `h` (F16/BF16); `kind` is F32, F16 or BF16.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn float_load_pair(kind: Kind, row: &[u8], f: &[f32], h: &[u16], i: usize) -> (__m256, __m256) {
    unsafe {
        match kind {
            Kind::F32 => (_mm256_loadu_ps(row.as_ptr().add(i * 4).cast()), _mm256_loadu_ps(f.as_ptr().add(i))),
            Kind::F16 => (
                _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(i * 2).cast())),
                _mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr().add(i).cast())),
            ),
            Kind::Bf16 => (bf16_widen(row.as_ptr().add(i * 2).cast()), bf16_widen(h.as_ptr().add(i).cast())),
            _ => unreachable!(),
        }
    }
}
/// Eight BF16 values widened to f32 lanes (a BF16 is the high half of its f32).
///
/// # Safety
/// AVX2; `p` points at 16 readable bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn bf16_widen(p: *const __m128i) -> __m256 {
    unsafe { _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(p)))) }
}
/// `acc + x * y`: a separate multiply and add for BF16, a fused multiply-add otherwise.
///
/// # Safety
/// AVX2+FMA.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn float_accumulate(kind: Kind, x: __m256, y: __m256, acc: __m256) -> __m256 {
    if kind == Kind::Bf16 { _mm256_add_ps(_mm256_mul_ps(x, y), acc) } else { _mm256_fmadd_ps(x, y, acc) }
}
/// The F32 dot of the vector sum plus the scalar elements `np..n`, accumulated in f32.
///
/// # Safety
/// AVX2; `row` holds `n` f32 values and `f` has `n` elements.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn float_tail_f32(row: &[u8], f: &[f32], sum: __m256, np: usize, n: usize) -> f32 {
    unsafe {
        let mut s = hsum_original(sum);
        for i in np..n {
            s += f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap()) * f[i];
        }
        s
    }
}
/// The F16 / BF16 dot of the vector sum plus the scalar elements `np..n`, accumulated in f64.
///
/// # Safety
/// AVX2+F16C; `row` holds `n` 16-bit values of `kind` and `h` has `n` elements.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn float_tail_half(kind: Kind, row: &[u8], h: &[u16], sum: __m256, np: usize, n: usize) -> f32 {
    unsafe {
        let mut s = if kind == Kind::Bf16 { hsum_ggml(sum) } else { hsum_original(sum) } as f64;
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
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q1_dot(row: &[u8], y: &[Q8Zero]) -> f32 {
    unsafe {
        let mut acc = _mm256_setzero_ps();
        for (ib, x) in row.chunks_exact(18).enumerate() {
            let block = q1_block_sum(x, y, ib);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(half(u16::from_le_bytes([x[0], x[1]]))), block, acc);
        }
        hsum_ggml(acc)
    }
}
/// The scaled integer products of one 128-element block `x` with its four activation blocks `y[ib * 4..ib * 4 + 4]`.
///
/// # Safety
/// AVX2+FMA+F16C; `x` holds 18 bytes and `y` has the four blocks of block `ib`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q1_block_sum(x: &[u8], y: &[Q8Zero], ib: usize) -> __m256 {
    unsafe {
        let mut block = _mm256_setzero_ps();
        for k in 0..4 {
            block = q1_accumulate(block, x, &y[ib * 4 + k], k);
        }
        block
    }
}
/// Adds sub-block `k` of `x` times the activation block `yk` to `block`: a plain product for `k == 0`, else fused.
///
/// # Safety
/// AVX2+FMA+F16C; `x` holds 18 bytes and `k < 4`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q1_accumulate(block: __m256, x: &[u8], yk: &Q8Zero, k: usize) -> __m256 {
    unsafe {
        let mask = q1_sign_mask(x, k);
        let q = _mm256_loadu_si256(yk.qs.as_ptr().cast());
        let sy = _mm256_sub_epi8(_mm256_xor_si256(q, mask), mask);
        let p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), sy), _mm256_set1_epi16(1));
        let d = _mm256_set1_ps(half(yk.d));
        if k == 0 { _mm256_mul_ps(d, _mm256_cvtepi32_ps(p)) } else { _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p), block) }
    }
}
/// The 32 sign bytes of sub-block `k` (-1 for a clear bit, 0 for a set one) as one vector.
///
/// # Safety
/// AVX2; `x` holds 18 bytes and `k < 4`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q1_sign_mask(x: &[u8], k: usize) -> __m256i {
    unsafe {
        let mut signs = [0i8; 32];
        for j in 0..32 {
            signs[j] = if x[2 + k * 4 + j / 8] & (1 << (j % 8)) == 0 { -1 } else { 0 };
        }
        _mm256_loadu_si256(signs.as_ptr().cast())
    }
}
