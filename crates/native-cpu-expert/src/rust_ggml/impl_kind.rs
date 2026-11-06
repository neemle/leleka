//! Moved out of the parent module by STRA-338: impl Kind, impl ActKind, fn alloc, impl Activation.

use super::kind_table::KIND_TABLE;
#[allow(unused_imports)]
use super::*;

impl Kind {
    pub fn from_original(type_id: i32) -> Result<Self> {
        KIND_TABLE.iter().find(|row| row.id == type_id).map(|row| row.kind).ok_or(Error::Unsupported)
    }
    pub fn original_id(self) -> i32 {
        self.info().id
    }
    pub fn block(self) -> (usize, usize) {
        let row = self.info();
        (row.block_elems, row.block_bytes)
    }
    pub fn row_bytes(self, n: usize) -> Result<usize> {
        let (q, b) = self.block();
        if n % q != 0 {
            return Err(Error::Shape);
        }
        n.checked_div(q).and_then(|v| v.checked_mul(b)).ok_or(Error::Shape)
    }
    pub fn activation_bytes(self, n: usize) -> Result<usize> {
        self.act().bytes(n)
    }
    pub fn activation_id(self) -> i32 {
        match self.act() {
            ActKind::F32 => 0,
            ActKind::F16 => 1,
            ActKind::Bf16 => 30,
            ActKind::Zero => 8,
            ActKind::One => 9,
            ActKind::K => 15,
        }
    }
    pub(super) fn act(self) -> ActKind {
        match self {
            Self::F32 => ActKind::F32,
            Self::F16 => ActKind::F16,
            Self::Bf16 => ActKind::Bf16,
            Self::Q4One | Self::Q5One => ActKind::One,
            Self::Q4Zero
            | Self::Q5Zero
            | Self::Q8Zero
            | Self::Iq4Nl
            | Self::MxFp4
            | Self::NvFp4
            | Self::Q1Zero
            | Self::Q2Zero => ActKind::Zero,
            _ => ActKind::K,
        }
    }
}
impl ActKind {
    pub(super) fn bytes(self, n: usize) -> Result<usize> {
        let (q, b) = match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Zero => (32, 34),
            Self::One => (32, 36),
            Self::K => (256, 292),
        };
        if n % q != 0 {
            return Err(Error::Shape);
        }
        n.checked_div(q).and_then(|v| v.checked_mul(b)).ok_or(Error::Shape)
    }
}
pub(super) fn alloc<T: Default>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    v.resize_with(n, T::default);
    Ok(v)
}
impl Activation {
    pub fn quantize(weight_kind: Kind, input: &[f32]) -> Result<Self> {
        if !super::super::rust_simd::avx2_ok() {
            return Err(Error::Unsupported);
        }
        let kind = weight_kind.act();
        kind.bytes(input.len())?;
        let n = input.len();
        let data = Self::encode(kind, input)?;
        Ok(Self { kind, n, data })
    }
    // Only called from quantize() after avx2_ok() proved AVX2+FMA+F16C and `kind.bytes(input.len())` proved the block
    // geometry (n % block == 0); the encoders below rely on both.
    fn encode(kind: ActKind, input: &[f32]) -> Result<Storage> {
        match kind {
            ActKind::F32 => Self::encode_f32(input),
            ActKind::F16 => Self::encode_f16(input),
            ActKind::Bf16 => Self::encode_bf16(input),
            ActKind::Zero => Self::encode_zero(input),
            ActKind::One => Self::encode_one(input),
            ActKind::K => Self::encode_k(input),
        }
    }
    fn encode_f32(input: &[f32]) -> Result<Storage> {
        let mut v = alloc(input.len())?;
        v.copy_from_slice(input);
        Ok(Storage::F32(v))
    }
    fn encode_f16(input: &[f32]) -> Result<Storage> {
        let mut v = alloc(input.len())?;
        for (&x, v) in input.iter().zip(&mut v) {
            // SAFETY: encode() runs after quantize() proved F16C with avx2_ok().
            *v = unsafe { to_half(x) };
        }
        Ok(Storage::Half(v))
    }
    fn encode_bf16(input: &[f32]) -> Result<Storage> {
        let mut v = alloc(input.len())?;
        // SAFETY: encode() runs after quantize() proved AVX2 with avx2_ok(); `v` has `input.len()` elements.
        if !unsafe { super::super::rust_ggml_native::convert_bf16(input, &mut v) } {
            round_bf16_scalar(input, &mut v);
        }
        Ok(Storage::Half(v))
    }
    fn encode_zero(input: &[f32]) -> Result<Storage> {
        let mut v = alloc(input.len() / 32)?;
        // SAFETY: encode() runs after quantize() proved AVX2+FMA+F16C (avx2_ok()); `v` holds one Q8Zero per 32 inputs.
        unsafe {
            super::super::rust_quant::q8_zero(input, &mut v);
        }
        Ok(Storage::Zero(v))
    }
    fn encode_one(input: &[f32]) -> Result<Storage> {
        let mut v = alloc(input.len() / 32)?;
        // SAFETY: encode() runs after quantize() proved AVX2+FMA+F16C (avx2_ok()); `v` holds one Q8One per 32 inputs.
        unsafe {
            super::super::rust_kq::quant_one(input, &mut v);
        }
        Ok(Storage::One(v))
    }
    fn encode_k(input: &[f32]) -> Result<Storage> {
        let mut v = alloc(input.len() / 256)?;
        super::super::rust_quant::q8_k(input, &mut v);
        Ok(Storage::K(v))
    }
    pub fn encoded_bytes(&self) -> Result<usize> {
        self.kind.bytes(self.n)
    }
}
/// Round one f32 to its BF16 bits (round to nearest even; a NaN keeps a quiet payload bit).
#[inline]
fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    if b & 0x7fffffff > 0x7f800000 {
        ((b >> 16) | 64) as u16
    } else {
        (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }
}
/// Round `src` into `dst` element by element (`zip` stops at the shorter slice).
pub(super) fn round_bf16_scalar(src: &[f32], dst: &mut [u16]) {
    for (&x, v) in src.iter().zip(dst) {
        *v = bf16_bits(x);
    }
}
