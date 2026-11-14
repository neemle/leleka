//! Quantization kinds of the GGML-compatible CPU path: ids, block geometry and row sizes of each Kind, its activation
//! encoding, and the owned f32/f16/bf16 activation storage built from float input by Activation::quantize.

use super::{ActKind, Activation, Error, Kind, Result, Storage, to_half};

/// Every `Kind` in declaration order; `KIND_IDS` and `KIND_BLOCKS` are indexed by `kind as usize`.
const KINDS: [Kind; 28] = [
    Kind::F32,
    Kind::F16,
    Kind::Q4Zero,
    Kind::Q4One,
    Kind::Q5Zero,
    Kind::Q5One,
    Kind::Q8Zero,
    Kind::Q2K,
    Kind::Q3K,
    Kind::Q4K,
    Kind::Q5K,
    Kind::Q6K,
    Kind::Iq2Xxs,
    Kind::Iq2Xs,
    Kind::Iq3Xxs,
    Kind::Iq1S,
    Kind::Iq4Nl,
    Kind::Iq3S,
    Kind::Iq2S,
    Kind::Iq4Xs,
    Kind::Iq1M,
    Kind::Bf16,
    Kind::Tq1,
    Kind::Tq2,
    Kind::MxFp4,
    Kind::NvFp4,
    Kind::Q1Zero,
    Kind::Q2Zero,
];
/// The Original (ggml) type id of each `Kind`.
const KIND_IDS: [i32; 28] =
    [0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 34, 35, 39, 40, 41, 42];
/// Weights per block and bytes per block of each `Kind`.
const KIND_BLOCKS: [(usize, usize); 28] = [
    (1, 4),     // F32
    (1, 2),     // F16
    (32, 18),   // Q4Zero
    (32, 20),   // Q4One
    (32, 22),   // Q5Zero
    (32, 24),   // Q5One
    (32, 34),   // Q8Zero
    (256, 84),  // Q2K
    (256, 110), // Q3K
    (256, 144), // Q4K
    (256, 176), // Q5K
    (256, 210), // Q6K
    (256, 66),  // Iq2Xxs
    (256, 74),  // Iq2Xs
    (256, 98),  // Iq3Xxs
    (256, 50),  // Iq1S
    (32, 18),   // Iq4Nl
    (256, 110), // Iq3S
    (256, 82),  // Iq2S
    (256, 136), // Iq4Xs
    (256, 56),  // Iq1M
    (1, 2),     // Bf16
    (256, 54),  // Tq1
    (256, 66),  // Tq2
    (32, 17),   // MxFp4
    (64, 36),   // NvFp4
    (128, 18),  // Q1Zero
    (64, 18),   // Q2Zero
];
// `KINDS` lists the variants in declaration order, so a kind indexes the tables above.
const _: () = {
    let mut i = 0;
    while i < KINDS.len() {
        assert!(KINDS[i] as usize == i);
        i += 1;
    }
};
impl Kind {
    pub fn from_original(type_id: i32) -> Result<Self> {
        KIND_IDS.iter().position(|&id| id == type_id).map(|at| KINDS[at]).ok_or(Error::Unsupported)
    }
    pub fn original_id(self) -> i32 {
        KIND_IDS[self as usize]
    }
    pub fn block(self) -> (usize, usize) {
        KIND_BLOCKS[self as usize]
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
/// F16 activation: every element converted to half precision.
fn store_f16(input: &[f32]) -> Result<Storage> {
    let mut v = alloc(input.len())?;
    for (&x, v) in input.iter().zip(&mut v) {
        // SAFETY: the caller proved avx2_ok() (AVX2+FMA+F16C).
        *v = unsafe { to_half(x) };
    }
    Ok(Storage::Half(v))
}
/// Round-to-nearest-even bf16 of `x`; NaNs keep a set quiet bit.
pub(super) fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    if b & 0x7fffffff > 0x7f800000 {
        ((b >> 16) | 64) as u16
    } else {
        (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }
}
/// BF16 activation: the native converter when available, else the scalar rounding.
fn store_bf16(input: &[f32]) -> Result<Storage> {
    let mut v = alloc(input.len())?;
    // SAFETY: the caller proved avx2_ok() (AVX2+FMA+F16C); `v` has one slot per input element.
    if !unsafe { super::super::rust_ggml_native::convert_bf16(input, &mut v) } {
        for (&x, v) in input.iter().zip(&mut v) {
            *v = bf16_bits(x);
        }
    }
    Ok(Storage::Half(v))
}
/// The owned activation storage of `input` in the encoding `kind` (n % block == 0 was checked).
fn storage(kind: ActKind, input: &[f32]) -> Result<Storage> {
    let n = input.len();
    match kind {
        ActKind::F32 => {
            let mut v = alloc(n)?;
            v.copy_from_slice(input);
            Ok(Storage::F32(v))
        }
        ActKind::F16 => store_f16(input),
        ActKind::Bf16 => store_bf16(input),
        ActKind::Zero => {
            let mut v = alloc(n / 32)?;
            // SAFETY: the caller proved avx2_ok(); `v` holds one block per 32 inputs.
            unsafe { super::super::rust_quant::q8_zero(input, &mut v) };
            Ok(Storage::Zero(v))
        }
        ActKind::One => {
            let mut v = alloc(n / 32)?;
            // SAFETY: the caller proved avx2_ok(); `v` holds one block per 32 inputs.
            unsafe { super::super::rust_kq::quant_one(input, &mut v) };
            Ok(Storage::One(v))
        }
        ActKind::K => {
            let mut v = alloc(n / 256)?;
            super::super::rust_quant::q8_k(input, &mut v);
            Ok(Storage::K(v))
        }
    }
}
impl Activation {
    pub fn quantize(weight_kind: Kind, input: &[f32]) -> Result<Self> {
        if !super::super::rust_simd::avx2_ok() {
            return Err(Error::Unsupported);
        }
        // SAFETY (every unsafe block in `storage`): avx2_ok() above proved AVX2+FMA+F16C; all vector lengths derive
        // from kind.bytes(n) (n % block == 0) and each callee asserts its own slice lengths.
        let kind = weight_kind.act();
        kind.bytes(input.len())?;
        let data = storage(kind, input)?;
        Ok(Self { kind, n: input.len(), data })
    }
    pub fn encoded_bytes(&self) -> Result<usize> {
        self.kind.bytes(self.n)
    }
}
