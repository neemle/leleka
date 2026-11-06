//! Moved out of the parent module by STRA-338: impl Kind, impl ActKind, fn alloc, impl Activation.

#[allow(unused_imports)]
use super::*;

impl Kind {
    pub fn from_original(type_id: i32) -> Result<Self> {
        Ok(match type_id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4Zero,
            3 => Self::Q4One,
            6 => Self::Q5Zero,
            7 => Self::Q5One,
            8 => Self::Q8Zero,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            34 => Self::Tq1,
            35 => Self::Tq2,
            39 => Self::MxFp4,
            40 => Self::NvFp4,
            41 => Self::Q1Zero,
            42 => Self::Q2Zero,
            _ => return Err(Error::Unsupported),
        })
    }
    pub fn original_id(self) -> i32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4Zero => 2,
            Self::Q4One => 3,
            Self::Q5Zero => 6,
            Self::Q5One => 7,
            Self::Q8Zero => 8,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::Iq1M => 29,
            Self::Bf16 => 30,
            Self::Tq1 => 34,
            Self::Tq2 => 35,
            Self::MxFp4 => 39,
            Self::NvFp4 => 40,
            Self::Q1Zero => 41,
            Self::Q2Zero => 42,
        }
    }
    pub fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4Zero | Self::Iq4Nl => (32, 18),
            Self::Q4One => (32, 20),
            Self::Q5Zero => (32, 22),
            Self::Q5One => (32, 24),
            Self::Q8Zero => (32, 34),
            Self::Q2K => (256, 84),
            Self::Q3K | Self::Iq3S => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Iq2Xxs | Self::Tq2 => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq3Xxs => (256, 98),
            Self::Iq1S => (256, 50),
            Self::Iq2S => (256, 82),
            Self::Iq4Xs => (256, 136),
            Self::Iq1M => (256, 56),
            Self::Tq1 => (256, 54),
            Self::MxFp4 => (32, 17),
            Self::NvFp4 => (64, 36),
            Self::Q1Zero => (128, 18),
            Self::Q2Zero => (64, 18),
        }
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
        } /* SAFETY (every unsafe block below): avx2_ok() above proved AVX2+FMA+F16C; all vector lengths derive from kind.bytes(n) (n % block == 0) and each callee asserts its own slice lengths. */
        let kind = weight_kind.act();
        kind.bytes(input.len())?;
        let n = input.len();
        let data = match kind {
            ActKind::F32 => {
                let mut v = alloc(n)?;
                v.copy_from_slice(input);
                Storage::F32(v)
            }
            ActKind::F16 => {
                let mut v = alloc(n)?;
                for (&x, v) in input.iter().zip(&mut v) {
                    *v = unsafe { to_half(x) };
                }
                Storage::Half(v)
            }
            ActKind::Bf16 => {
                let mut v = alloc(n)?;
                if !unsafe { super::super::rust_ggml_native::convert_bf16(input, &mut v) } {
                    for (&x, v) in input.iter().zip(&mut v) {
                        let b = x.to_bits();
                        *v = if b & 0x7fffffff > 0x7f800000 {
                            ((b >> 16) | 64) as u16
                        } else {
                            (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
                        };
                    }
                }
                Storage::Half(v)
            }
            ActKind::Zero => {
                let mut v = alloc(n / 32)?;
                unsafe {
                    super::super::rust_quant::q8_zero(input, &mut v);
                }
                Storage::Zero(v)
            }
            ActKind::One => {
                let mut v = alloc(n / 32)?;
                unsafe {
                    super::super::rust_kq::quant_one(input, &mut v);
                }
                Storage::One(v)
            }
            ActKind::K => {
                let mut v = alloc(n / 256)?;
                super::super::rust_quant::q8_k(input, &mut v);
                Storage::K(v)
            }
        };
        Ok(Self { kind, n, data })
    }
    pub fn encoded_bytes(&self) -> Result<usize> {
        self.kind.bytes(self.n)
    }
}
