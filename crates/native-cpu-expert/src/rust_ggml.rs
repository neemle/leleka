//! Pinned GGML CPU type traits used by Original NativeFmt, owned activation
//! quantization and row products. Byte/type admission does not mint source proof.
use super::rust_kq::Q8One;
use super::rust_simd::{half, hsum_ggml, hsum_original, to_half};
use super::rust_types::{Q8K, Q8Zero};
use super::{Error, Result};
use std::arch::x86_64::*;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Kind {
    F32,
    F16,
    Q4Zero,
    Q4One,
    Q5Zero,
    Q5One,
    Q8Zero,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    Iq1M,
    Bf16,
    Tq1,
    Tq2,
    MxFp4,
    NvFp4,
    Q1Zero,
    Q2Zero,
}
#[derive(Clone, Copy, Eq, PartialEq)]
enum ActKind {
    F32,
    F16,
    Bf16,
    Zero,
    One,
    K,
}
enum Storage {
    F32(Vec<f32>),
    Half(Vec<u16>),
    Zero(Vec<Q8Zero>),
    One(Vec<Q8One>),
    K(Vec<Q8K>),
}
pub struct Activation {
    kind: ActKind,
    n: usize,
    data: Storage,
}
#[derive(Clone)]
pub struct NativeFormat {
    pub gu: Kind,
    pub down: Kind,
    pub n_embd: usize,
    pub n_ff: usize,
    pub gu_row: usize,
    pub down_row: usize,
    pub up_offset: usize,
    pub down_offset: usize,
    pub bytes: usize,
    pub activation_bytes: usize,
    pub hidden_bytes: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    #[repr(C, align(8))]
    struct Aligned([u8; 512]);
    // quantize_raw reinterprets `dst` as Q8Zero / Q8K / u16: a short or misaligned destination must be refused, not
    // written through.
    #[test]
    fn quantize_raw_refuses_a_short_or_misaligned_destination() {
        let x = [0.5f32; 64];
        let k = [0.5f32; 256];
        let mut a = Aligned([0; 512]);
        assert!(quantize_is_refused(Kind::Q8Zero, &x, &mut a.0[..67]), "67 < 68 bytes");
        assert!(quantize_is_refused(Kind::Q8Zero, &x, &mut a.0[1..69]), "odd address");
        assert!(quantize_is_refused(Kind::Q4K, &k, &mut a.0[2..2 + 292]), "Q8K needs 4-byte alignment");
        if super::super::rust_simd::avx2_ok() {
            // SAFETY: avx2_ok() above; the destination holds the 68 bytes of two Q8Zero blocks and is 8-byte aligned.
            unsafe {
                quantize_raw(Kind::Q8Zero, &x, &mut a.0[..68]);
            }
            assert_ne!(&a.0[..2], &[0, 0], "FP16 block scale written");
        }
    }
    fn quantize_is_refused(kind: Kind, x: &[f32], dst: &mut [u8]) -> bool {
        // SAFETY: the destination checks are the asserts under test; no CPU leaf runs unless they pass.
        catch_unwind(AssertUnwindSafe(|| unsafe { quantize_raw(kind, x, dst) })).is_err()
    }
    // The generic float dot reads `row` through raw 256-bit loads sized by the activation: a row shorter than 4 bytes
    // per f32 is refused.
    #[test]
    fn float_dot_refuses_a_row_shorter_than_the_activation() {
        if !super::super::rust_simd::avx2_ok() {
            eprintln!("SKIP: Original AVX2/F16C/FMA capability required");
            return;
        }
        let f = [1.0f32; 64];
        let row = vec![0u8; 64 * 4 - 1];
        // SAFETY: avx2_ok() above; the short row panics at the entry assert before any load.
        assert!(catch_unwind(AssertUnwindSafe(|| unsafe { float_dot(Kind::F32, &row, &f, &[]) })).is_err());
        assert!(
            catch_unwind(AssertUnwindSafe(|| unsafe { float_dot(Kind::F32, &vec![0u8; 64 * 4], &f, &[]) })).is_ok()
        );
    }
}

mod impl_kind;
mod kind_table;
#[allow(unused_imports)]
use impl_kind::alloc;
#[allow(unused_imports)]
use impl_kind::round_bf16_scalar;
mod impl_nativeformat;
#[allow(unused_imports)]
pub use impl_nativeformat::dot;
#[allow(unused_imports)]
use impl_nativeformat::dot_k_blocks;
#[allow(unused_imports)]
use impl_nativeformat::dot_zero_blocks;
#[allow(unused_imports)]
use impl_nativeformat::float_dot;
#[allow(unused_imports)]
use impl_nativeformat::q1_dot;
#[allow(unused_imports)]
use impl_nativeformat::q2_generic;
mod quantize_raw_fn;
#[allow(unused_imports)]
pub(super) use quantize_raw_fn::dot_raw;
#[allow(unused_imports)]
pub(super) use quantize_raw_fn::quantize_raw;
