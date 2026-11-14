//! Raw-buffer entry points of the GGML CPU path: quantize a float row into a caller-provided encoded activation
//! buffer, and compute a weight-row dot against an already encoded one, with the alignment and extent checks.

use super::{ActKind, Kind, Q8K, Q8One, Q8Zero, bf16_bits, float_dot, iq4nl_dot, q1_dot, q2_generic, to_half};

/// Alignment the encoded activation of `kind` is reinterpreted with (F32: bytes, K: `Q8K`, others: `u16`/`Q8*`).
fn raw_align(kind: Kind) -> usize {
    match kind.act() {
        ActKind::F32 => 1,
        ActKind::K => std::mem::align_of::<Q8K>(),
        _ => std::mem::align_of::<u16>(),
    }
}
/// F16 / BF16 activation written into `dst` as `x.len()` half words.
///
/// # Safety
/// As `quantize_raw` (avx2_ok(); `dst` holds `2 * x.len()` bytes aligned for `u16`).
unsafe fn quantize_half_raw(kind: Kind, x: &[f32], dst: &mut [u8]) {
    unsafe {
        let v = std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u16>(), x.len());
        if kind.act() == ActKind::Bf16 && super::super::rust_ggml_native::convert_bf16(x, v) {
            return;
        }
        for (&x, v) in x.iter().zip(v) {
            *v = if kind.act() == ActKind::F16 { to_half(x) } else { bf16_bits(x) };
        }
    }
}
// Callers own initialized aligned banks and admit geometry before this private leaf.
/// # Safety
/// The CPU gate (avx2_ok()). `dst` extent and alignment are asserted here: it must hold `activation_bytes(x.len())`
/// bytes and be aligned for the element it is reinterpreted as (2 for u16/Q8Zero/Q8One, 4 for Q8K). Callers:
/// NativeActivation (bytes at offset 0 of a repr(C, align(64)) struct) and Split.hq rows (offset pinned by the
/// const assert in rust_general_pool).
pub(in super::super) unsafe fn quantize_raw(kind: Kind, x: &[f32], dst: &mut [u8]) {
    unsafe {
        let need = kind.activation_bytes(x.len()).expect("admitted activation geometry");
        assert!(dst.len() >= need && dst.as_ptr().align_offset(raw_align(kind)) == 0);
        match kind.act() {
            ActKind::F32 => std::ptr::copy_nonoverlapping(x.as_ptr().cast::<u8>(), dst.as_mut_ptr(), x.len() * 4),
            ActKind::F16 | ActKind::Bf16 => quantize_half_raw(kind, x, dst),
            ActKind::Zero => super::super::rust_quant::q8_zero(
                x,
                std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Q8Zero>(), x.len() / 32),
            ),
            ActKind::One => super::super::rust_kq::quant_one(
                x,
                std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Q8One>(), x.len() / 32),
            ),
            ActKind::K => super::super::rust_quant::q8_k(
                x,
                std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Q8K>(), x.len() / 256),
            ),
        }
    }
}
/// Row product against a Q8_0-style (`Zero`) activation `y` (kinds not listed take the small-kind kernel).
///
/// # Safety
/// As `dot_raw`.
unsafe fn dot_raw_zero(kind: Kind, row: &[u8], y: &[Q8Zero]) -> f32 {
    unsafe {
        match kind {
            Kind::Q2Zero => q2_generic(row, y),
            Kind::Q1Zero => q1_dot(row, y),
            Kind::MxFp4 => super::super::rust_ggml_iq1_ternary_fp4::mxfp4(row, y),
            Kind::NvFp4 => super::super::rust_ggml_iq1_ternary_fp4::nvfp4(row, y),
            Kind::Iq4Nl => iq4nl_dot(row, y),
            _ => super::super::rust_kq::small_dot(kind.original_id(), row, Some(y), None),
        }
    }
}
/// Row product against a Q8_K (`K`) activation `y`.
///
/// # Safety
/// As `dot_raw`.
unsafe fn dot_raw_k(kind: Kind, row: &[u8], y: &[Q8K]) -> f32 {
    unsafe {
        match kind {
            Kind::Iq1S | Kind::Iq1M => super::super::rust_ggml_iq1_ternary_fp4::iq1(kind.original_id(), row, y),
            Kind::Tq1 | Kind::Tq2 => super::super::rust_ggml_iq1_ternary_fp4::ternary(kind.original_id(), row, y),
            Kind::Q4K => {
                let mut out = [0.0];
                super::super::rust_kq::q4_k_dot(row, &[y], &mut out);
                out[0]
            }
            Kind::Q2K | Kind::Q3K | Kind::Q5K | Kind::Q6K => {
                super::super::rust_k_blocks::dot(kind.original_id(), row, y)
            }
            _ => super::super::rust_iq::dot_single(kind.original_id(), row, y),
        }
    }
}
/// # Safety
/// The CPU gate (avx2_ok()). `raw` must hold the encoded activation of `n` elements of `kind.act()` (>=
/// activation_bytes(n)), aligned for its element type, and `row` must be a whole weight row (>= row_bytes(n)).
/// Every caller derives both from a NativeActivation (quantize() enforces bytes <= BYTES; check() pins n) and a
/// NativeFormat::validate()d row slice; the 4096/1024-byte caps of NativeFormat::new keep the pool's `hq` rows
/// (1024 B) large enough for Zero/One encodings.
pub(in super::super) unsafe fn dot_raw(kind: Kind, row: &[u8], n: usize, raw: &[u8]) -> f32 {
    unsafe {
        debug_assert!(
            kind.activation_bytes(n).is_ok_and(|b| raw.len() >= b) && kind.row_bytes(n).is_ok_and(|b| row.len() >= b)
        );
        match kind.act() {
            ActKind::F32 => float_dot(kind, row, std::slice::from_raw_parts(raw.as_ptr().cast::<f32>(), n), &[]),
            ActKind::F16 | ActKind::Bf16 => {
                float_dot(kind, row, &[], std::slice::from_raw_parts(raw.as_ptr().cast::<u16>(), n))
            }
            ActKind::One => super::super::rust_kq::small_dot(
                kind.original_id(),
                row,
                None,
                Some(std::slice::from_raw_parts(raw.as_ptr().cast::<Q8One>(), n / 32)),
            ),
            ActKind::Zero => dot_raw_zero(kind, row, std::slice::from_raw_parts(raw.as_ptr().cast::<Q8Zero>(), n / 32)),
            ActKind::K => dot_raw_k(kind, row, std::slice::from_raw_parts(raw.as_ptr().cast::<Q8K>(), n / 256)),
        }
    }
}
