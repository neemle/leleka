//! Moved out of the parent module by STRA-338: fn quantize_raw, fn dot_raw.

#[allow(unused_imports)]
use super::*;

// Callers own initialized aligned banks and admit geometry before this private leaf.
/// # Safety
/// The CPU gate (avx2_ok()). `dst` extent and alignment are asserted here: it must hold `activation_bytes(x.len())`
/// bytes and be aligned for the element it is reinterpreted as (2 for u16/Q8Zero/Q8One, 4 for Q8K). Callers:
/// NativeActivation (bytes at offset 0 of a repr(C, align(64)) struct) and Split.hq rows (offset pinned by the const
/// assert in rust_general_pool).
pub(in super::super) unsafe fn quantize_raw(kind: Kind, x: &[f32], dst: &mut [u8]) {
    unsafe {
        assert_destination(kind, x.len(), dst);
        match kind.act() {
            ActKind::F32 => std::ptr::copy_nonoverlapping(x.as_ptr().cast::<u8>(), dst.as_mut_ptr(), x.len() * 4),
            ActKind::F16 | ActKind::Bf16 => write_half(kind.act(), x, dst),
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
// Refuses (panics) a destination shorter than the encoded activation of `n` inputs or misaligned for its element type.
fn assert_destination(kind: Kind, n: usize, dst: &[u8]) {
    let need = kind.activation_bytes(n).expect("admitted activation geometry");
    let align = match kind.act() {
        ActKind::F32 => 1,
        ActKind::K => std::mem::align_of::<Q8K>(),
        _ => std::mem::align_of::<u16>(),
    };
    assert!(dst.len() >= need && dst.as_ptr().align_offset(align) == 0);
}
/// Writes `x` into `dst` as 16-bit values: F16 (`act` is `F16`) or BF16 (`act` is `Bf16`).
///
/// # Safety
/// The CPU gate (avx2_ok()); `dst` holds `x.len()` 16-bit elements and is 2-byte aligned (assert_destination()).
unsafe fn write_half(act: ActKind, x: &[f32], dst: &mut [u8]) {
    unsafe {
        let v = std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u16>(), x.len());
        if act == ActKind::Bf16 {
            if !super::super::rust_ggml_native::convert_bf16(x, v) {
                round_bf16_scalar(x, v);
            }
        } else {
            for (&x, v) in x.iter().zip(v) {
                *v = to_half(x);
            }
        }
    }
}
/// # Safety
/// The CPU gate (avx2_ok()). `raw` must hold the encoded activation of `n` elements of `kind.act()` (>=
/// activation_bytes(n)), aligned for its element type, and `row` must be a whole weight row (>= row_bytes(n)). Every
/// caller derives both from a NativeActivation (quantize() enforces bytes <= BYTES; check() pins n) and a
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
            ActKind::Zero => {
                let y = std::slice::from_raw_parts(raw.as_ptr().cast::<Q8Zero>(), n / 32);
                dot_zero_blocks(kind, row, y).expect("a Zero-encoded kind")
            }
            ActKind::K => {
                let y = std::slice::from_raw_parts(raw.as_ptr().cast::<Q8K>(), n / 256);
                dot_k_blocks(kind, row, y).expect("a K-encoded kind")
            }
        }
    }
}
