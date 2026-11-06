//! Moved out of the parent module by STRA-338: fn quantize_raw, fn dot_raw.

#[allow(unused_imports)]
use super::*;

// Callers own initialized aligned banks and admit geometry before this private leaf.
/// # Safety
/// The CPU gate (avx2_ok()). `dst` extent and alignment are asserted here: it must hold `activation_bytes(x.len())` bytes and be
/// aligned for the element it is reinterpreted as (2 for u16/Q8Zero/Q8One, 4 for Q8K). Callers: NativeActivation (bytes at
/// offset 0 of a repr(C, align(64)) struct) and Split.hq rows (offset pinned by the const assert in rust_general_pool).
pub(in super::super) unsafe fn quantize_raw(kind: Kind, x: &[f32], dst: &mut [u8]) {
    unsafe {
        let need = kind.activation_bytes(x.len()).expect("admitted activation geometry");
        let align = match kind.act() {
            ActKind::F32 => 1,
            ActKind::K => std::mem::align_of::<Q8K>(),
            _ => std::mem::align_of::<u16>(),
        };
        assert!(dst.len() >= need && dst.as_ptr().align_offset(align) == 0);
        match kind.act() {
            ActKind::F32 => std::ptr::copy_nonoverlapping(x.as_ptr().cast::<u8>(), dst.as_mut_ptr(), x.len() * 4),
            ActKind::F16 | ActKind::Bf16 => {
                let v = std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u16>(), x.len());
                if kind.act() == ActKind::Bf16 && super::super::rust_ggml_native::convert_bf16(x, v) {
                    return;
                }
                for (&x, v) in x.iter().zip(v) {
                    *v = if kind.act() == ActKind::F16 {
                        to_half(x)
                    } else {
                        let b = x.to_bits();
                        if b & 0x7fffffff > 0x7f800000 {
                            ((b >> 16) | 64) as u16
                        } else {
                            (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
                        }
                    };
                }
            }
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
/// # Safety
/// The CPU gate (avx2_ok()). `raw` must hold the encoded activation of `n` elements of `kind.act()` (>= activation_bytes(n)),
/// aligned for its element type, and `row` must be a whole weight row (>= row_bytes(n)). Every caller derives both from a
/// NativeActivation (quantize() enforces bytes <= BYTES; check() pins n) and a NativeFormat::validate()d row slice; the
/// 4096/1024-byte caps of NativeFormat::new keep the pool's `hq` rows (1024 B) large enough for Zero/One encodings.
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
                match kind {
                    Kind::Q2Zero => q2_generic(row, y),
                    Kind::Q1Zero => q1_dot(row, y),
                    Kind::MxFp4 => super::super::rust_ggml_extra::mxfp4(row, y),
                    Kind::NvFp4 => super::super::rust_ggml_extra::nvfp4(row, y),
                    Kind::Iq4Nl => {
                        let paired = y.len() / 2 * 2;
                        let mut out = [0.0];
                        super::super::rust_iq::iq4nl(&row[..paired * 18], &[&y[..paired]], &mut out, true);
                        if paired < y.len() {
                            let b = &row[paired * 18..];
                            let yy = y[paired];
                            let mut a = 0i32;
                            let mut c = 0i32;
                            for j in 0..16 {
                                a += yy.qs[j] as i32
                                    * super::super::rust_codebooks::KVALUES_IQ4NL[(b[2 + j] & 15) as usize] as i32;
                                c += yy.qs[j + 16] as i32
                                    * super::super::rust_codebooks::KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as i32;
                            }
                            out[0] += (half(yy.d) * half(u16::from_le_bytes([b[0], b[1]]))) * (a + c) as f32;
                        }
                        out[0]
                    }
                    _ => super::super::rust_kq::small_dot(kind.original_id(), row, Some(y), None),
                }
            }
            ActKind::K => {
                let y = std::slice::from_raw_parts(raw.as_ptr().cast::<Q8K>(), n / 256);
                match kind {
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
                    _ => super::super::rust_iq::dot_single(kind.original_id(), row, y),
                }
            }
        }
    }
}
