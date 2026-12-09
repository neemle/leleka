//! Pins the GDN weight binding: the epsilon is the Original's exact layer operand, the projection kinds and
//! containers are the closed set, and shapes and row bounds are checked before any read.

use super::{E, NATIVE_EPSILON, TensorSignature, block_range, descriptor, exact_bf16, gdn_placements, kind};
#[test]
fn epsilon_is_exact_original_layer_operand() {
    assert_eq!(NATIVE_EPSILON.to_bits(), 0x358637bd);
    let admitted_nearby_metadata = 1.0e-6_f64 + 5.0e-13;
    assert_ne!((admitted_nearby_metadata as f32).to_bits(), NATIVE_EPSILON.to_bits());
}
#[test]
fn closed_projection_kinds_and_exact_containers() {
    for k in [0, 8, 12, 13, 14, 20, 23, 30] {
        assert!(kind(k, false).is_ok());
    }
    for k in [1, 18, 21, 22, 42, u32::MAX] {
        assert_eq!(kind(k, false), Err(E::UnsupportedKind));
    }
    for k in [8, 12, 13, 14, 20, 23] {
        assert_eq!(kind(k, true), Err(E::UnsupportedKind));
    }
    assert_eq!(exact_bf16(0x80000000), Ok(0x8000));
    assert_eq!(exact_bf16(0x3f800001), Err(E::UnsupportedKind));
    assert_eq!(exact_bf16(0x7f800000), Err(E::NonFinite));
}
#[test]
fn a_fused_file_places_the_gate_after_qkv_and_beta_before_alpha() {
    let q4 = gdn_placements(leleka_cuda_driver::QWEN4_35B.geometry.dims(), true);
    let rows = q4.map(|(_, columns, place)| (columns, place));
    assert_eq!(rows[0], (2048, [0, 8192, 12_288]));
    assert_eq!(rows[1], (2048, [8192, 4096, 12_288]));
    assert_eq!(rows[2], (2048, [32, 32, 64]));
    assert_eq!(rows[3], (2048, [0, 32, 64]));
    assert_eq!(rows[4], (4096, [0, 2048, 2048]));
    let flash = gdn_placements(leleka_cuda_driver::FLASH_NEXT.geometry.dims(), false);
    let flash = flash.map(|(_, columns, place)| (columns, place));
    assert_eq!(flash[0], (2560, [0, 10_240, 10_240]));
    assert_eq!(flash[1], (2560, [0, 6144, 6144]));
    assert_eq!(flash[2], (2560, [0, 48, 48]));
    assert_eq!(flash[4], (6144, [0, 2560, 2560]));
}
#[test]
fn fixed_shapes_and_bounded_rows_before_read() {
    assert_eq!(
        descriptor(TensorSignature { kind: 30, shape: &[2560, 10240], bytes: 52428800 }, 2560, 10240, false),
        Ok(())
    );
    assert_eq!(
        descriptor(TensorSignature { kind: 30, shape: &[10240, 2560], bytes: 52428800 }, 2560, 10240, false),
        Err(E::Geometry)
    );
    assert_eq!(
        descriptor(TensorSignature { kind: 13, shape: &[2560, 48], bytes: 84480 }, 2560, 48, true),
        Err(E::UnsupportedKind)
    );
    for (first, count) in [(0, 0), (0, 65), (usize::MAX, 1), (10239, 2)] {
        assert_eq!(block_range(first, count, 10240), Err(E::Range));
    }
    assert_eq!(block_range(10176, 64, 10240), Ok(()));
}
