//! Pins the GR weight binding: only exact finite BF16 containers are accepted, role shapes are frozen, and the final
//! layer has no injection.

use super::{GrRole, HcFile, InputBindingError, TensorSignature, exact_bf16, role_set, validate_descriptor};
#[test]
fn a_fused_file_reads_the_inject_rows_after_the_down_rows() {
    let file = HcFile { layers: 40, dims: leleka_cuda_driver::QWEN4_35B.geometry.dims(), fused: true };
    let [norm, down, up, inject] = role_set(GrRole::Ffn(39), file).unwrap().map(Option::unwrap);
    assert_eq!((norm.columns, up.columns, up.rows), (8192, 256, 8192));
    assert_eq!((down.columns, down.first, down.rows, down.tensor_rows), (8192, 0, 256, 260));
    assert_eq!((inject.first, inject.rows, inject.tensor_rows, inject.role), (256, 4, 260, down.role));
    let last = role_set(GrRole::Final, file).unwrap();
    assert_eq!(last[1].map(|d| (d.columns, d.rows, d.tensor_rows)), Some((8192, 256, 256)));
}
#[test]
fn gr_binding_accepts_only_exact_finite_bf16_containers() {
    for bits in [0, 0x80000000, 0x3f800000, 0x00010000, 0x7f7f0000] {
        assert_eq!(u32::from(exact_bf16(bits).unwrap()) << 16, bits);
    }
    assert_eq!(exact_bf16(0x3f800001), Err(InputBindingError::UnsupportedKind));
    for bits in [0x7f800000, 0xff800000, 0x7fc00000] {
        assert_eq!(exact_bf16(bits), Err(InputBindingError::NonFinite));
    }
}
#[test]
fn gr_binding_freezes_role_shapes_and_final_has_no_injection() {
    let flash = HcFile { layers: 48, dims: leleka_cuda_driver::FLASH_NEXT.geometry.dims(), fused: false };
    assert!(role_set(GrRole::Final, flash).unwrap()[3].is_none());
    assert_eq!(role_set(GrRole::Attention(48), flash), Err(InputBindingError::Range));
    let [_, down, _, inject] = role_set(GrRole::Attention(0), flash).unwrap().map(Option::unwrap);
    assert_eq!((down.columns, down.rows, down.tensor_rows, inject.rows, inject.first), (10_240, 320, 320, 4, 0));
    assert_eq!(
        validate_descriptor(TensorSignature { kind: 30, shape: &[10240, 320], bytes: 6553600 }, 10240, 320, false),
        Ok(())
    );
    assert_eq!(
        validate_descriptor(TensorSignature { kind: 0, shape: &[10240, 320], bytes: 13107200 }, 10240, 320, false),
        Ok(())
    );
    assert_eq!(
        validate_descriptor(TensorSignature { kind: 30, shape: &[320, 10240], bytes: 6553600 }, 10240, 320, false),
        Err(InputBindingError::Geometry)
    );
    // a Q8_0 matrix of the Qwen4 file: 8192 columns are 256 blocks of 34 bytes
    let q8_0 = |bytes| TensorSignature { kind: 8, shape: &[8192, 260], bytes };
    assert_eq!(validate_descriptor(q8_0(260 * 256 * 34), 8192, 260, false), Ok(()));
    assert_eq!(validate_descriptor(q8_0(260 * 256 * 34 + 1), 8192, 260, false), Err(InputBindingError::Geometry));
    assert_eq!(validate_descriptor(TensorSignature { kind: 0, shape: &[10240], bytes: 40960 }, 10240, 1, true), Ok(()));
    assert_eq!(
        validate_descriptor(TensorSignature { kind: 30, shape: &[10240], bytes: 20480 }, 10240, 1, true),
        Err(InputBindingError::UnsupportedKind)
    );
}
