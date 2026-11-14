//! Pins the GR weight binding: only exact finite BF16 containers are accepted, role shapes are frozen, and the final
//! layer has no injection.

use super::{GrRole, InputBindingError, TensorSignature, exact_bf16, role_set, validate_descriptor};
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
    assert!(role_set(GrRole::Final, 48).unwrap()[3].is_none());
    assert_eq!(role_set(GrRole::Attention(48), 48), Err(InputBindingError::Range));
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
    assert_eq!(validate_descriptor(TensorSignature { kind: 0, shape: &[10240], bytes: 40960 }, 10240, 1, true), Ok(()));
    assert_eq!(
        validate_descriptor(TensorSignature { kind: 30, shape: &[10240], bytes: 20480 }, 10240, 1, true),
        Err(InputBindingError::UnsupportedKind)
    );
}
