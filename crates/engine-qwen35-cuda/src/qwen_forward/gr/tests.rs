//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;

#[test]
fn gr_preflight_keeps_all_inputs_unchanged_on_shape_or_numeric_refusal() {
    let mut values = vec![-0.0_f32; 4 * 2560];
    let before: Vec<_> = values.iter().map(|v| v.to_bits()).collect();
    assert_eq!(validate_streams(&values), Ok(()));
    assert_eq!(
        validate_streams(&values[..values.len() - 1]),
        Err(Error::InvalidDimension)
    );
    assert_eq!(
        values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        before
    );
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        values[10239] = invalid;
        let before: Vec<_> = values.iter().map(|v| v.to_bits()).collect();
        assert_eq!(validate_streams(&values), Err(Error::NonFinite));
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            before
        );
    }
}

#[test]
fn gr_layer_identity_cannot_substitute_a_different_verified_extent() {
    let layer = LayerId::new(47, Dimension::new(48).unwrap()).unwrap();
    assert_eq!(validate_layer(layer, 48), Ok(()));
    assert_eq!(validate_layer(layer, 49), Err(Error::IdentityMismatch));
    assert_eq!(validate_layer(layer, 47), Err(Error::InvalidLayer));
    assert_eq!(validate_layer(layer, 0), Err(Error::InvalidDimension));
}

fn identity() -> TokenLayer {
    use super::super::contract::{Position, TokenId};
    TokenLayer::new(
        TokenId::new(0, Dimension::new(248_320).unwrap()).unwrap(),
        Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap(),
        LayerId::new(0, Dimension::new(48).unwrap()).unwrap(),
    )
}

#[test]
fn gr_candidate_quiet_nan_refuses_late_failure_without_stream_publication() {
    let caller = vec![-0.0_f32; 4 * 2560];
    let before: Vec<_> = caller.iter().map(|v| v.to_bits()).collect();
    let mut candidate = vec![1.0_f32; 4 * 2560];
    candidate[10239] = f32::from_bits(0x7fc0_0000);
    assert!(matches!(
        InjectedResidual::from_candidates(
            identity(),
            BindingIdentity::test_identity(),
            GrRole::Attention(0),
            candidate.into_boxed_slice()
        ),
        Err(Error::NonFinite)
    ));
    assert_eq!(
        caller.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        before
    );
    let accepted = InjectedResidual::from_candidates(
        identity(),
        BindingIdentity::test_identity(),
        GrRole::Attention(0),
        caller.into_boxed_slice(),
    )
    .unwrap();
    assert_eq!(
        accepted
            .streams()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        before
    );
    assert_eq!(accepted.identity(), identity());
}

#[test]
fn gr_injected_capability_refuses_cross_model_or_wrong_stage_before_read() {
    let binding = BindingIdentity::test_identity();
    let other = BindingIdentity::test_identity();
    let residual = InjectedResidual::from_candidates(
        identity(),
        binding.clone(),
        GrRole::Attention(0),
        vec![-0.0; 10240].into_boxed_slice(),
    )
    .unwrap();
    assert_eq!(
        residual.validate_origin(&binding, GrRole::Attention(0)),
        Ok(())
    );
    for wrong in [GrRole::Ffn(0), GrRole::Attention(1), GrRole::Final] {
        assert_eq!(
            residual.validate_origin(&binding, wrong),
            Err(Error::IdentityMismatch)
        );
    }
    assert_eq!(
        residual.validate_origin(&other, GrRole::Attention(0)),
        Err(Error::IdentityMismatch)
    );
    for role in [GrRole::Attention(1), GrRole::Ffn(1), GrRole::Final] {
        assert!(matches!(
            InjectedResidual::from_candidates(
                identity(),
                binding.clone(),
                role,
                vec![0.0; 10240].into_boxed_slice()
            ),
            Err(Error::IdentityMismatch)
        ));
    }
    assert!(residual.streams().iter().all(|v| v.to_bits() == 0x80000000));
}

#[test]
fn gr_candidate_norm_overflow_oracle_distinguishes_masked_finite_zero() {
    // Offline malformed-domain facts, not a per-request CPU norm/reference.
    let large = f32::from_bits(0x7f7f_ffff);
    let square = large.mul_add(large, 0.0);
    assert!(square.is_infinite());
    let masked_native = (1.0 / (square / 2560.0).sqrt()) * large;
    assert_eq!(masked_native.to_bits(), 0);
    assert_eq!(validate_streams(&vec![masked_native; 4 * 2560]), Ok(()));
    assert_eq!(
        validate_streams(&vec![f32::from_bits(0x7fc0_0000); 4 * 2560]),
        Err(Error::NonFinite)
    );
    assert!((1.0_f32 / 0.0_f32.sqrt()).is_infinite());
}

#[test]
fn gr_candidate_postop_overflow_oracles_require_signal_not_masked_success() {
    // exp(100)>F32_MAX while sigmoid(-100) can hide that overflow as +0.
    let exponential = 100.0_f32.exp();
    assert!(exponential.is_infinite());
    assert_eq!((1.0_f32 / (1.0 + exponential)).to_bits(), 0);
    let product = f32::from_bits(0x7e96_7699); // 1e38, individually finite.
    assert!(product.is_finite());
    let sum = product + product + product + product;
    assert!(sum.is_infinite());
    for output in [f32::from_bits(0x7fc0_0000), sum, exponential] {
        assert_eq!(
            validate_streams(&vec![output; 4 * 2560]),
            Err(Error::NonFinite)
        );
    }
}
