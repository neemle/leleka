//! Fixed GR admission seam. CUDA math candidates live in gr_fixed.ptx; the
//! stage stays closed until qualified dispatch and intermediate validation land.
#![allow(dead_code)]

use super::contract::{Dimension, Error, LayerId, Result, Stage, TokenLayer};
use super::input::ResidualStreams;
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::ModelBinding;

pub(super) struct ResidualReady {
    identity: TokenLayer,
    streams: Box<[f32]>,
}

impl ResidualReady {
    fn from_candidates(identity: TokenLayer, streams: Box<[f32]>) -> Result<Self> {
        validate_streams(&streams)?;
        Ok(Self { identity, streams })
    }
    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(super) fn streams(&self) -> &[f32] {
        &self.streams
    }
}

pub(crate) struct GrStage;

impl GrStage {
    pub(super) fn apply(
        binding: &ModelBinding,
        layer: LayerId,
        streams: &ResidualStreams,
        txn: &mut QwenStepTxn,
    ) -> Result<ResidualReady> {
        txn.validate_binding(&binding.identity())?;
        validate_layer(layer, binding.layer_count())?;
        validate_streams(streams.values())?;
        let input = txn.input()?;
        txn.validate_input(input.token(), input.position())?;
        // Candidate kernels encode invalid intermediates as quiet NaN. Every
        // completed intermediate must be checked before the next operation;
        // from_candidates then validates all four streams before publication.
        // Qualified dispatch and actual retained GR weights are still absent.
        Err(Error::Unsupported(Stage::Gr))
    }
}

fn validate_layer(layer: LayerId, count: u32) -> Result<()> {
    let expected = LayerId::new(u64::from(layer.get()), Dimension::new(u64::from(count))?)?;
    if expected != layer {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
fn validate_streams(values: &[f32]) -> Result<()> {
    if values.len() != 4 * 2560 {
        return Err(Error::InvalidDimension);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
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
            Position::new(0, Dimension::new(262_144).unwrap()).unwrap(),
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
            ResidualReady::from_candidates(identity(), candidate.into_boxed_slice()),
            Err(Error::NonFinite)
        ));
        assert_eq!(
            caller.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            before
        );
        let accepted =
            ResidualReady::from_candidates(identity(), caller.into_boxed_slice()).unwrap();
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
}
