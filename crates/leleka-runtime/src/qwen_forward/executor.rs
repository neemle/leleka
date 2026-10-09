//! Ordered Qwen composition. Until the downstream stage owners replace their
//! fail-closed shells, the first unsupported stage aborts and the transaction
//! is dropped without publishing session state.
#![allow(dead_code)]

use super::{
    contract::{Dimension, Error, LayerId, Position, Result, Stage, TokenId},
    gr::GrStage,
    input::InputStage,
    session::QwenSession,
};
use crate::model_binding::qwen4exp_input::{BoundLayerKind, ModelBinding};

pub(crate) struct QwenForward;

impl QwenForward {
    pub(crate) fn step(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
    ) -> Result<TokenId> {
        session.transact(token, pos, &binding.identity(), |txn| {
            // Validate the complete producer-bound descriptor sequence before
            // touching any model rows or invoking a stage.
            let layer_bound = validate_layer_plan(binding)?;

            let input = InputStage::consume(binding, token, pos, txn)?;
            let input = txn.stage_input(input)?;

            // The current GR owner is an explicit Unsupported shell. Calling
            // it first preserves the exact provider refusal and drops this
            // pending input; no layer is skipped or replaced with fallback math.
            let descriptor = binding
                .ordered_layers()
                .first()
                .ok_or(Error::InvalidDimension)?;
            let layer = LayerId::new(u64::from(descriptor.index()), layer_bound)?;
            let _residual = GrStage::apply(binding, layer, input.streams(), txn)?;
            match descriptor.kind() {
                BoundLayerKind::Gdn => Err(Error::Unsupported(Stage::Gdn)),
                BoundLayerKind::Qsa => Err(Error::Unsupported(Stage::QsaIndex)),
            }
        })
    }

    pub(crate) fn reset(session: &mut QwenSession<'_>) -> Result<()> {
        session.reset()
    }
}

fn validate_layer_plan(binding: &ModelBinding) -> Result<Dimension> {
    validate_descriptors(
        binding.layer_count(),
        binding
            .ordered_layers()
            .iter()
            .map(|layer| (layer.index(), layer.kind())),
    )
}

fn validate_descriptors(
    count: u32,
    descriptors: impl ExactSizeIterator<Item = (u32, BoundLayerKind)>,
) -> Result<Dimension> {
    let bound = Dimension::new(u64::from(count))?;
    let expected_len = usize::try_from(count).map_err(|_| Error::Overflow)?;
    if descriptors.len() != expected_len {
        return Err(Error::InvalidDimension);
    }
    for (index, (layer_index, kind)) in descriptors.enumerate() {
        let expected = u32::try_from(index).map_err(|_| Error::Overflow)?;
        if layer_index != expected {
            return Err(Error::InvalidLayer);
        }
        let _checked = LayerId::new(u64::from(layer_index), bound)?;
        match kind {
            BoundLayerKind::Gdn | BoundLayerKind::Qsa => {}
        }
    }
    Ok(bound)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_validation_requires_the_exact_contiguous_closed_sequence() {
        assert_eq!(
            validate_descriptors(
                3,
                [
                    (0, BoundLayerKind::Gdn),
                    (1, BoundLayerKind::Qsa),
                    (2, BoundLayerKind::Gdn),
                ]
                .into_iter(),
            ),
            Ok(Dimension::new(3).unwrap())
        );
        assert_eq!(
            validate_descriptors(
                2,
                [(0, BoundLayerKind::Gdn), (0, BoundLayerKind::Qsa)].into_iter(),
            ),
            Err(Error::InvalidLayer)
        );
        assert_eq!(
            validate_descriptors(
                2,
                [(0, BoundLayerKind::Gdn), (2, BoundLayerKind::Qsa)].into_iter(),
            ),
            Err(Error::InvalidLayer)
        );
        assert_eq!(
            validate_descriptors(
                1,
                [(0, BoundLayerKind::Qsa), (1, BoundLayerKind::Gdn)].into_iter()
            ),
            Err(Error::InvalidDimension)
        );
        assert_eq!(
            validate_descriptors(0, std::iter::empty()),
            Err(Error::InvalidDimension)
        );
    }
}
