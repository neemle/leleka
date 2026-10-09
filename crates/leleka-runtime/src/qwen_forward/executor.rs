//! Ordered Qwen composition. Until the downstream stage owners replace their
//! fail-closed shells, the first unsupported stage aborts and the transaction
//! is dropped without publishing session state.
#![allow(dead_code)]

use super::{
    contract::{Dimension, Error, LayerId, Position, Result, Stage, TokenId},
    gdn::GdnStage,
    gr::{GrStage, InjectedResidual, ResidualReady},
    input::InputStage,
    moe_expert::MoeExpertStage,
    moe_route::MoeRouteStage,
    session::{QwenSession, QwenStepTxn},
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
            txn.stage_input(input)?;

            // Consume the real first attention producer. Later stages remain
            // explicit refusals until their typed providers are implemented.
            let descriptor = binding
                .ordered_layers()
                .first()
                .ok_or(Error::InvalidDimension)?;
            let layer = LayerId::new(u64::from(descriptor.index()), layer_bound)?;
            let residual = read_layer_attention(binding, layer, None, txn)?;
            match descriptor.kind() {
                BoundLayerKind::Gdn => {
                    let prior = txn.gdn_prior(layer)?;
                    let mut attention = GdnStage::step(binding, layer, &residual, &prior, txn)?;
                    attention.validate_origin(&binding.identity())?;
                    attention.identity().validate(token, pos, layer)?;
                    let pending = attention.take_pending()?;
                    txn.stage_gdn(&prior, pending)?;
                    let injected = GrStage::inject(
                        binding,
                        &residual,
                        attention.output(),
                        attention.identity(),
                        txn,
                    )?;
                    let ffn = GrStage::read_ffn(binding, layer, &injected, txn)?;
                    let route = MoeRouteStage::route_from_ffn(binding, layer, &ffn, txn)?;
                    let _experts = MoeExpertStage::execute(binding, layer, route, &ffn, txn)?;
                    // The next consumer must inject a complete expert output;
                    // until it exists, no transaction state can be published.
                    Err(Error::Unsupported(Stage::MoeExpert))
                }
                BoundLayerKind::Qsa => Err(Error::Unsupported(Stage::QsaIndex)),
            }
        })
    }

    pub(crate) fn reset(session: &mut QwenSession<'_>) -> Result<()> {
        session.reset()
    }
}

/// The layer-one path consumes and stages the real PLE producer before GR.
/// This helper is also the entry for later layers when their FFN provider is
/// connected; it cannot manufacture a missing preceding residual.
fn read_layer_attention(
    binding: &ModelBinding,
    layer: LayerId,
    previous: Option<&InjectedResidual>,
    txn: &mut QwenStepTxn,
) -> Result<ResidualReady> {
    match layer.get() {
        0 => {
            if previous.is_some() {
                return Err(Error::IdentityMismatch);
            }
            GrStage::apply(binding, layer, txn)
        }
        1 => {
            let previous = previous.ok_or(Error::IdentityMismatch)?;
            let prior = txn.ple_prior()?;
            let mut ple = InputStage::apply_ple(binding, previous, &prior, txn)?;
            ple.validate_origin(&binding.identity())?;
            ple.identity()
                .validate(txn.token(), txn.position(), layer)?;
            let pending = ple.take_pending()?;
            txn.stage_ple(&prior, pending)?;
            GrStage::read_attention_after_ple(binding, layer, &ple, txn)
        }
        _ => GrStage::read_attention(
            binding,
            layer,
            previous.ok_or(Error::IdentityMismatch)?,
            txn,
        ),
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
