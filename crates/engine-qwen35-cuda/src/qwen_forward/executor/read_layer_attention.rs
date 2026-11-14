//! The GR attention read of one layer of a step: layer 0 applies, layer 1 consumes the PLE producer first, later
//! layers read from the previous residual. Also the micro-window variants and the layer-plan and descriptor
//! validation.

use super::{
    BoundLayerKind, DenseWeightCache, Dimension, Error, ForwardPhase, GrRead, GrStage, InjectedResidual, InputStage,
    LayerId, ModelBinding, QwenStepTxn, Result, diagnose,
};

/// The layer-one path consumes and stages the real PLE producer before GR.
/// This helper is also the entry for later layers when their FFN provider is
/// connected; it cannot manufacture a missing preceding residual.
pub(super) fn read_layer_attention<'cache, 'ctx>(
    binding: &ModelBinding,
    layer: LayerId,
    previous: Option<&InjectedResidual>,
    txn: &mut QwenStepTxn,
    cache: Option<&'cache DenseWeightCache<'ctx>>,
) -> Result<GrRead<'cache, 'ctx>> {
    match layer.get() {
        0 => {
            if previous.is_some() {
                return Err(Error::IdentityMismatch);
            }
            GrStage::apply(binding, layer, txn, cache)
        }
        1 => read_layer_one(binding, layer, previous, txn, cache),
        _ => GrStage::read_attention(binding, layer, previous.ok_or(Error::IdentityMismatch)?, txn, cache),
    }
}

/// Layer one consumes and stages the real PLE producer before the GR attention read.
fn read_layer_one<'cache, 'ctx>(
    binding: &ModelBinding,
    layer: LayerId,
    previous: Option<&InjectedResidual>,
    txn: &mut QwenStepTxn,
    cache: Option<&'cache DenseWeightCache<'ctx>>,
) -> Result<GrRead<'cache, 'ctx>> {
    let previous = previous.ok_or(Error::IdentityMismatch)?;
    let prior = txn.ple_prior()?;
    let mut ple = diagnose(
        ForwardPhase::Ple,
        layer.get(),
        txn.position(),
        InputStage::apply_ple_cached(binding, previous, &prior, txn, cache),
    )?;
    ple.validate_origin(&binding.identity())?;
    ple.identity().validate(txn.token(), txn.position(), layer)?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if super::super::oracle_capture::enabled() {
        super::super::oracle_capture::stage_f32(1, "ple_residual", ple.streams())?;
    }
    let pending = ple.take_pending()?;
    txn.stage_ple(&prior, pending)?;
    GrStage::read_attention_after_ple(binding, layer, &ple, txn, cache)
}

/// A layer about to be read together with the residual left by the layer before it (none for the first layer).
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub(super) struct LayerEntry<'a> {
    pub(super) layer: LayerId,
    pub(super) previous: Option<&'a InjectedResidual>,
}

/// Mint the actual row input without performing a scalar GR read. The real
/// layer-one PLE history still advances in chronological transaction order;
/// the caller completes GR only after collecting the genuine micro-window.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn prepare_layer_attention_micro(
    binding: &ModelBinding,
    entry: LayerEntry<'_>,
    txn: &mut QwenStepTxn,
    cache: &DenseWeightCache<'_>,
    ple_micro: Option<&mut super::super::input::PleMicroBatchReady<'_>>,
) -> Result<super::super::gr::GrMicroInput> {
    let LayerEntry { layer, previous } = entry;
    match layer.get() {
        0 => {
            if previous.is_some() {
                return Err(Error::IdentityMismatch);
            }
            GrStage::prepare_micro_initial(binding, layer, txn)
        }
        1 => prepare_layer_one_micro(binding, entry, txn, cache, ple_micro),
        _ => GrStage::prepare_micro_after_ffn(binding, layer, previous.ok_or(Error::IdentityMismatch)?, txn),
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn prepare_layer_one_micro(
    binding: &ModelBinding,
    entry: LayerEntry<'_>,
    txn: &mut QwenStepTxn,
    cache: &DenseWeightCache<'_>,
    ple_micro: Option<&mut super::super::input::PleMicroBatchReady<'_>>,
) -> Result<super::super::gr::GrMicroInput> {
    let LayerEntry { layer, previous } = entry;
    let previous = previous.ok_or(Error::IdentityMismatch)?;
    let prior = txn.ple_prior()?;
    let mut ple = diagnose(
        ForwardPhase::Ple,
        layer.get(),
        txn.position(),
        match ple_micro {
            Some(batch) => batch.take_ready(binding, previous, &prior, txn),
            None => InputStage::apply_ple_cached(binding, previous, &prior, txn, Some(cache)),
        },
    )?;
    ple.validate_origin(&binding.identity())?;
    ple.identity().validate(txn.token(), txn.position(), layer)?;
    let pending = ple.take_pending()?;
    txn.stage_ple(&prior, pending)?;
    GrStage::prepare_micro_after_ple(binding, layer, &ple, txn)
}

pub(super) fn validate_layer_plan(binding: &ModelBinding) -> Result<Dimension> {
    validate_descriptors(
        binding.layer_count(),
        binding.ordered_layers().iter().map(|layer| (layer.index(), layer.kind())),
    )
}

pub(super) fn validate_descriptors(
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
