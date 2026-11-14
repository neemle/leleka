//! Gather of one expert's matrices into the admitted bank (STRA-338 size: extract-method only).

use super::layer_walk::{ExpertGroup, Walk, WalkOwners};
use super::{
    Cell, ChunkFfnRow, DeviceBuffer, Error, LayerId, ModelBinding, MoeExpertSelection, MoeExpertWeights, MoeMatrixRole,
    MoeWeightDescriptor, OriginalMmqLayer, Pair, QwenChunkTxn, Result, Stage, binding_error, mmq_error,
    original_dual_layout,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;

impl<'ctx> Walk<'_, '_, 'ctx> {
    /// Gather one expert's three matrices into the admitted bank, from the adaptive owner or its staged slot.
    pub(super) fn gather_expert<F: FnMut() -> bool>(
        &self,
        group: ExpertGroup<'_>,
        owners: &mut WalkOwners<'_, '_, 'ctx, '_, '_, F>,
        ephemeral_slot: Option<usize>,
    ) -> Result<()> {
        let ExpertGroup { expert, pairs } = group;
        let _origin = owners.packets.group(u32::try_from(expert).map_err(|_| Error::Overflow)?, pairs)?;
        let mut members = Vec::new();
        members.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
        let first = pairs.first().ok_or(Error::IdentityMismatch)?;
        let row = self.rows.get(first.row).ok_or(Error::IdentityMismatch)?;
        let (keys, formats, charge) = gather_layouts(self.binding, row, first)?;
        self.fill_members(pairs, &mut members)?;
        owners.cache.reserve_mmq_transient(self.binding, self.context, charge)?;
        self.binding.with_moe_routed_source(&members, binding_error, |source| {
            check_expert_keys(source, &keys, pairs.len())?;
            self.gather_source(source, GatheredExpert { formats, pairs, ephemeral_slot }, owners)
        })
    }

    fn fill_members<'p>(&'p self, pairs: &[Pair], members: &mut Vec<(&'p MoeExpertWeights, usize)>) -> Result<()> {
        for pair in pairs {
            let row = self.rows.get(pair.row).ok_or(Error::IdentityMismatch)?;
            self.txn.validate_ffn_row(self.txn.micro_row_index(pair.row)?, self.layer, row)?;
            members.push((&row.row().weights, pair.slot));
        }
        Ok(())
    }

    fn gather_source<F: FnMut() -> bool>(
        &self,
        source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'_, '_>,
        gathered: GatheredExpert<'_>,
        owners: &mut WalkOwners<'_, '_, 'ctx, '_, '_, F>,
    ) -> Result<()> {
        let GatheredExpert { formats, pairs, ephemeral_slot } = gathered;
        let WalkOwners { mmq_layer: activation, cache, cancelled, .. } = owners;
        let binding = self.binding;
        let cancel_observed = Cell::new(false);
        let mut observed_cancel = crate::qwen_forward::moe_weight_cache::observe_cancel(&cancel_observed, cancelled);
        let consume =
            |raw: [&DeviceBuffer<'ctx>; 3],
             health: &crate::qwen_forward::moe_weight_cache::RoutedSourceHealth<'_, '_>,
             source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'_, '_>| {
                self.stage_gathered(activation, formats, raw, &mut observed_cancel)?;
                self.confirm_gather(health, source, &mut observed_cancel, pairs)
            };
        match ephemeral_slot {
            Some(slot) => cache.with_ephemeral_triplet_routed_source(
                crate::qwen_forward::moe_weight_cache::TripletLoanRequest { binding, member: 0, slot },
                source,
                &cancel_observed,
                consume,
            ),
            None => cache.with_adaptive_triplet_routed_source(binding, source, 0, consume),
        }
    }

    /// The genuine bytes are retained in the admitted bank, not a synthetic MmqWeights view.
    fn stage_gathered(
        &self,
        activation: &mut OriginalMmqLayer<'_, 'ctx>,
        formats: [leleka_cuda_driver::MmqFormat; 3],
        raw: [&DeviceBuffer<'ctx>; 3],
        observed_cancel: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        if observed_cancel() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        activation.stage_expert(formats, raw).map_err(mmq_error)
    }

    /// The actual staging owner can be reused only after this confirmed gather + source/current-row health boundary.
    fn confirm_gather(
        &self,
        health: &crate::qwen_forward::moe_weight_cache::RoutedSourceHealth<'_, '_>,
        source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'_, '_>,
        observed_cancel: &mut impl FnMut() -> bool,
        pairs: &[Pair],
    ) -> Result<()> {
        source.finish().map_err(binding_error)?;
        health.validate(self.binding, self.context)?;
        if observed_cancel() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        revalidate_rows(self.txn, self.layer, self.rows, pairs)
    }
}

/// One gathered expert: its routed pairs, the formats of its three matrices and the ephemeral slot it was staged
/// in (none for a resident expert).
#[derive(Clone, Copy)]
struct GatheredExpert<'a> {
    formats: [leleka_cuda_driver::MmqFormat; 3],
    pairs: &'a [Pair],
    ephemeral_slot: Option<usize>,
}

type ExpertLayouts = ([MoeWeightDescriptor; 3], [leleka_cuda_driver::MmqFormat; 3], usize);

/// The Gate/Up/Down descriptors of one expert, their formats and the summed byte charge.
pub(super) fn gather_layouts(binding: &ModelBinding, row: &ChunkFfnRow, first: &Pair) -> Result<ExpertLayouts> {
    let selection = MoeExpertSelection::Routed { slot: first.slot };
    let descriptor = |role| binding.moe_weight_descriptor(&row.row().weights, selection, role).map_err(binding_error);
    let keys = [descriptor(MoeMatrixRole::Gate)?, descriptor(MoeMatrixRole::Up)?, descriptor(MoeMatrixRole::Down)?];
    let layouts = [layout(keys[0])?, layout(keys[1])?, layout(keys[2])?];
    let formats = layouts.map(|(format, _)| format);
    let charge =
        layouts.into_iter().try_fold(0usize, |sum, (_, bytes)| sum.checked_add(bytes).ok_or(Error::Overflow))?;
    Ok((keys, formats, charge))
}

/// Every grouped member must name the expected whole expert triplet.
pub(super) fn check_expert_keys(
    source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'_, '_>,
    keys: &[MoeWeightDescriptor; 3],
    members: usize,
) -> Result<()> {
    for (role_index, role) in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down].into_iter().enumerate() {
        let key = source.descriptor(0, role).map_err(binding_error)?;
        if key != keys[role_index] {
            return Err(Error::IdentityMismatch);
        }
        for member in 1..members {
            if source.descriptor(member, role).map_err(binding_error)? != key {
                return Err(Error::IdentityMismatch);
            }
        }
    }
    Ok(())
}

pub(super) fn revalidate_rows(
    txn: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
) -> Result<()> {
    for pair in pairs {
        let row = rows.get(pair.row).ok_or(Error::IdentityMismatch)?;
        txn.validate_ffn_row(txn.micro_row_index(pair.row)?, layer, row)?;
    }
    Ok(())
}

fn layout(key: MoeWeightDescriptor) -> Result<(leleka_cuda_driver::MmqFormat, usize)> {
    original_dual_layout(key)?.ok_or(Error::InvalidDimension)
}
