//! Original prompt MMQ consumers of actual adaptive or completed staging slots.
//! Cache policy and staging ownership stay outside the MMQ numerical products.
use super::*;
use crate::qwen_forward::moe_weight_cache::original_dual_layout;
use leleka_cuda_driver::{MmqWorkspace, OriginalMmqLayer};

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_adaptive_groups<'ctx>(
    txn: &QwenChunkTxn<'_, 'ctx>,
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    layer: LayerId,
    rows: &[ChunkFfnRow],
    groups: &[Vec<Pair>],
    cache: &mut MoeWeightCache<'ctx>,
    workspace: &mut MmqWorkspace<'ctx>,
    inputs: &[f32],
    packets: &mut SlotPacks<'_, '_, 'ctx>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<()> {
    cache.validate(binding, context)?;
    if !cache.has_original_prompt_mmq()
        || !cache.uses_strata_adaptive_experts()
        || txn.is_mtp_verification()?
        || rows.is_empty()
        || u32::try_from(rows.len()).map_err(|_| Error::Overflow)?
            > workspace.original_expert_capacity().map_err(mmq_error)?
        || rows.len() != txn.micro_len()?
        || groups.len() != 512
    {
        return Err(Error::IdentityMismatch);
    }
    let ephemeral = cache.ephemeral_routed_owner(binding, context)?;
    let operation =
        execute_inner(txn, context, binding, layer, rows, groups, cache, workspace, inputs, packets, cancelled);
    // Even an identity, numeric, copy, or cancellation refusal drains all real
    // pending events. Healthy idle allocations remain owned for the next layer.
    let cleanup = ephemeral.try_borrow_mut().map_err(|_| Error::IdentityMismatch).and_then(|mut owner| owner.drain());
    if context.is_poisoned() || matches!(&cleanup, Err(Error::CudaExecution)) {
        cache.note_transport_failure();
    }
    operation.and(cleanup)
}

#[allow(clippy::too_many_arguments)]
fn execute_inner<'ctx>(
    txn: &QwenChunkTxn<'_, 'ctx>,
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    layer: LayerId,
    rows: &[ChunkFfnRow],
    groups: &[Vec<Pair>],
    cache: &mut MoeWeightCache<'ctx>,
    workspace: &mut MmqWorkspace<'ctx>,
    inputs: &[f32],
    packets: &mut SlotPacks<'_, '_, 'ctx>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<()> {
    let mut counts = Vec::new();
    counts.try_reserve_exact(512).map_err(|_| Error::InputAllocation)?;
    let mut sorted_rows = Vec::new();
    sorted_rows
        .try_reserve_exact(rows.len().checked_mul(K).ok_or(Error::Overflow)?)
        .map_err(|_| Error::InputAllocation)?;
    for pairs in groups.iter().filter(|pairs| !pairs.is_empty()) {
        counts.push(u32::try_from(pairs.len()).map_err(|_| Error::Overflow)?);
        for pair in pairs {
            sorted_rows.push(u32::try_from(pair.row).map_err(|_| Error::Overflow)?);
        }
    }
    // Authenticate every actual row/group before the first device command.
    // Frequency/event policy still runs at its original point below.
    for (index, row) in rows.iter().enumerate() {
        txn.validate_ffn_row(txn.micro_row_index(index)?, layer, row)?;
    }
    for (expert, pairs) in groups.iter().enumerate().filter(|(_, pairs)| !pairs.is_empty()) {
        let _ = packets.group(u32::try_from(expert).map_err(|_| Error::Overflow)?, pairs)?;
    }
    let mut source = workspace
        .prepare_original_expert_layer(
            inputs,
            u32::try_from(rows.len()).map_err(|_| Error::Overflow)?,
            &counts,
            &sorted_rows,
        )
        .map_err(mmq_error)?;
    cache.poll_strata_adaptive(binding, false)?;
    for (index, row) in rows.iter().enumerate() {
        txn.validate_ffn_row(txn.micro_row_index(index)?, layer, row)?;
        cache.observe_strata_adaptive_row(binding, &row.row().weights)?;
    }
    // Fixed metadata, independent of route frequency. No logical residency
    // entry is minted: true means the real adaptive owner can loan the triplet.
    let mut resident = [false; 512];
    let mut misses = [0usize; 512];
    let mut miss_count = 0;
    let mut maximum_charge = 0usize;
    for (expert, pairs) in groups.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
        let _ = packets.group(u32::try_from(expert).map_err(|_| Error::Overflow)?, pairs)?;
        let first = pairs[0];
        let row = rows.get(first.row).ok_or(Error::IdentityMismatch)?;
        let mut charge = 0usize;
        for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down] {
            let key = binding
                .moe_weight_descriptor(&row.row().weights, MoeExpertSelection::Routed { slot: first.slot }, role)
                .map_err(binding_error)?;
            if key.layer != layer.get() || key.expert != Some(expert as u32) {
                return Err(Error::IdentityMismatch);
            }
            let (_, bytes) = original_dual_layout(key)?.ok_or(Error::InvalidDimension)?;
            charge = charge.checked_add(bytes).ok_or(Error::Overflow)?;
        }
        maximum_charge = maximum_charge.max(charge);
        resident[expert] = cache.strata_adaptive_resident(
            binding,
            &row.row().weights,
            MoeExpertSelection::Routed { slot: first.slot },
        )?;
        if !resident[expert] {
            misses[miss_count] = expert;
            miss_count += 1;
        }
    }
    // Genuine padded destinations coexist with all actual staging/resident
    // owners. The cache guard adds the unchanged independent 128MiB reserve.
    cache.reserve_mmq_transient(binding, context, maximum_charge)?;
    let owner = cache.ephemeral_routed_owner(binding, context)?;
    let capacity = owner.try_borrow().map_err(|_| Error::IdentityMismatch)?.slot_count();
    if !matches!(capacity, 2 | 8 | 16) {
        return Err(Error::IdentityMismatch);
    }
    let mut slots = [None; 16];
    let mut next = 0usize;
    for (slot, directory) in slots[..capacity].iter_mut().enumerate() {
        if next == miss_count {
            break;
        }
        let expert = misses[next];
        stage(cache, context, binding, rows, &groups[expert], slot, cancelled)?;
        *directory = Some(expert);
        next += 1;
    }
    // Literal prompt order: residents and staged misses share one ID walk.
    // The real bank retains gathered bytes until the <=16-expert numerical run.
    let mut staged_experts = [0usize; 16];
    let mut staged_count = 0usize;
    let used_count = counts.len();
    let mut consumed = 0usize;
    for (expert, pairs) in groups.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let slot = if resident[expert] {
            None
        } else {
            let slot =
                slots[..capacity].iter().position(|entry| *entry == Some(expert)).ok_or(Error::IdentityMismatch)?;
            owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.wait(slot, binding)?;
            Some(slot)
        };
        gather_expert(txn, context, binding, layer, rows, expert, pairs, cache, &mut source, packets, slot, cancelled)?;
        staged_experts[staged_count] = expert;
        staged_count += 1;
        consumed += 1;
        if staged_count == 16 || consumed == used_count {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            {
                let finite = source.run_group().map_err(mmq_error)?;
                for (group_index, expert) in staged_experts[..staged_count].iter().copied().enumerate() {
                    let pairs = &groups[expert];
                    let origin = packets.group(u32::try_from(expert).map_err(|_| Error::Overflow)?, pairs)?;
                    packets.copy_group(
                        &origin,
                        |destinations| {
                            finite.copy_expert_down_columns_to_slots(group_index, destinations).map_err(mmq_error)?;
                            // Each genuine source scope was explicitly finished after
                            // its completed gather. Revalidate current model/context
                            // before the actual packet owner publishes coverage.
                            cache.validate(binding, context)
                        },
                        cancelled,
                    )?;
                }
            }
            source.finish_group().map_err(mmq_error)?;
            staged_count = 0;
        }
        if let Some(slot) = slot {
            slots[slot] = None;
            if next < miss_count {
                let expert = misses[next];
                stage(cache, context, binding, rows, &groups[expert], slot, cancelled)?;
                slots[slot] = Some(expert);
                next += 1;
            }
        }
    }
    if next != miss_count || slots[..capacity].iter().any(Option::is_some) {
        return Err(Error::IdentityMismatch);
    }
    source.finish().map_err(mmq_error)?;
    cache.validate(binding, context)
}

fn stage(
    cache: &MoeWeightCache<'_>,
    context: &Context<'_>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
    slot: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<()> {
    if cancelled() {
        return Err(Error::Unsupported(Stage::Executor));
    }
    let first = pairs.first().ok_or(Error::IdentityMismatch)?;
    let row = rows.get(first.row).ok_or(Error::IdentityMismatch)?;
    let members = [(&row.row().weights, first.slot)];
    let owner = cache.ephemeral_routed_owner(binding, context)?;
    binding.with_moe_routed_source(&members, binding_error, |source| {
        owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.stage(slot, binding, source, 0)
    })
}

#[allow(clippy::too_many_arguments)]
fn gather_expert<'ctx>(
    txn: &QwenChunkTxn<'_, 'ctx>,
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    layer: LayerId,
    rows: &[ChunkFfnRow],
    expert: usize,
    pairs: &[Pair],
    cache: &mut MoeWeightCache<'ctx>,
    activation: &mut OriginalMmqLayer<'_, 'ctx>,
    packets: &mut SlotPacks<'_, '_, 'ctx>,
    ephemeral_slot: Option<usize>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<()> {
    let origin = packets.group(u32::try_from(expert).map_err(|_| Error::Overflow)?, pairs)?;
    let mut members = Vec::new();
    members.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
    let first = pairs.first().ok_or(Error::IdentityMismatch)?;
    let row = rows.get(first.row).ok_or(Error::IdentityMismatch)?;
    let descriptor = |role| {
        binding
            .moe_weight_descriptor(&row.row().weights, MoeExpertSelection::Routed { slot: first.slot }, role)
            .map_err(binding_error)
    };
    let keys = [descriptor(MoeMatrixRole::Gate)?, descriptor(MoeMatrixRole::Up)?, descriptor(MoeMatrixRole::Down)?];
    let layouts = [
        original_dual_layout(keys[0])?.ok_or(Error::InvalidDimension)?,
        original_dual_layout(keys[1])?.ok_or(Error::InvalidDimension)?,
        original_dual_layout(keys[2])?.ok_or(Error::InvalidDimension)?,
    ];
    let formats = layouts.map(|(format, _)| format);
    let charge =
        layouts.into_iter().try_fold(0usize, |sum, (_, bytes)| sum.checked_add(bytes).ok_or(Error::Overflow))?;
    for pair in pairs {
        let row = rows.get(pair.row).ok_or(Error::IdentityMismatch)?;
        txn.validate_ffn_row(txn.micro_row_index(pair.row)?, layer, row)?;
        members.push((&row.row().weights, pair.slot));
    }
    cache.reserve_mmq_transient(binding, context, charge)?;
    binding.with_moe_routed_source(&members, binding_error, |source| {
        for (role_index, role) in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down].into_iter().enumerate()
        {
            let key = source.descriptor(0, role).map_err(binding_error)?;
            if key != keys[role_index] {
                return Err(Error::IdentityMismatch);
            }
            for member in 1..pairs.len() {
                if source.descriptor(member, role).map_err(binding_error)? != key {
                    return Err(Error::IdentityMismatch);
                }
            }
        }
        let cancel_observed = Cell::new(false);
        let mut observed_cancel = crate::qwen_forward::moe_weight_cache::observe_cancel(&cancel_observed, cancelled);
        let consume =
            |raw: [&DeviceBuffer<'ctx>; 3],
             health: &crate::qwen_forward::moe_weight_cache::RoutedSourceHealth<'_, '_>,
             source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'_, '_>| {
                if observed_cancel() {
                    return Err(Error::Unsupported(Stage::Executor));
                }
                activation.stage_expert(formats, raw).map_err(mmq_error)?;
                source.finish().map_err(binding_error)?;
                health.validate(binding, context)?;
                if observed_cancel() {
                    return Err(Error::Unsupported(Stage::Executor));
                }
                for pair in pairs {
                    let row = rows.get(pair.row).ok_or(Error::IdentityMismatch)?;
                    txn.validate_ffn_row(txn.micro_row_index(pair.row)?, layer, row)?;
                }
                // The genuine bytes are now retained in the admitted bank, not a
                // synthetic MmqWeights view. Actual staging owner can be reused only
                // after this confirmed gather + source/current-row health boundary.
                let _ = origin;
                Ok(())
            };
        match ephemeral_slot {
            Some(slot) => {
                cache.with_ephemeral_triplet_routed_source(binding, source, 0, slot, &cancel_observed, consume)
            }
            None => cache.with_adaptive_triplet_routed_source(binding, source, 0, consume),
        }
    })
}
