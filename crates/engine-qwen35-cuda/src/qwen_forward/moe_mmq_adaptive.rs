//! Original prompt MMQ consumers of actual adaptive or completed staging slots.
//! Cache policy and staging ownership stay outside the MMQ numerical products.
use super::{
    Cell, ChunkFfnRow, Context, DeviceBuffer, Error, K, LayerId, ModelBinding, MoeExpertSelection, MoeExpertWeights,
    MoeMatrixRole, MoeWeightCache, Pair, QwenChunkTxn, Result, SlotPacks, Stage, binding_error, mmq_error,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;
use crate::model_binding::qwen4exp_input::MoeWeightDescriptor;
use crate::qwen_forward::moe_weight_cache::original_dual_layout;
use leleka_cuda_driver::{MmqWorkspace, OriginalMmqLayer};

#[path = "moe_mmq_adaptive/expert_gather.rs"]
mod expert_gather;
#[path = "moe_mmq_adaptive/layer_walk.rs"]
mod layer_walk;
use super::resident_layer::{LayerResources, Resident, RoutedGroups};
use layer_walk::{SlotState, StagingPlan, Walk, WalkOwners};

pub(super) fn execute_adaptive_groups<'ctx>(
    resident: &Resident<'_, '_, 'ctx>,
    resources: &mut LayerResources<'_, 'ctx, impl FnMut() -> bool>,
    routed: RoutedGroups<'_>,
    packets: &mut SlotPacks<'_, '_, 'ctx>,
) -> Result<()> {
    let Resident { txn, context, binding, layer, rows } = *resident;
    resources.cache.validate(binding, context)?;
    check_adaptive_request(txn, resources.cache, resources.workspace, rows, routed.groups)?;
    let ephemeral = resources.cache.ephemeral_routed_owner(binding, context)?;
    let walk = Walk { txn, context, binding, layer, rows, groups: routed.groups };
    let operation = execute_inner(&walk, resources, routed.inputs, packets);
    // Even an identity, numeric, copy, or cancellation refusal drains all real
    // pending events. Healthy idle allocations remain owned for the next layer.
    let cleanup = ephemeral.try_borrow_mut().map_err(|_| Error::IdentityMismatch).and_then(|mut owner| owner.drain());
    if context.is_poisoned() || matches!(&cleanup, Err(Error::CudaExecution)) {
        resources.cache.note_transport_failure();
    }
    operation.and(cleanup)
}

/// The adaptive prompt consumer runs only for a full original-prompt chunk with the Strata adaptive owner.
fn check_adaptive_request<'ctx>(
    txn: &QwenChunkTxn<'_, 'ctx>,
    cache: &MoeWeightCache<'ctx>,
    workspace: &MmqWorkspace<'ctx>,
    rows: &[ChunkFfnRow],
    groups: &[Vec<Pair>],
) -> Result<()> {
    if !cache.has_original_prompt_mmq() || !cache.uses_strata_adaptive_experts() || txn.is_mtp_verification()? {
        return Err(Error::IdentityMismatch);
    }
    check_adaptive_rows(txn, workspace, rows, groups)
}

fn check_adaptive_rows(
    txn: &QwenChunkTxn<'_, '_>,
    workspace: &MmqWorkspace<'_>,
    rows: &[ChunkFfnRow],
    groups: &[Vec<Pair>],
) -> Result<()> {
    if rows.is_empty()
        || u32::try_from(rows.len()).map_err(|_| Error::Overflow)?
            > workspace.original_expert_capacity().map_err(mmq_error)?
        || rows.len() != txn.micro_len()?
        || groups.len() != 512
    {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}

fn execute_inner<'ctx>(
    walk: &Walk<'_, '_, 'ctx>,
    resources: &mut LayerResources<'_, 'ctx, impl FnMut() -> bool>,
    inputs: &[f32],
    packets: &mut SlotPacks<'_, '_, 'ctx>,
) -> Result<()> {
    let (cache, workspace) = (&mut *resources.cache, &mut *resources.workspace);
    let cancelled = &mut *resources.cancelled;
    let (counts, sorted_rows) = count_groups(walk.rows, walk.groups)?;
    walk.authenticate(packets)?;
    let tokens = u32::try_from(walk.rows.len()).map_err(|_| Error::Overflow)?;
    let mut source =
        workspace.prepare_original_expert_layer(inputs, tokens, &counts, &sorted_rows).map_err(mmq_error)?;
    walk.observe_rows(cache)?;
    let classified = walk.classify(cache, packets)?;
    let (mut wait, mut state) = walk.open_staging(cache, classified.maximum_charge)?;
    walk.fill_slots(cache, cancelled, &classified, &mut state)?;
    let mut owners = WalkOwners { mmq_layer: &mut source, cache: &mut *cache, packets: &mut *packets, cancelled };
    let mut plan = StagingPlan { classified: &classified, state: &mut state };
    walk.walk(&mut owners, &mut wait, &mut plan, counts.len())?;
    walk.finish(source, cache, &classified, &state)
}

/// The rows per used expert and the row indices sorted by expert.
fn count_groups(rows: &[ChunkFfnRow], groups: &[Vec<Pair>]) -> Result<(Vec<u32>, Vec<u32>)> {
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
    Ok((counts, sorted_rows))
}
