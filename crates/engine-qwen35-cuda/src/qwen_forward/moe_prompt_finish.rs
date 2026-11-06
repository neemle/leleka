//! Closed native prompt finish over actual complete, unweighted Down packets.
use super::super::super::dense_weight_cache::DenseWeightCache;
use super::super::super::moe_prefill_batch::{CombineInput, MoeMicroProducts, MoePrefillStage};
use super::super::moe_down::ResidentPackedDown;
use super::*;

pub(super) struct NativePromptFinish<'loan, 'ctx, 'dense> {
    pub(super) products: &'loan mut MoeMicroProducts<'ctx>,
    pub(super) dense: &'loan DenseWeightCache<'dense>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    layer: LayerId,
    rows: &[ChunkFfnRow],
    txn: &QwenChunkTxn<'_, 'ctx>,
    scope: &DownScope<'ctx>,
    packets: &[&ResidentPackedDown<'ctx>],
    cache: &mut MoeWeightCache<'ctx>,
    finish: &mut NativePromptFinish<'_, 'ctx, '_>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<ExpertReady>> {
    if rows.len() != txn.micro_len()?
        || rows.len() != packets.len()
        || !(1..=64).contains(&rows.len())
        || !std::ptr::eq(context, txn.context()?)
    {
        return Err(Error::IdentityMismatch);
    }
    cache.validate(binding, context)?;
    finish.dense.retained_context(binding, context)?;
    let mut expected = Vec::new();
    expected.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
    for (index, (row, packet)) in rows.iter().zip(packets).enumerate() {
        txn.validate_ffn_row(txn.micro_row_index(index)?, layer, row)?;
        let identity = row.row().route.identity();
        row.row().validate(&binding.identity(), identity.token(), identity.position(), layer)?;
        packet.complete(scope)?;
        expected.push(identity);
    }
    finish.products.validate_window(&binding.identity(), layer, &expected)?;
    // The route that drove each expert slot is the producer's same real route,
    // including bit-exact weights. A same-sized packet bank is insufficient.
    for (row, route) in rows.iter().zip(finish.products.rows()) {
        for slot in 0..K {
            if route.ids[slot] != row.row().route.experts()[slot].get() as i32
                || route.weights[slot].to_bits() != row.row().route.weights()[slot].get().to_bits()
            {
                return Err(Error::IdentityMismatch);
            }
        }
    }
    if cancelled() {
        return Err(Error::Unsupported(Stage::Executor));
    }
    // Both actual packet storage and the produced shared/route owners already
    // exist. Reserve the simultaneous gathered Dm and whole Bo before allocation.
    let dm_bytes = rows.len().checked_mul(K * N * 4).ok_or(Error::Overflow)?;
    let extra = dm_bytes.checked_add(rows.len() * N * 4).ok_or(Error::Overflow)?;
    cache.reserve_mmq_transient(binding, context, extra)?;
    let needed = extra.checked_add(super::super::super::moe_weight_cache::WORKING_RESERVE).ok_or(Error::Overflow)?;
    if context.allocated_bytes().checked_add(needed).is_none_or(|n| n > context.budget_bytes())
        || context.memory_info().map_err(driver_error)?.0 < needed
    {
        return Err(Error::InputAllocation);
    }
    let mut dm = scope.allocate(dm_bytes)?;
    let operation = (|| {
        let mut sources = Vec::new();
        sources.try_reserve_exact(packets.len()).map_err(|_| Error::InputAllocation)?;
        for (index, packet) in packets.iter().enumerate() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            txn.validate_ffn_row(txn.micro_row_index(index)?, layer, &rows[index])?;
            sources.push(packet.completed_buffer(scope)?);
        }
        context.copy_moe_prompt_packets(&sources, dm.buffer_mut()?).map_err(driver_error)?;
        for (index, packet) in packets.iter().enumerate() {
            packet.complete(scope)?;
            txn.validate_ffn_row(txn.micro_row_index(index)?, layer, &rows[index])?;
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let mut slots = Vec::new();
        slots.try_reserve_exact(rows.len() * K).map_err(|_| Error::InputAllocation)?;
        for slot in 0..rows.len() * K {
            slots.push(i32::try_from(slot).map_err(|_| Error::Overflow)?);
        }
        let mut resources = cache.native_prefill_resources(binding, context)?;
        let mut workspace = finish.dense.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
        let gemm = workspace.gdn_gemm().map_err(driver_error)?;
        MoePrefillStage::combine_micro(
            binding,
            layer,
            &expected,
            context,
            finish.products,
            CombineInput { dm: dm.buffer()?, slot: &slots },
            &mut resources,
            &gemm,
        )?;
        let values = download_f32(finish.products.combined().ok_or(Error::IdentityMismatch)?, rows.len() * N)?;
        let mut outputs = Vec::new();
        outputs.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        for (index, row) in rows.iter().enumerate() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            txn.validate_ffn_row(txn.micro_row_index(index)?, layer, row)?;
            let start = index * N;
            let mut actual = Vec::new();
            actual.try_reserve_exact(N).map_err(|_| Error::InputAllocation)?;
            actual.extend_from_slice(&values[start..start + N]);
            outputs.push(ExpertReady::from_completed(
                binding.identity(),
                row.row().route.identity(),
                actual.into_boxed_slice(),
            )?);
        }
        Ok(outputs)
    })();
    scope.record(&operation);
    let cleanup = dm.close();
    operation.and_then(|values| cleanup.map(|()| values))
}
