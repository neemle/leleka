//! Moved out of the parent module by STRA-338: fn stage_gpu_wave, fn consume_gpu_wave.

#[allow(unused_imports)]
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_gpu_wave<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    groups: &[&[Pair]],
    cache: &MoeWeightCache<'_>,
    next: &mut usize,
    slots: &mut [Option<usize>],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<()> {
    let owner = cache.ephemeral_routed_owner(binding, context)?;
    for (slot, directory) in slots.iter_mut().enumerate() {
        if directory.is_some() || *next == groups.len() {
            continue;
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let first = *groups[*next].first().ok_or(Error::IdentityMismatch)?;
        let members = [(&rows[first.row].row().weights, first.slot)];
        // Source is actually validated and explicitly finished by stage before
        // the next source/CPU preparation borrows the artifact RefCell.
        binding.with_moe_routed_source(&members, binding_error, |source| {
            owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.stage(slot, binding, source, 0)
        })?;
        *directory = Some(*next);
        *next += 1;
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
pub(super) fn consume_gpu_wave<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    groups: &[&[Pair]],
    cache: &mut MoeWeightCache<'_>,
    prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>,
    origins: &[Rc<DownOrigin>],
    packets: &mut [ActualSlotPacket<'ctx>],
    slots: &mut [Option<usize>],
    cancelled: &mut impl FnMut() -> bool,
    actual: &QwenChunkTxn<'_, '_>,
) -> Result<()> {
    for (slot, directory) in slots.iter_mut().enumerate() {
        let Some(index) = *directory else {
            continue;
        };
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let owner = cache.ephemeral_routed_owner(binding, context)?;
        owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.wait(slot, binding)?;
        resident_queue::project_group_packets(
            context,
            binding,
            rows,
            groups.get(index).ok_or(Error::IdentityMismatch)?,
            cache,
            prepared,
            scope,
            origins,
            packets,
            cancelled,
            actual,
            Some(slot),
        )?;
        *directory = None;
    }
    Ok(())
}
