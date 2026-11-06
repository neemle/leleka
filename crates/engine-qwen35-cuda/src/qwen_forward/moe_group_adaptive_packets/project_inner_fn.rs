//! Moved out of the parent module by STRA-338: fn project_inner.

use super::packet_plan_fn::PacketPlan;
use super::packet_wave_fn::{GpuWave, PacketWave};
#[allow(unused_imports)]
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn project_inner<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    groups: &[Vec<Pair>],
    cache: &mut MoeWeightCache<'_>,
    prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>,
    origins: &[Rc<DownOrigin>],
    packets: &mut [ActualSlotPacket<'ctx>],
    cancelled: &mut impl FnMut() -> bool,
    actual: &QwenChunkTxn<'_, '_>,
) -> Result<()> {
    cache.poll_strata_adaptive(binding, false)?;
    for row in rows {
        cache.observe_strata_adaptive_row(binding, &row.row().weights)?;
    }
    let mut plan = PacketPlan::new(groups.len())?;
    plan.classify(binding, rows, groups, cache, origins, packets, actual)?;
    plan.assign_misses(context, binding, rows, cache, actual)?;
    let slot_count = ephemeral_slot_count(context, binding, cache)?;
    let mut legacy_slots = [None; 2];
    let mut mapped_slots = [None; 16];
    let slots: &mut [Option<usize>] = if slot_count == 2 { &mut legacy_slots } else { &mut mapped_slots[..slot_count] };
    let wave = PacketWave { context, binding, rows, prepared, scope, origins };
    let mut gpu = GpuWave { misses: &plan.gpu_misses, next: 0, slots, done: false };
    wave.stage(&mut gpu, cache, cancelled)?;
    let job_allowance = plan.job_allowance()?;
    wave.run_misses(&plan, &mut gpu, cache, packets, cancelled, actual, job_allowance)?;
    wave.finish_gpu(&plan.residents, &mut gpu, cache, packets, cancelled, actual)
}

/// The actual slot count of the ephemeral routed owner: legacy two-slot copies or the mapped 8/16-slot factory.
fn ephemeral_slot_count(context: &Context<'_>, binding: &ModelBinding, cache: &MoeWeightCache<'_>) -> Result<usize> {
    let owner = cache.ephemeral_routed_owner(binding, context)?;
    let slot_count = owner.try_borrow().map_err(|_| Error::IdentityMismatch)?.slot_count();
    if !matches!(slot_count, 2 | 8 | 16) {
        return Err(Error::IdentityMismatch);
    }
    Ok(slot_count)
}
