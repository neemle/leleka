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
    observe_adaptive(binding, rows, cache)?;
    let mut plan = PacketPlan::new(groups.len())?;
    plan.classify(binding, rows, groups, cache, origins, packets, actual)?;
    plan.assign_misses(context, binding, rows, cache, actual)?;
    let slot_count = ephemeral_slot_count(context, binding, cache)?;
    let mut legacy_slots = [None; 2];
    let mut mapped_slots = [None; 16];
    let slots: &mut [Option<usize>] = if slot_count == 2 { &mut legacy_slots } else { &mut mapped_slots[..slot_count] };
    let wave = PacketWave { context, binding, rows, prepared, scope, origins };
    let (misses, residents, cpu_misses) = (&plan.gpu_misses[..], &plan.residents[..], &plan.misses[..]);
    let mut gpu = GpuWave { misses, residents, cpu_misses, job_allowance: 0, next: 0, slots, done: false };
    wave.stage(&mut gpu, cache, cancelled)?;
    gpu.job_allowance = plan.job_allowance()?;
    wave.run_misses(&mut gpu, cache, packets, cancelled, actual)?;
    wave.finish_gpu(&mut gpu, cache, packets, cancelled, actual)
}

fn observe_adaptive(binding: &ModelBinding, rows: &[ChunkFfnRow], cache: &mut MoeWeightCache<'_>) -> Result<()> {
    cache.poll_strata_adaptive(binding, false)?;
    for row in rows {
        cache.observe_strata_adaptive_row(binding, &row.row().weights)?;
    }
    Ok(())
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
