//! Driver of one adaptive packet wave: observe the rows for the adaptive policy, classify the expert groups, stage
//! the GPU misses, run the CPU miss batches, then finish the GPU queue. Also checks that the ephemeral routed owner
//! has a supported slot count (legacy 2, or mapped 8 or 16).

use super::super::direct_packets_fns::PacketRun;
use super::super::packet_run_project_group_direct::DirectRun;
use super::packet_plan::PacketPlan;
use super::packet_wave::{GpuWave, PacketWave};
use super::{ChunkFfnRow, Context, Error, ModelBinding, MoeWeightCache, Result};

/// Classify the groups, stage the GPU misses, run the CPU miss batches and finish the GPU queue.
pub(super) fn project_inner<'ctx>(
    batch: &PacketRun<'_, '_, 'ctx, '_, '_, '_>,
    cache: &mut MoeWeightCache<'_>,
    run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
) -> Result<()> {
    let (context, binding, rows, groups) = (batch.context, batch.binding, batch.rows, batch.groups);
    let (prepared, scope, origins) = (batch.prepared, batch.scope, batch.origins);
    let DirectRun { actual, packets, cancelled } = run;
    observe_adaptive(binding, rows, cache)?;
    let mut plan = PacketPlan::new(groups.len())?;
    let wave = PacketWave { context, binding, rows, prepared, scope, origins };
    plan.classify(batch, cache, packets)?;
    plan.assign_misses(&wave, cache, actual)?;
    let slot_count = ephemeral_slot_count(context, binding, cache)?;
    let mut legacy_slots = [None; 2];
    let mut mapped_slots = [None; 16];
    let slots: &mut [Option<usize>] = if slot_count == 2 { &mut legacy_slots } else { &mut mapped_slots[..slot_count] };
    let (misses, residents, cpu_misses) = (&plan.gpu_misses[..], &plan.residents[..], &plan.misses[..]);
    let mut gpu = GpuWave { misses, residents, cpu_misses, job_allowance: 0, next: 0, slots, done: false };
    wave.stage(&mut gpu, cache, cancelled)?;
    gpu.job_allowance = plan.job_allowance()?;
    let mut run = DirectRun { actual, packets, cancelled };
    wave.run_misses(&mut gpu, cache, &mut run)?;
    wave.finish_gpu(&mut gpu, cache, &mut run)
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
