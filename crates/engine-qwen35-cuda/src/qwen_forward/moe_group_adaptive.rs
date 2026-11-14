//! Separate whole-expert resident GPU / owned native CPU miss producer.
//! Only genuine completed rows reach the original ascending-slot combine.
use super::{
    ActualDown, ChunkFfnRow, CompletedCpuRow, Context, DownOrigin, DownScope, DownSelection, Error, ExpertGroup, K,
    ModelBinding, MoeExpertSelection, MoeMatrixRole, MoeWeightCache, N, Pair, QwenChunkTxn, Rc, Result, RoutedGateUpQ8,
    Stage, binding_error, project_group,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;
#[path = "moe_group_adaptive/adaptive_wave.rs"]
mod adaptive_wave;
use crate::model_binding::qwen4exp_input::{MoeRoutedSourceScope, MoeWeightDescriptor};
use crate::qwen_forward::cpu_expert_miss::{CpuMissRows, CpuMissWorkspace, PreparedCpuMiss, runtime_error};
pub(super) use adaptive_wave::{AdaptiveWave, WaveState};

/// Run the adaptive producer over the expert groups of one chunk: resident groups on the GPU, misses on the CPU pool.
pub(super) fn project_adaptive_groups<'ctx>(
    wave: AdaptiveWave<'_, 'ctx, '_, '_>,
    groups: &[Vec<Pair>],
    mut state: WaveState<'_, '_, 'ctx, impl FnMut() -> bool>,
) -> Result<()> {
    let (binding, rows) = (wave.binding, wave.rows);
    state.cache.poll_strata_adaptive(binding, false)?;
    for row in rows {
        state.cache.observe_strata_adaptive_row(binding, &row.row().weights)?;
    }
    let (residents, misses) = split_resident_misses(binding, rows, groups, state.cache)?;
    let job_allowance = wave_job_allowance(residents.capacity(), misses.capacity())?;
    wave.run(&mut state, &residents, &misses, job_allowance)
}

/// Actual outer wave directories coexist with owned jobs until join.
fn wave_job_allowance(residents: usize, misses: usize) -> Result<usize> {
    let wave_metadata = residents
        .checked_add(misses)
        .and_then(|n| n.checked_mul(std::mem::size_of::<&[Pair]>()))
        .and_then(|n| n.checked_add(std::mem::size_of::<[bool; 512]>()))
        .ok_or(Error::Overflow)?;
    (48usize * 1024 * 1024).checked_sub(wave_metadata).ok_or(Error::InputAllocation)
}

/// Resident groups run on the GPU; misses are cut into row-ordered batches of at most eight pairs.
fn split_resident_misses<'g>(
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    groups: &'g [Vec<Pair>],
    cache: &mut MoeWeightCache<'_>,
) -> Result<(Vec<&'g [Pair]>, Vec<&'g [Pair]>)> {
    let mut residents = Vec::new();
    let mut misses = Vec::new();
    residents.try_reserve_exact(groups.len()).map_err(|_| Error::InputAllocation)?;
    misses.try_reserve_exact(groups.len() * 8).map_err(|_| Error::InputAllocation)?;
    for pairs in groups.iter().filter(|p| !p.is_empty()) {
        let first = pairs[0];
        if cache.strata_adaptive_resident(
            binding,
            &rows[first.row].row().weights,
            MoeExpertSelection::Routed { slot: first.slot },
        )? {
            residents.push(pairs.as_slice());
        } else {
            // Original native expert job supports MAXT=8. No scalarization of
            // genuine multi-row groups; each admitted batch preserves row order.
            for batch in pairs.chunks(8) {
                misses.push(batch);
            }
        }
    }
    Ok((residents, misses))
}

/// End of the next CPU batch: at most 16 miss groups with distinct experts.
pub(super) fn miss_batch_end(rows: &[ChunkFfnRow], misses: &[&[Pair]], offset: usize) -> Result<usize> {
    let mut end = offset;
    let mut seen = [false; 512];
    while end < misses.len() && end - offset < 16 {
        let first = misses[end][0];
        let expert = rows[first.row].row().route.experts()[first.slot].get() as usize;
        if expert >= 512 {
            return Err(Error::InvalidExpert);
        }
        if seen[expert] {
            break;
        }
        seen[expert] = true;
        end += 1;
    }
    if end == offset {
        return Err(Error::IdentityMismatch);
    }
    Ok(end)
}

/// Prepare the owned CPU jobs of one batch under the 48MiB wave allowance.
pub(super) fn prepare_cpu_jobs(
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    batch: &[&[Pair]],
    cpu: &CpuMissWorkspace,
    job_allowance: usize,
) -> Result<Vec<PreparedCpuMiss>> {
    let mut jobs = Vec::new();
    jobs.try_reserve_exact(batch.len()).map_err(|_| Error::InputAllocation)?;
    let metadata_bytes = jobs.capacity().checked_mul(std::mem::size_of::<PreparedCpuMiss>()).ok_or(Error::Overflow)?;
    let mut budget = PreparationBudget { allowance_bytes: job_allowance, prepared_bytes: 0, metadata_bytes };
    for pairs in batch {
        let job = prepare_cpu_job(binding, rows, pairs, cpu, &budget)?;
        budget.prepared_bytes = budget
            .prepared_bytes
            .checked_add(job.owned_bytes().map_err(runtime_error)?)
            .ok_or(Error::InputAllocation)?;
        if budget.prepared_bytes.checked_add(budget.metadata_bytes).is_none_or(|n| n > budget.allowance_bytes) {
            return Err(Error::InputAllocation);
        }
        jobs.push(job);
    }
    Ok(jobs)
}

/// The byte accounting of the CPU job preparation of one batch: the wave allowance, what the earlier jobs of the
/// batch already own and the capacity of the job list.
#[derive(Clone, Copy)]
struct PreparationBudget {
    allowance_bytes: usize,
    prepared_bytes: usize,
    metadata_bytes: usize,
}

impl PreparationBudget {
    /// The peak bytes while one job is prepared: the final native blob beside the three source role Boxes, the owned
    /// row inputs and everything the batch already holds.
    fn preparation_peak(&self, raw_bytes: usize, inputs: &Vec<&[f32]>) -> Result<usize> {
        raw_bytes
            .checked_mul(2)
            .and_then(|n| inputs.len().checked_mul(N * 8).and_then(|rows| n.checked_add(rows)))
            .and_then(|n| n.checked_add(self.prepared_bytes))
            .and_then(|n| n.checked_add(self.metadata_bytes))
            .and_then(|n| {
                inputs.capacity().checked_mul(std::mem::size_of::<&[f32]>()).and_then(|refs| n.checked_add(refs))
            })
            .and_then(|n| n.checked_add(std::mem::size_of::<PreparedCpuMiss>()))
            .ok_or(Error::Overflow)
    }
}

fn prepare_cpu_job(
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
    cpu: &CpuMissWorkspace,
    budget: &PreparationBudget,
) -> Result<PreparedCpuMiss> {
    let first = pairs[0];
    let members = [(&rows[first.row].row().weights, first.slot)];
    let inputs = row_inputs(rows, pairs)?;
    binding.with_moe_routed_source(&members, binding_error, |source| {
        // Final immutable native blob temporarily coexists with all
        // three actual source role Boxes and the owned row inputs.
        let raw_bytes = source_raw_bytes(source)?;
        let preparation_peak = budget.preparation_peak(raw_bytes, &inputs)?;
        if preparation_peak > budget.allowance_bytes {
            return Err(Error::InputAllocation);
        }
        let job = cpu.prepare_scoped(binding, source, 0, &inputs).map_err(runtime_error)?;
        // Owned immutable validated bytes detach before other actor GPU
        // callbacks; no RefMut/source/Context crosses the CPU thread.
        source.finish().map_err(binding_error)?;
        Ok(job)
    })
}

pub(super) fn source_keys(source: &MoeRoutedSourceScope<'_, '_>) -> Result<[MoeWeightDescriptor; 3]> {
    Ok([
        source.descriptor(0, MoeMatrixRole::Gate).map_err(binding_error)?,
        source.descriptor(0, MoeMatrixRole::Up).map_err(binding_error)?,
        source.descriptor(0, MoeMatrixRole::Down).map_err(binding_error)?,
    ])
}

fn row_inputs<'r>(rows: &'r [ChunkFfnRow], pairs: &[Pair]) -> Result<Vec<&'r [f32]>> {
    let mut inputs = Vec::new();
    inputs.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
    for pair in pairs {
        inputs.push(rows[pair.row].row().read.ready().mixed());
    }
    Ok(inputs)
}

fn source_raw_bytes(source: &MoeRoutedSourceScope<'_, '_>) -> Result<usize> {
    [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down].into_iter().try_fold(0usize, |n, role| {
        n.checked_add(source.descriptor(0, role).map_err(binding_error)?.bytes).ok_or(Error::Overflow)
    })
}

impl<'ctx> AdaptiveWave<'_, 'ctx, '_, '_> {
    /// Validate one completed CPU batch member against its source descriptors and row origins.
    fn completed_keys(
        &self,
        state: &WaveState<'_, '_, 'ctx, impl FnMut() -> bool>,
        pairs: &[Pair],
        values: &CpuMissRows,
    ) -> Result<[MoeWeightDescriptor; 3]> {
        let (context, binding, rows) = (self.context, self.binding, self.rows);
        let first = pairs[0];
        let members = [(&rows[first.row].row().weights, first.slot)];
        binding.with_moe_routed_source(&members, binding_error, |source| {
            let keys = source_keys(source)?;
            if !values.matches(binding, &keys) || values.values().len() != pairs.len() * N {
                return Err(Error::IdentityMismatch);
            }
            source.finish().map_err(binding_error)?;
            state.cache.validate(binding, context)?;
            for pair in pairs {
                self.validate_completed_pair(state, pair)?;
            }
            Ok(keys)
        })
    }

    fn validate_completed_pair(
        &self,
        state: &WaveState<'_, '_, 'ctx, impl FnMut() -> bool>,
        pair: &Pair,
    ) -> Result<()> {
        let (binding, rows, origins) = (self.binding, self.rows, self.origins);
        if let Some(actual) = self.actual {
            actual.validate_ffn_row(
                actual.micro_row_index(pair.row)?,
                rows[pair.row].row().route.identity().layer(),
                &rows[pair.row],
            )?;
        }
        let row = rows[pair.row].row();
        let id = row.route.identity();
        row.validate(&binding.identity(), id.token(), id.position(), id.layer())?;
        if !origins[pair.row].binding.matches(&binding.identity())
            || origins[pair.row].identity != id
            || state.down[pair.row][pair.slot].is_some()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// Retain the genuine completed CPU owner until every actual upload
    /// and device Down finite check has completed. No host-only proof.
    fn upload_completed_rows(
        &self,
        keys: &[MoeWeightDescriptor; 3],
        pairs: &[Pair],
        values: &CpuMissRows,
        down: &mut [[Option<ActualDown<'ctx>>; K]],
    ) -> Result<()> {
        for (row_index, pair) in pairs.iter().enumerate() {
            let completed = CompletedCpuRow { keys, values, row_index };
            let output =
                self.scope.upload_cpu_completed_row(self.binding, DownSelection::Routed(pair.slot), completed)?;
            down[pair.row][pair.slot] = Some(ActualDown {
                origin: Rc::clone(&self.origins[pair.row]),
                selection: MoeExpertSelection::Routed { slot: pair.slot },
                output,
            });
        }
        Ok(())
    }
}
