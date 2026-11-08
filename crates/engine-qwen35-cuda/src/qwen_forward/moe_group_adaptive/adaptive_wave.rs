//! The adaptive wave: resident GPU groups beside owned CPU miss batches (STRA-338 size: extract-method only).

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::cpu_expert_miss::{CpuMissRows, CpuMissWorkspace, runtime_error};

/// The shared inputs of one adaptive wave: resident groups on the GPU, misses on the owned CPU pool.
#[derive(Clone, Copy)]
pub(in super::super) struct AdaptiveWave<'a, 'ctx> {
    pub(in super::super) context: &'ctx Context<'ctx>,
    pub(in super::super) binding: &'a ModelBinding,
    pub(in super::super) rows: &'a [ChunkFfnRow],
    pub(in super::super) scope: &'a DownScope<'ctx>,
    pub(in super::super) origins: &'a [Rc<DownOrigin>],
    pub(in super::super) prepared: &'a [RoutedGateUpQ8<'a>],
}

/// What an adaptive wave writes and polls while it runs: the Down cells of the chunk rows, the cancellation probe and
/// the chunk transaction that authenticates the rows (absent outside the actual chunk path).
pub(in super::super) struct AdaptiveRun<'a, 'ctx, 'session, 'driver, C> {
    pub(in super::super) down: &'a mut [[Option<ActualDown<'ctx>>; K]],
    pub(in super::super) cancelled: &'a mut C,
    pub(in super::super) actual: Option<&'a QwenChunkTxn<'session, 'driver>>,
}

/// The expert groups of one wave split into resident GPU groups and row-ordered CPU miss batches, with the byte
/// allowance the owned CPU jobs may use beside the wave directories.
pub(super) struct AdaptiveWavePlan<'g> {
    pub(super) residents: Vec<&'g [Pair]>,
    pub(super) misses: Vec<&'g [Pair]>,
    pub(super) job_allowance: usize,
}

/// One batch of CPU miss groups, the resident GPU groups that overlap it (first batch only) and the byte allowance
/// of its jobs.
#[derive(Clone, Copy)]
struct MissBatch<'a> {
    groups: &'a [&'a [Pair]],
    overlapped_residents: Option<&'a [&'a [Pair]]>,
    job_allowance: usize,
}

impl<'a, 'ctx> AdaptiveWave<'a, 'ctx> {
    /// Run the miss batches in order; the resident GPU groups run once, overlapped with the first batch.
    pub(super) fn run(
        &self,
        cache: &mut MoeWeightCache<'_>,
        run: &mut AdaptiveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
        plan: &AdaptiveWavePlan<'_>,
    ) -> Result<()> {
        let mut gpu_done = false;
        let cpu_owner = cache.cpu_miss_owner(self.binding)?;
        let mut cpu = cpu_owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        let mut offset = 0usize;
        while offset < plan.misses.len() {
            let end = miss_batch_end(self.rows, &plan.misses, offset)?;
            let groups = &plan.misses[offset..end];
            offset = end;
            if (run.cancelled)() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let overlapped_residents = if gpu_done { None } else { Some(&plan.residents[..]) };
            let batch = MissBatch { groups, overlapped_residents, job_allowance: plan.job_allowance };
            self.run_batch(cache, run, &mut cpu, batch)?;
            gpu_done = true;
        }
        if !gpu_done {
            self.project_residents(&plan.residents, cache, run)?;
        }
        Ok(())
    }

    /// Start the CPU jobs of one batch, run the resident GPU groups (first batch only) while they execute, drain
    /// the CPU side, then upload the completed rows. Model-lifetime stacks/native scratch were admitted before the
    /// pool. This request admits <=16 jobs and <=48MiB INCLUDING actual directory, preparation and start/join
    /// metadata/capacities. Callees measure their own retained capacities against this remaining allowance before send.
    fn run_batch(
        &self,
        cache: &mut MoeWeightCache<'_>,
        run: &mut AdaptiveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
        cpu: &mut CpuMissWorkspace,
        batch: MissBatch<'_>,
    ) -> Result<()> {
        let jobs = prepare_cpu_jobs(self.binding, self.rows, batch.groups, cpu, batch.job_allowance)?;
        let pending = cpu.start(jobs, batch.job_allowance).map_err(runtime_error)?;
        let gpu_result = match batch.overlapped_residents {
            None => Ok(()),
            Some(residents) => self.project_residents(residents, cache, run),
        };
        // Always drain actual CPU consumers, including GPU failure/cancellation.
        // Preserve the primary GPU failure; no source allocation outlives join.
        let completed = pending.join().map_err(runtime_error);
        gpu_result?;
        let completed = completed?;
        if completed.len() != batch.groups.len() {
            return Err(Error::IdentityMismatch);
        }
        self.finish_members(cache, run, completed, batch.groups)
    }

    fn finish_members(
        &self,
        cache: &mut MoeWeightCache<'_>,
        run: &mut AdaptiveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
        completed: Vec<CpuMissRows>,
        batch: &[&[Pair]],
    ) -> Result<()> {
        for (values, pairs) in completed.into_iter().zip(batch) {
            if (run.cancelled)() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.finish_member(cache, run, pairs, values)?;
        }
        Ok(())
    }

    /// Project the resident groups one at a time on the GPU, polling for cancellation before each.
    fn project_residents(
        &self,
        residents: &[&[Pair]],
        cache: &mut MoeWeightCache<'_>,
        run: &mut AdaptiveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
    ) -> Result<()> {
        let (context, binding, rows) = (self.context, self.binding, self.rows);
        for pairs in residents {
            if (run.cancelled)() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let (prepared, scope, origins) = (self.prepared, self.scope, self.origins);
            let (down, cancelled) = (&mut *run.down, &mut *run.cancelled);
            project_group(context, binding, rows, pairs, cache, prepared, scope, origins, down, cancelled)?;
        }
        Ok(())
    }

    fn finish_member(
        &self,
        cache: &mut MoeWeightCache<'_>,
        run: &mut AdaptiveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
        pairs: &[Pair],
        values: CpuMissRows,
    ) -> Result<()> {
        let keys = self.completed_keys(cache, run, pairs, &values)?;
        self.upload_completed_rows(&keys, pairs, &values, &mut *run.down)?;
        drop(values.into_values());
        Ok(())
    }
}
