//! The adaptive wave: resident GPU groups beside owned CPU miss batches (STRA-338 size: extract-method only).

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::cpu_expert_miss::{CpuMissRows, CpuMissWorkspace, runtime_error};

/// The shared inputs of one adaptive wave: resident groups on the GPU, misses on the owned CPU pool.
#[derive(Clone, Copy)]
pub(super) struct AdaptiveWave<'a, 'ctx> {
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) binding: &'a ModelBinding,
    pub(super) rows: &'a [ChunkFfnRow],
    pub(super) scope: &'a DownScope<'ctx>,
    pub(super) origins: &'a [Rc<DownOrigin>],
    pub(super) prepared: &'a [RoutedGateUpQ8<'a>],
}

impl<'a, 'ctx> AdaptiveWave<'a, 'ctx> {
    /// Run the miss batches in order; the resident GPU groups run once, overlapped with the first batch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &self,
        cache: &mut MoeWeightCache<'_>,
        down: &mut [[Option<ActualDown<'ctx>>; K]],
        cancelled: &mut impl FnMut() -> bool,
        actual: Option<&QwenChunkTxn<'_, '_>>,
        residents: &[&[Pair]],
        misses: &[&[Pair]],
        job_allowance: usize,
    ) -> Result<()> {
        let mut gpu_done = false;
        let cpu_owner = cache.cpu_miss_owner(self.binding)?;
        let mut cpu = cpu_owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        let mut offset = 0usize;
        while offset < misses.len() {
            let end = miss_batch_end(self.rows, misses, offset)?;
            let batch = &misses[offset..end];
            offset = end;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let resident = if gpu_done { None } else { Some(residents) };
            self.run_batch(cache, down, cancelled, actual, &mut cpu, batch, resident, job_allowance)?;
            gpu_done = true;
        }
        if !gpu_done {
            self.project_residents(residents, cache, down, cancelled)?;
        }
        Ok(())
    }

    /// Start the CPU jobs of one batch, run the resident GPU groups (first batch only) while they execute, drain
    /// the CPU side, then upload the completed rows. Model-lifetime stacks/native scratch were admitted before the
    /// pool. This request admits <=16 jobs and <=48MiB INCLUDING actual directory, preparation and start/join
    /// metadata/capacities. Callees measure their own retained capacities against this remaining allowance before send.
    #[allow(clippy::too_many_arguments)]
    fn run_batch(
        &self,
        cache: &mut MoeWeightCache<'_>,
        down: &mut [[Option<ActualDown<'ctx>>; K]],
        cancelled: &mut impl FnMut() -> bool,
        actual: Option<&QwenChunkTxn<'_, '_>>,
        cpu: &mut CpuMissWorkspace,
        batch: &[&[Pair]],
        residents: Option<&[&[Pair]]>,
        job_allowance: usize,
    ) -> Result<()> {
        let jobs = prepare_cpu_jobs(self.binding, self.rows, batch, cpu, job_allowance)?;
        let pending = cpu.start(jobs, job_allowance).map_err(runtime_error)?;
        let gpu_result = match residents {
            None => Ok(()),
            Some(residents) => self.project_residents(residents, cache, down, cancelled),
        };
        // Always drain actual CPU consumers, including GPU failure/cancellation.
        // Preserve the primary GPU failure; no source allocation outlives join.
        let completed = pending.join().map_err(runtime_error);
        gpu_result?;
        let completed = completed?;
        if completed.len() != batch.len() {
            return Err(Error::IdentityMismatch);
        }
        self.finish_members(cache, down, cancelled, actual, completed, batch)
    }

    fn finish_members(
        &self,
        cache: &mut MoeWeightCache<'_>,
        down: &mut [[Option<ActualDown<'ctx>>; K]],
        cancelled: &mut impl FnMut() -> bool,
        actual: Option<&QwenChunkTxn<'_, '_>>,
        completed: Vec<CpuMissRows>,
        batch: &[&[Pair]],
    ) -> Result<()> {
        for (values, pairs) in completed.into_iter().zip(batch) {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.finish_member(cache, down, actual, pairs, values)?;
        }
        Ok(())
    }

    fn project_residents(
        &self,
        residents: &[&[Pair]],
        cache: &mut MoeWeightCache<'_>,
        down: &mut [[Option<ActualDown<'ctx>>; K]],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        for pairs in residents {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let (context, binding, rows) = (self.context, self.binding, self.rows);
            let group = ExpertGroup { context, binding, rows, pairs, scope: self.scope, origins: self.origins };
            project_group(group, cache, self.prepared, down, cancelled)?;
        }
        Ok(())
    }

    fn finish_member(
        &self,
        cache: &mut MoeWeightCache<'_>,
        down: &mut [[Option<ActualDown<'ctx>>; K]],
        actual: Option<&QwenChunkTxn<'_, '_>>,
        pairs: &[Pair],
        values: CpuMissRows,
    ) -> Result<()> {
        let (context, binding, rows, origins) = (self.context, self.binding, self.rows, self.origins);
        let keys = completed_keys(context, binding, rows, pairs, &values, cache, origins, down, actual)?;
        upload_completed_rows(self.scope, binding, &keys, pairs, &values, origins, down)?;
        drop(values.into_values());
        Ok(())
    }
}
