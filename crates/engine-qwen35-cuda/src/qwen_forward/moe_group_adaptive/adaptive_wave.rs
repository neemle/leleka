//! The adaptive wave: resident GPU groups beside owned CPU miss batches (STRA-338 size: extract-method only).

use super::{
    ActualDown, ChunkFfnRow, Context, DownOrigin, DownScope, Error, ExpertGroup, K, ModelBinding, MoeWeightCache, Pair,
    QwenChunkTxn, Rc, Result, RoutedGateUpQ8, Stage, miss_batch_end, prepare_cpu_jobs, project_group,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;
use crate::qwen_forward::cpu_expert_miss::{CpuMissRows, CpuMissWorkspace, runtime_error};

/// The shared inputs of one adaptive wave: resident groups on the GPU, misses on the owned CPU pool.
#[derive(Clone, Copy)]
pub(in super::super) struct AdaptiveWave<'a, 'ctx, 'txn, 'driver> {
    pub(in super::super) context: &'ctx Context<'ctx>,
    pub(in super::super) binding: &'a ModelBinding,
    pub(in super::super) rows: &'a [ChunkFfnRow],
    pub(in super::super) scope: &'a DownScope<'ctx>,
    pub(in super::super) origins: &'a [Rc<DownOrigin>],
    pub(in super::super) prepared: &'a [RoutedGateUpQ8<'a>],
    pub(in super::super) actual: Option<&'a QwenChunkTxn<'txn, 'driver>>,
}

/// What an adaptive wave mutates while it runs: the weight cache, the down-projection slots and the cancellation
/// poll, which is checked before every batch and every completed member.
pub(in super::super) struct WaveState<'w, 'cache, 'ctx, F: FnMut() -> bool> {
    pub(in super::super) cache: &'w mut MoeWeightCache<'cache>,
    pub(in super::super) down: &'w mut [[Option<ActualDown<'ctx>>; K]],
    pub(in super::super) cancelled: &'w mut F,
}

/// One batch of CPU miss groups, with the resident GPU groups that run overlapped with it (first batch only).
#[derive(Clone, Copy)]
struct MissBatch<'a> {
    groups: &'a [&'a [Pair]],
    residents: Option<&'a [&'a [Pair]]>,
}

impl<'ctx> AdaptiveWave<'_, 'ctx, '_, '_> {
    /// Run the miss batches in order; the resident GPU groups run once, overlapped with the first batch.
    pub(super) fn run<F: FnMut() -> bool>(
        &self,
        state: &mut WaveState<'_, '_, 'ctx, F>,
        residents: &[&[Pair]],
        misses: &[&[Pair]],
        job_allowance: usize,
    ) -> Result<()> {
        let mut gpu_done = false;
        let cpu_owner = state.cache.cpu_miss_owner(self.binding)?;
        let mut cpu = cpu_owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        let mut offset = 0usize;
        while offset < misses.len() {
            let end = miss_batch_end(self.rows, misses, offset)?;
            let groups = &misses[offset..end];
            offset = end;
            if (state.cancelled)() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let resident = if gpu_done { None } else { Some(residents) };
            self.run_batch(state, &mut cpu, MissBatch { groups, residents: resident }, job_allowance)?;
            gpu_done = true;
        }
        if !gpu_done {
            self.project_residents(residents, state)?;
        }
        Ok(())
    }

    /// Start the CPU jobs of one batch, run the resident GPU groups (first batch only) while they execute, drain
    /// the CPU side, then upload the completed rows. Model-lifetime stacks/native scratch were admitted before the
    /// pool. This request admits <=16 jobs and <=48MiB INCLUDING actual directory, preparation and start/join
    /// metadata/capacities. Callees measure their own retained capacities against this remaining allowance before send.
    fn run_batch<F: FnMut() -> bool>(
        &self,
        state: &mut WaveState<'_, '_, 'ctx, F>,
        cpu: &mut CpuMissWorkspace,
        batch: MissBatch<'_>,
        job_allowance: usize,
    ) -> Result<()> {
        let MissBatch { groups: batch, residents } = batch;
        let jobs = prepare_cpu_jobs(self.binding, self.rows, batch, cpu, job_allowance)?;
        let pending = cpu.start(jobs, job_allowance).map_err(runtime_error)?;
        let gpu_result = match residents {
            None => Ok(()),
            Some(residents) => self.project_residents(residents, state),
        };
        // Always drain actual CPU consumers, including GPU failure/cancellation.
        // Preserve the primary GPU failure; no source allocation outlives join.
        let completed = pending.join().map_err(runtime_error);
        gpu_result?;
        let completed = completed?;
        if completed.len() != batch.len() {
            return Err(Error::IdentityMismatch);
        }
        self.finish_members(state, completed, batch)
    }

    fn finish_members<F: FnMut() -> bool>(
        &self,
        state: &mut WaveState<'_, '_, 'ctx, F>,
        completed: Vec<CpuMissRows>,
        batch: &[&[Pair]],
    ) -> Result<()> {
        for (values, pairs) in completed.into_iter().zip(batch) {
            if (state.cancelled)() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.finish_member(state, pairs, values)?;
        }
        Ok(())
    }

    fn project_residents<F: FnMut() -> bool>(
        &self,
        residents: &[&[Pair]],
        state: &mut WaveState<'_, '_, 'ctx, F>,
    ) -> Result<()> {
        let (context, binding, rows) = (self.context, self.binding, self.rows);
        for pairs in residents {
            if (state.cancelled)() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let group = ExpertGroup { context, binding, rows, pairs, scope: self.scope, origins: self.origins };
            project_group(group, &mut *state.cache, self.prepared, &mut *state.down, &mut *state.cancelled)?;
        }
        Ok(())
    }

    fn finish_member<F: FnMut() -> bool>(
        &self,
        state: &mut WaveState<'_, '_, 'ctx, F>,
        pairs: &[Pair],
        values: CpuMissRows,
    ) -> Result<()> {
        let keys = self.completed_keys(state, pairs, &values)?;
        self.upload_completed_rows(&keys, pairs, &values, &mut *state.down)?;
        drop(values.into_values());
        Ok(())
    }
}
