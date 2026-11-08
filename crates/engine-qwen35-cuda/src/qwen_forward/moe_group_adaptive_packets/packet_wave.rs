//! GPU queue and CPU miss batches of one adaptive packet wave (STRA-338 size: extract-method only).

use super::super::adaptive::{miss_batch_end, prepare_cpu_jobs, source_keys};
use super::packet_plan::PacketPlan;
#[allow(unused_imports)]
use super::*;
use crate::model_binding::qwen4exp_input::MoeWeightDescriptor;
use crate::qwen_forward::cpu_expert_miss::{CpuMissRows, CpuMissWorkspace};

/// The GPU miss queue state: the shared miss list, the next miss to stage and the occupied ephemeral slots, plus the
/// resident groups and CPU miss batches that run beside it.
pub(super) struct GpuWave<'a, 'g> {
    pub(super) misses: &'a [&'g [Pair]],
    pub(super) residents: &'a [&'g [Pair]],
    pub(super) cpu_misses: &'a [&'g [Pair]],
    pub(super) job_allowance: usize,
    pub(super) next: usize,
    pub(super) slots: &'a mut [Option<usize>],
    pub(super) done: bool,
}

/// The shared inputs of one packet wave.
#[derive(Clone, Copy)]
pub(in super::super) struct PacketWave<'a, 'ctx> {
    pub(in super::super) context: &'ctx Context<'ctx>,
    pub(in super::super) binding: &'a ModelBinding,
    pub(in super::super) rows: &'a [ChunkFfnRow],
    pub(in super::super) prepared: &'a [RoutedGateUpQ8<'a>],
    pub(in super::super) scope: &'a DownScope<'ctx>,
    pub(in super::super) origins: &'a [Rc<DownOrigin>],
}

/// What a packet wave fills and polls while it runs: the slot packets of the rows, the cancellation probe and the
/// chunk transaction that authenticates the rows.
pub(in super::super) struct PacketWaveRun<'a, 'ctx, 'session, 'driver, C> {
    pub(in super::super) packets: &'a mut [ActualSlotPacket<'ctx>],
    pub(in super::super) cancelled: &'a mut C,
    pub(in super::super) actual: &'a QwenChunkTxn<'session, 'driver>,
}

/// One batch of CPU miss groups with the workspace that runs it.
struct CpuMissBatch<'a> {
    workspace: &'a mut CpuMissWorkspace,
    groups: &'a [&'a [Pair]],
}

/// A completed CPU miss row: the source descriptors it was computed from, the completed values and the row's index
/// among them.
struct CompletedMissRow<'a> {
    keys: &'a [MoeWeightDescriptor; 3],
    values: &'a CpuMissRows,
    row_index: usize,
}

impl<'a, 'ctx> PacketWave<'a, 'ctx> {
    /// Wait for and project every occupied ephemeral slot of the GPU queue.
    pub(super) fn consume(
        &self,
        gpu: &mut GpuWave<'_, '_>,
        cache: &mut MoeWeightCache<'_>,
        run: &mut PacketWaveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
    ) -> Result<()> {
        for (slot, directory) in gpu.slots.iter_mut().enumerate() {
            let Some(index) = *directory else {
                continue;
            };
            if (run.cancelled)() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let owner = cache.ephemeral_routed_owner(self.binding, self.context)?;
            owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.wait(slot, self.binding)?;
            let pairs = gpu.misses.get(index).ok_or(Error::IdentityMismatch)?;
            self.project_one(pairs, Some(slot), cache, run)?;
            *directory = None;
        }
        Ok(())
    }

    pub(super) fn project_residents(
        &self,
        gpu: &GpuWave<'_, '_>,
        cache: &mut MoeWeightCache<'_>,
        run: &mut PacketWaveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
    ) -> Result<()> {
        for pairs in gpu.residents {
            if (run.cancelled)() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.project_one(pairs, None, cache, run)?;
        }
        Ok(())
    }

    fn project_one(
        &self,
        pairs: &[Pair],
        slot: Option<usize>,
        cache: &mut MoeWeightCache<'_>,
        run: &mut PacketWaveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
    ) -> Result<()> {
        let (context, binding, rows) = (self.context, self.binding, self.rows);
        let (prepared, scope, origins) = (self.prepared, self.scope, self.origins);
        let (packets, cancelled, actual) = (&mut *run.packets, &mut *run.cancelled, run.actual);
        resident_queue::project_group_packets(
            context, binding, rows, pairs, cache, prepared, scope, origins, packets, cancelled, actual, slot,
        )
    }

    /// Residents (once), then the staged GPU misses, then the next stage of the queue.
    pub(super) fn gpu_phase(
        &self,
        gpu: &mut GpuWave<'_, '_>,
        cache: &mut MoeWeightCache<'_>,
        run: &mut PacketWaveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
    ) -> Result<()> {
        if !gpu.done {
            self.project_residents(gpu, cache, run)?;
            gpu.done = true;
        }
        self.consume(gpu, cache, run)?;
        self.stage(gpu, cache, &mut *run.cancelled)?;
        Ok(())
    }

    pub(super) fn finish_gpu(
        &self,
        gpu: &mut GpuWave<'_, '_>,
        cache: &mut MoeWeightCache<'_>,
        run: &mut PacketWaveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
    ) -> Result<()> {
        if !gpu.done {
            self.project_residents(gpu, cache, run)?;
        }
        while gpu.slots.iter().any(Option::is_some) {
            self.consume(gpu, cache, run)?;
            self.stage(gpu, cache, &mut *run.cancelled)?;
        }
        Ok(())
    }

    pub(super) fn run_misses(
        &self,
        gpu: &mut GpuWave<'_, '_>,
        cache: &mut MoeWeightCache<'_>,
        run: &mut PacketWaveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
    ) -> Result<()> {
        let cpu_owner = cache.cpu_miss_owner(self.binding)?;
        let mut cpu = cpu_owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        let misses = gpu.cpu_misses;
        let mut offset = 0usize;
        while offset < misses.len() {
            let end = miss_batch_end(self.rows, misses, offset)?;
            let batch = CpuMissBatch { workspace: &mut cpu, groups: &misses[offset..end] };
            offset = end;
            self.run_batch(gpu, cache, run, batch)?;
        }
        Ok(())
    }

    /// Start the prepared CPU jobs, overlap the GPU phase, drain the CPU side, then upload the completed rows.
    /// Model-lifetime stacks/native scratch were admitted before the pool. This request admits <=16 jobs and
    /// <=48MiB INCLUDING actual directory, preparation and start/join metadata/capacities. Callees measure their own
    /// retained capacities against this remaining allowance before send. Always drain actual CPU consumers,
    /// including GPU failure/cancellation; preserve the primary GPU failure; no source allocation outlives join.
    fn run_batch(
        &self,
        gpu: &mut GpuWave<'_, '_>,
        cache: &mut MoeWeightCache<'_>,
        run: &mut PacketWaveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
        batch: CpuMissBatch<'_>,
    ) -> Result<()> {
        if (run.cancelled)() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let CpuMissBatch { workspace: cpu, groups: batch } = batch;
        let jobs = prepare_cpu_jobs(self.binding, self.rows, batch, cpu, gpu.job_allowance)?;
        let pending = cpu.start(jobs, gpu.job_allowance).map_err(runtime_error)?;
        let gpu_result = self.gpu_phase(gpu, cache, run);
        let completed = pending.join().map_err(runtime_error);
        gpu_result?;
        let completed = completed?;
        if completed.len() != batch.len() {
            return Err(Error::IdentityMismatch);
        }
        for (values, pairs) in completed.into_iter().zip(batch) {
            if (run.cancelled)() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.finish_member(cache, run, pairs, values)?;
        }
        Ok(())
    }

    pub(super) fn finish_member(
        &self,
        cache: &mut MoeWeightCache<'_>,
        run: &mut PacketWaveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
        pairs: &[Pair],
        values: CpuMissRows,
    ) -> Result<()> {
        let keys = self.completed_keys(cache, run, pairs, &values)?;
        for (row_index, pair) in pairs.iter().enumerate() {
            let completed = CompletedMissRow { keys: &keys, values: &values, row_index };
            self.upload_pair(cache, run, completed, pair)?;
        }
        drop(values.into_values());
        Ok(())
    }

    /// Validate one completed CPU batch member against its source descriptors, row origins and packets.
    pub(super) fn completed_keys(
        &self,
        cache: &MoeWeightCache<'_>,
        run: &PacketWaveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
        pairs: &[Pair],
        values: &CpuMissRows,
    ) -> Result<[MoeWeightDescriptor; 3]> {
        let (context, binding, rows, origins) = (self.context, self.binding, self.rows, self.origins);
        let first = pairs[0];
        let members = [(&rows[first.row].row().weights, first.slot)];
        binding.with_moe_routed_source(&members, binding_error, |source| {
            let keys = source_keys(source)?;
            if !values.matches(binding, &keys) || values.values().len() != pairs.len() * N {
                return Err(Error::IdentityMismatch);
            }
            source.finish().map_err(binding_error)?;
            cache.validate(binding, context)?;
            for pair in pairs {
                self.check_row_current(run.actual, pair)?;
                run.packets[pair.row].validate(&origins[pair.row], binding, rows[pair.row].row().route.identity())?;
            }
            Ok(keys)
        })
    }

    /// The actual immutable row, binding and origin remain current.
    pub(super) fn check_row_current(&self, actual: &QwenChunkTxn<'_, '_>, pair: &Pair) -> Result<()> {
        let (binding, rows, origins) = (self.binding, self.rows, self.origins);
        actual.validate_ffn_row(
            actual.micro_row_index(pair.row)?,
            rows[pair.row].row().route.identity().layer(),
            &rows[pair.row],
        )?;
        let row = rows[pair.row].row();
        let id = row.route.identity();
        row.validate(&binding.identity(), id.token(), id.position(), id.layer())?;
        if !origins[pair.row].binding.matches(&binding.identity()) || origins[pair.row].identity != id {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// Retain the genuine completed CPU owner until every actual upload
    /// and device Down finite check has completed. No host-only proof.
    fn upload_pair(
        &self,
        cache: &MoeWeightCache<'_>,
        run: &mut PacketWaveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
        completed: CompletedMissRow<'_>,
        pair: &Pair,
    ) -> Result<()> {
        let selection = DownSelection::Routed(pair.slot);
        let CompletedMissRow { keys, values, row_index } = completed;
        let output = self.scope.upload_cpu_completed_row(self.binding, keys, selection, values, row_index)?;
        // The actual CPU row owns a completed H2D and whole Down finite
        // scan. Its device owner and the completed CPU owner stay alive
        // through the direct copy and post-copy causal checks.
        let copy_result = output.with_completed(self.scope, selection, |buffer| {
            if (run.cancelled)() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.copy_completed_row(cache, run, pair, buffer)
        });
        let cleanup = output.close();
        copy_result.and(cleanup)
    }

    fn copy_completed_row(
        &self,
        cache: &MoeWeightCache<'_>,
        run: &mut PacketWaveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
        pair: &Pair,
        buffer: &DeviceBuffer<'ctx>,
    ) -> Result<()> {
        let mut target = [(&mut run.packets[pair.row].packet, pair.slot)];
        super::super::moe_down::ResidentPackedDown::copy_group_with(self.scope, &mut target, |copies| {
            self.context.copy_routed_down_columns_to_slots(buffer, 1, copies).map_err(driver_error)?;
            if (run.cancelled)() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            cache.validate(self.binding, self.context)?;
            self.check_row_current(run.actual, pair)
        })
    }
}
