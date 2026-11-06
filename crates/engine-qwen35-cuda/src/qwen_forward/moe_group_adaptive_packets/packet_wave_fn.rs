//! GPU queue and CPU miss batches of one adaptive packet wave (STRA-338 size: extract-method only).

use super::super::adaptive::{miss_batch_end, prepare_cpu_jobs};
use super::packet_plan_fn::PacketPlan;
#[allow(unused_imports)]
use super::*;
use crate::model_binding::qwen4exp_input::MoeWeightDescriptor;
use crate::qwen_forward::cpu_expert_miss::{CpuMissRows, CpuMissWorkspace};

/// The GPU miss queue state: the shared miss list, the next miss to stage and the occupied ephemeral slots.
pub(super) struct GpuWave<'a, 'g> {
    pub(super) misses: &'a [&'g [Pair]],
    pub(super) next: usize,
    pub(super) slots: &'a mut [Option<usize>],
    pub(super) done: bool,
}

/// The shared inputs of one packet wave.
#[derive(Clone, Copy)]
pub(super) struct PacketWave<'a, 'ctx> {
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) binding: &'a ModelBinding,
    pub(super) rows: &'a [ChunkFfnRow],
    pub(super) prepared: &'a [RoutedGateUpQ8<'a>],
    pub(super) scope: &'a DownScope<'ctx>,
    pub(super) origins: &'a [Rc<DownOrigin>],
}

impl<'a, 'ctx> PacketWave<'a, 'ctx> {
    pub(super) fn stage(
        &self,
        gpu: &mut GpuWave<'_, '_>,
        cache: &MoeWeightCache<'_>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let (context, binding, rows) = (self.context, self.binding, self.rows);
        stage_gpu_wave(context, binding, rows, gpu.misses, cache, &mut gpu.next, gpu.slots, cancelled)
    }

    pub(super) fn consume(
        &self,
        gpu: &mut GpuWave<'_, '_>,
        cache: &mut MoeWeightCache<'_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, '_>,
    ) -> Result<()> {
        let (context, binding, rows) = (self.context, self.binding, self.rows);
        let (prepared, scope, origins) = (self.prepared, self.scope, self.origins);
        consume_gpu_wave(
            context, binding, rows, gpu.misses, cache, prepared, scope, origins, packets, gpu.slots, cancelled, actual,
        )
    }

    pub(super) fn project_residents(
        &self,
        residents: &[&[Pair]],
        cache: &mut MoeWeightCache<'_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, '_>,
    ) -> Result<()> {
        let (context, binding, rows) = (self.context, self.binding, self.rows);
        for pairs in residents {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            resident_queue::project_group_packets(
                context,
                binding,
                rows,
                pairs,
                cache,
                self.prepared,
                self.scope,
                self.origins,
                packets,
                cancelled,
                actual,
                None,
            )?;
        }
        Ok(())
    }

    /// Residents (once), then the staged GPU misses, then the next stage of the queue.
    pub(super) fn gpu_phase(
        &self,
        residents: &[&[Pair]],
        gpu: &mut GpuWave<'_, '_>,
        cache: &mut MoeWeightCache<'_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, '_>,
    ) -> Result<()> {
        if !gpu.done {
            self.project_residents(residents, cache, packets, cancelled, actual)?;
            gpu.done = true;
        }
        self.consume(gpu, cache, packets, cancelled, actual)?;
        self.stage(gpu, cache, cancelled)?;
        Ok(())
    }

    pub(super) fn finish_gpu(
        &self,
        residents: &[&[Pair]],
        gpu: &mut GpuWave<'_, '_>,
        cache: &mut MoeWeightCache<'_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, '_>,
    ) -> Result<()> {
        if !gpu.done {
            self.project_residents(residents, cache, packets, cancelled, actual)?;
        }
        while gpu.slots.iter().any(Option::is_some) {
            self.consume(gpu, cache, packets, cancelled, actual)?;
            self.stage(gpu, cache, cancelled)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_misses(
        &self,
        plan: &PacketPlan<'_>,
        gpu: &mut GpuWave<'_, '_>,
        cache: &mut MoeWeightCache<'_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, '_>,
        job_allowance: usize,
    ) -> Result<()> {
        let cpu_owner = cache.cpu_miss_owner(self.binding)?;
        let mut cpu = cpu_owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        let mut offset = 0usize;
        while offset < plan.misses.len() {
            let end = miss_batch_end(self.rows, &plan.misses, offset)?;
            let batch = &plan.misses[offset..end];
            offset = end;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let jobs = prepare_cpu_jobs(self.binding, self.rows, batch, &cpu, job_allowance)?;
            self.run_batch(
                &plan.residents,
                gpu,
                cache,
                packets,
                cancelled,
                actual,
                &mut cpu,
                batch,
                jobs,
                job_allowance,
            )?;
        }
        Ok(())
    }

    /// Start the prepared CPU jobs, overlap the GPU phase, drain the CPU side, then upload the completed rows.
    /// Model-lifetime stacks/native scratch were admitted before the pool. This request admits <=16 jobs and
    /// <=48MiB INCLUDING actual directory, preparation and start/join metadata/capacities. Callees measure their own
    /// retained capacities against this remaining allowance before send.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_batch(
        &self,
        residents: &[&[Pair]],
        gpu: &mut GpuWave<'_, '_>,
        cache: &mut MoeWeightCache<'_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, '_>,
        cpu: &mut CpuMissWorkspace,
        batch: &[&[Pair]],
        jobs: Vec<crate::qwen_forward::cpu_expert_miss::PreparedCpuMiss>,
        job_allowance: usize,
    ) -> Result<()> {
        let pending = cpu.start(jobs, job_allowance).map_err(runtime_error)?;
        let gpu_result = self.gpu_phase(residents, gpu, cache, packets, cancelled, actual);
        // Always drain actual CPU consumers, including GPU failure/cancellation.
        // Preserve the primary GPU failure; no source allocation outlives join.
        let completed = pending.join().map_err(runtime_error);
        gpu_result?;
        let completed = completed?;
        if completed.len() != batch.len() {
            return Err(Error::IdentityMismatch);
        }
        for (values, pairs) in completed.into_iter().zip(batch) {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.finish_member(cache, packets, cancelled, actual, pairs, values)?;
        }
        Ok(())
    }

    pub(super) fn finish_member(
        &self,
        cache: &mut MoeWeightCache<'_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, '_>,
        pairs: &[Pair],
        values: CpuMissRows,
    ) -> Result<()> {
        let keys = self.completed_keys(cache, packets, actual, pairs, &values)?;
        for (row_index, pair) in pairs.iter().enumerate() {
            self.upload_pair(cache, packets, cancelled, actual, &keys, &values, row_index, pair)?;
        }
        drop(values.into_values());
        Ok(())
    }

    /// Validate one completed CPU batch member against its source descriptors, row origins and packets.
    pub(super) fn completed_keys(
        &self,
        cache: &MoeWeightCache<'_>,
        packets: &[ActualSlotPacket<'ctx>],
        actual: &QwenChunkTxn<'_, '_>,
        pairs: &[Pair],
        values: &CpuMissRows,
    ) -> Result<[MoeWeightDescriptor; 3]> {
        let (context, binding, rows, origins) = (self.context, self.binding, self.rows, self.origins);
        let first = pairs[0];
        let members = [(&rows[first.row].row().weights, first.slot)];
        binding.with_moe_routed_source(&members, binding_error, |source| {
            let keys = [
                source.descriptor(0, MoeMatrixRole::Gate).map_err(binding_error)?,
                source.descriptor(0, MoeMatrixRole::Up).map_err(binding_error)?,
                source.descriptor(0, MoeMatrixRole::Down).map_err(binding_error)?,
            ];
            if !values.matches(binding, &keys) || values.values().len() != pairs.len() * N {
                return Err(Error::IdentityMismatch);
            }
            source.finish().map_err(binding_error)?;
            cache.validate(binding, context)?;
            for pair in pairs {
                self.check_row_current(actual, pair)?;
                packets[pair.row].validate(&origins[pair.row], binding, rows[pair.row].row().route.identity())?;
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
    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload_pair(
        &self,
        cache: &MoeWeightCache<'_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, '_>,
        keys: &[MoeWeightDescriptor; 3],
        values: &CpuMissRows,
        row_index: usize,
        pair: &Pair,
    ) -> Result<()> {
        let selection = DownSelection::Routed(pair.slot);
        let output = self.scope.upload_cpu_completed_row(self.binding, keys, selection, values, row_index)?;
        // The actual CPU row owns a completed H2D and whole Down finite
        // scan. Its device owner and the completed CPU owner stay alive
        // through the direct copy and post-copy causal checks.
        let copy_result = output.with_completed(self.scope, selection, |buffer| {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            self.copy_completed_row(cache, packets, cancelled, actual, pair, buffer)
        });
        let cleanup = output.close();
        copy_result.and(cleanup)
    }

    pub(super) fn copy_completed_row(
        &self,
        cache: &MoeWeightCache<'_>,
        packets: &mut [ActualSlotPacket<'ctx>],
        cancelled: &mut impl FnMut() -> bool,
        actual: &QwenChunkTxn<'_, '_>,
        pair: &Pair,
        buffer: &DeviceBuffer<'ctx>,
    ) -> Result<()> {
        let mut target = [(&mut packets[pair.row].packet, pair.slot)];
        super::super::moe_down::ResidentPackedDown::copy_group_with(self.scope, &mut target, |copies| {
            self.context.copy_routed_down_columns_to_slots(buffer, 1, copies).map_err(driver_error)?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            cache.validate(self.binding, self.context)?;
            self.check_row_current(actual, pair)
        })
    }
}
