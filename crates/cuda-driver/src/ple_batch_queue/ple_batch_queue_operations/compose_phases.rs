//! STRA-338 size: the phases of `PleBatchQueue::compose`, extracted in command order.

use super::{
    A, Blas, BufferHandle, Command, Error, KernelModule, NativeBatchWorkspace, PleBatchCompletion, PleBatchQueue,
    PleBf16Mode, PleClosedWeights, Result, ScanExtent, combine, float_staging, push, scan, staging,
};

/// Device spans, weights and the row count one batch compose shares.
pub(super) struct BatchPlan {
    h: [BufferHandle; 15],
    key: BufferHandle,
    value: BufferHandle,
    aux: [BufferHandle; 4],
    rows: usize,
}

/// Host buffers one batch compose stages its uploads in and reads its status words back into.
pub(super) struct BatchHost {
    pub(super) e: Vec<u8>,
    pub(super) s: Vec<u8>,
    pub(super) p: Vec<u8>,
    pub(super) zero: Vec<u8>,
    pub(super) statuses: Vec<u8>,
    pub(super) flags: Vec<u32>,
}

impl BatchHost {
    pub(super) fn new(embedding: &[f32], streams: &[f32], history: &[f32], rows: usize) -> Result<Self> {
        let e = float_staging(embedding)?;
        let s = float_staging(streams)?;
        let p = float_staging(history)?;
        let zero = staging(rows * 40)?;
        let statuses = staging(rows * 40)?;
        let mut flags = Vec::new();
        flags.try_reserve_exact(rows * 10).map_err(|_| Error::HostAllocation)?;
        flags.resize(rows * 10, 0);
        Ok(Self { e, s, p, zero, statuses, flags })
    }

    /// Decodes the drained status words; a status above 1 is a failed finite check (`false`).
    pub(super) fn decode_flags(&mut self) -> bool {
        for (flag, bytes) in self.flags.iter_mut().zip(self.statuses.as_chunks::<4>().0) {
            *flag = u32::from_le_bytes(*bytes);
            if *flag > 1 {
                return false;
            }
        }
        true
    }
}

impl<'ctx> PleBatchQueue<'ctx> {
    /// Checks the inputs and weights, builds the launch list and allocates the host staging.
    pub(super) fn stage_batch(
        &self,
        workspace: &NativeBatchWorkspace<'_>,
        weights: &PleClosedWeights<'_, '_>,
        h: [BufferHandle; 15],
        (embedding, streams, history): (&[f32], &[f32], &[f32]),
    ) -> Result<(usize, Vec<Command>, BatchHost)> {
        let rows = self.check_batch_inputs(workspace, h, (embedding, streams, history))?;
        let plan = self.batch_plan(workspace, weights, h, rows)?;
        let commands = self.batch_commands(&plan)?;
        Ok((rows, commands, BatchHost::new(embedding, streams, history, rows)?))
    }

    /// Rejects spans aliasing the workspace and sources of the wrong shape or with non-finite values; returns the rows.
    pub(super) fn check_batch_inputs(
        &self,
        workspace: &NativeBatchWorkspace<'_>,
        h: [BufferHandle; 15],
        (embedding, streams, history): (&[f32], &[f32], &[f32]),
    ) -> Result<usize> {
        for (handle, bytes) in h.into_iter().zip(self.sizes) {
            workspace.reject_alias(handle, bytes)?;
        }
        if !embedding.len().is_multiple_of(2560) {
            return Err(Error::InvalidQwenShape);
        }
        let rows = embedding.len() / 2560;
        if !(1..=self.capacity).contains(&rows) || streams.len() != rows * 10240 || history.len() != 92160 {
            return Err(Error::InvalidQwenShape);
        }
        if embedding.iter().chain(streams).chain(history).any(|v| !v.is_finite()) {
            return Err(Error::InvalidDriverValue("PLE batch source finite"));
        }
        Ok(rows)
    }

    /// Validates the key, value and auxiliary weights and rejects any aliasing the workspace.
    pub(super) fn batch_plan(
        &self,
        workspace: &NativeBatchWorkspace<'_>,
        weights: &PleClosedWeights<'_, '_>,
        h: [BufferHandle; 15],
        rows: usize,
    ) -> Result<BatchPlan> {
        let key = self.weight(weights.key, 52428800, 2)?;
        let value = self.weight(weights.value, 13107200, 2)?;
        let mut aux = [h[0]; 4];
        for (i, w) in weights.aux.iter().enumerate() {
            aux[i] = self.weight(w, if i == 3 { 81920 } else { 40960 }, if i == 3 { 2 } else { 4 })?;
        }
        for (weight, bytes) in
            [(key, 52428800), (value, 13107200), (aux[0], 40960), (aux[1], 40960), (aux[2], 40960), (aux[3], 81920)]
        {
            workspace.reject_alias(weight, bytes)?;
        }
        Ok(BatchPlan { h, key, value, aux, rows })
    }

    /// The batch launches in order: pack and projections, norms and mixing, convolution and history.
    pub(super) fn batch_commands(&self, plan: &BatchPlan) -> Result<Vec<Command>> {
        let mut commands = Vec::new();
        commands.try_reserve_exact(24).map_err(|_| Error::HostAllocation)?;
        self.push_pack_projections(&mut commands, plan);
        push_norms_and_mix(&mut commands, plan);
        push_conv_and_history(&mut commands, plan);
        Ok(commands)
    }

    fn push_pack_projections(&self, commands: &mut Vec<Command>, plan: &BatchPlan) {
        let (h, rows) = (&plan.h, plan.rows);
        let t = rows as i32;
        let pack_low = if self.mode == PleBf16Mode::HighAndLow { A::Address(h[13]) } else { A::NullAddress };
        push(
            commands,
            0,
            (rows * 2560).div_ceil(256) as u32,
            256,
            vec![A::Address(h[0]), A::Address(h[12]), pack_low, A::I64(i64::from(t) * 2560)],
        );
        for (out, n, w) in [(3, 10240, plan.key), (4, 2560, plan.value)] {
            commands.push(Command::Gemm { input: h[12], weight: w, output: h[out], rows: t, n, alpha: 1.0, beta: 0.0 });
            if self.mode == PleBf16Mode::HighAndLow {
                commands.push(Command::Gemm {
                    input: h[13],
                    weight: w,
                    output: h[out],
                    rows: t,
                    n,
                    alpha: 1.0,
                    beta: 1.0,
                });
            }
            scan(commands, h[out], h[14], ScanExtent::new(n, t), if out == 3 { 0 } else { 1 });
        }
    }

    /// Uploads the three sources and the zeroed status words, then proves the uploads landed before any launch.
    pub(super) fn upload_batch(&self, h: &[BufferHandle; 15], host: &BatchHost) -> Result<()> {
        let api = &self.context.driver.api;
        api.copy_from(h[0], &host.e)?;
        api.copy_from(h[1], &host.s)?;
        api.copy_from(h[2], &host.p)?;
        api.copy_from(h[14], &host.zero)?;
        // Synchronous pageable H2D may return after staging before device DMA.
        // The private NON_BLOCKING vendor stream has no implicit default-stream
        // dependency: prove completion of real source uploads before enqueuing.
        api.synchronize()
    }

    pub(super) fn batch_modules(&self) -> Result<(&KernelModule, &KernelModule)> {
        let module = self.module.as_ref().ok_or(Error::ContextPoisoned)?;
        let pack = self.pack_module.as_ref().ok_or(Error::ContextPoisoned)?;
        Ok((module, pack))
    }

    /// Reads the status words back once the stream drained cleanly.
    pub(super) fn read_batch_statuses(
        &self,
        operation: Result<()>,
        sync: &Result<()>,
        status: BufferHandle,
        host: &mut BatchHost,
    ) -> Result<()> {
        if operation.is_ok() && sync.is_ok() {
            return self.context.driver.api.copy_to(status, &mut host.statuses);
        }
        operation
    }

    /// Marks the queue failed on any error; an uncertain drain leaks every host buffer the device may still read.
    pub(super) fn settle_batch(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'_>,
        [operation, sync, all, pop]: [Result<()>; 4],
        (commands, host, weights): (Vec<Command>, BatchHost, PleClosedWeights<'_, '_>),
    ) -> Result<BatchHost> {
        if operation.is_err() || sync.is_err() || all.is_err() || pop.is_err() {
            self.failed = true;
            workspace.mark_failed();
        }
        if sync.is_err() || all.is_err() || pop.is_err() {
            std::mem::forget((commands, host, weights));
            self.context.retain_driver();
            return combine(combine(combine(operation, sync), all), pop)
                .map(|()| unreachable!("uncertain PLE batch drain"));
        }
        combine(combine(combine(operation, sync), all), pop)?;
        Ok(host)
    }

    /// Decodes the status words into the completion; a status above 1 fails the queue.
    pub(super) fn finish_batch<'loan>(
        &'loan mut self,
        rows: usize,
        mut host: BatchHost,
    ) -> Result<PleBatchCompletion<'loan, 'ctx>> {
        if !host.decode_flags() {
            self.failed = true;
            self.context.poisoned.set(true);
            return Err(Error::InvalidDriverValue("PLE batch finite status"));
        }
        Ok(PleBatchCompletion { owner: self, rows, next: 0, flags: host.flags.into_boxed_slice() })
    }

    /// Launches every command in order; the first failure stops the rest.
    pub(super) fn launch_batch(
        &self,
        (blas, pack, module): (&Blas, &KernelModule, &KernelModule),
        commands: &mut [Command],
    ) -> Result<()> {
        for command in commands {
            command.launch(blas, pack, module)?;
        }
        Ok(())
    }
}

fn push_norms_and_mix(commands: &mut Vec<Command>, plan: &BatchPlan) {
    let (h, rows, aux) = (&plan.h, plan.rows, &plan.aux);
    let t = rows as i32;
    push(commands, 1, (rows * 4) as u32, 1024, vec![A::Address(h[3]), A::Address(aux[0]), A::Address(h[5])]);
    scan(commands, h[5], h[14], ScanExtent::new(10240, t), 2);
    push(commands, 1, (rows * 4) as u32, 1024, vec![A::Address(h[1]), A::Address(aux[1]), A::Address(h[6])]);
    scan(commands, h[6], h[14], ScanExtent::new(10240, t), 3);
    let gate = vec![A::Address(h[5]), A::Address(h[6]), A::Address(h[7]), A::F32(1.0 / 2560.0f32.sqrt())];
    push(commands, 2, (rows * 4) as u32, 512, gate);
    scan(commands, h[7], h[14], ScanExtent::new(4, t), 4);
    push(commands, 3, (rows * 40) as u32, 256, vec![A::Address(h[4]), A::Address(h[7]), A::Address(h[8]), A::I32(t)]);
    scan(commands, h[8], h[14], ScanExtent::new(10240, t), 5);
    push(commands, 1, (rows * 4) as u32, 1024, vec![A::Address(h[8]), A::Address(aux[2]), A::Address(h[9])]);
    scan(commands, h[9], h[14], ScanExtent::new(10240, t), 6);
}

fn push_conv_and_history(commands: &mut Vec<Command>, plan: &BatchPlan) {
    let (h, rows) = (&plan.h, plan.rows);
    let t = rows as i32;
    let conv = vec![
        A::Address(h[2]),
        A::Address(h[9]),
        A::Address(plan.aux[3]),
        A::Address(h[1]),
        A::Address(h[8]),
        A::Address(h[10]),
        A::I32(t),
    ];
    push(commands, 4, (rows * 40) as u32, 256, conv);
    scan(commands, h[10], h[14], ScanExtent::new(10240, t), 7);
    push(commands, 6, (rows * 360) as u32, 256, vec![A::Address(h[2]), A::Address(h[9]), A::Address(h[11]), A::I32(t)]);
    scan(commands, h[11], h[14], ScanExtent::new(92160, t), 8);
    push(commands, 5, 40, 256, vec![A::Address(h[2]), A::Address(h[9]), A::I32(t)]);
    scan(commands, h[1], h[14], ScanExtent::new(10240, t), 9);
}
