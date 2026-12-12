//! STRA-338 size: the phases of `OriginalPromptDevice::run`, extracted in call order.

use super::{
    BufferHandle, C, Error, GR_ENTRIES, KernelModule, NativeBatchWorkspace, OriginalPromptDevice, OriginalPromptRows,
    PLE_ENTRIES, Result, bytes, combine,
};
use crate::CurrentGuard;
use crate::deferred_status::DeferredStatusCheck;
use crate::ple_batch_ffi::Blas;
use crate::ple_batch_ffi::{GemmDims, GemmOperands, GemmScalars, LinearLaunch};

/// The host buffers a run owns until the vendor stream and readback drain; leaked on an uncertain drain.
pub(super) struct RunBuffers {
    pub(super) commands: Vec<C>,
    pub(super) zero: Vec<u8>,
    readback: Vec<u8>,
}

impl RunBuffers {
    pub(super) fn new(commands: Vec<C>, bytes_len: usize) -> Result<Self> {
        let zero = bytes(bytes_len)?;
        let readback = bytes(bytes_len)?;
        Ok(Self { commands, zero, readback })
    }
}

/// The status words of a run: device span, byte length and per-row stride.
pub(super) type StatusSpec = (BufferHandle, usize, usize);

fn kernel_label(family: u8, index: usize) -> &'static str {
    let entries = match family {
        1 => PLE_ENTRIES,
        3 => crate::prefill_stage::ENTRIES,
        _ => GR_ENTRIES,
    };
    entries.get(index).and_then(|e| e.to_str().ok()).unwrap_or("kernel")
}

impl<'ctx> OriginalPromptDevice<'ctx> {
    pub(super) fn enter_for_run(
        &mut self,
        lease: &mut OriginalPromptRows<'_, '_, '_>,
    ) -> Result<CurrentGuard<'ctx, 'ctx>> {
        match self.context.enter() {
            Ok(g) => Ok(g),
            Err(e) => {
                self.failed = true;
                lease.mark_failed();
                self.context.retain_driver();
                Err(e)
            }
        }
    }

    /// Zeroes the status words (immediate) or queues their zeroing on the stream (deferred).
    pub(super) fn begin_status(
        &self,
        blas: &Blas,
        (status, bytes, _): StatusSpec,
        defer: bool,
        zero: &[u8],
    ) -> Result<()> {
        if defer {
            return crate::deferred_status::begin(self.context, status, bytes, blas.stream(), self.capacity * 40);
        }
        self.context.driver.api.copy_from(status, zero)?;
        self.context.driver.api.synchronize()
    }

    fn family_module(&self, family: u8) -> Result<&KernelModule> {
        match family {
            0 => self.pack.as_ref(),
            1 => self.ple.as_ref(),
            3 => self.stage.as_ref(),
            _ => self.gr.as_ref(),
        }
        .ok_or(Error::ContextPoisoned)
    }

    /// Launches one command; the outer error is a missing module, which leaves the run at once.
    fn launch_one(&self, blas: &Blas, cmd: &mut C, timed: bool) -> Result<(Result<()>, &'static str)> {
        match cmd {
            C::Kernel { family, index, grid, block, args } => {
                let module = self.family_module(*family)?;
                let label = if timed { kernel_label(*family, *index) } else { "gemm" };
                Ok((module.launch(*index, LinearLaunch::new(*grid, *block, blas.stream()), args), label))
            }
            C::Gemm { input, weight, output, t, n, k, alpha, beta } => {
                let operands = GemmOperands { x: *input, w: *weight, y: *output };
                let dims = GemmDims { tokens: *t, outputs: *n, depth: *k };
                Ok((blas.gemm_bf16(operands, dims, GemmScalars { alpha, beta }), "gemm"))
            }
        }
    }

    /// Launches the commands in order while `op` holds; LELEKA_PREFILL_PROFILE_SYNC drains and charges each one.
    pub(super) fn launch_commands(&self, blas: &Blas, commands: &mut [C], mut op: Result<()>) -> Result<Result<()>> {
        let timed = crate::command_profile::enabled();
        for (position, cmd) in commands.iter_mut().enumerate() {
            if op.is_err() {
                break;
            }
            // Measurement timer, not decision logic (instant-now exception in architecture.json).
            let started = std::time::Instant::now();
            let (launched, label) = self.launch_one(blas, cmd, timed)?;
            op = launched;
            if let Err(error) = &op
                && crate::driver_errors_traced()
            {
                eprintln!("prompt device command {position} ({label}) refused: {error:?}");
            }
            if timed && op.is_ok() {
                op = blas.synchronize();
                crate::command_profile::add(self.profile_tag, position + 1, label, started.elapsed());
            }
        }
        Ok(op)
    }

    /// No host wait: the words and the cross-stream ordering are queued on the stream (deferred_status.rs).
    pub(super) fn finish_deferred(
        &mut self,
        (lease, workspace): (&mut OriginalPromptRows<'_, '_, '_>, &mut NativeBatchWorkspace<'ctx>),
        (guard, op, buffers): (CurrentGuard<'ctx, 'ctx>, Result<()>, RunBuffers),
        ((status, status_bytes, stride), order, labels): (StatusSpec, &[usize], &[&'static str]),
    ) -> Result<()> {
        // a poisoned workspace is a queueing failure like any other: the guard is popped and the buffers are kept
        let stream = workspace.blas().map(|blas| blas.stream());
        let queued = match (op, stream) {
            (Ok(()), Ok(stream)) => {
                let spec = DeferredStatusCheck { status, bytes: status_bytes, stride, order, labels };
                crate::deferred_status::finish(self.context, stream, spec)
            }
            (Err(error), _) | (Ok(()), Err(error)) => Err(error),
        };
        let pop = guard.finish();
        if queued.is_err() || pop.is_err() {
            self.failed = true;
            lease.mark_failed();
            workspace.mark_failed();
            std::mem::forget(buffers);
            self.context.retain_driver();
            return combine(queued, pop);
        }
        // cuLaunchKernel copies its parameter values at the call and cuBLAS (host pointer mode) reads alpha/beta at the
        // call, so the argument vectors need not outlive the enqueue (the immediate path keeps them until its drain
        // as a conservative audit rule; the failure path above still leaks them)
        drop(buffers.commands);
        Ok(())
    }

    /// Drains both streams, reads the status words back and evaluates them.
    pub(super) fn finish_immediate(
        &mut self,
        (lease, workspace): (&mut OriginalPromptRows<'_, '_, '_>, &mut NativeBatchWorkspace<'ctx>),
        (guard, mut op, mut buffers): (CurrentGuard<'ctx, 'ctx>, Result<()>, RunBuffers),
        (spec, order, labels): (StatusSpec, &[usize], &[&'static str]),
    ) -> Result<()> {
        let sync = workspace.blas().and_then(|blas| blas.synchronize());
        if op.is_ok() && sync.is_ok() {
            op = self.context.driver.api.copy_to(spec.0, &mut buffers.readback)
        }
        let all = self.context.driver.api.synchronize();
        let pop = guard.finish();
        let buffers = self.settle_run((lease, workspace), [op, sync, all, pop], buffers)?;
        self.evaluate_status(lease, &buffers.readback, (spec.2, order, labels))
    }

    /// Marks everything failed on any error; an uncertain drain leaks the buffers.
    fn settle_run(
        &mut self,
        (lease, workspace): (&mut OriginalPromptRows<'_, '_, '_>, &mut NativeBatchWorkspace<'ctx>),
        [op, sync, all, pop]: [Result<()>; 4],
        buffers: RunBuffers,
    ) -> Result<RunBuffers> {
        if op.is_err() || sync.is_err() || all.is_err() || pop.is_err() {
            self.failed = true;
            lease.mark_failed();
            workspace.mark_failed()
        }
        if sync.is_err() || all.is_err() || pop.is_err() {
            std::mem::forget(buffers);
            self.context.retain_driver();
            return combine(combine(combine(op, sync), all), pop).map(|()| unreachable!("uncertain drain"));
        }
        combine(combine(combine(op, sync), all), pop)?;
        Ok(buffers)
    }

    /// Unknown status is never a usable finite product, including a later word after an earlier numerical flag. All
    /// actual kernels write 0/1. The evaluation is shared with the deferred path (deferred_status::evaluate).
    fn evaluate_status(
        &mut self,
        lease: &mut OriginalPromptRows<'_, '_, '_>,
        readback: &[u8],
        (stride, order, labels): (usize, &[usize], &[&'static str]),
    ) -> Result<()> {
        if let Err(e) = crate::deferred_status::evaluate(readback, stride, order, labels) {
            if matches!(e, Error::InvalidDriverValue(_)) {
                self.failed = true;
                lease.mark_failed();
                self.context.retain_driver();
            }
            return Err(e);
        }
        Ok(())
    }
}
