//! Drain of `OriginalGdnPromptDevice::produce` (STRA-338): submits the command list on the batch stream, reads the
//! status words and the final history back, and decides whether the run was clean. A failed drain retains the command
//! and host buffers, because driver work may still reference them.

use super::{
    DeviceCommand, Error, GdnBatchStage, GdnStream, GdnWidths, Handles, KernelModule, NativeBatchWorkspace,
    OriginalGdnPromptDevice, Result, SLOTS, STATUS_BYTES, combine, decode_statuses, ffi, staging,
};
use crate::CurrentGuard;
use crate::ple_batch_ffi::{GdnGemmLayout, GemmDims, GemmOperands, LinearLaunch};

/// Host buffers of one run: the history upload, the status words and final history read back, and the decoded history.
struct Host {
    history_bytes: Vec<u8>,
    flags: Vec<u8>,
    final_history: Vec<u8>,
    values: Vec<f32>,
}

impl Host {
    fn new(history: &[f32], w: GdnWidths) -> Result<Self> {
        let mut history_bytes = staging(w.history_words() * 4)?;
        for (x, b) in history.iter().zip(history_bytes.as_chunks_mut::<4>().0) {
            b.copy_from_slice(&x.to_le_bytes())
        }
        let flags = staging(STATUS_BYTES)?;
        let final_history = staging(w.history_words() * 4)?;
        let mut values = Vec::new();
        values.try_reserve_exact(w.history_words()).map_err(|_| Error::HostAllocation)?;
        Ok(Self { history_bytes, flags, final_history, values })
    }
    /// Retains the command and host staging buffers of a failed drain; the decoded values are released normally.
    fn retain(self, commands: Vec<DeviceCommand>) {
        let Self { history_bytes, flags, final_history, values } = self;
        std::mem::forget((commands, history_bytes, flags, final_history));
        drop(values);
    }
}

fn command_label(cmd: &DeviceCommand) -> &'static str {
    match cmd {
        DeviceCommand::Kernel { .. } => "kernel",
        DeviceCommand::Gemm { .. } => "gemm",
        DeviceCommand::Stage { .. } => "stage",
        DeviceCommand::TensorCore { .. } => "tensor-core",
    }
}

impl<'ctx> OriginalGdnPromptDevice<'ctx> {
    /// Runs the commands and returns the final history, or the refusal of the first stage that was not finite.
    pub(in super::super) fn drain(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        commands: Vec<DeviceCommand>,
        history: &[f32],
        run: (&Handles, usize),
    ) -> Result<Box<[f32]>> {
        let host = Host::new(history, self.widths())?;
        let host = self.execute(workspace, (commands, host), run)?;
        self.decode_run(host)
    }
    pub(super) fn fail_context(&mut self) {
        self.failed = true;
        self.context.poison();
        self.context.retain_driver();
    }
    fn execute(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        owned: (Vec<DeviceCommand>, Host),
        run: (&Handles, usize),
    ) -> Result<Host> {
        let ((mut commands, mut host), (hd, t)) = (owned, run);
        let blas = workspace.blas()?;
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                self.fail_context();
                return Err(e);
            }
        };
        let guard = self.ensure_stage(guard)?;
        let outcome = self.stream_run(blas, (&mut commands, &mut host), (hd, t));
        let pop = guard.finish();
        let result = combine(outcome, pop);
        if result.is_err() {
            // A failed drain has no trustworthy completion boundary. Retain the
            // command and host buffers before returning, so none can be freed
            // while driver work may still reference them.
            self.fail_context();
            host.retain(commands);
            workspace.mark_failed();
            return result.map(|()| unreachable!("failed GDN drain"));
        }
        Ok(host)
    }
    /// Submits the commands, drains the stream and reads the status words and final history back.
    fn stream_run(
        &self,
        blas: &crate::ple_batch_ffi::Blas,
        buffers: (&mut [DeviceCommand], &mut Host),
        run: (&Handles, usize),
    ) -> Result<()> {
        let ((commands, host), (hd, t)) = (buffers, run);
        let timed = crate::command_profile::enabled();
        let mut operation = self.submit(blas, commands, (&host.history_bytes, hd.hin, t), timed);
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let started = std::time::Instant::now();
        let sync = blas.synchronize();
        if operation.is_ok() && sync.is_ok() {
            operation = self.read_back(hd, host);
        }
        let all = self.context.driver.api.synchronize();
        if timed {
            crate::command_profile::add("gdn", 999, "drain+readback", started.elapsed());
        }
        combine(combine(operation, sync), all)
    }
    fn ensure_stage(&mut self, guard: CurrentGuard<'ctx, 'ctx>) -> Result<CurrentGuard<'ctx, 'ctx>> {
        if self.stage.is_none() {
            match KernelModule::load(crate::prefill_stage::PTX, crate::prefill_stage::ENTRIES) {
                Ok(m) => self.stage = Some(m),
                Err(e) => {
                    let pop = guard.finish();
                    self.failed = true;
                    return combine(Err(e), pop).map(|()| unreachable!("stage module"));
                }
            }
        }
        Ok(guard)
    }
    /// Uploads the history and launches the commands in order; stops at the first failure.
    fn submit(
        &self,
        blas: &crate::ple_batch_ffi::Blas,
        commands: &mut [DeviceCommand],
        upload: (&[u8], ffi::BufferHandle, usize),
        timed: bool,
    ) -> Result<()> {
        let (bytes, hin, t) = upload;
        let api = &self.context.driver.api;
        let started = std::time::Instant::now();
        let mut operation = api.copy_from(hin, bytes).and_then(|()| api.synchronize());
        if timed {
            crate::command_profile::add("gdn", 0, "history upload", started.elapsed());
        }
        for (index, cmd) in commands.iter_mut().enumerate() {
            if operation.is_err() {
                break;
            }
            let started = std::time::Instant::now();
            let label = command_label(cmd);
            operation = self.launch(blas, cmd, t);
            if timed && operation.is_ok() {
                operation = blas.synchronize();
                crate::command_profile::add("gdn", index + 1, label, started.elapsed());
            }
        }
        operation
    }
    fn launch(&self, blas: &crate::ple_batch_ffi::Blas, cmd: &mut DeviceCommand, t: usize) -> Result<()> {
        match cmd {
            DeviceCommand::Kernel { function, grid, block, args } => self.context.driver.api.launch_gdn_native(
                *function,
                GdnStream::from_raw(blas.stream()),
                crate::GdnGeometry { grid: *grid, block: *block },
                args,
            ),
            DeviceCommand::Gemm { bf16, x, w, y, n, k, ldy, offset, beta } => blas.gemm_gdn(
                GemmOperands { x: *x, w: *w, y: *y },
                GemmDims { tokens: t as i32, outputs: *n, depth: *k },
                GdnGemmLayout { is_bf16: *bf16, ldy: *ldy, y_offset: *offset },
                beta,
            ),
            DeviceCommand::Stage { index, grid, block, args } => match self.stage.as_ref() {
                Some(module) => module.launch(*index, LinearLaunch::new(*grid, *block, blas.stream()), args),
                None => Err(Error::ContextPoisoned),
            },
            DeviceCommand::TensorCore { entry, grid, block, smem, args } => {
                self.launch_tensor_core(blas, (*entry, *grid, *block, *smem), args)
            }
        }
    }
    fn read_back(&self, hd: &Handles, host: &mut Host) -> Result<()> {
        let api = &self.context.driver.api;
        api.copy_to(hd.status, &mut host.flags).and_then(|()| api.copy_to(hd.hout, &mut host.final_history))
    }
    /// The first refused stage, or the final history when every guard stayed clean.
    fn decode_run(&mut self, mut host: Host) -> Result<Box<[f32]>> {
        let refusal = match decode_statuses(&host.flags, SLOTS) {
            Ok(r) => r,
            Err(e) => {
                self.fail_context();
                return Err(e);
            }
        };
        if let Some(stage) = refusal {
            return Err(Error::NonFiniteMmqOutput(match stage {
                GdnBatchStage::Bo => "GDN block",
                _ => "GDN prompt stage",
            }));
        }
        host.values.extend(host.final_history.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)));
        if host.values.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("GDN final history"));
        }
        Ok(host.values.into_boxed_slice())
    }
}
