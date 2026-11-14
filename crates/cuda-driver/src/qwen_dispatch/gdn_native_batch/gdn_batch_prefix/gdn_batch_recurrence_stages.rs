//! Late stages of the batched GDN prefill program: the whole-chunk recurrence, output norm and output projection,
//! then finish, which drains the program in one fence (status words and history read back; failures poison it).

use super::native_projection::{NativeProjection, ProjectionOperands};
use super::{
    DeviceBuffer, Drained, Error, F16, F32, GDN_BATCH_EPSILON, GdnBatchCompletion, GdnBatchPrefix, GdnBatchStage,
    GdnNativeFormat, HISTORY_WORDS, HV, Kernel, N, Result, Role, S, STATE_WORDS, STATUS_BYTES, Step, ZV, combine,
    decode_statuses, ffi, staging,
};

impl<'lease, 'ctx> GdnBatchPrefix<'lease, 'ctx> {
    /// `gdn_rec_cols_pipe`: the whole-chunk recurrence. `state_in` is the
    /// immutable prior state `[128][48][128]`, `state_out` the separate final
    /// state; `y` receives the un-normalized readout `oc` `[T][6144]`. Then the
    /// per-step state witness (written by the kernel) and then the NextState and
    /// Readout scans (earliest refusal first).
    pub fn recurrence(
        &mut self,
        state_in: &'lease DeviceBuffer<'lease>,
        state_out: &'lease DeviceBuffer<'lease>,
        y: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Recurrence)?;
            let arguments = self.recurrence_arguments(state_in, state_out, y)?;
            self.push_kernel(Kernel::RecColsPipe, ([(HV * (S / 32)) as u32, 1, 1], [32, 4, 1]), &arguments)?;
            self.scan(GdnBatchStage::NextState, Role::StateOut)?;
            self.scan(GdnBatchStage::Readout, Role::Y)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Binds the recurrence operands and the per-step witness word; returns the kernel arguments in order.
    fn recurrence_arguments(
        &mut self,
        state_in: &'lease DeviceBuffer<'lease>,
        state_out: &'lease DeviceBuffer<'lease>,
        y: &'lease DeviceBuffer<'lease>,
    ) -> Result<[ffi::KernelArg; 8]> {
        let t = self.tokens;
        let h = self.handle(Role::H)?;
        let gate = self.handle(Role::Gate)?;
        let beta = self.handle(Role::Beta)?;
        let s_in = self.bind(Role::StateIn, state_in, STATE_WORDS * F32, false)?;
        let s_out = self.bind(Role::StateOut, state_out, STATE_WORDS * F32, false)?;
        let y_h = self.bind(Role::Y, y, t * ZV * F32, false)?;
        let witness = self.witness_word(GdnBatchStage::StateSteps)?;
        Ok([
            ffi::KernelArg::Pointer(s_in),
            ffi::KernelArg::Pointer(s_out),
            ffi::KernelArg::Pointer(h),
            ffi::KernelArg::Pointer(gate),
            ffi::KernelArg::Pointer(beta),
            ffi::KernelArg::Pointer(y_h),
            ffi::KernelArg::I64(t as i64),
            ffi::KernelArg::Pointer(witness),
        ])
    }
    /// `gdn_out_norm`: in place on `y` (f32) plus the half image `y16`
    /// (`hf(v)`), gated by `z`; then the Y and Y16 scans.
    pub fn out_norm(&mut self, gamma: &'lease DeviceBuffer<'lease>, y16: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            self.ready(Step::OutNorm)?;
            let t = self.tokens;
            let z = self.handle(Role::Z)?;
            let y = self.handle(Role::Y)?;
            let gamma_h = self.bind(Role::Gamma, gamma, S * F32, false)?;
            let y16_h = self.bind(Role::Y16, y16, t * ZV * F16, false)?;
            self.push_kernel(
                Kernel::OutNorm,
                ([t as u32, HV as u32, 1], [128, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(z),
                    ffi::KernelArg::Pointer(gamma_h),
                    ffi::KernelArg::F32(GDN_BATCH_EPSILON),
                    ffi::KernelArg::Pointer(y),
                    ffi::KernelArg::Pointer(y16_h),
                ],
            )?;
            self.scan(GdnBatchStage::Y, Role::Y)?;
            self.scan(GdnBatchStage::Y16, Role::Y16)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Native `ssm_out` projection from the FP16 `y16`: `Y[T,2560] = y16 . W^T`
    /// into `bo`; then the Bo scan.
    pub fn project_out(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        bo: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Out)?;
            let bytes = self.tokens * N * F32;
            let projection = NativeProjection { format, rows: N, depth: ZV, output_bytes: bytes };
            let operands = ProjectionOperands {
                weights: (Role::OutW, weights),
                scratch,
                activation: Role::Y16,
                output: (Role::Bo, bo),
            };
            self.project_native(projection, operands)?;
            self.scan(GdnBatchStage::Bo, Role::Bo)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    /// Drain the complete admitted prefix once. Earlier numerical refusal beats
    /// a later admission error; an admission error with a clean prefix is the
    /// returned error. No usable history is returned on numerical refusal.
    pub fn finish(mut self) -> Result<GdnBatchCompletion> {
        let complete = self.step == Step::Done && self.fetch.is_some();
        if !complete && self.refusal.is_none() {
            self.refusal = Some(Error::InvalidQwenShape);
        }
        let drained = self.drain(complete)?;
        if drained.refusal.is_none()
            && let Some(error) = drained.deferred
        {
            return Err(error);
        }
        Ok(GdnBatchCompletion {
            refusal: drained.refusal,
            next_history: if drained.refusal.is_none() { drained.next_history } else { None },
        })
    }

    pub(in super::super) fn drain(mut self, fetch: bool) -> Result<Drained> {
        let (status, mut statuses, mut fetched, write_fetch) = self.drain_buffers(fetch)?;
        if self.commands.len() > 1 {
            let fenced = self.fenced(status, &mut statuses, &mut fetched, write_fetch)?;
            if fenced.uncertain {
                // Completion is uncertain: retain every actual argument/staging
                // owner and every borrowed buffer; Context poison forbids reuse.
                std::mem::forget((self.commands, self.held, statuses, fetched));
                return fenced.outcome.map(|()| unreachable!("uncertain GDN batch drain"));
            }
            fenced.outcome?;
        }
        let refusal = self.decoded_refusal(&statuses)?;
        let next_history = fetched_history(write_fetch, refusal.is_none(), &fetched)?;
        Ok(Drained { refusal, deferred: self.refusal, next_history })
    }
    /// The status handle and the host staging of one drain; whether the history is fetched.
    fn drain_buffers(&self, fetch: bool) -> Result<(ffi::BufferHandle, Vec<u8>, Vec<u8>, bool)> {
        let status = self.batch.status_handle()?;
        let statuses = staging(STATUS_BYTES)?;
        let write_fetch = fetch && self.refusal.is_none();
        let fetched = staging(if write_fetch { HISTORY_WORDS * F32 } else { 0 })?;
        Ok((status, statuses, fetched, write_fetch))
    }
    /// Decodes the status words; an undecodable readback latches the batch and poisons the context.
    fn decoded_refusal(&mut self, statuses: &[u8]) -> Result<Option<GdnBatchStage>> {
        match decode_statuses(statuses, self.checks) {
            Ok(refusal) => Ok(refusal),
            Err(error) => {
                self.batch.failed = true;
                self.batch.context.poisoned.set(true);
                Err(error)
            }
        }
    }
    /// Runs the commands under one context entry, reads the status words (and the history) back and synchronizes.
    ///
    /// The caller's inputs arrived by synchronous pageable H2D, which may return after host staging only. The
    /// program runs on the adapter's dedicated NON-BLOCKING stream, which the legacy default stream does not order
    /// against: one real context synchronization separates them. Every program kernel and GEMM is on the
    /// non-blocking stream: the D2H is only ordered after them by the completion fence.
    fn fenced(
        &mut self,
        status: ffi::BufferHandle,
        statuses: &mut [u8],
        fetched: &mut [u8],
        write_fetch: bool,
    ) -> Result<Fenced> {
        let context = self.batch.context;
        let guard = context.enter().inspect_err(|_| {
            self.batch.failed = true;
            context.poisoned.set(true);
        })?;
        let api = &context.driver.api;
        let mut operation = api.synchronize();
        if operation.is_ok() {
            operation = self.launch_commands();
        }
        let sync = api.synchronize();
        if operation.is_ok() && sync.is_ok() {
            operation = api.copy_to(status, statuses);
        }
        if operation.is_ok() && sync.is_ok() && write_fetch {
            let source = self.fetch.ok_or(Error::InvalidQwenShape)?;
            operation = api.copy_to(source, fetched);
        }
        let pop = guard.finish();
        Ok(self.settle([operation, sync, pop]))
    }
    /// Launches the commands in order until one fails.
    fn launch_commands(&mut self) -> Result<()> {
        let context = self.batch.context;
        let mut operation = Ok(());
        for command in &mut self.commands {
            operation = command.launch(context);
            if operation.is_err() {
                break;
            }
        }
        operation
    }
    /// Latches the batch and poisons the context on any failure; a failed fence or pop leaves completion uncertain.
    fn settle(&mut self, [operation, sync, pop]: [Result<()>; 3]) -> Fenced {
        let failed = operation.is_err() || sync.is_err() || pop.is_err();
        let uncertain = sync.is_err() || pop.is_err();
        let outcome = combine(combine(operation, sync), pop);
        if failed {
            self.batch.failed = true;
            self.batch.context.poisoned.set(true);
        }
        Fenced { outcome, uncertain }
    }
}

/// The result of one fenced drain: the combined outcome and whether completion is uncertain.
struct Fenced {
    outcome: Result<()>,
    uncertain: bool,
}

/// The canonical next history, when it was fetched and no stage refused.
fn fetched_history(write_fetch: bool, no_refusal: bool, fetched: &[u8]) -> Result<Option<Box<[f32]>>> {
    if write_fetch && no_refusal { Ok(Some(history_words(fetched)?)) } else { Ok(None) }
}

/// The canonical next history as words, in the order fetched.
fn history_words(fetched: &[u8]) -> Result<Box<[f32]>> {
    let mut values = Vec::new();
    values.try_reserve_exact(HISTORY_WORDS).map_err(|_| Error::HostAllocation)?;
    values.extend(fetched.as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word)));
    Ok(values.into_boxed_slice())
}
