//! Moved out of the parent module by STRA-338: impl GdnBatchPrefix (3).

#[allow(unused_imports)]
use super::*;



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
            let t = self.tokens;
            let h = self.handle(Role::H)?;
            let gate = self.handle(Role::Gate)?;
            let beta = self.handle(Role::Beta)?;
            let s_in = self.bind(Role::StateIn, state_in, STATE_WORDS * F32, false)?;
            let s_out = self.bind(Role::StateOut, state_out, STATE_WORDS * F32, false)?;
            let y_h = self.bind(Role::Y, y, t * ZV * F32, false)?;
            let witness = self.witness_word(GdnBatchStage::StateSteps)?;
            self.push_kernel(
                Kernel::RecColsPipe,
                ([(HV * (S / 32)) as u32, 1, 1], [32, 4, 1]),
                &[
                    ffi::KernelArg::Pointer(s_in),
                    ffi::KernelArg::Pointer(s_out),
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::Pointer(gate),
                    ffi::KernelArg::Pointer(beta),
                    ffi::KernelArg::Pointer(y_h),
                    ffi::KernelArg::I64(t as i64),
                    ffi::KernelArg::Pointer(witness),
                ],
            )?;
            self.scan(GdnBatchStage::NextState, Role::StateOut)?;
            self.scan(GdnBatchStage::Readout, Role::Y)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `gdn_out_norm`: in place on `y` (f32) plus the half image `y16`
    /// (`hf(v)`), gated by `z`; then the Y and Y16 scans.
    pub fn out_norm(
        &mut self,
        gamma: &'lease DeviceBuffer<'lease>,
        y16: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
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
            self.project_native(
                format,
                (Role::OutW, weights),
                scratch,
                Role::Y16,
                (Role::Bo, bo),
                N,
                ZV,
                bytes,
            )?;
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
            next_history: if drained.refusal.is_none() {
                drained.next_history
            } else {
                None
            },
        })
    }

    pub(in super::super) fn drain(mut self, fetch: bool) -> Result<Drained> {
        let status = self.batch.status_handle()?;
        let mut statuses = staging(STATUS_BYTES)?;
        let write_fetch = fetch && self.refusal.is_none();
        let mut fetched = staging(if write_fetch { HISTORY_WORDS * F32 } else { 0 })?;
        if self.commands.len() > 1 {
            let context = self.batch.context;
            let guard = context.enter().inspect_err(|_| {
                self.batch.failed = true;
                context.poisoned.set(true);
            })?;
            // The caller's inputs arrived by synchronous pageable H2D, which may
            // return after host staging only. The program runs on the adapter's
            // dedicated NON-BLOCKING stream, which the legacy default stream does
            // not order against: one real context synchronization separates them.
            let mut operation = context.driver.api.synchronize();
            if operation.is_ok() {
                for command in &mut self.commands {
                    operation = command.launch(context);
                    if operation.is_err() {
                        break;
                    }
                }
            }
            // Every program kernel and GEMM is on the non-blocking stream: the
            // D2H below is only ordered after them by this completion fence.
            let sync = context.driver.api.synchronize();
            if operation.is_ok() && sync.is_ok() {
                operation = context.driver.api.copy_to(status, &mut statuses);
            }
            if operation.is_ok() && sync.is_ok() && write_fetch {
                let source = self.fetch.ok_or(Error::InvalidQwenShape)?;
                operation = context.driver.api.copy_to(source, &mut fetched);
            }
            let pop = guard.finish();
            if operation.is_err() || sync.is_err() || pop.is_err() {
                self.batch.failed = true;
                context.poisoned.set(true);
            }
            if sync.is_err() || pop.is_err() {
                // Completion is uncertain: retain every actual argument/staging
                // owner and every borrowed buffer; Context poison forbids reuse.
                std::mem::forget((self.commands, self.held, statuses, fetched));
                return combine(combine(operation, sync), pop)
                    .map(|()| unreachable!("uncertain GDN batch drain"));
            }
            combine(combine(operation, sync), pop)?;
        }
        let refusal = match decode_statuses(&statuses, self.checks) {
            Ok(refusal) => refusal,
            Err(error) => {
                self.batch.failed = true;
                self.batch.context.poisoned.set(true);
                return Err(error);
            }
        };
        let next_history = if write_fetch && refusal.is_none() {
            let mut values = Vec::new();
            values
                .try_reserve_exact(HISTORY_WORDS)
                .map_err(|_| Error::HostAllocation)?;
            values.extend(
                fetched
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word)),
            );
            Some(values.into_boxed_slice())
        } else {
            None
        };
        Ok(Drained {
            refusal,
            deferred: self.refusal,
            next_history,
        })
    }
}
