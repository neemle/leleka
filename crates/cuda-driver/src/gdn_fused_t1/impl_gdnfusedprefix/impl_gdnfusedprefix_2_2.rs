//! Moved out of the parent module by STRA-338: impl GdnFusedPrefix (2).

#[allow(unused_imports)]
use super::*;



impl<'lease, 'ctx> GdnFusedPrefix<'lease, 'ctx> {
    /// `fused_gdn_step_norm`: the in-place state update, readout and per-head norm / ssm_norm / sigmoid(z) gate.
    /// `gamma` is the f32 `[128]` ssm_norm weight; `y` receives the f32 `[6144]` normalized readout. Scans `y` then
    /// the whole updated state.
    pub fn step_norm(
        &mut self,
        gamma: &'lease DeviceBuffer<'lease>,
        y: &'lease DeviceBuffer<'lease>,
        epsilon: f32,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Norm)?;
            let state = self.handle(Role::NextState)?;
            let h = self.handle(Role::H)?;
            let gate = self.handle(Role::Gate)?;
            let beta = self.handle(Role::Beta)?;
            let z = self.handle(Role::Z)?;
            let gamma_h = self.bind(Role::Gamma, gamma, S * F32)?;
            let y_h = self.bind(Role::Y, y, GdnFusedStage::Y.bytes())?;
            self.push(
                FusedKernel::StepNorm,
                ([HV as u32, 1, 1], [S as u32, 4, 1]),
                &[
                    ffi::KernelArg::Pointer(state),
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::Pointer(gate),
                    ffi::KernelArg::Pointer(beta),
                    ffi::KernelArg::Pointer(z),
                    ffi::KernelArg::Pointer(gamma_h),
                    ffi::KernelArg::F32(epsilon),
                    ffi::KernelArg::Pointer(y_h),
                ],
            )?;
            self.scan(GdnFusedStage::Y, Role::Y)?;
            self.scan(GdnFusedStage::State, Role::NextState)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Ask for the candidate state and history on the host after a clean complete drain.
    pub fn fetch_candidate(&mut self) -> Result<()> {
        let result = (|| {
            self.ready(Step::Fetch)?;
            let state = self.handle(Role::NextState)?;
            let history = self.handle(Role::NextHistory)?;
            self.fetch = Some((state, history));
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    /// Drain the complete admitted prefix once. Earlier numerical refusal beats a later admission error; an
    /// admission error with a clean prefix is the returned error. No candidate is returned on numerical refusal.
    pub fn finish(mut self) -> Result<GdnFusedCompletion> {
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
        Ok(GdnFusedCompletion {
            refusal: drained.refusal,
            fetched: if drained.refusal.is_none() {
                drained.fetched
            } else {
                None
            },
        })
    }

    pub(in super::super) fn drain(mut self, fetch: bool) -> Result<Drained> {
        let status = self.batch.status_handle()?;
        let mut statuses = staging(STATUS_BYTES)?;
        let write_fetch = fetch && self.refusal.is_none();
        let mut fetched_state = staging(if write_fetch {
            GDN_FUSED_T1_STATE_BYTES
        } else {
            0
        })?;
        let mut fetched_history = staging(if write_fetch { HISTORY_WORDS * F32 } else { 0 })?;
        if self.commands.len() > 1 {
            let context = self.batch.context;
            let guard = context.enter().inspect_err(|_| {
                self.batch.failed = true;
                context.poisoned.set(true);
            })?;
            // The caller's inputs may have arrived by synchronous pageable H2D (candidate history/state seeds), which
            // can return after host staging only: one real context synchronization precedes the first launch.
            let stream = GdnStream::default_stream();
            let mut operation = context.driver.api.synchronize();
            if operation.is_ok() {
                for command in &mut self.commands {
                    operation = context.driver.api.launch_gdn_native(
                        command.function,
                        stream,
                        command.grid,
                        command.block,
                        &mut command.args,
                    );
                    if operation.is_err() {
                        break;
                    }
                }
            }
            // Every kernel ran on the default stream; the D2H below is ordered after them by this completion fence.
            let sync = context.driver.api.synchronize();
            if operation.is_ok() && sync.is_ok() {
                operation = context.driver.api.copy_to(status, &mut statuses);
            }
            if operation.is_ok() && sync.is_ok() && write_fetch {
                let (state, history) = self.fetch.ok_or(Error::InvalidQwenShape)?;
                operation = context.driver.api.copy_to(state, &mut fetched_state);
                if operation.is_ok() {
                    operation = context.driver.api.copy_to(history, &mut fetched_history);
                }
            }
            let pop = guard.finish();
            if operation.is_err() || sync.is_err() || pop.is_err() {
                self.batch.failed = true;
                context.poisoned.set(true);
            }
            if sync.is_err() || pop.is_err() {
                // Completion is uncertain: retain every actual argument/staging owner. The borrowed buffers are kept alive
                // by the poisoned context (it refuses to enter, so their frees leak instead of racing the device).
                std::mem::forget((
                    self.commands,
                    self.held,
                    statuses,
                    fetched_state,
                    fetched_history,
                ));
                return combine(combine(operation, sync), pop)
                    .map(|()| unreachable!("uncertain fused GDN T1 drain"));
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
        let fetched = if write_fetch && refusal.is_none() {
            Some((
                words::<f32>(&fetched_state, f32::from_le_bytes)?,
                words::<f32>(&fetched_history, f32::from_le_bytes)?,
            ))
        } else {
            None
        };
        Ok(Drained {
            refusal,
            deferred: self.refusal,
            fetched,
        })
    }
}
