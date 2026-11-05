//! Moved out of the parent module by STRA-338: impl GdnFusedPrefix.

#[allow(unused_imports)]
use super::*;


impl<'lease, 'ctx> GdnFusedPrefix<'lease, 'ctx> {
    pub(super) fn ready(&self, step: Step) -> Result<()> {
        if let Some(error) = &self.refusal {
            return Err(error.clone());
        }
        if self.step != step {
            return Err(Error::InvalidQwenShape);
        }
        self.batch.status_handle()?;
        Ok(())
    }
    pub(super) fn latch(&mut self, result: Result<()>) -> Result<()> {
        if let Err(error) = &result {
            self.refusal.get_or_insert_with(|| error.clone());
        }
        result
    }
    /// Admit one caller buffer under `role` with an exact size.
    pub(super) fn bind(
        &mut self,
        role: Role,
        buffer: &'lease DeviceBuffer<'lease>,
        bytes: usize,
    ) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(self.batch.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if bytes == 0 || buffer.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(buffer.bytes, 4)?;
        let status = self.batch.status_handle()?;
        if handle.overlaps(buffer.bytes, status, STATUS_BYTES) {
            return Err(Error::OutputAliasesInput);
        }
        self.bindings.bind(role, handle, buffer.bytes)?;
        if !self.held.iter().any(|held| std::ptr::eq(*held, buffer)) {
            self.held.push(buffer);
        }
        Ok(handle)
    }
    pub(super) fn push(
        &mut self,
        kernel: FusedKernel,
        geometry: ([u32; 3], [u32; 3]),
        args: &[ffi::KernelArg],
    ) -> Result<()> {
        let function = self
            .batch
            .functions
            .as_ref()
            .ok_or(Error::ContextPoisoned)?[kernel.index()];
        self.commands.push(Command {
            function,
            grid: geometry.0,
            block: geometry.1,
            args: ffi::GdnPrefillArguments::new(args)?,
        });
        Ok(())
    }
    pub(super) fn status_word(&self, stage: GdnFusedStage) -> Result<ffi::BufferHandle> {
        self.batch
            .status_handle()?
            .checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)
    }
    /// Complete finite scan of the whole buffer bound to `role`, into the stage's own status word. Stages are
    /// scanned strictly in program order.
    pub(super) fn scan(&mut self, stage: GdnFusedStage, role: Role) -> Result<()> {
        if self.checks != stage.slot() {
            return Err(Error::InvalidQwenShape);
        }
        let (handle, bytes) = self.bindings.get(role)?;
        if bytes != stage.bytes() {
            return Err(Error::InvalidQwenShape);
        }
        let elements = stage.elements();
        let status = self.status_word(stage)?;
        self.push(
            FusedKernel::FiniteF32,
            linear(elements)?,
            &[
                ffi::KernelArg::Pointer(handle),
                ffi::KernelArg::Pointer(status),
                ffi::KernelArg::U32(u32::try_from(elements).map_err(|_| Error::InvalidQwenShape)?),
            ],
        )?;
        self.checks = stage.slot() + 1;
        Ok(())
    }
    pub(super) fn handle(&self, role: Role) -> Result<ffi::BufferHandle> {
        Ok(self.bindings.get(role)?.0)
    }

    /// Admit the program inputs and scan them first: the projected QKV `[10240]` and Z `[6144]` (device-resident,
    /// not yet finite-checked by their producer).
    pub fn scan_inputs(
        &mut self,
        qkv: &'lease DeviceBuffer<'lease>,
        z: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Inputs)?;
            self.bind(Role::Qkv, qkv, GdnFusedStage::Qkv.bytes())?;
            self.bind(Role::Z, z, GdnFusedStage::Z.bytes())?;
            self.scan(GdnFusedStage::Qkv, Role::Qkv)?;
            self.scan(GdnFusedStage::Z, Role::Z)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Seed the in-place candidate state. `Some(resident)`: the bit-exact device copy of the resident mirror (a
    /// key hit). `None`: the caller has already uploaded the canonical host prior into `next_state` (a miss).
    pub fn seed_state(
        &mut self,
        resident: Option<&'lease DeviceBuffer<'lease>>,
        next_state: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Seed)?;
            let next = self.bind(Role::NextState, next_state, GDN_FUSED_T1_STATE_BYTES)?;
            if let Some(resident) = resident {
                let source = self.bind(Role::Resident, resident, GDN_FUSED_T1_STATE_BYTES)?;
                self.push(
                    FusedKernel::CopyF32,
                    linear(STATE_WORDS)?,
                    &[
                        ffi::KernelArg::Pointer(source),
                        ffi::KernelArg::Pointer(next),
                        ffi::KernelArg::U32(
                            u32::try_from(STATE_WORDS).map_err(|_| Error::InvalidQwenShape)?,
                        ),
                    ],
                )?;
            }
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `fused_gdn_conv_l2`: `next_history` holds the canonical prior history (uploaded by the caller) and is updated in
    /// place; `h` receives conv + SiLU + the L2 norms of the first 32 heads. Scans `next_history` then `h`.
    pub fn conv_l2(
        &mut self,
        next_history: &'lease DeviceBuffer<'lease>,
        conv_weights: &'lease DeviceBuffer<'lease>,
        h: &'lease DeviceBuffer<'lease>,
        epsilon: f32,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Conv)?;
            let qkv = self.handle(Role::Qkv)?;
            let hist = self.bind(
                Role::NextHistory,
                next_history,
                GdnFusedStage::NextHistory.bytes(),
            )?;
            let w = self.bind(Role::ConvW, conv_weights, 4 * C * F32)?;
            let h_handle = self.bind(Role::H, h, GdnFusedStage::H.bytes())?;
            self.push(
                FusedKernel::ConvL2,
                ([(C / S) as u32, 1, 1], [S as u32, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(hist),
                    ffi::KernelArg::Pointer(qkv),
                    ffi::KernelArg::Pointer(w),
                    ffi::KernelArg::Pointer(h_handle),
                    ffi::KernelArg::F32(epsilon),
                ],
            )?;
            self.scan(GdnFusedStage::NextHistory, Role::NextHistory)?;
            self.scan(GdnFusedStage::H, Role::H)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `fused_gdn_ab`: gate = softplus(alpha . x + dt) * ssm_a, beta = sigmoid(beta . x). `w_alpha` / `w_beta` are
    /// the exact BF16 `[48][2560]` matrices, `mixed` the exact f32 `[2560]` activation.
    #[allow(clippy::too_many_arguments)] // The Original call has the same operand list.
    pub fn ab(
        &mut self,
        mixed: &'lease DeviceBuffer<'lease>,
        w_alpha: &'lease DeviceBuffer<'lease>,
        w_beta: &'lease DeviceBuffer<'lease>,
        dt: &'lease DeviceBuffer<'lease>,
        ssm_a: &'lease DeviceBuffer<'lease>,
        gate: &'lease DeviceBuffer<'lease>,
        beta: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Ab)?;
            let x = self.bind(Role::Mixed, mixed, N_EMBD * F32)?;
            let wa = self.bind(Role::WAlpha, w_alpha, HV * N_EMBD * F16)?;
            let wb = self.bind(Role::WBeta, w_beta, HV * N_EMBD * F16)?;
            let dt_h = self.bind(Role::Dt, dt, HV * F32)?;
            let a_h = self.bind(Role::A, ssm_a, HV * F32)?;
            let gate_h = self.bind(Role::Gate, gate, GdnFusedStage::Gate.bytes())?;
            let beta_h = self.bind(Role::Beta, beta, GdnFusedStage::Beta.bytes())?;
            if self.checks != GdnFusedStage::RawAlpha.slot() {
                return Err(Error::InvalidQwenShape);
            }
            // Two adjacent private words receive only integer classifications of the original raw accumulators.
            let raw_status = self.batch.status_handle()?.checked_subspan(
                STATUS_BYTES,
                GdnFusedStage::RawAlpha.slot() * F32,
                2 * F32,
            )?;
            self.push(
                FusedKernel::Ab,
                ([((2 * HV + 7) / 8) as u32, 1, 1], [256, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(x),
                    ffi::KernelArg::Pointer(wa),
                    ffi::KernelArg::Pointer(wb),
                    ffi::KernelArg::Pointer(dt_h),
                    ffi::KernelArg::Pointer(a_h),
                    ffi::KernelArg::Pointer(gate_h),
                    ffi::KernelArg::Pointer(beta_h),
                    ffi::KernelArg::Pointer(raw_status),
                ],
            )?;
            self.checks = GdnFusedStage::RawBeta.slot() + 1;
            self.scan(GdnFusedStage::Gate, Role::Gate)?;
            self.scan(GdnFusedStage::Beta, Role::Beta)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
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

    pub(super) fn drain(mut self, fetch: bool) -> Result<Drained> {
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
