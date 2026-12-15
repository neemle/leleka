//! First half of the fused GDN T1 program: step order, role-bound buffer admission, ordered finite scans, and the
//! input scan, state seeding, conv+L2 and gate/beta (ab) kernels. The step norm and the drain are in the sibling file.

use super::{
    C, Command, DeviceBuffer, Error, F16, F32, FusedKernel, GDN_FUSED_T1_STATE_BYTES, GdnAbBuffers, GdnFusedPrefix,
    GdnFusedStage, HV, N_EMBD, Result, Role, S, STATE_WORDS, STATUS_BYTES, Step, ffi, linear,
};

impl<'lease, 'ctx> GdnFusedPrefix<'lease, 'ctx> {
    pub(in super::super) fn ready(&self, step: Step) -> Result<()> {
        if let Some(error) = &self.refusal {
            return Err(error.clone());
        }
        if self.step != step {
            return Err(Error::InvalidQwenShape);
        }
        self.batch.status_handle()?;
        Ok(())
    }
    pub(in super::super) fn latch(&mut self, result: Result<()>) -> Result<()> {
        if let Err(error) = &result {
            self.refusal.get_or_insert_with(|| error.clone());
        }
        result
    }
    /// Admit one caller buffer under `role` with an exact size.
    pub(in super::super) fn bind(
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
    pub(in super::super) fn push(
        &mut self,
        kernel: FusedKernel,
        geometry: ([u32; 3], [u32; 3]),
        args: &[ffi::KernelArg],
    ) -> Result<()> {
        let function = self.batch.functions.as_ref().ok_or(Error::ContextPoisoned)?[kernel.index()];
        self.commands.push(Command {
            function,
            grid: geometry.0,
            block: geometry.1,
            args: ffi::GdnPrefillArguments::new(args)?,
        });
        Ok(())
    }
    pub(in super::super) fn status_word(&self, stage: GdnFusedStage) -> Result<ffi::BufferHandle> {
        self.batch.status_handle()?.checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)
    }
    /// Complete finite scan of the whole buffer bound to `role`, into the stage's own status word. Stages are
    /// scanned strictly in program order.
    pub(in super::super) fn scan(&mut self, stage: GdnFusedStage, role: Role) -> Result<()> {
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
    pub(in super::super) fn handle(&self, role: Role) -> Result<ffi::BufferHandle> {
        Ok(self.bindings.get(role)?.0)
    }

    /// Admit the program inputs and scan them first: the projected QKV `[10240]` and Z `[6144]` (device-resident,
    /// not yet finite-checked by their producer).
    pub fn scan_inputs(&mut self, qkv: &'lease DeviceBuffer<'lease>, z: &'lease DeviceBuffer<'lease>) -> Result<()> {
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
                        ffi::KernelArg::U32(u32::try_from(STATE_WORDS).map_err(|_| Error::InvalidQwenShape)?),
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
            let [hist, qkv, w, h_handle] = self.bind_conv(next_history, conv_weights, h)?;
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
    /// The retained QKV handle and the bindings of the convolution (history, weights, H), in call order.
    fn bind_conv(
        &mut self,
        next_history: &'lease DeviceBuffer<'lease>,
        conv_weights: &'lease DeviceBuffer<'lease>,
        h: &'lease DeviceBuffer<'lease>,
    ) -> Result<[ffi::BufferHandle; 4]> {
        let qkv = self.handle(Role::Qkv)?;
        let hist = self.bind(Role::NextHistory, next_history, GdnFusedStage::NextHistory.bytes())?;
        let w = self.bind(Role::ConvW, conv_weights, 4 * C * F32)?;
        let h_handle = self.bind(Role::H, h, GdnFusedStage::H.bytes())?;
        Ok([hist, qkv, w, h_handle])
    }
    /// `fused_gdn_ab`: gate = softplus(alpha . x + dt) * ssm_a, beta = sigmoid(beta . x). `w_alpha` / `w_beta` are
    /// the exact BF16 `[48][2560]` matrices, `mixed` the exact f32 `[2560]` activation.
    pub fn ab(&mut self, buffers: GdnAbBuffers<'lease>) -> Result<()> {
        let GdnAbBuffers { mixed, w_alpha, w_beta, dt, ssm_a, gate, beta } = buffers;
        let result = (|| {
            self.ready(Step::Ab)?;
            let pointers = self.bind_ab([mixed, w_alpha, w_beta, dt, ssm_a, gate, beta])?;
            let grid = ([(2 * HV).div_ceil(8) as u32, 1, 1], [256, 1, 1]);
            self.push(FusedKernel::Ab, grid, &pointers.map(ffi::KernelArg::Pointer))?;
            self.checks = GdnFusedStage::RawBeta.slot() + 1;
            self.scan(GdnFusedStage::Gate, Role::Gate)?;
            self.scan(GdnFusedStage::Beta, Role::Beta)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Binds the seven operands of `fused_gdn_ab` and the two private words that receive only integer
    /// classifications of the original raw accumulators; returns the eight pointers in argument order.
    fn bind_ab(
        &mut self,
        [mixed, w_alpha, w_beta, dt, ssm_a, gate, beta]: [&'lease DeviceBuffer<'lease>; 7],
    ) -> Result<[ffi::BufferHandle; 8]> {
        let x = self.bind(Role::Mixed, mixed, N_EMBD * F32)?;
        let wa = self.bind(Role::WAlpha, w_alpha, HV * N_EMBD * F16)?;
        let wb = self.bind(Role::WBeta, w_beta, HV * N_EMBD * F16)?;
        let [dt_h, a_h, gate_h, beta_h] = self.bind_ab_gates([dt, ssm_a, gate, beta])?;
        if self.checks != GdnFusedStage::RawAlpha.slot() {
            return Err(Error::InvalidQwenShape);
        }
        // Two adjacent private words receive only integer classifications of the original raw accumulators.
        let raw_status =
            self.batch.status_handle()?.checked_subspan(STATUS_BYTES, GdnFusedStage::RawAlpha.slot() * F32, 2 * F32)?;
        Ok([x, wa, wb, dt_h, a_h, gate_h, beta_h, raw_status])
    }
    /// Binds the `dt`, `ssm_a`, gate and beta operands of `fused_gdn_ab`, in argument order.
    fn bind_ab_gates(
        &mut self,
        [dt, ssm_a, gate, beta]: [&'lease DeviceBuffer<'lease>; 4],
    ) -> Result<[ffi::BufferHandle; 4]> {
        Ok([
            self.bind(Role::Dt, dt, HV * F32)?,
            self.bind(Role::A, ssm_a, HV * F32)?,
            self.bind(Role::Gate, gate, GdnFusedStage::Gate.bytes())?,
            self.bind(Role::Beta, beta, GdnFusedStage::Beta.bytes())?,
        ])
    }
}
