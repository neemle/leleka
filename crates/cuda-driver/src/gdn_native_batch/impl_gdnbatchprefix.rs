//! Moved out of the parent module by STRA-338: impl GdnBatchPrefix.

#[allow(unused_imports)]
use super::*;


impl<'lease, 'ctx> GdnBatchPrefix<'lease, 'ctx> {
    pub fn tokens(&self) -> usize {
        self.tokens
    }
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
    pub(super) fn function(&self, kernel: Kernel) -> Result<ffi::FunctionHandle> {
        Ok(self
            .batch
            .functions
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .get(kernel))
    }
    /// Admit one caller buffer under `role`. `bytes` is the exact size unless
    /// `at_least`, in which case the whole allocation is bound.
    pub(super) fn bind(
        &mut self,
        role: Role,
        buffer: &'lease DeviceBuffer<'lease>,
        bytes: usize,
        at_least: bool,
    ) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(self.batch.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if bytes == 0 || (at_least && buffer.bytes < bytes) || (!at_least && buffer.bytes != bytes)
        {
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
    pub(super) fn push_kernel(
        &mut self,
        kernel: Kernel,
        geometry: ([u32; 3], [u32; 3]),
        args: &[ffi::KernelArg],
    ) -> Result<()> {
        let function = self.function(kernel)?;
        self.commands.push(Command::Kernel {
            function,
            stream: self.stream,
            grid: geometry.0,
            block: geometry.1,
            args: ffi::GdnPrefillArguments::new(args)?,
        });
        Ok(())
    }
    /// Complete finite scan of the whole buffer bound to `role`, into the
    /// stage's own status word. Stages are scanned strictly in program order.
    pub(super) fn scan(&mut self, stage: GdnBatchStage, role: Role) -> Result<()> {
        if self.checks != stage.slot() {
            return Err(Error::InvalidQwenShape);
        }
        let (handle, bytes) = self.bindings.get(role)?;
        let elements = stage.elements(self.tokens);
        if bytes != stage.bytes(self.tokens) {
            return Err(Error::InvalidQwenShape);
        }
        let status =
            self.batch
                .status_handle()?
                .checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)?;
        let kernel = if stage.is_half() {
            Kernel::FiniteF16
        } else {
            Kernel::FiniteF32
        };
        self.push_kernel(
            kernel,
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
    /// The status word of a stage whose witness a kernel writes itself.
    pub(super) fn witness_word(&mut self, stage: GdnBatchStage) -> Result<ffi::BufferHandle> {
        if self.checks != stage.slot() || stage != GdnBatchStage::StateSteps {
            return Err(Error::InvalidQwenShape);
        }
        let word =
            self.batch
                .status_handle()?
                .checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)?;
        self.checks = stage.slot() + 1;
        Ok(word)
    }
    pub(super) fn handle(&self, role: Role) -> Result<ffi::BufferHandle> {
        Ok(self.bindings.get(role)?.0)
    }
    pub(super) fn buffer_ref(&self, role: Role) -> Result<&'lease DeviceBuffer<'lease>> {
        let handle = self.handle(role)?;
        self.held
            .iter()
            .copied()
            .find(|buffer| buffer.handle == Some(handle))
            .ok_or(Error::InvalidQwenShape)
    }

    // ---------------------------------------------------------------- images
    /// Original tail of `gr_mix_kernel`: the FP16 image, the BF16 hi image and
    /// (when `mixed_bf_lo` is given) the BF16 lo image of an f32 `mixed`
    /// `[tokens][2560]`, then the FP16 image scan. For a producer that already
    /// delivers the three images use [`Self::images_supplied`].
    pub fn pack_mixed(
        &mut self,
        mixed: &'lease DeviceBuffer<'lease>,
        mixed_h: &'lease DeviceBuffer<'lease>,
        mixed_bf: &'lease DeviceBuffer<'lease>,
        mixed_bf_lo: Option<&'lease DeviceBuffer<'lease>>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Images)?;
            let t = self.tokens;
            let source = self.bind(Role::Mixed, mixed, t * N * F32, false)?;
            let h = self.bind(Role::MixedH, mixed_h, t * N * F16, false)?;
            let bf = self.bind(Role::MixedBf, mixed_bf, t * N * F16, false)?;
            let lo = match mixed_bf_lo {
                Some(buffer) => ffi::KernelArg::Pointer(self.bind(
                    Role::MixedBfLo,
                    buffer,
                    t * N * F16,
                    false,
                )?),
                None => ffi::KernelArg::NullPointer,
            };
            self.push_kernel(
                Kernel::MixedPack,
                linear(t * N)?,
                &[
                    ffi::KernelArg::Pointer(source),
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::Pointer(bf),
                    lo,
                    ffi::KernelArg::I64(t as i64),
                ],
            )?;
            self.scan(GdnBatchStage::MixedH, Role::MixedH)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// The three images were produced by the caller's own (original) gr_mix.
    pub fn images_supplied(
        &mut self,
        mixed_h: &'lease DeviceBuffer<'lease>,
        mixed_bf: &'lease DeviceBuffer<'lease>,
        mixed_bf_lo: Option<&'lease DeviceBuffer<'lease>>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Images)?;
            let t = self.tokens;
            self.bind(Role::MixedH, mixed_h, t * N * F16, false)?;
            self.bind(Role::MixedBf, mixed_bf, t * N * F16, false)?;
            if let Some(buffer) = mixed_bf_lo {
                self.bind(Role::MixedBfLo, buffer, t * N * F16, false)?;
            }
            self.scan(GdnBatchStage::MixedH, Role::MixedH)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    // ---------------------------------------------------------------- projections
    #[allow(clippy::too_many_arguments)] // The fixed operands of one native projection.
    pub(super) fn project_native(
        &mut self,
        format: GdnNativeFormat,
        weights: (Role, &'lease DeviceBuffer<'lease>),
        scratch: &'lease DeviceBuffer<'lease>,
        activation: Role,
        output: (Role, &'lease DeviceBuffer<'lease>),
        rows: usize,
        depth: usize,
        output_bytes: usize,
    ) -> Result<()> {
        let t = self.tokens;
        let matrix = format.matrix_bytes(rows, depth)?;
        let half_bytes = rows * depth * F16;
        let blocks = self.bind(weights.0, weights.1, matrix, false)?;
        let scratch_handle = self.bind(Role::Scratch, scratch, half_bytes, true)?;
        self.bind(output.0, output.1, output_bytes, false)?;
        // The dequantized weights: one thread per 32-value group, 256 per block.
        let groups_per_row = depth / 32;
        let groups = rows * groups_per_row;
        self.push_kernel(
            format.kernel(),
            linear(groups)?,
            &[
                ffi::KernelArg::Pointer(blocks),
                ffi::KernelArg::I64((depth / format.block().0 * format.block().1) as i64),
                ffi::KernelArg::I64(0),
                ffi::KernelArg::I64(rows as i64),
                ffi::KernelArg::I64(groups_per_row as i64),
                ffi::KernelArg::Pointer(scratch_handle),
            ],
        )?;
        let x = self.buffer_ref(activation)?;
        self.commands.push(Command::Gemm {
            gemm: self.gemm,
            bf16: false,
            x,
            w: scratch,
            y: output.1,
            shape: GemmShape {
                tokens: t,
                rows,
                depth,
                ldy: rows,
                y_offset: 0,
                beta: 0.0,
            },
        });
        Ok(())
    }
    /// Native `attn_qkv` projection: dequantize to FP16, `Y[T,10240] = X . W^T`
    /// with `X` = the FP16 image of `mixed`; then the QKV scan.
    pub fn project_qkv(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        qkv: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Qkv)?;
            let bytes = self.tokens * C * F32;
            self.project_native(
                format,
                (Role::QkvW, weights),
                scratch,
                Role::MixedH,
                (Role::Qkv, qkv),
                C,
                N,
                bytes,
            )?;
            self.scan(GdnBatchStage::Qkv, Role::Qkv)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Native `attn_gate` (Z) projection, `Y[T,6144]`; then the Z scan.
    pub fn project_z(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        z: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Z)?;
            let bytes = self.tokens * ZV * F32;
            self.project_native(
                format,
                (Role::ZW, weights),
                scratch,
                Role::MixedH,
                (Role::Z, z),
                ZV,
                N,
                bytes,
            )?;
            self.scan(GdnBatchStage::Z, Role::Z)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// BF16 `ssm_alpha` then `ssm_beta` into the interleaved `ab` `[T][96]`
    /// (`alpha` at column 0, raw `beta` at column 48), each as the original
    /// does: the hi image with `beta = 0`, then, when the lo image was given,
    /// the lo image accumulated with `beta = 1`. Then the Ab scan.
    pub fn project_alpha_beta(
        &mut self,
        alpha_weights: &'lease DeviceBuffer<'lease>,
        beta_weights: &'lease DeviceBuffer<'lease>,
        ab: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Ab)?;
            let t = self.tokens;
            self.bind(Role::AlphaW, alpha_weights, HV * N * F16, false)?;
            self.bind(Role::BetaW, beta_weights, HV * N * F16, false)?;
            self.bind(Role::Ab, ab, t * 2 * HV * F32, false)?;
            let x = self.buffer_ref(Role::MixedBf)?;
            let lo = self.buffer_ref(Role::MixedBfLo).ok();
            for (weights, y_offset) in [(alpha_weights, 0), (beta_weights, HV)] {
                let shape = |beta| GemmShape {
                    tokens: t,
                    rows: HV,
                    depth: N,
                    ldy: 2 * HV,
                    y_offset,
                    beta,
                };
                self.commands.push(Command::Gemm {
                    gemm: self.gemm,
                    bf16: true,
                    x,
                    w: weights,
                    y: ab,
                    shape: shape(0.0),
                });
                if let Some(lo) = lo {
                    self.commands.push(Command::Gemm {
                        gemm: self.gemm,
                        bf16: true,
                        x: lo,
                        w: weights,
                        y: ab,
                        shape: shape(1.0),
                    });
                }
            }
            self.scan(GdnBatchStage::Ab, Role::Ab)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    // ---------------------------------------------------------------- GDN kernels
    /// `gdn_gates`: `gate` and sigmoid `beta` `[T][48]` from `ab`; two scans.
    pub fn gates(
        &mut self,
        dt: &'lease DeviceBuffer<'lease>,
        ssm_a: &'lease DeviceBuffer<'lease>,
        gate: &'lease DeviceBuffer<'lease>,
        beta: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Gates)?;
            let t = self.tokens;
            let ab = self.handle(Role::Ab)?;
            let dt_h = self.bind(Role::Dt, dt, HV * F32, false)?;
            let a_h = self.bind(Role::SsmA, ssm_a, HV * F32, false)?;
            let gate_h = self.bind(Role::Gate, gate, t * HV * F32, false)?;
            let beta_h = self.bind(Role::Beta, beta, t * HV * F32, false)?;
            self.push_kernel(
                Kernel::Gates,
                linear(t * HV)?,
                &[
                    ffi::KernelArg::Pointer(ab),
                    ffi::KernelArg::Pointer(dt_h),
                    ffi::KernelArg::Pointer(a_h),
                    ffi::KernelArg::Pointer(gate_h),
                    ffi::KernelArg::Pointer(beta_h),
                    ffi::KernelArg::I64(t as i64),
                ],
            )?;
            self.scan(GdnBatchStage::Gate, Role::Gate)?;
            self.scan(GdnBatchStage::Beta, Role::Beta)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `gdn_conv`: the 4-tap causal convolution + SiLU over the chunk into `h`
    /// `[T][10240]`, and the history after the chunk into `next_history`
    /// (`history` stays untouched). Chunks of at most 64 rows use the serial
    /// walk, longer ones the tiled kernel plus the history kernel, exactly as
    /// the original launcher selects.
    pub fn conv(
        &mut self,
        history: &'lease DeviceBuffer<'lease>,
        conv_weights: &'lease DeviceBuffer<'lease>,
        next_history: &'lease DeviceBuffer<'lease>,
        h: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Conv)?;
            let t = self.tokens;
            let qkv = self.handle(Role::Qkv)?;
            let hist = self.bind(Role::History, history, HISTORY_WORDS * F32, false)?;
            let w = self.bind(Role::ConvW, conv_weights, C * 4 * F32, false)?;
            let next = self.bind(Role::NextHistory, next_history, HISTORY_WORDS * F32, false)?;
            let h_h = self.bind(Role::H, h, t * C * F32, false)?;
            let t_arg = ffi::KernelArg::I64(t as i64);
            if t <= CONV_TILE {
                self.push_kernel(
                    Kernel::Conv,
                    ([(C / 128) as u32, 1, 1], [128, 1, 1]),
                    &[
                        ffi::KernelArg::Pointer(hist),
                        ffi::KernelArg::Pointer(next),
                        ffi::KernelArg::Pointer(qkv),
                        ffi::KernelArg::Pointer(w),
                        ffi::KernelArg::Pointer(h_h),
                        t_arg,
                    ],
                )?;
            } else {
                self.push_kernel(
                    Kernel::ConvTiled,
                    (
                        [(C / 128) as u32, t.div_ceil(CONV_TILE) as u32, 1],
                        [128, 1, 1],
                    ),
                    &[
                        ffi::KernelArg::Pointer(hist),
                        ffi::KernelArg::Pointer(qkv),
                        ffi::KernelArg::Pointer(w),
                        ffi::KernelArg::Pointer(h_h),
                        t_arg,
                    ],
                )?;
                self.push_kernel(
                    Kernel::ConvHist,
                    ([(C / 128) as u32, 1, 1], [128, 1, 1]),
                    &[
                        ffi::KernelArg::Pointer(next),
                        ffi::KernelArg::Pointer(hist),
                        ffi::KernelArg::Pointer(qkv),
                        t_arg,
                    ],
                )?;
            }
            self.scan(GdnBatchStage::ConvH, Role::H)?;
            self.scan(GdnBatchStage::NextHistory, Role::NextHistory)?;
            self.fetch = Some(next);
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `gdn_l2`: in-place L2 normalization of the 32 Q/K heads of every row of
    /// `h` (the original's `rsqrtf(ss + eps)` with `eps = 1e-6`); then the scan.
    pub fn l2(&mut self) -> Result<()> {
        let result = (|| {
            self.ready(Step::L2)?;
            let h = self.handle(Role::H)?;
            self.push_kernel(
                Kernel::L2,
                ([32, self.tokens as u32, 1], [128, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::F32(GDN_BATCH_EPSILON),
                ],
            )?;
            self.scan(GdnBatchStage::Qk, Role::H)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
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

    pub(super) fn drain(mut self, fetch: bool) -> Result<Drained> {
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
