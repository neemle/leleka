//! Moved out of the parent module by STRA-338: impl MoeBatchPrefix.

#[allow(unused_imports)]
use super::*;


impl<'lease, 'ctx> MoeBatchPrefix<'lease, 'ctx> {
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
    pub(super) fn moe_function(&self, kernel: MoeKernel) -> Result<ffi::FunctionHandle> {
        Ok(self
            .batch
            .functions
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .moe[kernel.index()])
    }
    /// Admit one caller buffer under `role`. `bytes` is the exact size unless `at_least`, in which case the whole
    /// allocation is bound.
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
        kernel: MoeKernel,
        geometry: ([u32; 3], [u32; 3]),
        args: &[ffi::KernelArg],
    ) -> Result<()> {
        let function = self.moe_function(kernel)?;
        self.push_function(function, geometry, args)
    }
    pub(super) fn push_function(
        &mut self,
        function: ffi::FunctionHandle,
        geometry: ([u32; 3], [u32; 3]),
        args: &[ffi::KernelArg],
    ) -> Result<()> {
        self.commands.push(Command::Kernel {
            function,
            stream: self.stream,
            grid: geometry.0,
            block: geometry.1,
            args: ffi::GdnPrefillArguments::new(args)?,
        });
        Ok(())
    }
    pub(super) fn status_word(&self, stage: MoeBatchStage) -> Result<ffi::BufferHandle> {
        self.batch
            .status_handle()?
            .checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)
    }
    /// Complete finite scan of the whole buffer bound to `role`, into the stage's own status word. Stages are
    /// scanned strictly in program order.
    pub(super) fn scan(&mut self, stage: MoeBatchStage, role: Role) -> Result<()> {
        if self.checks != stage.slot() {
            return Err(Error::InvalidQwenShape);
        }
        let (handle, bytes) = self.bindings.get(role)?;
        let elements = stage.elements(self.tokens);
        if bytes != stage.bytes(self.tokens) {
            return Err(Error::InvalidQwenShape);
        }
        let status = self.status_word(stage)?;
        let kernel = if stage.is_half() {
            MoeKernel::FiniteF16
        } else {
            MoeKernel::FiniteF32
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
    /// Original tail of `gr_mix_kernel`: the FP16 image, the BF16 hi image and (when given) the BF16 lo image of an
    /// f32 `mixed` `[tokens][2560]`, then the FP16 image scan.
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
                MoeKernel::MixedPack,
                linear(t * N)?,
                &[
                    ffi::KernelArg::Pointer(source),
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::Pointer(bf),
                    lo,
                    ffi::KernelArg::I64(t as i64),
                ],
            )?;
            self.scan(MoeBatchStage::MixedH, Role::MixedH)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    // ---------------------------------------------------------------- router
    /// BF16 router over the whole window: `logits[t][512] = mixed_bf . W^T` (hi pass with `beta = 0`, then the lo
    /// pass accumulated with `beta = 1` when the lo image was given), the logits scan, the verbatim `route_kernel`
    /// into `ids` / `weights` `[t][10]`, and the weights scan. `router_w` is the exact BF16 `[512][2560]` matrix.
    pub fn route(
        &mut self,
        router_w: &'lease DeviceBuffer<'lease>,
        logits: &'lease DeviceBuffer<'lease>,
        ids: &'lease DeviceBuffer<'lease>,
        weights: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Router)?;
            let t = self.tokens;
            self.bind(Role::RouterW, router_w, EXPERTS * N * F16, false)?;
            let logits_h = self.bind(Role::Logits, logits, t * EXPERTS * F32, false)?;
            let ids_h = self.bind(Role::Ids, ids, t * SELECTED * F32, false)?;
            let weights_h = self.bind(Role::Weights, weights, t * SELECTED * F32, false)?;
            let x = self.buffer_ref(Role::MixedBf)?;
            let lo = self.buffer_ref(Role::MixedBfLo).ok();
            let shape = |beta| GemmShape {
                tokens: t,
                rows: EXPERTS,
                depth: N,
                ldy: EXPERTS,
                y_offset: 0,
                beta,
            };
            self.commands.push(Command::Gemm {
                gemm: self.gemm,
                bf16: true,
                x,
                w: router_w,
                y: logits,
                shape: shape(0.0),
            });
            if let Some(lo) = lo {
                self.commands.push(Command::Gemm {
                    gemm: self.gemm,
                    bf16: true,
                    x: lo,
                    w: router_w,
                    y: logits,
                    shape: shape(1.0),
                });
            }
            self.scan(MoeBatchStage::Logits, Role::Logits)?;
            self.push_kernel(
                MoeKernel::Route,
                ([t.div_ceil(8) as u32, 1, 1], [256, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(logits_h),
                    ffi::KernelArg::Pointer(ids_h),
                    ffi::KernelArg::Pointer(weights_h),
                    ffi::KernelArg::I64(t as i64),
                ],
            )?;
            self.scan(MoeBatchStage::RouteWeights, Role::Weights)?;
            self.fetch = Some((ids_h, weights_h));
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    // ---------------------------------------------------------------- shared expert
    /// Dequantize the exact GGUF matrix to FP16 scratch (one thread per 32-value group) and enqueue
    /// `Y[t][rows] = X . W^T` through the adapter.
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
        let groups_per_row = depth / 32;
        let function = self
            .batch
            .functions
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .dequant[format_index(format)];
        self.push_function(
            function,
            linear(rows * groups_per_row)?,
            &[
                ffi::KernelArg::Pointer(blocks),
                ffi::KernelArg::I64(format.matrix_bytes(1, depth)? as i64),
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
    /// `ffn_gate_shexp`: native dequant + FP16 GEMM from `mixed_h` into `sgate[t][640]`; then its scan.
    pub fn shared_gate(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        sgate: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Gate)?;
            let bytes = self.tokens * FF * F32;
            self.project_native(
                format,
                (Role::GateW, weights),
                scratch,
                Role::MixedH,
                (Role::SGate, sgate),
                FF,
                N,
                bytes,
            )?;
            self.scan(MoeBatchStage::SGate, Role::SGate)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `ffn_up_shexp`: the same into `sup[t][640]`; then its scan.
    pub fn shared_up(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        sup: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Up)?;
            let bytes = self.tokens * FF * F32;
            self.project_native(
                format,
                (Role::UpW, weights),
                scratch,
                Role::MixedH,
                (Role::SUp, sup),
                FF,
                N,
                bytes,
            )?;
            self.scan(MoeBatchStage::SUp, Role::SUp)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `swiglu_pair`: `H[t][640] = hf_sat(silu(sgate) * sup)` as FP16; then its scan.
    pub fn swiglu(&mut self, sh_h: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            self.ready(Step::Swiglu)?;
            let t = self.tokens;
            let gate = self.handle(Role::SGate)?;
            let up = self.handle(Role::SUp)?;
            let h = self.bind(Role::ShH, sh_h, t * FF * F16, false)?;
            self.push_kernel(
                MoeKernel::SwigluPair,
                linear(t * FF)?,
                &[
                    ffi::KernelArg::Pointer(gate),
                    ffi::KernelArg::Pointer(up),
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::I64(t as i64),
                ],
            )?;
            self.scan(MoeBatchStage::ShH, Role::ShH)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `ffn_down_shexp`: native dequant + FP16 GEMM from the FP16 H into `shared[t][2560]`; then its scan.
    pub fn shared_down(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        shared: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Down)?;
            let bytes = self.tokens * N * F32;
            self.project_native(
                format,
                (Role::DownW, weights),
                scratch,
                Role::ShH,
                (Role::Shared, shared),
                N,
                FF,
                bytes,
            )?;
            self.scan(MoeBatchStage::Shared, Role::Shared)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Shared scalar gate: BF16 `sg[t] = mixed_bf . wgi` with `N = 1` (hi pass `beta = 0`, then the lo pass with
    /// `beta = 1` when given); then its scan. `scalar_w` is the exact BF16 `[2560]` vector.
    pub fn shared_scalar(
        &mut self,
        scalar_w: &'lease DeviceBuffer<'lease>,
        sg: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Scalar)?;
            let t = self.tokens;
            self.bind(Role::ScalarW, scalar_w, N * F16, false)?;
            self.bind(Role::Sg, sg, t * F32, false)?;
            let x = self.buffer_ref(Role::MixedBf)?;
            let lo = self.buffer_ref(Role::MixedBfLo).ok();
            let shape = |beta| GemmShape {
                tokens: t,
                rows: 1,
                depth: N,
                ldy: 1,
                y_offset: 0,
                beta,
            };
            self.commands.push(Command::Gemm {
                gemm: self.gemm,
                bf16: true,
                x,
                w: scalar_w,
                y: sg,
                shape: shape(0.0),
            });
            if let Some(lo) = lo {
                self.commands.push(Command::Gemm {
                    gemm: self.gemm,
                    bf16: true,
                    x: lo,
                    w: scalar_w,
                    y: sg,
                    shape: shape(1.0),
                });
            }
            self.scan(MoeBatchStage::Sg, Role::Sg)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    // ---------------------------------------------------------------- combine (optional)
    /// `moe_combine`: `bo[t][d] = sum_k fmaf(w[t][k], Dm[slot[t][k]][d]) + shared[t][d] * sigmoid(sg[t])`. `dm` is
    /// the exact `[10 * t][2560]` f32 routed-down matrix, `slot` the HOST row map `[t][10]`: it must be a permutation
    /// of `0..10 * t` (the original's expert-sorted slot assignment) and is checked here, then copied into the
    /// owner's private device map, so the combine can never read outside `dm`. `bo` is the output. Optional: a window
    /// may finish without it.
    pub fn combine(
        &mut self,
        dm: &'lease DeviceBuffer<'lease>,
        slot: &[i32],
        bo: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = if self.combine_only {
            Err(Error::InvalidQwenShape)
        } else {
            self.combine_body(dm, slot, bo)
        };
        self.latch(result)
    }
    /// The combine-only program's single step (`begin_combine`): the same `moe_combine` over the caller-lent
    /// products of a drained window. `route_weights` is the exact `[t][10]` f32 route-weight buffer, `shared` the
    /// exact `[t][2560]` f32 shared output and `sg` the exact `[t]` f32 scalar-gate logits.
    pub fn combine_from(
        &mut self,
        route_weights: &'lease DeviceBuffer<'lease>,
        shared: &'lease DeviceBuffer<'lease>,
        sg: &'lease DeviceBuffer<'lease>,
        dm: &'lease DeviceBuffer<'lease>,
        slot: &[i32],
        bo: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            if !self.combine_only {
                return Err(Error::InvalidQwenShape);
            }
            self.ready(Step::Combine)?;
            let t = self.tokens;
            self.bind(Role::Weights, route_weights, t * SELECTED * F32, false)?;
            self.bind(Role::Shared, shared, t * N * F32, false)?;
            self.bind(Role::Sg, sg, t * F32, false)?;
            self.combine_body(dm, slot, bo)
        })();
        self.latch(result)
    }
    pub(super) fn combine_body(
        &mut self,
        dm: &'lease DeviceBuffer<'lease>,
        slot: &[i32],
        bo: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        self.ready(Step::Combine)?;
        let t = self.tokens;
        check_slot_map(slot, t)?;
        let w = self.handle(Role::Weights)?;
        let shared = self.handle(Role::Shared)?;
        let sg = self.handle(Role::Sg)?;
        let dm_h = self.bind(Role::Dm, dm, t * SELECTED * N * F32, false)?;
        let bo_h = self.bind(Role::Bo, bo, t * N * F32, false)?;
        let private = self.batch.slots.as_mut().ok_or(Error::ContextPoisoned)?;
        let slot_h = private.handle.ok_or(Error::ContextPoisoned)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(slot.len() * F32)
            .map_err(|_| Error::HostAllocation)?;
        bytes.extend(slot.iter().flat_map(|v| v.to_le_bytes()));
        private.copy_from_range(0, &bytes)?;
        self.bindings.bind(Role::Slot, slot_h, SLOT_BYTES)?;
        self.push_kernel(
            MoeKernel::Combine,
            linear(t * N)?,
            &[
                ffi::KernelArg::Pointer(dm_h),
                ffi::KernelArg::Pointer(slot_h),
                ffi::KernelArg::Pointer(w),
                ffi::KernelArg::Pointer(shared),
                ffi::KernelArg::Pointer(sg),
                ffi::KernelArg::Pointer(bo_h),
                ffi::KernelArg::I64(t as i64),
            ],
        )?;
        self.scan(MoeBatchStage::Bo, Role::Bo)?;
        self.step = self.step.next();
        Ok(())
    }

    /// Drain the complete admitted prefix once. Earlier numerical refusal beats a later admission error; an
    /// admission error with a clean prefix is the returned error. No route is returned on numerical refusal.
    pub fn finish(mut self) -> Result<MoeBatchCompletion> {
        // `Combine` is optional: a window that ran through the scalar gate is complete.
        // The combine-only program is complete exactly when its single combine step ran, and fetches no route.
        let complete = if self.combine_only {
            self.step == Step::Done
        } else {
            matches!(self.step, Step::Combine | Step::Done) && self.fetch.is_some()
        };
        if !complete && self.refusal.is_none() {
            self.refusal = Some(Error::InvalidQwenShape);
        }
        let fetch = complete && !self.combine_only;
        let drained = self.drain(fetch)?;
        if drained.refusal.is_none()
            && let Some(error) = drained.deferred
        {
            return Err(error);
        }
        Ok(MoeBatchCompletion {
            refusal: drained.refusal,
            route: if drained.refusal.is_none() {
                drained.route
            } else {
                None
            },
        })
    }

    pub(super) fn drain(mut self, fetch: bool) -> Result<Drained> {
        let status = self.batch.status_handle()?;
        let mut statuses = staging(STATUS_BYTES)?;
        let write_fetch = fetch && self.refusal.is_none();
        let route_bytes = self.tokens * SELECTED * F32;
        let mut fetched_ids = staging(if write_fetch { route_bytes } else { 0 })?;
        let mut fetched_weights = staging(if write_fetch { route_bytes } else { 0 })?;
        if self.commands.len() > 1 {
            let context = self.batch.context;
            let guard = context.enter().inspect_err(|_| {
                self.batch.failed = true;
                context.poisoned.set(true);
            })?;
            // The caller's inputs arrived by synchronous pageable H2D, which may return after host staging only. The
            // program runs on the adapter's dedicated NON-BLOCKING stream, which the legacy default stream does not
            // order against: one real context synchronization separates them.
            let mut operation = context.driver.api.synchronize();
            if operation.is_ok() {
                for command in &mut self.commands {
                    operation = command.launch(context);
                    if operation.is_err() {
                        break;
                    }
                }
            }
            // Every program kernel and GEMM is on the non-blocking stream: the D2H below is only ordered after them
            // by this completion fence.
            let sync = context.driver.api.synchronize();
            if operation.is_ok() && sync.is_ok() {
                operation = context.driver.api.copy_to(status, &mut statuses);
            }
            if operation.is_ok() && sync.is_ok() && write_fetch {
                let (ids, weights) = self.fetch.ok_or(Error::InvalidQwenShape)?;
                operation = context.driver.api.copy_to(ids, &mut fetched_ids);
                if operation.is_ok() {
                    operation = context.driver.api.copy_to(weights, &mut fetched_weights);
                }
            }
            let pop = guard.finish();
            if operation.is_err() || sync.is_err() || pop.is_err() {
                self.batch.failed = true;
                context.poisoned.set(true);
            }
            if sync.is_err() || pop.is_err() {
                // Completion is uncertain: retain every actual argument/staging owner and every borrowed buffer.
                std::mem::forget((
                    self.commands,
                    self.held,
                    statuses,
                    fetched_ids,
                    fetched_weights,
                ));
                return combine(combine(operation, sync), pop)
                    .map(|()| unreachable!("uncertain MoE batch drain"));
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
        let route = if write_fetch && refusal.is_none() {
            let ids = words::<i32>(&fetched_ids, i32::from_le_bytes)?;
            let weights = words::<f32>(&fetched_weights, f32::from_le_bytes)?;
            // The scans cover the weights; the ids are integers and must be real experts.
            if ids.iter().any(|id| !(0..EXPERTS as i32).contains(id)) {
                self.batch.failed = true;
                self.batch.context.poisoned.set(true);
                return Err(Error::InvalidDriverValue(
                    "MoE route id outside the expert range",
                ));
            }
            Some(MoeRouteBatch { ids, weights })
        } else {
            None
        };
        Ok(Drained {
            refusal,
            deferred: self.refusal,
            route,
        })
    }
}
