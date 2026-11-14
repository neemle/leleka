//! Base and router head of the MoE batch prefix: step order, role-bound buffer admission, kernel pushes, ordered finite
//! scans, packing of the mixed activation images, and the BF16 router with its top-10 route kernel.

use super::{
    Command, DeviceBuffer, EXPERTS, Error, F16, F32, GemmShape, MoeBatchPrefix, MoeBatchStage, MoeKernel, N, Result,
    Role, SELECTED, STATUS_BYTES, Step, ffi, linear,
};

impl<'lease, 'ctx> MoeBatchPrefix<'lease, 'ctx> {
    pub fn tokens(&self) -> usize {
        self.tokens
    }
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
    pub(in super::super) fn moe_function(&self, kernel: MoeKernel) -> Result<ffi::FunctionHandle> {
        Ok(self.batch.functions.as_ref().ok_or(Error::ContextPoisoned)?.moe[kernel.index()])
    }
    /// Admit one caller buffer under `role`. `bytes` is the exact size unless `at_least`, in which case the whole
    /// allocation is bound.
    pub(in super::super) fn bind(
        &mut self,
        role: Role,
        buffer: &'lease DeviceBuffer<'lease>,
        bytes: usize,
        at_least: bool,
    ) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(self.batch.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if bytes == 0 || !bind_size_admitted(buffer.bytes, bytes, at_least) {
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
    pub(in super::super) fn push_kernel(
        &mut self,
        kernel: MoeKernel,
        geometry: ([u32; 3], [u32; 3]),
        args: &[ffi::KernelArg],
    ) -> Result<()> {
        let function = self.moe_function(kernel)?;
        self.push_function(function, geometry, args)
    }
    pub(in super::super) fn push_function(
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
    pub(in super::super) fn status_word(&self, stage: MoeBatchStage) -> Result<ffi::BufferHandle> {
        self.batch.status_handle()?.checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)
    }
    /// Complete finite scan of the whole buffer bound to `role`, into the stage's own status word. Stages are
    /// scanned strictly in program order.
    pub(in super::super) fn scan(&mut self, stage: MoeBatchStage, role: Role) -> Result<()> {
        if self.checks != stage.slot() {
            return Err(Error::InvalidQwenShape);
        }
        let (handle, bytes) = self.bindings.get(role)?;
        let elements = stage.elements(self.tokens);
        if bytes != stage.bytes(self.tokens) {
            return Err(Error::InvalidQwenShape);
        }
        let status = self.status_word(stage)?;
        let kernel = if stage.is_half() { MoeKernel::FiniteF16 } else { MoeKernel::FiniteF32 };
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
    pub(in super::super) fn handle(&self, role: Role) -> Result<ffi::BufferHandle> {
        Ok(self.bindings.get(role)?.0)
    }
    pub(in super::super) fn buffer_ref(&self, role: Role) -> Result<&'lease DeviceBuffer<'lease>> {
        let handle = self.handle(role)?;
        self.held.iter().copied().find(|buffer| buffer.handle == Some(handle)).ok_or(Error::InvalidQwenShape)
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
        let result = self.pack_mixed_inner(mixed, mixed_h, mixed_bf, mixed_bf_lo);
        self.latch(result)
    }
    fn pack_mixed_inner(
        &mut self,
        mixed: &'lease DeviceBuffer<'lease>,
        mixed_h: &'lease DeviceBuffer<'lease>,
        mixed_bf: &'lease DeviceBuffer<'lease>,
        mixed_bf_lo: Option<&'lease DeviceBuffer<'lease>>,
    ) -> Result<()> {
        self.ready(Step::Images)?;
        let t = self.tokens;
        let source = self.bind(Role::Mixed, mixed, t * N * F32, false)?;
        let h = self.bind(Role::MixedH, mixed_h, t * N * F16, false)?;
        let bf = self.bind(Role::MixedBf, mixed_bf, t * N * F16, false)?;
        let lo = self.bind_lo_image(mixed_bf_lo, t)?;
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
    }

    /// The BF16 lo image argument of the pack kernel: bound when given, a null pointer otherwise.
    fn bind_lo_image(&mut self, mixed_bf_lo: Option<&'lease DeviceBuffer<'lease>>, t: usize) -> Result<ffi::KernelArg> {
        Ok(match mixed_bf_lo {
            Some(buffer) => ffi::KernelArg::Pointer(self.bind(Role::MixedBfLo, buffer, t * N * F16, false)?),
            None => ffi::KernelArg::NullPointer,
        })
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
        let result = self.route_inner(router_w, logits, ids, weights);
        self.latch(result)
    }
    fn route_inner(
        &mut self,
        router_w: &'lease DeviceBuffer<'lease>,
        logits: &'lease DeviceBuffer<'lease>,
        ids: &'lease DeviceBuffer<'lease>,
        weights: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        self.ready(Step::Router)?;
        let t = self.tokens;
        self.bind(Role::RouterW, router_w, EXPERTS * N * F16, false)?;
        let logits_h = self.bind(Role::Logits, logits, t * EXPERTS * F32, false)?;
        let ids_h = self.bind(Role::Ids, ids, t * SELECTED * F32, false)?;
        let weights_h = self.bind(Role::Weights, weights, t * SELECTED * F32, false)?;
        self.push_router_gemms(router_w, logits)?;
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
    }
    /// The hi GEMM (`beta = 0`) and, when the lo image was bound, the lo GEMM accumulated with `beta = 1`.
    fn push_router_gemms(
        &mut self,
        router_w: &'lease DeviceBuffer<'lease>,
        logits: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let t = self.tokens;
        let x = self.buffer_ref(Role::MixedBf)?;
        let lo = self.buffer_ref(Role::MixedBfLo).ok();
        let shape = |beta| GemmShape { tokens: t, rows: EXPERTS, depth: N, ldy: EXPERTS, y_offset: 0, beta };
        self.commands.push(Command::Gemm { gemm: self.gemm, bf16: true, x, w: router_w, y: logits, shape: shape(0.0) });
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
        Ok(())
    }
}
/// `bytes` is the exact size unless `at_least`, in which case the allocation may be larger.
fn bind_size_admitted(buffer_bytes: usize, bytes: usize, at_least: bool) -> bool {
    if at_least { buffer_bytes >= bytes } else { buffer_bytes == bytes }
}
