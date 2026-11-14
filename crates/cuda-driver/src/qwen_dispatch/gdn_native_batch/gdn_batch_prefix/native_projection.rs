//! Shared base of the batched GDN prefill program: step order, role-bound buffer admission, ordered finite scans,
//! the mixed-activation image packing, and the native quantized projection (dequantize to FP16, then GEMM).

use super::{
    Command, DeviceBuffer, Error, F16, F32, GdnBatchPrefix, GdnBatchStage, GdnNativeFormat, GemmShape, Kernel, N,
    Result, Role, STATUS_BYTES, Step, ffi, linear,
};

/// The shape of one native projection: the GGUF `format`, the matrix `rows` x `depth` and the byte size of the f32
/// output.
#[derive(Clone, Copy)]
pub(in super::super) struct NativeProjection {
    pub(in super::super) format: GdnNativeFormat,
    pub(in super::super) rows: usize,
    pub(in super::super) depth: usize,
    pub(in super::super) output_bytes: usize,
}

/// The operands of one native projection: the weights, the FP16 scratch, the activation role and the output.
pub(in super::super) struct ProjectionOperands<'lease> {
    pub(in super::super) weights: (Role, &'lease DeviceBuffer<'lease>),
    pub(in super::super) scratch: &'lease DeviceBuffer<'lease>,
    pub(in super::super) activation: Role,
    pub(in super::super) output: (Role, &'lease DeviceBuffer<'lease>),
}

/// `actual` bytes are the exact size `bytes`, or at least `bytes` when `at_least`; a zero size is never admitted.
fn size_admitted(actual: usize, bytes: usize, at_least: bool) -> bool {
    bytes != 0 && if at_least { actual >= bytes } else { actual == bytes }
}

impl<'lease, 'ctx> GdnBatchPrefix<'lease, 'ctx> {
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
    pub(in super::super) fn function(&self, kernel: Kernel) -> Result<ffi::FunctionHandle> {
        Ok(self.batch.functions.as_ref().ok_or(Error::ContextPoisoned)?.get(kernel))
    }
    /// Admit one caller buffer under `role`. `bytes` is the exact size unless
    /// `at_least`, in which case the whole allocation is bound.
    pub(in super::super) fn bind(
        &mut self,
        role: Role,
        buffer: &'lease DeviceBuffer<'lease>,
        bytes: usize,
        at_least: bool,
    ) -> Result<ffi::BufferHandle> {
        let handle = self.admit_buffer(buffer, bytes, at_least)?;
        self.bindings.bind(role, handle, buffer.bytes)?;
        if !self.held.iter().any(|held| std::ptr::eq(*held, buffer)) {
            self.held.push(buffer);
        }
        Ok(handle)
    }
    /// The caller buffer belongs to the context, has the admitted size, a valid extent and no alias of the status word.
    fn admit_buffer(&self, buffer: &DeviceBuffer<'_>, bytes: usize, at_least: bool) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(self.batch.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if !size_admitted(buffer.bytes, bytes, at_least) {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(buffer.bytes, 4)?;
        let status = self.batch.status_handle()?;
        if handle.overlaps(buffer.bytes, status, STATUS_BYTES) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(handle)
    }
    pub(in super::super) fn push_kernel(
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
    pub(in super::super) fn scan(&mut self, stage: GdnBatchStage, role: Role) -> Result<()> {
        if self.checks != stage.slot() {
            return Err(Error::InvalidQwenShape);
        }
        let (handle, bytes) = self.bindings.get(role)?;
        let elements = stage.elements(self.tokens);
        if bytes != stage.bytes(self.tokens) {
            return Err(Error::InvalidQwenShape);
        }
        let status = self.batch.status_handle()?.checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)?;
        let kernel = if stage.is_half() { Kernel::FiniteF16 } else { Kernel::FiniteF32 };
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
    pub(in super::super) fn witness_word(&mut self, stage: GdnBatchStage) -> Result<ffi::BufferHandle> {
        if self.checks != stage.slot() || stage != GdnBatchStage::StateSteps {
            return Err(Error::InvalidQwenShape);
        }
        let word = self.batch.status_handle()?.checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)?;
        self.checks = stage.slot() + 1;
        Ok(word)
    }
    pub(in super::super) fn handle(&self, role: Role) -> Result<ffi::BufferHandle> {
        Ok(self.bindings.get(role)?.0)
    }
    pub(in super::super) fn buffer_ref(&self, role: Role) -> Result<&'lease DeviceBuffer<'lease>> {
        let handle = self.handle(role)?;
        self.held.iter().copied().find(|buffer| buffer.handle == Some(handle)).ok_or(Error::InvalidQwenShape)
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
            let [source, h, bf, lo] = self.mixed_arguments(mixed, mixed_h, mixed_bf, mixed_bf_lo)?;
            self.push_kernel(Kernel::MixedPack, linear(t * N)?, &[source, h, bf, lo, ffi::KernelArg::I64(t as i64)])?;
            self.scan(GdnBatchStage::MixedH, Role::MixedH)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Binds the f32 source, the FP16 and BF16 hi images and the optional BF16 lo image.
    fn mixed_arguments(
        &mut self,
        mixed: &'lease DeviceBuffer<'lease>,
        mixed_h: &'lease DeviceBuffer<'lease>,
        mixed_bf: &'lease DeviceBuffer<'lease>,
        mixed_bf_lo: Option<&'lease DeviceBuffer<'lease>>,
    ) -> Result<[ffi::KernelArg; 4]> {
        let t = self.tokens;
        let source = self.bind(Role::Mixed, mixed, t * N * F32, false)?;
        let h = self.bind(Role::MixedH, mixed_h, t * N * F16, false)?;
        let bf = self.bind(Role::MixedBf, mixed_bf, t * N * F16, false)?;
        let lo = match mixed_bf_lo {
            Some(buffer) => ffi::KernelArg::Pointer(self.bind(Role::MixedBfLo, buffer, t * N * F16, false)?),
            None => ffi::KernelArg::NullPointer,
        };
        Ok([ffi::KernelArg::Pointer(source), ffi::KernelArg::Pointer(h), ffi::KernelArg::Pointer(bf), lo])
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
    pub(in super::super) fn project_native(
        &mut self,
        projection: NativeProjection,
        operands: ProjectionOperands<'lease>,
    ) -> Result<()> {
        let NativeProjection { format, rows, depth, output_bytes } = projection;
        let ProjectionOperands { weights, scratch, activation, output } = operands;
        let matrix = format.matrix_bytes(rows, depth)?;
        let half_bytes = rows * depth * F16;
        let blocks = self.bind(weights.0, weights.1, matrix, false)?;
        let scratch_handle = self.bind(Role::Scratch, scratch, half_bytes, true)?;
        self.bind(output.0, output.1, output_bytes, false)?;
        self.push_dequant(format, (rows, depth), blocks, scratch_handle)?;
        let x = self.buffer_ref(activation)?;
        self.commands.push(Command::Gemm {
            gemm: self.gemm,
            bf16: false,
            x,
            w: scratch,
            y: output.1,
            shape: GemmShape { tokens: self.tokens, rows, depth, ldy: rows, y_offset: 0, beta: 0.0 },
        });
        Ok(())
    }
    /// The dequantized weights: one thread per 32-value group, 256 per block.
    fn push_dequant(
        &mut self,
        format: GdnNativeFormat,
        (rows, depth): (usize, usize),
        blocks: ffi::BufferHandle,
        scratch: ffi::BufferHandle,
    ) -> Result<()> {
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
                ffi::KernelArg::Pointer(scratch),
            ],
        )
    }
}
