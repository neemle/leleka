//! Command list of `OriginalGdnPromptDevice::produce` (STRA-338): the kernels, GEMMs and prefill-stage launches of one
//! run, recorded in the order of the former single function. Nothing is submitted here.

use super::{
    A, Context, DeviceCommand, Error, Functions, GDN_BATCH_EPSILON, GdnBatchStage, GdnNativeFormat, GdnWidths, Handles,
    Kernel, KernelArguments, OriginalGdnPromptDevice, Result, SLOTS, STATUS_BYTES, ffi, linear,
};
use crate::gdn_prefill_tc as tc;

/// The commands of one run under construction.
struct Cmds<'f, 'ctx> {
    funcs: &'f Functions,
    context: &'ctx Context<'ctx>,
    hd: Handles,
    t: usize,
    /// The widths of the model the run is for.
    w: GdnWidths,
    /// t > 64 with fused guards: the guards of qkv, the convolution output, the normalised q/k, z, the readout, y and
    /// its FP16 image ride on the kernels that read or write those tensors (same status words).
    fused: bool,
    fast_dequant: bool,
    /// The experimental tensor-core scan of the recurrence, when the device owner admitted it.
    tensor_core: Option<tc::ScanPlan>,
    list: Vec<DeviceCommand>,
}

/// A projection matrix: its GGUF format and the `(rows, depth)` shape.
#[derive(Clone, Copy)]
struct NativeMatrix {
    format: GdnNativeFormat,
    shape: (usize, usize),
}

/// Index offset of the element-parallel dequantization kernel of a format.
fn dequant_offset(format: GdnNativeFormat) -> usize {
    match format {
        GdnNativeFormat::Q8_0 => 0,
        GdnNativeFormat::Q4K => 1,
        GdnNativeFormat::Q5K => 2,
        GdnNativeFormat::Q6K => 3,
        GdnNativeFormat::Iq4Nl => 4,
        GdnNativeFormat::Iq4Xs => 5,
    }
}

impl<'ctx> OriginalGdnPromptDevice<'ctx> {
    pub(in super::super) fn build_commands(
        &self,
        hd: &Handles,
        formats: [GdnNativeFormat; 3],
        t: usize,
    ) -> Result<Vec<DeviceCommand>> {
        let mut list = Vec::new();
        list.try_reserve_exact(64).map_err(|_| Error::HostAllocation)?;
        let funcs = self.batch.as_ref().ok_or(Error::ContextPoisoned)?.functions.as_ref();
        let funcs = funcs.ok_or(Error::ContextPoisoned)?;
        let mut c = Cmds::new(funcs, self.context, (*hd, t), list);
        c.tensor_core = self.tensor_core.plan();
        c.begin()?;
        c.projections(formats)?;
        c.gates()?;
        c.convolution_l2()?;
        c.recurrence()?;
        c.output(formats[2])?;
        Ok(c.list)
    }
}

impl<'f, 'ctx> Cmds<'f, 'ctx> {
    fn new(
        funcs: &'f Functions,
        context: &'ctx Context<'ctx>,
        run: (Handles, usize),
        list: Vec<DeviceCommand>,
    ) -> Self {
        let (hd, t) = run;
        let fused = crate::prefill_stage::fused_scans() && t > 64;
        let fast_dequant = crate::prefill_stage::fast_dequant();
        let w = GdnWidths::of(context.dims());
        Self { funcs, context, hd, t, w, fused, fast_dequant, tensor_core: None, list }
    }
    fn kernel(&mut self, kernel: Kernel, geometry: ([u32; 3], [u32; 3]), args: &[ffi::KernelArg]) -> Result<()> {
        self.list.push(DeviceCommand::Kernel {
            function: self.funcs.get(kernel),
            grid: geometry.0,
            block: geometry.1,
            args: ffi::GdnPrefillArguments::new(args)?,
        });
        Ok(())
    }
    /// A `prefill_stage` kernel (1-D grid).
    fn stage(&mut self, index: usize, grid: u32, block: u32, args: Vec<A>) {
        self.list.push(DeviceCommand::Stage { index, grid, block, args: KernelArguments::new(args) });
    }
    fn word(&self, stage: GdnBatchStage) -> Result<ffi::BufferHandle> {
        self.hd.status.checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)
    }
    /// The finite guard of `data` into the status word of `stage`.
    fn scan(&mut self, stage: GdnBatchStage, data: ffi::BufferHandle) -> Result<()> {
        let word = self.word(stage)?;
        let kernel = if stage.is_half() { Kernel::FiniteF16 } else { Kernel::FiniteF32 };
        let count = stage.elements_of(self.t, self.w);
        let args = [ffi::KernelArg::Pointer(data), ffi::KernelArg::Pointer(word), ffi::KernelArg::U32(count as u32)];
        self.kernel(kernel, linear(count)?, &args)
    }
    /// Dequantizes `weight` into the scratch and multiplies it with `input`.
    fn native(
        &mut self,
        matrix: NativeMatrix,
        input: ffi::BufferHandle,
        weight: ffi::BufferHandle,
        output: ffi::BufferHandle,
    ) -> Result<()> {
        let NativeMatrix { format, shape } = matrix;
        let (n, k) = shape;
        if self.fast_dequant {
            self.dequant_stage(format, weight, shape)?;
        } else {
            self.dequant_kernel(format, weight, shape)?;
        }
        let (x, w, y, n, k) = (input, self.hd.scratch, output, n as i32, k as i32);
        self.list.push(DeviceCommand::Gemm { bf16: false, x, w, y, n, k, ldy: n, offset: 0, beta: 0. });
        Ok(())
    }
    fn dequant_stage(
        &mut self,
        format: GdnNativeFormat,
        weight: ffi::BufferHandle,
        shape: (usize, usize),
    ) -> Result<()> {
        let (n, k) = shape;
        let total = n * k;
        let index = crate::prefill_stage::DEQUANT_FIRST + dequant_offset(format);
        let grid = u32::try_from(total.div_ceil(256)).map_err(|_| Error::InvalidQwenShape)?;
        let args = vec![
            A::Address(weight),
            A::I64((k / format.block().0 * format.block().1) as i64),
            A::I64(total as i64),
            A::I64((k / 32) as i64),
            A::Address(self.hd.scratch),
        ];
        self.stage(index, grid, 256, args);
        Ok(())
    }
    fn dequant_kernel(
        &mut self,
        format: GdnNativeFormat,
        weight: ffi::BufferHandle,
        shape: (usize, usize),
    ) -> Result<()> {
        let (n, k) = shape;
        let args = [
            ffi::KernelArg::Pointer(weight),
            ffi::KernelArg::I64((k / format.block().0 * format.block().1) as i64),
            ffi::KernelArg::I64(0),
            ffi::KernelArg::I64(n as i64),
            ffi::KernelArg::I64((k / 32) as i64),
            ffi::KernelArg::Pointer(self.hd.scratch),
        ];
        self.kernel(format.kernel(), linear(n * (k / 32))?, &args)
    }
    fn begin(&mut self) -> Result<()> {
        let status = ffi::KernelArg::Pointer(self.hd.status);
        self.kernel(Kernel::Zero, linear(SLOTS)?, &[status, ffi::KernelArg::U32(SLOTS as u32)])?;
        self.scan(GdnBatchStage::MixedH, self.hd.c.mixed)
    }
    fn projections(&mut self, formats: [GdnNativeFormat; 3]) -> Result<()> {
        let (hd, fused, m) = (self.hd, self.fused, self.w);
        self.native(NativeMatrix { format: formats[0], shape: (m.conv, m.n) }, hd.c.mixed, hd.w[0], hd.c.p.qkv)?;
        if !fused {
            self.scan(GdnBatchStage::Qkv, hd.c.p.qkv)?;
        }
        self.native(NativeMatrix { format: formats[1], shape: (m.value, m.n) }, hd.c.mixed, hd.w[1], hd.c.p.z)?;
        if !fused {
            self.scan(GdnBatchStage::Z, hd.c.p.z)?;
        }
        Ok(())
    }
    /// The alpha and beta GEMMs (high, and low when the profile has it), their gates and guards.
    fn gates(&mut self) -> Result<()> {
        let (hd, heads) = (self.hd, self.w.heads);
        for (i, offset) in [(3, 0), (4, heads)] {
            self.gemm_ab(hd.c.high, hd.w[i], offset, 0.);
            if let Some(lo) = hd.c.lower {
                self.gemm_ab(lo, hd.w[i], offset, 1.);
            }
        }
        self.scan(GdnBatchStage::Ab, hd.c.p.ab)?;
        let args = [
            ffi::KernelArg::Pointer(hd.c.p.ab),
            ffi::KernelArg::Pointer(hd.a[1]),
            ffi::KernelArg::Pointer(hd.a[2]),
            ffi::KernelArg::Pointer(hd.c.p.gate),
            ffi::KernelArg::Pointer(hd.c.p.beta),
            ffi::KernelArg::I64(self.t as i64),
        ];
        self.kernel(Kernel::Gates, linear(self.t * heads)?, &args)?;
        self.scan(GdnBatchStage::Gate, hd.c.p.gate)?;
        self.scan(GdnBatchStage::Beta, hd.c.p.beta)
    }
    fn gemm_ab(&mut self, x: ffi::BufferHandle, w: ffi::BufferHandle, offset: usize, beta: f32) {
        let (n, k, y) = (self.w.heads as i32, self.w.n as i32, self.hd.c.p.ab);
        let ldy = self.w.ab_width() as i32;
        self.list.push(DeviceCommand::Gemm { bf16: true, x, w, y, n, k, ldy, offset, beta });
    }
    fn convolution_l2(&mut self) -> Result<()> {
        self.convolution()?;
        self.l2()
    }
    fn convolution(&mut self) -> Result<()> {
        let (hd, t) = (self.hd, self.t);
        let (qkv, h, geometry) = (hd.c.p.qkv, hd.c.p.h, ([self.w.conv_blocks() as u32, 1, 1], [128, 1, 1]));
        if t <= 64 {
            let args = [
                ffi::KernelArg::Pointer(hd.hin),
                ffi::KernelArg::Pointer(hd.hout),
                ffi::KernelArg::Pointer(qkv),
                ffi::KernelArg::Pointer(hd.a[0]),
                ffi::KernelArg::Pointer(h),
                ffi::KernelArg::I64(t as i64),
            ];
            self.kernel(Kernel::Conv, geometry, &args)?;
        } else {
            self.conv_tiled()?;
            let args = [
                ffi::KernelArg::Pointer(hd.hout),
                ffi::KernelArg::Pointer(hd.hin),
                ffi::KernelArg::Pointer(qkv),
                ffi::KernelArg::I64(t as i64),
            ];
            self.kernel(Kernel::ConvHist, geometry, &args)?;
        }
        if !self.fused {
            self.scan(GdnBatchStage::ConvH, h)?;
        }
        self.scan(GdnBatchStage::NextHistory, hd.hout)
    }
    fn conv_tiled(&mut self) -> Result<()> {
        let (hd, t) = (self.hd, self.t);
        if self.fused {
            let args = vec![
                A::Address(hd.hin),
                A::Address(hd.c.p.qkv),
                A::Address(hd.a[0]),
                A::Address(hd.c.p.h),
                A::I64(t as i64),
                A::Address(self.word(GdnBatchStage::Qkv)?),
                A::Address(self.word(GdnBatchStage::ConvH)?),
            ];
            let grid = (self.w.conv_tiles() * t.div_ceil(64)) as u32;
            self.stage(crate::prefill_stage::GDN_CONV_TILED, grid, 256, args);
            return Ok(());
        }
        let args = [
            ffi::KernelArg::Pointer(hd.hin),
            ffi::KernelArg::Pointer(hd.c.p.qkv),
            ffi::KernelArg::Pointer(hd.a[0]),
            ffi::KernelArg::Pointer(hd.c.p.h),
            ffi::KernelArg::I64(t as i64),
        ];
        self.kernel(Kernel::ConvTiled, ([self.w.conv_blocks() as u32, t.div_ceil(64) as u32, 1], [128, 1, 1]), &args)
    }
    fn l2(&mut self) -> Result<()> {
        let (h, t) = (self.hd.c.p.h, self.t);
        if self.fused {
            let word = self.word(GdnBatchStage::Qk)?;
            let args = vec![A::Address(h), A::F32(GDN_BATCH_EPSILON), A::I64(t as i64), A::Address(word)];
            self.stage(crate::prefill_stage::GDN_L2, (self.w.l2_heads() * t).div_ceil(2) as u32, 256, args);
            return Ok(());
        }
        let args = [ffi::KernelArg::Pointer(h), ffi::KernelArg::F32(GDN_BATCH_EPSILON)];
        self.kernel(Kernel::L2, ([self.w.l2_heads() as u32, t as u32, 1], [128, 1, 1]), &args)?;
        self.scan(GdnBatchStage::Qk, h)
    }
    /// The state recurrence: the experimental tensor-core scan when the device admitted it and the run is long
    /// enough, else the sequential kernels.
    fn recurrence(&mut self) -> Result<()> {
        let witness = self.word(GdnBatchStage::StateSteps)?;
        if !self.recurrence_tensor_core(witness)? {
            self.recurrence_sequential(witness)?;
        }
        self.scan(GdnBatchStage::NextState, self.hd.sout)
    }
    /// The token-serial recurrence: the staged kernel when requested or usable, the original pipe kernel otherwise.
    fn recurrence_sequential(&mut self, witness: ffi::BufferHandle) -> Result<()> {
        if crate::prefill_stage::fast_rec() || crate::prefill_stage::gdn_kh_usable(self.context) {
            self.recurrence_staged(witness);
            Ok(())
        } else {
            self.recurrence_pipe(witness)
        }
    }
    /// `LELEKA_PREFILL_GDN_TC` (EXPERIMENTAL, LOSSY): the prep and scan launches of every super-block of the run, same
    /// interface as the kernels they replace (state in/out, readout `y`, the state witness). False: not taken.
    fn recurrence_tensor_core(&mut self, witness: ffi::BufferHandle) -> Result<bool> {
        let Some(plan) = self.tensor_core.filter(|p| p.takes(self.t)) else { return Ok(false) };
        let (hd, p) = (self.hd, self.hd.c.p);
        let io = tc::RecurrenceIo {
            state_in: hd.sin,
            state_out: hd.sout,
            h: p.h,
            gate: p.gate,
            beta: p.beta,
            y: p.y,
            witness,
            scratch: hd.scratch,
        };
        for l in tc::launches(&plan, &io, (self.w.scratch_bytes(), self.t))? {
            let args = KernelArguments::new(l.args);
            self.list.push(DeviceCommand::TensorCore {
                entry: l.entry,
                grid: l.grid,
                block: l.block,
                smem: l.smem,
                args,
            });
        }
        Ok(true)
    }
    fn recurrence_staged(&mut self, witness: ffi::BufferHandle) {
        let kh = !crate::prefill_stage::fast_rec();
        let index = if kh { crate::prefill_stage::GDN_REC_KH } else { crate::prefill_stage::GDN_REC };
        let (p, sin, sout) = (self.hd.c.p, self.hd.sin, self.hd.sout);
        let args = vec![
            A::Address(sin),
            A::Address(sout),
            A::Address(p.h),
            A::Address(p.gate),
            A::Address(p.beta),
            A::Address(p.y),
            A::I64(self.t as i64),
            A::Address(witness),
        ];
        let blocks = if kh { self.w.recurrence_key_blocks() } else { self.w.recurrence_blocks() };
        self.stage(index, blocks as u32, 128, args);
    }
    fn recurrence_pipe(&mut self, witness: ffi::BufferHandle) -> Result<()> {
        let (p, sin, sout) = (self.hd.c.p, self.hd.sin, self.hd.sout);
        let args = [
            ffi::KernelArg::Pointer(sin),
            ffi::KernelArg::Pointer(sout),
            ffi::KernelArg::Pointer(p.h),
            ffi::KernelArg::Pointer(p.gate),
            ffi::KernelArg::Pointer(p.beta),
            ffi::KernelArg::Pointer(p.y),
            ffi::KernelArg::I64(self.t as i64),
            ffi::KernelArg::Pointer(witness),
        ];
        self.kernel(Kernel::RecColsPipe, ([self.w.recurrence_blocks() as u32, 1, 1], [32, 4, 1]), &args)
    }
    /// The output norm and the projection of the block output.
    fn output(&mut self, format: GdnNativeFormat) -> Result<()> {
        let hd = self.hd;
        if self.fused {
            self.out_norm_fused()?;
        } else {
            self.out_norm()?;
        }
        self.native(NativeMatrix { format, shape: (self.w.n, self.w.value) }, hd.c.p.yh, hd.w[2], hd.c.bo)?;
        self.scan(GdnBatchStage::Bo, hd.c.bo)
    }
    fn out_norm_fused(&mut self) -> Result<()> {
        let (hd, t) = (self.hd, self.t);
        let index = if crate::prefill_stage::gdn_nostore() {
            crate::prefill_stage::GDN_OUT_NORM_Y16
        } else {
            crate::prefill_stage::GDN_OUT_NORM
        };
        let (p, gamma) = (hd.c.p, hd.a[3]);
        let args = vec![
            A::Address(p.z),
            A::Address(gamma),
            A::F32(GDN_BATCH_EPSILON),
            A::Address(p.y),
            A::Address(p.yh),
            A::I64(t as i64),
            A::Address(self.word(GdnBatchStage::Z)?),
            A::Address(self.word(GdnBatchStage::Readout)?),
            A::Address(self.word(GdnBatchStage::Y)?),
            A::Address(self.word(GdnBatchStage::Y16)?),
        ];
        self.stage(index, (self.w.heads * t).div_ceil(2) as u32, 256, args);
        Ok(())
    }
    fn out_norm(&mut self) -> Result<()> {
        let (hd, t) = (self.hd, self.t);
        let p = hd.c.p;
        self.scan(GdnBatchStage::Readout, p.y)?;
        let args = [
            ffi::KernelArg::Pointer(p.z),
            ffi::KernelArg::Pointer(hd.a[3]),
            ffi::KernelArg::F32(GDN_BATCH_EPSILON),
            ffi::KernelArg::Pointer(p.y),
            ffi::KernelArg::Pointer(p.yh),
        ];
        self.kernel(Kernel::OutNorm, ([t as u32, self.w.heads as u32, 1], [128, 1, 1]), &args)?;
        self.scan(GdnBatchStage::Y, p.y)?;
        self.scan(GdnBatchStage::Y16, p.yh)
    }
}
