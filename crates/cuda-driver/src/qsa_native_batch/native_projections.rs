//! The projection stage of the QSA native batch workspace: packs activations, scans inputs and weights for non-finite
//! values, dequantizes quantized weights to F16 and runs the vendor GEMMs for the five input projections and the gated
//! Out projection, then settles the status words, with its close and Drop.

use super::{
    A, DeviceBuffer, Error, KernelArguments, KernelModule, NativeBatchWorkspace, QsaGatedAttention, QsaInputWeights,
    QsaNativeBatchWorkspace, QsaNativeKind, QsaNativePacking, QsaNativeProjections, QsaNativeWeight, Result, combine,
    ffi,
};
use crate::ple_batch_ffi::LinearLaunch;
use crate::ple_batch_ffi::{GemmDims, GemmOperands, GemmScalars};

impl<'ctx> QsaNativeBatchWorkspace<'ctx> {
    // Closed role shapes, not arbitrary GEMM.
    pub(super) fn project(
        &mut self,
        shape: ProjectionShape,
        role: ProjectionWeight,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<Box<[f32]>> {
        let ProjectionShape { token_count: t, output_width: n, input_width: k } = shape;
        let ProjectionWeight { handle: weight, kind, is_gated_out: out_gate } = role;
        let blas = ws.blas()?;
        let context = self.context;
        let io = self.project_io((t, n, k))?;
        let mut args = ProjectArgs::new(&io, (t, n, k), weight, kind);
        let guard = context.enter()?;
        let operation = self.launch_project(blas, &mut args, &io, ((t, n, k), weight, kind, out_gate));
        let sync = blas.synchronize();
        let read = if sync.is_ok() { context.driver.api.copy_to(io.status, &mut args.flags) } else { Ok(()) };
        let pop = guard.finish();
        self.settle_project(ws, args, (operation, sync, read, pop))?;
        self.download(t, n)
    }
    /// The device spans of one projection (`t` rows of `k` inputs to `n` outputs), in their fallible lookup order.
    fn project_io(&self, (t, n, k): (usize, usize, usize)) -> Result<ProjectIo> {
        Ok(ProjectIo {
            x: self.handle(1, t * k * 4)?,
            packed: self.handle(3, t * k * 2)?,
            high: self.handle(4, t * 2560 * 2)?,
            low: self.handle(5, t * 2560 * 2)?,
            y: self.handle(6, t * n * 4)?,
            scratch: self.handle(0, n * k * 2)?,
            status: self.handle(7, 12)?,
            gates: self.handle(2, t * 6144 * 4)?,
        })
    }
    /// Reset, pack (or gate-pack), the finiteness scans, the optional dequantization and the vendor GEMMs.
    fn launch_project(
        &self,
        blas: &crate::ple_batch_ffi::Blas,
        args: &mut ProjectArgs,
        io: &ProjectIo,
        ((t, n, k), weight, kind, out_gate): ((usize, usize, usize), ffi::BufferHandle, Option<QsaNativeKind>, bool),
    ) -> Result<()> {
        self.reset_status(args, io)?;
        let module = self.launch_pack_and_scans(blas, args, ((t, k), kind, out_gate))?;
        let [alpha, beta0, beta1] = self.scalars.as_ref();
        let dims = GemmDims { tokens: t as i32, outputs: n as i32, depth: k as i32 };
        if let Some(kind) = kind {
            self.launch_quantized(module, blas, args, ((n, k), kind))?;
            let operands = GemmOperands { x: io.packed, w: io.scratch, y: io.y };
            return blas.gemm_f16(operands, dims, GemmScalars { alpha, beta: beta0 });
        }
        let high = GemmOperands { x: io.high, w: weight, y: io.y };
        blas.gemm_bf16(high, dims, GemmScalars { alpha, beta: beta0 })?;
        if self.packing == QsaNativePacking::HighAndLow {
            let low = GemmOperands { x: io.low, w: weight, y: io.y };
            blas.gemm_bf16(low, dims, GemmScalars { alpha, beta: beta1 })?;
        }
        Ok(())
    }
    /// Zeroes the device status words and drains the pageable legacy copy.
    fn reset_status(&self, args: &ProjectArgs, io: &ProjectIo) -> Result<()> {
        let context = self.context;
        context.driver.api.copy_from(io.status, &args.zero)?;
        // Pageable legacy H2D/reset must complete before nonblocking vendor stream.
        context.driver.api.synchronize()?;
        Ok(())
    }
    /// The (gate) pack kernel and the finiteness scans of the packed inputs; returns the pack module.
    fn launch_pack_and_scans(
        &self,
        blas: &crate::ple_batch_ffi::Blas,
        args: &mut ProjectArgs,
        ((t, k), kind, out_gate): ((usize, usize), Option<QsaNativeKind>, bool),
    ) -> Result<&KernelModule> {
        let module = self.module.as_ref().ok_or(Error::ContextPoisoned)?;
        let pack = if out_gate { &mut args.gate } else { &mut args.pack };
        module.launch(
            if out_gate { 1 } else { 0 },
            LinearLaunch::new((t * k).div_ceil(256) as u32, 256, blas.stream()),
            pack,
        )?;
        module.launch(2, LinearLaunch::new((t * k).div_ceil(256) as u32, 256, blas.stream()), &mut args.input_scan)?;
        if kind.is_none() && self.packing == QsaNativePacking::HighAndLow {
            module.launch(
                2,
                LinearLaunch::new((t * k).div_ceil(256) as u32, 256, blas.stream()),
                &mut args.low_scan,
            )?;
        }
        Ok(module)
    }
    /// Dequantizes the weight to F16 scratch and scans it for non-finite values.
    fn launch_quantized(
        &self,
        module: &KernelModule,
        blas: &crate::ple_batch_ffi::Blas,
        args: &mut ProjectArgs,
        ((n, k), kind): ((usize, usize), QsaNativeKind),
    ) -> Result<()> {
        self.dequant.as_ref().ok_or(Error::ContextPoisoned)?.launch(
            kind.entry(),
            LinearLaunch::new((n * k / 32).div_ceil(256) as u32, 256, blas.stream()),
            &mut args.dequant,
        )?;
        module.launch(2, LinearLaunch::new((n * k).div_ceil(256) as u32, 256, blas.stream()), &mut args.weight_scan)
    }
    /// Marks both owners failed on any error, keeps the operands alive when the stream or the legacy upload may still
    /// use them, and refuses unknown, unused or non-finite status words.
    fn settle_project(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        args: ProjectArgs,
        (operation, sync, read, pop): (Result<()>, Result<()>, Result<()>, Result<()>),
    ) -> Result<()> {
        if operation.is_err() || sync.is_err() || read.is_err() || pop.is_err() {
            self.failed = true;
            ws.mark_failed();
            self.context.poison();
            self.context.retain_driver();
        }
        if sync.is_err() || read.is_err() || pop.is_err() {
            std::mem::forget(args);
            return combine(combine(combine(operation, sync), read), pop)
                .map(|()| unreachable!("failed drain remains primary"));
        }
        if operation.is_err() {
            // A failed legacy upload may retain pageable staging even when the
            // independent vendor stream drained. Preserve primary and operands.
            std::mem::forget(args);
            return combine(combine(combine(operation, sync), read), pop)
                .map(|()| unreachable!("failed command remains primary"));
        }
        combine(combine(combine(operation, sync), read), pop)?;
        self.check_status_flags(&args.flags)
    }
    fn check_status_flags(&mut self, flags: &[u8]) -> Result<()> {
        if flags[8..].iter().any(|v| *v != 0) {
            self.failed = true;
            return Err(Error::InvalidDriverValue("QSA native unused finite status"));
        }
        if flags.as_chunks::<4>().0.iter().any(|v| u32::from_le_bytes(*v) > 1) {
            self.failed = true;
            return Err(Error::InvalidDriverValue("QSA native unknown finite status"));
        }
        if flags[..8].iter().any(|v| *v != 0) {
            return Err(Error::NonFiniteMmqOutput("QSA native packed input/weight"));
        }
        Ok(())
    }
    /// The five whole-batch input projections (K, V, Q, index-K, index-Q) of `mixed`.
    pub fn project_inputs(
        &mut self,
        t: usize,
        mixed: &[f32],
        inputs: QsaInputWeights<'_, '_>,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<QsaNativeProjections> {
        let QsaInputWeights { weights, kinds } = inputs;
        self.admit(t, &weights, ws)?;
        if mixed.len() != t * 2560 {
            return Err(Error::InvalidQwenShape);
        }
        let handles = self.input_handles(&weights, kinds)?;
        self.upload(1, mixed)?;
        self.project_all(t, handles, kinds, ws)
    }
    /// The five weight spans of the K, V, Q, index-K and index-Q projections, after the kind check.
    fn input_handles(
        &self,
        weights: &[&DeviceBuffer<'_>; 5],
        kinds: [QsaNativeKind; 3],
    ) -> Result<[ffi::BufferHandle; 5]> {
        if !matches!(kinds[0], QsaNativeKind::Q6K | QsaNativeKind::Iq4Xs)
            || !matches!(kinds[1], QsaNativeKind::Q5K | QsaNativeKind::Q6K)
        {
            return Err(Error::UnsupportedProjection);
        }
        let widths = [512, 512, 12288, 128, 512];
        let mut handles = [self.handle(0, 2)?; 5];
        for i in 0..5 {
            handles[i] = self.weight(weights[i], widths[i], 2560, if i < 3 { Some(kinds[i]) } else { None })?;
        }
        Ok(handles)
    }
    /// The five projections of the uploaded mixed activations.
    fn project_all(
        &mut self,
        t: usize,
        handles: [ffi::BufferHandle; 5],
        kinds: [QsaNativeKind; 3],
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<QsaNativeProjections> {
        let k =
            self.project(ProjectionShape::inputs(t, 512), ProjectionWeight::input(handles[0], Some(kinds[0])), ws)?;
        let v =
            self.project(ProjectionShape::inputs(t, 512), ProjectionWeight::input(handles[1], Some(kinds[1])), ws)?;
        let q =
            self.project(ProjectionShape::inputs(t, 12288), ProjectionWeight::input(handles[2], Some(kinds[2])), ws)?;
        let index_k = self.project(ProjectionShape::inputs(t, 128), ProjectionWeight::input(handles[3], None), ws)?;
        let index_q = self.project(ProjectionShape::inputs(t, 512), ProjectionWeight::input(handles[4], None), ws)?;
        Ok(QsaNativeProjections { k, v, q, index_k, index_q })
    }
    /// The gated Out projection of the attended rows.
    pub fn project_out(
        &mut self,
        t: usize,
        rows: QsaGatedAttention<'_>,
        out: QsaNativeWeight<'_, '_>,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<Box<[f32]>> {
        let QsaGatedAttention { attended, gates } = rows;
        let QsaNativeWeight { buffer: weight, kind } = out;
        self.admit(t, &[weight], ws)?;
        if attended.len() != t * 6144 || gates.len() != t * 6144 {
            return Err(Error::InvalidQwenShape);
        }
        if !matches!(kind, QsaNativeKind::Q4K | QsaNativeKind::Q6K) {
            return Err(Error::UnsupportedProjection);
        }
        let w = self.weight(weight, 2560, 6144, Some(kind))?;
        self.upload(1, attended)?;
        self.upload(2, gates)?;
        self.project(ProjectionShape::new(t, 2560, 6144), ProjectionWeight::out(w, kind), ws)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        let mut result = Ok(());
        for slot in &mut self.buffers {
            if let Some(b) = slot.take() {
                result = combine(result, b.release());
            }
        }
        let guard = self.context.enter();
        let modules = [self.module.take(), self.dequant.take()];
        let Ok(guard) = guard else {
            modules.into_iter().flatten().for_each(std::mem::forget);
            return combine(result, Err(Error::ContextPoisoned));
        };
        let poisoned = self.context.is_poisoned();
        for m in modules.into_iter().flatten() {
            if poisoned {
                std::mem::forget(m);
            } else {
                result = combine(result, m.close());
            }
        }
        combine(result, guard.finish())
    }
}
impl Drop for QsaNativeBatchWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// The shape of one projection: `t` rows of `k` inputs to `n` outputs.
#[derive(Clone, Copy)]
pub(super) struct ProjectionShape {
    token_count: usize,
    output_width: usize,
    input_width: usize,
}

impl ProjectionShape {
    /// A projection of `token_count` rows of `input_width` values to `output_width` values.
    fn new(token_count: usize, output_width: usize, input_width: usize) -> Self {
        Self { token_count, output_width, input_width }
    }
    /// An input projection of the 2560-wide mixed activations.
    fn inputs(token_count: usize, output_width: usize) -> Self {
        Self { token_count, output_width, input_width: 2560 }
    }
}

/// The weight of one projection, its quantization (`None`: BF16) and whether it is the gated Out projection.
#[derive(Clone, Copy)]
pub(super) struct ProjectionWeight {
    handle: ffi::BufferHandle,
    kind: Option<QsaNativeKind>,
    is_gated_out: bool,
}

impl ProjectionWeight {
    /// One of the five input projections (`kind` `None`: BF16 index weights).
    fn input(handle: ffi::BufferHandle, kind: Option<QsaNativeKind>) -> Self {
        Self { handle, kind, is_gated_out: false }
    }
    /// The gated Out projection.
    fn out(handle: ffi::BufferHandle, kind: QsaNativeKind) -> Self {
        Self { handle, kind: Some(kind), is_gated_out: true }
    }
}

/// The device spans one projection reads and writes: activations, packed halves, output, F16 scratch and the status.
struct ProjectIo {
    x: ffi::BufferHandle,
    packed: ffi::BufferHandle,
    high: ffi::BufferHandle,
    low: ffi::BufferHandle,
    y: ffi::BufferHandle,
    scratch: ffi::BufferHandle,
    status: ffi::BufferHandle,
    gates: ffi::BufferHandle,
}

/// The kernel arguments and host scratch of one projection; leaked whole when the stream state is unknown.
struct ProjectArgs {
    pack: KernelArguments,
    gate: KernelArguments,
    input_scan: KernelArguments,
    low_scan: KernelArguments,
    dequant: KernelArguments,
    weight_scan: KernelArguments,
    zero: Vec<u8>,
    flags: Vec<u8>,
}

impl ProjectArgs {
    fn new(
        io: &ProjectIo,
        (t, n, k): (usize, usize, usize),
        weight: ffi::BufferHandle,
        kind: Option<QsaNativeKind>,
    ) -> Self {
        let (input, limit) = if kind.is_some() { (io.packed, 0x7c00) } else { (io.high, 0x7f80) };
        let pack = vec![A::Address(io.x), A::Address(io.packed), A::Address(io.high), A::Address(io.low)];
        let gate = vec![A::Address(io.x), A::Address(io.gates), A::Address(io.packed), A::I64((t * 6144) as i64)];
        // Exact pinned generic group32 decoder contract; Root binds the asset.
        let dequant = vec![
            A::Address(weight),
            A::I64((k / 256 * kind.map_or(0, QsaNativeKind::block)) as i64),
            A::I64(0),
            A::I64(n as i64),
            A::I64((k / 32) as i64),
            A::Address(io.scratch),
        ];
        Self {
            pack: KernelArguments::new(with_tail(pack, A::I64((t * k) as i64))),
            gate: KernelArguments::new(gate),
            input_scan: scan_args(input, io.status, t * k, (0, limit)),
            low_scan: scan_args(io.low, io.status, t * k, (0, 0x7f80)),
            dequant: KernelArguments::new(dequant),
            weight_scan: scan_args(io.scratch, io.status, n * k, (1, 0x7c00)),
            zero: vec![0u8; 12],
            flags: vec![0u8; 12],
        }
    }
}

fn with_tail(mut args: Vec<A>, last: A) -> Vec<A> {
    args.push(last);
    args
}

/// A finiteness scan of `count` elements of `buffer`, writing the shared status.
fn scan_args(
    buffer: ffi::BufferHandle,
    status: ffi::BufferHandle,
    count: usize,
    (slot, limit): (u32, u32),
) -> KernelArguments {
    KernelArguments::new(vec![
        A::Address(buffer),
        A::Address(status),
        A::I64(count as i64),
        A::U32(slot),
        A::U32(limit),
    ])
}
