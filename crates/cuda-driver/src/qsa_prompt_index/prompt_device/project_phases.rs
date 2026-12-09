//! STRA-338 size: the phases of `OriginalQsaPromptDevice::project` and `OriginalQsaDeviceSelection::complete`.

use super::{
    A, Arguments, B, Error, KernelArguments, Launch, NativeBatchWorkspace, OriginalDeviceGrRead,
    OriginalQsaPromptDevice, QsaNativeKind, Result, S, SCRATCH, arena_span, combine, common, ffi, native_entry,
};
use crate::ple_batch_ffi::Blas;
use crate::ple_batch_ffi::LinearLaunch;
use crate::ple_batch_ffi::{GemmDims, GemmOperands, GemmScalars};

/// Shape, handles and mode of one native projection.
#[derive(Clone, Copy)]
pub(super) struct Projection {
    pub(super) kind: Option<QsaNativeKind>,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) t: usize,
    pub(super) fast: bool,
    pub(super) weight: ffi::BufferHandle,
    pub(super) x: ffi::BufferHandle,
    pub(super) output: ffi::BufferHandle,
    pub(super) status: ffi::BufferHandle,
    pub(super) scratch: ffi::BufferHandle,
}

/// The kernel argument blocks of one projection; leaked on an uncertain drain.
pub(super) struct ProjectArgs {
    dequant: KernelArguments,
    input: KernelArguments,
    low: Option<KernelArguments>,
    lower: Option<ffi::BufferHandle>,
    weight_scan: KernelArguments,
    scan: Arguments,
}

impl ProjectArgs {
    pub(super) fn new(read: &OriginalDeviceGrRead<'_, '_, '_>, job: &Projection, with_low: bool) -> Result<Self> {
        let dequant = dequant_arguments(job);
        let input = input_arguments(job);
        let lower = if with_low { Some(common(read, S::MixedLow, job.k * 2)?) } else { None };
        let low = lower.map(|h| low_arguments(h, job));
        let weight_scan = KernelArguments::new(vec![
            B::Address(job.scratch),
            B::Address(job.status),
            B::I64((job.n * job.k) as i64),
            B::U32(1),
            B::U32(0x7c00),
        ]);
        let scan = scan_arguments(job)?;
        Ok(Self { dequant, input, low, lower, weight_scan, scan })
    }
}

fn input_arguments(job: &Projection) -> KernelArguments {
    KernelArguments::new(vec![
        B::Address(job.x),
        B::Address(job.status),
        B::I64((job.t * job.k) as i64),
        B::U32(0),
        B::U32(if job.kind.is_some() { 0x7c00 } else { 0x7f80 }),
    ])
}

fn low_arguments(h: ffi::BufferHandle, job: &Projection) -> KernelArguments {
    KernelArguments::new(vec![
        B::Address(h),
        B::Address(job.status),
        B::I64((job.t * job.k) as i64),
        B::U32(0),
        B::U32(0x7f80),
    ])
}

fn scan_arguments(job: &Projection) -> Result<Arguments> {
    Arguments::new(vec![A::Address(job.output), A::I64((job.t * job.n) as i64), A::Address(job.status), A::U32(2)])
}

/// Element-parallel dequantization of prefill_stage.cu (same FP16 bits) unless LELEKA_PREFILL_FAST_DEQUANT=0.
fn dequant_arguments(job: &Projection) -> KernelArguments {
    let blocks = B::I64(job.kind.map_or(0, |kind| kind.row_bytes(job.k)) as i64);
    let groups = B::I64((job.k / 32) as i64);
    if job.fast {
        KernelArguments::new(vec![
            B::Address(job.weight),
            blocks,
            B::I64((job.n * job.k) as i64),
            groups,
            B::Address(job.scratch),
        ])
    } else {
        KernelArguments::new(vec![
            B::Address(job.weight),
            blocks,
            B::I64(0),
            B::I64(job.n as i64),
            groups,
            B::Address(job.scratch),
        ])
    }
}

impl<'ctx> OriginalQsaPromptDevice<'ctx> {
    /// The scratch span dequantized weights land in (`bytes` of FP16).
    pub(super) fn scratch_span(&self, elements: usize) -> Result<ffi::BufferHandle> {
        self.own(self.scratch.as_ref().ok_or(Error::ContextPoisoned)?, SCRATCH, 4)?.checked_subspan(
            SCRATCH,
            0,
            elements * 2,
        )
    }

    /// Runs the projection under the context guard, settles the outcome and checks the status words.
    pub(super) fn run_projection(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        job: &Projection,
        mut args: ProjectArgs,
    ) -> Result<()> {
        let zero = [0u8; 64];
        let mut flags = [0u8; 64];
        let context = self.context;
        let blas = ws.blas()?;
        let guard = context.enter().map_err(|e| {
            context.poison();
            context.retain_driver();
            e
        })?;
        let op = self.project_ops(blas, job, &mut args, &zero);
        let sync = blas.synchronize();
        let copy = if sync.is_ok() { context.driver.api.copy_to(job.status, &mut flags) } else { Ok(()) };
        let all = context.driver.api.synchronize();
        let pop = guard.finish();
        self.settle_projection(ws, [op, sync, copy, all, pop], args)?;
        self.check_projection_flags(&flags)
    }

    /// Marks the device failed on any error and leaks the argument blocks when the drain is uncertain.
    fn settle_projection(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        [op, sync, copy, all, pop]: [Result<()>; 5],
        args: ProjectArgs,
    ) -> Result<()> {
        if op.is_err() || sync.is_err() || copy.is_err() || all.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver()
        }
        if sync.is_err() || all.is_err() || pop.is_err() {
            std::mem::forget(args);
        }
        let result = combine(combine(combine(combine(op, sync), copy), all), pop);
        if result.is_err() {
            ws.mark_failed();
        }
        result
    }

    fn check_projection_flags(&mut self, flags: &[u8; 64]) -> Result<()> {
        for word in flags.as_chunks::<4>().0 {
            if u32::from_le_bytes(*word) > 1 {
                self.poison_device();
                return Err(Error::InvalidDriverValue("QSA projection status"));
            }
        }
        if flags[12..].iter().any(|x| *x != 0) {
            self.poison_device();
            return Err(Error::InvalidDriverValue("QSA unused status"));
        }
        if flags[..12].iter().any(|x| *x != 0) {
            return Err(Error::NonFiniteMmqOutput("QSA native projection"));
        }
        Ok(())
    }

    fn poison_device(&mut self) {
        self.failed = true;
        self.context.poison();
        self.context.retain_driver();
    }

    /// Zeroes the status words, packs the inputs, runs the weight path and guards the output.
    fn project_ops(&self, blas: &Blas, job: &Projection, args: &mut ProjectArgs, zero: &[u8; 64]) -> Result<()> {
        self.context.driver.api.copy_from(job.status, zero)?;
        self.context.driver.api.synchronize()?;
        self.launch_pack(blas, job.t * job.k, &mut args.input)?;
        if let Some(low) = &mut args.low {
            self.launch_pack(blas, job.t * job.k, low)?;
        }
        self.project_weight(blas, job, args)?;
        self.index.as_ref().and_then(|i| i.module.as_ref()).ok_or(Error::ContextPoisoned)?.launch(
            Launch::Scan((job.t * job.n) as u32),
            blas.stream(),
            &mut args.scan,
        )
    }

    fn launch_pack(&self, blas: &Blas, count: usize, args: &mut KernelArguments) -> Result<()> {
        self.pack.as_ref().ok_or(Error::ContextPoisoned)?.launch(
            2,
            LinearLaunch::new(count.div_ceil(256) as u32, 256, blas.stream()),
            args,
        )
    }

    /// Quantized weights are dequantized to FP16 and multiplied in FP16; BF16 weights multiply directly.
    fn project_weight(&self, blas: &Blas, job: &Projection, args: &mut ProjectArgs) -> Result<()> {
        let dims = GemmDims { tokens: job.t as i32, outputs: job.n as i32, depth: job.k as i32 };
        let Some(kind) = job.kind else {
            let high = GemmOperands { x: job.x, w: job.weight, y: job.output };
            blas.gemm_bf16(high, dims, GemmScalars { alpha: &1., beta: &0. })?;
            if let Some(lower) = args.lower {
                let low = GemmOperands { x: lower, w: job.weight, y: job.output };
                blas.gemm_bf16(low, dims, GemmScalars { alpha: &1., beta: &1. })?;
            }
            return Ok(());
        };
        self.launch_dequant(blas, job, kind, &mut args.dequant)?;
        self.launch_pack(blas, job.n * job.k, &mut args.weight_scan)?;
        let quantized = GemmOperands { x: job.x, w: job.scratch, y: job.output };
        blas.gemm_f16(quantized, dims, GemmScalars { alpha: &1., beta: &0. })
    }

    fn launch_dequant(
        &self,
        blas: &Blas,
        job: &Projection,
        kind: QsaNativeKind,
        args: &mut KernelArguments,
    ) -> Result<()> {
        let module = self.dequant.as_ref().ok_or(Error::ContextPoisoned)?;
        if job.fast {
            // the order of the `leleka_prefill_dequant_*` entries: q8_0, q4_k, q5_k, q6_k, iq4_nl, iq4_xs
            let offset = match kind {
                QsaNativeKind::Q8_0 => 0,
                QsaNativeKind::Q4K => 1,
                QsaNativeKind::Q5K => 2,
                QsaNativeKind::Q6K => 3,
                QsaNativeKind::Iq4Xs => 5,
            };
            let entry = crate::prefill_stage::DEQUANT_FIRST + offset;
            return module.launch(
                entry,
                LinearLaunch::new((job.n * job.k).div_ceil(256) as u32, 256, blas.stream()),
                args,
            );
        }
        module.launch(
            native_entry(kind),
            LinearLaunch::new((job.n * job.k / 32).div_ceil(256) as u32, 256, blas.stream()),
            args,
        )
    }

    /// The gate kernel under the context guard: packs the attention rows against the strided Qf into FP16.
    pub(super) fn run_gate(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        t: usize,
        read: &OriginalDeviceGrRead<'_, '_, '_>,
    ) -> Result<ffi::BufferHandle> {
        let m = self.widths();
        let input = arena_span(read, "attn", m.attended * 4)?;
        let qf = arena_span(read, "Qf", m.q_full() * 4)?;
        let half = arena_span(read, "attn_h", m.attended * 2)?;
        let mut args =
            KernelArguments::new(vec![B::Address(input), B::Address(qf), B::Address(half), B::I64(t as i64)]);
        let context = self.context;
        let blas = ws.blas()?;
        let guard = context.enter().map_err(|e| {
            context.poison();
            context.retain_driver();
            e
        })?;
        let gate = self.gate.as_ref().ok_or(Error::ContextPoisoned)?;
        let elements = (t * m.attended).div_ceil(256) as u32;
        let op = gate.launch(0, LinearLaunch::new(elements, 256, blas.stream()), &mut args);
        let sync = blas.synchronize();
        let pop = guard.finish();
        self.settle_gate(ws, [op, sync, pop], args)?;
        Ok(half)
    }

    fn settle_gate(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        [op, sync, pop]: [Result<()>; 3],
        args: KernelArguments,
    ) -> Result<()> {
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver()
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget(args)
        }
        combine(combine(op, sync), pop).inspect_err(|_| ws.mark_failed())
    }
}
