//! STRA-338 size: the phases of `OriginalMoePromptDevice::prepare`, extracted in call order.

use super::{
    A, BufferHandle, Command, DeviceBuffer, Error, GdnNativeFormat, GemmOperands, GemmSize, KernelArguments,
    NativeBatchWorkspace, OriginalDeviceGrRead, OriginalMoePromptDevice, OriginalMoePromptLayer, OriginalPromptRows,
    MoeWidths, Result, RoutePlan, S, ScanTarget, blank, combine, common, dequant_index, gemm, kernel, phase,
};

pub(super) const MOE_NAMES: [&str; 8] =
    ["MixedH", "router", "route weights", "shared Gate", "shared Up", "shared SwiGLU", "shared Down", "shared scalar"];

/// The device spans one MoE prepare reads and writes.
pub(super) struct MoeSpans {
    high: BufferHandle,
    half: BufferHandle,
    low: Option<BufferHandle>,
    logits: BufferHandle,
    pub(super) ids: BufferHandle,
    w: BufferHandle,
    /// Shared gate, up and down outputs.
    shared: [BufferHandle; 3],
    h: BufferHandle,
    sg: BufferHandle,
}

impl MoeSpans {
    pub(super) fn new(rows: &OriginalPromptRows<'_, '_, '_>, (m, low): (MoeWidths, bool)) -> Result<Self> {
        let high = common(rows, S::MixedHigh, m.n * 2)?;
        let half = common(rows, S::MixedHalf, m.n * 2)?;
        let low = if low { Some(common(rows, S::MixedLow, m.n * 2)?) } else { None };
        let (logits, ids, w) = (
            phase(rows, "logits", m.experts * 4)?,
            phase(rows, "ids", m.used * 4)?,
            phase(rows, "w", m.used * 4)?,
        );
        let shared = shared_spans(rows, m)?;
        Ok(Self { high, half, low, logits, ids, w, shared: shared.0, h: shared.1, sg: shared.2 })
    }
}

/// The shared gate, up and down outputs, the SwiGLU result and the scalar gate span.
fn shared_spans(
    rows: &OriginalPromptRows<'_, '_, '_>,
    m: MoeWidths,
) -> Result<([BufferHandle; 3], BufferHandle, BufferHandle)> {
    let gate = phase(rows, "sgate", m.shared_ff * 4)?;
    let up = phase(rows, "sup", m.shared_ff * 4)?;
    let h = phase(rows, "sh_h", m.shared_ff * 2)?;
    let down = phase(rows, "shared", m.n * 4)?;
    Ok(([gate, up, down], h, phase(rows, "sg", 4)?))
}

/// The BF16 GEMM of the mixed high half into `output` (beta 0) and, when the spans keep a low half, the low-half GEMM
/// accumulated into the same output (beta 1).
fn push_mixed_gemm(
    commands: &mut Vec<Command>,
    sp: &MoeSpans,
    weight: BufferHandle,
    (output, size): (BufferHandle, GemmSize),
) -> Result<()> {
    gemm(commands, true, GemmOperands { x: sp.high, w: weight, y: output }, size, 0.0)?;
    if let Some(lo) = sp.low {
        gemm(commands, true, GemmOperands { x: lo, w: weight, y: output }, size, 1.0)?;
    }
    Ok(())
}

/// One shared expert stage: its index (gate, up, down), the format of its weight and the scratch span the weight is
/// dequantized into.
#[derive(Clone, Copy)]
pub(super) struct SharedStage {
    index: usize,
    format: GdnNativeFormat,
    scratch: BufferHandle,
}

/// The router, scalar gate and three shared native weights.
pub(super) struct MoeWeights {
    router: BufferHandle,
    scalar: BufferHandle,
    native: Vec<BufferHandle>,
}

impl<'ctx> OriginalMoePromptDevice<'ctx> {
    /// The spans, then the weights, of one prepare.
    pub(super) fn moe_inputs(
        &self,
        rows: &OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 5],
        (formats, low): ([GdnNativeFormat; 3], bool),
    ) -> Result<(MoeSpans, MoeWeights)> {
        let sp = MoeSpans::new(rows, (self.widths, low))?;
        Ok((sp, self.moe_weights(rows, workspace, weights, formats)?))
    }

    fn moe_weights(
        &self,
        rows: &OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 5],
        formats: [GdnNativeFormat; 3],
    ) -> Result<MoeWeights> {
        let m = self.widths;
        let router = self.weight(rows, workspace, weights[0], m.experts * m.n * 2)?;
        let scalar = self.weight(rows, workspace, weights[1], m.n * 2)?;
        let mut native = Vec::new();
        native.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
        for (index, (n, k)) in m.shared_matrices().into_iter().enumerate() {
            native.push(self.weight(rows, workspace, weights[index + 2], formats[index].matrix_bytes(n, k)?)?);
        }
        Ok(MoeWeights { router, scalar, native })
    }

    /// The launches of one prepare: route, shared experts and the shared scalar gate.
    pub(super) fn moe_commands(
        &self,
        (sp, mw): (&MoeSpans, &MoeWeights),
        formats: [GdnNativeFormat; 3],
        t: usize,
    ) -> Result<Vec<Command>> {
        let scratch = self.handle(&self.scratch, self.widths.scratch_bytes())?;
        let mut commands = Vec::new();
        commands.try_reserve_exact(32).map_err(|_| Error::HostAllocation)?;
        self.push_route(&mut commands, (sp, mw), t)?;
        for index in 0..3 {
            self.push_shared(&mut commands, (sp, mw), SharedStage { index, format: formats[index], scratch }, t)?;
        }
        let scalar = GemmSize { tokens: t, outputs: 1, depth: self.widths.n };
        push_mixed_gemm(&mut commands, sp, mw.scalar, (sp.sg, scalar))?;
        self.scan(&mut commands, ScanTarget::float32(sp.sg, t), 7)?;
        Ok(commands)
    }

    fn push_route(&self, commands: &mut Vec<Command>, (sp, mw): (&MoeSpans, &MoeWeights), t: usize) -> Result<()> {
        let m = self.widths;
        self.scan(commands, ScanTarget::float16(sp.half, t * m.n), 0)?;
        let router = GemmSize { tokens: t, outputs: m.experts, depth: m.n };
        push_mixed_gemm(commands, sp, mw.router, (sp.logits, router))?;
        self.scan(commands, ScanTarget::float32(sp.logits, t * m.experts), 1)?;
        // route_kernel<16>: one warp/token, eight token rows per256-thread CTA.
        commands.push(Command::Kernel {
            dequant: false,
            index: 4,
            grid: t.div_ceil(8) as u32,
            args: KernelArguments::new(vec![
                A::Address(sp.logits),
                A::Address(sp.ids),
                A::Address(sp.w),
                A::I64(t as i64),
            ]),
        });
        self.scan(commands, ScanTarget::float32(sp.w, t * m.used), 2)
    }

    /// Shared expert stage `index` (gate, up, down): dequantize the weight, multiply, guard; SwiGLU after up.
    fn push_shared(
        &self,
        commands: &mut Vec<Command>,
        (sp, mw): (&MoeSpans, &MoeWeights),
        stage: SharedStage,
        t: usize,
    ) -> Result<()> {
        let SharedStage { index, format, scratch } = stage;
        let (n, k) = self.widths.shared_matrices()[index];
        let destination = sp.shared[index];
        let dequant = vec![
            A::Address(mw.native[index]),
            A::I64(format.matrix_bytes(1, k)? as i64),
            A::I64(0),
            A::I64(n as i64),
            A::I64((k / 32) as i64),
            A::Address(scratch),
        ];
        kernel(commands, true, dequant_index(format), n * (k / 32), dequant)?;
        let operands = GemmOperands { x: if index == 2 { sp.h } else { sp.half }, w: scratch, y: destination };
        gemm(commands, false, operands, GemmSize { tokens: t, outputs: n, depth: k }, 0.0)?;
        self.scan(commands, ScanTarget::float32(destination, t * n), [3, 4, 6][index])?;
        if index == 1 {
            let swiglu = vec![A::Address(sp.shared[0]), A::Address(sp.shared[1]), A::Address(sp.h), A::I64(t as i64)];
            let ff = self.widths.shared_ff;
            kernel(commands, false, 5, t * ff, swiglu)?;
            self.scan(commands, ScanTarget::float16(sp.h, t * ff), 5)?;
        }
        Ok(())
    }

    /// Copies the routed ids back; an uncertain drain leaks the buffer.
    pub(super) fn read_route_ids(&mut self, ids: BufferHandle, t: usize) -> Result<Vec<u8>> {
        let mut raw = blank(self.widths.route_bytes(t))?;
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_to(ids, &mut raw);
        let wait = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if wait.is_err() || pop.is_err() {
            std::mem::forget(raw);
            self.failed = true;
            self.context.poison();
            return combine(combine(copy, wait), pop).map(|()| unreachable!());
        }
        combine(combine(copy, wait), pop)?;
        Ok(raw)
    }
}

impl<'program, 'arena, 'loan, 'ctx> OriginalMoePromptLayer<'program, 'arena, 'loan, 'ctx> {
    pub(super) fn new(
        program: &'program mut OriginalMoePromptDevice<'ctx>,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        plan: RoutePlan,
    ) -> Self {
        let RoutePlan { order, counts, source_rows, slot_map } = plan;
        Self { program, read, order, counts, source_rows, slot_map, slot_uploaded: false, completed_experts: 0 }
    }
}
