//! STRA-338 size: the phases of `OriginalMoePromptDevice::prepare`, extracted in call order.

use super::{
    A, BufferHandle, Command, DeviceBuffer, Error, GdnNativeFormat, GemmOperands, GemmSize, KernelArguments,
    NativeBatchWorkspace, OriginalDeviceGrRead, OriginalMoePromptDevice, OriginalMoePromptLayer, OriginalPromptRows,
    Result, S, SCRATCH, ScanTarget, blank, combine, common, dequant_index, gemm, kernel, phase,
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
    pub(super) fn new(rows: &OriginalPromptRows<'_, '_, '_>, low: bool) -> Result<Self> {
        let high = common(rows, S::MixedHigh, 5120)?;
        let half = common(rows, S::MixedHalf, 5120)?;
        let low = if low { Some(common(rows, S::MixedLow, 5120)?) } else { None };
        let (logits, ids, w) =
            (phase(rows, "logits", 512 * 4)?, phase(rows, "ids", 10 * 4)?, phase(rows, "w", 10 * 4)?);
        let shared = shared_spans(rows)?;
        Ok(Self { high, half, low, logits, ids, w, shared: shared.0, h: shared.1, sg: shared.2 })
    }
}

/// The shared gate, up and down outputs, the SwiGLU result and the scalar gate span.
fn shared_spans(rows: &OriginalPromptRows<'_, '_, '_>) -> Result<([BufferHandle; 3], BufferHandle, BufferHandle)> {
    let gate = phase(rows, "sgate", 640 * 4)?;
    let up = phase(rows, "sup", 640 * 4)?;
    let h = phase(rows, "sh_h", 640 * 2)?;
    let down = phase(rows, "shared", 2560 * 4)?;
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

/// The host plan of one routed layer: experts in use, their row counts and the row/slot maps.
pub(super) struct RoutePlan {
    pub(super) order: Vec<u32>,
    pub(super) counts: Vec<u32>,
    pub(super) source_rows: Vec<u32>,
    pub(super) slot_map: Vec<i32>,
}

const DIMS: [(usize, usize); 3] = [(640, 2560), (640, 2560), (2560, 640)];

impl<'ctx> OriginalMoePromptDevice<'ctx> {
    /// The spans, then the weights, of one prepare.
    pub(super) fn moe_inputs(
        &self,
        rows: &OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 5],
        (formats, low): ([GdnNativeFormat; 3], bool),
    ) -> Result<(MoeSpans, MoeWeights)> {
        let sp = MoeSpans::new(rows, low)?;
        Ok((sp, self.moe_weights(rows, workspace, weights, formats)?))
    }

    fn moe_weights(
        &self,
        rows: &OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 5],
        formats: [GdnNativeFormat; 3],
    ) -> Result<MoeWeights> {
        let router = self.weight(rows, workspace, weights[0], 512 * 2560 * 2)?;
        let scalar = self.weight(rows, workspace, weights[1], 2560 * 2)?;
        let mut native = Vec::new();
        native.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
        for (index, (n, k)) in DIMS.iter().copied().enumerate() {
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
        let scratch = self.handle(&self.scratch, SCRATCH)?;
        let mut commands = Vec::new();
        commands.try_reserve_exact(32).map_err(|_| Error::HostAllocation)?;
        self.push_route(&mut commands, (sp, mw), t)?;
        for index in 0..3 {
            self.push_shared(&mut commands, (sp, mw), SharedStage { index, format: formats[index], scratch }, t)?;
        }
        push_mixed_gemm(&mut commands, sp, mw.scalar, (sp.sg, GemmSize { tokens: t, outputs: 1, depth: 2560 }))?;
        self.scan(&mut commands, ScanTarget::float32(sp.sg, t), 7)?;
        Ok(commands)
    }

    fn push_route(&self, commands: &mut Vec<Command>, (sp, mw): (&MoeSpans, &MoeWeights), t: usize) -> Result<()> {
        self.scan(commands, ScanTarget::float16(sp.half, t * 2560), 0)?;
        push_mixed_gemm(commands, sp, mw.router, (sp.logits, GemmSize { tokens: t, outputs: 512, depth: 2560 }))?;
        self.scan(commands, ScanTarget::float32(sp.logits, t * 512), 1)?;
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
        self.scan(commands, ScanTarget::float32(sp.w, t * 10), 2)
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
        let (n, k) = DIMS[index];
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
            kernel(commands, false, 5, t * 640, swiglu)?;
            self.scan(commands, ScanTarget::float16(sp.h, t * 640), 5)?;
        }
        Ok(())
    }

    /// Copies the routed ids back; an uncertain drain leaks the buffer.
    pub(super) fn read_route_ids(&mut self, ids: BufferHandle, t: usize) -> Result<Vec<u8>> {
        let mut raw = blank(t * 10 * 4)?;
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

/// Validates the routed ids (in range, no repeat per row) and builds the per-expert layout of the rows.
pub(super) fn route_plan(raw: &[u8], t: usize) -> Result<RoutePlan> {
    let counts = count_routes(raw)?;
    let (source_rows, slot_map) = place_routes(raw, &counts, t)?;
    let mut order = Vec::new();
    let mut actual_counts = Vec::new();
    order.try_reserve_exact(512).map_err(|_| Error::HostAllocation)?;
    actual_counts.try_reserve_exact(512).map_err(|_| Error::HostAllocation)?;
    for (id, count) in counts.iter().copied().enumerate() {
        if count > 0 {
            order.push(id as u32);
            actual_counts.push(count);
        }
    }
    Ok(RoutePlan { order, counts: actual_counts, source_rows, slot_map })
}

fn count_routes(raw: &[u8]) -> Result<[u32; 512]> {
    let mut counts = [0u32; 512];
    for row in raw.chunks_exact(40) {
        let mut seen = [0u64; 8];
        for word in row.as_chunks::<4>().0 {
            let id = i32::from_le_bytes(*word);
            if !(0..512).contains(&id) {
                return Err(Error::InvalidDriverValue("Original routed ID"));
            }
            let id = id as usize;
            let bit = 1u64 << (id % 64);
            if seen[id / 64] & bit != 0 {
                return Err(Error::InvalidDriverValue("Original duplicate routed ID"));
            }
            seen[id / 64] |= bit;
            counts[id] += 1;
        }
    }
    Ok(counts)
}

/// Row `p` of the expert-major order is the source row of the `p`-th (expert, row) pair; `slot_map` inverts it.
fn place_routes(raw: &[u8], counts: &[u32; 512], t: usize) -> Result<(Vec<u32>, Vec<i32>)> {
    let mut offsets = [0usize; 513];
    for expert in 0..512 {
        offsets[expert + 1] = offsets[expert] + counts[expert] as usize;
    }
    let mut cursor = offsets;
    let mut source_rows = Vec::new();
    source_rows.try_reserve_exact(t * 10).map_err(|_| Error::HostAllocation)?;
    source_rows.resize(t * 10, 0);
    let mut slot_map = Vec::new();
    slot_map.try_reserve_exact(t * 10).map_err(|_| Error::HostAllocation)?;
    for (i, word) in raw.as_chunks::<4>().0.iter().enumerate() {
        let id = i32::from_le_bytes(*word) as usize;
        let p = cursor[id];
        cursor[id] += 1;
        slot_map.push(p as i32);
        source_rows[p] = (i / 10) as u32;
    }
    Ok((source_rows, slot_map))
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
