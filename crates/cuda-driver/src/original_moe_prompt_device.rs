//! Original prefill.cpp1608..1855 on the real prompt arena: BF16 router,
//! native shared expert, ascending expert-ID grouping, grouped routed Down,
//! and the literal slot_dev weighted combine. Host grouping reads IDs only.
//! The affine layer retains the actual GR read and cannot publish a Block
//! until every routed expert and the complete final finite scan have drained.
use crate::ffi::BufferHandle;
use crate::original_prefill_arena::OriginalPromptSpan as S;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};
use crate::{
    Context, DeviceBuffer, Error, GdnNativeFormat, MappedExpertBank, MmqFormat, MmqWorkspace,
    NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead, OriginalPromptRows,
    PrefillPhase, Result, combine,
};
use leleka_model_format::qwen4exp::ResidentExpertBankSpan;
use std::ffi::CStr;

const RESERVE: usize = 128 << 20;
const SCRATCH: usize = 2560 * 640 * 2;
const STATUS: usize = 9 * 4;
const MOE_ENTRIES: &[&CStr] = &[
    c"leleka_moe_prefill_zero",
    c"leleka_moe_prefill_finite_f32",
    c"leleka_moe_prefill_finite_f16",
    c"leleka_moe_prefill_mixed_pack",
    c"leleka_moe_prefill_route",
    c"leleka_moe_prefill_swiglu_pair",
    c"leleka_moe_prefill_combine",
];
const DQ_ENTRIES: &[&CStr] = &[
    c"leleka_native_dequant_f16_q8_0",
    c"leleka_native_dequant_f16_q4_k",
    c"leleka_native_dequant_f16_q5_k",
    c"leleka_native_dequant_f16_q6_k",
    c"leleka_native_dequant_f16_iq4_nl",
    c"leleka_native_dequant_f16_iq4_xs",
];
pub struct OriginalMoePromptDevice<'ctx> {
    context: &'ctx Context<'ctx>,
    capacity: usize,
    status: Option<DeviceBuffer<'ctx>>,
    scratch: Option<DeviceBuffer<'ctx>>,
    moe: Option<KernelModule>,
    dequant: Option<KernelModule>,
    failed: bool,
}
pub struct OriginalMoePromptLayer<'program, 'arena, 'loan, 'ctx> {
    program: &'program mut OriginalMoePromptDevice<'ctx>,
    read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    order: Vec<u32>,
    counts: Vec<u32>,
    source_rows: Vec<u32>,
    slot_map: Vec<i32>,
    slot_uploaded: bool,
    completed_experts: usize,
}
enum Command {
    Kernel {
        dequant: bool,
        index: usize,
        grid: u32,
        args: KernelArguments,
    },
    Gemm {
        bf16: bool,
        input: BufferHandle,
        weight: BufferHandle,
        output: BufferHandle,
        t: i32,
        n: i32,
        k: i32,
        beta: f32,
    },
}
fn blank(n: usize) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::HostAllocation)?;
    v.resize(n, 0);
    Ok(v)
}
fn kernel(
    commands: &mut Vec<Command>,
    dequant: bool,
    index: usize,
    elements: usize,
    args: Vec<A>,
) -> Result<()> {
    commands.try_reserve(1).map_err(|_| Error::HostAllocation)?;
    commands.push(Command::Kernel {
        dequant,
        index,
        grid: u32::try_from(elements.div_ceil(256).max(1)).map_err(|_| Error::InvalidQwenShape)?,
        args: KernelArguments::new(args),
    });
    Ok(())
}
fn gemm(
    commands: &mut Vec<Command>,
    bf16: bool,
    input: BufferHandle,
    weight: BufferHandle,
    output: BufferHandle,
    t: usize,
    n: usize,
    k: usize,
    beta: f32,
) -> Result<()> {
    commands.try_reserve(1).map_err(|_| Error::HostAllocation)?;
    commands.push(Command::Gemm {
        bf16,
        input,
        weight,
        output,
        t: i32::try_from(t).map_err(|_| Error::InvalidQwenShape)?,
        n: i32::try_from(n).map_err(|_| Error::InvalidQwenShape)?,
        k: i32::try_from(k).map_err(|_| Error::InvalidQwenShape)?,
        beta,
    });
    Ok(())
}
fn phase(rows: &OriginalPromptRows<'_, '_, '_>, name: &str, width: usize) -> Result<BufferHandle> {
    let (h, n) = rows.span(PrefillPhase::Moe, name)?;
    h.checked_subspan(
        n,
        0,
        rows.rows().checked_mul(width).ok_or(Error::InvalidSize)?,
    )
}
fn common(rows: &OriginalPromptRows<'_, '_, '_>, role: S, width: usize) -> Result<BufferHandle> {
    let (h, n) = rows.common_span(role)?;
    h.checked_subspan(
        n,
        0,
        rows.rows().checked_mul(width).ok_or(Error::InvalidSize)?,
    )
}
fn dequant_index(format: GdnNativeFormat) -> usize {
    match format {
        GdnNativeFormat::Q8_0 => 0,
        GdnNativeFormat::Q4K => 1,
        GdnNativeFormat::Q5K => 2,
        GdnNativeFormat::Q6K => 3,
        GdnNativeFormat::Iq4Nl => 4,
        GdnNativeFormat::Iq4Xs => 5,
    }
}
impl<'ctx> Context<'ctx> {
    pub fn original_moe_prompt_device(
        &'ctx self,
        capacity: usize,
    ) -> Result<OriginalMoePromptDevice<'ctx>> {
        OriginalMoePromptDevice::new(self, capacity)
    }
}
impl<'ctx> OriginalMoePromptDevice<'ctx> {
    fn new(context: &'ctx Context<'ctx>, capacity: usize) -> Result<Self> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        let moe = crate::qwen_dispatch::moe_prefill_batch::prefill_asset()?;
        let dq = crate::qwen_dispatch::gdn_native_batch::dequant_asset()?;
        let wanted = SCRATCH + STATUS + RESERVE;
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if context
            .allocated_bytes()
            .checked_add(wanted)
            .is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < wanted
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            capacity,
            status: None,
            scratch: None,
            moe: None,
            dequant: None,
            failed: false,
        };
        let operation = (|| {
            owner.status = Some(context.allocate(STATUS)?);
            owner.scratch = Some(context.allocate(SCRATCH)?);
            let guard = context.enter()?;
            let load = (|| {
                owner.moe = Some(KernelModule::load(moe, MOE_ENTRIES)?);
                owner.dequant = Some(KernelModule::load(dq, DQ_ENTRIES)?);
                Ok(())
            })();
            combine(load, guard.finish())
        })();
        if let Err(primary) = operation {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, DeviceBuffer::len)
            + self.scratch.as_ref().map_or(0, DeviceBuffer::len)
    }
    fn handle(&self, buffer: &Option<DeviceBuffer<'ctx>>, amount: usize) -> Result<BufferHandle> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let b = buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if b.bytes < amount || !std::ptr::eq(b.context, self.context) {
            return Err(Error::InvalidQwenShape);
        }
        b.handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(b.bytes, 0, amount)
    }
    fn weight(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        workspace: &NativeBatchWorkspace<'_>,
        buffer: &DeviceBuffer<'_>,
        amount: usize,
    ) -> Result<BufferHandle> {
        if buffer.bytes != amount {
            return Err(Error::ShapeMismatch {
                expected: amount,
                actual: buffer.bytes,
            });
        }
        if !std::ptr::eq(buffer.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        let h = buffer.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(amount, 2)?;
        workspace.reject_alias(h, amount)?;
        for b in [&self.status, &self.scratch].into_iter().flatten() {
            if h.overlaps(amount, b.handle.ok_or(Error::ContextPoisoned)?, b.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        // Every MoE scratch role can alias another phase; actual source weights
        // are separate whole owners and must overlap none of this phase's spans.
        for name in [
            "logits", "w", "ids", "slot_dev", "src_dev", "GU", "Dm", "sgate", "sup", "sh_h",
            "shared", "sg",
        ] {
            let (a, n) = rows.span(PrefillPhase::Moe, name)?;
            if h.overlaps(amount, a, n) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for role in [S::R, S::Mixed, S::MixedHigh, S::MixedHalf, S::Block] {
            let (a, n) = rows.common_span(role)?;
            if h.overlaps(amount, a, n) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(h)
    }
    fn scan(
        &self,
        commands: &mut Vec<Command>,
        source: BufferHandle,
        elements: usize,
        half: bool,
        slot: usize,
    ) -> Result<()> {
        let status = self
            .handle(&self.status, STATUS)?
            .checked_subspan(STATUS, slot * 4, 4)?;
        kernel(
            commands,
            false,
            if half { 2 } else { 1 },
            elements,
            vec![
                A::Address(source),
                A::Address(status),
                A::U32(u32::try_from(elements).map_err(|_| Error::InvalidQwenShape)?),
            ],
        )
    }
    fn run(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        mut commands: Vec<Command>,
        labels: &[&'static str],
    ) -> Result<()> {
        workspace.validate_context(self.context)?;
        let status = self.handle(&self.status, STATUS)?;
        let zero = blank(STATUS)?;
        let mut got = blank(STATUS)?;
        let blas = workspace.blas()?;
        let guard = self.context.enter()?;
        let mut operation = self.context.driver.api.copy_from(status, &zero);
        if operation.is_ok() {
            operation = self.context.driver.api.synchronize();
        }
        for command in &mut commands {
            if operation.is_err() {
                break;
            }
            operation = match command {
                Command::Kernel {
                    dequant,
                    index,
                    grid,
                    args,
                } => {
                    let module = if *dequant { &self.dequant } else { &self.moe };
                    module.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                        *index,
                        *grid,
                        256,
                        blas.stream(),
                        args,
                    )
                }
                Command::Gemm {
                    bf16,
                    input,
                    weight,
                    output,
                    t,
                    n,
                    k,
                    beta,
                } => {
                    if *bf16 {
                        blas.gemm_bf16(*input, *weight, *output, *t, *n, *k, &1.0, beta)
                    } else {
                        blas.gemm_f16(*input, *weight, *output, *t, *n, *k, &1.0, beta)
                    }
                }
            };
        }
        let wait = blas.synchronize();
        if operation.is_ok() && wait.is_ok() {
            operation = self.context.driver.api.copy_to(status, &mut got);
        }
        let all = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || wait.is_err() || all.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poison();
            workspace.mark_failed();
        }
        if wait.is_err() || all.is_err() || pop.is_err() {
            std::mem::forget((commands, zero, got));
            self.context.retain_driver();
            return combine(combine(combine(operation, wait), all), pop);
        }
        combine(combine(combine(operation, wait), all), pop)?;
        for word in got.as_chunks::<4>().0 {
            if u32::from_le_bytes(*word) > 1 {
                self.failed = true;
                self.context.poison();
                return Err(Error::InvalidDriverValue("Original MoE status"));
            }
        }
        for (slot, label) in labels.iter().enumerate() {
            if u32::from_le_bytes(
                got[slot * 4..slot * 4 + 4]
                    .try_into()
                    .map_err(|_| Error::InvalidSize)?,
            ) != 0
            {
                return Err(Error::NonFiniteMmqOutput(label));
            }
        }
        Ok(())
    }
    /// Weights are the actual router, shared scalar gate, shared gate/up/down.
    /// Runtime authenticates their binding/role; driver admits their whole owners.
    pub fn prepare<'program, 'arena, 'loan>(
        &'program mut self,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 5],
        formats: [GdnNativeFormat; 3],
        low: bool,
    ) -> Result<OriginalMoePromptLayer<'program, 'arena, 'loan, 'ctx>> {
        if !read.context_matches(self.context) || read.rows() == 0 || read.rows() > self.capacity {
            return Err(Error::ContextMismatch);
        }
        let rows = read.lease();
        let t = rows.rows();
        workspace.validate_context(self.context)?;
        let high = common(rows, S::MixedHigh, 5120)?;
        let half = common(rows, S::MixedHalf, 5120)?;
        let low_image = if low {
            Some(common(rows, S::MixedLow, 5120)?)
        } else {
            None
        };
        let logits = phase(rows, "logits", 512 * 4)?;
        let ids = phase(rows, "ids", 10 * 4)?;
        let w = phase(rows, "w", 10 * 4)?;
        let gate = phase(rows, "sgate", 640 * 4)?;
        let up = phase(rows, "sup", 640 * 4)?;
        let h = phase(rows, "sh_h", 640 * 2)?;
        let shared = phase(rows, "shared", 2560 * 4)?;
        let sg = phase(rows, "sg", 4)?;
        let router = self.weight(rows, workspace, weights[0], 512 * 2560 * 2)?;
        let scalar = self.weight(rows, workspace, weights[1], 2560 * 2)?;
        let dims = [(640, 2560), (640, 2560), (2560, 640)];
        let mut native = Vec::new();
        native
            .try_reserve_exact(3)
            .map_err(|_| Error::HostAllocation)?;
        for (index, (n, k)) in dims.iter().copied().enumerate() {
            native.push(self.weight(
                rows,
                workspace,
                weights[index + 2],
                formats[index].matrix_bytes(n, k)?,
            )?);
        }
        let scratch = self.handle(&self.scratch, SCRATCH)?;
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(32)
            .map_err(|_| Error::HostAllocation)?;
        self.scan(&mut commands, half, t * 2560, true, 0)?;
        gemm(&mut commands, true, high, router, logits, t, 512, 2560, 0.0)?;
        if let Some(lo) = low_image {
            gemm(&mut commands, true, lo, router, logits, t, 512, 2560, 1.0)?;
        }
        self.scan(&mut commands, logits, t * 512, false, 1)?;
        // route_kernel<16>: one warp/token, eight token rows per256-thread CTA.
        commands.push(Command::Kernel {
            dequant: false,
            index: 4,
            grid: t.div_ceil(8) as u32,
            args: KernelArguments::new(vec![
                A::Address(logits),
                A::Address(ids),
                A::Address(w),
                A::I64(t as i64),
            ]),
        });
        self.scan(&mut commands, w, t * 10, false, 2)?;
        for index in 0..3 {
            let (n, k) = dims[index];
            let destination = [gate, up, shared][index];
            kernel(
                &mut commands,
                true,
                dequant_index(formats[index]),
                n * (k / 32),
                vec![
                    A::Address(native[index]),
                    A::I64(formats[index].matrix_bytes(1, k)? as i64),
                    A::I64(0),
                    A::I64(n as i64),
                    A::I64((k / 32) as i64),
                    A::Address(scratch),
                ],
            )?;
            gemm(
                &mut commands,
                false,
                if index == 2 { h } else { half },
                scratch,
                destination,
                t,
                n,
                k,
                0.0,
            )?;
            self.scan(&mut commands, destination, t * n, false, [3, 4, 6][index])?;
            if index == 1 {
                kernel(
                    &mut commands,
                    false,
                    5,
                    t * 640,
                    vec![
                        A::Address(gate),
                        A::Address(up),
                        A::Address(h),
                        A::I64(t as i64),
                    ],
                )?;
                self.scan(&mut commands, h, t * 640, true, 5)?;
            }
        }
        gemm(&mut commands, true, high, scalar, sg, t, 1, 2560, 0.0)?;
        if let Some(lo) = low_image {
            gemm(&mut commands, true, lo, scalar, sg, t, 1, 2560, 1.0)?;
        }
        self.scan(&mut commands, sg, t, false, 7)?;
        self.run(
            workspace,
            commands,
            &[
                "MixedH",
                "router",
                "route weights",
                "shared Gate",
                "shared Up",
                "shared SwiGLU",
                "shared Down",
                "shared scalar",
            ],
        )?;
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
        let mut offsets = [0usize; 513];
        for expert in 0..512 {
            offsets[expert + 1] = offsets[expert] + counts[expert] as usize;
        }
        let mut cursor = offsets;
        let mut source_rows = Vec::new();
        source_rows
            .try_reserve_exact(t * 10)
            .map_err(|_| Error::HostAllocation)?;
        source_rows.resize(t * 10, 0);
        let mut slot_map = Vec::new();
        slot_map
            .try_reserve_exact(t * 10)
            .map_err(|_| Error::HostAllocation)?;
        for (i, word) in raw.as_chunks::<4>().0.iter().enumerate() {
            let id = i32::from_le_bytes(*word) as usize;
            let p = cursor[id];
            cursor[id] += 1;
            slot_map.push(p as i32);
            source_rows[p] = (i / 10) as u32;
        }
        let mut order = Vec::new();
        let mut actual_counts = Vec::new();
        order
            .try_reserve_exact(512)
            .map_err(|_| Error::HostAllocation)?;
        actual_counts
            .try_reserve_exact(512)
            .map_err(|_| Error::HostAllocation)?;
        for (id, count) in counts.iter().copied().enumerate() {
            if count > 0 {
                order.push(id as u32);
                actual_counts.push(count);
            }
        }
        Ok(OriginalMoePromptLayer {
            program: self,
            read,
            order,
            counts: actual_counts,
            source_rows,
            slot_map,
            slot_uploaded: false,
            completed_experts: 0,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        if self.status.is_none()
            && self.scratch.is_none()
            && self.moe.is_none()
            && self.dequant.is_none()
        {
            return Ok(());
        }
        if self.context.is_poisoned() {
            if let Some(v) = self.status.take() {
                std::mem::forget(v);
            }
            if let Some(v) = self.scratch.take() {
                std::mem::forget(v);
            }
            if let Some(v) = self.moe.take() {
                std::mem::forget(v);
            }
            if let Some(v) = self.dequant.take() {
                std::mem::forget(v);
            }
            self.context.retain_driver();
            return Err(Error::ContextPoisoned);
        }
        let guard = self.context.enter()?;
        let mut result = Ok(());
        for module in [&mut self.moe, &mut self.dequant] {
            if let Some(module) = module.take() {
                result = combine(result, module.close());
            }
        }
        result = combine(result, guard.finish());
        for buffer in [&mut self.status, &mut self.scratch] {
            if let Some(buffer) = buffer.take() {
                result = combine(result, buffer.release());
            }
        }
        self.failed = true;
        result
    }
}
impl Drop for OriginalMoePromptDevice<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

impl<'program, 'arena, 'loan, 'ctx> OriginalMoePromptLayer<'program, 'arena, 'loan, 'ctx> {
    /// Ascending expert IDs are produced by the actual GPU route and grouping.
    pub fn experts(&self) -> &[u32] {
        &self.order
    }
    /// Routed rows per expert of `experts()` (host-known from the route IDs the grouping already read).
    pub fn counts(&self) -> &[u32] {
        &self.counts
    }
    pub fn metadata_bytes(&self) -> Result<usize> {
        [
            self.order.capacity(),
            self.counts.capacity(),
            self.source_rows.capacity(),
            self.slot_map.capacity(),
        ]
        .into_iter()
        .try_fold(std::mem::size_of::<Self>(), |n, c| {
            n.checked_add(c.checked_mul(4).ok_or(Error::BudgetExceeded)?)
                .ok_or(Error::BudgetExceeded)
        })
    }
    /// Same moved read is retained through both copy/compute drains and the
    /// caller's one final shared/combine finish.
    pub fn execute_original_copy_ring(
        &mut self,
        workspace: &mut MmqWorkspace<'ctx>,
        schedule: &mut crate::OriginalMmqCopySchedule<'ctx>,
        layer: usize,
        bank: std::rc::Rc<MappedExpertBank<'ctx>>,
        formats: [MmqFormat; 3],
        sources: &[[ResidentExpertBankSpan; 3]],
    ) -> Result<()> {
        if self.completed_experts != 0 || sources.len() != self.order.len() {
            return Err(Error::InvalidQwenShape);
        }
        for (source, expert) in sources.iter().zip(&self.order) {
            if !bank.eligible(source)
                || source[0].expert() != *expert
                || !matches!(source[0].role(), leleka_model_format::qwen4exp::TensorRole::Layer { layer: l, .. } if usize::from(l) == layer)
            {
                return Err(Error::InvalidQwenShape);
            }
        }
        self.upload_slot_table()?;
        let mut program = workspace.prepare_original_expert_layer_device(
            &self.read,
            &self.counts,
            &self.source_rows,
        )?;
        program.execute_original_copy_ring(&self.read, layer, schedule, bank, formats, sources)?;
        program.finish()?;
        self.completed_experts = self.order.len();
        Ok(())
    }
    pub fn execute_mmq(
        &mut self,
        workspace: &mut MmqWorkspace<'ctx>,
        layer: usize,
        bank: &MappedExpertBank<'ctx>,
        formats: [MmqFormat; 3],
        sources: &[[ResidentExpertBankSpan; 3]],
    ) -> Result<()> {
        if self.completed_experts != 0 || sources.len() != self.order.len() {
            return Err(Error::InvalidQwenShape);
        }
        for (source, expert) in sources.iter().zip(&self.order) {
            if !bank.eligible(source)
                || source[0].expert() != *expert
                || !matches!(source[0].role(), leleka_model_format::qwen4exp::TensorRole::Layer { layer: l, .. } if usize::from(l) == layer)
            {
                return Err(Error::InvalidQwenShape);
            }
        }
        let mut program = workspace.prepare_original_expert_layer_device(
            &self.read,
            &self.counts,
            &self.source_rows,
        )?;
        for group in (0..self.order.len()).step_by(16) {
            let end = (group + 16).min(self.order.len());
            for index in group..end {
                if !program.stage_expert_from_prompt_cache(
                    &self.read,
                    layer,
                    self.order[index] as usize,
                    formats,
                )? {
                    program.stage_expert_retained(formats, bank, &sources[index])?;
                }
            }
            {
                let output = program.run_group()?;
                output.copy_group_down_to_prompt(&self.read)?;
            }
            program.finish_group()?;
        }
        program.finish()?;
        self.completed_experts = self.order.len();
        Ok(())
    }
    /// The routed slot table's upload (read only by the combine kernel). The copy ring does it BEFORE its expert
    /// copies, because after the ring the chunk's expert stream has the host-to-device copy engine busy and a
    /// 327 KB upload then waits for several milliseconds behind it. Same bytes, same completion fence.
    fn upload_slot_table(&mut self) -> Result<()> {
        if self.slot_uploaded {
            return Ok(());
        }
        let rows = self.read.lease();
        let t = rows.rows();
        let (slot, extent) = rows.span(PrefillPhase::Moe, "slot_dev")?;
        let slot = slot.checked_subspan(extent, 0, t * 10 * 4)?;
        let mut staging = blank(t * 10 * 4)?;
        for (value, word) in self.slot_map.iter().zip(staging.as_chunks_mut::<4>().0) {
            *word = value.to_le_bytes();
        }
        let guard = self.program.context.enter()?;
        let copy = self.program.context.driver.api.copy_from(slot, &staging);
        let wait = self.program.context.driver.api.synchronize();
        let pop = guard.finish();
        if wait.is_err() || pop.is_err() {
            std::mem::forget(staging);
            self.program.failed = true;
            self.program.context.poison();
            return combine(combine(copy, wait), pop).map(|()| unreachable!());
        }
        combine(combine(copy, wait), pop)?;
        self.slot_uploaded = true;
        Ok(())
    }
    pub fn finish(
        mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<OriginalDeviceBlock<'arena, 'loan, 'ctx>> {
        if self.completed_experts != self.order.len() || self.order.is_empty() {
            return Err(Error::InvalidQwenShape);
        }
        self.upload_slot_table()?;
        let rows = self.read.lease();
        let t = rows.rows();
        let (slot, extent) = rows.span(PrefillPhase::Moe, "slot_dev")?;
        let slot = slot.checked_subspan(extent, 0, t * 10 * 4)?;
        let bo = common(rows, S::Block, 2560 * 4)?;
        let mut commands = Vec::new();
        kernel(
            &mut commands,
            false,
            6,
            t * 2560,
            vec![
                A::Address(phase(rows, "Dm", 10 * 2560 * 4)?),
                A::Address(slot),
                A::Address(phase(rows, "w", 10 * 4)?),
                A::Address(phase(rows, "shared", 2560 * 4)?),
                A::Address(phase(rows, "sg", 4)?),
                A::Address(bo),
                A::I64(t as i64),
            ],
        )?;
        self.program.scan(&mut commands, bo, t * 2560, false, 0)?;
        self.program.run(workspace, commands, &["MoE combine"])?;
        Ok(self.read.from_completed_block())
    }
}

impl<'program, 'arena, 'loan, 'ctx> OriginalMoePromptLayer<'program, 'arena, 'loan, 'ctx> {
    /// Same actual route/order and affine GR read; use global ascending issuer.
    /// Source/session/cancel authority is retained by the enclosing runtime scope.
    pub fn execute_original_stream_all(
        &mut self,
        workspace: &mut MmqWorkspace<'ctx>,
        forward: &mut crate::OriginalStreamAllForward<'_, '_, '_, '_, 'ctx>,
        layer: u8,
        formats: [MmqFormat; 3],
        host_allowance: usize,
    ) -> Result<()> {
        if self.completed_experts != 0 {
            return Err(Error::InvalidQwenShape);
        }
        let mut program = workspace.prepare_original_expert_layer_device(
            &self.read,
            &self.counts,
            &self.source_rows,
        )?;
        program.execute_original_stream_all(
            &self.read,
            forward,
            layer,
            &self.order,
            formats,
            host_allowance,
        )?;
        program.finish()?;
        self.completed_experts = self.order.len();
        Ok(())
    }
}
