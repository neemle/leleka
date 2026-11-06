//! Moved out of the parent module by STRA-338: impl QsaPromptAttention.

#[allow(unused_imports)]
use super::*;

impl<'ctx> QsaPromptAttention<'ctx> {
    pub(super) fn new(c: &'ctx Context<'ctx>) -> Result<Self> {
        Self::new_capacity(c, 64)
    }
    pub(super) fn new_capacity(c: &'ctx Context<'ctx>, capacity: usize) -> Result<Self> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let output_bytes = capacity.checked_mul(6144 * 4).ok_or(Error::BudgetExceeded)?;
        admit_budget(c, output_bytes)?;
        let ptx = include_bytes!("../qsa_prompt_attention.ptx");
        let m = crate::qsa_prompt_attention_ffi::load_in_context(
            c,
            ptx,
            &[c"leleka_qsa_prompt_guard", c"leleka_qsa_prompt_attn", c"leleka_qsa_prompt_output_guard"],
        )?;
        let mut o = Self::with_module(c, capacity, m);
        if let Err(e) = o.allocate_buffers(Some(output_bytes)) {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    pub(super) fn with_module(c: &'ctx Context<'ctx>, capacity: usize, module: Module) -> Self {
        Self {
            capacity,
            context: c,
            output: None,
            status: None,
            module: Some(module),
            variants: None,
            switches: SelectSwitches::default(),
            failed: false,
        }
    }
    /// The status word and, when the owner keeps one, the output bank; 128 MiB of device memory must stay free.
    pub(super) fn allocate_buffers(&mut self, output_bytes: Option<usize>) -> Result<()> {
        let c = self.context;
        if let Some(bytes) = output_bytes {
            self.output = Some(c.allocate(bytes)?);
        }
        self.status = Some(c.allocate(4)?);
        if c.memory_info()?.0 < 128 * 1024 * 1024 {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    pub fn prompt_device_bytes(capacity: usize) -> Result<usize> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(capacity * 6144 * 4 + 4)
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn allocated_bytes(&self) -> usize {
        self.output.as_ref().map_or(0, DeviceBuffer::len) + self.status.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(super) fn validate(&self) -> Result<()> {
        if self.is_failed() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        checked(self.context, self.output.as_ref().ok_or(Error::ContextPoisoned)?, self.capacity * 6144 * 4)?;
        checked(self.context, self.status.as_ref().ok_or(Error::ContextPoisoned)?, 4)?;
        Ok(())
    }
    pub(super) fn flags(&self) -> Result<u32> {
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?.copy_to_owned(4)?;
        Ok(u32::from_le_bytes(b.try_into().map_err(|_| Error::InvalidSize)?))
    }
    /// Launches one entry of the default module, or of the variants module, on the workspace's stream.
    pub(super) fn launch_variant(
        &self,
        variants: bool,
        w: &NativeBatchWorkspace<'ctx>,
        (index, grid, block, shared): (usize, [u32; 3], u32, u32),
        a: &mut Arguments,
    ) -> Result<()> {
        (if variants { self.variants.as_ref() } else { self.module.as_ref() }).ok_or(Error::ContextPoisoned)?.launch(
            index,
            grid,
            block,
            shared,
            w.blas()?.stream(),
            a,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_in(
        &mut self,
        variants: bool,
        w: &mut NativeBatchWorkspace<'ctx>,
        index: usize,
        grid: [u32; 3],
        block: u32,
        shared: u32,
        mut a: Arguments,
    ) -> Result<()> {
        self.validate()?;
        w.validate_context(self.context)?;
        let g = self.context.enter()?;
        let dependency = self.context.driver.api.synchronize();
        let op = dependency.and_then(|()| self.launch_variant(variants, w, (index, grid, block, shared), &mut a));
        let sync = w.blas()?.synchronize();
        let pop = g.finish();
        if sync.is_err() || pop.is_err() {
            std::mem::forget(a);
        }
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
            w.mark_failed();
        }
        combine(combine(op, sync), pop)
    }
    /// Q/IDs/steps must be genuine completed full producer buffers. Width is steps[3].
    /// Driver admission is whole shape/Context/alias and exact bounds; Root authenticates
    /// selected provenance/current origin before calling, and consumes only current rows.
    pub fn attend<'loan>(
        &'loan mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        stage: &'loan QsaPromptStage<'ctx>,
        kv: &QsaPromptKv<'ctx>,
        snapshot: &'loan QsaKvSnapshot,
        inputs: &QsaAttentionInputs<'_, '_>,
    ) -> Result<QsaPromptAttentionCompletion<'loan, 'ctx>> {
        self.attend_kernel(PromptAttnKernel::Int8V2, w, stage, kv, snapshot, inputs)
    }
    /// The Original's `qsa_prompt_attn_batch` kernel choice over these INT8 pools (v2 cp.async by default; the v1
    /// kernel on a pre-sm_80 card or with `STRATA_PROMPT_ATTN_V1`), decided by [`select`] from the actual device.
    /// A `None` selection (an unsupported card) is a refusal here: the decode-kernel fallback is a different owner.
    pub fn attend_selected<'loan>(
        &'loan mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        stage: &'loan QsaPromptStage<'ctx>,
        kv: &QsaPromptKv<'ctx>,
        snapshot: &'loan QsaKvSnapshot,
        inputs: &QsaAttentionInputs<'_, '_>,
        switches: SelectSwitches,
    ) -> Result<QsaPromptAttentionCompletion<'loan, 'ctx>> {
        let caps = self.module.as_ref().ok_or(Error::ContextPoisoned)?.caps();
        let device = DeviceCaps { cc_major: caps[0], cc_minor: caps[1], max_shared_optin: caps[2] };
        let kernel = select(PoolPresence::int8(), Shapes::QWEN, 2051, true, device, switches)
            .ok_or(Error::UnsupportedQwenOperation)?;
        self.attend_kernel(kernel, w, stage, kv, snapshot, inputs)
    }
    /// Explicit replacement of the Original's `STRATA_QSA_WARP` / `STRATA_PROMPT_ATTN_V1` environment reads; the
    /// library never reads the environment on its own. The default keeps the v2 kernel on every admitted card.
    pub fn set_switches(&mut self, switches: SelectSwitches) {
        self.switches = switches;
    }
    pub(crate) fn selected_kernel(&self) -> Result<PromptAttnKernel> {
        let caps = self.module.as_ref().ok_or(Error::ContextPoisoned)?.caps();
        let device = DeviceCaps { cc_major: caps[0], cc_minor: caps[1], max_shared_optin: caps[2] };
        select(PoolPresence::int8(), Shapes::QWEN, 2051, true, device, self.switches)
            .ok_or(Error::UnsupportedQwenOperation)
    }
    pub(super) fn ensure_variants(&mut self) -> Result<()> {
        if self.variants.is_some() {
            return Ok(());
        }
        let g = self.context.enter()?;
        let load = Module::load(include_bytes!("../qsa_prompt_attention_variants.ptx"), &VARIANT_ENTRIES);
        let pop = g.finish();
        match load {
            Ok(m) => {
                if let Err(e) = pop {
                    self.context.poisoned.set(true);
                    std::mem::forget(m);
                    return Err(e);
                }
                self.variants = Some(m);
                Ok(())
            }
            Err(e) => combine(Err(e), pop),
        }
    }
    pub(super) fn attend_kernel<'loan>(
        &'loan mut self,
        kernel: PromptAttnKernel,
        w: &mut NativeBatchWorkspace<'ctx>,
        stage: &'loan QsaPromptStage<'ctx>,
        kv: &QsaPromptKv<'ctx>,
        snapshot: &'loan QsaKvSnapshot,
        inputs: &QsaAttentionInputs<'_, '_>,
    ) -> Result<QsaPromptAttentionCompletion<'loan, 'ctx>> {
        let plan = KernelPlan::of(kernel)?;
        if plan.variants {
            self.ensure_variants()?;
        }
        let t = inputs.t;
        self.validate()?;
        w.validate_context(self.context)?;
        stage.validate(self.context)?;
        let [qh, ih, sh] = self.admit_inputs(w, inputs, |b| stage.reject_alias(b))?;
        let (pools, table, end) = stage.completed_addresses(kv, snapshot)?;
        let status = self.zero_status()?;
        let out =
            self.output.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?.qwen_address();
        let passes = AttnPasses { addrs: [qh, ih, sh, out, status], pools, table, end, t };
        self.run_passes(w, &plan, &passes, Self::run_in)?;
        Ok(QsaPromptAttentionCompletion { owner: self, _stage: stage, _snapshot: snapshot, t })
    }
    /// The 1..=capacity query rows and the Q/IDs/steps owners: exact sizes, no alias with the stage, the workspace,
    /// this attention's own buffers or each other. Returns the three device addresses.
    pub(super) fn admit_inputs(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        inputs: &QsaAttentionInputs<'_, '_>,
        reject_stage: impl Fn(&DeviceBuffer<'_>) -> Result<()>,
    ) -> Result<[u64; 3]> {
        let (q, ids, steps, t) = (inputs.q, inputs.ids, inputs.steps, inputs.t);
        if !(1..=self.capacity).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let qh = checked(self.context, q, t * 6144 * 4)?;
        let ih = checked(self.context, ids, t * 2051 * 4)?;
        let sh = checked(self.context, steps, t * 4 * 4)?;
        for b in [q, ids, steps] {
            reject_stage(b)?;
            w.reject_alias(b.handle.ok_or(Error::ContextPoisoned)?, b.bytes)?;
            for own in self.output.iter().chain(self.status.iter()) {
                if own.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                    own.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        reject_mutual_alias([q, ids, steps])?;
        Ok([qh, ih, sh])
    }
    /// The query, IDs, steps and attention spans of the arena do not overlap the stage, the workspace or this
    /// attention's own buffers.
    pub(super) fn reject_span_aliases(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        t: usize,
        spans: [crate::ffi::BufferHandle; 4],
        reject_stage: impl Fn(crate::ffi::BufferHandle, usize) -> Result<()>,
    ) -> Result<()> {
        let [hq, hi, hs, out_h] = spans;
        for (h, n) in [(hq, t * 6144 * 4), (hi, t * 2051 * 4), (hs, t * 16), (out_h, t * 6144 * 4)] {
            reject_stage(h, n)?;
            w.reject_alias(h, n)?;
            for b in self.output.iter().chain(self.status.iter()) {
                if h.overlaps(n, b.handle.ok_or(Error::ContextPoisoned)?, b.len()) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    /// Zeroes the status word and returns its address.
    pub(super) fn zero_status(&mut self) -> Result<u64> {
        self.status.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&[0; 4])?;
        checked(self.context, self.status.as_ref().ok_or(Error::ContextPoisoned)?, 4)
    }
    /// The guard scan and fence, the attention kernel and the output finiteness scan, on `run` (`run_in` or
    /// `run_resident`).
    pub(super) fn run_passes(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        plan: &KernelPlan,
        p: &AttnPasses,
        run: Runner<'ctx>,
    ) -> Result<()> {
        let [qh, ih, sh, out, status] = p.addrs;
        let (v, t) = (plan.variants, p.t);
        self.guard_pass(w, plan, p, run)?;
        let mut args = vec![Arg::U64(qh)];
        args.extend(p.pools.map(Arg::U64));
        args.extend([Arg::U64(p.table), Arg::U64(ih), Arg::U64(sh), Arg::I32(2), Arg::I32(4)]);
        args.extend([Arg::F32(1.442_695_0_f32 / 16.0), Arg::U64(out), Arg::I32(2051)]);
        run(self, v, w, plan.attn_ix, [t as u32, 2, 1], 128, plan.shared, Arguments::new(args)?)?;
        let scan = Arguments::new(vec![Arg::U64(out), Arg::I32((t * 6144) as i32), Arg::U64(status)])?;
        run(self, v, w, plan.scan_ix, [guard_grid(t), 1, 1], 256, 0, scan)?;
        if self.flags()? != 0 {
            return Err(Error::NonFiniteMmqOutput("qsa-prompt-attention"));
        }
        Ok(())
    }
    /// Pre-admission scan and fence are mandatory before selected IDs can address pools.
    fn guard_pass(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        plan: &KernelPlan,
        p: &AttnPasses,
        run: Runner<'ctx>,
    ) -> Result<()> {
        let [qh, ih, sh, _, status] = p.addrs;
        let t = p.t;
        let end = Arg::I32(p.end as i32);
        let guard = Arguments::new(vec![
            Arg::U64(qh),
            Arg::U64(ih),
            Arg::U64(sh),
            Arg::I32(t as i32),
            Arg::I32(2051),
            end,
            Arg::U64(status),
        ])?;
        run(self, plan.variants, w, plan.guard_ix, [guard_grid(t), 1, 1], 256, 0, guard)?;
        let flags = self.flags()?;
        if flags & 2 != 0 {
            return Err(Error::InvalidQwenShape);
        }
        if flags & 1 != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(())
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    /// Unloads a module inside the context; a poisoned context keeps it (and reports the poison) instead.
    fn close_module(&self, m: Module) -> Result<()> {
        if self.context.is_poisoned() {
            std::mem::forget(m);
            return Err(Error::ContextPoisoned);
        }
        match self.context.enter() {
            Ok(g) => combine(m.close(), g.finish()),
            Err(e) => {
                std::mem::forget(m);
                Err(e)
            }
        }
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut r = Ok(());
        if let Some(m) = self.module.take() {
            r = self.close_module(m);
        }
        if let Some(m) = self.variants.take() {
            r = combine(r, self.close_module(m));
        }
        if let Some(b) = self.status.take() {
            r = combine(r, b.release());
        }
        if let Some(b) = self.output.take() {
            r = combine(r, b.release());
        }
        r
    }
}

/// `kernel` as the module, the entries (guard, attention, output guard) and the dynamic shared bytes it launches.
pub(super) struct KernelPlan {
    pub(super) variants: bool,
    pub(super) guard_ix: usize,
    pub(super) attn_ix: usize,
    pub(super) scan_ix: usize,
    pub(super) shared: u32,
}

impl KernelPlan {
    pub(super) fn of(kernel: PromptAttnKernel) -> Result<Self> {
        match kernel {
            PromptAttnKernel::Int8V2 => {
                Ok(Self { variants: false, guard_ix: 0, attn_ix: 1, scan_ix: 2, shared: kernel.smem_bytes() })
            }
            PromptAttnKernel::Int8V1 => {
                Ok(Self { variants: true, guard_ix: 0, attn_ix: 1, scan_ix: 4, shared: kernel.smem_bytes() })
            }
            // the FP16 / hybrid pools have no Rust owner on this resident INT8 stage
            PromptAttnKernel::Fp16 | PromptAttnKernel::HybridK8V4 => Err(Error::UnsupportedQwenOperation),
        }
    }
}

/// What the three passes address: `addrs` = Q, IDs, steps, output, status; the pools, their table and the cache end.
pub(super) struct AttnPasses {
    pub(super) addrs: [u64; 5],
    pub(super) pools: [u64; 4],
    pub(super) table: u64,
    pub(super) end: usize,
    pub(super) t: usize,
}

/// `run_in` or `run_resident`: they differ in their validation and in the failure bookkeeping.
pub(super) type Runner<'ctx> = fn(
    &mut QsaPromptAttention<'ctx>,
    bool,
    &mut NativeBatchWorkspace<'ctx>,
    usize,
    [u32; 3],
    u32,
    u32,
    Arguments,
) -> Result<()>;

/// No two of the inputs overlap.
fn reject_mutual_alias(inputs: [&DeviceBuffer<'_>; 3]) -> Result<()> {
    for a in inputs {
        for b in inputs {
            if !std::ptr::eq(a, b)
                && a.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                    a.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                )
            {
                return Err(Error::OutputAliasesInput);
            }
        }
    }
    Ok(())
}

/// The output bank, the status word and the 128 MiB reserve must fit the budget and the free device memory.
pub(super) fn admit_budget(c: &Context<'_>, output_bytes: usize) -> Result<()> {
    let n = output_bytes.checked_add(4 + 128 * 1024 * 1024).ok_or(Error::BudgetExceeded)?;
    if c.allocated_bytes().checked_add(n).is_none_or(|x| x > c.budget) || c.memory_info()?.0 < n {
        return Err(Error::BudgetExceeded);
    }
    Ok(())
}
