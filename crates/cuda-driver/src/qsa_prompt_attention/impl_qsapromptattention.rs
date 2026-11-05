//! Moved out of the parent module by STRA-338: impl QsaPromptAttention.

#[allow(unused_imports)]
use super::*;

impl<'ctx> QsaPromptAttention<'ctx> {
    pub(super) fn new(c: &'ctx Context<'ctx>) -> Result<Self> {
        Self::new_capacity(c,64)
    }
    pub(super) fn new_capacity(c:&'ctx Context<'ctx>,capacity:usize)->Result<Self> {
        if !(1..=8192).contains(&capacity) {return Err(Error::InvalidQwenShape);}
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let output_bytes=capacity.checked_mul(6144*4).ok_or(Error::BudgetExceeded)?;
        let n = output_bytes.checked_add(4+128*1024*1024).ok_or(Error::BudgetExceeded)?;
        if c.allocated_bytes()
            .checked_add(n)
            .is_none_or(|x| x > c.budget)
            || c.memory_info()?.0 < n
        {
            return Err(Error::BudgetExceeded);
        }
        let g = c.enter()?;
        let load = Module::load(
            include_bytes!("../qsa_prompt_attention.ptx"),
            &[
                c"leleka_qsa_prompt_guard",
                c"leleka_qsa_prompt_attn",
                c"leleka_qsa_prompt_output_guard",
            ],
        );
        let pop = g.finish();
        let m = match load {
            Ok(m) => {
                if let Err(e) = pop {
                    c.poisoned.set(true);
                    std::mem::forget(m);
                    return Err(e);
                }
                m
            }
            Err(e) => return combine(Err(e), pop),
        };
        let mut o = Self {
            capacity, context: c,
            output: None,
            status: None,
            module: Some(m),
            variants: None,
            switches: SelectSwitches::default(),
            failed: false,
        };
        let r = (|| {
            o.output = Some(c.allocate(output_bytes)?);
            o.status = Some(c.allocate(4)?);
            if c.memory_info()?.0 < 128 * 1024 * 1024 {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(e) = r {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    pub fn prompt_device_bytes(capacity:usize)->Result<usize> {if !(1..=8192).contains(&capacity){return Err(Error::InvalidQwenShape);}Ok(capacity*6144*4+4)}
    pub fn capacity(&self)->usize {self.capacity}
    pub fn allocated_bytes(&self) -> usize {
        self.output.as_ref().map_or(0, DeviceBuffer::len)
            + self.status.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(super) fn validate(&self) -> Result<()> {
        if self.is_failed() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        checked(
            self.context,
            self.output.as_ref().ok_or(Error::ContextPoisoned)?,
            self.capacity * 6144 * 4,
        )?;
        checked(
            self.context,
            self.status.as_ref().ok_or(Error::ContextPoisoned)?,
            4,
        )?;
        Ok(())
    }
    pub(super) fn flags(&self) -> Result<u32> {
        let b = self
            .status
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .copy_to_owned(4)?;
        Ok(u32::from_le_bytes(
            b.try_into().map_err(|_| Error::InvalidSize)?,
        ))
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
        let op = dependency.and_then(|()| {
            (if variants { self.variants.as_ref() } else { self.module.as_ref() })
                .ok_or(Error::ContextPoisoned)?
                .launch(
                index,
                grid,
                block,
                shared,
                w.blas()?.stream(),
                &mut a,
            )
        });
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
        let load = Module::load(
            include_bytes!("../qsa_prompt_attention_variants.ptx"),
            &VARIANT_ENTRIES,
        );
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
        // (module, guard entry, attention entry, output-guard entry, dynamic shared bytes)
        let (variants, guard_ix, attn_ix, scan_ix, shared) = match kernel {
            PromptAttnKernel::Int8V2 => (false, 0, 1, 2, kernel.smem_bytes()),
            // the FP16 / hybrid pools have no Rust owner on this resident INT8 stage
            PromptAttnKernel::Int8V1 => (true, 0, 1, 4, kernel.smem_bytes()),
            PromptAttnKernel::Fp16 | PromptAttnKernel::HybridK8V4 => {
                return Err(Error::UnsupportedQwenOperation);
            }
        };
        if variants {
            self.ensure_variants()?;
        }
        let (q, ids, steps, t) = (inputs.q, inputs.ids, inputs.steps, inputs.t);
        self.validate()?;
        w.validate_context(self.context)?;
        stage.validate(self.context)?;
        if !(1..=self.capacity).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let qh = checked(self.context, q, t * 6144 * 4)?;
        let ih = checked(self.context, ids, t * 2051 * 4)?;
        let sh = checked(self.context, steps, t * 4 * 4)?;
        for b in [q, ids, steps] {
            stage.reject_alias(b)?;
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
        for a in [q, ids, steps] {
            for b in [q, ids, steps] {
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
        let (pools, table, end) = stage.completed_addresses(kv, snapshot)?;
        self.status
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .copy_from(&[0; 4])?;
        let status = checked(
            self.context,
            self.status.as_ref().ok_or(Error::ContextPoisoned)?,
            4,
        )?;
        let out = self
            .output
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .handle
            .ok_or(Error::ContextPoisoned)?
            .qwen_address();
        // Pre-admission scan and fence are mandatory before selected IDs can address pools.
        let guard = Arguments::new(vec![
            Arg::U64(qh),
            Arg::U64(ih),
            Arg::U64(sh),
            Arg::I32(t as i32),
            Arg::I32(2051),
            Arg::I32(end as i32),
            Arg::U64(status),
        ])?;
        self.run_in(variants, w, guard_ix, [guard_grid(t), 1, 1], 256, 0, guard)?;
        let flags = self.flags()?;
        if flags & 2 != 0 {
            return Err(Error::InvalidQwenShape);
        }
        if flags & 1 != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        let args = Arguments::new(vec![
            Arg::U64(qh),
            Arg::U64(pools[0]),
            Arg::U64(pools[1]),
            Arg::U64(pools[2]),
            Arg::U64(pools[3]),
            Arg::U64(table),
            Arg::U64(ih),
            Arg::U64(sh),
            Arg::I32(2),
            Arg::I32(4),
            Arg::F32(1.442_695_0_f32 / 16.0),
            Arg::U64(out),
            Arg::I32(2051),
        ])?;
        self.run_in(variants, w, attn_ix, [t as u32, 2, 1], 128, shared, args)?;
        let scan = Arguments::new(vec![
            Arg::U64(out),
            Arg::I32((t * 6144) as i32),
            Arg::U64(status),
        ])?;
        self.run_in(variants, w, scan_ix, [guard_grid(t), 1, 1], 256, 0, scan)?;
        if self.flags()? != 0 {
            return Err(Error::NonFiniteMmqOutput("qsa-prompt-attention"));
        }
        Ok(QsaPromptAttentionCompletion {
            owner: self,
            _stage: stage,
            _snapshot: snapshot,
            t,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut r = Ok(());
        if let Some(m) = self.module.take() {
            if self.context.is_poisoned() {
                std::mem::forget(m);
                r = Err(Error::ContextPoisoned);
            } else {
                match self.context.enter() {
                    Ok(g) => {
                        r = combine(m.close(), g.finish());
                    }
                    Err(e) => {
                        std::mem::forget(m);
                        r = Err(e);
                    }
                }
            }
        }
        if let Some(m) = self.variants.take() {
            if self.context.is_poisoned() {
                std::mem::forget(m);
                r = combine(r, Err(Error::ContextPoisoned));
            } else {
                match self.context.enter() {
                    Ok(g) => {
                        r = combine(r, combine(m.close(), g.finish()));
                    }
                    Err(e) => {
                        std::mem::forget(m);
                        r = combine(r, Err(e));
                    }
                }
            }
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
