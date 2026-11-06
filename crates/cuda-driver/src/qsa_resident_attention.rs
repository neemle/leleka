//! Same literal attention on the real selected query/IDs/steps/attn arena.
use super::*;
impl<'ctx> QsaPromptAttention<'ctx> {
    pub(crate) fn attend_resident_arena(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        stage: &crate::qsa_prompt_kv::OriginalQsaResidentTransport<'ctx>,
        kv: &crate::qsa_prompt_kv::OriginalQsaMappedJournal<'ctx>,
        snapshot: &crate::qsa_prompt_kv::OriginalQsaMappedPrefix,
        inputs: &crate::qsa_prompt_index::OriginalQsaResidentSelection<'_, '_, '_, '_, '_, 'ctx>,
    ) -> Result<()> {
        let t = inputs.rows();
        // Original qsa_prompt_attn_batch kernel choice (see qsa_prompt_attention_select): v2 unless the debug arm.
        let (variants, guard_ix, attn_ix, scan_ix, shared) = match self.selected_kernel()? {
            PromptAttnKernel::Int8V2 => (false, 0, 1, 2, PromptAttnKernel::Int8V2.smem_bytes()),
            PromptAttnKernel::Int8V1 => (true, 0, 1, 4, PromptAttnKernel::Int8V1.smem_bytes()),
            PromptAttnKernel::Fp16 | PromptAttnKernel::HybridK8V4 => return Err(Error::UnsupportedQwenOperation),
        };
        if variants {
            self.ensure_variants()?;
        }
        self.validate_resident()?;
        w.validate_context(self.context)?;
        stage.validate(self.context)?;
        if !(1..=self.capacity).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let (hq, hi, hs, out_h) = inputs.attention_spans(self.context)?;
        let (qh, ih, sh) = (hq.qwen_address(), hi.qwen_address(), hs.qwen_address());
        for (h, n) in [(hq, t * 6144 * 4), (hi, t * 2051 * 4), (hs, t * 16), (out_h, t * 6144 * 4)] {
            stage.reject_span(h, n)?;
            w.reject_alias(h, n)?;
            for b in self.output.iter().chain(self.status.iter()) {
                if h.overlaps(n, b.handle.ok_or(Error::ContextPoisoned)?, b.len()) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let (pools, table, end) = kv.completed_addresses(stage, snapshot, inputs)?;
        self.status.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&[0; 4])?;
        let status = checked(self.context, self.status.as_ref().ok_or(Error::ContextPoisoned)?, 4)?;
        let out = out_h.qwen_address();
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
        self.run_resident(variants, w, guard_ix, [crate::qsa_prompt_attention::guard_grid(t), 1, 1], 256, 0, guard)?;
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
        self.run_resident(variants, w, attn_ix, [t as u32, 2, 1], 128, shared, args)?;
        let scan = Arguments::new(vec![Arg::U64(out), Arg::I32((t * 6144) as i32), Arg::U64(status)])?;
        self.run_resident(variants, w, scan_ix, [crate::qsa_prompt_attention::guard_grid(t), 1, 1], 256, 0, scan)?;
        if self.flags()? != 0 {
            return Err(Error::NonFiniteMmqOutput("qsa-prompt-attention"));
        }
        Ok(())
    }
}

/// Only real module/status persist; attention output lives in the affine arena.
pub struct OriginalQsaResidentAttention<'ctx> {
    inner: QsaPromptAttention<'ctx>,
}
impl<'ctx> Context<'ctx> {
    pub fn original_qsa_resident_attention(&'ctx self, capacity: usize) -> Result<OriginalQsaResidentAttention<'ctx>> {
        Ok(OriginalQsaResidentAttention { inner: QsaPromptAttention::new_resident(self, capacity)? })
    }
}
impl<'ctx> OriginalQsaResidentAttention<'ctx> {
    pub const fn device_bytes() -> usize {
        4
    }
    pub fn allocated_bytes(&self) -> usize {
        self.inner.allocated_bytes()
    }
    pub fn is_failed(&self) -> bool {
        self.inner.is_failed()
    }
    /// Explicit stand-in for the Original's `STRATA_QSA_WARP` / `STRATA_PROMPT_ATTN_V1` reads (default: none).
    pub fn set_switches(&mut self, switches: SelectSwitches) {
        self.inner.set_switches(switches)
    }
    pub fn close(mut self) -> Result<()> {
        self.inner.close_resident()
    }
    pub(crate) fn attend_resident_arena(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        stage: &crate::qsa_prompt_kv::OriginalQsaResidentTransport<'ctx>,
        kv: &crate::qsa_prompt_kv::OriginalQsaMappedJournal<'ctx>,
        snapshot: &crate::qsa_prompt_kv::OriginalQsaMappedPrefix,
        inputs: &crate::qsa_prompt_index::OriginalQsaResidentSelection<'_, '_, '_, '_, '_, 'ctx>,
    ) -> Result<()> {
        self.inner.attend_resident_arena(w, stage, kv, snapshot, inputs)
    }
}
impl<'ctx> QsaPromptAttention<'ctx> {
    fn validate_resident(&self) -> Result<()> {
        if self.is_failed() || self.module.is_none() || self.output.is_some() {
            return Err(Error::ContextPoisoned);
        }
        checked(self.context, self.status.as_ref().ok_or(Error::ContextPoisoned)?, 4)?;
        Ok(())
    }
    fn new_resident(c: &'ctx Context<'ctx>, capacity: usize) -> Result<Self> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let output_bytes = 0usize;
        let n = output_bytes.checked_add(4 + 128 * 1024 * 1024).ok_or(Error::BudgetExceeded)?;
        if c.allocated_bytes().checked_add(n).is_none_or(|x| x > c.budget) || c.memory_info()?.0 < n {
            return Err(Error::BudgetExceeded);
        }
        let g = c.enter().map_err(|e| {
            c.poison();
            c.retain_driver();
            e
        })?;
        let load = Module::load(
            include_bytes!("qsa_prompt_attention.ptx"),
            &[c"leleka_qsa_prompt_guard", c"leleka_qsa_prompt_attn", c"leleka_qsa_prompt_output_guard"],
        );
        let pop = g.finish();
        let m = match load {
            Ok(m) => {
                if let Err(e) = pop {
                    c.poison();
                    c.retain_driver();
                    std::mem::forget(m);
                    return Err(e);
                }
                m
            }
            Err(e) => return combine(Err(e), pop),
        };
        let mut o = Self {
            capacity,
            context: c,
            output: None,
            status: None,
            module: Some(m),
            variants: None,
            switches: Default::default(),
            failed: false,
        };
        let r = (|| {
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
    #[allow(clippy::too_many_arguments)]
    fn run_resident(
        &mut self,
        variants: bool,
        w: &mut NativeBatchWorkspace<'ctx>,
        index: usize,
        grid: [u32; 3],
        block: u32,
        shared: u32,
        mut a: Arguments,
    ) -> Result<()> {
        self.validate_resident()?;
        w.validate_context(self.context)?;
        let g = self.context.enter().map_err(|e| {
            self.failed = true;
            w.mark_failed();
            self.context.poison();
            self.context.retain_driver();
            e
        })?;
        let dependency = self.context.driver.api.synchronize();
        let op = dependency.and_then(|()| {
            (if variants { self.variants.as_ref() } else { self.module.as_ref() })
                .ok_or(Error::ContextPoisoned)?
                .launch(index, grid, block, shared, w.blas()?.stream(), &mut a)
        });
        let sync = w.blas()?.synchronize();
        let pop = g.finish();
        if sync.is_err() || pop.is_err() {
            std::mem::forget(a);
        }
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
            w.mark_failed();
        }
        combine(combine(op, sync), pop)
    }
}

impl QsaPromptAttention<'_> {
    fn close_resident(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        if let Some(module) = self.module.take() {
            if self.context.is_poisoned() {
                std::mem::forget(module);
                result = Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(guard) => {
                        let unload = module.close();
                        let pop = guard.finish();
                        if unload.is_err() || pop.is_err() {
                            self.context.poison();
                            self.context.retain_driver();
                        }
                        result = combine(unload, pop);
                    }
                    Err(error) => {
                        self.context.poison();
                        self.context.retain_driver();
                        std::mem::forget(module);
                        result = Err(error)
                    }
                }
            }
        }
        if let Some(module) = self.variants.take() {
            if self.context.is_poisoned() {
                std::mem::forget(module);
                result = combine(result, Err(Error::ContextPoisoned))
            } else {
                match self.context.enter() {
                    Ok(guard) => {
                        let unload = module.close();
                        let pop = guard.finish();
                        if unload.is_err() || pop.is_err() {
                            self.context.poison();
                            self.context.retain_driver();
                        }
                        result = combine(result, combine(unload, pop));
                    }
                    Err(error) => {
                        self.context.poison();
                        self.context.retain_driver();
                        std::mem::forget(module);
                        result = combine(result, Err(error))
                    }
                }
            }
        }
        for slot in [&mut self.status, &mut self.output] {
            if let Some(buffer) = slot.take() {
                if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    result = combine(result, Err(Error::ContextPoisoned))
                } else {
                    result = combine(result, buffer.release())
                }
            }
        }
        result
    }
}
impl Drop for OriginalQsaResidentAttention<'_> {
    fn drop(&mut self) {
        let _ = self.inner.close_resident();
    }
}
