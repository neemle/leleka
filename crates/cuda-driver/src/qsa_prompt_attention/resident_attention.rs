//! Same literal attention on the real selected query/IDs/steps/attn arena.
use super::attention_kernel_plan_and_passes::{AttnPasses, KernelEntry, admit_budget};
use super::{
    Arguments, Context, Error, LaunchGeometry, Module, NativeBatchWorkspace, QsaPromptAttention, Result,
    SelectSwitches, checked, combine,
};
/// The resident prompt KV one attention pass reads: the transport stage, the mapped journal and the prefix fixing its
/// extent. They travel together because the attention addresses the pools through all three.
pub(crate) struct OriginalQsaAttendedKv<'a, 'ctx> {
    pub(crate) stage: &'a crate::qsa_prompt_kv::OriginalQsaResidentTransport<'ctx>,
    pub(crate) kv: &'a crate::qsa_prompt_kv::OriginalQsaMappedJournal<'ctx>,
    pub(crate) snapshot: &'a crate::qsa_prompt_kv::OriginalQsaMappedPrefix,
}
impl<'ctx> QsaPromptAttention<'ctx> {
    pub(crate) fn attend_resident_arena(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        attended: OriginalQsaAttendedKv<'_, 'ctx>,
        inputs: &crate::qsa_prompt_index::OriginalQsaResidentSelection<'_, '_, '_, '_, '_, 'ctx>,
    ) -> Result<()> {
        let OriginalQsaAttendedKv { stage, kv, snapshot } = attended;
        let t = inputs.rows();
        // Original qsa_prompt_attn_batch kernel choice (see qsa_prompt_attention_select): v2 unless the debug arm.
        let kernel = self.selected_kernel()?;
        let plan = self.ensure_plan(kernel)?;
        let [hq, hi, hs, out_h] = self.admit_resident_arena(w, stage, t, inputs)?;
        let (pools, table, end) = kv.completed_addresses(stage, snapshot, inputs)?;
        let status = self.zero_status()?;
        let addrs = [hq.qwen_address(), hi.qwen_address(), hs.qwen_address(), out_h.qwen_address(), status];
        self.run_passes(w, &plan, &AttnPasses { addrs, pools, table, end, t }, Self::run_resident)
    }
    /// The attention and its stage are usable, `t` rows fit, and the arena spans overlap neither the stage, the
    /// workspace nor this attention's own buffers.
    fn admit_resident_arena(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        stage: &crate::qsa_prompt_kv::OriginalQsaResidentTransport<'ctx>,
        t: usize,
        inputs: &crate::qsa_prompt_index::OriginalQsaResidentSelection<'_, '_, '_, '_, '_, 'ctx>,
    ) -> Result<[crate::ffi::BufferHandle; 4]> {
        self.validate_resident()?;
        w.validate_context(self.context)?;
        stage.validate(self.context)?;
        if !(1..=self.capacity).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let (hq, hi, hs, out_h) = inputs.attention_spans(self.context)?;
        self.reject_span_aliases(w, t, [hq, hi, hs, out_h], |h, n| stage.reject_span(h, n))?;
        Ok([hq, hi, hs, out_h])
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
        attended: OriginalQsaAttendedKv<'_, 'ctx>,
        inputs: &crate::qsa_prompt_index::OriginalQsaResidentSelection<'_, '_, '_, '_, '_, 'ctx>,
    ) -> Result<()> {
        self.inner.attend_resident_arena(w, attended, inputs)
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
        admit_budget(c, 0)?;
        let m = load_resident_module(c)?;
        let mut o = Self::with_module(c, capacity, m);
        if let Err(e) = o.allocate_buffers(None) {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    /// Enters the context; a failure marks both owners failed, poisons the context and retains the driver.
    fn enter_or_fail(&mut self, w: &mut NativeBatchWorkspace<'ctx>) -> Result<crate::CurrentGuard<'ctx, 'ctx>> {
        self.context.enter().map_err(|e| {
            self.failed = true;
            w.mark_failed();
            self.context.poison();
            self.context.retain_driver();
            e
        })
    }
    /// Runs one launch of the attention module under the failure bookkeeping of the resident owner.
    fn run_resident(
        &mut self,
        entry: KernelEntry,
        w: &mut NativeBatchWorkspace<'ctx>,
        geometry: LaunchGeometry,
        mut a: Arguments,
    ) -> Result<()> {
        self.validate_resident()?;
        w.validate_context(self.context)?;
        let g = self.enter_or_fail(w)?;
        let dependency = self.context.driver.api.synchronize();
        let op = dependency.and_then(|()| self.launch_variant(entry, w, geometry, &mut a));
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
    /// Unloads a module inside the context; any failure poisons the context and retains the driver.
    fn close_resident_module(&self, module: Module) -> Result<()> {
        if self.context.is_poisoned() {
            std::mem::forget(module);
            return Err(Error::ContextPoisoned);
        }
        match self.context.enter() {
            Ok(guard) => {
                let unload = module.close();
                let pop = guard.finish();
                if unload.is_err() || pop.is_err() {
                    self.context.poison();
                    self.context.retain_driver();
                }
                combine(unload, pop)
            }
            Err(error) => {
                self.context.poison();
                self.context.retain_driver();
                std::mem::forget(module);
                Err(error)
            }
        }
    }
    fn close_resident(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        if let Some(module) = self.module.take() {
            result = self.close_resident_module(module);
        }
        if let Some(module) = self.variants.take() {
            result = combine(result, self.close_resident_module(module));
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

/// Enters the context and loads the prompt attention module there; any failure poisons the context and retains the
/// driver.
fn load_resident_module(c: &Context<'_>) -> Result<Module> {
    let g = c.enter().map_err(|e| {
        c.poison();
        c.retain_driver();
        e
    })?;
    let load = Module::load(
        include_bytes!("../qsa_prompt_attention.ptx"),
        &[c"leleka_qsa_prompt_guard", c"leleka_qsa_prompt_attn", c"leleka_qsa_prompt_output_guard"],
    );
    let pop = g.finish();
    match load {
        Ok(m) => {
            if let Err(e) = pop {
                c.poison();
                c.retain_driver();
                std::mem::forget(m);
                return Err(e);
            }
            Ok(m)
        }
        Err(e) => combine(Err(e), pop),
    }
}
