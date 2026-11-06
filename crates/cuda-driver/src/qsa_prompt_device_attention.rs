//! Same literal attention on the real selected query/IDs/steps/attn arena.
use super::impl_qsapromptattention::{AttnPasses, KernelPlan};
use super::*;
impl<'ctx> QsaPromptAttention<'ctx> {
    pub(crate) fn attend_original_arena(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        stage: &QsaPromptStage<'ctx>,
        kv: &QsaPromptKv<'ctx>,
        snapshot: &QsaKvSnapshot,
        inputs: &crate::qsa_prompt_index::OriginalQsaDeviceSelection<'_, '_, '_, 'ctx>,
    ) -> Result<()> {
        let t = inputs.rows();
        // Original qsa_prompt_attn_batch choice over the resident INT8 pools: v2 on every sm_80+ card unless the
        // STRATA_PROMPT_ATTN_V1 debug arm was requested through `set_switches`.
        let plan = KernelPlan::of(self.selected_kernel()?)?;
        if plan.variants {
            self.ensure_variants()?;
        }
        self.validate()?;
        w.validate_context(self.context)?;
        stage.validate(self.context)?;
        if !(1..=self.capacity).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let (hq, hi, hs, out_h) = inputs.attention_spans(self.context)?;
        self.reject_span_aliases(w, t, [hq, hi, hs, out_h], |h, n| stage.reject_original_span(h, n))?;
        let (pools, table, end) = stage.completed_addresses(kv, snapshot)?;
        let status = self.zero_status()?;
        let addrs = [hq.qwen_address(), hi.qwen_address(), hs.qwen_address(), out_h.qwen_address(), status];
        self.run_passes(w, &plan, &AttnPasses { addrs, pools, table, end, t }, Self::run_in)
    }
}
