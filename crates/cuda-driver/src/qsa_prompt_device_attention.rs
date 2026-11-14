//! Same literal attention on the real selected query/IDs/steps/attn arena.
use super::attention_kernel_plan_and_passes::AttnPasses;
use super::{Error, NativeBatchWorkspace, QsaAttendedKv, QsaPromptAttention, QsaPromptStage, Result};
impl<'ctx> QsaPromptAttention<'ctx> {
    pub(crate) fn attend_original_arena(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        attended: QsaAttendedKv<'_, '_, 'ctx>,
        inputs: &crate::qsa_prompt_index::OriginalQsaDeviceSelection<'_, '_, '_, 'ctx>,
    ) -> Result<()> {
        let QsaAttendedKv { stage, kv, snapshot } = attended;
        let t = inputs.rows();
        // Original qsa_prompt_attn_batch choice over the resident INT8 pools: v2 on every sm_80+ card unless the
        // STRATA_PROMPT_ATTN_V1 debug arm was requested through `set_switches`.
        let kernel = self.selected_kernel()?;
        let plan = self.ensure_plan(kernel)?;
        let [hq, hi, hs, out_h] = self.admit_device_arena(w, stage, t, inputs)?;
        let (pools, table, end) = stage.completed_addresses(kv, snapshot)?;
        let status = self.zero_status()?;
        let addrs = [hq.qwen_address(), hi.qwen_address(), hs.qwen_address(), out_h.qwen_address(), status];
        self.run_passes(w, &plan, &AttnPasses { addrs, pools, table, end, t }, Self::run_in)
    }
    /// The attention and its stage are usable, `t` rows fit, and the arena spans overlap neither the stage, the
    /// workspace nor this attention's own buffers.
    fn admit_device_arena(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        stage: &QsaPromptStage<'ctx>,
        t: usize,
        inputs: &crate::qsa_prompt_index::OriginalQsaDeviceSelection<'_, '_, '_, 'ctx>,
    ) -> Result<[crate::ffi::BufferHandle; 4]> {
        self.validate_stage(w, stage)?;
        if !(1..=self.capacity).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let (hq, hi, hs, out_h) = inputs.attention_spans(self.context)?;
        self.reject_span_aliases(w, t, [hq, hi, hs, out_h], |h, n| stage.reject_original_span(h, n))?;
        Ok([hq, hi, hs, out_h])
    }
}
