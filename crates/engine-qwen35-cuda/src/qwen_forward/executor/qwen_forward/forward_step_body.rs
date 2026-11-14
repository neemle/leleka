//! The shared body of every forward step: one completed transaction over the input row, the layers and the head.
//! Separate from `step_entries`, the callers (greedy, MTP target, MTP prefill) that pick the step purpose.

use super::super::step_layers::{
    LayerCtx, capture_streams, finish_step, prepare_step_caches, run_layers, stage_input_row,
};
use super::{
    Error, OutputStage, QwenForward, QwenSession, Result, Stage, StepCaches, StepCoreResult, StepPurpose, StepRequest,
};

impl QwenForward {
    /// A forward without its output head can never publish, so it is refused before reading any row or running any
    /// layer. The cache preparation above keeps its precedence; nothing has been staged yet.
    pub(in super::super) fn step_core(
        request: StepRequest<'_>,
        session: &mut QwenSession<'_>,
        output: Option<&OutputStage<'_, '_>>,
        caches: StepCaches<'_, '_, '_, '_>,
        purpose: StepPurpose,
    ) -> Result<StepCoreResult> {
        let StepRequest { binding, token, position: pos } = request;
        let StepCaches { kar: kar_cache, moe: mut moe_cache, dense: dense_cache } = caches;
        let mut streams = None;
        let ctx = LayerCtx { binding, token, pos, dense: dense_cache };
        let predicted = session.transact_completion(token, pos, &binding.identity(), |txn| {
            let layer_bound = prepare_step_caches(binding, dense_cache, moe_cache.as_deref_mut(), txn)?;
            let output = output.ok_or(Error::Unsupported(Stage::Output))?;
            stage_input_row(binding, token, pos, kar_cache, txn)?;
            let final_residual = run_layers(&ctx, txn, layer_bound, moe_cache.as_deref_mut())?;
            let predicted = finish_step(&ctx, txn, output, &final_residual, purpose.is_prefill_only())?;
            if purpose.retains_streams() {
                streams = Some(capture_streams(&final_residual)?);
            }
            Ok(predicted)
        })?;
        // A failed commit never exposes the local candidate to a draft caller.
        Ok((predicted, streams))
    }
}
