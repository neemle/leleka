//! Moved out of the parent module by STRA-338: impl QwenForward (2).

use super::super::step_layer_fns::{
    LayerCtx, capture_streams, finish_step, prepare_step_caches, run_layers, stage_input_row,
};
#[allow(unused_imports)]
use super::*;

impl QwenForward {
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn step_core(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: Option<&OutputStage<'_, '_>>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        mut moe_cache: Option<&mut MoeWeightCache<'_>>,
        dense_cache: Option<&DenseWeightCache<'_>>,
        capture_mtp: bool,
        prefill_only: bool,
    ) -> Result<StepCoreResult> {
        let mut streams = None;
        let ctx = LayerCtx { binding, token, pos, dense: dense_cache };
        let predicted = session.transact_completion(token, pos, &binding.identity(), |txn| {
            let layer_bound = prepare_step_caches(binding, dense_cache, moe_cache.as_deref_mut(), txn)?;

            // A forward without its output head can never publish, so refuse
            // before reading any row or running any layer. Everything above
            // keeps its precedence; nothing has been staged yet.
            let output = output.ok_or(Error::Unsupported(Stage::Output))?;

            stage_input_row(binding, token, pos, kar_cache, txn)?;

            let final_residual = run_layers(&ctx, txn, layer_bound, moe_cache.as_deref_mut())?;
            let predicted = finish_step(&ctx, txn, output, &final_residual, prefill_only)?;
            if capture_mtp {
                streams = Some(capture_streams(&final_residual)?);
            }
            Ok(predicted)
        })?;
        // A failed commit never exposes the local candidate to a draft caller.
        Ok((predicted, streams))
    }
}
