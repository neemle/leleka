//! Moved out of the parent module by STRA-338: impl QwenForward (2).

use super::super::step_layer_fns::{
    LayerCtx, capture_streams, finish_step, prepare_step_caches, run_layer, stage_input_row,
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

            let mut previous = None;
            for descriptor in binding.ordered_layers() {
                #[cfg(test)]
                eprintln!("integration: starting layer {}", descriptor.index());
                let kind = descriptor.kind();
                let index = descriptor.index();
                let completed =
                    run_layer(&ctx, txn, index, kind, layer_bound, previous.as_ref(), moe_cache.as_deref_mut())?;
                txn.mark_layer_complete(&completed)?;
                previous = Some(completed);
            }
            let final_residual = previous.as_ref().ok_or(Error::InvalidDimension)?;
            let predicted = finish_step(&ctx, txn, output, final_residual, prefill_only)?;
            if capture_mtp {
                streams = Some(capture_streams(final_residual)?);
            }
            Ok(predicted)
        })?;
        // A failed commit never exposes the local candidate to a draft caller.
        Ok((predicted, streams))
    }
}
