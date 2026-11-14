//! STRA-338 size: the routing of the FFN reads of a micro window.

use super::{
    ChunkFfnRow, Context, DetachedGrRead, Error, ForwardPhase, GrStage, MicroEnv, MoeExpertStage, MoeMicroProducts,
    MoeRouteStage, MoeWeightCache, PreparedLayerRow, QwenChunkTxn, QwenStepTxn, Result, Stage, diagnose,
};
use crate::qwen_forward::gr::ResidualReady;
use crate::qwen_forward::moe_expert::PreparedMoeRow;
use crate::qwen_forward::moe_prefill_batch::{
    MoeBf16Profile, MoePrefillStage, PrefillLoans, WindowOperands, WindowReads,
};

/// For the native prompt: the shared experts and the router of the whole window in one batched launch.
pub(super) fn route_native_products<'driver>(
    env: MicroEnv<'_, '_>,
    chunk: &mut QwenChunkTxn<'_, 'driver>,
    (proofs, reads): (&[PreparedLayerRow], &[DetachedGrRead]),
    moe_cache: &mut MoeWeightCache<'driver>,
) -> Result<Option<MoeMicroProducts<'driver>>> {
    if !env.native_prompt {
        return Ok(None);
    }
    for (proof, read) in proofs.iter().zip(reads) {
        chunk.validate_prepared_ffn_read(proof, read)?;
    }
    let inputs = reads.iter().map(|read| read.ready()).collect::<Vec<_>>();
    let products = chunk.batch_outputs(|current| route_shared_micro(env, moe_cache, current, &inputs))?;
    Ok(Some(products))
}

fn route_shared_micro<'driver>(
    env: MicroEnv<'_, '_>,
    moe_cache: &mut MoeWeightCache<'driver>,
    current: &Context<'driver>,
    inputs: &[&ResidualReady],
) -> Result<MoeMicroProducts<'driver>> {
    let (binding, cache, layer) = (env.binding, env.cache, env.layer);
    let router = cache.router(binding, layer.get())?;
    let transient = MoePrefillStage::transient_bytes(inputs.len(), MoeBf16Profile::HighOnly)?;
    moe_cache.reserve_mmq_transient(binding, current, transient)?;
    moe_cache.with_native_shared_weights(
        binding,
        current,
        crate::qwen_forward::moe_weight_cache::SharedWeightsRequest { layer, transient_bytes: transient },
        |context, weights, resources| {
            cache.retained_context(binding, context)?;
            let mut workspace = cache.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
            let gemm = workspace.gdn_gemm().map_err(crate::qwen_forward::qsa_index::driver_error)?;
            let window = WindowReads { binding, layer, reads: inputs };
            let operands = WindowOperands { router, weights: &weights, combine: None };
            let loans = PrefillLoans { current: context, resources, gemm: &gemm };
            MoePrefillStage::route_shared_micro(window, operands, loans)
        },
    )
}

/// The FFN row of every proof and detached read: routed from the shared products or from the FFN read.
pub(super) fn prepare_ffn_rows(
    env: MicroEnv<'_, '_>,
    chunk: &mut QwenChunkTxn<'_, '_>,
    (proofs, reads): (Vec<PreparedLayerRow>, Vec<DetachedGrRead>),
    (products, cancelled): (Option<&MoeMicroProducts<'_>>, &mut impl FnMut() -> bool),
) -> Result<Vec<ChunkFfnRow>> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(proofs.len()).map_err(|_| Error::InputAllocation)?;
    for (local, (proof, read)) in proofs.into_iter().zip(reads).enumerate() {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        rows.push(
            chunk.prepare_ffn_after_attention(proof, read, |txn, read| ffn_row(env, (products, local), txn, read))?,
        );
    }
    Ok(rows)
}

fn ffn_row(
    env: MicroEnv<'_, '_>,
    (products, local): (Option<&MoeMicroProducts<'_>>, usize),
    txn: &mut QwenStepTxn<'_, '_>,
    read: DetachedGrRead,
) -> Result<PreparedMoeRow> {
    let (binding, layer) = (env.binding, env.layer);
    let route = if let Some(products) = products {
        GrStage::validate_detached_ffn(binding, layer, &read, txn)?;
        let row = products.rows().get(local).ok_or(Error::IdentityMismatch)?;
        crate::qwen_forward::moe_route::route_batch_row(binding, read.ready().identity(), row)?
    } else {
        let routed = MoeRouteStage::route_from_ffn(binding, layer, read.ready(), txn, Some(env.cache));
        diagnose(ForwardPhase::MoeRoute, layer.get(), txn.position(), routed)?
    };
    MoeExpertStage::prepare_chunk_row_detached(binding, layer, read, route, txn)
}
