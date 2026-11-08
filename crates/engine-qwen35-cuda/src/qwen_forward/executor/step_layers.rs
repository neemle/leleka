//! Phases of `QwenForward::step_core` (STRA-338 size: extract-method only, same order of operations).

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::gdn::GdnLayerInput;
use crate::qwen_forward::moe_expert::ExpertRowRequest;
use crate::qwen_forward::qsa_attention::QsaReady;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use crate::qwen_forward::oracle_capture;

/// The per-step identity every layer phase validates against.
#[derive(Clone, Copy)]
pub(super) struct LayerCtx<'a, 'ctx> {
    pub(super) binding: &'a ModelBinding,
    pub(super) token: TokenId,
    pub(super) pos: Position,
    pub(super) dense: Option<&'a DenseWeightCache<'ctx>>,
}

/// The layer one phase runs: its checked id and its kind (GDN or QSA).
#[derive(Clone, Copy)]
struct LayerSite {
    layer: LayerId,
    kind: BoundLayerKind,
}

/// Validate the complete producer-bound descriptor sequence before touching any model rows or invoking a stage.
pub(super) fn prepare_step_caches(
    binding: &ModelBinding,
    dense_cache: Option<&DenseWeightCache<'_>>,
    moe_cache: Option<&mut MoeWeightCache<'_>>,
    txn: &mut QwenStepTxn,
) -> Result<Dimension> {
    let layer_bound = validate_layer_plan(binding)?;
    if let Some(cache) = dense_cache {
        cache.validate(binding)?;
    }
    if let Some(cache) = moe_cache {
        reserve_moe_step(binding, dense_cache, cache, txn)?;
    }
    Ok(layer_bound)
}

fn reserve_moe_step(
    binding: &ModelBinding,
    dense_cache: Option<&DenseWeightCache<'_>>,
    cache: &mut MoeWeightCache<'_>,
    txn: &mut QwenStepTxn,
) -> Result<()> {
    let context = txn.cuda_context()?;
    if dense_cache.map(|dense| dense.gdn_four_borrow(binding, context)).transpose()?.unwrap_or(false) {
        cache.reserve_mmq_transient(binding, context, super::super::gdn::FOUR_BORROW_BYTES)?;
    } else {
        cache.prepare_step(binding, txn.cuda_context()?)?;
    }
    Ok(())
}

/// Consume and stage the input row (native or KAR provider).
pub(super) fn stage_input_row(
    binding: &ModelBinding,
    token: TokenId,
    pos: Position,
    kar_cache: Option<&mut KarPleCache<'_>>,
    txn: &mut QwenStepTxn,
) -> Result<()> {
    let input = diagnose(
        ForwardPhase::Input,
        0,
        pos,
        match (binding.kar_ple_binding(), kar_cache) {
            (None, None) => InputStage::consume(binding, token, pos, txn),
            (Some(_), Some(cache)) => InputStage::consume_kar(binding, cache, token, pos, txn),
            // Never interpret a missing or wrong loaded provider as a
            // request to switch modes or fall back to the native rows.
            _ => Err(Error::IdentityMismatch),
        },
    )?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    capture_input(&input)?;
    txn.stage_input(input)?;
    Ok(())
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn capture_input(input: &crate::qwen_forward::input::InputReady) -> Result<()> {
    if oracle_capture::enabled() {
        oracle_capture::stage_f32(-1, "input_residual", input.streams().values())?;
        oracle_capture::stage_f32(
            -1,
            "embedding",
            input.streams().values().get(..2560).ok_or(Error::InvalidDimension)?,
        )?;
    }
    Ok(())
}

/// Run every layer in order; the last completed residual is the final residual of the step.
pub(super) fn run_layers(
    ctx: &LayerCtx<'_, '_>,
    txn: &mut QwenStepTxn,
    layer_bound: Dimension,
    mut moe_cache: Option<&mut MoeWeightCache<'_>>,
) -> Result<InjectedResidual> {
    let mut previous = None;
    for descriptor in ctx.binding.ordered_layers() {
        #[cfg(test)]
        eprintln!("integration: starting layer {}", descriptor.index());
        let kind = descriptor.kind();
        let index = descriptor.index();
        let site = LayerSite { layer: LayerId::new(u64::from(index), layer_bound)?, kind };
        let completed = run_layer(ctx, txn, site, previous.as_ref(), moe_cache.as_deref_mut())?;
        txn.mark_layer_complete(&completed)?;
        previous = Some(completed);
    }
    previous.ok_or(Error::InvalidDimension)
}

/// One complete layer: attention half then FFN half.
fn run_layer(
    ctx: &LayerCtx<'_, '_>,
    txn: &mut QwenStepTxn,
    site: LayerSite,
    previous: Option<&InjectedResidual>,
    moe_cache: Option<&mut MoeWeightCache<'_>>,
) -> Result<InjectedResidual> {
    let LayerSite { layer, kind } = site;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if oracle_capture::enabled() {
        oracle_capture::begin(ctx.pos.get(), layer.get() as i32)?;
    }
    let injected = attention_half(ctx, txn, layer, kind, previous)?;
    ffn_half(ctx, txn, layer, &injected, moe_cache)
}

fn attention_half(
    ctx: &LayerCtx<'_, '_>,
    txn: &mut QwenStepTxn,
    layer: LayerId,
    kind: BoundLayerKind,
    previous: Option<&InjectedResidual>,
) -> Result<InjectedResidual> {
    let mut residual = diagnose(
        ForwardPhase::ReadAttention,
        layer.get(),
        ctx.pos,
        read_layer_attention(ctx.binding, layer, previous, txn, ctx.dense),
    )?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if oracle_capture::enabled() {
        oracle_capture::stage_current("gr_attention_mixed", residual.ready().mixed())?;
        oracle_capture::stage_current("gr_attention_inject", residual.ready().oracle_inject())?;
    }
    let injected_result = match kind {
        BoundLayerKind::Gdn => gdn_attention_inject(ctx, txn, layer, &mut residual),
        BoundLayerKind::Qsa => qsa_attention_inject(ctx, txn, layer, &mut residual),
    };
    let injected = residual.finish(injected_result)?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if oracle_capture::enabled() {
        oracle_capture::stage_current("residual_after_attention", injected.streams())?;
    }
    Ok(injected)
}

fn gdn_attention_inject(
    ctx: &LayerCtx<'_, '_>,
    txn: &mut QwenStepTxn,
    layer: LayerId,
    residual: &mut GrRead<'_, '_>,
) -> Result<InjectedResidual> {
    let (binding, token, pos) = (ctx.binding, ctx.token, ctx.pos);
    let prior = txn.gdn_prior(layer)?;
    let mut attention = diagnose(
        ForwardPhase::Gdn,
        layer.get(),
        pos,
        GdnStage::step(GdnLayerInput { binding, layer, input: residual.ready() }, &prior, txn, ctx.dense),
    )?;
    attention.validate_origin(&binding.identity())?;
    attention.identity().validate(token, pos, layer)?;
    let pending = attention.take_pending()?;
    txn.stage_gdn(&prior, pending)?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if oracle_capture::enabled() {
        oracle_capture::stage_current("attention_output", attention.output())?;
    }
    diagnose(
        ForwardPhase::GrAttentionInject,
        layer.get(),
        pos,
        GrStage::inject(binding, residual, attention.output(), attention.identity(), txn),
    )
}

fn qsa_attention_inject(
    ctx: &LayerCtx<'_, '_>,
    txn: &mut QwenStepTxn,
    layer: LayerId,
    residual: &mut GrRead<'_, '_>,
) -> Result<InjectedResidual> {
    let (binding, token, pos) = (ctx.binding, ctx.token, ctx.pos);
    let attention = qsa_attention(ctx, txn, layer, residual)?;
    attention.validate_origin(&binding.identity(), layer)?;
    attention.identity().validate(token, pos, layer)?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if oracle_capture::enabled() {
        oracle_capture::stage_current("attention_output", attention.output())?;
    }
    diagnose(
        ForwardPhase::GrAttentionInject,
        layer.get(),
        pos,
        GrStage::inject(binding, residual, attention.output(), attention.identity(), txn),
    )
}

fn qsa_attention(
    ctx: &LayerCtx<'_, '_>,
    txn: &mut QwenStepTxn,
    layer: LayerId,
    residual: &GrRead<'_, '_>,
) -> Result<QsaReady> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let native = ctx
        .dense
        .filter(|cache| cache.has_native_qsa())
        .map(|cache| {
            diagnose(
                ForwardPhase::QsaAttention,
                layer.get(),
                ctx.pos,
                QsaAttentionStage::decode_native(ctx.binding, layer, residual.ready(), txn, cache),
            )
        })
        .transpose()?;
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    let native = None;
    if let Some(completed) = native { Ok(completed) } else { qsa_attention_indexed(ctx, txn, layer, residual) }
}

/// Prepare the QSA index and stage its pending state before the attention stage runs.
fn qsa_prepare_and_stage(
    ctx: &LayerCtx<'_, '_>,
    txn: &mut QwenStepTxn,
    layer: LayerId,
    residual: &GrRead<'_, '_>,
) -> Result<crate::qwen_forward::qsa_index::QsaPrepared> {
    let (binding, token, pos) = (ctx.binding, ctx.token, ctx.pos);
    let prior = txn.qsa_prior(layer)?;
    let mut prepared = diagnose(
        ForwardPhase::QsaIndex,
        layer.get(),
        pos,
        QsaIndexStage::prepare(
            QsaPrepareRequest { binding, layer, input: residual.ready(), pos, prior: &prior },
            txn,
            ctx.dense,
        ),
    )?;
    prepared.validate_origin(&binding.identity(), layer)?;
    prepared.identity().validate(token, pos, layer)?;
    let pending = prepared.take_pending()?;
    txn.stage_qsa(&prior, pending)?;
    Ok(prepared)
}

fn qsa_attention_indexed(
    ctx: &LayerCtx<'_, '_>,
    txn: &mut QwenStepTxn,
    layer: LayerId,
    residual: &GrRead<'_, '_>,
) -> Result<QsaReady> {
    let (binding, pos, dense_cache) = (ctx.binding, ctx.pos, ctx.dense);
    let prepared = qsa_prepare_and_stage(ctx, txn, layer, residual)?;
    let attention = diagnose(
        ForwardPhase::QsaAttention,
        layer.get(),
        pos,
        QsaAttentionStage::decode_with_scratch(
            binding,
            layer,
            prepared,
            txn,
            crate::qwen_forward::qsa_attention::attention_scratch::QsaScratchLoan {
                cache: dense_cache,
                scratch: dense_cache.and_then(DenseWeightCache::qsa_attention_workspace),
            },
        ),
    )?;
    Ok(attention)
}

fn ffn_half(
    ctx: &LayerCtx<'_, '_>,
    txn: &mut QwenStepTxn,
    layer: LayerId,
    injected: &InjectedResidual,
    moe_cache: Option<&mut MoeWeightCache<'_>>,
) -> Result<InjectedResidual> {
    let mut ffn = diagnose(
        ForwardPhase::GrFfn,
        layer.get(),
        ctx.pos,
        GrStage::read_ffn(ctx.binding, layer, injected, txn, ctx.dense),
    )?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if oracle_capture::enabled() {
        oracle_capture::stage_current("gr_ffn_mixed", ffn.ready().mixed())?;
        oracle_capture::stage_current("gr_ffn_inject", ffn.ready().oracle_inject())?;
    }
    let completed_result = moe_ffn_inject(ctx, txn, layer, &mut ffn, moe_cache);
    let completed = ffn.finish(completed_result)?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if oracle_capture::enabled() {
        oracle_capture::stage_current("residual_after_moe", completed.streams())?;
    }
    Ok(completed)
}

fn route_stage(
    ctx: &LayerCtx<'_, '_>,
    txn: &mut QwenStepTxn,
    layer: LayerId,
    ffn: &GrRead<'_, '_>,
) -> Result<crate::qwen_forward::moe_route::RoutedExperts> {
    let route = diagnose(
        ForwardPhase::MoeRoute,
        layer.get(),
        ctx.pos,
        MoeRouteStage::route_from_ffn(ctx.binding, layer, ffn.ready(), txn, ctx.dense),
    )?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if oracle_capture::enabled() {
        let ids = std::array::from_fn::<_, 10, _>(|i| route.experts()[i].get() as i32);
        let weights = std::array::from_fn::<_, 10, _>(|i| route.weights()[i].get());
        oracle_capture::stage_i32(layer.get() as i32, "router_ids", &ids)?;
        oracle_capture::stage_current("router_weights", &weights)?;
    }
    Ok(route)
}

fn moe_ffn_inject(
    ctx: &LayerCtx<'_, '_>,
    txn: &mut QwenStepTxn,
    layer: LayerId,
    ffn: &mut GrRead<'_, '_>,
    moe_cache: Option<&mut MoeWeightCache<'_>>,
) -> Result<InjectedResidual> {
    let (binding, token, pos) = (ctx.binding, ctx.token, ctx.pos);
    let route = route_stage(ctx, txn, layer, ffn)?;
    let experts = diagnose(
        ForwardPhase::MoeExpert,
        layer.get(),
        pos,
        MoeExpertStage::execute(binding, ExpertRowRequest { layer, route, input: ffn.ready() }, txn, moe_cache),
    )?;
    experts.validate_origin(&binding.identity())?;
    experts.identity().validate(token, pos, layer)?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if oracle_capture::enabled() {
        oracle_capture::stage_current("combined_output", experts.output())?;
    }
    diagnose(
        ForwardPhase::GrFfnInject,
        layer.get(),
        pos,
        GrStage::inject(binding, ffn, experts.output(), experts.identity(), txn),
    )
}

/// Publish the final residual: prefill-only finish or the output head plus `finish_forward`.
pub(super) fn finish_step(
    ctx: &LayerCtx<'_, '_>,
    txn: &mut QwenStepTxn,
    output: &OutputStage<'_, '_>,
    final_residual: &InjectedResidual,
    prefill_only: bool,
) -> Result<Option<TokenId>> {
    if prefill_only {
        txn.finish_prefill(final_residual)?;
        return Ok(None);
    }
    let logits = diagnose(
        ForwardPhase::Output,
        ctx.binding.layer_count().saturating_sub(1),
        ctx.pos,
        output.logits_cached(ctx.binding, final_residual, txn, ctx.dense),
    )?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    output.test_reset_replay_capture(&logits)?;
    Ok(Some(txn.finish_forward(logits)?))
}

/// Copy the pre-output four-stream residual for an explicit MTP caller.
pub(super) fn capture_streams(final_residual: &InjectedResidual) -> Result<Box<[f32]>> {
    let mut owned = Vec::new();
    owned.try_reserve_exact(10240).map_err(|_| Error::InputAllocation)?;
    owned.extend_from_slice(final_residual.streams());
    Ok(owned.into_boxed_slice())
}
