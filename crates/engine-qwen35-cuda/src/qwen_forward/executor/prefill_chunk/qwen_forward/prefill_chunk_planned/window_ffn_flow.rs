//! STRA-338 size: the host stages of one prefill row (GDN or QSA attention, GR injection, FFN read, routing).

use super::{
    AttentionHandoff, BoundLayerKind, ChunkEnv, ChunkMoePolicy, ForwardPhase, GrStage, InjectedResidual, LayerId,
    MoeExpertStage, MoeRouteStage, Position, QwenForward, QwenStepTxn, Result, TokenId, diagnose,
    read_chunk_attention_ffn,
};
use crate::qwen_forward::contract::TokenLayer;
use crate::qwen_forward::gr::{DetachedGrRead, GrRead};
use crate::qwen_forward::moe_expert::PreparedMoeRow;
use crate::qwen_forward::q6_attention_columns::ProjectionRow;
use crate::qwen_forward::qsa_attention::QsaReady;

impl QwenForward {
    /// Attention, FFN read and routing of one row on the host stages; the policy selects the retained GR flow or the
    /// detached injection flow.
    pub(super) fn host_row<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        (layer, kind): (LayerId, BoundLayerKind),
        ids: (TokenId, Position),
        (txn, residual): (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
        projected: &mut Vec<ProjectionRow<'_, 'ctx>>,
    ) -> Result<PreparedMoeRow> {
        let ffn = if matches!(
            env.policy,
            ChunkMoePolicy::ExperimentalRetainedGr
                | ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr
                | ChunkMoePolicy::ExperimentalMtpVerification
        ) {
            Self::retained_ffn(env, (layer, kind), ids, (txn, residual), projected)?
        } else {
            Self::injected_ffn(env, (layer, kind), ids, (txn, residual), projected)?
        };
        let route = diagnose(
            ForwardPhase::MoeRoute,
            layer.get(),
            ids.1,
            MoeRouteStage::route_from_ffn(env.binding, layer, ffn.ready(), txn, Some(env.dense)),
        )?;
        MoeExpertStage::prepare_chunk_row(env.binding, layer, ffn, route, txn)
    }

    /// The attention output is injected into the retained GR owner, which then reads the FFN.
    fn retained_ffn<'a, 'ctx, 'driver>(
        env: ChunkEnv<'a, 'ctx, 'driver>,
        (layer, kind): (LayerId, BoundLayerKind),
        ids: (TokenId, Position),
        (txn, residual): (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
        projected: &mut Vec<ProjectionRow<'_, 'ctx>>,
    ) -> Result<GrRead<'a, 'ctx>> {
        match kind {
            BoundLayerKind::Gdn => {
                let attention = Self::gdn_host_attention(
                    (env.binding, env.dense),
                    layer,
                    ids,
                    (txn, residual),
                    projected.first_mut(),
                )?;
                let handoff = AttentionHandoff::new(residual, attention.output(), attention.identity());
                read_chunk_attention_ffn(env.binding, handoff, txn, env.dense, true)
            }
            BoundLayerKind::Qsa => {
                let attention =
                    Self::qsa_host_attention((env.binding, env.dense), layer, ids, (txn, residual), projected)?;
                let handoff = AttentionHandoff::new(residual, attention.output(), attention.identity());
                read_chunk_attention_ffn(env.binding, handoff, txn, env.dense, true)
            }
        }
    }

    /// The attention output is injected detached, the residual finishes with that result, then the FFN is read.
    fn injected_ffn<'a, 'ctx, 'driver>(
        env: ChunkEnv<'a, 'ctx, 'driver>,
        (layer, kind): (LayerId, BoundLayerKind),
        ids: (TokenId, Position),
        (txn, residual): (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
        projected: &mut Vec<ProjectionRow<'_, 'ctx>>,
    ) -> Result<GrRead<'a, 'ctx>> {
        let injected_result = Self::inject_attention(env, (layer, kind), ids, (txn, residual), projected);
        let injected = residual.finish(injected_result)?;
        diagnose(
            ForwardPhase::GrFfn,
            layer.get(),
            ids.1,
            GrStage::read_ffn(env.binding, layer, &injected, txn, Some(env.dense)),
        )
    }

    fn inject_attention<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        (layer, kind): (LayerId, BoundLayerKind),
        ids: (TokenId, Position),
        (txn, residual): (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
        projected: &mut Vec<ProjectionRow<'_, 'ctx>>,
    ) -> Result<InjectedResidual> {
        let ctx = (env.binding, env.dense);
        match kind {
            BoundLayerKind::Gdn => {
                let attention = Self::gdn_host_attention(ctx, layer, ids, (txn, residual), projected.first_mut())?;
                Self::inject_output(env, (layer, ids.1), (txn, residual), (attention.output(), attention.identity()))
            }
            BoundLayerKind::Qsa => {
                let attention = Self::qsa_host_attention(ctx, layer, ids, (txn, residual), projected)?;
                Self::inject_output(env, (layer, ids.1), (txn, residual), (attention.output(), attention.identity()))
            }
        }
    }

    /// Injects the attention output into the detached residual.
    fn inject_output(
        env: ChunkEnv<'_, '_, '_>,
        (layer, pos): (LayerId, Position),
        (txn, residual): (&mut QwenStepTxn<'_, '_>, &DetachedGrRead),
        (output, identity): (&[f32], TokenLayer),
    ) -> Result<InjectedResidual> {
        let injected = GrStage::inject_detached(env.binding, residual, output, identity, txn);
        diagnose(ForwardPhase::GrAttentionInject, layer.get(), pos, injected)
    }
}
