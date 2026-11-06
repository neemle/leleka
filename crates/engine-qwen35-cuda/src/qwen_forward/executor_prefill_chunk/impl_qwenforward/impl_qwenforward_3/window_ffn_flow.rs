//! STRA-338 size: the host stages of one prefill row (GDN or QSA attention, GR injection, FFN read, routing).

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::gdn::GdnReady;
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
                let attention = Self::gdn_host_attention(env, layer, ids, (txn, residual), projected.first_mut())?;
                let (output, identity) = (attention.output(), attention.identity());
                read_chunk_attention_ffn(env.binding, residual, output, identity, txn, env.dense, true)
            }
            BoundLayerKind::Qsa => {
                let attention = Self::qsa_host_attention(env, layer, ids, (txn, residual), projected)?;
                let (output, identity) = (attention.output(), attention.identity());
                read_chunk_attention_ffn(env.binding, residual, output, identity, txn, env.dense, true)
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
        let inject = |txn: &mut QwenStepTxn<'_, 'driver>, output: &[f32], identity| {
            diagnose(
                ForwardPhase::GrAttentionInject,
                layer.get(),
                ids.1,
                GrStage::inject_detached(env.binding, residual, output, identity, txn),
            )
        };
        match kind {
            BoundLayerKind::Gdn => {
                let attention = Self::gdn_host_attention(env, layer, ids, (txn, residual), projected.first_mut())?;
                inject(txn, attention.output(), attention.identity())
            }
            BoundLayerKind::Qsa => {
                let attention = Self::qsa_host_attention(env, layer, ids, (txn, residual), projected)?;
                inject(txn, attention.output(), attention.identity())
            }
        }
    }

    /// The GDN step of the row on the host stages, validated and staged into the transaction.
    fn gdn_host_attention<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        layer: LayerId,
        (token, pos): (TokenId, Position),
        (txn, residual): (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
        projection: Option<&mut ProjectionRow<'_, 'ctx>>,
    ) -> Result<GdnReady> {
        let binding = env.binding;
        let prior = txn.gdn_prior(layer)?;
        let mut attention = diagnose(
            ForwardPhase::Gdn,
            layer.get(),
            pos,
            if let Some(projection) = projection {
                GdnStage::step_projected(binding, layer, residual.ready(), &prior, txn, env.dense, projection)
            } else {
                GdnStage::step(binding, layer, residual.ready(), &prior, txn, Some(env.dense))
            },
        )?;
        attention.validate_origin(&binding.identity())?;
        attention.identity().validate(token, pos, layer)?;
        let pending = attention.take_pending()?;
        txn.stage_gdn(&prior, pending)?;
        Ok(attention)
    }

    /// The QSA attention of the row: native decode when the cache has it, the indexed scratch decode otherwise.
    fn qsa_host_attention<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        layer: LayerId,
        (token, pos): (TokenId, Position),
        (txn, residual): (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
        projected: &mut Vec<ProjectionRow<'_, 'ctx>>,
    ) -> Result<QsaReady> {
        let binding = env.binding;
        let attention = {
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            let native = env
                .dense
                .has_native_qsa()
                .then_some(env.dense)
                .map(|cache| {
                    diagnose(
                        ForwardPhase::QsaAttention,
                        layer.get(),
                        pos,
                        QsaAttentionStage::decode_native(binding, layer, residual.ready(), txn, cache),
                    )
                })
                .transpose()?;
            #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
            let native = None;
            if let Some(completed) = native {
                completed
            } else {
                Self::qsa_indexed_attention(env, layer, (token, pos), (txn, residual), projected)?
            }
        };
        attention.validate_origin(&binding.identity(), layer)?;
        attention.identity().validate(token, pos, layer)?;
        Ok(attention)
    }

    fn qsa_indexed_attention<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        layer: LayerId,
        (token, pos): (TokenId, Position),
        (txn, residual): (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
        projected: &mut Vec<ProjectionRow<'_, 'ctx>>,
    ) -> Result<QsaReady> {
        let (binding, dense) = (env.binding, env.dense);
        let prior = txn.qsa_prior(layer)?;
        let mut prepared = diagnose(
            ForwardPhase::QsaIndex,
            layer.get(),
            pos,
            QsaIndexStage::prepare_projected(binding, layer, residual.ready(), pos, &prior, txn, dense, projected),
        )?;
        prepared.validate_origin(&binding.identity(), layer)?;
        prepared.identity().validate(token, pos, layer)?;
        let pending = prepared.take_pending()?;
        txn.stage_qsa(&prior, pending)?;
        diagnose(
            ForwardPhase::QsaAttention,
            layer.get(),
            pos,
            QsaAttentionStage::decode_with_scratch(
                binding,
                layer,
                prepared,
                txn,
                Some(dense),
                dense.qsa_attention_workspace(),
            ),
        )
    }
}
