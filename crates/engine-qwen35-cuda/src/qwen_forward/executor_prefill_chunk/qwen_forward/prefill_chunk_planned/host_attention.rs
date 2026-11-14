//! STRA-338 size: the host GDN and QSA attention stages of one prefill row, shared by the FFN-row and micro-FFN paths.

use super::{
    DenseWeightCache, ForwardPhase, GdnStage, LayerId, ModelBinding, Position, QsaAttentionStage, QsaIndexStage,
    QwenForward, QwenStepTxn, Result, TokenId, diagnose,
};
use crate::qwen_forward::gdn::{GdnLayerInput, GdnReady};
use crate::qwen_forward::gr::DetachedGrRead;
use crate::qwen_forward::q6_attention_columns::ProjectionRow;
use crate::qwen_forward::qsa_attention::QsaReady;
use crate::qwen_forward::qsa_index::{QsaPrepareRequest, QsaPrepared};

/// The binding and the dense cache the host attention stages read.
type HostCtx<'a, 'ctx> = (&'a ModelBinding, &'a DenseWeightCache<'ctx>);

impl QwenForward {
    /// The GDN step of the row on the host stages, validated and staged into the transaction.
    pub(in crate::qwen_forward) fn gdn_host_attention<'ctx, 'driver>(
        (binding, dense): HostCtx<'_, 'ctx>,
        layer: LayerId,
        (token, pos): (TokenId, Position),
        (txn, residual): (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
        projection: Option<&mut ProjectionRow<'_, 'ctx>>,
    ) -> Result<GdnReady> {
        let prior = txn.gdn_prior(layer)?;
        let layer_input = GdnLayerInput { binding, layer, input: residual.ready() };
        let mut attention = diagnose(
            ForwardPhase::Gdn,
            layer.get(),
            pos,
            if let Some(projection) = projection {
                GdnStage::step_projected(layer_input, &prior, txn, dense, projection)
            } else {
                GdnStage::step(layer_input, &prior, txn, Some(dense))
            },
        )?;
        attention.validate_origin(&binding.identity())?;
        attention.identity().validate(token, pos, layer)?;
        let pending = attention.take_pending()?;
        txn.stage_gdn(&prior, pending)?;
        Ok(attention)
    }

    /// The QSA attention of the row: native decode when the cache has it, the indexed scratch decode otherwise.
    pub(in crate::qwen_forward) fn qsa_host_attention<'ctx, 'driver>(
        ctx: HostCtx<'_, 'ctx>,
        layer: LayerId,
        (token, pos): (TokenId, Position),
        (txn, residual): (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
        projected: &mut Vec<ProjectionRow<'_, 'ctx>>,
    ) -> Result<QsaReady> {
        let attention = match Self::qsa_native_decode(ctx, layer, pos, (&mut *txn, residual))? {
            Some(completed) => completed,
            None => Self::qsa_indexed_attention(ctx, layer, (token, pos), (txn, residual), projected)?,
        };
        attention.validate_origin(&ctx.0.identity(), layer)?;
        attention.identity().validate(token, pos, layer)?;
        Ok(attention)
    }

    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn qsa_native_decode<'ctx, 'driver>(
        (binding, dense): HostCtx<'_, 'ctx>,
        layer: LayerId,
        pos: Position,
        (txn, residual): (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
    ) -> Result<Option<QsaReady>> {
        dense
            .has_native_qsa()
            .then_some(dense)
            .map(|cache| {
                diagnose(
                    ForwardPhase::QsaAttention,
                    layer.get(),
                    pos,
                    QsaAttentionStage::decode_native(binding, layer, residual.ready(), txn, cache),
                )
            })
            .transpose()
    }

    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn qsa_native_decode<'ctx, 'driver>(
        _ctx: HostCtx<'_, 'ctx>,
        _layer: LayerId,
        _pos: Position,
        _rows: (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
    ) -> Result<Option<QsaReady>> {
        Ok(None)
    }

    fn qsa_indexed_attention<'ctx, 'driver>(
        ctx: HostCtx<'_, 'ctx>,
        layer: LayerId,
        (token, pos): (TokenId, Position),
        (txn, residual): (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
        projected: &mut Vec<ProjectionRow<'_, 'ctx>>,
    ) -> Result<QsaReady> {
        let (binding, dense) = ctx;
        let prepared = Self::qsa_stage_index(ctx, layer, (token, pos), (&mut *txn, residual), projected)?;
        diagnose(
            ForwardPhase::QsaAttention,
            layer.get(),
            pos,
            QsaAttentionStage::decode_with_scratch(
                binding,
                layer,
                prepared,
                txn,
                crate::qwen_forward::qsa_attention::attention_scratch::QsaScratchLoan {
                    cache: Some(dense),
                    scratch: dense.qsa_attention_workspace(),
                },
            ),
        )
    }

    /// The projected index of the row, validated and staged into the transaction.
    fn qsa_stage_index<'ctx, 'driver>(
        (binding, dense): HostCtx<'_, 'ctx>,
        layer: LayerId,
        (token, pos): (TokenId, Position),
        (txn, residual): (&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead),
        projected: &mut Vec<ProjectionRow<'_, 'ctx>>,
    ) -> Result<QsaPrepared> {
        let prior = txn.qsa_prior(layer)?;
        let request = QsaPrepareRequest { binding, layer, input: residual.ready(), pos, prior: &prior };
        let mut prepared = diagnose(
            ForwardPhase::QsaIndex,
            layer.get(),
            pos,
            QsaIndexStage::prepare_projected(request, txn, dense, projected),
        )?;
        prepared.validate_origin(&binding.identity(), layer)?;
        prepared.identity().validate(token, pos, layer)?;
        txn.stage_qsa(&prior, prepared.take_pending()?)?;
        Ok(prepared)
    }
}
