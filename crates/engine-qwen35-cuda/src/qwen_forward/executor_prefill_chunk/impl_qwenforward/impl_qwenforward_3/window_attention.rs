//! STRA-338 size: the attention reads of one window of a prefill layer.

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::session::chunk::ChunkAttentionRow;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use crate::qwen_forward::{
    gr::{DetachedGrRead, GrMicroInput},
    input::PleMicroBatchReady,
};

/// The attention rows of a window and, on the micro path, the retained GR bank that produced them.
type WindowAttention<'ctx> = (Vec<ChunkAttentionRow>, Option<MicroBank<'ctx>>);

impl QwenForward {
    /// Reads the attention of rows `first..end` of the layer: one micro read of the retained GR bank when the policy
    /// uses micro GR, otherwise one causal column per row.
    pub(super) fn read_window_attention<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        previous: &[Option<InjectedResidual>],
        #[cfg_attr(
            not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")),
            allow(unused_variables)
        )]
        moe_cache: &mut MoeWeightCache<'driver>,
        cancelled: &mut impl FnMut() -> bool,
        (first, end): (usize, usize),
    ) -> Result<WindowAttention<'ctx>> {
        let mut attention = Vec::new();
        attention.try_reserve_exact(end - first).map_err(|_| Error::InputAllocation)?;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if env.micro_gr {
            return Self::read_micro_attention(env, layer, chunk, previous, moe_cache, cancelled, (first, end));
        }
        if !env.micro_gr {
            Self::read_causal_attention(env, layer, chunk, &previous[first..end], cancelled, &mut attention)?;
        }
        Ok((attention, None))
    }

    /// One micro read of the whole window (the layer-one PLE batch first), coupled to the retained GR bank.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn read_micro_attention<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        previous: &[Option<InjectedResidual>],
        moe_cache: &mut MoeWeightCache<'driver>,
        cancelled: &mut impl FnMut() -> bool,
        (first, end): (usize, usize),
    ) -> Result<WindowAttention<'ctx>> {
        let count = end - first;
        let mut gr_micro_bank = None;
        let mut ple_micro = Self::apply_window_ple(env, layer, chunk, previous, cancelled)?;
        let retained_bytes = count.checked_mul(227888).ok_or(Error::Overflow)?;
        moe_cache.reserve_mmq_transient(env.binding, env.context, retained_bytes)?;
        let attention = chunk_diagnostic(
            "attention-micro-read",
            Some(layer.get()),
            first,
            count,
            Self::read_micro_rows(env, layer, chunk, (previous, ple_micro.as_mut()), (cancelled, &mut gr_micro_bank)),
        )?;
        if let Some(batch) = ple_micro.take()
            && !batch.is_consumed()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok((attention, gr_micro_bank))
    }

    /// The rows' GR inputs are prepared one by one, then the retained GR bank reads them all at once.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn read_micro_rows<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        (previous, mut ple_micro): (&[Option<InjectedResidual>], Option<&mut PleMicroBatchReady<'ctx>>),
        (cancelled, bank_out): (&mut impl FnMut() -> bool, &mut Option<MicroBank<'ctx>>),
    ) -> Result<Vec<ChunkAttentionRow>> {
        #[cfg(test)]
        let closed_end = chunk.test_window_journal().last().map(|(_, _, end)| *end);
        chunk.read_attention_micro(
            layer,
            |index, txn| {
                #[cfg(test)]
                Self::test_cancel_micro_row(env, layer, index, txn, closed_end)?;
                if cancelled() {
                    return Err(Error::Unsupported(Stage::Executor));
                }
                let prior = previous[index].as_ref();
                let entry = LayerEntry { layer, previous: prior };
                prepare_layer_attention_micro(env.binding, entry, txn, env.dense, ple_micro.as_deref_mut())
            },
            |inputs| {
                let (bank, rows) = Self::read_micro_bank(env, inputs)?;
                *bank_out = Some(bank);
                Ok(rows)
            },
        )
    }

    /// The native or the plain micro GR attention read, split into the retained bank and the detached rows.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn read_micro_bank<'ctx>(
        env: ChunkEnv<'_, 'ctx, '_>,
        inputs: Vec<GrMicroInput>,
    ) -> Result<(MicroBank<'ctx>, Vec<DetachedGrRead>)> {
        let completed = if env.native_prompt() {
            GrStage::read_micro_attention_native(env.binding, env.context, inputs, env.dense)?
        } else {
            GrStage::read_micro_attention(env.binding, env.context, inputs, env.dense)?
        };
        Ok(completed.into_parts())
    }

    /// The layer-one PLE of the whole window, applied once through the native cached path.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn apply_window_ple<'ctx, 'driver>(
        env: ChunkEnv<'_, 'ctx, 'driver>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        previous: &[Option<InjectedResidual>],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Option<crate::qwen_forward::input::PleMicroBatchReady<'ctx>>> {
        if !(env.native_prompt() && layer.get() == 1) {
            return Ok(None);
        }
        let (prior, inputs) = chunk.prepare_ple_micro_inputs(layer, |index, txn| {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            InputStage::prepare_ple_micro_input(
                env.binding,
                previous[index].as_ref().ok_or(Error::IdentityMismatch)?,
                txn,
            )
        })?;
        Ok(Some(InputStage::apply_ple_micro_cached(env.binding, env.context, prior, inputs, env.dense)?))
    }

    /// One causal attention column per row of the window; `window_previous` holds the rows' previous residuals.
    fn read_causal_attention(
        env: ChunkEnv<'_, '_, '_>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, '_>,
        window_previous: &[Option<InjectedResidual>],
        cancelled: &mut impl FnMut() -> bool,
        attention: &mut Vec<ChunkAttentionRow>,
    ) -> Result<()> {
        for (local, prior) in window_previous.iter().enumerate() {
            let index = chunk.micro_row_index(local)?;
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            Self::test_cancel_causal_row(env, layer, chunk, index)?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            attention.push(chunk_diagnostic(
                "attention-read",
                Some(layer.get()),
                index,
                1,
                chunk.read_attention_column(index, layer, |txn| {
                    let read = read_layer_attention(env.binding, layer, prior.as_ref(), txn, Some(env.dense))?;
                    GrStage::detach_attention(env.binding, read, txn)
                }),
            )?);
        }
        Ok(())
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn test_cancel_micro_row(
        env: ChunkEnv<'_, '_, '_>,
        layer: LayerId,
        index: usize,
        txn: &QwenStepTxn<'_, '_>,
        closed_end: Option<usize>,
    ) -> Result<()> {
        if let Some(window_numeric::BoundaryPlan::CancelFirstLayerAt193 { observed, cancelled: latch }) = env.boundary
            && layer.get() == 0
            && index == 193
        {
            if txn.position().get() != 193 {
                return Err(Error::IdentityMismatch);
            }
            observed.set(Some((index, closed_end.ok_or(Error::IdentityMismatch)?)));
            latch.set(true);
        }
        Ok(())
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn test_cancel_causal_row(
        env: ChunkEnv<'_, '_, '_>,
        layer: LayerId,
        chunk: &QwenChunkTxn<'_, '_>,
        index: usize,
    ) -> Result<()> {
        if let Some(window_numeric::BoundaryPlan::CancelFirstLayerAt193 { observed, cancelled: latch }) = env.boundary
            && layer.get() == 0
            && index == 193
        {
            let (_, position) = chunk.row_ids(index)?;
            if position.get() != 193 {
                return Err(Error::IdentityMismatch);
            }
            let closed_end = chunk.test_window_journal().last().map(|(_, _, end)| *end);
            observed.set(Some((index, closed_end.ok_or(Error::IdentityMismatch)?)));
            // Set only at the genuine global row. The unchanged
            // cancellation callback/fence below performs refusal.
            latch.set(true);
        }
        Ok(())
    }
}
