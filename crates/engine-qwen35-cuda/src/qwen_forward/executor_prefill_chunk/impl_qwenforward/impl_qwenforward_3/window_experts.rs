//! STRA-338 size: the expert execution and the batched FFN injection of one window of a prefill layer.

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::gr::GrBatchRow;
use crate::qwen_forward::moe_expert::ExpertReady;
use crate::qwen_forward::session::chunk::{ChunkFfnRow, PreparedLayerRow};

impl QwenForward {
    /// Test policy: the layer-0 rows are compared and the unpublished chunk is dropped before injection.
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn test_layer0_stop<'driver>(
        env: ChunkEnv<'_, '_, 'driver>,
        layer: LayerId,
        ffn_rows: &[ChunkFfnRow],
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
    ) -> Result<()> {
        if !matches!(env.policy, ChunkMoePolicy::Layer0Diagnostic) {
            return Ok(());
        }
        if layer.get() != 0 {
            return Err(Error::IdentityMismatch);
        }
        MoeExpertStage::test_layer0_same_rows(env.binding, layer, ffn_rows, chunk, moe_cache)?;
        // Actual unpublished chunk drops here, before FFN injection/MTP/head.
        Err(Error::Unsupported(Stage::Executor))
    }

    /// Runs the routed experts of the window and releases the native products, one expert result per FFN row.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_window_experts<'driver>(
        env: ChunkEnv<'_, '_, 'driver>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
        cancelled: &mut impl FnMut() -> bool,
        ffn_rows: &[ChunkFfnRow],
        #[cfg_attr(
            not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")),
            allow(unused_variables)
        )]
        native_moe: &mut Option<NativeMoe<'driver>>,
        (first, count): (usize, usize),
    ) -> Result<Vec<ExpertReady>> {
        let experts = chunk_diagnostic(
            "moe-experts",
            Some(layer.get()),
            first,
            count,
            Self::execute_window_experts(env, layer, chunk, moe_cache, cancelled, (ffn_rows, native_moe)),
        );
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let cleanup = native_moe.take().map_or(Ok(()), |products| products.release());
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let cleanup = Ok(());
        if cleanup.is_err() {
            moe_cache.note_transport_failure();
        }
        let experts = experts.and_then(|values| cleanup.map(|()| values))?;
        if experts.len() != ffn_rows.len() {
            return Err(Error::IdentityMismatch);
        }
        Ok(experts)
    }

    /// The expert program the policy selects: native prompt MMQ, scalar experts, or resident/retained MMQ.
    fn execute_window_experts<'driver>(
        env: ChunkEnv<'_, '_, 'driver>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
        cancelled: &mut impl FnMut() -> bool,
        #[cfg_attr(
            not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")),
            allow(unused_variables)
        )]
        (ffn_rows, native_moe): (&[ChunkFfnRow], &mut Option<NativeMoe<'driver>>),
    ) -> Result<Vec<ExpertReady>> {
        let binding = env.binding;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if env.native_prompt() {
            return MoeExpertStage::execute_chunk_mmq_native_prompt(
                binding,
                layer,
                ffn_rows,
                chunk,
                moe_cache,
                cancelled,
                native_moe.as_mut().ok_or(Error::IdentityMismatch)?,
                env.dense,
            );
        }
        match env.policy {
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            ChunkMoePolicy::Layer0Diagnostic => Err(Error::IdentityMismatch),
            ChunkMoePolicy::Native | ChunkMoePolicy::ExperimentalRetainedGr => {
                MoeExpertStage::execute_chunk(binding, layer, ffn_rows, chunk, moe_cache, cancelled)
            }
            ChunkMoePolicy::ExperimentalResidentMmq
            | ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr
            | ChunkMoePolicy::ExperimentalMtpVerification => {
                MoeExpertStage::execute_chunk_mmq(binding, layer, ffn_rows, chunk, moe_cache, cancelled)
            }
        }
    }

    /// Injects the experts into the window's FFN rows with one batched launch and completes the layer rows.
    pub(super) fn inject_window_ffn(
        env: ChunkEnv<'_, '_, '_>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, '_>,
        window_previous: &mut [Option<InjectedResidual>],
        cancelled: &mut impl FnMut() -> bool,
        (ffn_rows, experts): (Vec<ChunkFfnRow>, Vec<ExpertReady>),
        first: usize,
    ) -> Result<()> {
        let count = window_previous.len();
        let (batch_rows, proofs) = Self::prepare_injection_rows(env, layer, chunk, cancelled, (ffn_rows, experts))?;
        // Actual single CUDA launch over tightly packed token columns,
        // then only genuine finite FFN producers complete the rows.
        let completed = chunk_diagnostic(
            "gr-ffn-batch-inject",
            Some(layer.get()),
            first,
            count,
            chunk.batch_outputs(|context| GrStage::inject_batch(env.binding, context, batch_rows, env.dense)),
        )?;
        if completed.len() != proofs.len() {
            return Err(Error::IdentityMismatch);
        }
        for ((slot, proof), residual) in window_previous.iter_mut().zip(proofs).zip(completed) {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            *slot = Some(chunk.complete_layer_batch(proof, residual)?);
        }
        Ok(())
    }

    /// The batch row and the layer-row proof of every FFN row, in window order.
    fn prepare_injection_rows(
        env: ChunkEnv<'_, '_, '_>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, '_>,
        cancelled: &mut impl FnMut() -> bool,
        (ffn_rows, experts): (Vec<ChunkFfnRow>, Vec<ExpertReady>),
    ) -> Result<(Vec<GrBatchRow>, Vec<PreparedLayerRow>)> {
        let mut batch_rows = Vec::new();
        let mut proofs = Vec::new();
        batch_rows.try_reserve_exact(ffn_rows.len()).map_err(|_| Error::InputAllocation)?;
        proofs.try_reserve_exact(ffn_rows.len()).map_err(|_| Error::InputAllocation)?;
        for (local, (row, expert)) in ffn_rows.into_iter().zip(experts).enumerate() {
            let index = chunk.micro_row_index(local)?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let (prepared, proof) = chunk.prepare_ffn_injection(index, layer, row, env.binding, expert)?;
            batch_rows.push(prepared);
            proofs.push(proof);
        }
        Ok((batch_rows, proofs))
    }
}
