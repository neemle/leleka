//! STRA-338 size: the expert execution and the batched FFN injection of one window of a prefill layer.

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::gr::GrBatchRow;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use crate::qwen_forward::moe_expert::NativePromptFinish;
use crate::qwen_forward::moe_expert::{ChunkFfnLayer, ExpertReady};
use crate::qwen_forward::session::chunk::{ChunkFfnRow, FfnInjectionRow, PreparedLayerRow};

/// Releases the native MoE products of the window, if it had any.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn release_native_moe(native_moe: &mut Option<NativeMoe<'_>>) -> Result<()> {
    native_moe.take().map_or(Ok(()), |products| products.release())
}

#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
fn release_native_moe(_native_moe: &mut Option<NativeMoe<'_>>) -> Result<()> {
    Ok(())
}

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
    pub(super) fn run_window_experts<'driver>(
        env: ChunkEnv<'_, '_, 'driver>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        (moe_cache, cancelled): (&mut MoeWeightCache<'driver>, &mut impl FnMut() -> bool),
        (ffn_rows, native_moe): (&[ChunkFfnRow], &mut Option<NativeMoe<'driver>>),
        (first, count): (usize, usize),
    ) -> Result<Vec<ExpertReady>> {
        let ran = Self::execute_window_experts(env, layer, chunk, moe_cache, cancelled, (ffn_rows, &mut *native_moe));
        let experts = chunk_diagnostic("moe-experts", Some(layer.get()), first, count, ran);
        let cleanup = release_native_moe(native_moe);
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
        rows: (&[ChunkFfnRow], &mut Option<NativeMoe<'driver>>),
    ) -> Result<Vec<ExpertReady>> {
        let (binding, ffn_rows) = (env.binding, rows.0);
        if let Some(native) = Self::native_prompt_experts(env, layer, chunk, moe_cache, cancelled, rows) {
            return native;
        }
        match env.policy {
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            ChunkMoePolicy::Layer0Diagnostic => Err(Error::IdentityMismatch),
            ChunkMoePolicy::Native | ChunkMoePolicy::ExperimentalRetainedGr => {
                let ffn = ChunkFfnLayer { binding, layer, rows: ffn_rows };
                MoeExpertStage::execute_chunk(ffn, chunk, moe_cache, cancelled)
            }
            ChunkMoePolicy::ExperimentalResidentMmq
            | ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr
            | ChunkMoePolicy::ExperimentalMtpVerification => MoeExpertStage::execute_chunk_mmq(
                ChunkFfnLayer { binding, layer, rows: ffn_rows },
                chunk,
                moe_cache,
                cancelled,
            ),
        }
    }

    /// The native prompt MMQ over the retained micro products; `None` for every other policy.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn native_prompt_experts<'driver>(
        env: ChunkEnv<'_, '_, 'driver>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
        cancelled: &mut impl FnMut() -> bool,
        (ffn_rows, native_moe): (&[ChunkFfnRow], &mut Option<NativeMoe<'driver>>),
    ) -> Option<Result<Vec<ExpertReady>>> {
        if !env.native_prompt() {
            return None;
        }
        let products = native_moe.as_mut().ok_or(Error::IdentityMismatch);
        Some(products.and_then(|products| {
            let binding = env.binding;
            let ffn = ChunkFfnLayer { binding, layer, rows: ffn_rows };
            let finish = NativePromptFinish { products, dense: env.dense };
            MoeExpertStage::execute_chunk_mmq_native_prompt(ffn, chunk, moe_cache, cancelled, finish)
        }))
    }

    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn native_prompt_experts<'driver>(
        _env: ChunkEnv<'_, '_, 'driver>,
        _layer: LayerId,
        _chunk: &mut QwenChunkTxn<'_, 'driver>,
        _moe_cache: &mut MoeWeightCache<'driver>,
        _cancelled: &mut impl FnMut() -> bool,
        _rows: (&[ChunkFfnRow], &mut Option<NativeMoe<'driver>>),
    ) -> Option<Result<Vec<ExpertReady>>> {
        None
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
        let window = (first, window_previous.len());
        let (batch_rows, proofs) = Self::prepare_injection_rows(env, layer, chunk, cancelled, (ffn_rows, experts))?;
        let completed = Self::inject_batch_rows(env, layer, chunk, batch_rows, window)?;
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

    /// Actual single CUDA launch over tightly packed token columns,
    /// then only genuine finite FFN producers complete the rows.
    fn inject_batch_rows(
        env: ChunkEnv<'_, '_, '_>,
        layer: LayerId,
        chunk: &mut QwenChunkTxn<'_, '_>,
        batch_rows: Vec<GrBatchRow>,
        (first, count): (usize, usize),
    ) -> Result<Vec<InjectedResidual>> {
        let injected =
            chunk.batch_outputs(|context| GrStage::inject_batch(env.binding, context, batch_rows, env.dense));
        chunk_diagnostic("gr-ffn-batch-inject", Some(layer.get()), first, count, injected)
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
            let injection = FfnInjectionRow { row, expert };
            let (prepared, proof) = chunk.prepare_ffn_injection(index, layer, env.binding, injection)?;
            batch_rows.push(prepared);
            proofs.push(proof);
        }
        Ok((batch_rows, proofs))
    }
}
