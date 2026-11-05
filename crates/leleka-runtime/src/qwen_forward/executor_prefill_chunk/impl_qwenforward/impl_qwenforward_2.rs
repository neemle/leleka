//! Moved out of the parent module by STRA-338: impl QwenForward.

#[allow(unused_imports)]
use super::*;



impl QwenForward {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn test_chunk_on_loaded<'driver>(
        binding: &ModelBinding,
        session: &mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        kar: &mut KarPleCache<'_>,
        moe: &mut MoeWeightCache<'driver>,
        dense: &DenseWeightCache<'_>,
    ) {
        check_chunk_on_loaded(binding, session, output, kar, moe, dense);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_chunk_mmq_joint<'driver>(
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        session: &mut QwenSession<'driver>,
        draft: &mut crate::qwen_forward::mtp_decode::MtpDecoder,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        host_remaining: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let mut txn = Self::prepare_prefill_chunk_with_policy(
            binding,
            tokens,
            known_next,
            session,
            output,
            kar_cache,
            moe_cache,
            dense_cache,
            host_remaining,
            &mut cancelled,
            ChunkMoePolicy::ExperimentalResidentMmq,
        )?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let ready = draft.stage_prefill_chunk(binding, &mut txn, moe_cache, &mut cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        Ok(txn.publish_joint(ready)?.into_target_product())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_chunk_cached_joint<'driver>(
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        session: &mut QwenSession<'driver>,
        draft: &mut super::super::super::super::mtp_decode::MtpDecoder,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        host_remaining: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let mut txn = Self::prepare_prefill_chunk_cached(
            binding,
            tokens,
            known_next,
            session,
            output,
            kar_cache,
            moe_cache,
            dense_cache,
            host_remaining,
            &mut cancelled,
        )?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let ready: super::super::super::super::mtp_decode::ReadyMtpChunk<'_, '_> =
            draft.stage_prefill_chunk(binding, &mut txn, moe_cache, &mut cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        Ok(txn.publish_joint(ready)?.into_target_product())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn prepare_prefill_chunk_cached<'session, 'driver>(
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        session: &'session mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        host_remaining: usize,
        cancelled: impl FnMut() -> bool,
    ) -> Result<QwenChunkTxn<'session, 'driver>> {
        Self::prepare_prefill_chunk_with_policy(
            binding,
            tokens,
            known_next,
            session,
            output,
            kar_cache,
            moe_cache,
            dense_cache,
            host_remaining,
            cancelled,
            ChunkMoePolicy::Native,
        )
    }
    /// Explicit private outer256 experiment. Only the original native MoE
    /// arithmetic is selected here; existing normal serving stays outer64.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn prefill_chunk_windowed256_joint<'driver>(
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        session: &mut QwenSession<'driver>,
        draft: &mut super::super::super::super::mtp_decode::MtpDecoder,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        host_remaining: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let mut txn = Self::prepare_prefill_chunk_with_policy_windowed(
            binding,
            tokens,
            known_next,
            session,
            output,
            kar_cache,
            moe_cache,
            dense_cache,
            host_remaining.min(512 * 1024 * 1024),
            &mut cancelled,
            ChunkMoePolicy::Native,
            true,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            None,
        )?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        // Every actual outer row has completed all48 target layers. Only now
        // warm the one private draft branch and publish target+draft together.
        let ready = draft.stage_prefill_chunk(binding, &mut txn, moe_cache, &mut cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        Ok(txn.publish_joint(ready)?.into_target_product())
    }

    /// Explicit private outer256 with retainedGR transport; Native MoE
    /// arithmetic stays unchanged and normal serving stays outer64.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_chunk_windowed256_retained_gr_joint<'driver>(
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        session: &mut QwenSession<'driver>,
        draft: &mut super::super::super::super::mtp_decode::MtpDecoder,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        host_remaining: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let mut txn = Self::prepare_prefill_chunk_with_policy_windowed(
            binding,
            tokens,
            known_next,
            session,
            output,
            kar_cache,
            moe_cache,
            dense_cache,
            host_remaining.min(512 * 1024 * 1024),
            &mut cancelled,
            ChunkMoePolicy::ExperimentalRetainedGr,
            true,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            None,
        )?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        // Every actual outer row has completed all48 target layers. Only now
        // warm the one private draft branch and publish target+draft together.
        let ready = draft.stage_prefill_chunk(binding, &mut txn, moe_cache, &mut cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        Ok(txn.publish_joint(ready)?.into_target_product())
    }
}
