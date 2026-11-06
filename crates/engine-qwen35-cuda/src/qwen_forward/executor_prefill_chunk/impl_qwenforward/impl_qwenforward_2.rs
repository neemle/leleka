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
        cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let inputs = Chunk { binding, tokens, known_next, output, kar_cache, dense_cache, host_remaining };
        let plan = Plan::new(ChunkMoePolicy::ExperimentalResidentMmq, false);
        Self::joint_chunk(inputs, session, (draft, moe_cache), cancelled, plan)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_chunk_cached_joint<'driver>(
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
        cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let inputs = Chunk { binding, tokens, known_next, output, kar_cache, dense_cache, host_remaining };
        Self::joint_chunk(inputs, session, (draft, moe_cache), cancelled, Plan::new(ChunkMoePolicy::Native, false))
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
        draft: &mut crate::qwen_forward::mtp_decode::MtpDecoder,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        host_remaining: usize,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let host_remaining = host_remaining.min(512 * 1024 * 1024);
        let inputs = Chunk { binding, tokens, known_next, output, kar_cache, dense_cache, host_remaining };
        Self::joint_chunk(inputs, session, (draft, moe_cache), cancelled, Plan::new(ChunkMoePolicy::Native, true))
    }

    /// Explicit private outer256 with retainedGR transport; Native MoE
    /// arithmetic stays unchanged and normal serving stays outer64.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_chunk_windowed256_retained_gr_joint<'driver>(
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
        cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let host_remaining = host_remaining.min(512 * 1024 * 1024);
        let inputs = Chunk { binding, tokens, known_next, output, kar_cache, dense_cache, host_remaining };
        let plan = Plan::new(ChunkMoePolicy::ExperimentalRetainedGr, true);
        Self::joint_chunk(inputs, session, (draft, moe_cache), cancelled, plan)
    }
}
