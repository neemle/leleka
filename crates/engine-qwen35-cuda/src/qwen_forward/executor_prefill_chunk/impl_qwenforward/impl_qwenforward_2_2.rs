//! Moved out of the parent module by STRA-338: impl QwenForward (2).

#[allow(unused_imports)]
use super::*;

impl QwenForward {
    /// Explicit private composition using the owned IntegerIQ3 cache. Each
    /// outer256 layer uses <=64-row windows and existing retained GR transport;
    /// unsupported GU selects native whole-layer execution before any MMQ launch. Every actual outer row has
    /// completed all48 target layers before the one private draft branch is warmed and published with the target.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_chunk_native_integer_iq3_windowed256_retained_gr_joint<'driver>(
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
        if !moe_cache.requires_iq3_mmq_admission() {
            return Err(Error::IdentityMismatch);
        }
        let trace = AllocationTrace::begin(binding, session, moe_cache)?;
        let host_remaining = host_remaining.min(512 * 1024 * 1024);
        let inputs = Chunk { binding, tokens, known_next, output, kar_cache, dense_cache, host_remaining };
        let plan = Plan::new(ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr, true);
        let mut txn = Self::prefill_chunk_planned(inputs, session, moe_cache, &mut cancelled, plan)
            .inspect_err(|error| trace.report("prepare-target-chunk", tokens.len(), error))?;
        Self::ensure_live(&mut cancelled)?;
        let ready = draft
            .stage_owned_prefill_chunk(binding, &mut txn, moe_cache, &mut cancelled)
            .inspect_err(|error| trace.report("warm-draft-chunk", tokens.len(), error))?;
        Self::ensure_live(&mut cancelled)?;
        Ok(txn.publish_joint(ready)?.into_target_product())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn prepare_prefill_chunk_with_policy<'session, 'driver>(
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
        policy: ChunkMoePolicy,
    ) -> Result<QwenChunkTxn<'session, 'driver>> {
        Self::prepare_prefill_chunk_with_policy_windowed(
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
            policy,
            false,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            None,
        )
    }
}
