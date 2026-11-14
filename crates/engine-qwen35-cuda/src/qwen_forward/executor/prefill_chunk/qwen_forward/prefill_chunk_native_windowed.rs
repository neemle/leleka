//! Entry point of `QwenForward` for the native IntegerIQ3 prefill chunk: outer256 layers run in windows of at most 64
//! rows over the retained-GR transport; the draft is warmed and published with the target only after all 48 layers
//! completed.

use super::{
    AllocationTrace, ChunkMoePolicy, Error, MoeWeightCache, PrefillChunkInputs, PrefillChunkPlan, QwenChunkTxn,
    QwenForward, QwenSession, Result, TargetStepProduct,
};

impl QwenForward {
    /// Explicit private composition using the owned IntegerIQ3 cache. Each
    /// outer256 layer uses <=64-row windows and existing retained GR transport;
    /// unsupported GU selects native whole-layer execution before any MMQ launch. Every actual outer row has
    /// completed all48 target layers before the one private draft branch is warmed and published with the target.
    pub(crate) fn prefill_chunk_native_integer_iq3_windowed256_retained_gr_joint<'driver>(
        inputs: PrefillChunkInputs<'_, '_, '_, '_, '_>,
        session: &mut QwenSession<'driver>,
        draft: &mut crate::qwen_forward::mtp_decode::MtpDecoder,
        moe_cache: &mut MoeWeightCache<'driver>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        if !moe_cache.requires_iq3_mmq_admission() {
            return Err(Error::IdentityMismatch);
        }
        let (binding, rows) = (inputs.binding, inputs.tokens.len());
        let trace = AllocationTrace::begin(binding, session, moe_cache)?;
        let host_remaining = inputs.host_remaining.min(512 * 1024 * 1024);
        let inputs = PrefillChunkInputs { host_remaining, ..inputs };
        let plan = PrefillChunkPlan::new(ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr, true);
        let mut txn = Self::prefill_chunk_planned(inputs, session, moe_cache, &mut cancelled, plan)
            .inspect_err(|error| trace.report("prepare-target-chunk", rows, error))?;
        Self::ensure_live(&mut cancelled)?;
        let ready = draft
            .stage_owned_prefill_chunk(binding, &mut txn, moe_cache, &mut cancelled)
            .inspect_err(|error| trace.report("warm-draft-chunk", rows, error))?;
        Self::ensure_live(&mut cancelled)?;
        Ok(txn.publish_joint(ready)?.into_target_product())
    }

    pub(in super::super) fn prepare_prefill_chunk_with_policy<'session, 'driver>(
        inputs: PrefillChunkInputs<'_, '_, '_, '_, '_>,
        session: &'session mut QwenSession<'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
        cancelled: impl FnMut() -> bool,
        policy: ChunkMoePolicy,
    ) -> Result<QwenChunkTxn<'session, 'driver>> {
        Self::prefill_chunk_planned(inputs, session, moe_cache, cancelled, PrefillChunkPlan::new(policy, false))
    }
}
