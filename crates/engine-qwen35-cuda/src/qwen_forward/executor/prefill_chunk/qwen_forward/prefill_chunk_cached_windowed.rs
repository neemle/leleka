//! Entry points of `QwenForward` for the cached prefill chunk: MMQ joint, cached joint and the private outer256
//! windowed experiments (plain and retained-GR transport). Normal serving stays on outer64 with the host transport.

#[cfg(all(test, target_arch = "x86_64"))]
use super::check_chunk_on_loaded;
use super::{
    ChunkMoePolicy, MoeWeightCache, PrefillChunkInputs, PrefillChunkPlan, QwenChunkTxn, QwenForward, QwenSession,
    Result, TargetStepProduct,
};
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use crate::qwen_forward::loaded_target_owners::LoadedTargetOwners;

impl QwenForward {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn test_chunk_on_loaded(owners: LoadedTargetOwners<'_, '_, '_, '_, '_, '_>) {
        check_chunk_on_loaded(owners);
    }

    pub(crate) fn prefill_chunk_mmq_joint<'driver>(
        inputs: PrefillChunkInputs<'_, '_, '_, '_, '_>,
        session: &mut QwenSession<'driver>,
        draft: &mut crate::qwen_forward::mtp_decode::MtpDecoder,
        moe_cache: &mut MoeWeightCache<'driver>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let plan = PrefillChunkPlan::new(ChunkMoePolicy::ExperimentalResidentMmq, false);
        Self::joint_chunk(inputs, session, (draft, moe_cache), cancelled, plan)
    }
    pub(crate) fn prefill_chunk_cached_joint<'driver>(
        inputs: PrefillChunkInputs<'_, '_, '_, '_, '_>,
        session: &mut QwenSession<'driver>,
        draft: &mut crate::qwen_forward::mtp_decode::MtpDecoder,
        moe_cache: &mut MoeWeightCache<'driver>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let plan = PrefillChunkPlan::new(ChunkMoePolicy::Native, false);
        Self::joint_chunk(inputs, session, (draft, moe_cache), cancelled, plan)
    }

    pub(in crate::qwen_forward) fn prepare_prefill_chunk_cached<'session, 'driver>(
        inputs: PrefillChunkInputs<'_, '_, '_, '_, '_>,
        session: &'session mut QwenSession<'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<QwenChunkTxn<'session, 'driver>> {
        Self::prepare_prefill_chunk_with_policy(inputs, session, moe_cache, cancelled, ChunkMoePolicy::Native)
    }
    /// Explicit private outer256 experiment. Only the original native MoE
    /// arithmetic is selected here; existing normal serving stays outer64.
    pub(in crate::qwen_forward) fn prefill_chunk_windowed256_joint<'driver>(
        inputs: PrefillChunkInputs<'_, '_, '_, '_, '_>,
        session: &mut QwenSession<'driver>,
        draft: &mut crate::qwen_forward::mtp_decode::MtpDecoder,
        moe_cache: &mut MoeWeightCache<'driver>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let host_remaining = inputs.host_remaining.min(512 * 1024 * 1024);
        let inputs = PrefillChunkInputs { host_remaining, ..inputs };
        let plan = PrefillChunkPlan::new(ChunkMoePolicy::Native, true);
        Self::joint_chunk(inputs, session, (draft, moe_cache), cancelled, plan)
    }

    /// Explicit private outer256 with retainedGR transport; Native MoE
    /// arithmetic stays unchanged and normal serving stays outer64.
    pub(crate) fn prefill_chunk_windowed256_retained_gr_joint<'driver>(
        inputs: PrefillChunkInputs<'_, '_, '_, '_, '_>,
        session: &mut QwenSession<'driver>,
        draft: &mut crate::qwen_forward::mtp_decode::MtpDecoder,
        moe_cache: &mut MoeWeightCache<'driver>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let host_remaining = inputs.host_remaining.min(512 * 1024 * 1024);
        let inputs = PrefillChunkInputs { host_remaining, ..inputs };
        let plan = PrefillChunkPlan::new(ChunkMoePolicy::ExperimentalRetainedGr, true);
        Self::joint_chunk(inputs, session, (draft, moe_cache), cancelled, plan)
    }
}
