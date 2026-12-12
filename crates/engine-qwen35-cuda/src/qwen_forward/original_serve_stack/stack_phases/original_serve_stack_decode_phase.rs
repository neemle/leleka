//! OriginalServeStack::decode_phase: hands the twelve QSA owners to a fresh verifier and runs the request's decode.
//! The steps and the read-only view of the phase are in the submodules `decode_steps` and `decode_view`.

use super::{
    AssembleFailure, AssembleInputs, Began, Context, CpuExpertPool, DecodeGraphKey, DecodeResources, DenseWeightCache,
    DeviceBuffer, DeviceRef, Ending, Error, ExpertBlobSizes, GraphReuse, HostOwners, KarPleCache, ModelBinding,
    MoeWeightCache, OriginalExpertCache, OriginalMtpFullPolicy, OriginalNativeOutput, OriginalNativePenaltyHistory,
    OriginalPromptExecutor, OriginalServeHost, OriginalServePool, OriginalServeSettings, OriginalServeStack,
    OriginalSpecController, OriginalVerifyExpertFormats, QsaOwnerHome, QsaOwners, QwenSession, Rc, RearmSeed,
    RefillOwners, RequestSampling, ResidencyState, Result, RopeConstants, ServeConversation, ServeEnv, ServeOutcome,
    ServeRequest, SpecError, StackConfig, StackPoint, TailMode, TierResources, TtftMarks, VerifyWeights, Why,
    assemble_decode, cluster_topk_requested, dbg_el, decode_pcie_mode, decode_resident_only, gpu_expert_pool,
    narrow_window_policy,
    operator_text, profile, resolve_assembled, retire_kept, return_owners, seed_ple_history, serve_over_host,
    settle_deferred_refill, teardown_decode, vram_note,
};

mod decode_steps;
mod decode_view;
mod serve_over_pool;

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// Hand the twelve QSA owners to a fresh verifier and run the request's decode phase over it.
    pub(in super::super) fn decode_phase(
        &mut self,
        request: &ServeRequest,
        emit: &mut impl FnMut(&[i32]) -> Result<()>,
        cancel: &mut impl FnMut() -> bool,
    ) -> std::result::Result<ServeOutcome, SpecError> {
        let (sampling, staged) = self.decode_stage(request)?;
        let mut view = self.decode_view(&staged.shared);
        let assembled = view.assemble(&staged)?;
        let resources = view.resolve(assembled)?;
        view.serve(request, sampling, resources, (emit, cancel))
    }
}
