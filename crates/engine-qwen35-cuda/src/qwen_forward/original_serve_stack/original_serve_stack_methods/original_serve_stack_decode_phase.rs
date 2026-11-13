//! Methods of `OriginalServeStack`: `decode_phase`.
//! Split out of `original_serve_stack_methods` to keep its files under the line limit.

use super::{
    AssembleFailure, AssembleInputs, Began, Context, CpuExpertPool, DecodeGraphKey, DecodeResources, DenseWeightCache,
    DeviceBuffer, DeviceRef, Ending, Error, ExpertBlobSizes, GpuExpertPool, GraphReuse, HostOwners, KarPleCache,
    ModelBinding, MoeWeightCache, OriginalExpertCache, OriginalMtpFullPolicy, OriginalNativeOutput,
    OriginalNativePenaltyHistory, OriginalPromptExecutor, OriginalServeHost, OriginalServePool, OriginalServeSettings,
    OriginalServeStack, OriginalSpecController, OriginalVerifyExpertFormats, QsaOwnerHome, QsaOwners, QwenSession, Rc,
    RearmSeed, RefillOwners, RequestSampling, ResidencyState, Result, RopeConstants, ServeConversation, ServeEnv,
    ServeOutcome, ServeRequest, SpecError, StackConfig, StackPoint, TailMode, TierResources, TtftMarks, VerifyWeights,
    Why, assemble_decode, cluster_topk_requested, dbg_el, decode_pcie_mode, gpu_expert_pool, narrow_window_policy,
    operator_text, profile, resolve_assembled, retire_kept, return_owners, seed_ple_history, serve_over_host,
    settle_deferred_refill, teardown_decode, vram_note,
};

#[path = "original_serve_stack_decode_phase/decode_steps.rs"]
mod decode_steps;
#[path = "original_serve_stack_decode_phase/decode_view.rs"]
mod decode_view;

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// Hand the twelve QSA owners to a fresh verifier and run the request's decode phase over it.
    pub(in super::super) fn decode_phase(
        &mut self,
        request: &ServeRequest,
        emit: &mut dyn FnMut(&[i32]) -> Result<()>,
        cancel: &mut dyn FnMut() -> bool,
    ) -> std::result::Result<ServeOutcome, SpecError> {
        let (sampling, staged) = self.decode_stage(request)?;
        let mut view = self.decode_view(&staged.shared);
        let assembled = view.assemble(&staged)?;
        let resources = view.resolve(assembled)?;
        view.serve(request, sampling, resources, (emit, cancel))
    }
}
