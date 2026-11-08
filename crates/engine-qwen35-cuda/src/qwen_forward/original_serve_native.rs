//! Native binding of `OriginalServePort` to the genuine driver Verifier.
//!
//! The Verifier itself (`OriginalVerifier::run/commit/wait_commit/completed_window`)
//! is bound here directly: windows are only the receipts of a genuinely completed
//! `run`, the commit is the driver's asynchronous event commit, and the accepted
//! prefix is cross-checked against the driver's own staged commit tokens before the
//! session lineage is published. Everything that needs owners that do not exist as
//! typed runtime objects yet is demanded from a `NativeServeHost` implementation
//! (PLE rows, request penalty history/sampler, the CPU expert pool and PCIe plan
//! callbacks, target/draft lineage checkpoints, the MTP ring and drafter, and the
//! verified-window session publication; see `original_serve_host.rs`). Nothing here fabricates one of them.
use super::contract::{Error, Result};
use super::original_serve_engine::{CommittedWindow, DraftCompletion, DraftLimits, FirstDraftSeed, OriginalServePort};
use super::original_serve_profile as profile;
use leleka_cuda_driver::{
    NativeHeadSelection, OriginalGpuEvent, OriginalNativeHeadGraphResources, OriginalVerifier,
    OriginalVerifyGraphResources, OriginalVerifyWindow, OriginalVerifyWindowResult,
};
use std::cell::RefCell;

/// A completed driver window to draft from: its head selection, where it starts and the accepted row.
pub(in crate::qwen_forward) struct NativeCommittedWindow<'ctx> {
    pub(in crate::qwen_forward) window: OriginalVerifyWindow<'ctx>,
    pub(in crate::qwen_forward) selection: NativeHeadSelection,
    pub(in crate::qwen_forward) position: i64,
    pub(in crate::qwen_forward) accepted_row: usize,
}

/// What the serving owner must supply for the verified-window serve path.
pub(in crate::qwen_forward) trait NativeServeHost<'ctx> {
    type TargetCheckpoint;
    type DraftCheckpoint;
    type Adaptive;
    type Seed;
    fn validate_current(&self, consumed: &[i32], input: i32, position: i64) -> Result<()>;
    fn checkpoint_target(&self) -> Result<Self::TargetCheckpoint>;
    fn checkpoint_draft(&self) -> Result<Self::DraftCheckpoint>;
    fn restore_target(&mut self, checkpoint: &Self::TargetCheckpoint) -> Result<()>;
    fn restore_draft(&mut self, checkpoint: &Self::DraftCheckpoint) -> Result<()>;
    fn apply_pending(&mut self) -> Result<()>;
    /// Stage literal per-row penalty histories (counter = cell), the PLE rows and the CPU
    /// pool/PCIe callbacks, and call `verifier.run` on the authenticated window.
    fn run_window<R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>>(
        &mut self,
        verifier: &mut OriginalVerifier<'ctx, R>,
        position: i64,
        inputs: &[i32],
        consumed: &[i32],
    ) -> Result<OriginalVerifyWindowResult>;
    /// The driver commit for `keep` rows is about to be enqueued (called BEFORE `verifier.commit`, so
    /// that an uncertain enqueue is already on the books as a commit that may have changed the verifier).
    fn commit_enqueued(&mut self, keep: usize) -> Result<()>;
    /// Publish the accepted prefix (target position, predecessors and QSA witnesses; the recurrent
    /// GDN/PLE state follows lazily) AFTER the driver commit event completed. `committed` are the
    /// accepted input tokens exactly as the driver staged them.
    fn publish_committed<R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>>(
        &mut self,
        verifier: &mut OriginalVerifier<'ctx, R>,
        position: i64,
        committed: &[i32],
    ) -> Result<()>;
    fn begin_adaptation(&mut self, next_round: u64) -> Result<Self::Adaptive>;
    /// Adaptive work a host deferred at `begin_adaptation`: run it now (the draft is launched, the GPU is busy). A
    /// host that does its work
    /// at `begin_adaptation` has nothing to run. `join_adaptation` must run whatever is still deferred.
    fn run_deferred_adaptation(&mut self) -> Result<()> {
        Ok(())
    }
    fn join_adaptation(&mut self, work: Self::Adaptive) -> Result<()>;
    fn stage_draft_history(&mut self, consumed: &[i32], next: i32) -> Result<()>;
    /// Literal `OriginalMtpDrafter::draft_from_verifier` over the same ring/snapshot lineage.
    fn draft_committed(
        &mut self,
        committed: NativeCommittedWindow<'ctx>,
        limits: DraftLimits,
        coupled: bool,
    ) -> Result<DraftCompletion>;
    /// `draft_committed` in generate.cpp's order: launched while the commit is enqueued and NOT yet published (the
    /// draft stream waits `after`, the commit event, on the device), BEFORE `publish_committed`...
    fn launch_draft(
        &mut self,
        committed: NativeCommittedWindow<'ctx>,
        limits: DraftLimits,
        after: Option<&mut OriginalGpuEvent<'ctx>>,
    ) -> Result<()>;
    /// ...and completed AFTER it, over the published branch.
    fn finish_draft(&mut self) -> Result<DraftCompletion>;
    fn drain_draft(&mut self) -> Result<()>;
    fn draft_first(
        &mut self,
        first: FirstDraftSeed<'_, Self::Seed>,
        limits: DraftLimits,
        coupled: bool,
    ) -> Result<DraftCompletion>;
    fn drain_first(&mut self) -> Result<()>;
}

/// Receipt of one completed driver window. The head selection is single-use: the
/// draft consumes it exactly once, mirroring `draft_from_verifier`'s by-value argument.
pub(in crate::qwen_forward) struct NativeWindow {
    generation: u64,
    position: i64,
    rows: usize,
    ids: Vec<i32>,
    inputs: Vec<i32>,
    selection: RefCell<Option<NativeHeadSelection>>,
    keep: Option<usize>,
}

pub(in crate::qwen_forward) struct NativeServePort<'ctx, R, H>
where
    R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    H: NativeServeHost<'ctx>,
{
    verifier: OriginalVerifier<'ctx, R>,
    host: H,
    pending_publish: Option<(i64, Vec<i32>)>,
    failed: bool,
}

#[cfg(test)]
mod tests {
    use super::draft_waits_for_commit_from;

    #[test]
    fn the_draft_does_not_wait_for_the_commit_unless_asked() {
        // default (variable unset), empty and unknown values: upstream's order, draft and commit side by side
        assert!(!draft_waits_for_commit_from(None));
        assert!(!draft_waits_for_commit_from(Some("")));
        assert!(!draft_waits_for_commit_from(Some("off")));
        assert!(!draft_waits_for_commit_from(Some("0")));
        assert!(!draft_waits_for_commit_from(Some("yes please")));
        // the A/B control restores the earlier order
        assert!(draft_waits_for_commit_from(Some("on")));
        assert!(draft_waits_for_commit_from(Some("1")));
    }
}

mod impl_nativewindow;
#[allow(unused_imports)]
use impl_nativewindow::draft_waits_for_commit;
#[cfg(test)]
#[allow(unused_imports)]
use impl_nativewindow::draft_waits_for_commit_from;
#[allow(unused_imports)]
use impl_nativewindow::overlap;
#[allow(unused_imports)]
use impl_nativewindow::trace_draft;
#[allow(unused_imports)]
use impl_nativewindow::trace_draft_line;
#[allow(unused_imports)]
use impl_nativewindow::trace_logprobs;
#[allow(unused_imports)]
use impl_nativewindow::trace_residual;
mod impl_originalserveport_for_nativeserveport;
