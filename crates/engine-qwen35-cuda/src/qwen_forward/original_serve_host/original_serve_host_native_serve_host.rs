//! The `NativeServeHost` face of OriginalServeHost: lineage checkpoints and restores, the verified-window run, commit
//! and publication, the adaptive swaps around the commit, and the MTP draft launch and drain, in generate.cpp order.

use super::{
    AcceptedWindow, DraftCompletion, DraftLaunch, Error, LedgerCheckpoint, MtpDraftOwners, NativeServeHost,
    OriginalCommittedMtpReceipt, OriginalDraftCheckpoint, OriginalGpuEvent, OriginalNativeHeadGraphResources,
    OriginalServeHost, OriginalServePool, OriginalVerifier, OriginalVerifyGraphResources, OriginalVerifyWindowResult,
    Result, ple_on_chain, profile, report_window,
};
#[cfg(test)]
use crate::qwen_forward::contract::Stage;
use crate::qwen_forward::original_mtp_verified_adapter::VerifiedWindow;
use crate::qwen_forward::original_serve_engine::DraftLimits;
#[cfg(test)]
use crate::qwen_forward::original_serve_engine::FirstDraftSeed;
use crate::qwen_forward::original_serve_native::NativeCommittedWindow;
use ple_on_chain::PleOnChainWork;

impl<'a, 'ctx, P: OriginalServePool<'ctx>> NativeServeHost<'ctx> for OriginalServeHost<'a, 'ctx, P> {
    type TargetCheckpoint = LedgerCheckpoint;
    type DraftCheckpoint = OriginalDraftCheckpoint;
    type Adaptive = ();
    type Seed = ();

    fn validate_current(&self, consumed: &[i32], input: i32, position: i64) -> Result<()> {
        self.ledger.validate_current(consumed, input, position, self.position()?)
    }
    fn checkpoint_target(&self) -> Result<LedgerCheckpoint> {
        self.ledger.checkpoint(self.position()?)
    }
    fn checkpoint_draft(&self) -> Result<OriginalDraftCheckpoint> {
        self.draft.checkpoint(self.binding, self.session)
    }
    fn restore_target(&mut self, checkpoint: &LedgerCheckpoint) -> Result<()> {
        // An unpublished window never touched the session; its physical effects are rolled back when the
        // phase ends. A commit that was enqueued cannot be undone and poisons the ledger.
        self.window_origin = None;
        let position = self.position()?;
        self.ledger.restore(checkpoint, position)
    }
    fn restore_draft(&mut self, checkpoint: &OriginalDraftCheckpoint) -> Result<()> {
        self.draft.restore_current(self.binding, self.dense, self.session, checkpoint)
    }
    fn apply_pending(&mut self) -> Result<()> {
        // generate.cpp `apply_pending(false)`: completed adaptive swaps become resident (no work for the
        // all-CPU tier).
        self.pool.apply_pending()
    }

    fn run_window<R>(
        &mut self,
        verifier: &mut OriginalVerifier<'ctx, R>,
        position: i64,
        inputs: &[i32],
        consumed: &[i32],
    ) -> Result<OriginalVerifyWindowResult>
    where
        R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    {
        let window_clock = super::super::original_serve_pool::window_trace::now();
        let _ = super::super::original_serve_pool::window_trace::take();
        let session_position = self.position()?;
        self.ledger.begin_window(position, inputs, consumed, session_position)?;
        let first = usize::try_from(position).map_err(|_| Error::InvalidPosition)?;
        let origin = self.session.target_origin()?;
        let ple_span = profile::span("window.ple");
        let ple = self.window_ple(inputs)?;
        let ple_ms = window_clock.map(|c| c.elapsed().as_secs_f64() * 1e3);
        drop(ple_span);
        let ran = self.sample_and_verify(verifier, (first, inputs, consumed), (&origin, ple.as_deref()));
        report_window(window_clock, ple_ms, inputs.len(), ran.verifier_ms);
        self.finish_window(ran, origin)
    }

    fn commit_enqueued(&mut self, keep: usize) -> Result<()> {
        self.ledger.commit_enqueued(keep)
    }

    fn publish_committed<R>(
        &mut self,
        verifier: &mut OriginalVerifier<'ctx, R>,
        position: i64,
        committed: &[i32],
    ) -> Result<()>
    where
        R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    {
        let p = profile::span("publish.witnesses");
        let origin_after = self.session.original_origin_after(committed.len())?;
        let witnesses = self.session.original_qsa_witnesses()?;
        drop(p);
        let next = self.checkpoint_rows(verifier, &origin_after, &witnesses)?;
        self.publish_to_session(committed, next)?;
        self.ledger.published(position, committed)
    }

    fn begin_adaptation(&mut self, next_round: u64) -> Result<()> {
        // generate.cpp `adapt()` when `(rounds + 1) % adapt_every == 0`, issued before the commit; its copies
        // run on the tier's own stream beside the commit and the draft (no work for the all-CPU tier).
        // The planning and the queueing are host work (0.6 ms on an adaptation round) that sat between the window
        // and the commit/draft launch; with the deferral they run once the draft is launched
        // (`run_deferred_adaptation`) or, at the latest, at the join, always before the next round's
        // `apply_pending`. LELEKA_SERVE_ADAPT_DEFER=off runs them here as before.
        if self.binding.settings().decode.adapt_defer {
            if self.deferred_adaptation.is_some() {
                return Err(Error::IdentityMismatch);
            }
            self.deferred_adaptation = Some(next_round);
            return Ok(());
        }
        self.pool.begin_adaptation(next_round)
    }
    fn run_deferred_adaptation(&mut self) -> Result<()> {
        match self.deferred_adaptation.take() {
            Some(round) => self.pool.begin_adaptation(round),
            None => Ok(()),
        }
    }
    fn join_adaptation(&mut self, _work: ()) -> Result<()> {
        self.run_deferred_adaptation()
    }
    fn stage_draft_history(&mut self, consumed: &[i32], next: i32) -> Result<()> {
        self.executor.set_mtp_draft_history(self.binding, consumed, next)
    }

    fn draft_committed(
        &mut self,
        committed: NativeCommittedWindow<'ctx>,
        limits: DraftLimits,
        _coupled: bool,
    ) -> Result<DraftCompletion> {
        let NativeCommittedWindow { window, selection, position, accepted_row } = committed;
        let DraftLimits { max_drafts, min_p } = limits;
        let before = self.admit_draft_origin(position, max_drafts)?;
        let p = profile::span("draft.receipt");
        let verified = VerifiedWindow { window, selection, accepted_row };
        let receipt = OriginalCommittedMtpReceipt::for_published_window(
            self.binding,
            self.session,
            self.context,
            verified,
            before,
        )?;
        drop(p);
        let _p = profile::span("draft.drafter");
        let owners =
            MtpDraftOwners { binding: self.binding, session: self.session, draft: self.draft, policy: self.policy };
        let drafted = self.executor.draft_committed_mtp(owners, receipt, min_p)?;
        Self::completion_of(&drafted)
    }
    fn launch_draft(
        &mut self,
        committed: NativeCommittedWindow<'ctx>,
        limits: DraftLimits,
        after: Option<&mut OriginalGpuEvent<'ctx>>,
    ) -> Result<()> {
        let NativeCommittedWindow { window, selection, position, accepted_row } = committed;
        let DraftLimits { max_drafts, min_p } = limits;
        if self.launched.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.next_input = selection.ids().get(accepted_row).copied();
        let before = self.admit_draft_origin(position, max_drafts)?;
        let owners =
            MtpDraftOwners { binding: self.binding, session: self.session, draft: self.draft, policy: self.policy };
        let accepted = AcceptedWindow { window, selection, accepted_row };
        let launched = self.executor.launch_committing_mtp(owners, accepted, DraftLaunch { before, after }, min_p)?;
        self.launched = Some(launched);
        Ok(())
    }
    fn finish_draft(&mut self) -> Result<DraftCompletion> {
        let launched = self.launched.take().ok_or(Error::IdentityMismatch)?;
        let start = self.ple_window_start();
        let mut ahead = match (start, self.kar.as_deref_mut()) {
            (Some(start), Some(kar)) => Some(PleOnChainWork::begin(self.binding, kar, self.context, start)),
            _ => None,
        };
        let owners =
            MtpDraftOwners { binding: self.binding, session: self.session, draft: self.draft, policy: self.policy };
        let pool = &*self.pool;
        let while_gpu_drafts = |drafted: &[i32]| {
            if let Some(work) = ahead.as_mut() {
                work.gather_known(drafted, pool.swap_copies_running());
            }
        };
        let drafted = self.executor.finish_committing_mtp(owners, launched, while_gpu_drafts)?;
        let first_cell = i64::try_from(drafted.first_position()).map_err(|_| Error::Overflow)?
            + i64::try_from(drafted.accepted_row()).map_err(|_| Error::Overflow)?;
        Ok(DraftCompletion {
            ids: drafted.ids().to_vec(),
            probabilities: drafted.probabilities().to_vec(),
            first_cell,
            accepted_row: drafted.accepted_row(),
        })
    }
    fn drain_draft(&mut self) -> Result<()> {
        self.executor.mtp_idle(self.binding)
    }
    #[cfg(test)]
    fn draft_first(
        &mut self,
        _first: FirstDraftSeed<'_, ()>,
        _limits: DraftLimits,
        _coupled: bool,
    ) -> Result<DraftCompletion> {
        // generate.cpp calls `draft_first` only on the CLI's first window; the serve loop drafts from the
        // verifier window of the first decode round. There is no seed receipt to draft from here.
        Err(Error::Unsupported(Stage::Session))
    }
    #[cfg(test)]
    fn drain_first(&mut self) -> Result<()> {
        Ok(())
    }
}
