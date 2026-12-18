//! The `OriginalServePort` face of NativeServePort: every port call mapped onto the driver Verifier and the host
//! owners, with the driver's own window receipt as the authority for what ran and what may be committed.

use super::{
    CommittedWindow, DraftCompletion, DraftLimits, Error, NativeServeHost, NativeServePort, NativeWindow,
    OriginalNativeHeadGraphResources, OriginalServePort, OriginalVerifyGraphResources, OriginalVerifyWindow, RefCell,
    Result, profile,
};
#[cfg(test)]
use super::{FirstDraftSeed, trace_draft_line};

impl<'ctx, R, H> OriginalServePort for NativeServePort<'ctx, R, H>
where
    R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    H: NativeServeHost<'ctx>,
{
    type Window = NativeWindow;
    type Seed = H::Seed;
    type TargetCheckpoint = H::TargetCheckpoint;
    type DraftCheckpoint = H::DraftCheckpoint;
    type Adaptive = H::Adaptive;
    fn validate_current(&self, consumed: &[i32], input: i32, position: i64) -> Result<()> {
        self.live()?;
        self.host.validate_current(consumed, input, position)
    }
    fn checkpoint_target(&self) -> Result<Self::TargetCheckpoint> {
        self.live()?;
        self.host.checkpoint_target()
    }
    fn checkpoint_draft(&self) -> Result<Self::DraftCheckpoint> {
        self.live()?;
        self.host.checkpoint_draft()
    }
    fn restore_target(&mut self, checkpoint: &Self::TargetCheckpoint) -> Result<()> {
        // Whatever was in flight is dead: the window state is discarded by the driver (the
        // uncommitted window never touched GDN state, and a committed one is fenced first).
        self.pending_publish = None;
        let restored = self.host.restore_target(checkpoint);
        if restored.is_err() {
            self.failed = true;
        }
        restored
    }
    fn restore_draft(&mut self, checkpoint: &Self::DraftCheckpoint) -> Result<()> {
        let restored = self.host.restore_draft(checkpoint);
        if restored.is_err() {
            self.failed = true;
        }
        restored
    }
    fn apply_pending(&mut self) -> Result<()> {
        self.live()?;
        let _p = profile::span("round.apply_pending");
        self.host.apply_pending()
    }
    fn run_window(&mut self, position: i64, inputs: &[i32], consumed: &[i32]) -> Result<NativeWindow> {
        self.live()?;
        let first = usize::try_from(position).map_err(|_| Error::InvalidPosition)?;
        let result = {
            let _p = profile::span("round.run_window");
            self.host.run_window(&mut self.verifier, position, inputs, consumed)?
        };
        // The driver's own receipt is authoritative: it must describe exactly this window.
        let t = inputs.len();
        self.admit_receipt(&result, (first, position), t)?;
        let mut ids = result.selection.ids().to_vec();
        // Quality gate only (an installed `quality_force` sequence; nothing installs one in production): the picks
        // the controller verifies drafts against and commits next are the forced text's tokens.
        let forced_differ = super::super::quality_force::apply(position, &mut ids);
        if forced_differ > 0 {
            crate::bringup_trace!("DBG forced window position={position} picks_replaced={forced_differ}");
        }
        self.trace_window_logprobs(position, inputs, &ids);
        self.trace_window_residual(inputs);
        Ok(NativeWindow {
            generation: result.generation,
            position,
            rows: t,
            ids,
            inputs: inputs.to_vec(),
            selection: RefCell::new(Some(result.selection)),
            keep: None,
        })
    }
    fn validate_window(&self, window: &NativeWindow, position: i64, inputs: &[i32]) -> Result<()> {
        self.live()?;
        if window.position != position || window.inputs != inputs {
            return Err(Error::IdentityMismatch);
        }
        // A capture-only or already-superseded window cannot pass: the driver mints
        // `completed_window` only for the genuinely completed current generation.
        let completed = self.verifier.completed_window().map_err(|_| Error::IdentityMismatch)?;
        check_completed(&completed, window, position)
    }
    fn window_outputs<'a>(&self, window: &'a NativeWindow) -> &'a [i32] {
        &window.ids
    }
    fn commit_window(&mut self, window: &mut NativeWindow, keep: usize) -> Result<()> {
        self.live()?;
        if keep == 0 || keep > window.rows || window.keep.is_some() || self.pending_publish.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let _p = profile::span("round.commit");
        if let Err(e) = self.host.commit_enqueued(keep) {
            self.failed = true;
            return Err(e);
        }
        if let Err(_e) = self.verifier.commit(keep, true) {
            self.failed = true;
            return Err(Error::CudaExecution);
        }
        window.keep = Some(keep);
        self.pending_publish = Some((window.position, window.inputs[..keep].to_vec()));
        Ok(())
    }
    fn wait_commit(&mut self) -> Result<()> {
        self.settle_commit()
    }
    fn drain_window(&mut self, _window: NativeWindow) -> Result<()> {
        // The retained residuals belong to the driver bank; they stay alive until the next
        // window (the bank, not this receipt, owns them), so draining releases only the receipt.
        Ok(())
    }
    fn discard_window(&mut self) -> Result<()> {
        // an enqueued commit cannot be undone; the controller restores the checkpoints first (which clears
        // `pending_publish`)
        if self.pending_publish.is_some() {
            self.failed = true;
            return Err(Error::IdentityMismatch);
        }
        let _p = profile::span("round.discard_window");
        if let Err(e) = self.verifier.discard_window() {
            // This is the take-back of BOTH the NaN guard's retry and the cancelled round (STRA-507): the line names
            // the window, not the guard, because a cancel reaches it with no non-finite window anywhere.
            eprintln!("leleka-serve round window: the verifier could not take the refused window back ({e:?})");
            self.failed = true;
            return Err(super::super::original_serve_verifier::driver_error(&e));
        }
        Ok(())
    }
    fn begin_adaptation(&mut self, next_round: u64) -> Result<Self::Adaptive> {
        self.live()?;
        let _p = profile::span("round.adapt");
        self.host.begin_adaptation(next_round)
    }
    fn join_adaptation(&mut self, work: Self::Adaptive) -> Result<()> {
        self.host.join_adaptation(work)
    }
    fn stage_draft_history(&mut self, consumed: &[i32], next: i32) -> Result<()> {
        self.live()?;
        self.host.stage_draft_history(consumed, next)
    }
    fn draft_committed(
        &mut self,
        committed: CommittedWindow<'_, NativeWindow>,
        limits: DraftLimits,
        coupled: bool,
    ) -> Result<DraftCompletion> {
        let CommittedWindow { window, position, accepted_row, outputs } = committed;
        let DraftLimits { max_drafts, min_p } = limits;
        self.live()?;
        let _p = profile::span("round.draft_committed");
        // Literal order: commit enqueued first, draft depends on its event on the same stream.
        if window.keep != Some(accepted_row + 1) || window.position != position || outputs != window.ids.as_slice() {
            return Err(Error::IdentityMismatch);
        }
        if self.decode.overlap && self.pending_publish.is_some() {
            return self.draft_overlapped(window, (position, accepted_row), (max_drafts, min_p));
        }
        self.draft_serialized(window, (position, accepted_row), (max_drafts, min_p, coupled))
    }
    fn drain_draft(&mut self) -> Result<()> {
        let drained = self.host.drain_draft();
        if drained.is_err() {
            self.failed = true;
        }
        drained
    }
    #[cfg(test)]
    fn draft_first(
        &mut self,
        first: FirstDraftSeed<'_, H::Seed>,
        limits: DraftLimits,
        coupled: bool,
    ) -> Result<DraftCompletion> {
        self.live()?;
        let cell = first.cell;
        let c = self.host.draft_first(first, limits, coupled)?;
        trace_draft_line(self.decode.trace_draft, (cell, 0), &c);
        Ok(c)
    }
    #[cfg(test)]
    fn drain_first(&mut self) -> Result<()> {
        self.host.drain_first()
    }
}
fn start_foreign(first: usize, position: i64) -> Result<bool> {
    Ok(first != usize::try_from(position).map_err(|_| Error::InvalidPosition)?)
}
// The completed window is the one `window` stands for, started at `position`, with the same head selection.
fn check_completed(completed: &OriginalVerifyWindow<'_>, window: &NativeWindow, position: i64) -> Result<()> {
    if completed.generation() != window.generation
        || completed.rows() != window.rows
        || start_foreign(completed.first_position(), position)?
    {
        return Err(Error::IdentityMismatch);
    }
    if let Some(selection) = window.selection.borrow().as_ref() {
        completed.validate_selection(selection).map_err(|_| Error::IdentityMismatch)?;
    }
    Ok(())
}
