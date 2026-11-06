//! Moved out of the parent module by STRA-338: impl OriginalServePort_for_NativeServePort.

#[allow(unused_imports)]
use super::*;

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
        let ok = result.rows == t
            && result.first_position == first
            && result.selection.ids().len() == t
            && result.selection.position() == position as u64;
        if !ok {
            self.failed = true;
            return Err(Error::IdentityMismatch);
        }
        let mut ids = result.selection.ids().to_vec();
        // Quality gate only (an installed `quality_force` sequence; nothing installs one in production): the picks
        // the controller verifies drafts against and commits next are the forced text's tokens.
        let forced_differ = super::super::quality_force::apply(position, &mut ids);
        if forced_differ > 0 {
            crate::bringup_trace!("DBG forced window position={position} picks_replaced={forced_differ}");
        }
        // Bring-up diagnostic (LELEKA_TRACE_LOGPROBS=<topk>): top-k head logprobs of every row of the completed window.
        if let Some(k) = trace_logprobs() {
            let mut line: Vec<u8> = Vec::new();
            crate::bringup_trace!("DBG logprobs window position={position} inputs={inputs:?} argmax_ids={ids:?}");
            match self.verifier.window_logprobs_topk(&ids, -1, k, &mut line) {
                Ok(()) => eprintln!("{}", String::from_utf8_lossy(&line).trim_end()),
                Err(e) => crate::bringup_trace!("DBG logprobs err {e:?}"),
            }
        }
        // Bring-up diagnostic (LELEKA_TRACE_RESIDUAL=<dir>): the final residual R of every row of the completed window,
        // raw little-endian f32 (rows, hc*n_embd), file `r_win<seq>_pos<first position>.f32`.
        if let Some(dir) = trace_residual() {
            match self.verifier.window_residual_rows() {
                Ok((rows, start, values)) => {
                    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                    static WINDOW_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                    let seq = WINDOW_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let path = std::path::Path::new(&dir).join(format!("r_win{seq:05}_pos{start}.f32"));
                    eprintln!(
                        "DBG residual window seq={seq} first={start} rows={rows} inputs={inputs:?} floats={} -> {}",
                        values.len(),
                        path.display()
                    );
                    if let Err(e) = std::fs::write(&path, bytes) {
                        eprintln!("DBG residual write err {e:?}");
                    }
                    if let Ok(Some(ladder)) = self.verifier.window_ladder_rows() {
                        let bytes: Vec<u8> = ladder.iter().flat_map(|v| v.to_le_bytes()).collect();
                        let path = std::path::Path::new(&dir).join(format!("l_win{seq:05}_pos{start}.f32"));
                        if let Err(e) = std::fs::write(&path, bytes) {
                            eprintln!("DBG ladder write err {e:?}");
                        }
                    }
                }
                Err(e) => eprintln!("DBG residual err {e:?}"),
            }
        }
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
        if completed.generation() != window.generation
            || completed.rows() != window.rows
            || completed.first_position() != usize::try_from(position).map_err(|_| Error::InvalidPosition)?
        {
            return Err(Error::IdentityMismatch);
        }
        if let Some(selection) = window.selection.borrow().as_ref() {
            completed.validate_selection(selection).map_err(|_| Error::IdentityMismatch)?;
        }
        Ok(())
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
        // an enqueued commit cannot be undone; the controller restores the checkpoints first (which clears `pending_publish`)
        if self.pending_publish.is_some() {
            self.failed = true;
            return Err(Error::IdentityMismatch);
        }
        let _p = profile::span("round.discard_window");
        if let Err(e) = self.verifier.discard_window() {
            eprintln!("leleka-serve nan-guard: the verifier could not take the refused window back ({e:?})");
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
        window: &NativeWindow,
        position: i64,
        accepted_row: usize,
        outputs: &[i32],
        max_drafts: usize,
        min_p: f32,
        coupled: bool,
    ) -> Result<DraftCompletion> {
        self.live()?;
        let _p = profile::span("round.draft_committed");
        // Literal order: commit enqueued first, draft depends on its event on the same stream.
        if window.keep != Some(accepted_row + 1) || window.position != position || outputs != window.ids.as_slice() {
            return Err(Error::IdentityMismatch);
        }
        if overlap() && self.pending_publish.is_some() {
            // generate.cpp: commit -> draft on one stream, the host waits only for the draft's tokens. The draft is
            // enqueued behind the commit event; the session is published (commit wait, witnesses) while it runs, and
            // the draft completes only over that published branch.
            let completed = self.verifier.completed_window().map_err(|_| Error::IdentityMismatch);
            let selection = window.selection.borrow_mut().take().ok_or(Error::IdentityMismatch);
            let (completed, selection) = match (completed, selection) {
                (Ok(c), Ok(s)) => (c, s),
                (Err(e), _) | (_, Err(e)) => return Err(e),
            };
            let launched = {
                let _p = profile::span("draft.launch");
                let after = if draft_waits_for_commit() { self.verifier.pending_commit_event() } else { None };
                self.host.launch_draft(completed, selection, position, accepted_row, max_drafts, min_p, after)
            };
            if let Err(e) = launched {
                self.failed = true;
                return Err(e);
            }
            // the GPU is on the draft now: the adaptive planning/queueing the host deferred runs in its shadow
            if let Err(e) = {
                let _p = profile::span("round.adapt_deferred");
                self.host.run_deferred_adaptation()
            } {
                self.failed = true;
                return Err(e);
            }
            self.settle_commit()?;
            let finished = {
                let _p = profile::span("draft.finish");
                self.host.finish_draft()
            };
            if finished.is_err() {
                self.failed = true;
            }
            if let Ok(c) = &finished {
                trace_draft_line(position, accepted_row, c);
            }
            return finished;
        }
        // Serialized: the MTP receipt names the PUBLISHED branch, the commit event completes and the session is
        // published before the draft launches.
        self.settle_commit()?;
        let completed = self.verifier.completed_window().map_err(|_| Error::IdentityMismatch);
        let selection = window.selection.borrow_mut().take().ok_or(Error::IdentityMismatch);
        let (completed, selection) = match (completed, selection) {
            (Ok(c), Ok(s)) => (c, s),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let draft = {
            let _p = profile::span("draft.mtp");
            self.host.draft_committed(completed, selection, position, accepted_row, max_drafts, min_p, coupled)
        };
        if draft.is_err() {
            self.failed = true;
        }
        if let Ok(c) = &draft {
            trace_draft_line(position, accepted_row, c);
        }
        draft
    }
    fn drain_draft(&mut self) -> Result<()> {
        let drained = self.host.drain_draft();
        if drained.is_err() {
            self.failed = true;
        }
        drained
    }
    fn draft_first(
        &mut self,
        seed: &H::Seed,
        t: usize,
        cell: i64,
        token: i32,
        max_drafts: usize,
        min_p: f32,
        coupled: bool,
    ) -> Result<DraftCompletion> {
        self.live()?;
        let c = self.host.draft_first(seed, t, cell, token, max_drafts, min_p, coupled)?;
        trace_draft_line(cell, 0, &c);
        Ok(c)
    }
    fn drain_first(&mut self) -> Result<()> {
        self.host.drain_first()
    }
}
