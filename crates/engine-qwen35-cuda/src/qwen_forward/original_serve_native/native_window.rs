//! NativeServePort's window life cycle: commit wait and publication of the accepted prefix to the session, receipt
//! admission, and the overlapped or serialized draft launched behind the commit event.
//! Also the bring-up traces of windows and drafts and the `LELEKA_SERVE_OVERLAP` A/B switch.

use super::{
    DraftCompletion, DraftLimits, Error, NativeCommittedWindow, NativeServeHost, NativeServePort, NativeWindow,
    OriginalNativeHeadGraphResources, OriginalVerifier, OriginalVerifyGraphResources, Result, profile,
};

impl NativeWindow {
    pub(in crate::qwen_forward) fn generation(&self) -> u64 {
        self.generation
    }
}
impl<'ctx, R, H> NativeServePort<'ctx, R, H>
where
    R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    H: NativeServeHost<'ctx>,
{
    pub(in crate::qwen_forward) fn new(
        verifier: OriginalVerifier<'ctx, R>,
        host: H,
        decode: crate::settings::DecodeSettings,
    ) -> Self {
        Self { verifier, host, decode, pending_publish: None, failed: false }
    }
    pub(in crate::qwen_forward) fn verifier(&self) -> &OriginalVerifier<'ctx, R> {
        &self.verifier
    }
    pub(in crate::qwen_forward) fn verifier_mut(&mut self) -> &mut OriginalVerifier<'ctx, R> {
        &mut self.verifier
    }
    pub(in crate::qwen_forward) fn host(&self) -> &H {
        &self.host
    }
    pub(in crate::qwen_forward) fn into_parts(self) -> (OriginalVerifier<'ctx, R>, H) {
        (self.verifier, self.host)
    }
    pub(super) fn live(&self) -> Result<()> {
        if self.failed { Err(Error::IdentityMismatch) } else { Ok(()) }
    }
    /// Wait the driver commit event and publish the accepted prefix to the session. Idempotent: with
    /// nothing outstanding on our side the driver event must agree. The draft needs the PUBLISHED target
    /// branch, so `draft_committed` settles through here too (the engine's later settle is then a no-op).
    pub(super) fn settle_commit(&mut self) -> Result<()> {
        let Some((position, expected)) = self.pending_publish.take() else {
            return self.wait_idle_commit();
        };
        self.wait_staged_commit(&expected)?;
        let _p = profile::span("commit.publish");
        let published = self.host.publish_committed(&mut self.verifier, position, &expected);
        if published.is_err() {
            self.failed = true;
        }
        published
    }
    fn wait_idle_commit(&mut self) -> Result<()> {
        match self.verifier.wait_commit() {
            Ok(()) => Ok(()),
            Err(_) => {
                self.failed = true;
                Err(Error::CudaExecution)
            }
        }
    }
    fn wait_staged_commit(&mut self, expected: &[i32]) -> Result<()> {
        let waited = {
            let _p = profile::span("commit.wait");
            self.verifier.wait_commit()
        };
        if waited.is_err() {
            self.failed = true;
            return Err(Error::CudaExecution);
        }
        // The driver staged the commit tokens itself; they must be exactly the accepted prefix.
        let staged = match self.verifier.accepted_tokens() {
            Ok(t) => t.to_vec(),
            Err(_) => {
                self.failed = true;
                return Err(Error::CudaExecution);
            }
        };
        if staged != expected {
            self.failed = true;
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn admit_receipt(
        &mut self,
        result: &leleka_cuda_driver::OriginalVerifyWindowResult,
        (first, position): (usize, i64),
        t: usize,
    ) -> Result<()> {
        let ok = result.rows == t
            && result.first_position == first
            && result.selection.ids().len() == t
            && result.selection.position() == position as u64;
        if !ok {
            self.failed = true;
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Bring-up diagnostic (LELEKA_TRACE_LOGPROBS=<topk>): top-k head logprobs of every row of the completed window.
    pub(super) fn trace_window_logprobs(&mut self, position: i64, inputs: &[i32], ids: &[i32]) {
        if let Some(k) = self.decode.trace_logprobs {
            let mut line: Vec<u8> = Vec::new();
            crate::bringup_trace!("DBG logprobs window position={position} inputs={inputs:?} argmax_ids={ids:?}");
            match self.verifier.window_logprobs_topk(ids, -1, k, &mut line) {
                Ok(()) => eprintln!("{}", String::from_utf8_lossy(&line).trim_end()),
                Err(e) => crate::bringup_trace!("DBG logprobs err {e:?}"),
            }
        }
    }
    /// Bring-up diagnostic (LELEKA_TRACE_RESIDUAL=<dir>): the final residual R of every row of the completed
    /// window, raw little-endian f32 (rows, hc*n_embd), file `r_win<seq>_pos<first position>.f32`.
    pub(super) fn trace_window_residual(&mut self, inputs: &[i32]) {
        let Some(dir) = self.decode.trace_residual.clone() else { return };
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
                self.trace_window_ladder(&dir, seq, start);
                self.trace_window_arena(&dir, seq);
            }
            Err(e) => eprintln!("DBG residual err {e:?}"),
        }
    }
    /// The MoE buffers the last layer left in the window arena (row 0): `mixed`, `shared`, `bo` are 2048 f32, `ids`
    /// and `w` 8 values, `parts` 8 x 2048 f32; file `a_win<seq>_<name>.bin`. Qwen4 widths (the CPU reference reads them).
    fn trace_window_arena(&mut self, dir: &std::ffi::OsString, seq: usize) {
        for (name, bytes) in [("mixed", 8192), ("shared", 8192), ("bo", 8192), ("ids", 32), ("w", 32), ("parts", 65536)] {
            if let Ok(raw) = self.verifier.window_arena_bytes(name, bytes) {
                let path = std::path::Path::new(&dir).join(format!("a_win{seq:05}_{name}.bin"));
                if let Err(e) = std::fs::write(&path, raw) {
                    eprintln!("DBG arena write err {e:?}");
                }
            }
        }
    }
    fn trace_window_ladder(&mut self, dir: &std::ffi::OsString, seq: usize, start: impl std::fmt::Display) {
        if let Ok(Some(ladder)) = self.verifier.window_ladder_rows() {
            let bytes: Vec<u8> = ladder.iter().flat_map(|v| v.to_le_bytes()).collect();
            let path = std::path::Path::new(&dir).join(format!("l_win{seq:05}_pos{start}.f32"));
            if let Err(e) = std::fs::write(&path, bytes) {
                eprintln!("DBG ladder write err {e:?}");
            }
        }
    }
    fn take_window_parts(
        &mut self,
        window: &NativeWindow,
    ) -> Result<(leleka_cuda_driver::OriginalVerifyWindow<'ctx>, leleka_cuda_driver::NativeHeadSelection)> {
        let completed = self.verifier.completed_window().map_err(|_| Error::IdentityMismatch);
        let selection = window.selection.borrow_mut().take().ok_or(Error::IdentityMismatch);
        match (completed, selection) {
            (Ok(c), Ok(s)) => Ok((c, s)),
            (Err(e), _) | (_, Err(e)) => Err(e),
        }
    }
    /// generate.cpp: commit -> draft on one stream, the host waits only for the draft's tokens. The draft is
    /// enqueued behind the commit event; the session is published (commit wait, witnesses) while it runs, and
    /// the draft completes only over that published branch.
    pub(super) fn draft_overlapped(
        &mut self,
        window: &NativeWindow,
        (position, accepted_row): (i64, usize),
        (max_drafts, min_p): (usize, f32),
    ) -> Result<DraftCompletion> {
        self.launch_overlapped(window, (position, accepted_row), (max_drafts, min_p))?;
        self.settle_commit()?;
        let finished = {
            let _p = profile::span("draft.finish");
            self.host.finish_draft()
        };
        if finished.is_err() {
            self.failed = true;
        }
        if let Ok(c) = &finished {
            trace_draft_line(self.decode.trace_draft, (position, accepted_row), c);
        }
        finished
    }
    fn launch_overlapped(
        &mut self,
        window: &NativeWindow,
        (position, accepted_row): (i64, usize),
        (max_drafts, min_p): (usize, f32),
    ) -> Result<()> {
        let (completed, selection) = self.take_window_parts(window)?;
        let launched = {
            let _p = profile::span("draft.launch");
            let after = if self.decode.draft_after_commit { self.verifier.pending_commit_event() } else { None };
            let committed = NativeCommittedWindow { window: completed, selection, position, accepted_row };
            self.host.launch_draft(committed, DraftLimits { max_drafts, min_p }, after)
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
        Ok(())
    }
    /// Serialized: the MTP receipt names the PUBLISHED branch, the commit event completes and the session is
    /// published before the draft launches.
    pub(super) fn draft_serialized(
        &mut self,
        window: &NativeWindow,
        (position, accepted_row): (i64, usize),
        (max_drafts, min_p, coupled): (usize, f32, bool),
    ) -> Result<DraftCompletion> {
        self.settle_commit()?;
        let (completed, selection) = self.take_window_parts(window)?;
        let draft = {
            let _p = profile::span("draft.mtp");
            let committed = NativeCommittedWindow { window: completed, selection, position, accepted_row };
            self.host.draft_committed(committed, DraftLimits { max_drafts, min_p }, coupled)
        };
        if draft.is_err() {
            self.failed = true;
        }
        if let Ok(c) = &draft {
            trace_draft_line(self.decode.trace_draft, (position, accepted_row), c);
        }
        draft
    }
}

/// `LELEKA_TRACE_DRAFT=1`: one line per completed draft (position, accepted row, the draft ids and the IEEE bits of
/// their probabilities). The draft's numerics
/// are bit-compared across builds and settings by diffing these lines (draft-round identity gate); nothing reads them
/// in production.
pub(super) fn trace_draft_line(on: bool, (position, accepted_row): (i64, usize), c: &DraftCompletion) {
    if !on {
        return;
    }
    let bits: Vec<String> = c.probabilities.iter().map(|p| format!("{:08x}", p.to_bits())).collect();
    eprintln!(
        "DRAFT position={position} accepted_row={accepted_row} cell={} ids={:?} pbits=[{}]",
        c.first_cell,
        c.ids,
        bits.join(",")
    );
}
// `LELEKA_SERVE_OVERLAP=off` (`decode.overlap`): settle the commit (wait + publish) before the draft launches (the
// earlier, serialized order; A/B control). Default: the draft is enqueued while the commit runs
// (`LELEKA_SERVE_DRAFT_AFTER_COMMIT` says whether it also waits for the commit event on the device), and the host
// publishes the session while the draft's first graph runs.

/// Whether the draft stream waits for the verifier's commit event on the device before its first command.
/// Upstream's serve loop does not: `Verifier::commit` (core/verify.cpp, `set_commit_async`) enqueues the commit graph
/// on the verifier's
/// stream and returns, and `MtpDrafter::draft` launches the round graph on the drafter's own stream with no dependency
/// on it ("the drafter
/// (its own stream) reads only this window's final rows and its own K/V"), so the two graphs run side by side. The
/// earlier port enqueued
/// the draft behind the commit event, which put the commit graph (~0.36 ms: 36 GDN layers, 12 QSA appends, the PLE
/// history) in front of
/// every draft on the critical path. `LELEKA_SERVE_DRAFT_AFTER_COMMIT=on` restores that order (A/B control).
#[cfg(test)]
pub(super) fn draft_waits_for_commit_from(value: Option<&str>) -> bool {
    crate::settings::text_is_one_of(value, &crate::settings::DRAFT_AFTER_COMMIT_ON)
}
