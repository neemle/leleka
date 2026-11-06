//! Moved out of the parent module by STRA-338: impl NativeWindow, impl NativeServePort, fn trace_logprobs, fn trace_draft, fn trace_draft_line, fn trace_residual ....

#[allow(unused_imports)]
use super::*;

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
    pub(in crate::qwen_forward) fn new(verifier: OriginalVerifier<'ctx, R>, host: H) -> Self {
        Self { verifier, host, pending_publish: None, failed: false }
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
            return match self.verifier.wait_commit() {
                Ok(()) => Ok(()),
                Err(_) => {
                    self.failed = true;
                    Err(Error::CudaExecution)
                }
            };
        };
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
        let _p = profile::span("commit.publish");
        let published = self.host.publish_committed(&mut self.verifier, position, &expected);
        if published.is_err() {
            self.failed = true;
        }
        published
    }
}

/// The two bring-up window traces, read once (they sat on the per-window path).
pub(super) fn trace_logprobs() -> Option<usize> {
    crate::settings::process().decode.trace_logprobs
}
/// `LELEKA_TRACE_DRAFT=1`: one line per completed draft (position, accepted row, the draft ids and the IEEE bits of their probabilities). The draft's numerics
/// are bit-compared across builds and settings by diffing these lines (draft-round identity gate); nothing reads them in production.
pub(super) fn trace_draft() -> bool {
    crate::settings::process().decode.trace_draft
}
pub(super) fn trace_draft_line(position: i64, accepted_row: usize, c: &DraftCompletion) {
    if !trace_draft() {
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
pub(super) fn trace_residual() -> Option<&'static std::ffi::OsString> {
    crate::settings::process().decode.trace_residual.as_ref()
}

/// `LELEKA_SERVE_OVERLAP=off`: settle the commit (wait + publish) before the draft launches (the earlier, serialized
/// order; A/B control). Default: the draft is enqueued while the commit runs (`draft_waits_for_commit` says whether it also waits for
/// the commit event on the device), and the host publishes the session while the draft's first graph runs.
pub(super) fn overlap() -> bool {
    crate::settings::process().decode.overlap
}

/// Whether the draft stream waits for the verifier's commit event on the device before its first command.
/// Upstream's serve loop does not: `Verifier::commit` (core/verify.cpp, `set_commit_async`) enqueues the commit graph on the verifier's
/// stream and returns, and `MtpDrafter::draft` launches the round graph on the drafter's own stream with no dependency on it ("the drafter
/// (its own stream) reads only this window's final rows and its own K/V"), so the two graphs run side by side. The earlier port enqueued
/// the draft behind the commit event, which put the commit graph (~0.36 ms: 36 GDN layers, 12 QSA appends, the PLE history) in front of
/// every draft on the critical path. `LELEKA_SERVE_DRAFT_AFTER_COMMIT=on` restores that order (A/B control).
pub(super) fn draft_waits_for_commit() -> bool {
    crate::settings::process().decode.draft_after_commit
}
#[cfg(test)]
pub(super) fn draft_waits_for_commit_from(value: Option<&str>) -> bool {
    crate::settings::text_is_one_of(value, &crate::settings::DRAFT_AFTER_COMMIT_ON)
}
