//! The next window's PLE rows, gathered while the GPU drafts (`LELEKA_PLE_ON_CHAIN`).
//!
//! The rows of window input `k` depend on its token and the two tokens before it, and the tokens of the window are the
//! accepted token and the draft ids, which become known one chain step at a time. The host sits blocked in
//! `cuStreamSynchronize` behind every draft step, so it gathers each row as soon as its token is known, behind the
//! step that is running; the window then finds the decoded rows in the KAR cache (`KarPleCache::gather_ahead`) and
//! only the last draft's row is gathered after the chain. The values are the ones the window would gather itself:
//! same provider, same sixteen rows.

use super::{Context, InputStage, KarPleCache, ModelBinding, OriginalServeHost, OriginalServePool, Result, profile};
use crate::settings::PleOnChain;
use leleka_cuda_driver::compute_drain::LocalDrain;

/// The token and the two before it of the next window's first input, when the rows can be gathered ahead.
#[derive(Clone, Copy)]
pub(super) struct WindowStart {
    pub(super) first: i32,
    pub(super) before: [i32; 2],
}

/// A window's rows being gathered ahead: which input is next and what precedes it.
pub(super) struct PleOnChainWork<'k, 'ctx> {
    binding: &'k ModelBinding,
    kar: &'k mut KarPleCache<'ctx>,
    context: &'ctx Context<'ctx>,
    start: WindowStart,
    next: usize,
    stopped: bool,
}

impl<'k, 'ctx> PleOnChainWork<'k, 'ctx> {
    /// Drop the rows of the round before and begin at the window's first input.
    pub(super) fn begin(
        binding: &'k ModelBinding,
        kar: &'k mut KarPleCache<'ctx>,
        context: &'ctx Context<'ctx>,
        start: WindowStart,
    ) -> Self {
        kar.forget_ahead_rows();
        Self { binding, kar, context, start, next: 0, stopped: false }
    }

    /// Gather every window row whose token is known: the first input and `drafted`'s ids. While tier-swap copies run
    /// (`swaps_running`) nothing is gathered: a small host-to-device copy queued behind them would hold the host up
    /// while it should launch the next draft step; a later call catches up. A refusal stops the gathering for this
    /// round; the window then gathers its rows itself and meets the same refusal.
    pub(super) fn gather_known(&mut self, drafted: &[i32], swaps_running: bool) {
        // window inputs: the accepted token, then the drafts; a window has at most 8 rows
        let known = (1 + drafted.len()).min(8);
        if self.stopped || self.next >= known || swaps_running {
            return;
        }
        let _span = profile::span("ple.ahead");
        // the draft stream is busy: wait for the default stream only (see `LocalDrain`)
        let _local = LocalDrain::enter();
        while self.next < known {
            if self.gather_row(drafted).is_err() {
                self.stopped = true;
                return;
            }
            self.next += 1;
        }
    }

    fn gather_row(&mut self, drafted: &[i32]) -> Result<()> {
        let token = window_input(self.start, self.next, drafted);
        let before = window_before(self.start, self.next, drafted);
        InputStage::gather_window_row_ahead(self.binding, self.kar, self.context, (token, before))
    }
}

/// Input `k` of the window: the accepted token, then the draft ids.
fn window_input(start: WindowStart, k: usize, drafted: &[i32]) -> i32 {
    if k == 0 { start.first } else { drafted[k - 1] }
}

/// The two tokens before input `k`: the window's predecessors followed by its inputs so far (what
/// `InputStage::original_window_ple` folds row by row).
fn window_before(start: WindowStart, k: usize, drafted: &[i32]) -> [i32; 2] {
    match k {
        0 => start.before,
        1 => [start.before[1], window_input(start, 0, drafted)],
        n => [window_input(start, n - 2, drafted), window_input(start, n - 1, drafted)],
    }
}

impl<'ctx, P: OriginalServePool<'ctx>> OriginalServeHost<'_, 'ctx, P> {
    /// Where the next window starts when its PLE rows may be gathered during the draft, else `None`.
    pub(super) fn ple_window_start(&mut self) -> Option<WindowStart> {
        let mode = crate::settings::process().decode.ple_on_chain;
        note_mode(mode);
        let first = self.next_input.take()?;
        if self.kar.is_none() || !enabled(mode, self.session.original_ple_required()) {
            return None;
        }
        let before = self.session.original_predecessors().ok()?;
        Some(WindowStart { first, before })
    }
}

/// The mode, once per process, on the operator log (the A/B runner's arm guard reads it).
fn note_mode(mode: PleOnChain) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if mode != PleOnChain::Off {
        ONCE.call_once(|| eprintln!("leleka-serve ple-on-chain: mode={mode:?}"));
    }
}

/// Whether the switch is on for the next window: a model with PLE rows (and, checked by the caller, a KAR cache to
/// gather through).
pub(super) fn enabled(mode: PleOnChain, ple_required: bool) -> bool {
    mode != PleOnChain::Off && ple_required
}

#[cfg(test)]
mod tests;
