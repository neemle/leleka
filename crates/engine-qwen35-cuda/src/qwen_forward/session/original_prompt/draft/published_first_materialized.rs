//! Ring bookkeeping after a prompt chunk: the lower bound of the cells the draft ring has materialized (a chunk that
//! continues the range keeps the earlier bound), and the mapping of driver errors of the draft.

use super::{Error, Stage};

/// The ring's lower materialized bound after a prompt chunk `[start, end)` whose recording materialized
/// `[chunk_first, end)`. The driver reports the chunk's own bound (`cell0 + r0`); when the chunk starts where
/// the ring's materialized range already reaches (`prior_next >= start`) and recorded from its first row, the
/// range simply continues and keeps the earlier bound. A chunk that skipped its leading rows (the Original's
/// `first_needed` cut) starts a new range at its own bound. Taking the chunk's bound alone made every chunk
/// after the first look as if `[0, start)` had never been recorded, so the second chunk of every multi-chunk
/// prompt was refused (`first_materialized > end - MTP_ORIGINAL_WINDOW`).
pub(super) fn published_first_materialized(
    prior_first: usize,
    prior_next: usize,
    start: usize,
    chunk_first: usize,
    end: usize,
) -> usize {
    if chunk_first == start && prior_next >= start && prior_first <= start && start < end {
        prior_first
    } else {
        chunk_first
    }
}
/// A prompt chunk's draft publication is refused for its window when the ring would not hold the last `window` cells
/// before `end`. An idle ring (the serve drafts nothing) is never read, so the window does not matter: after a
/// conversation resume it stands at the end of the earlier prompt, a generated reply behind the target, and the next
/// chunk (a few tokens of turn tail) is shorter than the window (STRA-414: the second request of a target-only serve
/// failed with IdentityMismatch here, 252 cells after a 200-token reply).
pub(super) fn window_refused(idle: bool, first_materialized: usize, end: usize, window: usize) -> bool {
    !idle && first_materialized > end.saturating_sub(window)
}

/// The abort of a prompt transaction rolled the target back and the draft's rollback stopped at a precondition: the
/// ring is not corrupt, only unusable until the reset to the empty prompt. Any other draft error, or a target
/// rollback error, stays a failure of the executor.
pub(super) fn draft_refusal_only(target_failed: bool, draft: Option<&Error>, draft_failed_by_device: bool) -> bool {
    !target_failed && !draft_failed_by_device && draft == Some(&Error::IdentityMismatch)
}

#[cfg(test)]
mod refusal_tests {
    use super::{Error, draft_refusal_only, window_refused};
    use leleka_cuda_driver::MTP_ORIGINAL_WINDOW as W;

    #[test]
    fn a_short_tail_behind_a_reply_is_refused_only_when_the_ring_is_read() {
        // the shape of the arm B case on a long prompt: the ring ended at the earlier prompt, the resumed chunk of 252
        // cells starts after the reply and is recorded from its own first row
        let (first, end): (usize, usize) = (111_200, 111_452);
        assert!(first > end.saturating_sub(W), "the chunk does not reach back to the window start");
        assert!(window_refused(false, first, end, W), "a drafting serve needs the window");
        assert!(!window_refused(true, first, end, W), "an idle ring is never read");
    }
    #[test]
    fn a_drafting_serve_keeps_the_window_rule_for_a_long_chunk() {
        assert!(!window_refused(false, 0, 2048, W));
        assert!(!window_refused(false, 40_000 - W, 40_000, W));
        assert!(window_refused(false, 40_000 - W + 1, 40_000, W));
        // a prompt shorter than the window: any bound above 0 is refused (the case that failed on 11k-token prompts)
        assert!(window_refused(false, 11_200, 11_452, W));
        assert!(!window_refused(true, 11_200, 11_452, W));
    }
    #[test]
    fn only_a_refusal_with_an_intact_target_leaves_the_executor_alive() {
        let refusal = Error::IdentityMismatch;
        assert!(draft_refusal_only(false, Some(&refusal), false));
        assert!(!draft_refusal_only(true, Some(&refusal), false), "the target rollback failed");
        assert!(!draft_refusal_only(false, Some(&refusal), true), "the ring failed on the device");
        assert!(!draft_refusal_only(false, Some(&Error::CudaExecution), false));
        assert!(!draft_refusal_only(false, None, false), "nothing to forgive");
    }
}

pub(super) fn draft_driver_error(error: leleka_cuda_driver::Error) -> Error {
    match error {
        leleka_cuda_driver::Error::ContextMismatch => Error::IdentityMismatch,
        leleka_cuda_driver::Error::InvalidQwenShape | leleka_cuda_driver::Error::InvalidSize => Error::InvalidDimension,
        leleka_cuda_driver::Error::BudgetExceeded | leleka_cuda_driver::Error::HostAllocation => Error::InputAllocation,
        leleka_cuda_driver::Error::NonFiniteMmqOutput(_) => Error::NonFinite,
        leleka_cuda_driver::Error::UnsupportedQwenOperation => Error::Unsupported(Stage::Session),
        _ => Error::CudaExecution,
    }
}
