//! Canonical Original INT8 draft owner. Actual immutable driver snapshots are
//! bound to the real target branch; end metadata never invents older KV cells.
use super::{
    BindingIdentity, DenseWeightCache, Error, ModelBinding, OriginalPromptTxn, QwenSession, Result, Stage,
    TargetStepOrigin,
};
use leleka_cuda_driver::{CompletedDraftKv, CompletedOriginalMtpDraft, Context, MtpInt8Snapshot, MtpOriginalInt8};

pub(in crate::qwen_forward) struct OriginalDraftSession<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    origin: TargetStepOrigin,
    ring: Option<MtpOriginalInt8<'ctx>>,
    snapshot: MtpInt8Snapshot,
    first_materialized: usize,
    failed: bool,
    /// The serve policy drafts nothing: the ring is not advanced after the prompt, so it may stand behind the target.
    idle: bool,
    /// The ring was marked failed by a refusal that touched nothing (a rollback precondition), not by a device error:
    /// the reset to the empty prompt heals it.
    refused: bool,
}
pub(in crate::qwen_forward) struct OriginalDraftCheckpoint {
    binding: BindingIdentity,
    origin: TargetStepOrigin,
    snapshot: MtpInt8Snapshot,
    first_materialized: usize,
}
/// Exclusive canonical loan is held until all target permits are prepared and
/// CUDA has completed. Publication below is only infallible assignment.
pub(super) struct OriginalDraftPublication<'a, 'ctx> {
    owner: &'a mut OriginalDraftSession<'ctx>,
    snapshot: MtpInt8Snapshot,
    first_materialized: usize,
}
#[cfg(test)]
mod first_materialized_tests {
    use super::published_first_materialized as lower;
    use leleka_cuda_driver::MTP_ORIGINAL_WINDOW as W;
    /// Walk a whole prompt in chunks the way `prefill_actions` does and check every publication's bound.
    fn walk(prompt: usize, chunk: usize) -> Vec<(usize, usize)> {
        let (mut first, mut next) = (0usize, 0usize);
        let mut out = Vec::new();
        let mut start = 0;
        while start < prompt - 1 {
            let end = (start + chunk).min(prompt - 1);
            // with_pending_ring: first_needed = end - window; the driver records from max(first_needed, start)
            let chunk_first = end.saturating_sub(W).max(start);
            first = lower(first, next, start, chunk_first, end);
            next = end;
            out.push((first, end));
            start = end;
        }
        out
    }
    #[test]
    fn contiguous_chunks_keep_the_rings_lower_bound() {
        // the 8000-token prompt of job 311: four 2048-row chunks
        for (first, end) in walk(8000, 2048) {
            assert_eq!(first, 0);
            assert!(first <= end.saturating_sub(W));
        }
        // the 40000-token prompt of job 310: twenty chunks, past the 32768-cell window
        for (first, end) in walk(40000, 2048) {
            assert!(first <= end.saturating_sub(W), "{first} {end}");
        }
        assert_eq!(lower(0, 2048, 2048, 2048, 4096), 0);
    }
    #[test]
    fn a_chunk_that_skipped_rows_or_left_a_gap_starts_a_new_range() {
        assert_eq!(lower(0, 2048, 2048, 2100, 4096), 2100); // leading rows skipped
        assert_eq!(lower(0, 1024, 2048, 2048, 4096), 2048); // the ring did not reach the chunk's start
        assert_eq!(lower(0, 0, 0, 0, 2048), 0); // first chunk
    }
    #[test]
    fn the_old_rule_refused_the_second_chunk() {
        // what publication checked before: the chunk's own bound against the window
        let (start, end) = (2048usize, 4096usize);
        assert!(start > end.saturating_sub(W));
        assert!(lower(0, start, start, start, end) <= end.saturating_sub(W));
    }
}

mod window_origins;
pub(in crate::qwen_forward) use window_origins::WindowOrigins;
mod original_draft_checkpoint;
mod original_draft_session_ring_restore;
mod published_first_materialized;
use published_first_materialized::{draft_driver_error, window_refused};
use published_first_materialized::published_first_materialized;
