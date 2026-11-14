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
