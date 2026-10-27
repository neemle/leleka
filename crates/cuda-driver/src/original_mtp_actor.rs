//! `strata::core::MtpDrafter` lifecycle owner (include/strata/core/mtp.hpp,
//! src/core/mtp.cpp).
//!
//! `OriginalMtpActor` (the loaded half, `original_mtp_actor_loaded.rs`) adopts
//! the genuine owners the loader produced: the retained full-forward weights
//! over the RT bank, the graph-owning `OriginalMtpDrafter` with its capture
//! stream, the INT8 draft ring it was born with, the optional draft head, and
//! the coupled host policy. It performs `idle`, `device`, `kv_restore`,
//! `set_*`, `first_needed`, `draft`/`draft_first` linkage over those owners and
//! substitutes no host metadata for them. This file keeps the settings, the
//! `max_t` rule and the destructor order that need no CUDA object.
//!
//! Original upstream d9ab8435f654c368c586340d490915f6addf56a3:
//! - include/strata/core/mtp.hpp SHA256
//!   6240600a0620805774473bfbec9cc1cf6071dd2fa4aaccfb8fb8d15c6351fc69
//! - src/core/mtp.cpp SHA256
//!   71d8a93f6edc18916a5df9954cba372833f3cfd4efd952e2aedaed089a8d3fb4
//!
//! Header defaults/setters/first_needed; cpp load:143+, bind:380+, destructor:
//! 102..128, sampling:367..378, kv_restore:677+, prefill:688+, draft:769+.
//! There is no reset(): conversation resume is `kv_restore` on the retained
//! state. This is not a numerical, serving or device-completion certificate.

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "original_mtp_actor_loaded.rs"]
mod loaded;
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
pub use loaded::{OriginalMtpActor, OriginalMtpLoadEvidence, OriginalMtpLoadMeter};


/// Original `load` default. It becomes an effective window only after actual
/// geometry/KV admission; storing this number does not select a ring.
pub const DEFAULT_WINDOW: i64 = 32768;
pub const DEFAULT_MAX_DRAFTS: i32 = 1 << 30;
pub const VERIFY_MAX_T: i32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActorRefusal {
    MaxTOutOfRange,
    PositionOverflow,
}

type ActorResult<T> = std::result::Result<T, ActorRefusal>;

/// Literal host settings. Setters intentionally do not clamp negatives, reset
/// graph caches, clear KV, change coupled setup or infer prompt length from T.
/// The successful model owner may use this value alongside its genuine drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftSettings {
    prompt_len: i64,
    max_drafts: i32,
}

impl Default for DraftSettings {
    fn default() -> Self {
        Self {
            prompt_len: 0,
            max_drafts: DEFAULT_MAX_DRAFTS,
        }
    }
}

impl DraftSettings {
    pub fn set_prompt_len(&mut self, n: i64) {
        self.prompt_len = n;
    }
    pub fn set_max_drafts(&mut self, k: i32) {
        self.max_drafts = k;
    }
    pub fn prompt_len(&self) -> i64 {
        self.prompt_len
    }
    pub fn max_drafts(&self) -> i32 {
        self.max_drafts
    }

    /// Pure scheduling arithmetic only. `effective_window` must be taken from
    /// the actual admitted KV owner, never this module's default request value.
    /// The possibly negative result is literal Original behavior, not clamped.
    pub fn first_needed(&self, effective_window: i64) -> ActorResult<i64> {
        if effective_window <= 0 || self.prompt_len <= 0 {
            return Ok(0);
        }
        self.prompt_len
            .checked_sub(effective_window)
            .and_then(|n| n.checked_sub(64))
            .ok_or(ActorRefusal::PositionOverflow)
    }

    /// Original always executes the first draft. This bound applies ONLY to
    /// continuation j>=1; it must not suppress draft0 when max_drafts<=0.
    pub fn continuation_end(&self, loaded_max_t: i32) -> ActorResult<i32> {
        validate_max_t(loaded_max_t)?;
        Ok((loaded_max_t - 1).min(self.max_drafts))
    }
}

/// Upstream 41cf05a0 (`mtp.cpp`, `max_steps = min(.., max_cells - (p + a))`): draft `j` writes its K/V at cell `draft_cell + j`
/// and the cells end at `max_cells` (the page table has no page past it), so near the context's end a round drafts only the
/// cells that exist. `continuation_end` is [`DraftSettings::continuation_end`] (the loop runs while `j < end`, draft 0 always
/// runs); the result is never above it, and at least 1 for any `draft_cell < max_cells`.
pub fn chain_end_within_cells(continuation_end: i32, draft_cell: usize, max_cells: usize) -> i32 {
    let room = i32::try_from(max_cells.saturating_sub(draft_cell)).unwrap_or(i32::MAX);
    continuation_end.min(room)
}

pub fn validate_max_t(max_t: i32) -> ActorResult<()> {
    if (1..=VERIFY_MAX_T).contains(&max_t) {
        Ok(())
    } else {
        Err(ActorRefusal::MaxTOutOfRange)
    }
}

/// Exact destructor slots of `~MtpDrafter`, in order. The loaded actor's
/// `close()` realises this order by closing the drafter (stream drain, graphs,
/// scratch/mapped owners) before the retained weights and banks; it is a plan
/// the owners satisfy, not an execution, and unknown-DMA cleanup stays with
/// those owners (they leak rather than free on an uncertain drain). Scratch
/// aliases never become independent frees. C++ has no reset() method:
/// conversation resume uses kv_restore on the retained actual state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReleaseSlot {
    DrainCaptureStream,
    PrefillGraphs,
    PrefillDeviceGraphs,
    PrefillDeviceRecords,
    RoundGraphs,
    StepGraphs,
    CoupledRoundGraphs,
    CoupledStepGraphs,
    CoupledParams,
    CoupledRing,
    CoupledInverse,
    CoupledScratch,
    MappedCoupledParams,
    MappedCoupledHistory,
    CaptureStream,
    DenseBank,
    ExpertBank,
    KvStateArena,
    ScratchArena,
    HeadLogits,
    SubsetHead,
    SubsetVocabulary,
    MappedTokens,
    MappedSteps,
    MappedPositions,
    MappedSelectedRow,
    MappedDraftOutput,
    MappedProbabilities,
}

pub(crate) const RELEASE_SLOTS: [ReleaseSlot; 28] = [
    ReleaseSlot::DrainCaptureStream,
    ReleaseSlot::PrefillGraphs,
    ReleaseSlot::PrefillDeviceGraphs,
    ReleaseSlot::PrefillDeviceRecords,
    ReleaseSlot::RoundGraphs,
    ReleaseSlot::StepGraphs,
    ReleaseSlot::CoupledRoundGraphs,
    ReleaseSlot::CoupledStepGraphs,
    ReleaseSlot::CoupledParams,
    ReleaseSlot::CoupledRing,
    ReleaseSlot::CoupledInverse,
    ReleaseSlot::CoupledScratch,
    ReleaseSlot::MappedCoupledParams,
    ReleaseSlot::MappedCoupledHistory,
    ReleaseSlot::CaptureStream,
    ReleaseSlot::DenseBank,
    ReleaseSlot::ExpertBank,
    ReleaseSlot::KvStateArena,
    ReleaseSlot::ScratchArena,
    ReleaseSlot::HeadLogits,
    ReleaseSlot::SubsetHead,
    ReleaseSlot::SubsetVocabulary,
    ReleaseSlot::MappedTokens,
    ReleaseSlot::MappedSteps,
    ReleaseSlot::MappedPositions,
    ReleaseSlot::MappedSelectedRow,
    ReleaseSlot::MappedDraftOutput,
    ReleaseSlot::MappedProbabilities,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_setters_are_literal_and_unclamped() {
        let mut s = DraftSettings::default();
        assert_eq!((s.prompt_len(), s.max_drafts()), (0, 1 << 30));
        s.set_prompt_len(-7);
        s.set_max_drafts(-3);
        assert_eq!((s.prompt_len(), s.max_drafts()), (-7, -3));
        assert_eq!(DEFAULT_WINDOW, 32768);
        assert_eq!(VERIFY_MAX_T, 8);
    }

    #[test]
    fn first_needed_is_the_header_formula_with_checked_arithmetic() {
        let mut s = DraftSettings::default();
        // no prompt or no window: 0 (header: window_ > 0 && prompt_len_ > 0)
        assert_eq!(s.first_needed(32768), Ok(0));
        s.set_prompt_len(100_000);
        assert_eq!(s.first_needed(0), Ok(0));
        assert_eq!(s.first_needed(-1), Ok(0));
        assert_eq!(s.first_needed(32768), Ok(100_000 - 32768 - 64));
        // a short prompt yields the literal NEGATIVE value, never a clamp
        s.set_prompt_len(10);
        assert_eq!(s.first_needed(32768), Ok(10 - 32768 - 64));
        s.set_prompt_len(i64::MIN + 1);
        assert_eq!(s.first_needed(1), Ok(0)); // prompt_len <= 0 short-circuits
        s.set_prompt_len(i64::MAX);
        assert_eq!(s.first_needed(i64::MIN + 1), Ok(0)); // window <= 0 short-circuits
        // the only overflow reachable: subtracting window then 64 below i64::MIN
        s.set_prompt_len(1);
        assert_eq!(s.first_needed(i64::MAX), Err(ActorRefusal::PositionOverflow));
    }

    #[test]
    fn continuation_bound_never_suppresses_draft_zero() {
        let mut s = DraftSettings::default();
        for max_t in 1..=8 {
            assert_eq!(s.continuation_end(max_t), Ok(max_t - 1));
        }
        s.set_max_drafts(2);
        assert_eq!(s.continuation_end(8), Ok(2));
        assert_eq!(s.continuation_end(2), Ok(1));
        s.set_max_drafts(0);
        assert_eq!(s.continuation_end(4), Ok(0));
        s.set_max_drafts(-5); // literal: the loop simply does not run
        assert_eq!(s.continuation_end(4), Ok(-5));
        for bad in [0, -1, 9] {
            assert_eq!(s.continuation_end(bad), Err(ActorRefusal::MaxTOutOfRange));
            assert_eq!(validate_max_t(bad), Err(ActorRefusal::MaxTOutOfRange));
        }
    }

    #[test]
    fn the_chain_stops_at_the_last_cell_that_exists() {
        // far from the end: unchanged
        for end in [-5, 0, 1, 3, 7] {
            assert_eq!(chain_end_within_cells(end, 1000, 262_144), end);
        }
        // draft j writes cell c + j: with c = max_cells - k only k drafts fit (cells c .. max_cells - 1)
        for k in 1..=10usize {
            let c = 262_144 - k;
            assert_eq!(chain_end_within_cells(7, c, 262_144), (k as i32).min(7), "k {k}");
            // the last draft's cell is inside
            let n = chain_end_within_cells(7, c, 262_144) as usize;
            assert!(c + n - 1 < 262_144);
        }
        // a cell at or past the end leaves no draft (the callers refuse such a cell before this); no overflow
        assert_eq!(chain_end_within_cells(7, 262_144, 262_144), 0);
        assert_eq!(chain_end_within_cells(7, usize::MAX, 262_144), 0);
        assert_eq!(chain_end_within_cells(7, 0, usize::MAX), 7);
    }

    #[test]
    fn destructor_slots_are_complete_ordered_and_distinct() {
        let mut seen = std::collections::HashSet::new();
        for slot in RELEASE_SLOTS {
            assert!(seen.insert(std::mem::discriminant(&slot)));
        }
        assert_eq!(seen.len(), 28);
        assert_eq!(RELEASE_SLOTS[0], ReleaseSlot::DrainCaptureStream);
        assert_eq!(RELEASE_SLOTS[27], ReleaseSlot::MappedProbabilities);
        let at = |slot| RELEASE_SLOTS.iter().position(|s| *s == slot).unwrap();
        assert!(at(ReleaseSlot::CaptureStream) < at(ReleaseSlot::DenseBank));
        assert!(at(ReleaseSlot::CoupledScratch) < at(ReleaseSlot::MappedCoupledParams));
        assert!(at(ReleaseSlot::KvStateArena) < at(ReleaseSlot::ScratchArena));
    }
}
