//! Re-arming a parked Original verifier for the next request (ledger row Q7).
//!
//! A recorded verifier (arena, mapped staging, streams, event, the nine graphs) is bound to buffers whose ADDRESSES
//! the graphs captured, and to nothing else about a request: context length, positions and tokens are data staged
//! before every `run`. Keeping the recording across requests therefore needs the request-bound DATA put back to what
//! a fresh `OriginalVerifier::new` + `record_all` leaves, which is what this module defines:
//!
//! * [`OriginalVerifyRearm`], the seed of the next request: the session's recurrent priors (the canonical GDN image is
//!   overwritten in place, same device address) and its PLE history;
//! * [`StagedWindow`], the host's memory of the window staged last, and [`ResetPlan`], the device and mapped memory a
//!   fresh bank starts zeroed; both pure, so the tests run without a device;
//! * `OriginalVerifyBank::rearm`, which applies them and advances the bank generation so that every row and window
//!   handle of the previous request is refused.
//!
//! The verifier side (`park`, `rearm`, its preconditions and counters) is
//! `original_verify_schedule/verifier_park_rearm.rs`.
use super::{
    DeviceBuffer, Error, OriginalGdnShape, OriginalVerifyBank, OriginalVerifyLayout, Physical, Result,
    check_canonical_lengths, combine, handle, poison, transport,
};
use leleka_model_profile::KERNEL_SETS;
#[cfg(test)]
use super::{kernels, profile_stamp_words};


/// The seed of the next request: the session's recurrent priors in the canonical image's layout, and its PLE history.
#[derive(Clone, Copy)]
pub struct OriginalVerifyRearm<'s> {
    /// The recurrent states, one per linear layer, `128 * value_heads * 128` f32 each.
    pub gdn_states: &'s [&'s [f32]],
    /// The convolution histories, `channels * 3` f32 each.
    pub gdn_histories: &'s [&'s [f32]],
    /// The PLE history image, `9 * channels` f32 (the commit graph's `hist_snap` row).
    pub ple_history: &'s [f32],
}

impl OriginalVerifyRearm<'_> {
    /// Every slice has the exact length the images hold; nothing is touched before this passes.
    pub(crate) fn check_shapes(&self) -> Result<()> {
        check_canonical_lengths(self.shape()?, self.gdn_states, self.gdn_histories)
    }
    /// The compiled shape this seed is of, told by the width of its PLE history.
    fn shape(&self) -> Result<OriginalGdnShape> {
        KERNEL_SETS
            .iter()
            .map(|set| OriginalGdnShape::of(set.geometry.dims()))
            .find(|shape| self.ple_history.len() == 9 * shape.channels)
            .ok_or(Error::InvalidQwenShape)
    }
    /// The PLE history image as the little-endian bytes the device holds.
    pub(crate) fn ple_history_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(self.ple_history.len() * 4).map_err(|_| Error::HostAllocation)?;
        for value in self.ple_history {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        Ok(bytes)
    }
}

/// What the bank remembers about the window staged last: its width, first position, tokens and kept prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StagedWindow {
    pub t: usize,
    pub position: usize,
    pub tokens: [i32; 8],
    pub keep: usize,
}

impl StagedWindow {
    /// No window staged: the state of a fresh bank and of a re-armed one.
    pub(super) const EMPTY: Self = Self { t: 0, position: 0, tokens: [0; 8], keep: 0 };
}

/// The host-side bookkeeping of a bank that a re-arm resets, as a value: the staged window, the generation that
/// handles of earlier windows are checked against, and whether the GPU waits were released.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Book {
    pub staged: StagedWindow,
    pub generation: u64,
    pub released: bool,
}

impl Book {
    /// The book of the next request: nothing staged, not released, and the generation one further, so that every
    /// row and window handle minted for the previous request is refused.
    pub(super) fn rearmed(self) -> Result<Self> {
        let generation = self.generation.checked_add(1).ok_or(Error::InvalidSize)?;
        Ok(Self { staged: StagedWindow::EMPTY, generation, released: false })
    }
}

/// The memory a fresh bank starts zeroed, and so a re-armed one: every mapped staging allocation (the token, step and
/// position words, the commit record, the PLE rows, the doorbell and the three flag words, the CPU rows and output,
/// the published GPU plan), the arena (all journals, tail and history snapshots, plan copy, expert staging, the
/// logits) and, with `STRATA_VERIFY_PROFILE`, the stamp words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ResetPlan {
    pub mapped: usize,
    pub arena_bytes: usize,
    pub profile_bytes: Option<usize>,
}

impl ResetPlan {
    pub(super) fn of(layout: &OriginalVerifyLayout, profile_bytes: Option<usize>) -> Self {
        Self { mapped: layout.mapped_bytes.len(), arena_bytes: layout.bytes, profile_bytes }
    }
}

impl Physical<'_> {
    /// Put the mapped staging, the arena and the profile stamps back to zero, exactly as `initialize` left them. The
    /// device is idle (the caller parked both streams); a failed transfer poisons the context as everywhere here.
    pub(super) fn reset_to_recorded(&self) -> Result<()> {
        self.validate(self.context)?;
        let plan = ResetPlan::of(&self.layout, self.prof.as_ref().map(DeviceBuffer::len));
        for cell in self.mapped.iter().take(plan.mapped) {
            let mut slot = cell.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
            slot.as_mut().ok_or(Error::ContextPoisoned)?.initialize_zero()?;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let guard = self.context.enter()?;
        let zeroed = self.zero_device(plan);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if zeroed.as_ref().err().is_some_and(transport) || sync.is_err() || pop.is_err() {
            self.failed.set(true);
            poison(self.context)
        }
        combine(combine(zeroed, sync), pop)
    }
    /// The arena and, when present, the stamp words, zeroed inside an entered context.
    fn zero_device(&self, plan: ResetPlan) -> Result<()> {
        let arena = self.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        debug_assert_eq!(arena.len(), plan.arena_bytes);
        self.context.driver.api.zero(handle(arena)?.qwen_address(), plan.arena_bytes)?;
        if let (Some(prof), Some(bytes)) = (self.prof.as_ref(), plan.profile_bytes) {
            self.context.driver.api.zero(handle(prof)?.qwen_address(), bytes)?;
        }
        Ok(())
    }
}

impl OriginalVerifyBank<'_> {
    /// Back to what `new` leaves, for the next request over the same recording. The generation advances FIRST (as
    /// `stage` does) so every `OriginalVerifyRow` / `OriginalVerifyWindow` of the previous request is refused before
    /// any state changes; then the host memory of the staged window, `released`, the held PCIe sources and the device
    /// and mapped memory of [`ResetPlan`] are reset. `pcie_mode` and `pcie_roles` are part of the recording and stay.
    /// The device must be idle. Returns the new generation.
    pub(crate) fn rearm(&mut self) -> Result<u64> {
        self.validate_context(self.physical.context)?;
        let next = Book { staged: self.staged, generation: self.generation, released: self.released }.rearmed()?;
        self.generation = next.generation;
        self.physical.generation.set(next.generation);
        self.staged = next.staged;
        self.released = next.released;
        self.release_pcie_sources();
        self.physical.reset_to_recorded()?;
        Ok(next.generation)
    }
}

#[cfg(test)]
mod tests;
