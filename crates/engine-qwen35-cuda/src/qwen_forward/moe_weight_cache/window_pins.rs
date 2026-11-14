//! The shared experts a kept decode graph set reads in place (`LELEKA_DECODE_GRAPH_REUSE`, ledger row Q7).
//!
//! The window graphs hold the device addresses of the shared-expert tensors of all 48 layers. The assembly keeps the
//! allocations alive through its handles, but while a graph set is held across requests the prompt path should not even
//! evict them (the cache would load them again at new addresses and the held copies would stay as dead weight):
//! `pin_for_window` makes the cache skip them when it needs room, the same rule as the profile's permanent pool.
//! `window_keys` remembers which entries a window reads; freeing one of them (only possible while unpinned) and
//! releasing the pins both bump `weights_epoch`, which is part of the graph key, so a set recorded before is retired.
//! Everything is `&self` (cells): the assembly holds the cache by shared reference while a request runs.
use super::{
    AdaptiveWitness, BindingIdentity, BoundExpert, Cell, Context, DeviceBuffer, DeviceRef, Error, FixedMtpWeights,
    HashMap, LearnedMainWitness, LruIndex, MmqChunkRequest, MmqFormat, MmqWeights, MmqWorkspace, ModelBinding,
    MoeExpertSelection, MoeExpertWeights, MoeMatrixRole, MoeWeightCache, MoeWeightDescriptor, MtpExpertPicks,
    MtpHeadSources, MtpInputWorkspace, MtpKind, MtpKvClaim, MtpKvResident, MtpRole, MtpStepSite,
    PREFILL_STREAM_OVERRIDE, PendingMtpKv, PreparedUpdates, PromptWeightOwners, Rc, RefCell, Result,
    RetainedOriginalMtpWeights, RoutedFiniteStage, RoutedGroupWorkspace, RoutedStageFiniteGuard, SharedKeys,
    SharedPermanentWitness, SharedTailRow, SharedWeightsRequest, SourceMatrix, TripletLoanRequest, window_pins,
};

/// The entries a window reads, and whether the cache currently protects them.
#[derive(Default)]
pub(super) struct WindowPins {
    keys: std::collections::HashSet<MoeWeightDescriptor>,
    pinned: bool,
}

impl<'ctx> MoeWeightCache<'ctx> {
    /// Keep the shared experts `keys` (from `ensure_original_verify_shared`) resident until `unpin_window`.
    pub(in crate::qwen_forward) fn pin_for_window(&self, keys: &[[MoeWeightDescriptor; 4]]) -> Result<()> {
        if keys.iter().flatten().any(|key| !self.main.contains_key(key)) {
            return Err(Error::IdentityMismatch);
        }
        let mut pins = self.window_pins.borrow_mut();
        pins.keys = keys.iter().flatten().copied().collect();
        pins.pinned = true;
        Ok(())
    }

    /// Release the pins: the entries can be evicted again, so a graph set that read them is no longer replayable.
    pub(in crate::qwen_forward) fn unpin_window(&self) {
        let mut pins = self.window_pins.borrow_mut();
        if std::mem::take(&mut pins.pinned) {
            self.raw_evictions.set(self.raw_evictions.get().wrapping_add(1));
        }
    }

    /// Entries of the window freed so far, plus the pins released: unchanged between two requests means every tensor a
    /// window graph read is still the live entry.
    pub(in crate::qwen_forward) fn weights_epoch(&self) -> u64 {
        self.raw_evictions.get()
    }

    pub(super) fn window_pinned(&self, key: &MoeWeightDescriptor) -> bool {
        let pins = self.window_pins.borrow();
        pins.pinned && pins.keys.contains(key)
    }

    /// Account an entry the cache is about to free: freeing one a window reads moves the epoch.
    pub(super) fn note_eviction(&self, key: &MoeWeightDescriptor) {
        if self.window_pins.borrow().keys.contains(key) {
            self.raw_evictions.set(self.raw_evictions.get().wrapping_add(1));
        }
    }
}
