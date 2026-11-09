//! The shared experts a kept decode graph set reads in place (`LELEKA_DECODE_GRAPH_REUSE`, ledger row Q7).
//!
//! The window graphs hold the device addresses of the shared-expert tensors of all 48 layers. While a graph set is held
//! across requests the prompt path must not free them: `pin_for_window` makes the cache skip them when it needs room
//! (the same rule as the profile's permanent pool), and `raw_evictions` counts every raw entry the cache did free, so a
//! graph set recorded before such an eviction is never replayed (the count is part of the graph key's weights epoch).
use super::*;

impl<'ctx> MoeWeightCache<'ctx> {
    /// Keep the shared experts `keys` (from `ensure_original_verify_shared`) resident until `unpin_window`.
    pub(in crate::qwen_forward) fn pin_for_window(&mut self, keys: &[[MoeWeightDescriptor; 4]]) -> Result<()> {
        if keys.iter().flatten().any(|key| !self.main.contains_key(key)) {
            return Err(Error::IdentityMismatch);
        }
        self.window_pins.extend(keys.iter().flatten().copied());
        Ok(())
    }

    /// Release the pins: the entries can be evicted again, so a graph set that read them is no longer replayable.
    pub(in crate::qwen_forward) fn unpin_window(&mut self) {
        if !self.window_pins.is_empty() {
            self.window_pins.clear();
            self.raw_evictions = self.raw_evictions.wrapping_add(1);
        }
    }

    /// Raw entries freed so far, plus the pins released: unchanged between two requests means every address a window
    /// graph read is still the same live buffer.
    pub(in crate::qwen_forward) fn weights_epoch(&self) -> u64 {
        self.raw_evictions
    }

    /// Account an entry the cache is about to free (the window reads raw entries only).
    pub(super) fn note_eviction(&mut self, weight: &EncodedWeight<'ctx>) {
        if matches!(weight, EncodedWeight::Raw(_)) {
            self.raw_evictions = self.raw_evictions.wrapping_add(1);
        }
    }
}
