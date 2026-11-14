//! Methods of `OriginalCachePrefix`: `completed_slot_span`.
//! Methods of `Context`: `original_expert_cache_uniform`, `original_expert_cache_sized`.

use super::{Context, OriginalCachePrefix, OriginalExpertCache, OriginalExpertSlots, Result, State};

impl OriginalCachePrefix<'_> {
    pub(crate) fn completed_slot_span(&self, layer: usize, expert: usize) -> Result<Option<(usize, usize)>> {
        let slot = self.table.slot_of(layer, expert);
        if slot < 0 {
            return Ok(None);
        }
        let slot = slot as usize;
        if self.states.get(slot) != Some(&State::Filled) {
            return Ok(None);
        }
        Ok(Some(self.table.slot_span(slot)?))
    }
}

impl<'ctx> Context<'ctx> {
    pub fn original_expert_cache_uniform(
        &'ctx self,
        slots: usize,
        layers: usize,
        experts: usize,
        blob_bytes: usize,
    ) -> Result<OriginalExpertCache<'ctx>> {
        OriginalExpertCache::open(self, OriginalExpertSlots::uniform(slots, layers, experts, blob_bytes)?)
    }
    pub fn original_expert_cache_sized(
        &'ctx self,
        slot_bytes: &[usize],
        layers: usize,
        experts: usize,
    ) -> Result<OriginalExpertCache<'ctx>> {
        OriginalExpertCache::open(self, OriginalExpertSlots::sized(slot_bytes, layers, experts)?)
    }
}
