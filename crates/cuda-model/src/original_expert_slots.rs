//! Exact host slot/admission/loan arithmetic from Original ExpertCache and
//! generate.cpp. This table never certifies device bytes or a completed refill.
use crate::{Error, Result};

pub struct OriginalExpertSlots {
    n_layers: usize,
    n_expert: usize,
    slots: usize,
    blob: usize,
    offsets: Option<Vec<usize>>,
    residency: Vec<i32>,
    next_free: usize,
    layer_next: Vec<usize>,
    per_layer: bool,
    admitted: usize,
}

/// What `choose_loan` is asked for: the requested chunk, the auto mode with its bounds, the lend percentage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoanRequest {
    pub requested: usize,
    pub is_auto: bool,
    pub auto_max: usize,
    pub context: usize,
    pub lend_percent: usize,
}

fn vec_of<T: Clone>(count: usize, value: T) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result.try_reserve_exact(count).map_err(|_| Error::HostAllocation)?;
    result.resize(count, value);
    Ok(result)
}

impl OriginalExpertSlots {
    pub fn uniform(slots: usize, layers: usize, experts: usize, blob: usize) -> Result<Self> {
        if slots == 0 || layers == 0 || experts == 0 || blob == 0 || slots > i32::MAX as usize {
            return Err(Error::InvalidSize);
        }
        slots.checked_mul(blob).ok_or(Error::InvalidSize)?;
        let entries = layers.checked_mul(experts).ok_or(Error::InvalidSize)?;
        let residency = vec_of(entries, -1)?;
        let mut result = Self {
            n_layers: layers,
            n_expert: experts,
            slots,
            blob,
            offsets: None,
            residency,
            next_free: 0,
            layer_next: vec_of(layers, 0)?,
            per_layer: false,
            admitted: 0,
        };
        result.reset_layer_cursors();
        Ok(result)
    }
    pub fn sized(sizes: &[usize], layers: usize, experts: usize) -> Result<Self> {
        if sizes.is_empty() || sizes.contains(&0) {
            return Err(Error::InvalidSize);
        }
        let offsets = Self::aligned_offsets(sizes)?;
        let mut table =
            Self::uniform(sizes.len(), layers, experts, sizes.iter().copied().max().ok_or(Error::InvalidSize)?)?;
        table.offsets = Some(offsets);
        Ok(table)
    }
    fn aligned_offsets(sizes: &[usize]) -> Result<Vec<usize>> {
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(sizes.len().checked_add(1).ok_or(Error::InvalidSize)?)
            .map_err(|_| Error::HostAllocation)?;
        offsets.push(0usize);
        for size in sizes {
            let aligned = size.checked_add(255).ok_or(Error::InvalidSize)? & !255;
            offsets.push(
                offsets.last().copied().ok_or(Error::InvalidSize)?.checked_add(aligned).ok_or(Error::InvalidSize)?,
            );
        }
        Ok(offsets)
    }
    fn reset_layer_cursors(&mut self) {
        let q = self.slots / self.n_layers;
        for (layer, cursor) in self.layer_next.iter_mut().enumerate() {
            *cursor = layer * q;
        }
    }
    pub fn bytes(&self) -> usize {
        self.offsets.as_ref().map_or(self.slots * self.blob, |v| *v.last().unwrap())
    }
    pub fn slots(&self) -> usize {
        self.slots
    }
    pub fn resident(&self) -> usize {
        if self.per_layer { self.admitted } else { self.next_free }
    }
    pub fn set_per_layer_admission(&mut self, on: bool) {
        self.per_layer = on;
    }
    pub fn per_layer_admission(&self) -> bool {
        self.per_layer
    }
    pub fn layer_slot_range(&self, layer: usize) -> (usize, usize) {
        if layer >= self.n_layers {
            return (0, 0);
        }
        let q = self.slots / self.n_layers;
        (layer * q, if layer == self.n_layers - 1 { self.slots } else { (layer + 1) * q })
    }
    /// Every (layer, expert) of the table was admitted to a slot: the whole routed set is placed in the cache.
    pub fn admits_every_expert(&self) -> bool {
        self.residency.iter().all(|&slot| slot >= 0)
    }
    pub fn slot_of(&self, layer: usize, expert: usize) -> i32 {
        if layer >= self.n_layers || expert >= self.n_expert {
            return -1;
        }
        self.residency[layer * self.n_expert + expert]
    }
    pub fn admit(&mut self, layer: usize, expert: usize) -> i32 {
        if layer >= self.n_layers || expert >= self.n_expert {
            return -1;
        }
        let at = layer * self.n_expert + expert;
        if self.residency[at] != -1 {
            return self.residency[at];
        }
        let slot = if self.per_layer {
            let (_, hi) = self.layer_slot_range(layer);
            let next = self.layer_next[layer];
            if next >= hi {
                return -1;
            }
            self.layer_next[layer] += 1;
            self.admitted += 1;
            next
        } else {
            if self.next_free >= self.slots {
                return -1;
            }
            let next = self.next_free;
            self.next_free += 1;
            next
        };
        self.residency[at] = slot as i32;
        slot as i32
    }
    /// generate.cpp's adaptive tier: `in` takes the slot `out` held, in the same layer (`host_res[out] =
    /// kNotResident`, `host_res[in] = slot` once the copy landed). Only the residency moves; admission
    /// cursors are unchanged, so the slot stays inside its layer's range.
    pub fn reassign(&mut self, slot: usize, from: (usize, usize), to: (usize, usize)) -> Result<()> {
        if from.0 != to.0
            || from.0 >= self.n_layers
            || from.1 >= self.n_expert
            || to.1 >= self.n_expert
            || slot >= self.slots
        {
            return Err(Error::InvalidSize);
        }
        let (old, new) = (from.0 * self.n_expert + from.1, to.0 * self.n_expert + to.1);
        if self.residency[old] != slot as i32 || self.residency[new] != -1 {
            return Err(Error::InvalidSize);
        }
        self.residency[old] = -1;
        self.residency[new] = slot as i32;
        Ok(())
    }
    pub fn slot_span(&self, slot: usize) -> Result<(usize, usize)> {
        if slot >= self.slots {
            return Err(Error::InvalidSize);
        }
        Ok(match &self.offsets {
            Some(offsets) => (offsets[slot], offsets[slot + 1] - offsets[slot]),
            None => (slot * self.blob, self.blob),
        })
    }
    /// Literal lend_slots: consume the suffix of actual physical sized slots.
    pub fn lend_slots(&self, bytes_needed: usize) -> Result<usize> {
        if bytes_needed == 0 {
            return Ok(0);
        }
        if let Some(offsets) = &self.offsets {
            let mut k = 0;
            while k < self.slots && self.bytes() - offsets[self.slots - k] < bytes_needed {
                k += 1;
            }
            Ok(k)
        } else {
            Ok(bytes_needed.checked_add(self.blob - 1).ok_or(Error::InvalidSize)? / self.blob)
        }
    }
    /// Includes the exact128-slot floor and85/90-percent rule from plan_lend.
    /// `needed` computes Original's real bytes_needed for each candidate chunk.
    pub fn choose_loan(
        &self,
        request: LoanRequest,
        mut needed: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Option<(usize, usize)>> {
        let LoanRequest { requested, is_auto, auto_max, context, lend_percent } = request;
        if is_auto {
            self.choose_auto_loan(auto_max, context, lend_percent, &mut needed)
        } else {
            self.choose_fixed_loan(requested, lend_percent, &mut needed)
        }
    }
    fn loan_fits(&self, k: usize, percent: bool, lend_percent: usize) -> Result<bool> {
        let keep = k.checked_add(128).ok_or(Error::InvalidSize)? <= self.slots;
        let ratio = !percent
            || k.checked_mul(100).ok_or(Error::InvalidSize)?
                <= lend_percent.checked_mul(self.slots).ok_or(Error::InvalidSize)?;
        Ok(keep && ratio)
    }
    fn choose_auto_loan(
        &self,
        auto_max: usize,
        context: usize,
        lend_percent: usize,
        needed: &mut impl FnMut(usize) -> Result<usize>,
    ) -> Result<Option<(usize, usize)>> {
        for capacity in [32768, 16384, 8192, 6144, 4096, 3072, 2048, 1024, 512, 256] {
            if capacity > 8192 && (capacity > auto_max || capacity > context) {
                continue;
            }
            let k = self.lend_slots(needed(capacity)?)?;
            if self.loan_fits(k, true, lend_percent)? {
                return Ok(Some((capacity, k)));
            }
        }
        Ok(None)
    }
    fn choose_fixed_loan(
        &self,
        requested: usize,
        lend_percent: usize,
        needed: &mut impl FnMut(usize) -> Result<usize>,
    ) -> Result<Option<(usize, usize)>> {
        let mut capacity = requested;
        while capacity >= 256 {
            let k = self.lend_slots(needed(capacity)?)?;
            if self.loan_fits(k, false, lend_percent)? {
                return Ok(Some((capacity, k)));
            }
            capacity /= 2;
        }
        Ok(None)
    }
    pub fn loan_span(&self, slots: usize) -> Result<(usize, usize)> {
        if slots == 0 || slots > self.slots {
            return Err(Error::InvalidSize);
        }
        let first = self.slots - slots;
        let (offset, _) = self.slot_span(first)?;
        Ok((offset, self.bytes() - offset))
    }
}

#[cfg(test)]
mod admits_every_expert_tests {
    use super::OriginalExpertSlots;

    #[test]
    fn the_table_admits_every_expert_only_once_the_last_pair_has_a_slot() {
        let mut table = OriginalExpertSlots::uniform(5, 2, 2, 64).unwrap();
        for (layer, expert) in [(0, 0), (0, 1), (1, 1)] {
            assert!(table.admit(layer, expert) >= 0);
            assert!(!table.admits_every_expert(), "({layer}, {expert}) leaves a pair without a slot");
        }
        assert!(table.admit(1, 0) >= 0);
        assert!(table.admits_every_expert());
    }
}
