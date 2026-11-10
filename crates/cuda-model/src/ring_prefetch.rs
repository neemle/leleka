//! Pure host-side half of the EXPERIMENTAL prompt copy-ring prefetch (`LELEKA_PREFILL_RING_PREFETCH`, off by
//! default; docs/experiments/ring-prefetch.md).
//!
//! The per-layer copy ring of a prompt chunk below the expert stream's row minimum copies every routed expert the
//! arena cache does not hold, but only after the layer's router ran. The PCIe link is idle during the layer's mixer
//! (GDN / QSA). The prefetch copies, while the previous layer's tail and this layer's mixer run, the experts this layer
//! MISSED most often in its recent chunks into the ring's own stage slots. When the router result arrives a
//! prefetched expert that is routed and still not resident is consumed from its slot (no second copy); every other
//! prefetched slot is dropped. The same experts reach the same kernels in the same group order: only the time and the
//! order of the copies change.
//!
//! This module holds what needs no GPU: the policy and its slot budget, the per-layer miss history and its ranking,
//! the matching of the prefetched set against the routed one, and the stage-slot search that skips reserved slots.
use std::collections::VecDeque;

/// Experts per layer.
pub const EXPERTS: usize = 512;
/// Layers of the model.
pub const LAYERS: usize = 48;
/// A 512-bit set of experts of one layer.
pub type ExpertMask = [u64; EXPERTS / 64];
/// A ring smaller than this (the literal 8-slot ring of the 512-row rung) is never prefetched into.
pub const MIN_RING_SLOTS: usize = 32;

/// The prefetch switch: how many experts per layer at most, and over how many recent chunks the misses are counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingPrefetchPolicy {
    /// at most this many experts per layer (also bounded by half of the ring, see [`RingPrefetchPolicy::budget`])
    pub top_k: usize,
    /// the misses of the last `window` chunks of a layer are counted
    pub window: usize,
}

impl RingPrefetchPolicy {
    /// The offline study's operating point (57 % precision, 43 % of the need at K = 150 over N = 3..16 chunks).
    pub const DEFAULT_TOP_K: usize = 150;
    pub const DEFAULT_WINDOW: usize = 8;
    pub const MAX_WINDOW: usize = 64;

    /// `top_k` and `window` clamped to what the ring and the history can hold.
    pub fn new(top_k: usize, window: usize) -> Self {
        Self { top_k: top_k.min(EXPERTS), window: window.clamp(1, Self::MAX_WINDOW) }
    }

    /// The experts one layer may prefetch into a ring of `ring_slots` slots: none below [`MIN_RING_SLOTS`], else at
    /// most half the ring, so the ring's own lookahead always keeps free slots for the mandatory copies.
    pub fn budget(&self, ring_slots: usize) -> usize {
        if ring_slots < MIN_RING_SLOTS {
            return 0;
        }
        self.top_k.min(ring_slots / 2)
    }
}

/// Sets bit `expert` of `mask` (out-of-range experts are ignored).
pub fn mask_set(mask: &mut ExpertMask, expert: usize) {
    if expert < EXPERTS {
        mask[expert / 64] |= 1 << (expert % 64);
    }
}

/// Whether bit `expert` of `mask` is set.
pub fn mask_has(mask: &ExpertMask, expert: usize) -> bool {
    expert < EXPERTS && mask[expert / 64] >> (expert % 64) & 1 == 1
}

/// The missed (routed and not resident) experts of the last `window` chunks, per layer, newest last.
#[derive(Clone, Debug)]
pub struct MissHistory {
    window: usize,
    layers: Vec<VecDeque<ExpertMask>>,
}

impl MissHistory {
    pub fn new(window: usize) -> Self {
        let window = window.max(1);
        Self { window, layers: (0..LAYERS).map(|_| VecDeque::with_capacity(window)).collect() }
    }

    /// Appends one chunk's missed set of `layer`, forgetting the oldest beyond the window.
    pub fn record(&mut self, layer: usize, missed: ExpertMask) {
        let Some(chunks) = self.layers.get_mut(layer) else { return };
        if chunks.len() == self.window {
            chunks.pop_front();
        }
        chunks.push_back(missed);
    }

    /// Chunks recorded for `layer` (at most the window).
    pub fn depth(&self, layer: usize) -> usize {
        self.layers.get(layer).map_or(0, VecDeque::len)
    }

    /// At most `k` experts of `layer` ranked by how many of the recorded chunks missed them, then by the most recent
    /// chunk that missed them, then by id; experts for which `skip` holds (resident now) are left out.
    pub fn predict(&self, layer: usize, k: usize, skip: impl Fn(u32) -> bool) -> Vec<u32> {
        let Some(chunks) = self.layers.get(layer) else { return Vec::new() };
        let mut ranked: Vec<(u32, usize, usize)> = Vec::new();
        for expert in 0..EXPERTS {
            let (count, last) = Self::count_and_last(chunks, expert);
            if count > 0 && !skip(expert as u32) {
                ranked.push((expert as u32, count, last));
            }
        }
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)).then(a.0.cmp(&b.0)));
        ranked.into_iter().take(k).map(|(expert, _, _)| expert).collect()
    }

    /// `(chunks that missed expert, 1 + index of the newest one)`; `(0, 0)` when none did.
    fn count_and_last(chunks: &VecDeque<ExpertMask>, expert: usize) -> (usize, usize) {
        let mut count = 0;
        let mut last = 0;
        for (index, mask) in chunks.iter().enumerate() {
            if mask_has(mask, expert) {
                count += 1;
                last = index + 1;
            }
        }
        (count, last)
    }
}

/// How the routed sources of a layer met the prefetched set.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrefetchMatch {
    /// `(source index, prefetch entry index)`: the source is consumed from the entry's slot
    pub hits: Vec<(usize, usize)>,
    /// prefetch entries no source consumed: their slots are returned unused
    pub wasted: Vec<usize>,
}

/// Matches the prefetched experts (`prefetched[i]` is entry `i`) against the sources that need a copy:
/// `needs_copy[s]` is `Some(expert)` for a routed source that is not resident (and not staged otherwise), `None`
/// otherwise. Every entry is consumed at most once and by at most one source; an entry whose expert is not among the
/// needing sources is wasted.
pub fn match_prefetch(prefetched: &[u32], needs_copy: &[Option<u32>]) -> PrefetchMatch {
    let mut used = vec![false; prefetched.len()];
    let mut out = PrefetchMatch::default();
    for (source, expert) in needs_copy.iter().enumerate() {
        let Some(expert) = expert else { continue };
        let found = prefetched.iter().enumerate().position(|(i, e)| e == expert && !used[i]);
        if let Some(entry) = found {
            used[entry] = true;
            out.hits.push((source, entry));
        }
    }
    out.wasted = (0..prefetched.len()).filter(|i| !used[*i]).collect();
    out
}

/// The first slot from `start` (wrapping over `slots`) that `reserved` does not hold, or `None` when every slot is
/// reserved. With no reservation this is `start` itself, the literal ring order.
pub fn next_unreserved_slot(start: usize, slots: usize, reserved: impl Fn(usize) -> bool) -> Option<usize> {
    (0..slots).map(|step| (start + step) % slots).find(|slot| !reserved(*slot))
}

#[cfg(test)]
#[path = "ring_prefetch/tests.rs"]
mod tests;
