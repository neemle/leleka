//! The ring prefetch's pure halves: the budget, the miss ranking, the consume-once matching and the slot search, plus
//! a host model of the copy ring's stage-ahead walk with reserved (prefetched) slots.
use super::*;

fn mask(experts: &[usize]) -> ExpertMask {
    let mut m = [0u64; EXPERTS / 64];
    for &e in experts {
        mask_set(&mut m, e);
    }
    m
}

#[test]
fn the_budget_is_bounded_by_half_the_ring_and_zero_on_the_small_ring() {
    let policy = RingPrefetchPolicy::new(150, 8);
    assert_eq!(policy.budget(8), 0, "the literal 8-slot ring of the 512-row rung is never prefetched into");
    assert_eq!(policy.budget(31), 0);
    assert_eq!(policy.budget(32), 16);
    assert_eq!(policy.budget(96), 48);
    assert_eq!(policy.budget(384), 150);
    assert_eq!(RingPrefetchPolicy::new(10_000, 0), RingPrefetchPolicy { top_k: 512, window: 1 });
    assert_eq!(RingPrefetchPolicy::new(1, 1_000).window, RingPrefetchPolicy::MAX_WINDOW);
}

#[test]
fn masks_hold_exactly_the_experts_set() {
    let m = mask(&[0, 63, 64, 511, 512]);
    assert!(mask_has(&m, 0) && mask_has(&m, 63) && mask_has(&m, 64) && mask_has(&m, 511));
    assert!(!mask_has(&m, 1) && !mask_has(&m, 512), "out of range is never set");
}

#[test]
fn the_ranking_is_frequency_then_recency_then_id() {
    let mut history = MissHistory::new(4);
    history.record(3, mask(&[10, 20, 30]));
    history.record(3, mask(&[10, 40]));
    history.record(3, mask(&[10, 20, 50]));
    // 10: 3 chunks; 20: 2 (newest 3); 50: 1 (newest 3); 40: 1 (newest 2); 30: 1 (newest 1)
    assert_eq!(history.predict(3, 10, |_| false), [10, 20, 50, 40, 30]);
    assert_eq!(history.predict(3, 2, |_| false), [10, 20], "bounded by k");
    assert!(history.predict(4, 10, |_| false).is_empty(), "history is per layer");
}

#[test]
fn resident_experts_are_skipped_and_ties_break_by_id() {
    let mut history = MissHistory::new(2);
    history.record(0, mask(&[7, 5, 9]));
    assert_eq!(history.predict(0, 10, |_| false), [5, 7, 9]);
    assert_eq!(history.predict(0, 10, |e| e == 7), [5, 9], "an expert resident now is not prefetched");
}

#[test]
fn the_window_forgets_the_oldest_chunk() {
    let mut history = MissHistory::new(2);
    history.record(1, mask(&[1]));
    history.record(1, mask(&[2]));
    history.record(1, mask(&[3]));
    assert_eq!(history.depth(1), 2);
    assert_eq!(history.predict(1, 10, |_| false), [3, 2], "expert 1 left the window");
    history.record(LAYERS, mask(&[1]));
    assert!(history.predict(LAYERS, 10, |_| false).is_empty(), "an out-of-range layer is ignored");
}

#[test]
fn every_prefetched_entry_is_consumed_at_most_once_and_misses_are_dropped() {
    let prefetched = [40, 10, 20, 99];
    // sources: 10 (copy), 15 (copy), 20 (resident -> None), 40 (copy), 40 again (impossible routing, consumed once)
    let needs = [Some(10), Some(15), None, Some(40), Some(40)];
    let m = match_prefetch(&prefetched, &needs);
    assert_eq!(m.hits, [(0, 1), (3, 0)]);
    assert_eq!(m.wasted, [2, 3], "20 became resident, 99 was not routed");
    let consumed: Vec<usize> = m.hits.iter().map(|h| h.1).chain(m.wasted.iter().copied()).collect();
    let mut sorted = consumed.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, [0, 1, 2, 3], "every entry is either consumed or dropped, exactly once");
}

#[test]
fn the_slot_search_is_the_literal_order_without_reservations() {
    assert_eq!(next_unreserved_slot(5, 8, |_| false), Some(5));
    assert_eq!(next_unreserved_slot(7, 8, |s| s == 7 || s == 0), Some(1), "wraps past reserved slots");
    assert_eq!(next_unreserved_slot(0, 4, |_| true), None);
}

/// One source of the ring model: resident, a prefetch hit holding a reserved slot, or a mandatory copy.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Resident,
    Hit(usize),
    Copy,
}

#[derive(Clone, Copy, Default)]
struct ModelSlot {
    live: bool,
    gathered: bool,
    reserved: bool,
}

/// The driver's stage-ahead walk (`stream_through_ring`) with reserved slots: copies only into an unreserved slot that
/// is free or gathered, a gather releases its slot. Returns the slot each source was read from.
fn walk(slots: usize, sources: &[Kind]) -> Vec<Option<usize>> {
    let mut model = RingModel { ring: vec![ModelSlot::default(); slots], at: vec![None; sources.len()], next: 0 };
    for (i, kind) in sources.iter().enumerate() {
        if let Kind::Hit(slot) = kind {
            model.ring[*slot] = ModelSlot { live: true, gathered: false, reserved: true };
            model.at[i] = Some(*slot);
        }
    }
    let mut staged = 0usize;
    for j in 0..sources.len() {
        while staged < sources.len() && staged < j + slots {
            if sources[staged] == Kind::Copy && !model.stage(staged) {
                break; // no room: stage after the next gather
            }
            staged += 1;
        }
        assert!(staged > j, "source {j} is staged before its gather");
        model.gather(j);
    }
    model.at
}

/// The ring's slots, the slot each source reads and the next slot of the rotation.
struct RingModel {
    ring: Vec<ModelSlot>,
    at: Vec<Option<usize>>,
    next: usize,
}

impl RingModel {
    /// `stage_one`: copies source `index` into the next unreserved slot unless that one is still ungathered.
    fn stage(&mut self, index: usize) -> bool {
        let slots = self.ring.len();
        let sl = next_unreserved_slot(self.next, slots, |s| self.ring[s].reserved).expect("a free slot");
        if self.ring[sl].live && !self.ring[sl].gathered {
            return false;
        }
        self.ring[sl] = ModelSlot { live: true, gathered: false, reserved: false };
        self.at[index] = Some(sl);
        self.next = (sl + 1) % slots;
        true
    }

    /// `gather`: reads the source's slot (live and not yet gathered) and releases it.
    fn gather(&mut self, j: usize) {
        if let Some(sl) = self.at[j] {
            assert!(self.ring[sl].live && !self.ring[sl].gathered, "source {j} reads a live, ungathered slot");
            self.ring[sl].gathered = true;
            self.ring[sl].reserved = false;
        }
    }
}

#[test]
fn reserved_slots_are_never_overwritten_before_their_gather() {
    let slots = 32;
    let budget = RingPrefetchPolicy::new(150, 8).budget(slots);
    let mut sources = Vec::new();
    for i in 0..120 {
        sources.push(match i % 5 {
            0 if i / 5 < budget => Kind::Hit(i / 5),
            1 => Kind::Resident,
            _ => Kind::Copy,
        });
    }
    let at = walk(slots, &sources);
    for (i, kind) in sources.iter().enumerate() {
        match kind {
            Kind::Resident => assert_eq!(at[i], None),
            Kind::Hit(slot) => assert_eq!(at[i], Some(*slot), "a hit is consumed from its prefetched slot"),
            Kind::Copy => assert!(at[i].is_some()),
        }
    }
}

#[test]
fn without_prefetch_the_walk_is_the_literal_rotation() {
    let at = walk(8, &[Kind::Copy; 20]);
    let want: Vec<Option<usize>> = (0..20).map(|i| Some(i % 8)).collect();
    assert_eq!(at, want);
}

#[test]
fn a_ring_half_reserved_still_stages_every_copy() {
    let slots = 32;
    let mut sources: Vec<Kind> = (0..16).map(Kind::Hit).collect();
    sources.extend([Kind::Copy; 100]);
    sources.rotate_left(8); // copies before and after the hits
    let at = walk(slots, &sources);
    assert!(at.iter().all(Option::is_some));
}
