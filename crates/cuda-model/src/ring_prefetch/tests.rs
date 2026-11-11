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
    assert_eq!(RingPrefetchPolicy::new(10_000, 0), RingPrefetchPolicy { top_k: 512, window: 1, detach_drains: false });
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

/// The copy ring's slot bookkeeping driven by the same functions the driver's `Ring` calls (`stage_needed`,
/// `stage_target`, `SlotState`): the slots, the slot each source reads and the next slot of the rotation.
struct RingModel {
    ring: Vec<SlotState>,
    kinds: Vec<Kind>,
    at: Vec<Option<usize>>,
    next: usize,
}

impl RingModel {
    /// The ring after `adopt_prefetch`: every hit's slot is reserved for its source.
    fn new(slots: usize, kinds: &[Kind]) -> Self {
        let mut model = Self {
            ring: vec![SlotState::default(); slots],
            kinds: kinds.to_vec(),
            at: vec![None; kinds.len()],
            next: 0,
        };
        for (i, kind) in kinds.iter().enumerate() {
            if let Kind::Hit(slot) = kind {
                model.ring[*slot] = SlotState::PREFETCHED;
                model.at[i] = Some(*slot);
            }
        }
        model
    }

    /// `Ring::stage_room`: always true without reserved slots (the literal ring).
    fn room(&self, index: usize) -> bool {
        let found = stage_target(self.ring.len(), self.next, |s| self.ring[s]).is_ok();
        let free = self.ring.iter().any(|s| !s.reserved && (!s.live || s.gathered));
        assert_eq!(found, free, "stage_target refuses only when no unreserved slot is free (PET.1)");
        self.kinds[index] != Kind::Copy || found
    }

    /// `Ring::stage_one`.
    fn stage(&mut self, index: usize) -> Result<(), RingRefusal> {
        let kind = self.kinds[index];
        let prefetched = matches!(kind, Kind::Hit(_));
        if !stage_needed(kind == Kind::Resident, prefetched, self.at[index].is_some())? {
            return Ok(());
        }
        let sl = stage_target(self.ring.len(), self.next, |s| self.ring[s])?;
        let target = self.ring[sl];
        assert!(!target.reserved && !(target.live && !target.gathered), "source {index} overwrites slot {sl}");
        self.ring[sl].staged();
        self.at[index] = Some(sl);
        self.next = (sl + 1) % self.ring.len();
        Ok(())
    }

    /// `Ring::gather` / `after_gather`.
    fn gather(&mut self, j: usize) -> Result<(), RingRefusal> {
        if self.kinds[j] == Kind::Resident {
            return Ok(());
        }
        let sl = self.at[j].ok_or(RingRefusal::GatherNoSlot)?;
        self.ring[sl].check_gather()?;
        self.ring[sl].gathered();
        Ok(())
    }
}

/// The driver's stage-ahead walk (`stream_through_ring`); returns the slot each source was read from.
fn walk(slots: usize, kinds: &[Kind]) -> Vec<Option<usize>> {
    let mut model = RingModel::new(slots, kinds);
    let mut staged = 0usize;
    for j in 0..kinds.len() {
        while staged < kinds.len() && staged < j + slots && model.room(staged) {
            model.stage(staged).expect("stage_one refused");
            staged += 1;
        }
        assert!(staged > j, "source {j} is staged before its gather");
        model.gather(j).expect("gather refused");
    }
    model.at
}

#[test]
fn reserved_slots_are_never_overwritten_before_their_gather() {
    let slots = 32;
    let budget = RingPrefetchPolicy::new(150, 8).budget(slots);
    let kinds: Vec<Kind> = (0..120)
        .map(|i| match i % 5 {
            0 if i / 5 < budget => Kind::Hit(i / 5),
            1 => Kind::Resident,
            _ => Kind::Copy,
        })
        .collect();
    let at = walk(slots, &kinds);
    for (i, kind) in kinds.iter().enumerate() {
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
    let mut kinds: Vec<Kind> = (0..16).map(Kind::Hit).collect();
    kinds.extend([Kind::Copy; 100]);
    kinds.rotate_left(8); // copies before and after the hits
    assert!(walk(32, &kinds).iter().all(Option::is_some));
}

#[test]
fn a_prefetched_source_is_never_staged_again() {
    let mut model = RingModel::new(8, &[Kind::Hit(3), Kind::Copy]);
    model.stage(0).expect("a prefetched source needs no stage copy");
    assert_eq!((model.at[0], model.ring[3]), (Some(3), SlotState::PREFETCHED), "its slot and state are untouched");
    model.stage(1).unwrap();
    assert_eq!(model.at[1], Some(0), "the next copy skips nothing but the reserved slot 3");
    assert_eq!(stage_needed(false, false, true), Err(RingRefusal::SourceAlreadyStaged));
    assert_eq!(stage_needed(false, true, true), Ok(false));
    assert_eq!(stage_needed(true, false, false), Ok(false));
}

#[test]
fn a_reserved_slot_is_skipped_until_its_gather_then_reused() {
    let mut ring = [SlotState::PREFETCHED, SlotState::default(), SlotState::default()];
    assert_eq!(stage_target(3, 0, |s| ring[s]), Ok(1), "slot 0 is reserved");
    ring[1].staged();
    ring[2].staged();
    assert_eq!(stage_target(3, 1, |s| ring[s]), Err(RingRefusal::SlotNotGathered), "1 holds an unread copy");
    assert!(ring[0].gathered(), "the gather releases the reservation");
    assert_eq!(stage_target(3, 0, |s| ring[s]), Ok(0), "a gathered slot takes the next copy");
    let all = [SlotState::PREFETCHED; 2];
    assert_eq!(stage_target(2, 0, |s| all[s]), Err(RingRefusal::AllSlotsReserved));
}

#[test]
fn a_gather_reads_a_slot_exactly_once() {
    let mut slot = SlotState::default();
    assert_eq!(slot.check_gather(), Err(RingRefusal::GatherSlotNotLive));
    slot.staged();
    assert_eq!(slot.check_gather(), Ok(()));
    assert!(!slot.gathered(), "a staged slot was not reserved");
    assert_eq!(slot.check_gather(), Err(RingRefusal::GatherSlotGathered));
    let mut model = RingModel::new(4, &[Kind::Copy]);
    assert_eq!(model.gather(0), Err(RingRefusal::GatherNoSlot), "a gather before the stage copy is refused");
}

#[test]
fn every_refusal_has_its_own_trace_name() {
    use RingRefusal::*;
    let all =
        [SourceAlreadyStaged, AllSlotsReserved, SlotNotGathered, GatherNoSlot, GatherSlotNotLive, GatherSlotGathered];
    let mut names: Vec<&str> = all.iter().map(|r| r.check()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), all.len());
}

#[test]
fn the_drains_stay_context_wide_unless_detached() {
    let policy = RingPrefetchPolicy::new(150, 8);
    assert!(!policy.detach_drains);
    assert!(policy.with_detached_drains(true).detach_drains);
}

/// A small deterministic generator for the randomized ring walks.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
}

/// `sources` routed experts on `slots` stage slots: about a tenth resident, and the prefetch's `budget` entries in
/// slots `0..budget`, each consumed (a hit) with probability ~55 % by a random copy source among the first ones.
fn prefetched_layer(seed: u64, sources: usize, slots: usize) -> Vec<Kind> {
    let mut rng = Lcg(seed);
    let mut kinds: Vec<Kind> =
        (0..sources).map(|_| if rng.below(10) == 0 { Kind::Resident } else { Kind::Copy }).collect();
    let budget = RingPrefetchPolicy::new(150, 8).budget(slots);
    for slot in 0..budget {
        if rng.below(100) < 55 {
            let source = rng.below(sources.min(300));
            if kinds[source] == Kind::Copy {
                kinds[source] = Kind::Hit(slot);
            }
        }
    }
    kinds
}

#[test]
fn more_sources_than_slots_with_prefetch_hits_never_stage_onto_an_unread_slot() {
    // PET.1: layers 46/47 route 410-460 experts on the 384-slot ring; the stage order wraps past the hits
    for seed in 0..200 {
        let kinds = prefetched_layer(seed, 460, 384);
        let at = walk(384, &kinds);
        for (i, kind) in kinds.iter().enumerate() {
            match kind {
                Kind::Resident => assert_eq!(at[i], None),
                Kind::Hit(slot) => assert_eq!(at[i], Some(*slot), "seed {seed}: hit {i} reads its prefetched slot"),
                Kind::Copy => assert!(at[i].is_some(), "seed {seed}: copy {i} was staged"),
            }
        }
    }
}

#[test]
fn the_next_slot_in_order_may_be_unread_after_hits_and_the_search_skips_it() {
    // slot 1 holds an unread copy (an earlier source), slot 2 is free: the literal "next in order" would be refused
    let mut ring = [SlotState::default(); 4];
    ring[0].staged();
    ring[0].gathered();
    ring[1].staged();
    assert_eq!(stage_target(4, 1, |s| ring[s]), Ok(2));
    ring[2].staged();
    ring[3].staged();
    assert_eq!(stage_target(4, 1, |s| ring[s]), Ok(0), "wraps to the gathered slot");
}

#[test]
fn every_size_and_seed_keeps_the_ring_sound() {
    for (sources, slots) in [(40, 32), (100, 32), (200, 96), (460, 384), (512, 384), (300, 384)] {
        for seed in 0..50 {
            let kinds = prefetched_layer(seed, sources, slots);
            assert!(walk(slots, &kinds).iter().zip(&kinds).all(|(at, k)| at.is_some() == (*k != Kind::Resident)));
        }
    }
}
