//! Pins the resident-row LRU of the KAR PLE cache: gather planning equals a full-scan reference on random
//! sequences, chunks and gathers interleaved keep every row in its own slot, and eviction examines a handful of
//! queue items, not the whole cache.

use super::{Lookup, Residents, SLOTS, assign_slots, lookup_rows, plan_gather, publish_gather};
use std::collections::HashMap;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Half the draws from a hot set, the rest from the whole universe.
    fn row(&mut self, hot: u64, universe: u64) -> u64 {
        if self.next().is_multiple_of(2) { self.next() % hot } else { self.next() % universe }
    }
}

/// The previous implementation, kept as the reference: a plain map scanned in full for every victim.
struct Scan {
    map: HashMap<u64, (u32, u64)>,
    next_slot: u32,
    age: u64,
    capacity: u32,
}
impl Scan {
    fn new(capacity: u32) -> Self {
        Self { map: HashMap::new(), next_slot: 0, age: 0, capacity }
    }
    /// The full-scan victim: the oldest row neither named by `rows` nor already a victim of this gather.
    fn victim(&self, rows: &[u64; 16], misses: &[OldMiss]) -> (u32, Option<u64>) {
        let (victim, (slot, _)) = self
            .map
            .iter()
            .filter(|(r, _)| !rows.contains(r) && !misses.iter().any(|m| m.2 == Some(**r)))
            .min_by_key(|(_, e)| e.1)
            .unwrap();
        (*slot, Some(*victim))
    }
    /// The slot choice of one gather: (selected slots, misses, the new `next_slot`).
    fn plan(&self, rows: &[u64; 16]) -> ([u32; 16], Vec<OldMiss>, u32) {
        let mut misses = Vec::<OldMiss>::new();
        let mut selected = [0u32; 16];
        let mut next_slot = self.next_slot;
        for (i, row) in rows.iter().enumerate() {
            if let Some(&(slot, _)) = self.map.get(row) {
                selected[i] = slot;
                continue;
            }
            if let Some(m) = misses.iter().find(|m| m.0 == *row) {
                selected[i] = m.1;
                continue;
            }
            let (slot, victim) = if next_slot < self.capacity {
                next_slot += 1;
                (next_slot - 1, None)
            } else {
                self.victim(rows, &misses)
            };
            selected[i] = slot;
            misses.push((*row, slot, victim));
        }
        (selected, misses, next_slot)
    }
    /// (selected slots, misses as (row, slot, victim)) exactly as `KarPleCache::gather` chose them before the recency
    /// queue.
    fn gather(&mut self, rows: &[u64; 16]) -> ([u32; 16], Vec<OldMiss>) {
        let (selected, misses, next_slot) = self.plan(rows);
        for m in &misses {
            if let Some(v) = m.2 {
                self.map.remove(&v);
            }
            self.map.insert(m.0, (m.1, 0));
        }
        for (i, row) in rows.iter().enumerate() {
            self.map.get_mut(row).unwrap().1 = self.age + i as u64 + 1;
        }
        self.next_slot = next_slot;
        self.age += 16;
        (selected, misses)
    }
}
type OldMiss = (u64, u32, Option<u64>);

/// The device side: what a scatter writes into a slot is the row's own packet (here the row number), so a gathered
/// row is right exactly when its slot holds its own number.
struct Device(Vec<u64>);

fn token(rng: &mut Rng, hot: u64, universe: u64) -> [u64; 16] {
    std::array::from_fn(|_| rng.row(hot, universe))
}

/// The new queue and the old full scan run in lockstep on the same gathers.
struct Lockstep {
    capacity: u32,
    old: Scan,
    new: Residents,
    next_slot: u32,
    age: u64,
    device: Device,
    evictions: usize,
}
impl Lockstep {
    fn new(capacity: u32) -> Self {
        Self {
            capacity,
            old: Scan::new(capacity),
            new: Residents::default(),
            next_slot: 0,
            age: 0,
            device: Device(vec![u64::MAX; capacity as usize]),
            evictions: 0,
        }
    }
    fn step(&mut self, rows: &[u64; 16], step: usize) {
        let (old_selected, old_misses) = self.old.gather(rows);
        let plan = plan_gather(&self.new, self.next_slot, self.capacity, rows).unwrap();
        assert_eq!(plan.selected, old_selected, "step {step}");
        let planned: Vec<_> = plan.misses.iter().map(|m| (m.row, m.slot, m.victim)).collect();
        assert_eq!(planned, old_misses, "step {step}");
        self.evictions += planned.iter().filter(|m| m.2.is_some()).count();
        for m in &plan.misses {
            self.device.0[m.slot as usize] = m.row;
        }
        publish_gather(&mut self.new, &plan.misses, rows, self.age);
        self.next_slot = plan.next_slot;
        self.age += 16;
        for (i, row) in rows.iter().enumerate() {
            let slot = plan.selected[i] as usize;
            assert_eq!(self.device.0[slot], *row, "step {step} position {i}: wrong row in the slot");
        }
    }
    fn assert_final(&self) {
        let capacity = self.capacity;
        let evictions = self.evictions;
        assert!(evictions > 1000, "capacity {capacity}: the cache never filled ({evictions} evictions)");
        let mut a: Vec<_> = self.old.map.iter().map(|(r, (s, g))| (*r, *s, *g)).collect();
        let mut b: Vec<_> = self.new.map.iter().map(|(r, e)| (*r, e.slot, e.age)).collect();
        a.sort();
        b.sort();
        assert_eq!(a, b, "capacity {capacity}: final state");
        let (queue, rows) = (self.new.order.len(), self.new.len());
        assert!(queue <= 2 * rows + 4096 + 16, "queue grew to {queue} for {rows} rows");
    }
}

/// Gathers (the decode path) on a cache much smaller than the row universe: the queue picks the same slots, the same
/// victims and ends in the same state as the full scan, and every gathered row is its own row.
#[test]
fn gather_equals_the_full_scan_on_random_sequences() {
    for (capacity, hot, universe, seed) in
        [(64u32, 40u64, 500u64, 1u64), (257, 200, 3000, 2), (1000, 300, 1200, 3), (32, 20, 40, 4)]
    {
        let mut rng = Rng(0x9e3779b97f4a7c15 ^ seed);
        let mut run = Lockstep::new(capacity);
        for step in 0..6000 {
            run.step(&token(&mut rng, hot, universe), step);
        }
        run.assert_final();
    }
}

/// Prompt chunks (`lookup_rows` + `assign_slots` + commit) mixed with decode gathers.
struct Mixed {
    capacity: u32,
    entries: Residents,
    next_slot: u32,
    age: u64,
    device: Device,
    chunk_evictions: usize,
}
impl Mixed {
    fn new(capacity: u32) -> Self {
        Self {
            capacity,
            entries: Residents::default(),
            next_slot: 0,
            age: 0,
            device: Device(vec![u64::MAX; capacity as usize]),
            chunk_evictions: 0,
        }
    }
    /// A victim is no younger than any row left in the cache that the chunk did not touch.
    fn assert_kept_not_older(&self, victims: &std::collections::HashSet<u64>, limit: u64, stamp: u64, step: usize) {
        for (r, e) in &self.entries.map {
            if e.age < stamp && !victims.contains(r) {
                assert!(e.age >= limit, "step {step}: row {r} (age {}) outlived a victim of age {limit}", e.age);
            }
        }
    }
    fn assert_victims_oldest(&self, victims: &[Option<u64>], stamp: u64, step: usize) {
        let youngest_victim = victims.iter().flatten().map(|v| self.entries.map[v].age).max();
        if let Some(limit) = youngest_victim {
            let victims_set: std::collections::HashSet<u64> = victims.iter().flatten().copied().collect();
            self.assert_kept_not_older(&victims_set, limit, stamp, step);
        }
    }
    fn commit_chunk(&mut self, lookup: &Lookup, miss_slot: &[u32], victims: &[Option<u64>], stamp: u64) {
        for (i, row) in lookup.miss_rows.iter().enumerate() {
            self.device.0[miss_slot[i] as usize] = *row;
        }
        for v in victims.iter().flatten() {
            self.entries.remove(v);
        }
        for (i, row) in lookup.miss_rows.iter().enumerate() {
            self.entries.insert(*row, miss_slot[i], stamp);
        }
    }
    fn chunk(&mut self, rng: &mut Rng, step: usize) {
        let n = 1 + (rng.next() % 6) as usize;
        let rows: Vec<[u64; 16]> = (0..n).map(|_| token(rng, 150, 2500)).collect();
        let stamp = self.age + 1;
        let lookup = lookup_rows(&mut self.entries, &rows, stamp).unwrap();
        let (miss_slot, victims, next) =
            assign_slots(&self.entries, self.next_slot, self.capacity, stamp, lookup.miss_rows.len()).unwrap();
        self.assert_victims_oldest(&victims, stamp, step);
        self.chunk_evictions += victims.iter().flatten().count();
        let mut slots = lookup.slots.clone();
        for (at, miss) in &lookup.pending {
            slots[*at as usize] = miss_slot[*miss as usize];
        }
        self.commit_chunk(&lookup, &miss_slot, &victims, stamp);
        self.next_slot = next;
        self.age = stamp;
        for (at, row) in rows.iter().flatten().enumerate() {
            assert_eq!(self.device.0[slots[at] as usize], *row, "step {step}: chunk position {at}");
        }
    }
    fn gather(&mut self, rng: &mut Rng, step: usize) {
        let rows = token(rng, 150, 2500);
        let plan = plan_gather(&self.entries, self.next_slot, self.capacity, &rows).unwrap();
        for m in &plan.misses {
            self.device.0[m.slot as usize] = m.row;
        }
        publish_gather(&mut self.entries, &plan.misses, &rows, self.age);
        self.next_slot = plan.next_slot;
        self.age += 16;
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(self.device.0[plan.selected[i] as usize], *row, "step {step}: gather position {i}");
        }
    }
    fn assert_invariants(&self, step: usize) {
        let mut seen = std::collections::HashSet::new();
        for e in self.entries.map.values() {
            assert!(seen.insert(e.slot), "step {step}: slot {} serves two rows", e.slot);
        }
        assert!(self.entries.len() <= self.capacity as usize);
        // one live queue item per row
        let live = self.entries.order.iter().filter(|(a, r)| self.entries.map.get(r).is_some_and(|e| e.age == *a));
        assert_eq!(live.count(), self.entries.len(), "step {step}");
    }
}

/// Every row always reads its own slot, no slot serves two rows, and each victim is among the oldest untouched rows
/// (no kept row is older than a victim).
#[test]
fn chunks_and_gathers_interleaved_keep_every_row_in_its_own_slot() {
    let mut rng = Rng(0x2545f4914f6cdd1d);
    let mut run = Mixed::new(300);
    for step in 0..1500 {
        if step % 3 == 0 {
            run.chunk(&mut rng, step);
        } else {
            run.gather(&mut rng, step);
        }
        run.assert_invariants(step);
    }
    assert!(run.chunk_evictions > 500, "the chunks never evicted ({})", run.chunk_evictions);
}

fn examined_items(entries: &Residents) -> usize {
    entries.examined.load(std::sync::atomic::Ordering::Relaxed)
}

fn assert_cost_is_a_handful(examined_after_full: usize, misses_after_full: usize, capacity: u32) {
    assert!(misses_after_full >= 16 * 1900, "{misses_after_full}");
    // each miss examines its victim plus the sixteen protected rows at most; the old scan examined `capacity` entries
    // per miss
    assert!(
        examined_after_full <= misses_after_full * 40,
        "{examined_after_full} items examined for {misses_after_full} misses (a scan would be {})",
        misses_after_full * capacity as usize
    );
}

/// A hot row touched over and over leaves the queue bounded.
fn assert_hot_row_keeps_queue_bounded(entries: &mut Residents, row: u64, age: u64) {
    for i in 0..50_000u64 {
        entries.touch(&(row - 1 - (i % 4)), age + i + 1);
    }
    assert!(entries.order.len() <= 2 * entries.len() + 4096 + 1, "queue {}", entries.order.len());
}

/// A full cache of 200,000 rows: each missed row costs a handful of queue items, never the 200,000 entries the scan
/// read.
#[test]
fn eviction_in_a_full_cache_examines_a_handful_of_items_not_the_cache() {
    let capacity = 200_000u32;
    let mut entries = Residents::default();
    let (mut next_slot, mut age) = (0u32, 0u64);
    let mut row = 0u64;
    let mut batches = 0;
    let mut examined_after_full = 0usize;
    let mut misses_after_full = 0usize;
    while batches < capacity as usize / 16 + 2000 {
        let rows: [u64; 16] = std::array::from_fn(|i| row + i as u64);
        row += 16;
        let before = examined_items(&entries);
        let plan = plan_gather(&entries, next_slot, capacity, &rows).unwrap();
        publish_gather(&mut entries, &plan.misses, &rows, age);
        next_slot = plan.next_slot;
        age += 16;
        if next_slot == capacity {
            examined_after_full += examined_items(&entries) - before;
            misses_after_full += plan.misses.len();
        }
        batches += 1;
    }
    assert_cost_is_a_handful(examined_after_full, misses_after_full, capacity);
    assert_hot_row_keeps_queue_bounded(&mut entries, row, age);
}

/// A prompt chunk of 50,000 misses in a full cache reads the front of the queue, not the cache once per chunk.
#[test]
fn a_chunk_eviction_examines_about_as_many_items_as_it_needs() {
    let capacity = 100_000u32;
    let mut entries = Residents::default();
    for r in 0..capacity as u64 {
        entries.insert(r, r as u32, 1 + r / 10);
    }
    let before = entries.examined.load(std::sync::atomic::Ordering::Relaxed);
    let (victims, _) = entries.oldest(50_000, 1_000_000, |_| false).unwrap();
    assert_eq!(victims.len(), 50_000);
    assert!(victims.iter().enumerate().all(|(i, (r, _))| *r == i as u64));
    let examined = entries.examined.load(std::sync::atomic::Ordering::Relaxed) - before;
    assert_eq!(examined, 50_000);
}

/// Fewer evictable rows than asked is refused by the caller; `oldest` itself returns what exists, found by the full
/// scan.
#[test]
fn oldest_returns_what_exists_when_the_queue_runs_short() {
    let mut entries = Residents::default();
    for r in 0..10u64 {
        entries.insert(r, r as u32, r + 1);
    }
    let (victims, _) = entries.oldest(8, 6, |r| r == 2).unwrap();
    let rows: Vec<u64> = victims.iter().map(|v| v.0).collect();
    assert_eq!(rows, vec![0, 1, 3, 4]);
    // a queue out of order (cannot happen by construction) is settled by the full scan, still oldest first
    let mut entries = Residents::default();
    entries.insert(100, 0, 50);
    entries.insert(101, 1, 10);
    entries.insert(102, 2, 12);
    let (victims, examined) = entries.oldest(2, 20, |_| false).unwrap();
    assert_eq!(victims, vec![(101, 1), (102, 2)]);
    assert!(examined >= entries.len());
}

/// Cost of the old scan against the queue on a full cache of 1,048,576 rows (the production size):
/// `cargo test --release -p leleka-engine-qwen35-cuda scan_against_queue -- --ignored --nocapture`.
#[test]
#[ignore = "timing probe; prints the per-miss cost of the old scan and of the queue"]
fn scan_against_queue_on_a_full_cache() {
    let capacity = SLOTS;
    let mut entries = Residents::default();
    let mut old = Scan::new(capacity);
    for r in 0..capacity as u64 {
        entries.insert(r * 7 + 3, r as u32, 1 + r);
        old.map.insert(r * 7 + 3, (r as u32, 1 + r));
    }
    let rows: [u64; 16] = std::array::from_fn(|i| 1_000_000_007 + i as u64 * 2);
    let t = std::time::Instant::now();
    let n = 20;
    for _ in 0..n {
        std::hint::black_box(
            old.map.iter().filter(|(r, _)| !rows.contains(r)).min_by_key(|(_, e)| e.1).map(|(r, _)| *r),
        );
    }
    let scan = t.elapsed() / n;
    let t = std::time::Instant::now();
    for _ in 0..1000 {
        std::hint::black_box(entries.oldest(1, u64::MAX, |r| rows.contains(&r)).unwrap());
    }
    let queue = t.elapsed() / 1000;
    println!("per missed row: old scan {scan:?}, recency queue {queue:?} (full cache of {capacity} rows)");
}
