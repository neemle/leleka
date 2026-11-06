//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;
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
        if self.next() % 2 == 0 { self.next() % hot } else { self.next() % universe }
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
    /// (selected slots, misses as (row, slot, victim)) exactly as `KarPleCache::gather` chose them before the recency queue.
    fn gather(&mut self, rows: &[u64; 16]) -> ([u32; 16], Vec<(u64, u32, Option<u64>)>) {
        let mut misses = Vec::<(u64, u32, Option<u64>)>::new();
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
                let (victim, (slot, _)) = self
                    .map
                    .iter()
                    .filter(|(r, _)| !rows.contains(r) && !misses.iter().any(|m| m.2 == Some(**r)))
                    .min_by_key(|(_, e)| e.1)
                    .unwrap();
                (*slot, Some(*victim))
            };
            selected[i] = slot;
            misses.push((*row, slot, victim));
        }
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

/// The device side: what a scatter writes into a slot is the row's own packet (here the row number), so a gathered row is right
/// exactly when its slot holds its own number.
struct Device(Vec<u64>);

fn token(rng: &mut Rng, hot: u64, universe: u64) -> [u64; 16] {
    std::array::from_fn(|_| rng.row(hot, universe))
}

/// Gathers (the decode path) on a cache much smaller than the row universe: the queue picks the same slots, the same victims
/// and ends in the same state as the full scan, and every gathered row is its own row.
#[test]
fn gather_equals_the_full_scan_on_random_sequences() {
    for (capacity, hot, universe, seed) in
        [(64u32, 40u64, 500u64, 1u64), (257, 200, 3000, 2), (1000, 300, 1200, 3), (32, 20, 40, 4)]
    {
        let mut rng = Rng(0x9e3779b97f4a7c15 ^ seed);
        let mut old = Scan::new(capacity);
        let mut new = Residents::default();
        let (mut next_slot, mut age) = (0u32, 0u64);
        let mut device = Device(vec![u64::MAX; capacity as usize]);
        let mut evictions = 0usize;
        for step in 0..6000 {
            let rows = token(&mut rng, hot, universe);
            let (old_selected, old_misses) = old.gather(&rows);
            let plan = plan_gather(&new, next_slot, capacity, &rows).unwrap();
            assert_eq!(plan.selected, old_selected, "step {step}");
            let planned: Vec<_> = plan.misses.iter().map(|m| (m.row, m.slot, m.victim)).collect();
            assert_eq!(planned, old_misses, "step {step}");
            evictions += planned.iter().filter(|m| m.2.is_some()).count();
            for m in &plan.misses {
                device.0[m.slot as usize] = m.row;
            }
            publish_gather(&mut new, &plan.misses, &rows, age);
            next_slot = plan.next_slot;
            age += 16;
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(
                    device.0[plan.selected[i] as usize], *row,
                    "step {step} position {i}: wrong row in the slot"
                );
            }
        }
        assert!(evictions > 1000, "capacity {capacity}: the cache never filled ({evictions} evictions)");
        let mut a: Vec<_> = old.map.iter().map(|(r, (s, g))| (*r, *s, *g)).collect();
        let mut b: Vec<_> = new.map.iter().map(|(r, e)| (*r, e.slot, e.age)).collect();
        a.sort();
        b.sort();
        assert_eq!(a, b, "capacity {capacity}: final state");
        assert!(
            new.order.len() <= 2 * new.len() + 4096 + 16,
            "queue grew to {} for {} rows",
            new.order.len(),
            new.len()
        );
    }
}

/// Prompt chunks (`lookup_rows` + `assign_slots` + commit) mixed with decode gathers: every row always reads its own slot, no slot
/// serves two rows, and each victim is among the oldest untouched rows (no kept row is older than a victim).
#[test]
fn chunks_and_gathers_interleaved_keep_every_row_in_its_own_slot() {
    let capacity = 300u32;
    let mut rng = Rng(0x2545f4914f6cdd1d);
    let mut entries = Residents::default();
    let (mut next_slot, mut age) = (0u32, 0u64);
    let mut device = Device(vec![u64::MAX; capacity as usize]);
    let mut chunk_evictions = 0usize;
    for step in 0..1500 {
        if step % 3 == 0 {
            let n = 1 + (rng.next() % 6) as usize;
            let rows: Vec<[u64; 16]> = (0..n).map(|_| token(&mut rng, 150, 2500)).collect();
            let stamp = age + 1;
            let lookup = lookup_rows(&mut entries, &rows, stamp).unwrap();
            let (miss_slot, victims, next) =
                assign_slots(&entries, next_slot, capacity, stamp, lookup.miss_rows.len()).unwrap();
            // a victim is no younger than any row left in the cache that the chunk did not touch
            let youngest_victim = victims.iter().flatten().map(|v| entries.map[v].age).max();
            if let Some(limit) = youngest_victim {
                let victims_set: std::collections::HashSet<u64> = victims.iter().flatten().copied().collect();
                for (r, e) in &entries.map {
                    if e.age < stamp && !victims_set.contains(r) {
                        assert!(
                            e.age >= limit,
                            "step {step}: row {r} (age {}) outlived a victim of age {limit}",
                            e.age
                        );
                    }
                }
            }
            chunk_evictions += victims.iter().flatten().count();
            let mut slots = lookup.slots.clone();
            for (at, miss) in &lookup.pending {
                slots[*at as usize] = miss_slot[*miss as usize];
            }
            for (i, row) in lookup.miss_rows.iter().enumerate() {
                device.0[miss_slot[i] as usize] = *row;
            }
            for v in victims.iter().flatten() {
                entries.remove(v);
            }
            for (i, row) in lookup.miss_rows.iter().enumerate() {
                entries.insert(*row, miss_slot[i], stamp);
            }
            next_slot = next;
            age = stamp;
            for (at, row) in rows.iter().flatten().enumerate() {
                assert_eq!(device.0[slots[at] as usize], *row, "step {step}: chunk position {at}");
            }
        } else {
            let rows = token(&mut rng, 150, 2500);
            let plan = plan_gather(&entries, next_slot, capacity, &rows).unwrap();
            for m in &plan.misses {
                device.0[m.slot as usize] = m.row;
            }
            publish_gather(&mut entries, &plan.misses, &rows, age);
            next_slot = plan.next_slot;
            age += 16;
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(device.0[plan.selected[i] as usize], *row, "step {step}: gather position {i}");
            }
        }
        let mut seen = std::collections::HashSet::new();
        for e in entries.map.values() {
            assert!(seen.insert(e.slot), "step {step}: slot {} serves two rows", e.slot);
        }
        assert!(entries.len() <= capacity as usize);
        // one live queue item per row
        let live = entries.order.iter().filter(|(a, r)| entries.map.get(r).is_some_and(|e| e.age == *a)).count();
        assert_eq!(live, entries.len(), "step {step}");
    }
    assert!(chunk_evictions > 500, "the chunks never evicted ({chunk_evictions})");
}

/// A full cache of 200,000 rows: each missed row costs a handful of queue items, never the 200,000 entries the scan read.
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
        let before = entries.examined.load(std::sync::atomic::Ordering::Relaxed);
        let plan = plan_gather(&entries, next_slot, capacity, &rows).unwrap();
        publish_gather(&mut entries, &plan.misses, &rows, age);
        next_slot = plan.next_slot;
        age += 16;
        if next_slot == capacity {
            examined_after_full += entries.examined.load(std::sync::atomic::Ordering::Relaxed) - before;
            misses_after_full += plan.misses.len();
        }
        batches += 1;
    }
    assert!(misses_after_full >= 16 * 1900, "{misses_after_full}");
    // each miss examines its victim plus the sixteen protected rows at most; the old scan examined `capacity` entries per miss
    assert!(
        examined_after_full <= misses_after_full * 40,
        "{examined_after_full} items examined for {misses_after_full} misses (a scan would be {})",
        misses_after_full * capacity as usize
    );
    // and a hot row touched over and over leaves the queue bounded
    for i in 0..50_000u64 {
        entries.touch(&(row - 1 - (i % 4)), age + i + 1);
    }
    assert!(entries.order.len() <= 2 * entries.len() + 4096 + 1, "queue {}", entries.order.len());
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

/// Fewer evictable rows than asked is refused by the caller; `oldest` itself returns what exists, found by the full scan.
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
