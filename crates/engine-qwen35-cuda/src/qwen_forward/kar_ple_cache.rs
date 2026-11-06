//! One explicit experimental loaded provider, on its CUDA owner thread.
//! Cache mappings publish only after synchronized scatter + decode + finite readback.
#![allow(dead_code)]
use super::contract::{Error, Result};
use crate::model_binding::qwen4exp_input::{BindingIdentity, PLE_ROWS};
use crate::model_binding::qwen4exp_kar_ple::{KarPleBinding, KarRowPacket, KarRowReader};
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;
use std::thread::JoinHandle;
const CACHE_BYTES: usize = 64 * 1024 * 1024;
const SLOTS: u32 = (CACHE_BYTES / 64) as u32;
const OUTPUT_BYTES: usize = 16 * 160 * 4;
/// One update record of the scatter: slot (4) + packet payload (50) + partition (2).
const UPDATE_RECORD_BYTES: usize = 56;
/// A token has sixteen rows, so at most sixteen of them miss.
const MAX_MISSES: usize = 16;
#[derive(Clone, Copy)]
struct Entry {
    slot: u32,
    age: u64,
}
/// Row numbers are dense small integers: SipHash costs more than the rest of a chunk's lookups together.
#[derive(Default)]
struct RowHasher(u64);
type RowMap<V> = HashMap<u64, V, BuildHasherDefault<RowHasher>>;
/// The rows the device cache holds, with a recency queue so the least recently used rows are found without scanning the map.
/// `order` holds `(age, row)` items in non-decreasing age (every age change pushes the new item at the back; ages only grow).
/// An item is live when the map still holds the row at exactly that age; an older item of a row that was touched since, or of an
/// evicted row, is stale and skipped (stale items at the front are dropped, the rest by `compact_if_loose`). A row has exactly one
/// live item. Finding the oldest `n` rows therefore reads the front of the queue, not the ~1M entries of a full cache.
#[derive(Default)]
struct Residents {
    map: RowMap<Entry>,
    order: VecDeque<(u64, u64)>,
    /// Items `oldest` examined, summed over calls (tests bound it).
    #[cfg(test)]
    examined: std::sync::atomic::AtomicUsize,
}
/// A chunk's PLE rows resolved to cache slots (`KarPleCache::stage_batch`): the update records the device must
/// scatter and the slot of every row, plus the mapping changes `commit` publishes once the device has accepted them.
pub(super) struct KarPleStaged {
    updates: Vec<u8>,
    slots: Vec<u32>,
    inserts: Vec<(u64, u32, Option<u64>)>,
    next_slot: u32,
    stamp: u64,
}
/// Rows of a chunk against the cache map: the slot of every row the cache holds (its age refreshed to `stamp`), and
/// the distinct rows it lacks with, per position, which of them the position names (`u32::MAX` placeholder in `slots`).
struct Lookup {
    slots: Vec<u32>,
    miss_rows: Vec<u64>,
    pending: Vec<(u32, u32)>,
}
/// One row of a gather the cache lacks: its position in the 16 rows, the slot it gets and the row evicted from that slot.
struct PlannedMiss {
    at: usize,
    row: u64,
    slot: u32,
    victim: Option<u64>,
}
struct GatherPlan {
    misses: Vec<PlannedMiss>,
    selected: [u32; 16],
    next_slot: u32,
}
struct Miss {
    row: u64,
    slot: u32,
    victim: Option<u64>,
    payload: [u8; 50],
    part: u16,
}
/// Threads of the read-ahead: the positional reads are latency-bound (three random pages per row), not CPU-bound.
const AHEAD_THREADS: usize = 24;
/// Packets read ahead and not used yet are dropped past this many (a chunk of 8192 tokens is 131,072 rows).
const AHEAD_KEEP: usize = 1 << 20;
/// The packets of the rows a chunk about to be read will miss, fetched on a thread of their own while the chunk
/// before it computes. A packet is a function of the archive's bytes only, so reading it early changes nothing the
/// device sees; a failed read-ahead is dropped and the rows are read at their use, which reports the error as before.
#[derive(Default)]
struct Ahead {
    reader: Option<Arc<KarRowReader>>,
    reader_failed: bool,
    pending: Option<JoinHandle<Vec<(u64, KarRowPacket)>>>,
    ready: RowMap<KarRowPacket>,
}
pub(crate) struct KarPleCache<'ctx> {
    ahead: Ahead,
    context: &'ctx Context<'ctx>,
    cache: DeviceBuffer<'ctx>,
    books: DeviceBuffer<'ctx>,
    slots: DeviceBuffer<'ctx>,
    output: DeviceBuffer<'ctx>,
    /// Staging for the scatter's update records, one buffer per miss count (`scratch[k - 1]` holds `k * 56` bytes): the scatter's
    /// layout names the exact byte length of its update block, so one buffer of the largest size would be refused, and a buffer
    /// allocated and freed on every token costs a `cuMemAlloc` and a `cuMemFree` (which also waits for the whole device).
    scratch: Vec<DeviceBuffer<'ctx>>,
    binding: BindingIdentity,
    archive: [u8; 32],
    profile: [u8; 32],
    entries: Residents,
    next_slot: u32,
    age: u64,
    failed: bool,
}

/// Row-level parity probe against the Original's `strata_next_kar_ple_probe`
/// (gpu/kar/src/kar_ple_cpu_probe.cpp). Test-only: it admits a plain file path
/// through the same `VerifiedKarPleArtifact::verify` + pinned profile as
/// production, but does not touch the sealed-fd admission.
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod row_parity_probe {
    use super::*;
    use crate::model_binding::qwen4exp_kar_ple::pinned_profile;
    use leleka_cuda_driver::Driver;
    use leleka_model_format::kar::{KarInspection, VerifiedKarPleArtifact};
    use std::io::Write;

    fn fnv(values: &[f32]) -> u64 {
        let mut hash = 0xcbf29ce484222325u64;
        for v in values {
            for b in v.to_le_bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x100000001b3);
            }
        }
        hash
    }

    #[test]
    #[ignore = "reads the real 55 GB KAR archive and uses the GPU; set LELEKA_PLE_PROBE_ARCHIVE and LELEKA_PLE_PROBE_ROWS"]
    fn dump_decoded_rows_for_original_comparison() {
        let archive = std::env::var("LELEKA_PLE_PROBE_ARCHIVE").expect("archive path");
        let rows_path = std::env::var("LELEKA_PLE_PROBE_ROWS").expect("rows file");
        let mut rows: Vec<u64> = std::fs::read_to_string(rows_path)
            .expect("rows file readable")
            .split_whitespace()
            .map(|t| t.parse().expect("row number"))
            .collect();
        let wanted = rows.len();
        while rows.len() % 16 != 0 {
            rows.push(*rows.last().unwrap());
        }
        let file = std::fs::File::open(archive).expect("archive opens");
        let inspection = KarInspection::inspect(file).expect("inspect");
        let artifact =
            VerifiedKarPleArtifact::verify(inspection.into_owner_controlled(), pinned_profile().unwrap())
                .expect("pinned verify");
        let identity = BindingIdentity::test_identity();
        let binding = KarPleBinding::new(&identity, artifact).expect("binding");
        let driver = Driver::load().expect("driver");
        let device = driver.device(0).expect("device0");
        let context = device.create_context(2usize << 30).expect("context");
        let mut cache = KarPleCache::new(&context, &binding).expect("cache");
        let mut dump = std::env::var("LELEKA_PLE_PROBE_DUMP")
            .ok()
            .map(|p| std::fs::File::create(p).expect("dump file"));
        let mut done = 0;
        for chunk in rows.chunks_exact(16) {
            let batch: [u64; 16] = chunk.try_into().unwrap();
            let values = cache.gather(&binding, &batch).expect("gather");
            for (i, row) in batch.iter().enumerate() {
                if done + i < wanted {
                    println!("row={} fnv1a64={:016x}", row, fnv(&values[i * 160..(i + 1) * 160]));
                }
            }
            if let Some(dump) = dump.as_mut() {
                for v in values.iter() {
                    dump.write_all(&v.to_le_bytes()).unwrap();
                }
            }
            done += 16;
        }
    }

    #[test]
    #[ignore = "reads the real 55 GB KAR archive (full payload verification); set LELEKA_PLE_PROBE_ARCHIVE"]
    fn batch_read_equals_the_sixteen_row_reads() {
        let archive = std::env::var("LELEKA_PLE_PROBE_ARCHIVE").expect("archive path");
        let file = std::fs::File::open(archive).expect("archive opens");
        let inspection = KarInspection::inspect(file).expect("inspect");
        let artifact =
            VerifiedKarPleArtifact::verify(inspection.into_owner_controlled(), pinned_profile().unwrap())
                .expect("pinned verify");
        let identity = BindingIdentity::test_identity();
        let binding = KarPleBinding::new(&identity, artifact).expect("binding");
        // a deterministic spread over the whole table plus the first and last rows, more than one reader thread's share
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut rows: Vec<u64> = (0..40_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state % PLE_ROWS
            })
            .collect();
        rows[0] = 0;
        rows[1] = PLE_ROWS - 1;
        while rows.len() % 16 != 0 {
            rows.push(7);
        }
        let batch = binding.read_rows_batch(&rows).expect("batch read");
        assert_eq!(batch.len(), rows.len());
        for (i, chunk) in rows.chunks_exact(16).enumerate() {
            let sixteen = binding.read_rows(chunk.try_into().unwrap()).expect("16-row read");
            for (j, packet) in sixteen.iter().enumerate() {
                assert_eq!(packet.payload(), batch[i * 16 + j].payload(), "row {}", chunk[j]);
                assert_eq!(packet.partition(), batch[i * 16 + j].partition(), "row {}", chunk[j]);
            }
        }
        println!("batch read equals the 16-row reads for {} rows", rows.len());
    }
}

#[cfg(test)]
mod slot_tests {
    use super::*;

    /// What `KarPleCache::commit` does to the map, over the pure parts.
    fn apply(
        entries: &mut Residents,
        lookup: &Lookup,
        miss_slot: &[u32],
        victims: &[Option<u64>],
        stamp: u64,
    ) {
        for victim in victims.iter().flatten() {
            entries.remove(victim);
        }
        for (i, row) in lookup.miss_rows.iter().enumerate() {
            entries.insert(*row, miss_slot[i], stamp);
        }
    }
    /// The staging buffers of the scatter: one per miss count, each exactly the update block the kernel's layout names
    /// (`misses * 56` bytes: slot u32, packet payload 50, partition u16), so the persistent buffers are admitted like the former
    /// per-call allocation of `updates.len()` bytes.
    #[test]
    fn the_scatter_staging_buffers_match_the_update_records() {
        assert_eq!(UPDATE_RECORD_BYTES, 4 + 50 + 2);
        assert_eq!(MAX_MISSES, 16);
        assert_eq!(scratch_bytes(), UPDATE_RECORD_BYTES * (1..=16).sum::<usize>());
        let sizes: Vec<usize> = (1..=MAX_MISSES).map(|k| k * UPDATE_RECORD_BYTES).collect();
        assert_eq!(sizes[0], 56);
        assert_eq!(sizes[15], 16 * 56);
        // `gather` builds `updates` as 56 bytes per miss, so `scratch[misses - 1]` is the buffer of exactly that length
        for misses in 1..=16usize {
            assert_eq!(sizes[misses - 1], misses * (4 + 50 + 2));
        }
    }

    fn chunk(rows: &[u64]) -> Vec<[u64; 16]> {
        rows.chunks(16)
            .map(|c| std::array::from_fn(|i| c[i % c.len()]))
            .collect()
    }
    /// Every row maps to one slot and no slot serves two rows.
    fn consistent(entries: &Residents) {
        let mut seen = std::collections::HashSet::new();
        for entry in entries.map.values() {
            assert!(seen.insert(entry.slot), "slot {} serves two rows", entry.slot);
        }
    }

    #[test]
    fn a_fresh_chunk_gets_distinct_free_slots_and_duplicates_share_one() {
        let mut entries = Residents::default();
        let rows = chunk(&[10, 20, 10, 30, 20, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140]);
        let lookup = lookup_rows(&mut entries, &rows, 1).unwrap();
        assert_eq!(lookup.miss_rows.len(), 14);
        let (miss_slot, victims, next) = assign_slots(&entries, 0, 100, 1, lookup.miss_rows.len()).unwrap();
        assert_eq!(next, 14);
        assert!(victims.iter().all(Option::is_none));
        let mut slots = lookup.slots.clone();
        for (at, miss) in &lookup.pending {
            slots[*at as usize] = miss_slot[*miss as usize];
        }
        assert!(slots.iter().all(|s| *s < 14));
        assert_eq!(slots[0], slots[2]);
        assert_eq!(slots[1], slots[4]);
        apply(&mut entries, &lookup, &miss_slot, &victims, 1);
        consistent(&entries);
        assert_eq!(entries.len(), 14);
    }

    #[test]
    fn hits_keep_their_slots_and_refresh_their_age() {
        let mut entries = Residents::default();
        let first = chunk(&[1, 2, 3, 4]);
        let lookup = lookup_rows(&mut entries, &first, 1).unwrap();
        let (slot, victims, _) = assign_slots(&entries, 0, 8, 1, lookup.miss_rows.len()).unwrap();
        apply(&mut entries, &lookup, &slot, &victims, 1);
        let before: Vec<(u64, u32)> = [1u64, 2, 3, 4].iter().map(|r| (*r, entries.map[r].slot)).collect();
        let second = chunk(&[3, 4, 5, 6]);
        let lookup = lookup_rows(&mut entries, &second, 2).unwrap();
        assert_eq!(lookup.miss_rows, vec![5, 6]);
        assert_eq!(entries.map[&3].age, 2);
        assert_eq!(entries.map[&1].age, 1);
        for (row, slot) in before {
            assert_eq!(entries.map[&row].slot, slot);
        }
    }

    #[test]
    fn a_full_cache_evicts_the_oldest_rows_the_chunk_does_not_touch() {
        let mut entries = Residents::default();
        let capacity = 12u32;
        let mut next = 0u32;
        // chunk 1 fills 12 slots with rows 100..112 (stamp 1), chunk 2 refreshes 100..104 (stamp 2)
        let rows1: Vec<u64> = (100..112).collect();
        let lookup = lookup_rows(&mut entries, &chunk(&rows1), 1).unwrap();
        let (slot, victims, n) = assign_slots(&entries, next, capacity, 1, lookup.miss_rows.len()).unwrap();
        apply(&mut entries, &lookup, &slot, &victims, 1);
        next = n;
        assert_eq!(next, capacity);
        let lookup = lookup_rows(&mut entries, &chunk(&[100, 101, 102, 103]), 2).unwrap();
        assert!(lookup.miss_rows.is_empty());
        // chunk 3 touches 100, 101 and needs four new rows: the victims are the four oldest of 104..112 (age 1)
        let rows3 = [100u64, 101, 500, 501, 502, 503];
        let lookup = lookup_rows(&mut entries, &chunk(&rows3), 3).unwrap();
        assert_eq!(lookup.miss_rows, vec![500, 501, 502, 503]);
        let (slot, victims, n) = assign_slots(&entries, next, capacity, 3, lookup.miss_rows.len()).unwrap();
        assert_eq!(n, capacity);
        let evicted: Vec<u64> = victims.iter().map(|v| v.expect("eviction")).collect();
        assert!(evicted.iter().all(|r| (104..112).contains(r)), "{evicted:?}");
        let distinct: std::collections::HashSet<_> = slot.iter().collect();
        assert_eq!(distinct.len(), 4);
        // the evicted rows' slots are the ones handed out
        for (i, v) in evicted.iter().enumerate() {
            assert_eq!(entries.map[v].slot, slot[i]);
        }
        apply(&mut entries, &lookup, &slot, &victims, 3);
        consistent(&entries);
        assert_eq!(entries.len(), capacity as usize);
        for r in [100u64, 101, 102, 103, 500, 501, 502, 503] {
            assert!(entries.contains_key(&r), "row {r}");
        }
    }

    /// Upstream 41cf05a0 `36381540` (`gather_batch` matched the prefetched rows by position): here rows are looked up by row
    /// id, so a reordered, shifted, repeated or partly new chunk finds each row in the slot it was given, and a hit never moves.
    #[test]
    fn rows_are_matched_by_row_id_never_by_position_in_the_chunk() {
        let mut entries = Residents::default();
        let first: Vec<u64> = (1..=32).map(|r| r * 1000).collect();
        let lookup = lookup_rows(&mut entries, &chunk(&first), 1).unwrap();
        let (slot, victims, _) = assign_slots(&entries, 0, 64, 1, lookup.miss_rows.len()).unwrap();
        apply(&mut entries, &lookup, &slot, &victims, 1);
        let given: std::collections::HashMap<u64, u32> = entries.map.iter().map(|(r, e)| (*r, e.slot)).collect();
        let slot_of = |row: u64| given[&row];
        let expect = |rows: &[u64]| -> Vec<u32> { rows.iter().map(|&r| slot_of(r)).collect() };
        let flat = |lookup: &Lookup| lookup.slots.clone();
        // a permutation (halves swapped), a reversal, a shift by one position, a repeat of one row and a subset
        let mut swapped = first.clone();
        swapped.rotate_left(16);
        let mut reversed = first.clone();
        reversed.reverse();
        let mut shifted = first.clone();
        shifted.rotate_left(1);
        for (name, rows) in [
            ("swapped", swapped),
            ("reversed", reversed),
            ("shifted", shifted),
            ("one row repeated", vec![first[5]; 16]),
            ("subset", (0..16).map(|i| first[(i * 7) % 32]).collect()),
        ] {
            let lookup = lookup_rows(&mut entries, &chunk(&rows), 2).unwrap();
            assert!(lookup.miss_rows.is_empty() && lookup.pending.is_empty(), "{name}: a cached row is a miss");
            assert_eq!(flat(&lookup), expect(&rows), "{name}: a position got another row's slot");
        }
        // a chunk of known and new rows: the known keep their slots wherever they stand, each new row is one miss however often it repeats
        let mixed: Vec<u64> = vec![first[3], 77_001, first[0], 77_001, 77_002, first[3], first[31], 77_002];
        let lookup = lookup_rows(&mut entries, &chunk(&mixed), 3).unwrap();
        assert_eq!(lookup.miss_rows, vec![77_001, 77_002]);
        for (at, &row) in mixed.iter().enumerate() {
            let want = if row >= 77_000 { u32::MAX } else { slot_of(row) };
            // `chunk` pads a short chunk by repeating its rows: the first `mixed.len()` positions are the rows themselves
            assert_eq!(lookup.slots[at], want, "mixed position {at}");
        }
        // 77_001 stands at 2 of the 8 rows and 77_002 at 2: with the padding of the chunk, 4 positions name each
        let named = |m: u32| lookup.pending.iter().filter(|(_, miss)| *miss == m).count();
        assert_eq!((named(0), named(1)), (4, 4));
    }

    #[test]
    fn a_chunk_that_needs_more_slots_than_the_untouched_rows_hold_is_refused() {
        let mut entries = Residents::default();
        let lookup = lookup_rows(&mut entries, &chunk(&(0..8).collect::<Vec<_>>()), 1).unwrap();
        let (slot, victims, next) = assign_slots(&entries, 0, 8, 1, lookup.miss_rows.len()).unwrap();
        apply(&mut entries, &lookup, &slot, &victims, 1);
        // touches 6 of the 8 rows and needs 4 new ones: only 2 rows are evictable
        let lookup = lookup_rows(&mut entries, &chunk(&[0, 1, 2, 3, 4, 5, 90, 91, 92, 93]), 2).unwrap();
        assert_eq!(lookup.miss_rows.len(), 4);
        assert_eq!(
            assign_slots(&entries, next, 8, 2, 4).err(),
            Some(Error::InvalidDimension)
        );
    }
}

#[cfg(test)]
mod lru_tests {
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
            if self.next() % 2 == 0 {
                self.next() % hot
            } else {
                self.next() % universe
            }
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
            Self {
                map: HashMap::new(),
                next_slot: 0,
                age: 0,
                capacity,
            }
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
        for (capacity, hot, universe, seed) in [(64u32, 40u64, 500u64, 1u64), (257, 200, 3000, 2), (1000, 300, 1200, 3), (32, 20, 40, 4)] {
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
                    assert_eq!(device.0[plan.selected[i] as usize], *row, "step {step} position {i}: wrong row in the slot");
                }
            }
            assert!(evictions > 1000, "capacity {capacity}: the cache never filled ({evictions} evictions)");
            let mut a: Vec<_> = old.map.iter().map(|(r, (s, g))| (*r, *s, *g)).collect();
            let mut b: Vec<_> = new.map.iter().map(|(r, e)| (*r, e.slot, e.age)).collect();
            a.sort();
            b.sort();
            assert_eq!(a, b, "capacity {capacity}: final state");
            assert!(new.order.len() <= 2 * new.len() + 4096 + 16, "queue grew to {} for {} rows", new.order.len(), new.len());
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
                let (miss_slot, victims, next) = assign_slots(&entries, next_slot, capacity, stamp, lookup.miss_rows.len()).unwrap();
                // a victim is no younger than any row left in the cache that the chunk did not touch
                let youngest_victim = victims.iter().flatten().map(|v| entries.map[v].age).max();
                if let Some(limit) = youngest_victim {
                    let victims_set: std::collections::HashSet<u64> = victims.iter().flatten().copied().collect();
                    for (r, e) in &entries.map {
                        if e.age < stamp && !victims_set.contains(r) {
                            assert!(e.age >= limit, "step {step}: row {r} (age {}) outlived a victim of age {limit}", e.age);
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
            let live = entries
                .order
                .iter()
                .filter(|(a, r)| entries.map.get(r).is_some_and(|e| e.age == *a))
                .count();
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
                old.map
                    .iter()
                    .filter(|(r, _)| !rows.contains(r))
                    .min_by_key(|(_, e)| e.1)
                    .map(|(r, _)| *r),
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
}

mod scratch_bytes_fn;
#[allow(unused_imports)]
use scratch_bytes_fn::scratch_bytes;
#[allow(unused_imports)]
use scratch_bytes_fn::lookup_rows;
#[allow(unused_imports)]
use scratch_bytes_fn::assign_slots;
#[allow(unused_imports)]
use scratch_bytes_fn::plan_gather;
mod publish_gather_fn;
#[allow(unused_imports)]
use publish_gather_fn::publish_gather;
#[allow(unused_imports)]
use publish_gather_fn::ahead_enabled;
mod impl_karplecache;
