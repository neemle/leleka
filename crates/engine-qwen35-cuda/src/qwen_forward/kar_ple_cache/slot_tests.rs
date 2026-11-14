//! Pins the slot assignment of the KAR PLE cache: fresh rows get distinct free slots, hits keep their slots and
//! refresh age, a full cache evicts the oldest untouched rows, rows match by id not position, and a chunk that needs
//! more slots than the untouched rows hold is refused. Also the scatter staging sizes.

use super::{Error, Lookup, MAX_MISSES, Residents, UPDATE_RECORD_BYTES, assign_slots, lookup_rows, scratch_bytes};

/// What `KarPleCache::commit` does to the map, over the pure parts.
fn apply(entries: &mut Residents, lookup: &Lookup, miss_slot: &[u32], victims: &[Option<u64>], stamp: u64) {
    for victim in victims.iter().flatten() {
        entries.remove(victim);
    }
    for (i, row) in lookup.miss_rows.iter().enumerate() {
        entries.insert(*row, miss_slot[i], stamp);
    }
}
/// The staging buffers of the scatter: one per miss count, each exactly the update block the kernel's layout names
/// (`misses * 56` bytes: slot u32, packet payload 50, partition u16), so the persistent buffers are admitted like the
/// former per-call allocation of `updates.len()` bytes.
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
    rows.chunks(16).map(|c| std::array::from_fn(|i| c[i % c.len()])).collect()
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

/// Chunk 1 fills `capacity` slots with rows 100..112 (stamp 1), chunk 2 refreshes 100..104 (stamp 2).
fn fill_and_refresh(entries: &mut Residents, capacity: u32) -> u32 {
    let rows1: Vec<u64> = (100..112).collect();
    let lookup = lookup_rows(entries, &chunk(&rows1), 1).unwrap();
    let (slot, victims, n) = assign_slots(entries, 0, capacity, 1, lookup.miss_rows.len()).unwrap();
    apply(entries, &lookup, &slot, &victims, 1);
    assert_eq!(n, capacity);
    let lookup = lookup_rows(entries, &chunk(&[100, 101, 102, 103]), 2).unwrap();
    assert!(lookup.miss_rows.is_empty());
    n
}

fn assert_victims_are_the_oldest(entries: &Residents, slot: &[u32], victims: &[Option<u64>]) {
    let evicted: Vec<u64> = victims.iter().map(|v| v.expect("eviction")).collect();
    assert!(evicted.iter().all(|r| (104..112).contains(r)), "{evicted:?}");
    let distinct: std::collections::HashSet<_> = slot.iter().collect();
    assert_eq!(distinct.len(), 4);
    // the evicted rows' slots are the ones handed out
    for (i, v) in evicted.iter().enumerate() {
        assert_eq!(entries.map[v].slot, slot[i]);
    }
}

#[test]
fn a_full_cache_evicts_the_oldest_rows_the_chunk_does_not_touch() {
    let mut entries = Residents::default();
    let capacity = 12u32;
    let next = fill_and_refresh(&mut entries, capacity);
    // chunk 3 touches 100, 101 and needs four new rows: the victims are the four oldest of 104..112 (age 1)
    let rows3 = [100u64, 101, 500, 501, 502, 503];
    let lookup = lookup_rows(&mut entries, &chunk(&rows3), 3).unwrap();
    assert_eq!(lookup.miss_rows, vec![500, 501, 502, 503]);
    let (slot, victims, n) = assign_slots(&entries, next, capacity, 3, lookup.miss_rows.len()).unwrap();
    assert_eq!(n, capacity);
    assert_victims_are_the_oldest(&entries, &slot, &victims);
    apply(&mut entries, &lookup, &slot, &victims, 3);
    consistent(&entries);
    assert_eq!(entries.len(), capacity as usize);
    for r in [100u64, 101, 102, 103, 500, 501, 502, 503] {
        assert!(entries.contains_key(&r), "row {r}");
    }
}

type Given = std::collections::HashMap<u64, u32>;

fn assert_reorders_keep_slots(entries: &mut Residents, first: &[u64], given: &Given) {
    let expect = |rows: &[u64]| -> Vec<u32> { rows.iter().map(|&r| given[&r]).collect() };
    // a permutation (halves swapped), a reversal, a shift by one position, a repeat of one row and a subset
    let mut swapped = first.to_vec();
    swapped.rotate_left(16);
    let mut reversed = first.to_vec();
    reversed.reverse();
    let mut shifted = first.to_vec();
    shifted.rotate_left(1);
    for (name, rows) in [
        ("swapped", swapped),
        ("reversed", reversed),
        ("shifted", shifted),
        ("one row repeated", vec![first[5]; 16]),
        ("subset", (0..16).map(|i| first[(i * 7) % 32]).collect()),
    ] {
        let lookup = lookup_rows(entries, &chunk(&rows), 2).unwrap();
        assert!(lookup.miss_rows.is_empty() && lookup.pending.is_empty(), "{name}: a cached row is a miss");
        assert_eq!(lookup.slots.clone(), expect(&rows), "{name}: a position got another row's slot");
    }
}

/// A chunk of known and new rows: the known keep their slots wherever they stand, each new row is one miss however
/// often it repeats.
fn assert_mixed_chunk_keeps_known_slots(entries: &mut Residents, first: &[u64], given: &Given) {
    let mixed: Vec<u64> = vec![first[3], 77_001, first[0], 77_001, 77_002, first[3], first[31], 77_002];
    let lookup = lookup_rows(entries, &chunk(&mixed), 3).unwrap();
    assert_eq!(lookup.miss_rows, vec![77_001, 77_002]);
    for (at, &row) in mixed.iter().enumerate() {
        let want = if row >= 77_000 { u32::MAX } else { given[&row] };
        // `chunk` pads a short chunk by repeating its rows: the first `mixed.len()` positions are the rows themselves
        assert_eq!(lookup.slots[at], want, "mixed position {at}");
    }
    // 77_001 stands at 2 of the 8 rows and 77_002 at 2: with the padding of the chunk, 4 positions name each
    let named = |m: u32| lookup.pending.iter().filter(|(_, miss)| *miss == m).count();
    assert_eq!((named(0), named(1)), (4, 4));
}

/// Upstream 41cf05a0 `36381540` (`gather_batch` matched the prefetched rows by position): here rows are looked up by
/// row id, so a reordered, shifted, repeated or partly new chunk finds each row in the slot it was given, and a hit
/// never moves.
#[test]
fn rows_are_matched_by_row_id_never_by_position_in_the_chunk() {
    let mut entries = Residents::default();
    let first: Vec<u64> = (1..=32).map(|r| r * 1000).collect();
    let lookup = lookup_rows(&mut entries, &chunk(&first), 1).unwrap();
    let (slot, victims, _) = assign_slots(&entries, 0, 64, 1, lookup.miss_rows.len()).unwrap();
    apply(&mut entries, &lookup, &slot, &victims, 1);
    let given: Given = entries.map.iter().map(|(r, e)| (*r, e.slot)).collect();
    assert_reorders_keep_slots(&mut entries, &first, &given);
    assert_mixed_chunk_keeps_known_slots(&mut entries, &first, &given);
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
    assert_eq!(assign_slots(&entries, next, 8, 2, 4).err(), Some(Error::InvalidDimension));
}
