//! Tests of KV streaming: plan modes, resolve guards, map consistency and counters after eviction, slots used by
//! the call never being victims, miss-order effects, refusal of too many blocks, ring table and state size.

use super::*;

const S: QsaShapes = QsaShapes::real();

/// A resolve call of `query_count` queries of width `capacity` over four-cell blocks.
fn resolve_batch<'a>(ids: &'a [i32], steps: &'a [i32], query_count: usize, capacity: usize) -> ResolveBatch<'a> {
    ResolveBatch { ids, steps, query_count, capacity, page_size: 4 }
}

#[test]
fn plan_matches_the_documented_modes() {
    let sw = PlanSwitches::default();
    // not streaming: all pages resident
    let p = kv_plan(&S, 262_144, 0, 0, sw);
    assert_eq!((p.mode, p.pages, p.slots, p.pooled_rows), (StreamMode::Resident, 65_536, 65_536, 65_538));
    // streaming 32768 cells of a 262144 context: 8192 slots
    let p = kv_plan(&S, 262_144, 0, 32_768, sw);
    assert_eq!((p.mode, p.slots), (StreamMode::Streamed, 8192));
    // below the minimum the minimum applies (20480 cells = 5120 slots)
    let p = kv_plan(&S, 262_144, 0, 1000, sw);
    assert_eq!((p.mode, p.slots), (StreamMode::Streamed, 5120));
    // a context that fits is not streamed
    let p = kv_plan(&S, 16_384, 0, 20_480, sw);
    assert_eq!(p.mode, StreamMode::Resident);
    // the drafter's ring
    let p = kv_plan(&S, 262_144, 256, 20_480, sw);
    assert_eq!((p.mode, p.slots, p.pooled_rows), (StreamMode::Ring, 64, 2));
    // forced fully resident
    assert_eq!(kv_plan(&S, 262_144, -1, 20_480, sw).mode, StreamMode::Resident);
    // A/B switches
    let ring_off = PlanSwitches { ring_off: true, main_off: false };
    assert_eq!(kv_plan(&S, 262_144, 256, 20_480, ring_off).mode, StreamMode::Resident);
    let main_off = PlanSwitches { ring_off: false, main_off: true };
    assert_eq!(kv_plan(&S, 262_144, 0, 20_480, main_off).mode, StreamMode::Resident);
}

#[test]
fn resolve_guards() {
    assert_eq!(check_resolve(&S, 5120, 8, 2051), Ok(()));
    assert_eq!(check_resolve(&S, 1000, 1, 70), Err(StreamError::TooFewSlots));
    assert_eq!(check_resolve(&S, 1024, 8, 2051), Err(StreamError::CallTooLarge));
    let mut odd = S;
    odd.n_head_kv = 1;
    odd.page_size = 1; // 1 x 1 x 4 groups x 2 B = 8 B per block run
    assert_eq!(check_resolve(&odd, 5120, 1, 70), Err(StreamError::ScaleRunAlignment));
}

fn lcg(s: &mut u64) -> u32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*s >> 32) as u32
}

/// Selections shaped like the indexer's: ascending, whole 4-cell blocks.
fn selection(seed: &mut u64, n_blocks: u32, nb: usize) -> Vec<i32> {
    let mut blocks = std::collections::BTreeSet::new();
    while blocks.len() < nb {
        blocks.insert((lcg(seed) % n_blocks) as i32);
    }
    blocks.into_iter().flat_map(|b| (0..4).map(move |i| b * 4 + i)).collect()
}

fn run_calls(map: &mut StreamMap, calls: usize, nb: usize, n_q: usize) {
    let cap = nb * 4;
    let mut seed = 99u64;
    for _ in 0..calls {
        let mut ids = Vec::new();
        let mut steps = Vec::new();
        for _ in 0..n_q {
            let sel = selection(&mut seed, map.page_table.len() as u32, nb);
            steps.extend_from_slice(&[0, 0, 0, sel.len() as i32]);
            ids.extend_from_slice(&sel);
        }
        let report = map.resolve(resolve_batch(&ids, &steps, n_q, cap), &MissOrder::Canonical).unwrap();
        assert_eq!(report.placed, report.misses);
        assert!(map.is_consistent());
        // every selected block is resident after the call
        for q in 0..n_q {
            for i in 0..steps[q * 4 + 3] as usize {
                assert!(map.page_table[(ids[q * cap + i] / 4) as usize] >= 0);
            }
        }
    }
}

#[test]
fn eviction_keeps_the_map_consistent_and_counters_add_up() {
    let mut map = StreamMap::new(2000, 1100);
    run_calls(&mut map, 60, 20, 3);
    let c = map.counters();
    assert!(!c.overflow);
    assert_eq!(c.calls, 60);
    assert!(c.misses > 0 && c.misses < c.lookups, "{c:?}");
    assert_eq!(map.resident_blocks(), 1100.min(map.resident_blocks()));
    assert!(map.resident_blocks() <= 1100);
    // a repeated call is all hits
    let ids: Vec<i32> = (0..40).collect();
    let steps = [0, 0, 0, 40];
    map.resolve(resolve_batch(&ids, &steps, 1, 40), &MissOrder::Canonical).unwrap();
    let before = map.counters().misses;
    let r = map.resolve(resolve_batch(&ids, &steps, 1, 40), &MissOrder::Canonical).unwrap();
    assert_eq!(r.misses, 0);
    assert_eq!(map.counters().misses, before);
}

#[test]
fn a_slot_used_by_the_call_is_never_a_victim() {
    let mut map = StreamMap::new(3000, 1030);
    // fill every slot with blocks 0..1030
    for chunk in 0..(1030 / 40 + 1) {
        let first = chunk * 40;
        let ids: Vec<i32> = (first * 4..(first + 40) * 4).collect();
        let steps = [0, 0, 0, ids.len() as i32];
        map.resolve(resolve_batch(&ids, &steps, 1, ids.len()), &MissOrder::Canonical).unwrap();
    }
    assert_eq!(map.resident_blocks(), 1030);
    // one call that hits 40 resident blocks and misses 40 new ones: no hit block may be evicted
    let mut ids: Vec<i32> = (100..140).flat_map(|b| (0..4).map(move |i| b * 4 + i)).collect();
    ids.extend((2000..2040).flat_map(|b| (0..4).map(move |i| b * 4 + i)));
    let steps = [0, 0, 0, ids.len() as i32];
    map.resolve(resolve_batch(&ids, &steps, 1, ids.len()), &MissOrder::Canonical).unwrap();
    for b in 100..140 {
        assert!(map.page_table[b] >= 0, "hit block {b} was evicted");
    }
    for b in 2000..2040 {
        assert!(map.page_table[b] >= 0);
    }
}

#[test]
fn observed_miss_order_changes_only_the_pairing_not_the_victim_set() {
    let ids: Vec<i32> = [7, 3, 500, 9].iter().flat_map(|b: &i32| (0..4).map(move |i| b * 4 + i)).collect();
    // ids must be ascending for the dedupe; resolve a sorted selection
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    let steps = [0, 0, 0, sorted.len() as i32];
    let mut a = StreamMap::new(600, 1030);
    let mut b = a.clone();
    a.resolve(resolve_batch(&sorted, &steps, 1, sorted.len()), &MissOrder::Canonical).unwrap();
    b.resolve(resolve_batch(&sorted, &steps, 1, sorted.len()), &MissOrder::Observed(vec![500, 9, 3, 7])).unwrap();
    let mut sa = a.miss_slot[..4].to_vec();
    let mut sb = b.miss_slot[..4].to_vec();
    sa.sort_unstable();
    sb.sort_unstable();
    assert_eq!(sa, sb);
    assert_ne!(a.page_table, b.page_table);
    assert!(a.is_consistent() && b.is_consistent());
    assert_eq!(
        a.resolve(resolve_batch(&sorted, &steps, 1, sorted.len()), &MissOrder::Observed(vec![1, 2, 3, 4])),
        Err(StreamError::BadMissOrder)
    );
}

#[test]
fn too_many_distinct_blocks_for_the_slots_is_refused() {
    let mut map = StreamMap::new(5000, 1024);
    let ids: Vec<i32> = (0..1025 * 4).collect();
    let steps = [0, 0, 0, ids.len() as i32];
    let refused = map.resolve(resolve_batch(&ids, &steps, 1, ids.len()), &MissOrder::Canonical);
    assert_eq!(refused, Err(StreamError::CallTooLarge));
}

#[test]
fn ring_table_and_restore() {
    let t = ring_table(10, 4);
    assert_eq!(t, [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]);
    let rows = 10 * S.rows_per_page();
    let mut host = PoolSet::new(KvFormat::Int8, &S, rows).unwrap();
    for (i, b) in host.k_q.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    for (i, b) in host.k_scale.iter_mut().enumerate() {
        *b = (i % 13) as u8;
    }
    let mut ring = PoolSet::new(KvFormat::Int8, &S, 4 * S.rows_per_page()).unwrap();
    ring_restore(&mut ring, &host, &S, StreamFormat::Int8, RingSpan { first_block: 6, end_block: 10, slot_count: 4 });
    let len = 2048; // k_q bytes of a block
    for b in 6..10 {
        let sl = b % 4;
        assert_eq!(ring.k_q[sl * len..(sl + 1) * len], host.k_q[b * len..(b + 1) * len]);
    }
}

#[test]
fn state_bytes_grow_with_resident_slots_only() {
    let sw = PlanSwitches::default();
    let full =
        qsa_state_bytes(&S, KvFormat::Int8, StateCells { max_cells: 262_144, ring_cells: 0, kv_resident: 0 }, true, sw);
    let streamed = qsa_state_bytes(
        &S,
        KvFormat::Int8,
        StateCells { max_cells: 262_144, ring_cells: 0, kv_resident: 20_480 },
        true,
        sw,
    );
    assert!(streamed < full);
    // the streamed state is the resident one minus the evicted pages' KV, plus the map
    let removed = kv_pool_bytes(KvFormat::Int8, &S, 65_536) - kv_pool_bytes(KvFormat::Int8, &S, 5120);
    assert_eq!(full - streamed, removed - map_bytes(5120) - 6 * 16);
    assert_eq!(host_copy_bytes(&S, KvFormat::Int8, 65_536), Some(65_536 * 4224 + 1024));
    assert_eq!(host_copy_bytes(&S, KvFormat::K8V4, 10), None);
}
