//! Pins the bounded LRU index against a scan oracle: oldest-first order with protected keys, atomic batch refusals,
//! descriptor collisions, a full index and long deterministic churn. Literal descriptors carry no model or device
//! authority, so these tests run without a GPU.
use super::{LruIndex, MAX_KEYS, MoeWeightDescriptor, PER_LAYER, slot};
#[cfg(any(test))]
use super::HOST_LIMIT;
use std::collections::HashMap;

type Oracle = HashMap<MoeWeightDescriptor, u64>;

fn descriptor(ordinal: usize) -> MoeWeightDescriptor {
    assert!(ordinal < MAX_KEYS);
    let within = ordinal % PER_LAYER;
    let (expert, role) = if within < 512 * 3 {
        (Some((within / 3) as u32), (within % 3) as u8)
    } else {
        (None, (within - 512 * 3) as u8)
    };
    let (raw_kind, rows, columns, bytes) = match (expert, role) {
        (Some(_), 0 | 1) => (18, 640, 2560, 627200),
        (Some(_), 2) => (20, 2560, 640, 921600),
        (None, 0 | 1) => (12, 640, 2560, 921600),
        (None, 2) => (8, 2560, 640, 1740800),
        (None, 3) => (30, 1, 2560, 5120),
        _ => unreachable!(),
    };
    MoeWeightDescriptor { layer: (ordinal / PER_LAYER) as u32, expert, role, raw_kind, rows, columns, bytes }
}

fn actual_entries(index: &LruIndex) -> Oracle {
    index.heap.iter().map(|node| (node.key, node.age)).collect()
}

fn assert_live(index: &LruIndex, oracle: &Oracle) {
    assert_eq!(index.len(), oracle.len());
    assert_eq!(actual_entries(index), *oracle);
    assert!(index.heap.len() <= index.limit);
    for (position, node) in index.heap.iter().enumerate() {
        assert_eq!(index.positions[slot(node.key).unwrap()], position);
        assert_eq!(index.entry_age(node.key).unwrap(), Some(node.age));
        assert!(node.age <= index.last_age);
        if position != 0 {
            assert!(index.heap[(position - 1) / 2].age < node.age);
        }
    }
}

fn compare_old_first(index: &LruIndex, oracle: &Oracle, protected: &[MoeWeightDescriptor]) {
    // Call the unchanged original minimum scan BEFORE observing the new index.
    let original = super::super::oldest_weight(
        oracle.iter().filter(|(key, _)| !protected.contains(key)).map(|(key, age)| (*key, *age)),
    );
    let (actual, visits) = index.oldest_with_visits(protected).unwrap();
    assert_eq!(actual, original);
    assert_eq!(index.oldest(protected).unwrap(), original);
    assert!(visits <= 2 * protected.len() + 1);
    assert!(visits <= oracle.len());
}

fn update(index: &mut LruIndex, oracle: &mut Oracle, updates: &[(MoeWeightDescriptor, u64)]) {
    let prepared = index.prepare_updates(updates).unwrap();
    index.commit_updates(prepared).unwrap();
    for &(key, age) in updates {
        oracle.insert(key, age);
    }
    assert_live(index, oracle);
}

fn state(index: &LruIndex) -> (Oracle, Vec<usize>, u64, usize, usize) {
    (actual_entries(index), index.positions.clone(), index.last_age, index.heap.capacity(), index.positions.capacity())
}

fn refused_prepare(index: &LruIndex, updates: &[(MoeWeightDescriptor, u64)]) {
    let before = state(index);
    assert!(index.prepare_updates(updates).is_err());
    assert_eq!(state(index), before);
    assert!(index.validate_coherence());
}

#[test]
fn original_min_first_bounded_lru_index_matches_scan_and_refuses_incoherence() {
    let mut index = LruIndex::new().unwrap();
    let mut oracle = Oracle::new();
    assert!(index.metadata_bytes().unwrap() <= HOST_LIMIT);
    assert!(index.validate_coherence());
    compare_old_first(&index, &oracle, &[]);
    let keys = [descriptor(0), descriptor(1), descriptor(2), descriptor(3)];
    basic_updates_and_removals(&mut index, &mut oracle, &keys);
    descriptor_field_collisions_are_refused(&mut index, &keys);
    let invalid = invalid_coordinates_are_refused(&index, &keys);
    batch_refusals_are_atomic(&mut index, &mut oracle, &keys, invalid);
    partial_triplet_states(&keys, invalid);
    deterministic_long_churn();
    let (mut full, mut full_oracle, capacities, age) = fill_every_domain_slot();
    exercise_full_index(&mut full, &mut full_oracle, capacities, age);
}

fn basic_updates_and_removals(index: &mut LruIndex, oracle: &mut Oracle, keys: &[MoeWeightDescriptor; 4]) {
    update(index, oracle, &[(keys[0], 1), (keys[1], 2), (keys[2], 3)]);
    update(index, oracle, &[(keys[3], 4)]);
    for protected in [&keys[..0], &keys[..1], &keys[..3], &keys[..4]] {
        compare_old_first(index, oracle, protected);
    }
    compare_old_first(index, oracle, &[descriptor(20), keys[0], keys[0]]);
    let before = state(index);
    assert!(index.oldest(&[keys[0]; 5]).is_err());
    assert_eq!(state(index), before);
    update(index, oracle, &[(keys[0], 5), (keys[2], 6)]);
    compare_old_first(index, oracle, &[]);
    index.remove(keys[1]).unwrap();
    oracle.remove(&keys[1]);
    assert_live(index, oracle);
    compare_old_first(index, oracle, &[]);
    let before = state(index);
    assert!(index.remove(keys[1]).is_err());
    assert_eq!(state(index), before);
}

fn descriptor_field_collisions_are_refused(index: &mut LruIndex, keys: &[MoeWeightDescriptor; 4]) {
    // Every full descriptor field remains associated with its logical matrix slot.
    for field in 0..4 {
        let mut collision = keys[0];
        match field {
            0 => collision.raw_kind += 1,
            1 => collision.rows += 1,
            2 => collision.columns += 1,
            _ => collision.bytes += 1,
        }
        refused_prepare(index, &[(collision, 7)]);
        let before = state(index);
        assert!(index.remove(collision).is_err());
        assert_eq!(state(index), before);
    }
}

fn invalid_coordinates_are_refused(index: &LruIndex, keys: &[MoeWeightDescriptor; 4]) -> MoeWeightDescriptor {
    let mut invalid = keys[0];
    for field in 0..4 {
        match field {
            0 => invalid.layer = 48,
            1 => {
                invalid = keys[0];
                invalid.expert = Some(512);
            }
            2 => {
                invalid = keys[0];
                invalid.role = 3;
            }
            _ => {
                invalid = descriptor(1536);
                invalid.role = 4;
            }
        }
        refused_prepare(index, &[(invalid, 7)]);
        let before = state(index);
        assert!(index.oldest(&[invalid]).is_err());
        assert_eq!(state(index), before);
    }
    invalid
}

fn batch_refusals_are_atomic(
    index: &mut LruIndex,
    oracle: &mut Oracle,
    keys: &[MoeWeightDescriptor; 4],
    invalid: MoeWeightDescriptor,
) {
    refused_prepare(index, &[]);
    refused_prepare(index, &[(keys[0], 7); 4]);
    refused_prepare(index, &[(keys[0], 6)]);
    refused_prepare(index, &[(keys[0], 8), (keys[2], 7)]);
    refused_prepare(index, &[(keys[0], 7), (keys[0], 8)]);

    // Metadata batch preflight must be atomic on a late bad key and a stale owner.
    refused_prepare(index, &[(keys[1], 7), (descriptor(4), 8), (invalid, 9)]);
    let stale = index.prepare_updates(&[(keys[1], 7)]).unwrap();
    update(index, oracle, &[(keys[3], 8)]);
    let before = state(index);
    assert!(index.commit_updates(stale).is_err());
    assert_eq!(state(index), before);
    foreign_owner_commit_is_refused(index, keys);
    let stale_remove = index.prepare_updates(&[(keys[1], 9)]).unwrap();
    index.remove(keys[2]).unwrap();
    oracle.remove(&keys[2]);
    let before = state(index);
    assert!(index.commit_updates(stale_remove).is_err());
    assert_eq!(state(index), before);
    assert_live(index, oracle);
}

fn foreign_owner_commit_is_refused(index: &LruIndex, keys: &[MoeWeightDescriptor; 4]) {
    let foreign = index.prepare_updates(&[(keys[1], 9)]).unwrap();
    let mut other = LruIndex::new().unwrap();
    let other_before = state(&other);
    assert!(other.commit_updates(foreign).is_err());
    assert_eq!(state(&other), other_before);
    assert!(other.validate_coherence());
}

fn partial_triplet_states(keys: &[MoeWeightDescriptor; 4], invalid: MoeWeightDescriptor) {
    // Partial triplet metadata states are permitted; no weight-upload success is inferred.
    let mut partial = LruIndex::with_capacity(3).unwrap();
    let mut partial_oracle = Oracle::new();
    update(&mut partial, &mut partial_oracle, &[(keys[0], 1)]);
    compare_old_first(&partial, &partial_oracle, &[]);
    refused_prepare(&partial, &[(keys[1], 2), (invalid, 3)]);
    update(&mut partial, &mut partial_oracle, &[(keys[1], 2), (keys[2], 3)]);
    refused_prepare(&partial, &[(keys[0], 4), (keys[3], 5)]);
    partial.remove(keys[1]).unwrap();
    partial_oracle.remove(&keys[1]);
    update(&mut partial, &mut partial_oracle, &[(keys[3], 4)]);
    compare_old_first(&partial, &partial_oracle, &[keys[0]]);
    assert!(partial.validate_coherence());
    assert!(LruIndex::with_capacity(0).is_err());
    assert!(LruIndex::with_capacity(MAX_KEYS + 1).is_err());
}

fn deterministic_long_churn() {
    // Deterministic long churn: all live entries checked, full map scan sampled.
    let mut churn = LruIndex::with_capacity(256).unwrap();
    let mut churn_oracle = Oracle::new();
    let capacities = (churn.heap.capacity(), churn.positions.capacity());
    let mut age = 0u64;
    for turn in 0..8192usize {
        let ordinal = (turn * 73 + turn / 11) % 256;
        let key = descriptor(ordinal);
        if turn.is_multiple_of(5) && churn_oracle.contains_key(&key) {
            churn.remove(key).unwrap();
            churn_oracle.remove(&key);
            assert_live(&churn, &churn_oracle);
        } else {
            age = age.checked_add(1).unwrap();
            update(&mut churn, &mut churn_oracle, &[(key, age)]);
        }
        let protected: Vec<_> = (0..turn % 5).map(|n| descriptor((ordinal + n * 19) % 256)).collect();
        compare_old_first(&churn, &churn_oracle, &protected);
        if turn.is_multiple_of(257) {
            assert!(churn.validate_coherence());
        }
        assert_eq!((churn.heap.capacity(), churn.positions.capacity()), capacities);
    }
    assert!(churn.validate_coherence());
}

type FullIndex = (LruIndex, Oracle, (usize, usize), u64);

fn fill_every_domain_slot() -> FullIndex {
    // Cover every routed and shared domain slot, including the maximum valid key.
    let mut full = LruIndex::new().unwrap();
    let mut full_oracle = Oracle::new();
    let capacities = (full.heap.capacity(), full.positions.capacity());
    let mut age = 0u64;
    for first in (0..MAX_KEYS).step_by(3) {
        let batch: Vec<_> = (first..(first + 3).min(MAX_KEYS))
            .map(|ordinal| {
                age = age.checked_add(1).unwrap();
                (descriptor(ordinal), age)
            })
            .collect();
        let prepared = full.prepare_updates(&batch).unwrap();
        full.commit_updates(prepared).unwrap();
        for (key, next_age) in batch {
            full_oracle.insert(key, next_age);
        }
        if first.is_multiple_of(4095) {
            compare_old_first(&full, &full_oracle, &[]);
        }
    }
    (full, full_oracle, capacities, age)
}

fn exercise_full_index(full: &mut LruIndex, full_oracle: &mut Oracle, capacities: (usize, usize), age: u64) {
    assert_eq!(full.len(), 73920);
    assert_live(full, full_oracle);
    assert!(full.validate_coherence());
    assert!(full.metadata_bytes().unwrap() <= HOST_LIMIT);
    for protected in [vec![], vec![descriptor(0)], (0..4).map(descriptor).collect()] {
        compare_old_first(full, full_oracle, &protected);
    }
    let end = descriptor(MAX_KEYS - 1);
    update(full, full_oracle, &[(end, age + 1), (descriptor(0), age + 2)]);
    full.remove(end).unwrap();
    full_oracle.remove(&end);
    update(full, full_oracle, &[(end, age + 3)]);
    compare_old_first(full, full_oracle, &[descriptor(1), descriptor(2), descriptor(3), descriptor(4)]);
    assert_eq!((full.heap.capacity(), full.positions.capacity()), capacities);
    assert!(full.validate_coherence());

    // Existing caller age arithmetic cannot wrap into a valid metadata update.
    update(full, full_oracle, &[(end, u64::MAX)]);
    assert_eq!(full.last_age.checked_add(1), None);
    refused_prepare(full, &[(descriptor(0), 0)]);
    refused_prepare(full, &[(descriptor(0), u64::MAX)]);
    compare_old_first(full, full_oracle, &[]);
    assert!(full.validate_coherence());
    println!(
        "LRU_METADATA_COMPLETE keys=73920 churn=8192 protected_max=4 lookup_visit_bound=2P+1 \
         metadata_bytes={} device_resources=0",
        full.metadata_bytes().unwrap()
    );
}
