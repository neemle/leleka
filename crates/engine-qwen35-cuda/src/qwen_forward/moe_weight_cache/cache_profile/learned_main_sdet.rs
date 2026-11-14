//! Pins the learned-main bootstrap: a seeded LRU index equals the scan over the actual ages, refused seeds restore
//! the empty owner, and `learned_main_slot_bound` equals the expanded multiset count. Pure policy, no device.
use super::super::cache_lru_index::LruIndex;
use super::{MoeWeightDescriptor, learned_main_slot_bound};

fn key(layer: u32, expert: u32, role: u8) -> MoeWeightDescriptor {
    MoeWeightDescriptor { layer, expert: Some(expert), role, raw_kind: 18, columns: 2560, rows: 640, bytes: 627_200 }
}

#[test]
fn original_scan_first_actual_age_seed_learned_main_protection_and_capacity() {
    seeded_index_matches_scan_and_stays_coherent();
    seed_refusals_restore_the_empty_owner();
    learned_main_slot_bound_matches_expanded_multiset();
}

fn seeded_index_matches_scan_and_stays_coherent() {
    // Reference FIRST: independent actual-age min over the complete routed map,
    // including entries belonging to the historical ranked prefix.
    let entries: Vec<_> =
        (0..48u32).map(|layer| (key(layer, layer + 1, (layer % 3) as u8), 48 - u64::from(layer))).collect();
    let protected = [entries[47].0, entries[46].0, entries[45].0];
    let old_first =
        entries.iter().filter(|(key, _)| !protected.contains(key)).min_by_key(|(_, age)| *age).map(|(key, _)| *key);
    let mut index = LruIndex::new().unwrap();
    let allocated_metadata = index.metadata_bytes().unwrap();
    assert!(index.seed_existing(48, entries.iter().copied()).is_ok());
    assert_eq!(index.oldest(&protected).unwrap(), old_first);
    assert_eq!(index.matches_existing(48, entries.iter().copied()).unwrap(), entries.len());
    assert_eq!(index.metadata_bytes().unwrap(), allocated_metadata);
    assert!(index.validate_coherence());
    // A historically preloaded member is now a normal evictable node. Removing
    // its real old age and replacing it never touches the independent source map.
    let victim = index.oldest(&[]).unwrap().unwrap();
    assert_eq!(Some(victim), entries.iter().min_by_key(|(_, age)| *age).map(|(key, _)| *key));
    assert!(index.remove(victim).is_ok());
    let changed = key(0, 500, 2);
    let prepared = index.prepare_updates(&[(changed, 49)]).unwrap();
    assert!(index.commit_updates(prepared).is_ok());
    let next_reference =
        entries.iter().filter(|(key, _)| *key != victim).min_by_key(|(_, age)| *age).map(|(key, _)| *key);
    assert_eq!(index.oldest(&[]).unwrap(), next_reference);
    assert!(index.validate_coherence());
    seeding_a_populated_index_is_refused(&mut index, &entries);
}

fn seeding_a_populated_index_is_refused(index: &mut LruIndex, entries: &[(MoeWeightDescriptor, u64)]) {
    let before = index.oldest(&[]).unwrap();
    assert!(index.seed_existing(49, entries.iter().copied()).is_err());
    assert_eq!(index.oldest(&[]).unwrap(), before);
}

fn seed_refusals_restore_the_empty_owner() {
    // Seed refusals restore the existing empty owner completely: duplicate full
    // coordinate, changed descriptor sharing a slot, stale/zero/equal age, foreign
    // coordinate and real owner-age overflow. A valid retry uses the same capacity.
    let mut empty = LruIndex::new().unwrap();
    let mut collision = key(0, 0, 0);
    collision.raw_kind = 22;
    let mut foreign = key(48, 0, 0);
    foreign.bytes = 627_200;
    for bad in [
        vec![(key(0, 0, 0), 1), (key(0, 0, 0), 2)],
        vec![(key(0, 0, 0), 1), (collision, 2)],
        vec![(key(0, 0, 0), 0)],
        vec![(key(0, 0, 0), 3)],
        vec![(key(0, 0, 0), 1), (key(0, 1, 0), 1)],
        vec![(foreign, 1)],
        vec![(key(0, 0, 0), u64::MAX)],
    ] {
        assert!(empty.seed_existing(2, bad.into_iter()).is_err());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.oldest(&[]).unwrap(), None);
        assert!(empty.validate_coherence());
    }
    assert!(empty.seed_existing(2, [(key(0, 0, 0), 2)].into_iter()).is_ok());
    assert_eq!(empty.matches_existing(2, [(key(0, 0, 0), 2)].into_iter()).unwrap(), 1);
    assert!(empty.matches_existing(2, [(collision, 2)].into_iter()).is_err());
    assert!(empty.matches_existing(1, [(key(0, 0, 0), 2)].into_iter()).is_err());
}

fn learned_main_slot_bound_matches_expanded_multiset() {
    // Independent expanded multiset FIRST proves the full per-matrix cardinality
    // bound (rather than prefix-triplet count) under all actual role charges.
    let charges = std::array::from_fn::<_, 48, _>(|layer| [3 + layer, 5 + layer, 9 + layer]);
    let mut reference: Vec<_> = charges.iter().flatten().flat_map(|&charge| std::iter::repeat_n(charge, 512)).collect();
    reference.sort_unstable();
    let total: usize = reference.iter().sum();
    for main in [0usize, 2, 3, 3 * 512 - 1, 3 * 512, 17_000, total - 1, total, usize::MAX] {
        let mut bytes = 0usize;
        let mut count = 0usize;
        for charge in &reference {
            if bytes.checked_add(*charge).is_none_or(|next| next > main) {
                break;
            }
            bytes += charge;
            count += 1;
        }
        assert_eq!(learned_main_slot_bound(&charges, main).unwrap(), count);
    }
    let mut bad_charges = charges;
    bad_charges[47][2] = 0;
    assert!(learned_main_slot_bound(&bad_charges, total).is_err());
    assert_eq!(learned_main_slot_bound(&[[usize::MAX; 3]; 48], usize::MAX).unwrap(), 1);
    // Source-policy/metadata witness only. Shared permanent whole descriptors,
    // actual current map owners and all finite H2D consumers require model proof.
}
