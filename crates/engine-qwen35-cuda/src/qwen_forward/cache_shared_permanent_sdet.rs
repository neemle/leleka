//! Pure metadata/budget proof; never constructs a ModelBinding or device owner.
use super::*;

fn descriptor_set() -> Vec<[MoeWeightDescriptor; 4]> {
    (0..48u32)
        .map(|layer| {
            [
                MoeWeightDescriptor {
                    layer,
                    expert: None,
                    role: 0,
                    raw_kind: 14,
                    columns: 2560,
                    rows: 640,
                    bytes: 1_344_000,
                },
                MoeWeightDescriptor {
                    layer,
                    expert: None,
                    role: 1,
                    raw_kind: 14,
                    columns: 2560,
                    rows: 640,
                    bytes: 1_344_000,
                },
                MoeWeightDescriptor {
                    layer,
                    expert: None,
                    role: 2,
                    raw_kind: 8,
                    columns: 640,
                    rows: 2560,
                    bytes: 1_740_800,
                },
                MoeWeightDescriptor { layer, expert: None, role: 3, raw_kind: 30, columns: 2560, rows: 1, bytes: 5120 },
            ]
        })
        .collect()
}
fn selected_storage() -> Vec<bool> {
    vec![false; 48 * 512]
}
fn reference_prefix(profile: &RankedProfile, totals: &[usize; 48], capacity: usize) -> (usize, usize) {
    let mut bytes = 0;
    let mut count = 0;
    for &(layer, _) in profile.ordered_pairs() {
        if bytes + totals[usize::from(layer)] > capacity {
            break;
        }
        bytes += totals[usize::from(layer)];
        count += 1;
    }
    (count, bytes)
}
#[test]
fn original_plan_first_shared_main_only_precharge_and_actual_role_counter_ledger() {
    let profile =
        RankedProfile { pairs: (0..48u16).flat_map(|layer| (0..512u16).map(move |expert| (layer, expert))).collect() };
    let charges = std::array::from_fn::<_, 48, _>(|layer| [627_200 + layer, 627_200 + layer, 921_816 + layer]);
    let totals = charges.map(|roles| roles.into_iter().sum::<usize>());
    let shared_keys = descriptor_set();
    let shared_total: usize = shared_keys.iter().flatten().map(|key| key.bytes).sum();
    assert_eq!(shared_total, SHARED_MAX_BYTES);
    let window_spill = (1usize << 30) + 16_975_108;
    let largest = *totals.iter().max().unwrap();
    let spill = window_spill + largest;
    let safety = 128 * 1024 * 1024;
    let base = 2usize << 30;
    let budget = 28usize << 30;
    let initial_free = 26usize << 30;
    // Old production planner FIRST, using the independently precharged ledger.
    // The new API receives actual post-upload allocated/free and reduces MAIN only.
    let old_limits = ProfileLimits {
        main_cap: (24usize << 30) - shared_total,
        allocated: base + shared_total,
        device_budget: budget,
        physical_free: initial_free - shared_total,
        working_reserve: safety,
        window_spill,
    };
    let old = PrefixPlan::new(&profile, &charges, old_limits).unwrap();
    let remaining = remaining_shared_main(24usize << 30, shared_total).unwrap();
    assert_eq!(remaining, (24usize << 30) - shared_total);
    let current = PrefixPlan::new_shared_with_storage(
        &profile,
        &charges,
        ProfileLimits {
            main_cap: remaining,
            allocated: base + shared_total,
            device_budget: budget,
            physical_free: initial_free - shared_total,
            working_reserve: safety,
            window_spill,
        },
        selected_storage(),
    )
    .unwrap();
    let independently_available = ((24usize << 30) - shared_total - spill)
        .min(budget - base - shared_total - spill - safety)
        .min(initial_free - shared_total - spill - safety);
    let expected = reference_prefix(&profile, &totals, independently_available);
    assert_eq!((current.prefix, current.charged_bytes), expected);
    assert_eq!(
        (current.prefix, current.charged_bytes, current.spill_reserve),
        (old.prefix, old.charged_bytes, old.spill_reserve)
    );
    assert_eq!(current.selected, old.selected);
    // Each independent MAIN / typed / physical boundary is exact; one byte short refuses.
    for constraint in 0..3 {
        for deficit in [0usize, 1] {
            let mut limits = ProfileLimits {
                main_cap: remaining,
                allocated: base + shared_total,
                device_budget: budget,
                physical_free: initial_free - shared_total,
                working_reserve: safety,
                window_spill,
            };
            match constraint {
                0 => limits.main_cap = spill + totals[0] - deficit,
                1 => limits.device_budget = limits.allocated + spill + safety + totals[0] - deficit,
                _ => limits.physical_free = spill + safety + totals[0] - deficit,
            }
            let first = PrefixPlan::new(&profile, &charges, limits);
            let next = PrefixPlan::new_shared_with_storage(&profile, &charges, limits, selected_storage());
            if deficit == 0 {
                assert_eq!(first.unwrap().prefix, 1);
                assert_eq!(next.unwrap().prefix, 1);
            } else {
                assert!(matches!(first, Err(Error::InputAllocation)));
                assert!(matches!(next, Err(Error::InputAllocation)));
            }
        }
    }
    assert!(matches!(remaining_shared_main(shared_total - 1, shared_total), Err(Error::InputAllocation)));
    assert!(matches!(remaining_shared_main(usize::MAX, SHARED_MAX_BYTES + 1), Err(Error::InvalidDimension)));
    assert!(matches!(remaining_shared_main(usize::MAX, 0), Err(Error::InvalidDimension)));
    assert!(matches!(
        PrefixPlan::new_shared_with_storage(
            &profile,
            &charges,
            ProfileLimits {
                main_cap: remaining,
                allocated: base,
                device_budget: budget,
                physical_free: initial_free,
                working_reserve: safety,
                window_spill: usize::MAX,
            },
            selected_storage()
        ),
        Err(Error::Overflow)
    ));
    let mut changed_storage = selected_storage();
    changed_storage[24_575] = true;
    assert!(matches!(
        PrefixPlan::new_shared_with_storage(
            &profile,
            &charges,
            ProfileLimits {
                main_cap: remaining,
                allocated: base,
                device_budget: budget,
                physical_free: initial_free,
                working_reserve: safety,
                window_spill,
            },
            changed_storage
        ),
        Err(Error::IdentityMismatch)
    ));
    // Exact whole descriptor identity, never just layer/role/count matches.
    let mut pool = SharedPermanentPool::new(shared_keys.clone()).unwrap();
    assert_eq!(pool.descriptor_count(), 192);
    assert_eq!(pool.bytes, shared_total);
    assert!(pool.metadata_bytes().unwrap() < HOST_CAP);
    for key in shared_keys.iter().flatten().copied() {
        assert!(pool.contains(key));
        let mut bad = key;
        bad.bytes += 1;
        assert!(!pool.contains(bad));
        bad = key;
        bad.raw_kind += 1;
        assert!(!pool.contains(bad));
        bad = key;
        bad.expert = Some(0);
        assert!(!pool.contains(bad));
        pool.fill(key, key.bytes, key.bytes);
    }
    // A quartet that is internally consistent but sits at the wrong layer index is an identity mismatch;
    // a quartet whose members disagree on the layer fails descriptor validation first.
    let mut malformed = shared_keys.clone();
    malformed[47].iter_mut().for_each(|key| key.layer = 0);
    assert!(matches!(SharedPermanentPool::new(malformed), Err(Error::IdentityMismatch)));
    let mut malformed = shared_keys.clone();
    malformed[47][3].layer = 0;
    assert!(matches!(SharedPermanentPool::new(malformed), Err(Error::InvalidDimension)));
    let mut malformed = shared_keys.clone();
    malformed[0][0].bytes -= 1;
    assert!(matches!(SharedPermanentPool::new(malformed), Err(Error::InvalidDimension)));
    let mut malformed = shared_keys.clone();
    malformed.pop();
    assert!(matches!(SharedPermanentPool::new(malformed), Err(Error::InvalidDimension)));
    assert_eq!(pool.roles.iter().map(|c| c.source_read_bytes).sum::<u64>(), shared_total as u64);
    assert_eq!(pool.roles.iter().map(|c| c.upload_bytes).sum::<u64>(), shared_total as u64);
    assert_eq!(pool.roles.iter().map(|c| c.fills).sum::<u64>(), 192);
    pool.finish_preload();
    for key in shared_keys.iter().flatten().copied() {
        pool.hit(key);
    }
    let routed = MoeWeightDescriptor {
        layer: 47,
        expert: Some(511),
        role: 2,
        raw_kind: 20,
        columns: 640,
        rows: 2560,
        bytes: 921_600,
    };
    pool.fill(routed, routed.bytes, routed.bytes + 216);
    pool.hit(routed);
    pool.evict(routed, routed.bytes + 216);
    let requests = pool.request_roles().unwrap();
    assert_eq!(requests.iter().map(|c| c.hits).sum::<u64>(), 193);
    assert_eq!(requests.iter().map(|c| c.fills).sum::<u64>(), 1);
    assert_eq!(requests[2].source_read_bytes, 921_600);
    assert_eq!(requests[2].upload_bytes, 921_816);
    assert_eq!(requests[2].evictions, 1);
    assert_eq!(requests[2].eviction_bytes, 921_816);
    assert!(requests[3..].iter().all(|c| c.fills == 0 && c.evictions == 0 && c.upload_bytes == 0 && c.hits == 48));
    assert_eq!(pool.preload_roles.iter().map(|c| c.upload_bytes).sum::<u64>(), shared_total as u64);
}
