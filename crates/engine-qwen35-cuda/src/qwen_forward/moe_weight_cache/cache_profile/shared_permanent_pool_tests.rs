//! Pure metadata/budget proof; never constructs a ModelBinding or device owner.
use super::{
    Error, HOST_CAP, MoeWeightDescriptor, PrefixPlan, ProfileLimits, RankedProfile, SHARED_MAX_BYTES,
    SharedPermanentPool, remaining_shared_main,
};

/// The Flash-Next dims the Flash-Next quartets of these tests belong to.
const FLASH_DIMS: leleka_cuda_driver::Dims = leleka_cuda_driver::FLASH_NEXT.geometry.dims();

/// Shape, quantisation kind and byte size of one shared-expert weight role, independent of the layer.
struct SharedRoleShape {
    role: u8,
    raw_kind: u32,
    columns: usize,
    rows: usize,
    bytes: usize,
}
fn shared_descriptor(layer: u32, shape: SharedRoleShape) -> MoeWeightDescriptor {
    let SharedRoleShape { role, raw_kind, columns, rows, bytes } = shape;
    MoeWeightDescriptor { layer, expert: None, role, raw_kind, columns, rows, bytes }
}
fn descriptor_set() -> Vec<[MoeWeightDescriptor; 4]> {
    (0..48u32)
        .map(|layer| {
            [
                shared_descriptor(
                    layer,
                    SharedRoleShape { role: 0, raw_kind: 14, columns: 2560, rows: 640, bytes: 1_344_000 },
                ),
                shared_descriptor(
                    layer,
                    SharedRoleShape { role: 1, raw_kind: 14, columns: 2560, rows: 640, bytes: 1_344_000 },
                ),
                shared_descriptor(
                    layer,
                    SharedRoleShape { role: 2, raw_kind: 8, columns: 640, rows: 2560, bytes: 1_740_800 },
                ),
                shared_descriptor(
                    layer,
                    SharedRoleShape { role: 3, raw_kind: 30, columns: 2560, rows: 1, bytes: 5120 },
                ),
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

/// The literal profile, charges and budget ceilings every phase of the proof shares.
struct SharedLedger {
    profile: RankedProfile,
    charges: [[usize; 3]; 48],
    totals: [usize; 48],
    shared_keys: Vec<[MoeWeightDescriptor; 4]>,
    shared_total: usize,
    window_spill: usize,
    spill: usize,
    safety: usize,
    base: usize,
    budget: usize,
    initial_free: usize,
    remaining: usize,
}

impl SharedLedger {
    fn new() -> Self {
        let profile = RankedProfile {
            pairs: (0..48u16).flat_map(|layer| (0..512u16).map(move |expert| (layer, expert))).collect(),
        };
        let charges = std::array::from_fn::<_, 48, _>(|layer| [627_200 + layer, 627_200 + layer, 921_816 + layer]);
        let totals = charges.map(|roles| roles.into_iter().sum::<usize>());
        let shared_keys = descriptor_set();
        let shared_total: usize = shared_keys.iter().flatten().map(|key| key.bytes).sum();
        assert_eq!(shared_total, SHARED_MAX_BYTES);
        let window_spill = (1usize << 30) + 16_975_108;
        let spill = window_spill + *totals.iter().max().unwrap();
        let remaining = remaining_shared_main(24usize << 30, shared_total).unwrap();
        assert_eq!(remaining, (24usize << 30) - shared_total);
        Self {
            profile,
            charges,
            totals,
            shared_keys,
            shared_total,
            window_spill,
            spill,
            safety: 128 * 1024 * 1024,
            base: 2usize << 30,
            budget: 28usize << 30,
            initial_free: 26usize << 30,
            remaining,
        }
    }
    /// The production planner's limits after the shared quartets were actually charged.
    fn limits(&self) -> ProfileLimits {
        ProfileLimits {
            main_cap: self.remaining,
            allocated: self.base + self.shared_total,
            device_budget: self.budget,
            physical_free: self.initial_free - self.shared_total,
            working_reserve: self.safety,
            window_spill: self.window_spill,
        }
    }
    /// Limits before any shared upload: the storage and overflow refusals do not depend on the charge.
    fn uncharged_limits(&self) -> ProfileLimits {
        ProfileLimits {
            main_cap: self.remaining,
            allocated: self.base,
            device_budget: self.budget,
            physical_free: self.initial_free,
            working_reserve: self.safety,
            window_spill: self.window_spill,
        }
    }
    fn new_matches_old_planner(&self) {
        // Old production planner FIRST, using the independently precharged ledger.
        // The new API receives actual post-upload allocated/free and reduces MAIN only.
        let old_limits = ProfileLimits { main_cap: (24usize << 30) - self.shared_total, ..self.limits() };
        let old = PrefixPlan::new(&self.profile, &self.charges, old_limits).unwrap();
        let current =
            PrefixPlan::new_shared_with_storage(&self.profile, &self.charges, self.limits(), selected_storage())
                .unwrap();
        let independently_available = ((24usize << 30) - self.shared_total - self.spill)
            .min(self.budget - self.base - self.shared_total - self.spill - self.safety)
            .min(self.initial_free - self.shared_total - self.spill - self.safety);
        let expected = reference_prefix(&self.profile, &self.totals, independently_available);
        assert_eq!((current.prefix, current.charged_bytes), expected);
        assert_eq!(
            (current.prefix, current.charged_bytes, current.spill_reserve),
            (old.prefix, old.charged_bytes, old.spill_reserve)
        );
        assert_eq!(current.selected, old.selected);
    }
    /// Each independent MAIN / typed / physical boundary is exact; one byte short refuses.
    fn boundaries_are_exact(&self) {
        for constraint in 0..3 {
            for deficit in [0usize, 1] {
                let mut limits = self.limits();
                match constraint {
                    0 => limits.main_cap = self.spill + self.totals[0] - deficit,
                    1 => limits.device_budget = limits.allocated + self.spill + self.safety + self.totals[0] - deficit,
                    _ => limits.physical_free = self.spill + self.safety + self.totals[0] - deficit,
                }
                let first = PrefixPlan::new(&self.profile, &self.charges, limits);
                let next =
                    PrefixPlan::new_shared_with_storage(&self.profile, &self.charges, limits, selected_storage());
                if deficit == 0 {
                    assert_eq!(first.unwrap().prefix, 1);
                    assert_eq!(next.unwrap().prefix, 1);
                } else {
                    assert!(matches!(first, Err(Error::InputAllocation)));
                    assert!(matches!(next, Err(Error::InputAllocation)));
                }
            }
        }
    }
    fn refusals(&self) {
        let shared_total = self.shared_total;
        assert!(matches!(remaining_shared_main(shared_total - 1, shared_total), Err(Error::InputAllocation)));
        assert!(matches!(remaining_shared_main(usize::MAX, SHARED_MAX_BYTES + 1), Err(Error::InvalidDimension)));
        assert!(matches!(remaining_shared_main(usize::MAX, 0), Err(Error::InvalidDimension)));
        let overflow = ProfileLimits { window_spill: usize::MAX, ..self.uncharged_limits() };
        assert!(matches!(
            PrefixPlan::new_shared_with_storage(&self.profile, &self.charges, overflow, selected_storage()),
            Err(Error::Overflow)
        ));
        let mut changed_storage = selected_storage();
        changed_storage[24_575] = true;
        assert!(matches!(
            PrefixPlan::new_shared_with_storage(&self.profile, &self.charges, self.uncharged_limits(), changed_storage),
            Err(Error::IdentityMismatch)
        ));
    }
    /// Exact whole descriptor identity, never just layer/role/count matches.
    fn exact_descriptor_identity(&self) -> SharedPermanentPool {
        let mut pool = SharedPermanentPool::new(self.shared_keys.clone(), FLASH_DIMS).unwrap();
        assert_eq!(pool.descriptor_count(), 192);
        assert_eq!(pool.bytes, self.shared_total);
        assert!(pool.metadata_bytes().unwrap() < HOST_CAP);
        for key in self.shared_keys.iter().flatten().copied() {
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
        pool
    }
    /// A quartet that is internally consistent but sits at the wrong layer index is an identity mismatch;
    /// a quartet whose members disagree on the layer fails descriptor validation first.
    fn malformed_quartets_refuse(&self) {
        let mut malformed = self.shared_keys.clone();
        malformed[47].iter_mut().for_each(|key| key.layer = 0);
        assert!(matches!(SharedPermanentPool::new(malformed, FLASH_DIMS), Err(Error::IdentityMismatch)));
        let mut malformed = self.shared_keys.clone();
        malformed[47][3].layer = 0;
        assert!(matches!(SharedPermanentPool::new(malformed, FLASH_DIMS), Err(Error::InvalidDimension)));
        let mut malformed = self.shared_keys.clone();
        malformed[0][0].bytes -= 1;
        assert!(matches!(SharedPermanentPool::new(malformed, FLASH_DIMS), Err(Error::InvalidDimension)));
        let mut malformed = self.shared_keys.clone();
        malformed.pop();
        assert!(matches!(SharedPermanentPool::new(malformed, FLASH_DIMS), Err(Error::InvalidDimension)));
    }
    fn drive_pool_traffic(&self, pool: &mut SharedPermanentPool) {
        pool.finish_preload();
        for key in self.shared_keys.iter().flatten().copied() {
            pool.hit(key);
        }
        let routed = shared_routed_descriptor();
        pool.fill(routed, routed.bytes, routed.bytes + 216);
        pool.hit(routed);
        pool.evict(routed, routed.bytes + 216);
    }
    fn request_ledger(&self, pool: &SharedPermanentPool) {
        let requests = pool.request_roles().unwrap();
        assert_eq!(requests.iter().map(|c| c.hits).sum::<u64>(), 193);
        assert_eq!(requests.iter().map(|c| c.fills).sum::<u64>(), 1);
        assert_eq!(requests[2].source_read_bytes, 921_600);
        assert_eq!(requests[2].upload_bytes, 921_816);
        assert_eq!(requests[2].evictions, 1);
        assert_eq!(requests[2].eviction_bytes, 921_816);
        assert!(requests[3..].iter().all(|c| c.fills == 0 && c.evictions == 0 && c.upload_bytes == 0 && c.hits == 48));
        assert_eq!(pool.preload_roles.iter().map(|c| c.upload_bytes).sum::<u64>(), self.shared_total as u64);
    }
}

fn shared_routed_descriptor() -> MoeWeightDescriptor {
    MoeWeightDescriptor {
        layer: 47,
        expert: Some(511),
        role: 2,
        raw_kind: 20,
        columns: 640,
        rows: 2560,
        bytes: 921_600,
    }
}

#[test]
fn original_plan_first_shared_main_only_precharge_and_actual_role_counter_ledger() {
    let ledger = SharedLedger::new();
    ledger.new_matches_old_planner();
    ledger.boundaries_are_exact();
    ledger.refusals();
    let mut pool = ledger.exact_descriptor_identity();
    ledger.malformed_quartets_refuse();
    let total = ledger.shared_total as u64;
    assert_eq!(pool.roles.iter().map(|c| c.source_read_bytes).sum::<u64>(), total);
    assert_eq!(pool.roles.iter().map(|c| c.upload_bytes).sum::<u64>(), total);
    assert_eq!(pool.roles.iter().map(|c| c.fills).sum::<u64>(), 192);
    ledger.drive_pool_traffic(&mut pool);
    ledger.request_ledger(&pool);
}
