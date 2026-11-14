//! Binding-authenticated constructor; metadata alone cannot produce weights.
use super::{
    AdaptiveWitness, BindingIdentity, BoundExpert, Cell, Context, DeviceBuffer, DeviceRef, EncodedWeight, Entry, Error,
    FixedMtpWeights, HashMap, LearnedMainWitness, LruIndex, MAIN_LIMIT, MmqChunkRequest, MmqFormat, MmqWeights,
    MmqWorkspace, ModelBinding, MoeExpertSelection, MoeExpertWeights, MoeMatrixRole, MoeWeightCache,
    MoeWeightDescriptor, MtpExpertPicks, MtpHeadSources, MtpInputWorkspace, MtpKind, MtpKvClaim, MtpKvResident,
    MtpRole, MtpStepSite, PREFILL_STREAM_OVERRIDE, PendingMtpKv, PreparedUpdates, PromptWeightOwners, Rc, RefCell,
    Result, RetainedOriginalMtpWeights, RoutedFiniteStage, RoutedGroupWorkspace, RoutedStageFiniteGuard, SharedKeys,
    SharedPermanentWitness, SharedTailRow, SharedWeightsRequest, SourceMatrix, TripletLoanRequest, WORKING_RESERVE,
    WeightCacheCounters, binding_error, cache_profile, cache_strata_adaptive, driver_error,
};
#[cfg(test)]
use super::room_fits;
#[cfg(test)]
use cache_profile::ProfileWitness;
use cache_profile::{HOST_CAP, PROFILE_SHA, PinnedPool, PrefixPlan, ProfileLimits, RankedProfile};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod cpu_budget;

#[cfg(test)]
mod concurrent_gdn_budget_regression {
    use super::*;

    const BUDGET: usize = 30_064_771_072;
    const ACTUAL_NATIVE_MOE: usize = 9_306_112;

    fn assert_d82b_peak_is_reserved(live_gdn: usize, window: usize) {
        // Actual failed d82b owner and typed reserve from the retained result.
        let old_ready = 29_915_314_704usize;
        let concurrent = live_gdn + ACTUAL_NATIVE_MOE;
        assert!(10_683_648 < concurrent);
        assert!(window >= concurrent);
        assert!(old_ready + concurrent + WORKING_RESERVE > BUDGET);
        // Reserving the complete genuine GDN owners before choosing a prefix
        // is sufficient for the observed failed peak, without relaxing guard.
        assert!(old_ready - live_gdn + concurrent + WORKING_RESERVE <= BUDGET);
        assert_eq!(WORKING_RESERVE, 134_217_728);
    }

    fn assert_layer36_refusal_boundary(live_gdn: usize, window: usize) {
        // Actual819a layer36 row0 refusal after intervening spill fills. The
        // once-at-chunk-start input reservation cannot cover later layer reuse.
        let retained = crate::qwen_forward::gdn::FOUR_BORROW_BYTES;
        assert_eq!(retained, 82_304);
        let live_with_inputs = live_gdn.checked_add(retained).unwrap();
        assert_eq!(live_with_inputs, 6_373_764);
        let failed_allocated = 29_924_190_656usize;
        assert!(room_fits(failed_allocated, BUDGET, 0, live_gdn));
        assert!(!room_fits(failed_allocated, BUDGET, 0, live_with_inputs));
        assert_eq!(failed_allocated + live_with_inputs + WORKING_RESERVE - BUDGET, 11_076,);
        let guarded_boundary = BUDGET - live_with_inputs - WORKING_RESERVE;
        assert!(room_fits(guarded_boundary, BUDGET, 0, live_with_inputs));
        assert!(!room_fits(guarded_boundary + 1, BUDGET, 0, live_with_inputs));
        // Existing whole-window preload reserve already covers the input set.
        assert!(window >= live_with_inputs + ACTUAL_NATIVE_MOE);
    }

    #[test]
    fn actual_micro64_failure_keeps_full_working_reserve() {
        let live_gdn = crate::qwen_forward::gdn::chunk_device::CHUNK_DEVICE_CHARGE;
        assert_eq!(live_gdn, 6_291_460);
        let window = profile_window_spill().unwrap();
        assert_eq!(window, 16_975_108);
        assert_d82b_peak_is_reserved(live_gdn, window);
        assert_layer36_refusal_boundary(live_gdn, window);
    }
}

#[cfg(test)]
mod reusable_spill_floor_planning {
    use super::*;
    use sha2::{Digest, Sha256};

    const TRIPLET: usize = 3usize << 20;
    const FLOOR: usize = 1usize << 30;
    const ALLOCATED: usize = 7usize << 20;

    /// Sanitized full-domain metadata only; no ModelBinding or device owner.
    fn sanitized_profile_bytes() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"STRP");
        for field in [1u32, 48, 512, 24_576, 24_576] {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
        for layer in 0u16..48 {
            for expert in 0u16..512 {
                bytes.extend_from_slice(&layer.to_le_bytes());
                bytes.extend_from_slice(&expert.to_le_bytes());
            }
        }
        bytes
    }

    fn old_limits(window: usize) -> ProfileLimits {
        let original_spill = window + TRIPLET;
        let reserve = WORKING_RESERVE;
        ProfileLimits {
            main_cap: FLOOR + original_spill + 4 * TRIPLET,
            allocated: ALLOCATED,
            device_budget: ALLOCATED + FLOOR + original_spill + reserve + 4 * TRIPLET,
            physical_free: FLOOR + original_spill + reserve + 4 * TRIPLET,
            working_reserve: reserve,
            window_spill: window,
        }
    }

    /// The original plan FIRST; independent whole-triplet capacity oracle.
    fn original_plan(profile: &RankedProfile, charges: &[[usize; 3]; 48], window: usize) -> PrefixPlan {
        let original = PrefixPlan::new(profile, charges, old_limits(window)).unwrap();
        assert_eq!(original.prefix, (FLOOR + 4 * TRIPLET) / TRIPLET);
        assert_eq!(original.charged_bytes, original.prefix * TRIPLET);
        assert_eq!(original.spill_reserve, window + TRIPLET);
        assert_eq!(profile_window_spill_with_floor(0).unwrap(), window);
        original
    }

    fn assert_floor_plan(profile: &RankedProfile, charges: &[[usize; 3]; 48], window: usize) {
        let original = original_plan(profile, charges, window);
        let with_floor = floor_limits(window);
        let candidate = PrefixPlan::new(profile, charges, with_floor).unwrap();
        assert_eq!(candidate.prefix, 4);
        assert_eq!(candidate.charged_bytes, 4 * TRIPLET);
        assert_eq!(candidate.spill_reserve, window + TRIPLET + FLOOR);
        assert!(candidate.contains(0, Some(3), 2));
        assert!(!candidate.contains(0, Some(4), 0));
        assert_eq!(candidate.metadata_bytes(), original.metadata_bytes());
    }

    fn floor_limits(window: usize) -> ProfileLimits {
        ProfileLimits { window_spill: profile_window_spill_with_floor(FLOOR).unwrap(), ..old_limits(window) }
    }

    /// Isolate one bound; exact one-triplet admission, one byte less refuses.
    fn assert_bound_admits_one_triplet(
        profile: &RankedProfile,
        charges: &[[usize; 3]; 48],
        window: usize,
        boundary: u8,
    ) {
        let complete = FLOOR + window + TRIPLET + TRIPLET;
        let reserve = WORKING_RESERVE;
        let mut limits = ProfileLimits {
            main_cap: usize::MAX,
            device_budget: usize::MAX,
            physical_free: usize::MAX,
            ..floor_limits(window)
        };
        match boundary {
            0 => limits.main_cap = complete,
            1 => limits.device_budget = ALLOCATED + complete + reserve,
            _ => limits.physical_free = complete + reserve,
        }
        let admitted = PrefixPlan::new(profile, charges, limits).unwrap();
        assert_eq!(admitted.prefix, 1);
        match boundary {
            0 => limits.main_cap -= 1,
            1 => limits.device_budget -= 1,
            _ => limits.physical_free -= 1,
        }
        assert!(matches!(PrefixPlan::new(profile, charges, limits), Err(Error::InputAllocation)));
        assert_eq!(admitted.prefix, 1);
        assert_eq!(admitted.charged_bytes, TRIPLET);
    }

    #[test]
    fn original_plan_first_spill_floor_whole_prefix_and_all_budget_boundaries() {
        let bytes = sanitized_profile_bytes();
        let profile = RankedProfile::parse(&bytes, Sha256::digest(&bytes).into()).unwrap();
        let charges = [[1usize << 20; 3]; 48];
        let window = profile_window_spill().unwrap();
        assert_floor_plan(&profile, &charges, window);
        for boundary in 0..3 {
            assert_bound_admits_one_triplet(&profile, &charges, window, boundary);
        }
        assert!(matches!(profile_window_spill_with_floor(usize::MAX), Err(Error::Overflow)));
        assert_eq!(profile.ordered_pairs().len(), 24_576);
        assert_eq!(MAIN_LIMIT, 24usize << 30);
        assert_eq!(WORKING_RESERVE, 128usize << 20);
    }
}

mod moe_weight_cache;
mod profile_window_spill;
#[allow(unused_imports)]
use profile_window_spill::profile_window_spill;
#[allow(unused_imports)]
use profile_window_spill::profile_window_spill_with_floor;
mod learned_main_lru_profile;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod profile_build;
mod shared_quartet_preload;
mod strata_adaptive_shared_pool;
