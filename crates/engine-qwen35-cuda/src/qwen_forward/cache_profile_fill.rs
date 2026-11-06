//! Binding-authenticated constructor; metadata alone cannot produce weights.
use super::*;
#[cfg(test)]
use cache_profile::ProfileWitness;
use cache_profile::{HOST_CAP, PROFILE_SHA, PinnedPool, PrefixPlan, ProfileLimits, RankedProfile};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "cache_cpu_budget.rs"]
mod cpu_budget;

#[cfg(test)]
mod concurrent_gdn_budget_regression {
    use super::*;

    #[test]
    fn actual_micro64_failure_keeps_full_working_reserve() {
        let live_gdn = crate::qwen_forward::gdn::chunk_device::CHUNK_DEVICE_CHARGE;
        assert_eq!(live_gdn, 6_291_460);
        let window = profile_window_spill().unwrap();
        assert_eq!(window, 16_975_108);
        // Actual failed d82b owner and typed reserve from the retained result.
        let old_ready = 29_915_314_704usize;
        let budget = 30_064_771_072usize;
        let actual_native_moe = 9_306_112usize;
        let concurrent = live_gdn + actual_native_moe;
        assert!(10_683_648 < concurrent);
        assert!(window >= concurrent);
        assert!(old_ready + concurrent + WORKING_RESERVE > budget);
        // Reserving the complete genuine GDN owners before choosing a prefix
        // is sufficient for the observed failed peak, without relaxing guard.
        assert!(old_ready - live_gdn + concurrent + WORKING_RESERVE <= budget);
        assert_eq!(WORKING_RESERVE, 134_217_728);

        // Actual819a layer36 row0 refusal after intervening spill fills. The
        // once-at-chunk-start input reservation cannot cover later layer reuse.
        let retained = crate::qwen_forward::gdn::FOUR_BORROW_BYTES;
        assert_eq!(retained, 82_304);
        let live_with_inputs = live_gdn.checked_add(retained).unwrap();
        assert_eq!(live_with_inputs, 6_373_764);
        let failed_allocated = 29_924_190_656usize;
        assert!(room_fits(failed_allocated, budget, 0, live_gdn));
        assert!(!room_fits(failed_allocated, budget, 0, live_with_inputs));
        assert_eq!(failed_allocated + live_with_inputs + WORKING_RESERVE - budget, 11_076,);
        let guarded_boundary = budget - live_with_inputs - WORKING_RESERVE;
        assert!(room_fits(guarded_boundary, budget, 0, live_with_inputs));
        assert!(!room_fits(guarded_boundary + 1, budget, 0, live_with_inputs));
        // Existing whole-window preload reserve already covers the input set.
        assert!(window >= live_with_inputs + actual_native_moe);
    }
}

#[cfg(test)]
mod reusable_spill_floor_planning {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn original_plan_first_spill_floor_whole_prefix_and_all_budget_boundaries() {
        // Sanitized full-domain metadata only; no ModelBinding or device owner.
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
        let profile = RankedProfile::parse(&bytes, Sha256::digest(&bytes).into()).unwrap();
        let charges = [[1usize << 20; 3]; 48];
        let triplet = 3usize << 20;
        let floor = 1usize << 30;
        let window = profile_window_spill().unwrap();
        let original_spill = window + triplet;
        let reserve = WORKING_RESERVE;
        let allocated = 7usize << 20;
        let old_limits = ProfileLimits {
            main_cap: floor + original_spill + 4 * triplet,
            allocated,
            device_budget: allocated + floor + original_spill + reserve + 4 * triplet,
            physical_free: floor + original_spill + reserve + 4 * triplet,
            working_reserve: reserve,
            window_spill: window,
        };
        // Run the original plan FIRST; independent whole-triplet capacity oracle.
        let original = PrefixPlan::new(&profile, &charges, old_limits).unwrap();
        assert_eq!(original.prefix, (floor + 4 * triplet) / triplet);
        assert_eq!(original.charged_bytes, original.prefix * triplet);
        assert_eq!(original.spill_reserve, original_spill);
        assert_eq!(profile_window_spill_with_floor(0).unwrap(), window);
        let with_floor = ProfileLimits { window_spill: profile_window_spill_with_floor(floor).unwrap(), ..old_limits };
        let candidate = PrefixPlan::new(&profile, &charges, with_floor).unwrap();
        assert_eq!(candidate.prefix, 4);
        assert_eq!(candidate.charged_bytes, 4 * triplet);
        assert_eq!(candidate.spill_reserve, original_spill + floor);
        assert!(candidate.contains(0, Some(3), 2));
        assert!(!candidate.contains(0, Some(4), 0));
        assert_eq!(candidate.metadata_bytes(), original.metadata_bytes());
        let complete = floor + original_spill + triplet;
        // Isolate each bound; exact one-triplet admission, one byte less refuses.
        for boundary in 0..3 {
            let mut limits = ProfileLimits {
                main_cap: usize::MAX,
                device_budget: usize::MAX,
                physical_free: usize::MAX,
                ..with_floor
            };
            match boundary {
                0 => limits.main_cap = complete,
                1 => limits.device_budget = allocated + complete + reserve,
                _ => limits.physical_free = complete + reserve,
            }
            let admitted = PrefixPlan::new(&profile, &charges, limits).unwrap();
            assert_eq!(admitted.prefix, 1);
            match boundary {
                0 => limits.main_cap -= 1,
                1 => limits.device_budget -= 1,
                _ => limits.physical_free -= 1,
            }
            assert!(matches!(PrefixPlan::new(&profile, &charges, limits), Err(Error::InputAllocation)));
            assert_eq!(admitted.prefix, 1);
            assert_eq!(admitted.charged_bytes, triplet);
        }
        assert!(matches!(profile_window_spill_with_floor(usize::MAX), Err(Error::Overflow)));
        assert_eq!(profile.ordered_pairs().len(), 24_576);
        assert_eq!(MAIN_LIMIT, 24usize << 30);
        assert_eq!(WORKING_RESERVE, 128usize << 20);
    }
}

#[path = "cache_profile_fill/impl_moeweightcache.rs"]
mod impl_moeweightcache;
#[path = "cache_profile_fill/profile_window_spill_fn.rs"]
mod profile_window_spill_fn;
#[allow(unused_imports)]
use profile_window_spill_fn::profile_window_spill;
#[allow(unused_imports)]
use profile_window_spill_fn::profile_window_spill_with_floor;
#[path = "cache_profile_fill/impl_moeweightcache_2.rs"]
mod impl_moeweightcache_2;
#[path = "cache_profile_fill/impl_moeweightcache_3.rs"]
mod impl_moeweightcache_3;
#[path = "cache_profile_fill/impl_moeweightcache_4.rs"]
mod impl_moeweightcache_4;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "cache_profile_fill/profile_build_fns.rs"]
mod profile_build_fns;
