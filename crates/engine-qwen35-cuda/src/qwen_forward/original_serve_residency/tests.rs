//! Pins the expert tier rules: reserves and decode headroom, the selection-based swap ranking, the window split
//! (residents, PCIe share, tail skip, invalid ids), the lag controller, the PCIe mode and the off-by-default config.

use super::{
    AdaptTuning, EXPERTS, ExpertTierConfig, GroupSplit, LAYERS, PcieLag, PcieMode, PcieSplitPolicy, ResidencyState,
    RoutedGroup, VANILLA_FREE_FLOOR_MIB, VERIFIER_ASSEMBLY_MIB, adapt_decay, choose_swaps, split_group_pcie,
    split_group_tail,
};
#[cfg(test)]
use super::{choose_swaps_reference, split_group};
use crate::model_binding::weight_binding::RoutedShape;

/// The Flash-Next shape the pinned values below are of.
fn flash() -> RoutedShape {
    RoutedShape::of(leleka_cuda_driver::FLASH_NEXT.geometry.dims())
}

#[test]
fn adapt_decay_outside_zero_to_one_falls_back_to_the_default_with_a_line() {
    // unset: the default, no line
    assert_eq!(adapt_decay(None), (0.7, None));
    // inside 0..=1 (both ends included): taken as given
    for (text, want) in [("0", 0.0), ("0.25", 0.25), (" 0.9 ", 0.9), ("1", 1.0), ("1.0", 1.0)] {
        assert_eq!(adapt_decay(Some(text)), (want, None), "{text}");
    }
    // above 1 (counts grow without end), below 0 (counts flip sign), not finite, not a number: default plus a line
    // naming the knob
    for text in ["1.0001", "2", "1e30", "-0.1", "-1", "inf", "-inf", "NaN", "", "fast"] {
        let (value, line) = adapt_decay(Some(text));
        assert_eq!(value, 0.7, "{text}");
        assert!(line.is_some_and(|l| l.contains("LELEKA_ADAPT_DECAY")), "{text}");
    }
    // the decayed usage of a value in range stays finite however many adaptations ran; one above 1 would not
    let mut kept = 8.0_f32;
    let mut grown = 8.0_f32;
    for _ in 0..1000 {
        kept *= adapt_decay(Some("0.9")).0;
        grown *= 1.5;
    }
    assert!(kept.is_finite() && kept < 8.0);
    assert!(grown.is_infinite());
}

#[test]
fn the_default_reserves_keep_more_free_vram_at_decode_than_vanilla_runs_with() {
    let config = ExpertTierConfig::off();
    // 700 + 300 less the 514 MiB verifier assembly
    assert_eq!(config.decode_headroom_mib(), 486);
    assert!(config.decode_headroom_mib() >= VANILLA_FREE_FLOOR_MIB as isize);
    // the opt-in 130 MiB is the vanilla floor to the MiB (700 + 130 - 514 = 316)
    let tight = ExpertTierConfig { decode_reserve_mib: 130, ..ExpertTierConfig::off() };
    assert_eq!(tight.decode_headroom_mib(), 316);
    assert!(tight.decode_headroom_mib() >= VANILLA_FREE_FLOOR_MIB as isize);
}

#[test]
fn a_reserve_below_the_verifier_assembly_reports_a_negative_headroom() {
    let config = ExpertTierConfig { reserve_mib: 100, decode_reserve_mib: 100, ..ExpertTierConfig::off() };
    assert_eq!(config.decode_headroom_mib(), 200 - VERIFIER_ASSEMBLY_MIB as isize);
    assert!(config.decode_headroom_mib() < 0);
}

#[test]
fn the_selection_based_ranking_picks_the_reference_swaps_in_the_same_order() {
    // xorshift: deterministic usage with many ties (small integer counts) and a random resident set per layer
    let mut x = 0x9e3779b97f4a7c15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for case in 0..40 {
        let skew = 1 + case % 7;
        let usage: Vec<f32> = (0..LAYERS * EXPERTS)
            .map(|_| ((next() % 11) as f32 / skew as f32).floor() + if next() % 5 == 0 { 0.5 } else { 0.0 })
            .collect();
        let resident_bits: Vec<bool> = (0..LAYERS * EXPERTS).map(|_| next() % (2 + (case % 4) as u64) != 0).collect();
        let resident = |l: usize, e: usize| resident_bits[l * EXPERTS + e];
        for max_swaps in [1usize, 5, 96, 4096] {
            let fast = choose_swaps(flash(), &usage, resident, max_swaps, AdaptTuning::default());
            let slow = choose_swaps_reference(flash(), &usage, resident, max_swaps, AdaptTuning::default());
            assert_eq!(fast.len(), slow.len(), "case {case} max {max_swaps}");
            for (a, b) in fast.iter().zip(&slow) {
                assert_eq!(
                    (a.layer, a.incoming, a.outgoing, a.gain.to_bits()),
                    (b.layer, b.incoming, b.outgoing, b.gain.to_bits()),
                    "case {case} max {max_swaps}"
                );
            }
        }
    }
}

#[test]
#[ignore = "timing probe: cargo test --release -p leleka-engine-qwen35-cuda --lib choose_swaps_timing \
            -- --ignored --nocapture"]
fn choose_swaps_timing() {
    let mut x = 0x2545f4914f6cdd1du64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let usage: Vec<f32> =
        (0..LAYERS * EXPERTS).map(|_| if next() % 6 == 0 { (next() % 9) as f32 } else { 0.0 }).collect();
    let resident_bits: Vec<bool> = (0..LAYERS * EXPERTS).map(|_| next() % 100 < 46).collect();
    let resident = |l: usize, e: usize| resident_bits[l * EXPERTS + e];
    let time = |f: &dyn Fn() -> usize| {
        let t = std::time::Instant::now();
        let mut n = 0;
        for _ in 0..200 {
            n += f();
        }
        (t.elapsed().as_secs_f64() * 1e6 / 200.0, n)
    };
    let (fast, a) = time(&|| choose_swaps(flash(), &usage, resident, 96, AdaptTuning::default()).len());
    let (slow, b) = time(&|| choose_swaps_reference(flash(), &usage, resident, 96, AdaptTuning::default()).len());
    eprintln!("choose_swaps: new {fast:.0} us, reference {slow:.0} us per call ({a} {b})");
}

fn row(ids: [i32; 10]) -> Vec<i32> {
    ids.to_vec()
}
/// The PCIe split policy of a test group.
fn policy(pcie_num: u32, staging: usize, tail_rank: u32) -> PcieSplitPolicy {
    PcieSplitPolicy { pcie_num, staging, tail_rank }
}

#[test]
fn residents_are_vram_groups_in_routing_order_and_the_rest_is_the_cpus_without_pcie() {
    let mut ids = row([5, 1, 9, 2, 3, 4, 6, 7, 8, 0]);
    ids.extend(row([9, 5, 11, 12, 13, 14, 15, 16, 17, 18]));
    let resident = |e: u32| match e {
        9 => Some(40),
        5 => Some(7),
        17 => Some(3),
        _ => None,
    };
    let s = split_group(RoutedGroup::new(&ids, flash(), 80), resident, 0, 16).unwrap();
    // first use order: 5 (entries 0, 11), 9 (2, 10), 17 (18)
    assert_eq!(s.plan.vram(), &[(7, vec![0, 11]), (40, vec![2, 10]), (3, vec![18])]);
    assert!(s.plan.pcie().is_empty() && s.pcie_experts.is_empty());
    for (i, &kind) in s.kinds.iter().enumerate() {
        let want = if [0, 11, 2, 10, 18].contains(&i) { 0 } else { -1 };
        assert_eq!(kind, want, "entry {i}");
    }
    assert_eq!(s.plan.entries(), 5);
}

#[test]
fn the_pcie_share_is_the_last_misses_in_routing_order_capped_by_staging() {
    // 10 distinct misses, pcie_frac 0.55 -> pcie_num 141, m = 10 * 141 >> 8 = 5
    let ids = row([10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
    let none = |_: u32| None;
    let s = split_group(RoutedGroup::new(&ids, flash(), 40), none, 141, 16).unwrap();
    assert_eq!(s.pcie_experts, vec![15, 16, 17, 18, 19]);
    assert_eq!(s.plan.pcie(), &[vec![5], vec![6], vec![7], vec![8], vec![9]]);
    assert_eq!(s.kinds, vec![-1, -1, -1, -1, -1, 1, 1, 1, 1, 1]);
    // staging holds 3: the first three of the selected tail
    let s = split_group(RoutedGroup::new(&ids, flash(), 40), none, 141, 3).unwrap();
    assert_eq!(s.pcie_experts, vec![15, 16, 17]);
    assert_eq!(s.kinds.iter().filter(|&&k| k == 1).count(), 3);
    // pcie_num 256: every miss; 0: none
    assert_eq!(split_group(RoutedGroup::new(&ids, flash(), 40), none, 256, 16).unwrap().pcie_experts.len(), 10);
    assert!(split_group(RoutedGroup::new(&ids, flash(), 40), none, 0, 16).unwrap().plan.is_empty());
}

#[test]
fn a_restricted_pcie_share_takes_only_eligible_misses_and_never_more_than_the_unrestricted_one() {
    // 10 misses, share 141/256 -> m = 5 of all misses; only 11, 14, 16, 17 may be staged
    let ids = row([10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
    let group = RoutedGroup::new(&ids, flash(), 40);
    let none = |_: u32| None;
    let ok = |e: u32| matches!(e, 11 | 14 | 16 | 17);
    let s = split_group_pcie(group, none, policy(141, 16, 0), ok).unwrap();
    assert_eq!(s.pcie_experts, vec![11, 14, 16, 17], "capped by the eligible misses, routing order");
    assert_eq!(s.kinds, vec![-1, 1, -1, -1, 1, -1, 1, 1, -1, -1]);
    // a smaller share takes the last eligible misses
    let s = split_group_pcie(group, none, policy(64, 16, 0), ok).unwrap(); // m = 10 * 64 >> 8 = 2
    assert_eq!(s.pcie_experts, vec![16, 17]);
    // nothing eligible, nothing staged; and the unrestricted split is the old one
    assert!(split_group_pcie(group, none, policy(256, 16, 0), |_| false).unwrap().plan.pcie().is_empty());
    let all = split_group_pcie(group, none, policy(141, 16, 0), |_| true).unwrap();
    let old = split_group(group, none, 141, 16).unwrap();
    assert_eq!((all.pcie_experts, all.kinds), (old.pcie_experts, old.kinds));
    // residents and skipped experts are not eligible misses
    let resident = |e: u32| (e == 11).then_some(2usize);
    let s = split_group_pcie(group, resident, policy(256, 16, 0), ok).unwrap();
    assert_eq!(s.pcie_experts, vec![14, 16, 17]);
}

#[test]
fn a_resident_expert_never_counts_as_a_miss_for_the_pcie_rank() {
    // 1 and 3 resident; the misses are 2, 4, 20..=25
    let padded = row([1, 2, 3, 4, 20, 21, 22, 23, 24, 25]);
    let resident = |e: u32| (e == 1 || e == 3).then_some(e as usize);
    let s = split_group(RoutedGroup::new(&padded, flash(), 40), resident, 128, 16).unwrap();
    // 8 misses (2, 4, 20..=25), m = 8 * 128 >> 8 = 4: the last four misses in routing order
    assert_eq!(s.pcie_experts, vec![22, 23, 24, 25]);
    assert_eq!(s.plan.vram().len(), 2);
}

#[test]
fn the_tail_skip_drops_missed_experts_every_token_routes_at_or_below_the_rank() {
    // row 0 ranks: 12 at 6, 30 at 7, 31 at 8, 40 (resident) at 9; row 1 ranks: 15 at 7, 12 at 8, 30 at 9
    let mut ids = row([1, 2, 3, 4, 5, 6, 12, 30, 31, 40]);
    ids.extend(row([7, 8, 9, 10, 11, 13, 14, 15, 12, 30]));
    let resident = |e: u32| (e == 40).then_some(3usize);
    let off = split_group_tail(RoutedGroup::new(&ids, flash(), 20), resident, policy(0, 16, 0)).unwrap();
    assert_eq!(off.skipped_experts, 0);
    assert!(off.kinds.iter().all(|&k| k != -2));
    let on = split_group_tail(RoutedGroup::new(&ids, flash(), 20), resident, policy(0, 16, 7)).unwrap();
    assert_tail_skip_at_rank_seven_keeps_the_rest(&on, &off);
    // rank 8: only expert 31 (rank 8 in its only row); rank 9: nothing (the rank-9 entries are resident 40 and 30,
    // best rank 7)
    assert_eq!(
        split_group_tail(RoutedGroup::new(&ids, flash(), 20), resident, policy(0, 16, 8)).unwrap().skipped_experts,
        1
    );
    assert_eq!(
        split_group_tail(RoutedGroup::new(&ids, flash(), 20), resident, policy(0, 16, 9)).unwrap().skipped_experts,
        0
    );
}

fn assert_tail_skip_at_rank_seven_keeps_the_rest(on: &GroupSplit, off: &GroupSplit) {
    // 30: best rank min(7, 9) = 7 -> skipped (entries 7 and 19); 31: rank 8 -> skipped (entry 8); 15: rank 7 ->
    // skipped (entry 17);
    // 12: best rank min(6, 8) = 6 < 7 -> kept in both rows (entries 6 and 18)
    assert_eq!(on.skipped_experts, 3);
    assert_eq!(
        on.kinds.iter().enumerate().filter(|&(_, &k)| k == -2).map(|(i, _)| i).collect::<Vec<_>>(),
        vec![7, 8, 17, 19]
    );
    assert_eq!((on.kinds[6], on.kinds[18]), (-1, -1));
    assert_eq!(on.kinds[9], 0, "a resident expert is never skipped");
    // everything else is exactly what the skip-off split produced
    for i in 0..20 {
        if on.kinds[i] != -2 {
            assert_eq!(on.kinds[i], off.kinds[i], "entry {i}");
        }
    }
    assert_eq!(on.plan.vram(), off.plan.vram());
}

#[test]
fn the_tail_skip_shrinks_the_miss_count_before_the_pcie_share_is_taken() {
    // ten misses, rank 7..9 are three experts: 7 misses remain, pcie_num 141 -> m = 7 * 141 >> 8 = 3 (instead of 5 of
    // ten)
    let ids = row([10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
    let none = |_: u32| None;
    let s = split_group_tail(RoutedGroup::new(&ids, flash(), 40), none, policy(141, 16, 7)).unwrap();
    assert_eq!(s.skipped_experts, 3);
    assert_eq!(s.kinds, vec![-1, -1, -1, -1, 1, 1, 1, -2, -2, -2]);
    assert_eq!(s.pcie_experts, vec![14, 15, 16]);
    // a rank past the last slot skips nothing
    let off = split_group_tail(RoutedGroup::new(&ids, flash(), 40), none, policy(141, 16, 10)).unwrap();
    assert_eq!(off.skipped_experts, 0);
}

#[test]
fn the_tail_skip_leaves_invalid_ids_to_the_cpu_check() {
    let ids = row([600, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let s = split_group_tail(RoutedGroup::new(&ids, flash(), 40), |_| None, policy(0, 16, 1)).unwrap();
    assert_eq!(s.kinds[0], -1, "an out-of-range id is never a skip: the CPU path reports it");
}

#[test]
fn out_of_range_ids_stay_with_the_cpu_and_oversized_groups_are_refused() {
    let ids = row([600, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let s = split_group(RoutedGroup::new(&ids, flash(), 40), |_| Some(1), 256, 16).unwrap();
    assert_eq!(s.kinds[0], -1);
    assert!(split_group(RoutedGroup::new(&ids, flash(), 5), |_| None, 0, 16).is_err());
    assert!(split_group(RoutedGroup::new(&vec![0; 130], flash(), 200), |_| None, 0, 16).is_err());
    assert!(split_group(RoutedGroup::new(&ids[..9], flash(), 40), |_| None, 0, 16).is_err());
}

#[test]
fn swaps_take_the_most_routed_misses_over_the_least_routed_residents() {
    let mut usage = vec![0.0f32; LAYERS * EXPERTS];
    // layer 2: residents 0 (5.0), 1 (0.5), 2 (3.0); candidates 10 (9.0), 11 (2.5), 12 (1.9: below 2)
    for (e, u) in [(0, 5.0), (1, 0.5), (2, 3.0), (10, 9.0), (11, 2.5), (12, 1.9)] {
        usage[2 * EXPERTS + e] = u;
    }
    // layer 7: resident 4 (0.0), candidate 30 (2.0: the least count a candidate may have)
    usage[7 * EXPERTS + 30] = 2.0;
    let resident = |l: usize, e: usize| (l == 2 && e < 3) || (l == 7 && e == 4);
    let swaps = choose_swaps(flash(), &usage, resident, 96, AdaptTuning::default());
    // layer 2 pairs: (10, 1) gain 8.5; (11, 2): 2.5 < 3.0 + 1.5 stops; layer 7: (30, 4) gain 2.0
    assert_eq!(swaps.len(), 2);
    assert_eq!((swaps[0].layer, swaps[0].incoming, swaps[0].outgoing), (2, 10, 1));
    assert_eq!((swaps[1].layer, swaps[1].incoming, swaps[1].outgoing), (7, 30, 4));
    assert_eq!(choose_swaps(flash(), &usage, resident, 1, AdaptTuning::default()).len(), 1);
    // no resident in a layer: no swap there (a native pack's cache only changes through its profile)
    assert!(choose_swaps(flash(), &usage, |_, _| false, 96, AdaptTuning::default()).is_empty());
}

#[test]
fn the_lag_controller_lowers_the_share_when_the_copies_land_last_and_probes_up_when_they_land_first() {
    let mut c = PcieLag { num: 141, lag_us: 0.0, groups: 0, ema_us: None, rounds_since_up: 0 };
    // the PCIe leg finishes 200 us after the CPU leg on average: the share drops by 10
    c.lag_us = 200.0 * 48.0;
    c.groups = 48;
    c.round();
    assert_eq!(c.pcie_num(), 131);
    // too few measured groups: nothing moves
    c.lag_us = 9999.0;
    c.groups = 3;
    c.round();
    assert_eq!(c.pcie_num(), 131);
    // copies always first: after three quiet rounds the share rises by 3
    let mut c = PcieLag { num: 100, lag_us: 0.0, groups: 0, ema_us: None, rounds_since_up: 0 };
    for _ in 0..3 {
        c.groups = 20;
        c.round();
    }
    assert_eq!(c.pcie_num(), 103);
    // the share stays inside its bounds
    let mut c = PcieLag { num: PcieLag::MIN, lag_us: 0.0, groups: 0, ema_us: None, rounds_since_up: 0 };
    c.lag_us = 1e6;
    c.groups = 10;
    c.round();
    assert_eq!(c.pcie_num(), PcieLag::MIN);
}

#[test]
fn the_pcie_mode_auto_is_dma_and_the_kernel_needs_device_aliases() {
    // auto: DMA staging (this port's default; generate.cpp's is the copy kernel), the kernel only on request
    assert_eq!(PcieMode::Auto.graph_mode(false, true), Some(0));
    assert_eq!(PcieMode::Auto.graph_mode(true, true), Some(0));
    assert_eq!(PcieMode::Auto.graph_mode(false, false), Some(0));
    assert_eq!(PcieMode::Kernel.graph_mode(false, true), Some(2));
    assert_eq!(PcieMode::Kernel.graph_mode(true, true), None);
    assert_eq!(PcieMode::Dma.graph_mode(false, true), Some(0));
    assert_eq!(ExpertTierConfig::off().pcie_mode, PcieMode::Auto);
}

#[test]
fn the_configuration_is_off_by_default_and_refuses_what_it_cannot_honour() {
    let off = ExpertTierConfig::off();
    assert!(!off.enabled() && off.validate().is_ok() && off.pcie_num() == 115);
    // the prompt-routing seed is an opt-in experiment
    assert_eq!((off.seed_swaps, off.seed_keep, off.seed_usage, off.seed_decay), (0, 0.0, 0.0, 1.0));
    assert!(ExpertTierConfig { seed_keep: -1.0, ..off.clone() }.validate().is_err());
    let with_profile = ExpertTierConfig { profile: Some("p.bin".into()), ..off.clone() };
    assert!(with_profile.enabled());
    assert_eq!(with_profile.effective_slots(), -1);
    assert_eq!(ExpertTierConfig { slots: 2048, ..off.clone() }.effective_slots(), 2048);
    assert_eq!(ExpertTierConfig { pcie_frac: 0.55, ..off.clone() }.pcie_num(), 141);
    // the default share needs a pinned source; an operator's share applies to a pageable bank too
    assert_eq!(off.pcie_num_for(false), 115);
    assert_eq!(off.pcie_num_for(true), 0);
    assert_eq!(ExpertTierConfig { pcie_frac: 0.3, pcie_frac_set: true, ..off.clone() }.pcie_num_for(true), 77);
    assert_eq!(ExpertTierConfig { pcie_frac: 1.0, ..off.clone() }.pcie_num(), 256);
    assert!(ExpertTierConfig { slots: -2, ..off.clone() }.validate().is_err());
    assert!(ExpertTierConfig { pcie_frac: 1.5, ..off.clone() }.validate().is_err());
    assert!(ExpertTierConfig { pcie_frac: f64::NAN, ..off.clone() }.validate().is_err());
    assert!(!ExpertTierConfig { adapt_every: 0, ..off.clone() }.adaptive());
    let memory = crate::settings::Settings::from_environment().memory;
    let adaptive_off = ExpertTierConfig { adapt_swaps: 0, ..off.clone() };
    assert!(ResidencyState::new(&adaptive_off, &memory, flash()).usage.is_empty());
    assert_eq!(ResidencyState::new(&off, &memory, flash()).usage.len(), LAYERS * EXPERTS);
    let qwen4 = RoutedShape::of(leleka_cuda_driver::QWEN4_35B.geometry.dims());
    assert_eq!(ResidencyState::new(&off, &memory, qwen4).usage.len(), 40 * 256);
}
