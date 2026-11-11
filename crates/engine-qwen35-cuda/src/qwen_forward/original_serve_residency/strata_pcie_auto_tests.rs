//! `StrataPcieAuto`: the policy's numbers against Strata's `PcieAuto` (generate.cpp:2196), no device.

use super::strata_pcie_auto::*;

/// An expert blob of 2.05 MB: with the 47.5 GB/s link, 43 us per expert is Strata's 0.35 on the RTX 5090 server
/// (parity-audit-5090.md row 5), 53 us its 0.40.
const BLOB: f64 = 2.05e6;
const INPUTS: PcieAutoInputs = PcieAutoInputs { link_gbps: DEFAULT_LINK_GBPS, blob_bytes: BLOB };
const START_055: u32 = 141;

fn controller() -> StrataPcieAuto {
    StrataPcieAuto::new(INPUTS, START_055)
}

/// `rounds` rounds of one group each, `experts_per_round` experts at `micros_per_expert`; the last change, if any.
fn run_rounds(
    auto: &mut StrataPcieAuto,
    rounds: u32,
    (experts_per_round, micros_per_expert): (u64, f64),
) -> Option<ShareChange> {
    let mut last = None;
    for _ in 0..rounds {
        auto.note_group(PoolWork { micros: micros_per_expert * experts_per_round as f64, experts: experts_per_round });
        last = auto.end_round().or(last);
    }
    last
}

#[test]
fn the_balance_share_is_link_over_link_plus_pool_on_the_005_grid() {
    let pool_43us = BLOB / 43e-6 / 1e9;
    let pool_53us = BLOB / 53e-6 / 1e9;
    assert_eq!(balanced_share(47.5, pool_43us), 0.35);
    assert_eq!(balanced_share(47.5, pool_53us), 0.40);
    // a link as fast as the pool takes 1 / 2.85 of the misses
    assert_eq!(balanced_share(40.0, 40.0), 0.35);
}

#[test]
fn the_share_stays_inside_the_bounds() {
    assert_eq!(balanced_share(47.5, 1000.0), MIN_SHARE);
    assert_eq!(balanced_share(47.5, 1.0), MAX_SHARE);
}

#[test]
fn nothing_moves_before_the_first_window_of_48_rounds() {
    let mut auto = controller();
    assert_eq!(run_rounds(&mut auto, FIRST_WINDOW_ROUNDS - 1, (40, 43.0)), None);
    assert_eq!(auto.pcie_num(), START_055);
    let change = run_rounds(&mut auto, 1, (40, 43.0)).expect("48th round");
    assert_eq!((change.pcie_num, change.fraction), (90, 0.35));
    assert!((change.micros_per_expert - 43.0).abs() < 1e-9);
    assert!((change.pool_gbps - BLOB / 43e-6 / 1e9).abs() < 1e-6);
    assert_eq!(auto.pcie_num(), 90);
}

#[test]
fn the_share_follows_a_slower_pool_down_in_steps_like_the_vanilla_replay() {
    // Strata's replay went 0.55 -> 0.40 -> 0.35: 48 rounds, then 96 more, then 96 more
    let mut auto = controller();
    let first = run_rounds(&mut auto, FIRST_WINDOW_ROUNDS, (40, 53.0)).expect("first update");
    assert_eq!((first.pcie_num, first.fraction), (102, 0.40));
    assert_eq!(run_rounds(&mut auto, LATER_WINDOW_ROUNDS - 1, (40, 43.0)), None);
    let second = run_rounds(&mut auto, 1, (40, 43.0)).expect("second update");
    assert_eq!((second.pcie_num, second.fraction), (90, 0.35));
    assert!(auto.live(), "two updates made, the third is still to come");
}

#[test]
fn a_reading_within_the_dead_band_changes_nothing_but_uses_the_update() {
    let mut auto = StrataPcieAuto::new(INPUTS, 90);
    assert_eq!(run_rounds(&mut auto, FIRST_WINDOW_ROUNDS, (40, 43.0)), None);
    assert_eq!(auto.pcie_num(), 90);
    // the next window is the 96-round one
    assert_eq!(run_rounds(&mut auto, LATER_WINDOW_ROUNDS - 1, (40, 53.0)), None);
    assert!(run_rounds(&mut auto, 1, (40, 53.0)).is_some());
}

#[test]
fn the_third_update_is_the_last_and_still_applies() {
    let mut auto = controller();
    run_rounds(&mut auto, FIRST_WINDOW_ROUNDS, (40, 53.0));
    run_rounds(&mut auto, LATER_WINDOW_ROUNDS, (40, 43.0));
    assert!(auto.live());
    let third = run_rounds(&mut auto, LATER_WINDOW_ROUNDS, (40, 120.0)).expect("third update");
    assert!(third.fraction > 0.40, "a slow pool takes fewer misses, so the PCIe share rises: {third:?}");
    assert!(!auto.live());
    let kept = auto.pcie_num();
    assert_eq!(run_rounds(&mut auto, 500, (40, 10.0)), None);
    assert_eq!(auto.pcie_num(), kept);
}

#[test]
fn a_window_with_too_few_cpu_experts_is_looked_at_again_and_then_given_up() {
    let mut auto = controller();
    // 48 rounds x 6 experts = 288 < 300: not enough, the window grows
    assert_eq!(run_rounds(&mut auto, FIRST_WINDOW_ROUNDS, (6, 43.0)), None);
    assert!(auto.live());
    assert_eq!(run_rounds(&mut auto, 1, (6, 43.0)), None, "49 rounds hold 294 experts");
    let change = run_rounds(&mut auto, 1, (6, 43.0)).expect("50 rounds hold 300 experts");
    assert_eq!(change.fraction, 0.35);
    let mut starved = controller();
    assert_eq!(run_rounds(&mut starved, GIVE_UP_ROUNDS - 1, (0, 0.0)), None);
    assert!(starved.live());
    assert_eq!(run_rounds(&mut starved, 1, (0, 0.0)), None);
    assert!(!starved.live());
    assert_eq!(starved.pcie_num(), START_055);
}

#[test]
fn a_boundary_without_a_group_is_not_a_round() {
    let mut auto = controller();
    for _ in 0..200 {
        assert_eq!(auto.end_round(), None);
    }
    assert_eq!(run_rounds(&mut auto, FIRST_WINDOW_ROUNDS - 1, (40, 43.0)), None);
    assert!(run_rounds(&mut auto, 1, (40, 43.0)).is_some());
}

#[test]
fn a_reading_that_cannot_be_used_leaves_the_share() {
    // 1 us per expert or less is a clock artefact, not a pool speed
    let mut auto = controller();
    assert_eq!(run_rounds(&mut auto, FIRST_WINDOW_ROUNDS, (40, 0.5)), None);
    assert_eq!(auto.pcie_num(), START_055);
    let no_blob = PcieAutoInputs { blob_bytes: 0.0, ..INPUTS };
    let mut blind = StrataPcieAuto::new(no_blob, START_055);
    assert_eq!(run_rounds(&mut blind, FIRST_WINDOW_ROUNDS, (40, 43.0)), None);
    let no_link = PcieAutoInputs { link_gbps: 0.0, ..INPUTS };
    let mut unlinked = StrataPcieAuto::new(no_link, START_055);
    assert_eq!(run_rounds(&mut unlinked, FIRST_WINDOW_ROUNDS, (40, 43.0)), None);
}

#[test]
fn a_fast_pool_lowers_the_share_to_the_floor() {
    let mut auto = controller();
    let change = run_rounds(&mut auto, FIRST_WINDOW_ROUNDS, (40, 2.0)).expect("update");
    assert_eq!((change.fraction, change.pcie_num), (MIN_SHARE, 26));
}

#[test]
fn the_operator_line_names_the_reading_the_old_and_the_new_share() {
    let change = ShareChange { pcie_num: 90, fraction: 0.35, micros_per_expert: 43.2, pool_gbps: 47.4 };
    let line = change.operator_line((141, 47.5), false);
    for want in ["pcie_frac 0.35", "pcie_num 141 -> 90", "was 0.55", "43 us", "47.4 GB/s", "link 47.5 GB/s"] {
        assert!(line.contains(want), "{want:?} in {line:?}");
    }
    assert!(!line.contains("last update"));
    assert!(change.operator_line((141, 47.5), true).ends_with("last update"));
}

#[test]
fn the_start_share_is_kept_until_the_first_window_and_the_inputs_are_read_back() {
    let auto = controller();
    assert_eq!((auto.pcie_num(), auto.live()), (START_055, true));
}
