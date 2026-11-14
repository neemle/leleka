//! `LELEKA_SM120_COMBINE_VEC4` and `LELEKA_SM120_HEAD_MIX_MULTI` through the recorder: with both off the window is the
//! literal one, each switch alone changes only its own launches, and the launch counts fall as the design note says.

use super::super::super::combine_head::{CombineHeadKernels, E_COMBINE_VEC4};
use super::{PlanOps, Planner, WindowPolicy, geometry_and_fake, record, record_window, section, sm120, test_geometry};

const OFF: CombineHeadKernels = CombineHeadKernels { combine_vec4: false, head_mix_multi: false };
const VEC4: CombineHeadKernels = CombineHeadKernels { combine_vec4: true, head_mix_multi: false };
const HEAD: CombineHeadKernels = CombineHeadKernels { combine_vec4: false, head_mix_multi: true };

fn record_with(kernels: CombineHeadKernels, t: usize, groups: usize) -> Vec<String> {
    let (m, fake) = geometry_and_fake(false);
    let policy = WindowPolicy::mode17();
    let planner = Planner::new(&m, test_geometry(), policy, sm120(), &fake).with_combine_head(kernels);
    let mut ops = PlanOps { planner, log: Vec::new(), t };
    record_window(&mut ops, &policy, t, groups, false).unwrap();
    ops.log
}
fn count(log: &[String], name: &str) -> usize {
    log.iter().filter(|s| *s == name).count()
}
fn tail(log: &[String]) -> &[String] {
    section(log, "stamp 48.0", "stamp 48.1")
}

#[test]
fn both_off_is_the_literal_window() {
    for (t, groups) in [(1, 1), (3, 1), (8, 1), (6, 2)] {
        assert_eq!(record_with(OFF, t, groups), record(t, groups, false), "T {t} groups {groups}");
    }
}

#[test]
fn the_vector_combine_replaces_the_scalar_combine_launch_for_launch() {
    for (t, groups) in [(1, 1), (3, 1), (8, 1), (6, 2)] {
        let off = record_with(OFF, t, groups);
        let on = record_with(VEC4, t, groups);
        let renamed: Vec<String> =
            off.iter().map(|s| if s == "mtp_full_combine" { E_COMBINE_VEC4.to_string() } else { s.clone() }).collect();
        assert_eq!(on, renamed, "T {t} groups {groups}: nothing but the combine kernel changes");
        assert_eq!(count(&on, "mtp_full_combine"), 0);
        assert_eq!(count(&on, E_COMBINE_VEC4), count(&off, "mtp_full_combine"));
        assert!(count(&on, E_COMBINE_VEC4) >= 48);
    }
}

#[test]
fn the_multi_head_mix_replaces_five_launches_a_token_with_one_read() {
    for t in 1..=8usize {
        let off = record_with(OFF, t, 1);
        let on = record_with(HEAD, t, 1);
        let (before, after) = (tail(&off), tail(&on));
        assert_eq!(count(before, "mtp_full_pre_final"), t);
        assert_eq!(count(after, "mtp_full_pre_final") + count(after, "mtp_full_gr_norm"), 0, "T {t}");
        assert!(after.len() < before.len(), "T {t}: {} launches against {}", after.len(), before.len());
        assert_eq!(before.len() - after.len(), 5 * t - hc_read_launches(t), "T {t}");
        assert_eq!(on.len() + 5 * t - hc_read_launches(t), off.len(), "T {t}: nothing outside the tail changes");
        assert_eq!(after.last(), before.last(), "the head owner finishes the tail as before");
    }
}

/// The launches of one multi-token read of `t` rows on the planner's card.
fn hc_read_launches(t: usize) -> usize {
    let (m, fake) = geometry_and_fake(false);
    let planner = Planner::new(&m, test_geometry(), WindowPolicy::mode17(), sm120(), &fake).with_combine_head(HEAD);
    planner.head_mix(0x7f_0000_0000, t).unwrap().len()
}

#[test]
fn both_on_changes_both_and_nothing_else() {
    let both = CombineHeadKernels { combine_vec4: true, head_mix_multi: true };
    let (off, on) = (record_with(OFF, 4, 1), record_with(both, 4, 1));
    assert_eq!(count(&on, "mtp_full_combine"), 0);
    assert_eq!(count(&on, "mtp_full_pre_final"), 0);
    assert_eq!(count(&on, E_COMBINE_VEC4), count(&off, "mtp_full_combine"));
    assert_eq!(on.len() + 5 * 4 - hc_read_launches(4), off.len());
}
