//! `LELEKA_SM120_HEAD_CHAIN_BATCH` through the recorder: with the switch off the window is the literal one; with it on
//! only the residual write of the last layer and the head mix change, and the launch counts fall as the design note
//! says (`docs/experiments/verify-tail-and-gaps.md`).

use super::super::super::combine_head::CombineHeadKernels;
use super::super::super::gr::head_chain::{E_FINAL_WRITE_ROWS, E_HEAD_NORM_ROWS, E_HEAD_PRE_FINAL_ROWS};
use super::{GrConfig, PlanOps, Planner, WindowPolicy, geometry_and_fake, record, record_window, sm120, test_geometry};

fn record_batched(cfg: GrConfig, t: usize, groups: usize, multi: bool) -> Vec<String> {
    let (m, fake) = geometry_and_fake(false);
    let policy = WindowPolicy::mode17();
    let kernels = CombineHeadKernels { combine_vec4: false, head_mix_multi: multi };
    let planner = Planner::new(&m, test_geometry(), policy, cfg, &fake).with_combine_head(kernels);
    let mut ops = PlanOps { planner, log: Vec::new(), t };
    record_window(&mut ops, &policy, t, groups, false).unwrap();
    ops.log
}
fn on(t: usize, groups: usize, multi: bool) -> Vec<String> {
    record_batched(sm120().with_head_chain_batch(true), t, groups, multi)
}
fn off(t: usize, groups: usize, multi: bool) -> Vec<String> {
    record_batched(sm120(), t, groups, multi)
}
/// The log without the sections the producers `names` planned (`<name` ... `name>`), and those sections apart.
fn split_sections(log: &[String], names: &[&str]) -> (Vec<String>, Vec<Vec<String>>) {
    let (mut rest, mut cut, mut open): (Vec<String>, Vec<Vec<String>>, Option<usize>) = (Vec::new(), Vec::new(), None);
    for line in log {
        match open {
            None if names.iter().any(|n| *line == format!("<{n}")) => {
                open = Some(cut.len());
                cut.push(Vec::new());
            }
            Some(i) => {
                if names.iter().any(|n| *line == format!("{n}>")) {
                    open = None;
                } else {
                    cut[i].push(line.clone());
                }
            }
            None => rest.push(line.clone()),
        }
    }
    (rest, cut)
}
fn count_in(sections: &[Vec<String>], name: &str) -> usize {
    sections.iter().flatten().filter(|s| *s == name).count()
}
const TAIL: [&str; 2] = ["final_write", "head_mix"];

#[test]
fn switch_off_is_the_literal_window() {
    for (t, groups) in [(1, 1), (3, 1), (8, 1), (6, 2)] {
        assert_eq!(off(t, groups, false), record(t, groups, false), "T {t} groups {groups}");
    }
}

#[test]
fn only_the_residual_write_and_the_head_mix_change_and_the_launches_fall_to_six() {
    for (t, groups) in [(2, 1), (3, 1), (5, 1), (8, 1), (6, 2), (4, 2), (3, 2)] {
        let (rest_off, tail_off) = split_sections(&off(t, groups, false), &TAIL);
        let (rest_on, tail_on) = split_sections(&on(t, groups, false), &TAIL);
        assert_eq!(rest_on, rest_off, "T {t} groups {groups}: nothing outside the tail changes");
        let first = t.div_ceil(2);
        let group_sizes = if groups == 2 { vec![first, t - first] } else { vec![t] };
        let batched_writes = group_sizes.iter().filter(|n| **n > 1).count();
        let single_writes = group_sizes.iter().filter(|n| **n == 1).count();
        assert_eq!(count_in(&tail_off, "mtp_full_native_write"), t);
        assert_eq!(count_in(&tail_on, E_FINAL_WRITE_ROWS), batched_writes, "T {t} groups {groups}");
        assert_eq!(count_in(&tail_on, "mtp_full_native_write"), single_writes, "T {t} groups {groups}");
        assert_eq!(count_in(&tail_off, "mtp_full_pre_final"), t);
        assert_eq!(count_in(&tail_on, "mtp_full_pre_final") + count_in(&tail_on, "mtp_full_gr_norm"), 0);
        assert_eq!(count_in(&tail_on, E_HEAD_NORM_ROWS) + count_in(&tail_on, E_HEAD_PRE_FINAL_ROWS), 2);
        let launches = |s: &[Vec<String>]| s.iter().map(Vec::len).sum::<usize>();
        assert_eq!(launches(&tail_off), 6 * t, "T {t}: a write and five kernels a row");
        assert_eq!(launches(&tail_on), 5 + batched_writes + single_writes, "T {t} groups {groups}");
    }
}

#[test]
fn a_window_of_one_row_is_unchanged() {
    assert_eq!(on(1, 1, false), off(1, 1, false));
}

#[test]
fn with_the_multi_head_mix_only_the_residual_write_is_batched() {
    for t in [2usize, 4, 7] {
        let (rest_off, tail_off) = split_sections(&off(t, 1, true), &TAIL);
        let (rest_on, tail_on) = split_sections(&on(t, 1, true), &TAIL);
        assert_eq!(rest_on, rest_off, "T {t}");
        assert_eq!(count_in(&tail_on, E_FINAL_WRITE_ROWS), 1);
        assert_eq!(count_in(&tail_on, E_HEAD_NORM_ROWS) + count_in(&tail_on, E_HEAD_PRE_FINAL_ROWS), 0);
        let launches = |s: &[Vec<String>]| s.iter().map(Vec::len).sum::<usize>();
        assert_eq!(launches(&tail_off) - launches(&tail_on), t - 1, "T {t}: the head mix launches are the multi read");
    }
}
