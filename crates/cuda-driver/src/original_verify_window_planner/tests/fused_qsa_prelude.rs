//! `LELEKA_SM120_FUSED_QSA_PRELUDE` through the recorder: the launch sequence with the switch on has fewer
//! launches, and the two fused launches bind exactly the cells the replaced launches write.

use super::super::super::kernels::A;
use super::super::super::window_plan::qsa_layer;
use super::{
    ArenaMap, Fake, Launch, LayoutMap, PlanOps, Planner, Rows, WindowPolicy, fake_index_image, geometry_and_fake,
    names, record, record_window, section, sm120, test_geometry,
};

fn policy_with(fused: bool) -> WindowPolicy {
    let mut policy = WindowPolicy::mode17();
    policy.qsa.fused_prelude = fused;
    policy
}
fn record_with(fused: bool, t: usize, groups: usize) -> Vec<String> {
    let (m, fake) = geometry_and_fake(false);
    let policy = policy_with(fused);
    let planner = Planner::new(&m, test_geometry(), policy, sm120(), &fake);
    let mut ops = PlanOps { planner, log: Vec::new(), t };
    record_window(&mut ops, &policy, t, groups, false).unwrap();
    ops.log
}
fn prelude(log: &[String], q: usize) -> Vec<&str> {
    let l = qsa_layer(q);
    names(section(log, &format!("stamp {l}.8"), &format!("stamp {l}.9")))
}
fn words(l: &Launch) -> &[u64] {
    match l.args.as_slice() {
        [A::Words(w)] => w,
        other => panic!("one by-value struct expected, got {other:?}"),
    }
}
fn address(a: &A) -> u64 {
    match a {
        A::P(p) => *p,
        other => panic!("address expected, got {other:?}"),
    }
}

#[test]
fn the_default_window_keeps_one_launch_per_row_and_the_snapshot() {
    let log = record_with(false, 4, 1);
    assert_eq!(log, record(4, 1, false));
    assert_eq!(prelude(&log, 0).iter().filter(|s| **s == "mtp_original_append").count(), 4);
    assert!(prelude(&log, 0).contains(&"tail q0") && prelude(&log, 0).contains(&"indexer_append q0"));
    assert!(!log.iter().any(|s| s.starts_with("leleka_verify_qsa_")));
}

#[test]
fn the_switch_replaces_the_prelude_of_every_layer_by_two_launches() {
    for t in [1usize, 2, 4, 8] {
        let on = record_with(true, t, 1);
        let off = record_with(false, t, 1);
        for q in 0..12 {
            let kernels: Vec<&str> =
                prelude(&on, q).into_iter().filter(|s| s.starts_with("leleka_verify_qsa_")).collect();
            assert_eq!(kernels, ["leleka_verify_qsa_kv_rows", "leleka_verify_qsa_index_rows"], "t={t} q={q}");
            let replaced = prelude(&off, q).into_iter().filter(|s| *s == "mtp_original_append").count() + 1 + t;
            assert_eq!(replaced, 2 * t + 1, "snapshot + t K/V appends + t indexer appends");
        }
        assert_eq!(on.iter().filter(|s| s.starts_with("leleka_verify_qsa_")).count(), 24);
        let literal = |s: &String| s == "mtp_original_append" || s.starts_with("tail q");
        assert!(!on.iter().any(literal) && !on.iter().any(|s| s.starts_with("indexer_append")));
    }
}

/// The recorded entries that belong to the prelude, whichever way it is recorded.
fn is_prelude_entry(s: &str) -> bool {
    s.starts_with("leleka_verify_qsa_")
        || s == "mtp_original_append"
        || s.starts_with("tail q")
        || s.starts_with("indexer_append")
        || s.contains("index_rows")
        || s.contains("kv_append")
}

#[test]
fn the_switch_changes_nothing_outside_the_prelude() {
    for t in [1usize, 2, 4, 8] {
        let strip = |l: Vec<String>| l.into_iter().filter(|s| !is_prelude_entry(s)).collect::<Vec<_>>();
        assert_eq!(strip(record_with(true, t, 1)), strip(record_with(false, t, 1)), "t={t}");
    }
}

#[test]
fn a_split_window_snapshots_once_per_layer_and_appends_every_row_once() {
    let on = record_with(true, 5, 2);
    assert_eq!(on.iter().filter(|s| *s == "leleka_verify_qsa_index_rows").count(), 24);
    assert_eq!(on.iter().filter(|s| *s == "leleka_verify_qsa_kv_rows").count(), 24);
    assert!(!on.iter().any(|s| s.starts_with("tail q")));
}

fn planners(fused: bool) -> (LayoutMap, Fake, WindowPolicy) {
    let (m, fake) = geometry_and_fake(false);
    (m, fake, policy_with(fused))
}

#[test]
fn the_fused_kv_launch_binds_the_cells_of_the_per_row_launches() {
    let (m, fake, off) = planners(false);
    let (_, _, on) = planners(true);
    let per_row = Planner::new(&m, test_geometry(), off, sm120(), &fake);
    let fused = Planner::new(&m, test_geometry(), on, sm120(), &fake);
    let row_bytes = 2 * 256 * 4;
    for rows in
        [Rows { begin: 0, end: 4, group: 0 }, Rows { begin: 2, end: 5, group: 1 }, Rows { begin: 7, end: 8, group: 1 }]
    {
        let literal = per_row.qsa_kv_append(1, rows).unwrap();
        let one = fused.qsa_kv_append(1, rows).unwrap();
        assert_eq!((literal.len(), one.len()), (rows.len(), 1));
        let w = words(&one[0]);
        assert_eq!(one[0].grid, [(rows.len() * 2 * 2) as u32, 1, 1]);
        for (j, l) in literal.iter().enumerate() {
            let a: Vec<u64> = l.args.iter().take(8).map(address).collect();
            assert_eq!(a[..5], w[..5], "resident pools and page table");
            assert_eq!(a[5], w[9] + 16 * j as u64, "step row {j}");
            assert_eq!(a[6], w[10] + (row_bytes * j) as u64, "K row {j}");
            assert_eq!(a[7], w[11] + (row_bytes * j) as u64, "V row {j}");
            let host: Vec<u64> = l.args[11..].iter().map(address).collect();
            assert_eq!(host, w[5..9]);
        }
        assert_eq!(w[14] >> 32, rows.len() as u64);
    }
}

#[test]
fn the_fused_index_launch_binds_the_rows_the_journal_appends_one_by_one() {
    let (m, fake, on) = planners(true);
    let planner = Planner::new(&m, test_geometry(), on, sm120(), &fake);
    for (q, rows) in [(0, Rows { begin: 0, end: 4, group: 0 }), (11, Rows { begin: 3, end: 8, group: 1 })] {
        let image = fake_index_image(q);
        let one = planner.qsa_index_rows(q, rows, &image).unwrap();
        assert_eq!(one.len(), 1);
        let w = words(&one[0]);
        for (j, row) in (rows.begin..rows.end).enumerate() {
            // `append_command`: raw = idx_raw_L + (layer * max_t + row) * 512, step = step + row * 16
            let raw = m.span("idx_raw_L", (q * 8 + row) * 512, 512).unwrap();
            let step = m.span("step", row * 16, 4).unwrap();
            assert_eq!((w[0] + 512 * j as u64, w[1] + 16 * j as u64), (raw, step), "row {row}");
        }
        assert_eq!(&w[2..8], &[image.tail, image.dead, image.pooled, image.block_pos, image.gamma, 0]);
        // the snapshot (verify_copy_from_mapped_kernel into tail_snap + layer * 1536) only before the first group
        let snapshot = if rows.group == 0 { m.span("tail_snap", q * 1536, 1536).unwrap() } else { 0 };
        assert_eq!((w[8], w[9], w[10]), (snapshot, rows.len() as u64, 4096));
    }
}
