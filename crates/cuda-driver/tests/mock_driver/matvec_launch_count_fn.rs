//! Moved out of the parent module by STRA-338: fn matvec_launch_count, fn check_matvec_geometry, fn check_matvec_both_cleanup, fn check_launch_sync.

#[allow(unused_imports)]
use super::*;

pub(super) fn matvec_launch_count(case: &str) -> usize {
    if case == "matvec_interleave_reverse" {
        4
    } else if case.contains("interleave") || case.starts_with("matvec_both_") {
        3
    } else if ["matvec_cache", "matvec_contexts"].contains(&case) {
        2
    } else {
        1
    }
}
pub(super) fn check_matvec_geometry((m, n): (usize, usize), rows: &[Row]) {
    assert!(
        rows.iter()
            .filter(|r| r.stage == "matvec_rows")
            .all(|r| r.bytes == m)
    );
    assert!(
        rows.iter()
            .filter(|r| r.stage == "matvec_columns")
            .all(|r| r.bytes == n)
    );
    assert!(
        rows.iter()
            .filter(|r| r.stage == "geometry")
            .all(|r| r.bytes == m.div_ceil(128))
    );
}

pub(super) fn check_matvec_both_cleanup(case: &str, rows: &[Row]) {
    assert_eq!(rows.iter().filter(|r| r.stage == "module_add").count(), 1);
    assert_eq!(
        rows.iter().filter(|r| r.stage == "module_matvec").count(),
        1
    );
    let attempts = rows.iter().filter(|r| r.stage == "unload").count();
    let expected = if case.ends_with("matvec") {
        if case.contains("push") { 1 } else { 2 }
    } else if case.contains("push") {
        0
    } else {
        1
    };
    assert_eq!(
        attempts, expected,
        "fault suppresses unsafe later slot unload"
    );
}
pub(super) fn check_launch_sync(rows: &[Row]) {
    assert!(!rows.iter().any(|r| {
        [
            "unsafe_pending_free",
            "unsafe_pending_unload",
            "stack_arguments",
        ]
        .contains(&r.stage.as_str())
    }));
    for (i, _) in rows.iter().enumerate().filter(|(_, r)| r.stage == "launch") {
        assert_eq!(
            rows[i + 1..]
                .iter()
                .take_while(|r| r.stage != "pop")
                .filter(|r| r.stage == "sync")
                .count(),
            1,
            "exactly one mandatory sync after each attempt"
        );
    }
}
