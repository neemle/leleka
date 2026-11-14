//! Tests of the lock decision and span helpers: limit and capability cases with operator advice, off mode, pages
//! already locked, span validation and compact-space walking, and residency read from the smaps mapping.

use super::*;

fn status(cap: Option<u64>, lck: u64) -> ProcStatus {
    ProcStatus { cap_eff: cap, vm_lck: Some(lck), ..ProcStatus::default() }
}
const G: u64 = 1 << 30;

#[test]
fn the_5090_server_default_limit_cannot_lock_the_55gb_archive_and_says_how_to() {
    // para@homelab: soft = hard = 8 MiB, no CAP_IPC_LOCK
    let d = plan_lock(LockMode::Try, 55 * G, Some((8 << 20, 8 << 20)), &status(Some(0), 8 << 10));
    let LockDecision::Insufficient { need, soft, hard, advice } = d else { panic!("{d:?}") };
    assert!(need > 55 * G && soft == 8 << 20 && hard == 8 << 20);
    let text = advice.join("\n");
    assert!(
        text.contains("LimitMEMLOCK=infinity") && text.contains("CAP_IPC_LOCK") && text.contains("MADV_POPULATE_READ"),
        "{text}"
    );
}

#[test]
fn unlimited_limits_or_the_capability_allow_the_lock() {
    assert_eq!(
        plan_lock(LockMode::Try, 55 * G, Some((u64::MAX, u64::MAX)), &status(Some(0), 0)),
        LockDecision::Attempt { raise_soft_to: None }
    );
    assert_eq!(
        plan_lock(LockMode::Try, 55 * G, Some((8 << 20, 8 << 20)), &status(Some(CAP_IPC_LOCK_BIT), 0)),
        LockDecision::Attempt { raise_soft_to: None }
    );
    assert_eq!(
        plan_lock(LockMode::Try, 55 * G, None, &status(None, 0)),
        LockDecision::Attempt { raise_soft_to: None },
        "unknown limits: try and see"
    );
}

#[test]
fn a_hard_limit_that_covers_it_lifts_the_soft_one_first() {
    let d = plan_lock(LockMode::Try, 55 * G, Some((8 << 20, u64::MAX)), &status(Some(0), 0));
    assert_eq!(d, LockDecision::Attempt { raise_soft_to: Some(55 * G) });
}

#[test]
fn spans_are_checked_summed_and_walked_in_compact_space() {
    let p = PAGE;
    let spans = [(2 * p, 3 * p), (10 * p, 2 * p), (20 * p, p + 100)];
    assert_eq!(spans_bytes(&spans), 6 * p + 100);
    assert!(check_spans(&spans, 21 * p + 100).is_ok());
    assert!(check_spans(&spans, 21 * p + 99).is_err(), "the last span ends past the mapping");
    assert!(check_spans(&[], 0).is_ok());
    assert!(check_spans(&[(1, p)], 10 * p).is_err() && check_spans(&[(0, 0)], p).is_err());
    assert!(check_spans(&[(0, 2 * p), (p, p)], 10 * p).is_err() && check_spans(&[(4 * p, p), (0, p)], 10 * p).is_err());
    // compact space: positions 0..3p are the first span, 3p..5p the second, 5p.. the third
    assert_eq!(compact_piece(&spans, 0, u64::MAX), Some((2 * p, 3 * p)));
    assert_eq!(compact_piece(&spans, p, p), Some((3 * p, p)));
    assert_eq!(compact_piece(&spans, 3 * p - 10, 100), Some((5 * p - 10, 10)), "never across the end of a span");
    assert_eq!(compact_piece(&spans, 3 * p, 5 * p), Some((10 * p, 2 * p)));
    assert_eq!(compact_piece(&spans, 5 * p, 1), Some((20 * p, 1)));
    assert_eq!(compact_piece(&spans, 6 * p + 100, 1), None);
    assert_eq!(compact_piece(&spans, 0, 0), None);
    // walking the whole compact space with a small step visits every byte exactly once and nothing outside the spans
    let (mut pos, mut seen) = (0u64, 0u64);
    while let Some((offset, n)) = compact_piece(&spans, pos, 3000) {
        assert!(spans.iter().any(|&(o, l)| offset >= o && offset + n <= o + l), "{offset}+{n} left the spans");
        pos += n;
        seen += n;
    }
    assert_eq!(seen, spans_bytes(&spans));
}

#[test]
fn off_never_locks() {
    assert_eq!(plan_lock(LockMode::Off, 1, Some((u64::MAX, u64::MAX)), &status(None, 0)), LockDecision::Off);
    assert_eq!(LockMode::parse("require"), Some(LockMode::Require));
    assert_eq!(LockMode::parse("nope"), None);
}

#[test]
fn already_locked_pages_count_against_the_limit() {
    let d = plan_lock(LockMode::Try, 4 * G, Some((6 * G, 6 * G)), &status(Some(0), 3 * G));
    assert!(matches!(d, LockDecision::Insufficient { .. }), "{d:?}");
}

#[test]
fn residency_is_read_from_the_mapping_that_starts_at_our_address() {
    let smaps = "7f0000000000-7f0100000000 r--s 00000000 00:01 4242 /memfd:kar-archive (deleted)\nSize: 4194304 kB\n\
Rss: 4000000 kB\nSwap: 194304 kB\nLocked: 0 kB\n";
    let r = residency_from_smaps(smaps, 0x7f00_0000_0000, 1 << 30).unwrap();
    assert_eq!((r.swapped_bytes, r.rss_bytes), (194_304 * 1024, 4_000_000 * 1024));
    assert!(residency_from_smaps(smaps, 0x1000, 1).is_none());
    assert!(residency_from_smaps(smaps, 0x7f00_0000_0000, 1 << 40).is_none(), "a smaller mapping is not ours");
}
