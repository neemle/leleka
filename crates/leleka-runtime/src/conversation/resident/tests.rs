//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

fn policy(budget_gib: usize, slots: usize) -> ResidentPolicy {
    ResidentPolicy {
        budget_bytes: budget_gib << 30,
        slots,
        fixed_bytes: 100 << 20,
        bytes_per_token: 20_000,
    }
}
fn toks(salt: u32, n: u32) -> Vec<u32> {
    (0..n).map(|i| salt * 1000 + i).collect()
}

#[test]
fn disabled_policy_keeps_exactly_the_old_single_continuation() {
    let mut store = ResidentConversations::<&'static str>::new(ResidentPolicy::disabled());
    store.publish(&toks(1, 10), "a");
    let mut p = toks(1, 10);
    p.push(7);
    let r = store.take_for(&p, |_| true).unwrap();
    assert_eq!(
        (r.session, r.tokens, r.source),
        ("a", 10, ResumeSource::Live)
    );
    store.publish(&toks(1, 12), "a2");
    // Another conversation replaces it; nothing is parked.
    assert!(store.take_for(&toks(2, 9), |_| true).is_none());
    assert_eq!(store.parked(), 0);
    assert!(!store.has_live());
}

#[test]
fn an_identical_prompt_may_reuse_the_live_session_but_not_a_parked_one() {
    let mut store = ResidentConversations::<u8>::new(policy(8, 4));
    store.publish(&toks(1, 10), 1);
    assert_eq!(
        store.take_for(&toks(1, 10), |_| true).unwrap().tokens,
        10,
        "live: equal length allowed"
    );
    store.publish(&toks(1, 10), 1);
    assert!(store.take_for(&toks(2, 5), |_| true).is_none()); // parks 1
    assert_eq!(store.parked(), 1);
    let mut other = toks(2, 5);
    other.push(1);
    store.publish(&toks(2, 5), 2);
    // The parked session holds exactly the prompt: the last token must be read.
    assert!(store.take_for(&toks(1, 10), |_| true).is_none());
    assert_eq!(store.parked(), 2, "both conversations are parked now");
}

#[test]
fn a_b_a_swaps_through_the_cache_and_prefers_the_longest_prefix() {
    let mut store = ResidentConversations::<&'static str>::new(policy(8, 4));
    store.publish(&toks(1, 20), "A");
    assert!(store.take_for(&toks(2, 8), |_| true).is_none());
    store.publish(&toks(2, 8), "B");
    // A again, one token longer.
    let mut a = toks(1, 20);
    a.push(5);
    let r = store.take_for(&a, |_| true).unwrap();
    assert_eq!(
        (r.session, r.tokens, r.source),
        ("A", 20, ResumeSource::Parked)
    );
    assert_eq!(store.parked(), 1, "B was parked in exchange");
    store.publish(&a, "A2");
    // A branch of A that diverges after 12 tokens finds nothing reusable
    // in A2 (not a prefix), but B is unrelated: nothing resumes.
    let mut branch = toks(1, 12);
    branch.push(999_999);
    assert!(store.take_for(&branch, |_| true).is_none());
    assert_eq!(store.parked(), 2, "A2 is parked rather than lost");
    let events = store.take_events();
    assert!(
        events.iter().any(|e| e.contains("restored 20 tokens")),
        "{events:?}"
    );
}

#[test]
fn the_longest_parked_prefix_wins_and_ties_go_to_the_newest() {
    let mut store = ResidentConversations::<&'static str>::new(policy(8, 4));
    store.publish(&toks(1, 10), "short");
    assert!(store.take_for(&toks(3, 3), |_| true).is_none());
    store.publish(&toks(1, 14), "long");
    assert!(store.take_for(&toks(4, 3), |_| true).is_none());
    store.publish(&toks(1, 14), "long-dup");
    assert!(store.take_for(&toks(5, 3), |_| true).is_none());
    // All three share toks(1, 10) as a prefix of the request.
    let mut request = toks(1, 14);
    request.push(0);
    let r = store.take_for(&request, |_| true).unwrap();
    assert_eq!(
        (r.session, r.tokens),
        ("long-dup", 14),
        "equal length: the most recently parked"
    );
}

#[test]
fn slots_and_bytes_bound_the_parked_set_oldest_first() {
    let mut store = ResidentConversations::<u32>::new(policy(8, 2));
    for salt in 1..=4u32 {
        store.publish(&toks(salt, 10), salt);
        assert!(store.take_for(&toks(100 + salt, 3), |_| true).is_none());
    }
    assert_eq!(store.parked(), 2);
    assert_eq!(store.cache().evictions(), 2);
    // The two oldest conversations are gone, the two newest remain.
    for (salt, expect) in [(1, false), (2, false), (3, true), (4, true)] {
        let mut p = toks(salt, 10);
        p.push(1);
        let hit = store.cache().best(&p, &[], true).tokens > 0;
        assert_eq!(hit, expect, "conversation {salt}");
    }
    // A budget smaller than one session parks nothing.
    let mut tiny = ResidentConversations::<u32>::new(ResidentPolicy {
        budget_bytes: 1 << 20,
        ..policy(8, 4)
    });
    tiny.publish(&toks(1, 10), 1);
    assert!(tiny.take_for(&toks(2, 3), |_| true).is_none());
    assert_eq!(tiny.parked(), 0);
    let events = tiny.take_events();
    assert!(
        events.iter().any(|e| e.contains("skip parking")),
        "{events:?}"
    );
}

#[test]
fn unusable_candidates_are_dropped_not_resumed() {
    let mut store = ResidentConversations::<&'static str>::new(policy(8, 4));
    store.publish(&toks(1, 10), "A");
    assert!(store.take_for(&toks(2, 3), |_| true).is_none());
    store.publish(&toks(2, 3), "B");
    let mut a = toks(1, 10);
    a.push(1);
    // The parked A fails the actor's admission: it is discarded, B (live) is parked.
    assert!(store.take_for(&a, |s| *s != "A").is_none());
    assert_eq!(store.parked(), 1);
    // A live session that fails admission is dropped too.
    store.publish(&toks(9, 4), "C");
    let mut c = toks(9, 4);
    c.push(1);
    assert!(store.take_for(&c, |s| *s != "C").is_none());
    assert!(!store.has_live());
}

#[test]
fn publishing_nothing_or_unrepresentable_tokens_leaves_no_live_session() {
    let mut store = ResidentConversations::<u8>::new(policy(8, 2));
    store.publish(&[], 1);
    assert!(!store.has_live());
    store.publish(&[u32::MAX], 1);
    assert!(!store.has_live());
    store.publish(&[1, 2], 1);
    assert!(store.take_for(&[u32::MAX], |_| true).is_none());
    assert!(
        !store.has_live(),
        "an unrepresentable prompt invalidates the live session"
    );
    store.publish(&[1, 2], 1);
    store.clear();
    assert!(!store.has_live() && store.parked() == 0);
}

#[test]
fn operator_settings_are_parsed_strictly() {
    let p = ResidentPolicy::from_values(Some("2048"), Some("3")).unwrap();
    assert_eq!((p.budget_bytes, p.slots), (2048 << 20, 3));
    assert_eq!(
        ResidentPolicy::from_values(None, None).unwrap(),
        ResidentPolicy::disabled()
    );
    assert!(!ResidentPolicy::disabled().enabled());
    for bad in [
        "",
        "-1",
        "+1",
        " 1",
        "1 ",
        "1e3",
        "0x10",
        "99999999999999999999",
        "٣",
    ] {
        assert!(
            ResidentPolicy::from_values(Some(bad), None).is_err(),
            "{bad:?}"
        );
        assert!(
            ResidentPolicy::from_values(None, Some(bad)).is_err(),
            "{bad:?}"
        );
    }
    assert!(ResidentPolicy::from_values(None, Some("65")).is_err());
    assert!(ResidentPolicy::from_values(Some("4194305"), None).is_err());
    assert_eq!(
        ResidentPolicy::from_values(Some("0"), Some("0"))
            .unwrap()
            .budget_bytes,
        0
    );
}

#[test]
fn the_accounting_estimate_saturates() {
    let p = ResidentPolicy::disabled();
    assert_eq!(p.estimate(0), p.fixed_bytes);
    assert_eq!(
        p.estimate(100_000),
        p.fixed_bytes + 100_000 * p.bytes_per_token
    );
    assert_eq!(p.estimate(usize::MAX), usize::MAX);
}
