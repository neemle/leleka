//! Tests of manager_tests by topic (moved out of the test file by STRA-338): the_byte_budget_and_slot_limit_evict_oldest_first, an_incompatible_parked_image_is_discarded_and_the_request_falls_back, a_failed_restore_transfer_is_fatal_to_the_request, switching_steering_invalidates_checkpoints_and_isolates_parked_images ....

#[allow(unused_imports)]
use super::*;


#[test]
fn the_byte_budget_and_slot_limit_evict_oldest_first() {
    let mut o = options();
    o.conversation_cache_slots = 2;
    let mut w = world(o, false);
    let mut runs = Vec::new();
    for salt in 1..=4 {
        runs.push((
            salt,
            w.request(
                &chat(salt, 16 + salt as usize, &[9]),
                &[],
                true,
                &gen_tokens(salt, 4),
                None,
                8,
            )
            .unwrap(),
        ));
    }
    // 4 chats: the live one is chat 4; parked are the two most recent others.
    assert_eq!(w.mgr.cache().size(), 2);
    assert_eq!(w.mgr.cache().evictions(), 1);
    assert!(w.mgr.cache().bytes() <= w.mgr.cache().budget());
    // chat 1 (evicted) comes back: nothing to restore
    let mut again = runs[0].1.consumed.clone();
    again.extend([TURN, 5]);
    let r = w
        .request(&again, &[], true, &gen_tokens(9, 3), None, 8)
        .unwrap();
    assert_eq!(r.start.restored, None);
    assert_eq!(r.start.resume, 0);
}

#[test]
fn an_incompatible_parked_image_is_discarded_and_the_request_falls_back() {
    let mut w = world(options(), false);
    let ra = w
        .request(&chat(1, 20, &[10]), &[], true, &gen_tokens(1, 6), None, 8)
        .unwrap();
    w.request(&chat(2, 18, &[14]), &[], true, &gen_tokens(2, 6), None, 8)
        .unwrap();
    assert_eq!(w.mgr.cache().size(), 1);
    // The runtime geometry changes under the parked image.
    w.g.n_expert = 256;
    let mut a2 = ra.consumed.clone();
    a2.extend([TURN, 1, 2]);
    let r = w
        .request(&a2, &[], true, &gen_tokens(3, 4), None, 8)
        .unwrap();
    assert_eq!(r.start.restored, None, "invalid image never restores");
    assert_eq!(r.start.resume, 0);
    let events = w.mgr.take_events();
    assert!(
        events
            .iter()
            .any(|e| e.contains("discard invalid snapshot")),
        "{events:?}"
    );
}

#[test]
fn a_failed_restore_transfer_is_fatal_to_the_request() {
    // Measure the device copies `begin_request` performs for A/B/A, then fail the last one.
    let scenario = |fail_last: Option<usize>| {
        let mut w = world(options(), false);
        let ra = w
            .request(&chat(1, 20, &[10]), &[], true, &gen_tokens(1, 6), None, 8)
            .unwrap();
        w.request(&chat(2, 18, &[14]), &[], true, &gen_tokens(2, 6), None, 8)
            .unwrap();
        let mut a2 = ra.consumed.clone();
        a2.extend([TURN, 1, 2]);
        w.dev.mem.reset_counters();
        if let Some(n) = fail_last {
            w.dev.mem.fail_copy = n;
        }
        let mut engine = DeviceEngine {
            device: &mut w.dev,
            geometry: &w.g,
            session: &w.ss,
            draft: &w.draft,
        };
        let result = w.mgr.begin_request(&mut engine, &a2, &[], true);
        (
            result.map(|s| s.resume),
            w.dev.mem.copy_calls,
            ra.consumed.len(),
        )
    };
    let (ok, copies, expected) = scenario(None);
    assert_eq!(ok.unwrap(), expected, "sanity: A is restored whole");
    assert!(copies > 5);
    for n in [copies, copies - 1, 1] {
        let (failed, _, _) = scenario(Some(n));
        let error = failed.expect_err("a failed transfer fails the request");
        assert!(!error.0.is_empty(), "copy {n}: {error}");
    }
}

#[test]
fn switching_steering_invalidates_checkpoints_and_isolates_parked_images() {
    let mut w = world(options(), false);
    let p = chat(1, 20, &[10, 10]);
    let r1 = w
        .request(&p, &[], true, &gen_tokens(1, 6), None, 64)
        .unwrap();
    assert!(!w.mgr.checkpoints().is_empty());
    let mut same = r1.consumed.clone();
    same.extend([TURN, 3, 4]);
    let r2 = w
        .request(&same, &[], false, &gen_tokens(2, 4), None, 64)
        .unwrap();
    assert_eq!(
        r2.start.resume, 0,
        "a different steering mode never reuses the session"
    );
    assert!(!w.mgr.cvec_cached());
    assert_eq!(w.dev.steering.last(), Some(&false));
    // The old (steered) conversation was parked with its own steering mode.
    let r3 = w
        .request(&same, &[], true, &gen_tokens(3, 4), None, 64)
        .unwrap();
    assert_eq!(r3.start.restored.map(|(t, _)| t), Some(r1.consumed.len()));
    assert_eq!(w.dev.steering.last(), Some(&true));
}

#[test]
fn a_cancelled_prompt_keeps_its_checkpoints_but_not_a_live_session() {
    let mut w = world(options(), false);
    let p = chat(1, 100, &[30]);
    let cancelled = w
        .request(&p, &[], true, &gen_tokens(1, 4), Some(1), 8)
        .unwrap();
    assert!(cancelled.consumed.is_empty());
    assert!(
        !w.mgr.live_ok(),
        "the session is between two chunks: nothing to continue from"
    );
    assert!(
        w.mgr.checkpoints().iter().any(|c| c.ids.len() > 8),
        "checkpoints taken while reading survive"
    );
    let kept = w.mgr.checkpoints().last().unwrap().ids.len();
    let r = w
        .request(&p, &[], true, &gen_tokens(2, 4), None, 8)
        .unwrap();
    assert_eq!(
        r.start.resume, kept,
        "a retry mounts the deepest surviving checkpoint"
    );
    assert!(!r.start.from_live);
}

#[test]
fn periodic_checkpoints_follow_the_chunk_stride() {
    let mut o = options();
    o.prompt_cache_every = 8;
    o.prompt_cache = 6;
    let mut w = world(o, false);
    // No turn tokens inside: only periodic checkpoints can appear.
    let mut p = vec![TURN];
    p.extend(1..=120);
    w.request(&p, &[], true, &gen_tokens(1, 3), None, 1 << 20)
        .unwrap();
    let lens: Vec<usize> = w.mgr.checkpoints().iter().map(|c| c.ids.len()).collect();
    assert!(!lens.is_empty());
    assert!(lens.iter().all(|&l| l < p.len()));
}

#[test]
fn the_reread_check_zeroes_and_reads_a_checkpoint_again() {
    let mut o = options();
    o.reread_checkpoints = true;
    let mut w = world(o, false);
    let p1 = chat(5, 16, &[10, 12]);
    w.request(&p1, &[], true, &gen_tokens(1, 4), None, 64)
        .unwrap();
    let turn_at = p1.iter().rposition(|&t| t == TURN).unwrap();
    let mut p2 = p1[..turn_at].to_vec();
    p2.extend([TURN, 9, 9, 9, 9]);
    let r = w
        .request(&p2, &[], true, &gen_tokens(2, 3), None, 64)
        .unwrap();
    assert_eq!(r.start.reread_to, Some(turn_at));
    assert_eq!(r.start.read_from, 0);
}

#[test]
fn pictures_are_part_of_the_resume_identity() {
    let mut w = world(options(), false);
    let mut p = chat(1, 20, &[10]);
    let img = ConversationImageKey { start: 3, hash: 99 };
    let r1 = w
        .request(&p, &[img], true, &gen_tokens(1, 4), None, 64)
        .unwrap();
    p = r1.consumed.clone();
    p.extend([TURN, 4]);
    let same = w
        .request(&p, &[img], true, &gen_tokens(2, 3), None, 64)
        .unwrap();
    assert!(same.start.from_live && same.start.resume > 0);
    let other = ConversationImageKey {
        start: 3,
        hash: 100,
    };
    let mut p2 = same.consumed.clone();
    p2.extend([TURN, 5]);
    let changed = w
        .request(&p2, &[other], true, &gen_tokens(3, 3), None, 64)
        .unwrap();
    assert_eq!(
        changed.start.resume, 0,
        "same pad tokens, different pixels: nothing is reused"
    );
}

#[test]
fn the_ple_history_window_is_restored_with_the_checkpoint() {
    let mut w = world(options(), true);
    let p1 = chat(6, 16, &[10, 12]);
    w.request(&p1, &[], true, &gen_tokens(1, 4), None, 64)
        .unwrap();
    let turn_at = p1.iter().rposition(|&t| t == TURN).unwrap();
    let mut p2 = p1[..turn_at].to_vec();
    p2.extend([TURN, 1, 2, 3, 4]);
    let r = w
        .request(&p2, &[], true, &gen_tokens(2, 3), None, 64)
        .unwrap();
    assert_eq!(r.start.resume, turn_at);
}
