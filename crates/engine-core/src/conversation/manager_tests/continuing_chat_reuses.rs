//! Pins which source a request resumes from: a continuing chat reuses the live session without a copy, a rewritten
//! tail resumes from the turn-boundary checkpoint, the shared root stays pinned while other checkpoints rotate,
//! switching conversations parks and restores exactly, and physical-memory admission gates parking.

use super::{GIB, ReplayedRequest, Run, TURN, World, chat, gen_tokens, options, world};

#[test]
fn a_continuing_chat_reuses_the_live_session_without_a_copy() {
    let mut w = world(options(), false);
    let p1 = chat(1, 20, &[10]);
    let r1 = w.request(ReplayedRequest::new(&p1, &[], true), &gen_tokens(1, 6), None, 8).unwrap();
    assert_eq!((r1.start.resume, r1.start.from_live), (0, false));
    // Next request: the history as the client re-renders it, plus a new turn.
    let mut p2 = r1.consumed.clone();
    p2.push(TURN);
    p2.extend([7, 8, 9]);
    let r2 = w.request(ReplayedRequest::new(&p2, &[], true), &gen_tokens(2, 5), None, 8).unwrap();
    assert!(r2.start.from_live, "continues the live session");
    assert_eq!(r2.start.resume, r1.consumed.len());
    assert!(r2.start.restored.is_none());
    assert_eq!(w.dev.draft_restores, vec![r1.consumed.len()], "the drafter ring is re-synchronised on a resume");
    assert_eq!(w.dev.zeroed, 1, "only the first request started from an empty sequence");
}

#[test]
fn an_identical_prompt_still_reads_its_last_token() {
    let mut w = world(options(), false);
    let p = chat(2, 12, &[8]);
    let first = w.request(ReplayedRequest::new(&p, &[], true), &gen_tokens(1, 1), None, 8).unwrap();
    // gen of one token commits nothing: the session holds exactly the prompt.
    assert_eq!(first.consumed, p);
    let second = w.request(ReplayedRequest::new(&p, &[], true), &gen_tokens(2, 3), None, 8).unwrap();
    assert!(second.start.resume < p.len(), "the last token always starts the first verify window");
}

#[test]
fn a_rewritten_tail_resumes_from_the_turn_boundary_checkpoint() {
    let mut w = world(options(), false);
    let p1 = chat(3, 16, &[10, 12]);
    let r1 = w.request(ReplayedRequest::new(&p1, &[], true), &gen_tokens(1, 6), None, 64).unwrap();
    let turn_at = p1.iter().rposition(|&t| t == TURN).unwrap();
    assert!(w.mgr.checkpoints().iter().any(|c| c.ids.len() == turn_at), "checkpoint at the last turn boundary");
    // The client re-renders the last turn differently (e.g. dropped thinking).
    let mut p2 = p1[..turn_at].to_vec();
    p2.push(TURN);
    p2.extend([42, 43, 44, 45, 46]);
    let r2 = w.request(ReplayedRequest::new(&p2, &[], true), &gen_tokens(2, 4), None, 64).unwrap();
    assert!(!r2.start.from_live);
    assert_eq!(r2.start.resume, turn_at, "restored the checkpoint at the turn boundary");
    assert!(r1.consumed.len() > turn_at);
}

#[test]
fn the_shared_root_is_pinned_while_other_checkpoints_rotate() {
    let mut options = options();
    options.prompt_cache = 3;
    let mut w = world(options, false);
    let system = 24;
    let mut root_len = None;
    for chat_no in 0..8 {
        let ids = chat(10 + chat_no, system, &[6, 6, 6]);
        // Every chat shares the system prompt (same salt for it) via a common prefix.
        let mut shared = chat(1, system, &[]);
        shared.extend_from_slice(&ids[1 + system..]);
        w.request(ReplayedRequest::new(&shared, &[], true), &gen_tokens(1, 4), None, 8).unwrap();
        let checks = w.mgr.checkpoints();
        assert!(checks.len() <= 3, "chain capacity honoured");
        let root = checks.first().expect("a checkpoint exists");
        let expected_root = shared.iter().skip(1).position(|&t| t == TURN).unwrap() + 1;
        assert_eq!(root.ids.len(), expected_root, "chat {chat_no}: the chain root is the end of the system prompt");
        root_len.get_or_insert(root.ids.len());
        for pair in checks.windows(2) {
            assert!(pair[1].ids.starts_with(&pair[0].ids), "the chain is a prefix chain");
        }
    }
    // A brand-new chat sharing only the system prompt mounts through the root.
    let mut fresh = chat(1, system, &[]);
    fresh.extend([TURN, 5, 6, 7, 8, 9, 10]);
    let r = w.request(ReplayedRequest::new(&fresh, &[], true), &gen_tokens(3, 3), None, 8).unwrap();
    assert_eq!(r.start.resume, root_len.unwrap(), "new chats read only what follows the pinned root");
    assert!(!r.start.from_live);
}

#[test]
fn switching_between_conversations_parks_and_restores_exactly() {
    let mut w = world(options(), false);
    let a1 = chat(1, 20, &[10]);
    let ra = w.request(ReplayedRequest::new(&a1, &[], true), &gen_tokens(1, 6), None, 8).unwrap();
    let b1 = chat(2, 18, &[14]);
    let rb = w.request(ReplayedRequest::new(&b1, &[], true), &gen_tokens(2, 6), None, 8).unwrap();
    assert!(rb.start.restored.is_none() && rb.start.resume == 0);
    assert_eq!(w.mgr.cache().size(), 1, "A was parked when B took over");
    let events = w.mgr.take_events();
    assert!(
        events.iter().any(|e| e.contains("parked") && e.contains(&format!("{} tokens", ra.consumed.len()))),
        "{events:?}"
    );
    // Back to A: its next turn.
    let mut a2 = ra.consumed.clone();
    a2.extend([TURN, 1, 2, 3, 4]);
    let r = w.request(ReplayedRequest::new(&a2, &[], true), &gen_tokens(3, 4), None, 8).unwrap();
    assert_eq!(r.start.restored.map(|(tokens, _)| tokens), Some(ra.consumed.len()), "A restored from RAM");
    assert_eq!(r.start.resume, ra.consumed.len());
    assert!(r.start.from_live);
    assert_eq!(w.mgr.cache().size(), 1, "B is parked now");
    // And B again.
    let mut b2 = rb.consumed.clone();
    b2.extend([TURN, 9, 9, 9]);
    let r = w.request(ReplayedRequest::new(&b2, &[], true), &gen_tokens(4, 4), None, 8).unwrap();
    assert_eq!(r.start.restored.map(|(tokens, _)| tokens), Some(rb.consumed.len()));
}

#[test]
fn a_restored_conversations_retained_kv_never_serves_another_conversation() {
    // Upstream f8ff3420: a retained K/V image tracked a token COUNT, so after another conversation took the session the
    // next park reused the first conversation's K/V for the new one. Here the retained image is dropped as soon as a
    // request rewrites the session below the cells it claims, and every restore below is checked cell by cell against
    // the tokens it names.
    let mut w = world(options(), false);
    let a1 = chat(1, 20, &[10]);
    let ra = w.request(ReplayedRequest::new(&a1, &[], true), &gen_tokens(1, 6), None, 8).unwrap();
    let b1 = chat(2, 18, &[14]);
    let rb = w.request(ReplayedRequest::new(&b1, &[], true), &gen_tokens(2, 6), None, 8).unwrap();
    assert_eq!(w.mgr.cache().retained_bytes(), 0, "nothing was restored yet");
    let r = restore_a_keeping_its_kv(&mut w, &ra);
    // a third conversation takes the session from A (resume 0): A is parked, and the retained image is consumed by A's
    // own park only
    let c1 = chat(3, 16, &[12]);
    let rc = w.request(ReplayedRequest::new(&c1, &[], true), &gen_tokens(4, 6), None, 8).unwrap();
    assert_eq!(rc.start.resume, 0);
    assert_eq!(w.mgr.cache().retained_bytes(), 0, "C never inherits A's retained K/V");
    let events = w.mgr.take_events();
    let parked_a =
        events.iter().filter(|e| e.contains("parked ") && e.contains(&format!("{} tokens", r.consumed.len()))).count();
    assert_eq!(parked_a, 1, "{events:?}");
    // every conversation comes back with exactly its own cells (the harness asserts the device state after each
    // begin_request)
    for (conv, tag) in [(r.consumed.clone(), 5), (rb.consumed.clone(), 6), (rc.consumed.clone(), 7)] {
        assert_comes_back_with_its_own_cells(&mut w, &conv, tag);
    }
}

/// Back to A: restored, its K/V is kept so the next park of A copies only what changed.
fn restore_a_keeping_its_kv(w: &mut World, ra: &Run) -> Run {
    let mut a2 = ra.consumed.clone();
    a2.extend([TURN, 1, 2, 3, 4]);
    let r = w.request(ReplayedRequest::new(&a2, &[], true), &gen_tokens(3, 4), None, 8).unwrap();
    assert!(r.start.restored.is_some());
    assert!(w.mgr.cache().retained_bytes() > 0, "the restore retained A's K/V");
    w.mgr.take_events();
    r
}

fn assert_comes_back_with_its_own_cells(w: &mut World, conv: &[i32], tag: i32) {
    let mut next = conv.to_vec();
    next.extend([TURN, tag, tag, tag]);
    let back = w.request(ReplayedRequest::new(&next, &[], true), &gen_tokens(tag, 3), None, 8).unwrap();
    assert_eq!(back.start.restored.map(|(tokens, _)| tokens).unwrap_or(back.start.resume), conv.len(), "tag {tag}");
}

#[test]
fn a_parked_conversation_restores_through_its_checkpoint_when_the_tail_was_rewritten() {
    let mut w = world(options(), false);
    let a1 = chat(1, 20, &[10, 10]);
    let ra = w.request(ReplayedRequest::new(&a1, &[], true), &gen_tokens(1, 6), None, 64).unwrap();
    let turn_at = a1.iter().rposition(|&t| t == TURN).unwrap();
    let b1 = chat(2, 18, &[14]);
    w.request(ReplayedRequest::new(&b1, &[], true), &gen_tokens(2, 6), None, 64).unwrap();
    let mut a2 = a1[..turn_at].to_vec();
    a2.extend([TURN, 77, 78, 79, 80]);
    let r = w.request(ReplayedRequest::new(&a2, &[], true), &gen_tokens(3, 4), None, 64).unwrap();
    assert_eq!(r.start.restored, Some((turn_at, false)), "restored the parked image, mounted its checkpoint");
    assert_eq!(r.start.resume, turn_at);
    assert!(ra.consumed.len() > turn_at);
}

#[test]
fn parking_is_off_by_default_and_the_live_session_is_simply_replaced() {
    let mut off = options();
    off.conversation_cache_bytes = 0;
    let mut w = world(off, false);
    let ra = w.request(ReplayedRequest::new(&chat(1, 20, &[10]), &[], true), &gen_tokens(1, 6), None, 8).unwrap();
    w.request(ReplayedRequest::new(&chat(2, 18, &[14]), &[], true), &gen_tokens(2, 6), None, 8).unwrap();
    assert_eq!(w.mgr.cache().size(), 0);
    let mut a2 = ra.consumed.clone();
    a2.extend([TURN, 1]);
    let r = w.request(ReplayedRequest::new(&a2, &[], true), &gen_tokens(3, 3), None, 8).unwrap();
    assert_eq!((r.start.resume, r.start.restored), (0, None), "A is gone and is read again");
}

#[test]
fn physical_memory_admission_gates_parking() {
    for available in [None, Some(100 << 20)] {
        let mut o = options();
        o.conversation_cache_min_free_bytes = 128 << 20;
        let mut w = world(o, false);
        w.dev.available = available;
        w.request(ReplayedRequest::new(&chat(1, 20, &[10]), &[], true), &gen_tokens(1, 6), None, 8).unwrap();
        w.request(ReplayedRequest::new(&chat(2, 18, &[14]), &[], true), &gen_tokens(2, 6), None, 8).unwrap();
        assert_eq!(w.mgr.cache().size(), 0, "unknown or short RAM never parks ({available:?})");
        let events = w.mgr.take_events();
        assert!(events.iter().any(|e| e.contains("physical RAM admission")), "{events:?}");
    }
    let mut o = options();
    o.conversation_cache_min_free_bytes = 128 << 20;
    let mut w = world(o, false);
    w.dev.available = Some(10 * GIB);
    w.request(ReplayedRequest::new(&chat(1, 20, &[10]), &[], true), &gen_tokens(1, 6), None, 8).unwrap();
    w.request(ReplayedRequest::new(&chat(2, 18, &[14]), &[], true), &gen_tokens(2, 6), None, 8).unwrap();
    assert_eq!(w.mgr.cache().size(), 1);
}
