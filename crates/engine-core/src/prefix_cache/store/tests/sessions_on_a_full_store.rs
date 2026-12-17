//! Pins that the store keeps a session, not one pool: on a full store two alternating sessions each resume from
//! their own last state, and the states of a session that stopped give way to them.

use super::{Consider, G, MINUTE, Payload, PrefixStore, put, store, tokens};

/// The shared system prompt, then a session that ran to ten blocks and stopped: the store ends full of the states of
/// a session nobody uses any more, and they are the deepest it holds.
fn store_full_of_a_stopped_session() -> (PrefixStore<Payload, Payload>, Vec<i32>) {
    let mut s = store(1_050);
    put(&mut s, &tokens(0, 2, 2), 2, false);
    let stopped = tokens(3, 2, 10);
    for k in 3..=10 {
        s.tick_at(k * G, 0);
        if let Some(m) = s.longest_match(&stopped[..k * G], k * G - 1) {
            s.record_hit(&m);
        }
        put(&mut s, &stopped, k, true);
    }
    (s, stopped)
}

/// One request of a session whose history grew by one block: the resume, its checkpoint, and the room it must find.
fn one_request(s: &mut PrefixStore<Payload, Payload>, prompt: &[i32], turn: usize, minute: u64) {
    s.tick_at(turn * G, minute);
    let limit = turn * G - 1;
    let found = s.longest_match(&prompt[..turn * G], limit);
    let m = found.unwrap_or_else(|| panic!("a session found nothing to resume from at turn {turn}"));
    let own = if turn == 3 { 2 * G } else { (turn - 1) * G };
    assert_eq!(m.tokens, own, "the session resumes from its own last state, not from the shared prefix");
    s.record_hit(&m);
    assert_eq!(put(s, &prompt[..turn * G], turn, true), Consider::Exists, "turn {turn} was not cached");
    assert!(s.bytes() <= s.config().budget_bytes);
    s.check_invariants();
}

#[test]
fn two_alternating_sessions_on_a_full_store_each_resume_from_their_own_last_state() {
    let (mut s, stopped) = store_full_of_a_stopped_session();
    let (a, b) = (tokens(1, 2, 8), tokens(2, 2, 8));
    for turn in 3..=8 {
        for (minute, prompt) in [(10 * MINUTE, &a), (20 * MINUTE, &b)] {
            one_request(&mut s, prompt, turn, minute);
        }
    }
    // nothing private to the stopped session is left: a state no session uses gave way
    assert!(
        s.longest_match(&stopped, stopped.len()).is_none_or(|m| m.tokens <= 2 * G),
        "the stopped session kept the room"
    );
    // and both running sessions are still whole
    for prompt in [&a, &b] {
        let m = s.longest_match(&prompt[..8 * G], 8 * G - 1).expect("the session is still cached");
        assert_eq!(m.tokens, 7 * G);
    }
}
