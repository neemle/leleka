//! Pins that a session with no history of its own is admitted against the store's live window: on a full store of
//! stopped chains a new session resuming from the shared branch point gets its states in and the stopped sessions'
//! states give way, while a session used inside the window keeps its newest state against another live session.

use super::{BLOCK, Consider, G, Payload, PrefixStore, STATE, put, store, tokens};

/// Blocks of the system prompt every session below resumes from: a branch point, because several continue below it.
const SHARED: usize = 2;
/// The first block a session below the shared prefix checkpoints at.
const FIRST: usize = 3;
/// Requests that added no checkpoint after the last stopped session. What makes a session stopped to the store is not
/// that it was built earlier but that it has missed a turn for every session the store holds state for.
const IDLE: usize = 12;
/// Sessions that ran to block 5 and stopped, and the one that stopped at block 3 straight below the shared prefix.
const STOPPED: usize = 5;

/// A store full of stopped sessions: the shared prefix, one chain that stops at block 3, and `STOPPED` chains that
/// each ran to block 5. The budget is exactly what they take, so a new session can only take the room from them.
fn store_full_of_stopped_sessions() -> (PrefixStore<Payload, Payload>, Vec<Vec<i32>>) {
    let budget = STATE + SHARED * BLOCK + (STATE + BLOCK) + STOPPED * (STATE + 3 * BLOCK);
    let mut s = store(budget);
    let mut stopped = Vec::new();
    put(&mut s, &tokens(0, SHARED, SHARED), SHARED, false);
    s.tick(100);
    put(&mut s, &tokens(1, SHARED, FIRST), FIRST, true);
    for session in 2..=STOPPED + 1 {
        s.tick(100);
        let prompt = tokens(session as i32, SHARED, 5);
        // the shared prefix has a branch below it by now, so each of these starts a session of its own there
        assert_eq!(put(&mut s, &prompt, 5, true), Consider::Exists, "the stopped session {session}");
        stopped.push(prompt);
    }
    for _ in 0..IDLE {
        s.tick(100);
    }
    (s, stopped)
}

/// One request of a session whose history grew by one block: the lookup, the hit it feeds, the checkpoint, and the
/// room it has to find. Returns the tokens the request resumed from.
fn one_request(s: &mut PrefixStore<Payload, Payload>, prompt: &[i32], blocks: usize) -> usize {
    s.tick(100);
    let limit = blocks * G - 1;
    let resumed = s.longest_match(&prompt[..blocks * G], limit);
    match resumed {
        Some(m) => s.record_hit(&m),
        None => s.record_miss(),
    }
    assert_eq!(put(s, &prompt[..blocks * G], blocks, true), Consider::Exists, "block {blocks} was not cached");
    assert!(s.bytes() <= s.config().budget_bytes);
    resumed.map_or(0, |m| m.tokens)
}

/// The newest state of each session is still the deepest node the store holds for it.
fn newest_state_is_whole(s: &PrefixStore<Payload, Payload>, prompts: &[Vec<i32>], depths: &[usize]) {
    for (prompt, &depth) in prompts.iter().zip(depths) {
        let deepest = s.longest_match(prompt, prompt.len()).unwrap_or_else(|| panic!("a session lost its last state"));
        assert_eq!(deepest.tokens, depth * G, "the newest state of a live session was evicted for another one");
    }
}

#[test]
fn new_sessions_starting_at_the_shared_branch_point_are_admitted_and_the_stopped_sessions_give_way() {
    let (mut s, stopped) = store_full_of_stopped_sessions();
    let fresh: Vec<Vec<i32>> = (10..13).map(|session| tokens(session, SHARED, 5)).collect();
    for prompt in &fresh {
        // the first state resumes from the shared branch point, the second from the session's own state
        for (k, blocks) in (FIRST..=FIRST + 1).enumerate() {
            let from = one_request(&mut s, prompt, blocks);
            let own = if k == 0 { SHARED * G } else { (blocks - 1) * G };
            assert_eq!(from, own, "a session starting at the branch point resumed from {from}, not {own}");
        }
    }
    newest_state_is_whole(&s, &fresh, &[FIRST + 1; 3]);
    for prompt in &stopped {
        let left = s.longest_match(prompt, prompt.len());
        assert!(left.is_none_or(|m| m.tokens <= SHARED * G), "a stopped session kept the room");
    }
    s.check_invariants();
}

#[test]
fn a_session_used_within_the_live_window_keeps_its_newest_state_against_another_live_session() {
    let (mut s, stopped) = store_full_of_stopped_sessions();
    let live = [tokens(10, SHARED, 7), tokens(11, SHARED, 7), tokens(12, SHARED, 7)];
    // two of them ask every round and the third comes back every other round: all three stay inside the live window,
    // and the store is too small for everything they hold together, so an admission has to take an interior state of a
    // live session rather than the newest state of one
    let mut depth = [SHARED; 3];
    for round in 1..=4 {
        for i in 0..2 {
            depth[i] = FIRST + round;
            one_request(&mut s, &live[i], depth[i]);
        }
        if round % 2 == 1 {
            depth[2] = FIRST + round;
            one_request(&mut s, &live[2], depth[2]);
        }
        newest_state_is_whole(&s, &live, &depth);
    }
    assert!(
        stopped.iter().all(|p| s.longest_match(p, p.len()).is_none_or(|m| m.tokens <= SHARED * G)),
        "the stopped sessions kept the room a live session needs"
    );
    s.check_invariants();
}
