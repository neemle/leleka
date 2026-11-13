//! Tests of tests by topic (moved out of the test file by STRA-338):
//! a_second_session_with_the_same_system_prompt_resumes_from_the_shared_blocks_and_ends_in_the_full_reads_state,
//! interleaved_sessions_each_resume_from_their_own_deepest_checkpoint,
//! a_miss_resets_the_owners_so_nothing_is_claimed_even_if_the_request_is_cancelled_before_its_first_chunk,
//! a_checkpoint_at_the_end_of_the_prefill_lets_the_next_turn_resume_at_the_exact_position ....

use super::{
    Block, Fake, G, PrefixServe, State, TailMode, cfg, doc, full_digest, request, serve, session, tail_serve, turn,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    AnyClock, ByteSize, Clock, Consider, Error, PlanLimits, PolicyParams, PrefixDevice, PrefixMatch, PrefixStore,
    PrefixSummary, PromptOptions, PromptPath, PromptPlan, Reject, ResumePoint, Stats, Stopwatch, StoreConfig,
};

#[test]
fn a_second_session_with_the_same_system_prompt_resumes_from_the_shared_blocks_and_ends_in_the_full_reads_state() {
    let mut s = serve();
    let mut d = Fake::new();
    let a = session(1, 4, 8, 50);
    let b = session(2, 4, 8, 50);
    let (start, digest) = request(&mut s, &mut d, &a, None);
    assert_eq!(start, None);
    assert_eq!(digest, full_digest(&a));
    // A's checkpoints: every grid point of its prompt was admitted (room is plentiful)
    assert_eq!(s.node_count(), 8);
    assert_eq!(s.block_count(), 8);
    // B reads the same system prompt: resumes at 4 blocks, building on A's blocks
    d.log.clear();
    let (start, digest) = request(&mut s, &mut d, &b, None);
    let start = start.unwrap();
    assert_eq!((start.resume, start.switched, start.branch), (4 * G, true, true));
    assert_eq!(
        start.copied_tokens, 0,
        "the buffer held A, whose first four blocks are the shared prompt: nothing to write back"
    );
    assert_eq!(digest, full_digest(&b), "the resumed read ends in exactly the full read's state");
    assert_eq!(s.stats().hits, 1);
    assert_eq!(s.stats().shared_hits, 1);
    // B's own blocks were added, the shared four were not stored again
    assert_eq!(s.block_count(), 12);
}

#[test]
fn interleaved_sessions_each_resume_from_their_own_deepest_checkpoint() {
    let mut s = serve();
    let mut d = Fake::new();
    let mut prompts = [session(1, 4, 6, 10), session(2, 4, 6, 10), session(3, 4, 6, 10)];
    let mut last_len = [0usize; 3];
    for turn in 0..4 {
        for (i, p) in prompts.iter_mut().enumerate() {
            let (start, digest) = request(&mut s, &mut d, p, None);
            assert_eq!(digest, full_digest(p), "turn {turn} session {i}");
            let resume = start.map_or(0, |st| st.resume);
            let expected = match (turn, i) {
                (0, 0) => 0,
                (0, _) => 4 * G, // the shared system prompt
                // the session's own deepest checkpoint: the grid point at or below its previous prefill end
                _ => (last_len[i] - 1) / G * G,
            };
            assert_eq!(resume, expected, "turn {turn} session {i}");
            last_len[i] = p.len();
            // the agent appends a tool result: one more block and a bit
            p.extend(doc(1000 + (i as i32 + 1) * 10 + turn, 1, 30));
        }
    }
    // sharing: the system prompt's four blocks exist once per cached chain, not once per session
    assert!(s.stats().shared_hits >= 2);
    assert!(s.stats().hits >= 11);
}

#[test]
fn a_miss_resets_the_owners_so_nothing_is_claimed_even_if_the_request_is_cancelled_before_its_first_chunk() {
    let mut s = serve();
    let mut d = Fake::new();
    let a = session(1, 0, 4, 10);
    request(&mut s, &mut d, &a, None);
    assert_eq!(s.live_tokens(), a.len() - 1);
    // another session misses: the owners are reset (the empty-prompt rollback rewrites the first index row), then the
    // request is cancelled before it read anything
    let b = session(2, 0, 4, 10);
    assert_eq!(s.begin(&mut d, &b).unwrap(), None);
    assert_eq!(s.live_tokens(), 0);
    s.finish(true);
    // A comes back: it resumes from its checkpoints and every cell is written back (none is claimed from the buffer)
    let (start, digest) = request(&mut s, &mut d, &a, None);
    let start = start.unwrap();
    assert_eq!((start.resume, start.copied_tokens), (4 * G, 4 * G));
    assert_eq!(digest, full_digest(&a));
}

#[test]
fn a_checkpoint_at_the_end_of_the_prefill_lets_the_next_turn_resume_at_the_exact_position() {
    let mut grid_only = tail_serve(TailMode::Off);
    let mut tail = tail_serve(TailMode::Prompt);
    let (mut dg, mut dt) = (Fake::new(), Fake::new());
    let first = session(1, 0, 4, 10);
    request(&mut grid_only, &mut dg, &first, None);
    request(&mut tail, &mut dt, &first, None);
    // the next turn: the same history, a reply of 300 tokens and the new ones
    let mut second = first.clone();
    second.extend(doc(77, 1, 44));
    let (g_start, g_digest) = request(&mut grid_only, &mut dg, &second, None);
    let (t_start, t_digest) = request(&mut tail, &mut dt, &second, None);
    let (g_start, t_start) = (g_start.unwrap(), t_start.unwrap());
    assert_eq!(g_start.resume, 4 * G, "grid only: the last grid point");
    assert_eq!(t_start.resume, first.len() - 1, "the tail node: exactly where the previous prefill ended");
    assert_eq!(t_start.copied_tokens, 0, "the same session: its cells are in the buffer");
    assert_eq!(g_digest, full_digest(&second));
    assert_eq!(t_digest, full_digest(&second), "the state at the cut continues like a full read");
    // a third turn resumes from the newest tail, and the one before is superseded
    let mut third = second.clone();
    third.extend(doc(78, 0, 90));
    let (start, digest) = request(&mut tail, &mut dt, &third, None);
    assert_eq!(start.unwrap().resume, second.len() - 1);
    assert_eq!(digest, full_digest(&third));
}

#[test]
fn a_request_end_checkpoint_survives_another_session_and_is_written_back_with_its_tail() {
    let mut s = tail_serve(TailMode::Prompt);
    let mut d = Fake::new();
    let a = session(1, 1, 5, 17);
    let b = session(2, 1, 5, 40);
    request(&mut s, &mut d, &a, None);
    request(&mut s, &mut d, &b, None);
    // A comes back extended: the buffer holds B; the node's last full blocks and its tail (16 tokens) are written back
    let mut a2 = a.clone();
    a2.extend(doc(5, 0, 120));
    let (start, digest) = request(&mut s, &mut d, &a2, None);
    let start = start.unwrap();
    assert_eq!(start.resume, a.len() - 1);
    assert!(start.switched);
    assert_eq!(start.copied_tokens, 4 * G + 16, "four full blocks after the shared one, and the 16 cells of the tail");
    assert_eq!(digest, full_digest(&a2));
}

#[test]
fn a_checkpoint_at_the_end_of_the_decode_makes_the_next_turn_read_only_the_new_tokens() {
    let mut s = tail_serve(TailMode::Reply);
    let mut d = Fake::new();
    let first = session(1, 0, 4, 12);
    let reply = doc(33, 0, 300);
    let (start, _, consumed) = turn(&mut s, &mut d, &first, &reply);
    assert!(start.is_none());
    assert_eq!(consumed.len(), first.len() + reply.len() - 1);
    // the next prompt: the history, the reply token for token, then 60 new tokens
    let mut second = first.clone();
    second.extend(reply.iter().copied());
    second.extend(doc(34, 0, 60));
    let (start, digest, consumed2) = turn(&mut s, &mut d, &second, &doc(35, 0, 100));
    let start = start.unwrap();
    assert_eq!(start.resume, consumed.len(), "the end of the previous decode");
    assert_eq!(start.copied_tokens, 0);
    assert_eq!(digest, full_digest(&second));
    // another session comes in between; the first returns and the decode-end node is written back from host memory
    let other = session(2, 0, 3, 5);
    turn(&mut s, &mut d, &other, &doc(36, 0, 50));
    let mut third = second.clone();
    third.extend(doc(35, 0, 100));
    third.extend(doc(37, 0, 20));
    let (start, digest, _) = turn(&mut s, &mut d, &third, &doc(38, 0, 30));
    let start = start.unwrap();
    assert_eq!(start.resume, consumed2.len());
    assert!(start.switched && start.copied_tokens > 0);
    assert_eq!(digest, full_digest(&third));
}

#[test]
fn tail_checkpoints_are_off_by_default_and_never_taken_at_a_grid_point_or_below_one_block() {
    let mut s = serve();
    let mut d = Fake::new();
    let a = session(1, 0, 4, 10);
    request(&mut s, &mut d, &a, None);
    assert_eq!(s.node_count(), 4, "grid nodes only");
    let mut p = tail_serve(TailMode::Prompt);
    let mut d = Fake::new();
    // n - 1 is a multiple of the block: the grid node is the checkpoint
    let aligned = session(1, 0, 4, 1);
    request(&mut p, &mut d, &aligned, None);
    assert_eq!(p.node_count(), 4);
    // less than one block: nothing to hang a tail on
    let short = session(3, 0, 0, 100);
    request(&mut p, &mut d, &short, None);
    assert_eq!(p.node_count(), 4);
}

#[test]
fn the_same_session_continuing_copies_no_cells() {
    let mut s = serve();
    let mut d = Fake::new();
    let mut p = session(1, 0, 6, 10);
    request(&mut s, &mut d, &p, None);
    p.extend(doc(777, 1, 40));
    let (start, digest) = request(&mut s, &mut d, &p, None);
    let start = start.unwrap();
    assert_eq!((start.resume, start.switched, start.branch, start.copied_tokens), (6 * G, false, false, 0));
    assert_eq!(digest, full_digest(&p));
}

#[test]
fn switching_to_another_session_and_back_writes_back_only_what_the_buffer_lost() {
    let mut s = serve();
    let mut d = Fake::new();
    let a = session(1, 2, 8, 10);
    let b = session(2, 2, 8, 10);
    request(&mut s, &mut d, &a, None);
    request(&mut s, &mut d, &b, None);
    // A again: the buffer holds B; the first 2 blocks are shared, so only A's later cells are written back
    let (start, digest) = request(&mut s, &mut d, &a, None);
    let start = start.unwrap();
    assert_eq!(start.resume, 8 * G);
    assert!(start.switched);
    assert_eq!(start.copied_tokens, 6 * G, "blocks 2..8; the two shared blocks were in the buffer");
    assert_eq!(digest, full_digest(&a));
}

#[test]
fn a_cancelled_prefill_never_claims_cells_it_did_not_finish() {
    let mut s = serve();
    let mut d = Fake::new();
    let a = session(1, 0, 8, 10);
    // cancelled after 3 of 8 chunks
    request(&mut s, &mut d, &a, Some(3));
    assert_eq!(s.live_tokens(), 3 * G);
    assert_eq!(s.node_count(), 3, "the checkpoints of the finished chunks are good");
    // the buffer gets scribbled over by a different request, then A is retried
    let b = session(2, 0, 8, 10);
    request(&mut s, &mut d, &b, Some(1));
    let (start, digest) = request(&mut s, &mut d, &a, None);
    let start = start.unwrap();
    assert_eq!(start.resume, 3 * G);
    assert_eq!(digest, full_digest(&a), "restored from the 3-block checkpoint, finished, and equal to a full read");
}

/// Upstream 41cf05a0 `8824e217`: a request cancelled before its first window lost the conversation it had restored.
/// Here the
/// restore is the request's own `begin`: after a cancel right behind it the store still has every node, the buffer is
/// claimed
/// up to the restored point (the import wrote exactly those cells) and the retry of the same session needs no copy.
#[test]
fn a_request_cancelled_right_after_restoring_its_session_keeps_it() {
    let mut s = serve();
    let mut d = Fake::new();
    let mut a = session(1, 0, 6, 10);
    request(&mut s, &mut d, &a, None);
    let nodes = s.node_count();
    // another session scribbles over the buffer, then A's next turn restores its checkpoint and is cancelled before
    // reading
    let b = session(2, 0, 6, 10);
    request(&mut s, &mut d, &b, None);
    a.extend(doc(777, 1, 40));
    let (start, _) = request(&mut s, &mut d, &a, Some(0));
    let start = start.unwrap();
    assert_eq!(start.resume, 6 * G);
    assert!(start.switched && start.copied_tokens > 0, "the buffer held B: A's cells were written back");
    assert_eq!(s.live_tokens(), 6 * G, "the restore is claimed");
    assert!(s.node_count() >= nodes, "no node was lost to the cancel");
    // the retry resumes at the same point and copies nothing: the claim was honest
    let (start, digest) = request(&mut s, &mut d, &a, None);
    let start = start.unwrap();
    assert_eq!((start.resume, start.switched, start.copied_tokens), (6 * G, false, 0));
    assert_eq!(digest, full_digest(&a));
}

/// Upstream 41cf05a0 `940011da`: a full cache dropped the snapshot instead of evicting. Three sessions into a store
/// with room
/// for about two chains: the newest is cached (the session idle longest pays for it), the store stays inside its
/// budget, and
/// every later resume is exact.
#[test]
fn a_full_store_evicts_the_session_idle_longest_so_the_newest_request_is_cached() {
    let mut s = PrefixServe::new(cfg(), 1024, 9 * 100 + 9 * 1024, "test");
    let mut d = Fake::new();
    let (a, b, c) = (session(1, 0, 4, 10), session(2, 0, 4, 10), session(3, 0, 4, 10));
    for p in [&a, &b, &c] {
        let (_, digest) = request(&mut s, &mut d, p, None);
        assert_eq!(digest, full_digest(p));
        assert!(s.bytes() <= s.budget_bytes(), "{} > {}", s.bytes(), s.budget_bytes());
    }
    assert!(s.stats().evicted > 0, "the store was full, so something went");
    let deepest =
        |p: &[i32], s: &PrefixServe<State, Block>| s.store().longest_match(p, p.len() - 1).map_or(0, |m| m.tokens);
    assert_eq!(deepest(&c, &s), 4 * G, "the newest request's deepest checkpoint is cached, not dropped");
    assert!(deepest(&a, &s) < 4 * G, "the session idle longest gave way");
    // whatever was evicted, every session resumes to exactly the full read's state
    for p in [&a, &b, &c, &a] {
        let (_, digest) = request(&mut s, &mut d, p, None);
        assert_eq!(digest, full_digest(p));
        assert!(s.bytes() <= s.budget_bytes());
    }
}
