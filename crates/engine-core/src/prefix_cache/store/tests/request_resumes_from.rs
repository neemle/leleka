//! Tests of tests by topic (moved out of the test file by STRA-338):
//! a_request_resumes_from_the_deepest_node_of_any_session, common_prefixes_are_stored_once,
//! a_node_with_descendants_is_a_branch_point_and_a_frontier_is_not,
//! the_prompt_end_checkpoint_survives_the_decode_end_checkpoint_of_its_request ....

use super::{
    BLOCK, Consider, G, MINUTE, Payload, PolicyParams, PrefixStore, Reject, STATE, StoreConfig, put, put_tail,
    put_tail_keeping, store, tokens,
};

#[test]
fn a_request_resumes_from_the_deepest_node_of_any_session() {
    let mut s = store(10_000);
    let a = tokens(1, 2, 5);
    let b = tokens(2, 2, 5);
    assert_eq!(put(&mut s, &a, 2, false), Consider::Exists);
    assert_eq!(put(&mut s, &a, 5, true), Consider::Exists);
    // session B shares the first two blocks only
    let m = s.longest_match(&b, b.len()).unwrap();
    assert_eq!(m.tokens, 2 * G);
    let m = s.longest_match(&a, a.len()).unwrap();
    assert_eq!(m.tokens, 5 * G);
    // the limit keeps the last prompt token out of the cached part
    assert_eq!(s.longest_match(&a, 5 * G - 1).unwrap().tokens, 2 * G);
    assert_eq!(s.longest_match(&a, G - 1), None);
    // an unrelated prompt matches nothing, and so does a prompt shorter than a block
    assert_eq!(s.longest_match(&tokens(3, 0, 5), 40), None);
    assert_eq!(s.longest_match(&a[..G - 1], G - 1), None);
}

#[test]
fn common_prefixes_are_stored_once() {
    let mut s = store(100_000);
    let a = tokens(1, 4, 6);
    let b = tokens(2, 4, 6);
    put(&mut s, &a, 6, true);
    let after_a = s.block_bytes();
    assert_eq!(after_a, 6 * BLOCK);
    put(&mut s, &b, 6, true);
    // B adds its two private blocks only
    assert_eq!(s.block_bytes(), 8 * BLOCK);
    assert_eq!(s.block_count(), 8);
    assert_eq!(s.node_bytes(), 2 * STATE);
    // the shared blocks are referenced by both nodes
    let ma = s.longest_match(&a, a.len()).unwrap();
    let mb = s.longest_match(&b, b.len()).unwrap();
    assert_ne!(ma.key, mb.key);
    assert_eq!(s.blocks_from(ma.key, 4).unwrap().len(), 2);
    assert_eq!(s.blocks_from(ma.key, 0).unwrap().len(), 6);
    s.check_invariants();
}

#[test]
fn a_node_with_descendants_is_a_branch_point_and_a_frontier_is_not() {
    let mut s = store(100_000);
    let a = tokens(1, 2, 5);
    let b = tokens(2, 2, 5);
    put(&mut s, &a, 2, false);
    put(&mut s, &a, 5, true);
    let shared = s.longest_match(&b, b.len()).unwrap();
    let own = s.longest_match(&a, a.len()).unwrap();
    assert!(s.is_branch_point(shared.key), "A's chain continues below the shared prefix");
    assert!(!s.is_branch_point(own.key));
    s.record_hit(&shared);
    s.record_hit(&own);
    assert_eq!(s.stats().shared_hits, 1);
    assert_eq!(s.stats().hits, 2);
    // once B has built its own chain the shared node has two branches below it
    put(&mut s, &b, 5, true);
    assert!(s.is_branch_point(shared.key));
    assert!(!s.is_branch_point(0xdead));
}

#[test]
fn the_prompt_end_checkpoint_survives_the_decode_end_checkpoint_of_its_request() {
    let mut s = store(100_000);
    let a = tokens(1, 2, 8);
    put(&mut s, &a, 3, true);
    // the prompt ended 5 tokens after the third grid point, the decode added 4 more
    assert_eq!(put_tail(&mut s, &a, 3 * G + 5), Consider::Exists);
    let before = s.node_count();
    put_tail_keeping(&mut s, &a, 3 * G + 9, 3 * G + 5);
    assert_eq!(s.node_count(), before + 1, "the decode end is added and the prompt end stays");
    // the next prompt resends the prompt but not the reply: it continues from the prompt end
    let mut next = a[..3 * G + 5].to_vec();
    next.extend_from_slice(&[900, 901, 902]);
    let m = s.longest_match(&next, next.len()).unwrap();
    assert_eq!(m.tokens, 3 * G + 5);
    // the next request's own prompt-end checkpoint supersedes the earlier prompt end as before
    assert_eq!(put_tail(&mut s, &next, 3 * G + 7), Consider::Exists);
    let m = s.longest_match(&next, next.len()).unwrap();
    assert_eq!(m.tokens, 3 * G + 7);
}

#[test]
fn a_checkpoint_between_two_grid_points_is_matched_exactly_and_supersedes_the_one_before_it() {
    let mut s = store(100_000);
    let a = tokens(1, 2, 8);
    put(&mut s, &a, 3, true);
    // the request ended 5 tokens after the third grid point
    assert_eq!(put_tail(&mut s, &a, 3 * G + 5), Consider::Exists);
    let m = s.longest_match(&a, a.len()).unwrap();
    assert_eq!(m.tokens, 3 * G + 5, "the tail node is deeper than the grid node under it");
    assert_eq!(s.node_tokens(m.key), Some(3 * G + 5));
    let (_, first, len) = s.tail_of(m.key).unwrap();
    assert_eq!((first, len), (3 * G, 5));
    assert_eq!(s.blocks_from(m.key, 2).unwrap().len(), 1, "its full blocks are the grid node's");
    // the limit keeps it out when the prompt is too short to resume from it
    assert_eq!(s.longest_match(&a, 3 * G + 4).unwrap().tokens, 3 * G);
    // tokens that differ inside the tail do not match
    let mut other = a.clone();
    other[3 * G + 2] += 1;
    assert_eq!(s.longest_match(&other, other.len()).unwrap().tokens, 3 * G);
    a_later_tail_supersedes_the_earlier_one(&mut s, &a);
}

fn a_later_tail_supersedes_the_earlier_one(s: &mut PrefixStore<Payload, Payload>, a: &[i32]) {
    // the next request of the session ends later: its node supersedes the first one
    let nodes = s.node_count();
    assert_eq!(put_tail(s, a, 3 * G + 7), Consider::Exists);
    assert_eq!(s.node_count(), nodes, "one added, one superseded");
    assert_eq!(s.longest_match(a, a.len()).unwrap().tokens, 3 * G + 7);
    // a tail that starts a new block after a later grid point supersedes it too
    put(s, a, 4, true);
    assert_eq!(put_tail(s, a, 4 * G + 3), Consider::Exists);
    assert_eq!(s.longest_match(a, a.len()).unwrap().tokens, 4 * G + 3);
    assert_eq!(s.longest_match(a, 4 * G + 2).unwrap().tokens, 4 * G, "the older tails are gone, the grid nodes remain");
    // summaries and router queries only know grid nodes
    assert!(s.heads().iter().all(|h| h.1 % G == 0));
    assert_eq!(s.heads_by_value().len(), s.heads().len());
    assert_eq!(s.prefix_match(&crate::prefix_cache::hash::chain(&a, G)), 4 * G);
    s.check_invariants();
}

#[test]
fn evicting_a_tail_node_removes_it_from_the_index_and_frees_its_tail() {
    let mut s = store(100_000);
    let a = tokens(1, 0, 6);
    put(&mut s, &a, 2, false);
    put_tail(&mut s, &a, 2 * G + 6);
    let m = s.longest_match(&a, a.len()).unwrap();
    assert_eq!(m.tokens, 2 * G + 6);
    let before = s.bytes();
    s.evict(m.key);
    s.check_invariants();
    assert_eq!(s.bytes(), before - STATE - BLOCK / 2);
    assert_eq!(s.longest_match(&a, a.len()).unwrap().tokens, 2 * G);
    assert!(s.tail_of(m.key).is_none());
}

#[test]
fn a_tail_node_competes_by_value_like_any_other_and_a_budget_squeeze_keeps_the_newest_frontier() {
    // room for about three single-block nodes
    let mut s = store(3 * (STATE + BLOCK) + 10);
    for session in 1..=6 {
        s.tick(10);
        let t = tokens(session, 0, 2);
        put_tail(&mut s, &t, G + 3);
        assert!(s.bytes() <= s.config().budget_bytes);
        s.check_invariants();
    }
    let newest = tokens(6, 0, 2);
    assert_eq!(s.longest_match(&newest, newest.len()).unwrap().tokens, G + 3);
}

#[test]
fn a_session_is_kept_for_the_retention_time_and_dropped_after_it() {
    let mut s = store(100_000);
    let a = tokens(1, 0, 4);
    s.tick_at(a.len(), 0);
    put(&mut s, &a, 4, true);
    // 59 minutes idle: still there
    s.set_now(59 * MINUTE);
    assert_eq!(s.expire(), 0);
    assert!(s.longest_match(&a, a.len() + 1).is_some());
    // a request that uses it renews the clock
    s.tick_at(a.len(), 59 * MINUTE);
    let m = s.longest_match(&a, a.len()).unwrap();
    s.record_hit(&m);
    s.set_now(100 * MINUTE);
    assert_eq!(s.expire(), 0, "41 minutes since the last use");
    // 61 minutes without a request: gone, with its blocks
    s.set_now(121 * MINUTE);
    assert_eq!(s.expire(), 1);
    assert_eq!((s.node_count(), s.block_count(), s.bytes()), (0, 0, 0));
    assert_eq!((s.stats().expired, s.stats().evicted), (1, 1));
    s.check_invariants();
}

#[test]
fn retention_zero_never_expires() {
    let mut s = PrefixStore::<Payload, Payload>::new(StoreConfig {
        block_tokens: G,
        budget_bytes: 100_000,
        max_nodes: 64,
        policy: PolicyParams { retention_ms: 0, ..PolicyParams::default() },
    });
    let a = tokens(1, 0, 2);
    put(&mut s, &a, 2, true);
    s.set_now(1_000_000 * MINUTE);
    assert_eq!(s.expire(), 0);
    assert_eq!(s.node_count(), 1);
}

#[test]
fn when_the_budget_runs_out_the_session_idle_longest_is_displaced_first() {
    // room for two 3-block sessions (3 blocks + state = 190 bytes each), not three
    let mut s = store(2 * (3 * BLOCK + STATE) + 20);
    let (a, b, c) = (tokens(1, 0, 3), tokens(2, 0, 3), tokens(3, 0, 3));
    s.tick_at(a.len(), 0);
    put(&mut s, &a, 3, true);
    s.tick_at(b.len(), 30 * MINUTE);
    put(&mut s, &b, 3, true);
    // A has been idle for 40 minutes, B for 10: C displaces A, not B
    s.tick_at(c.len(), 40 * MINUTE);
    assert_eq!(put(&mut s, &c, 3, true), Consider::Exists);
    assert!(s.longest_match(&a, a.len() + 1).is_none(), "the oldest session was displaced");
    assert!(s.longest_match(&b, b.len() + 1).is_some(), "the newer session stays");
    assert!(s.longest_match(&c, c.len() + 1).is_some());
    s.check_invariants();
}

#[test]
fn an_existing_node_is_only_touched() {
    let mut s = store(10_000);
    let a = tokens(1, 0, 3);
    put(&mut s, &a, 3, true);
    let before = (s.bytes(), s.stats().admitted);
    assert_eq!(s.consider(&a, true, STATE, BLOCK), Consider::Exists);
    assert_eq!((s.bytes(), s.stats().admitted), before);
    assert_eq!(s.stats().already_cached, 1);
}

#[test]
fn eviction_frees_a_block_only_when_no_node_covers_it() {
    let mut s = store(100_000);
    let a = tokens(1, 4, 6);
    let b = tokens(2, 4, 6);
    put(&mut s, &a, 6, true);
    put(&mut s, &b, 6, true);
    let ma = s.longest_match(&a, a.len()).unwrap();
    s.evict(ma.key);
    s.check_invariants();
    // the four shared blocks survive for B, A's two private ones are gone
    assert_eq!(s.block_count(), 6);
    assert_eq!(s.longest_match(&a, a.len()), None);
    assert_eq!(s.longest_match(&b, b.len()).unwrap().tokens, 6 * G);
    let mb = s.longest_match(&b, b.len()).unwrap();
    s.evict(mb.key);
    assert_eq!((s.block_count(), s.bytes()), (0, 0));
}

#[test]
fn a_full_store_evicts_the_least_valuable_entry_for_a_more_valuable_one() {
    // room for about two single-block nodes
    let mut s = store(2 * (STATE + BLOCK) + 10);
    let old = tokens(1, 0, 1);
    let other = tokens(2, 0, 1);
    put(&mut s, &old, 1, true);
    put(&mut s, &other, 1, true);
    for _ in 0..200 {
        s.tick(10);
    }
    // `old` idles for 200 requests while `other` is used again and again
    for _ in 0..3 {
        s.tick(10);
        let m = s.longest_match(&other, other.len() + 1).unwrap();
        s.record_hit_as(&m, false);
    }
    let fresh = tokens(3, 0, 1);
    assert_eq!(put(&mut s, &fresh, 1, true), Consider::Exists, "a new frontier beats an idle one");
    assert!(s.longest_match(&old, 100).is_none(), "the idle entry went");
    assert!(s.longest_match(&other, 100).is_some(), "the used entry stayed");
    assert!(s.longest_match(&fresh, 100).is_some());
    assert_eq!(s.stats().evicted, 1);
    assert!(s.bytes() <= s.config().budget_bytes);
}

#[test]
fn a_low_value_candidate_does_not_evict_a_hot_entry() {
    let mut s = store(STATE + BLOCK + 10);
    let hot = tokens(1, 0, 1);
    put(&mut s, &hot, 1, true);
    for _ in 0..4 {
        s.tick(10);
        let m = s.longest_match(&hot, 100).unwrap();
        s.record_hit_as(&m, true);
    }
    // an interior (non-frontier) candidate of another prompt is worth far less than the shared, used root
    let cold = tokens(2, 0, 1);
    assert_eq!(s.consider(&cold, false, STATE, BLOCK), Consider::Rejected(Reject::NotWorth));
    assert!(s.longest_match(&hot, 100).is_some());
    assert_eq!(s.stats().rejected, 1);
    assert_eq!(s.stats().evicted, 0);
}

#[test]
fn an_entry_bigger_than_the_budget_is_refused_up_front() {
    let mut s = store(100);
    let a = tokens(1, 0, 2);
    assert_eq!(s.consider(&a, true, STATE, BLOCK), Consider::Rejected(Reject::TooLarge));
    assert_eq!(s.bytes(), 0);
}
