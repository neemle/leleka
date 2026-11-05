//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use crate::prefix_cache::hash::chain;

#[derive(Debug)]
struct Payload(usize);
impl ByteSize for Payload {
    fn byte_size(&self) -> usize {
        self.0
    }
}
const G: usize = 8;
const STATE: usize = 100;
const BLOCK: usize = 30;

fn store(budget: usize) -> PrefixStore<Payload, Payload> {
    PrefixStore::new(StoreConfig { block_tokens: G, budget_bytes: budget, max_nodes: 64, policy: PolicyParams::default() })
}
fn tokens(session: i32, shared_blocks: usize, blocks: usize) -> Vec<i32> {
    // `shared_blocks` identical leading blocks, then blocks private to `session`
    let mut t = Vec::new();
    for j in 0..blocks {
        for i in 0..G {
            t.push(if j < shared_blocks { (j * G + i) as i32 } else { session * 10_000 + (j * G + i) as i32 });
        }
    }
    t
}
/// Insert the node at `blocks` of `t` the way the serving code does. `Exists` stands for "now cached".
fn put(s: &mut PrefixStore<Payload, Payload>, t: &[i32], blocks: usize, frontier: bool) -> Consider {
    let prefix = &t[..blocks * G];
    match s.consider(prefix, frontier, STATE, BLOCK) {
        Consider::Admit(c) => {
            let blocks_in: Vec<(usize, Payload)> = c.missing.iter().map(|j| (*j, Payload(BLOCK))).collect();
            s.commit(c, prefix, Payload(STATE), blocks_in).unwrap();
            s.check_invariants();
            Consider::Exists
        }
        other => other,
    }
}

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

/// Insert a tail node (a checkpoint between two grid points) the way the serving code does.
fn put_tail(s: &mut PrefixStore<Payload, Payload>, t: &[i32], len: usize) -> Consider {
    let prefix = &t[..len];
    match s.consider_tail(prefix, true, STATE, BLOCK) {
        Consider::Admit(c) => {
            let blocks_in: Vec<(usize, Payload)> = c.missing.iter().map(|j| (*j, Payload(BLOCK))).collect();
            s.commit_tail(c, prefix, Payload(STATE), blocks_in, Payload(BLOCK / 2)).unwrap();
            s.check_invariants();
            Consider::Exists
        }
        other => other,
    }
}

/// Insert a tail node that leaves the tail ending at `keep` standing (the decode-end checkpoint of a request).
fn put_tail_keeping(s: &mut PrefixStore<Payload, Payload>, t: &[i32], len: usize, keep: usize) {
    let prefix = &t[..len];
    match s.consider_tail(prefix, true, STATE, BLOCK) {
        Consider::Admit(c) => {
            let blocks_in: Vec<(usize, Payload)> = c.missing.iter().map(|j| (*j, Payload(BLOCK))).collect();
            s.commit_tail_keeping(c, prefix, Payload(STATE), blocks_in, Payload(BLOCK / 2), Some(keep)).unwrap();
            s.check_invariants();
        }
        other => panic!("not admitted: {other:?}"),
    }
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
    // the next request of the session ends later: its node supersedes the first one
    let nodes = s.node_count();
    assert_eq!(put_tail(&mut s, &a, 3 * G + 7), Consider::Exists);
    assert_eq!(s.node_count(), nodes, "one added, one superseded");
    assert_eq!(s.longest_match(&a, a.len()).unwrap().tokens, 3 * G + 7);
    // a tail that starts a new block after a later grid point supersedes it too
    put(&mut s, &a, 4, true);
    assert_eq!(put_tail(&mut s, &a, 4 * G + 3), Consider::Exists);
    assert_eq!(s.longest_match(&a, a.len()).unwrap().tokens, 4 * G + 3);
    assert_eq!(s.longest_match(&a, 4 * G + 2).unwrap().tokens, 4 * G, "the older tails are gone, the grid nodes remain");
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

const MINUTE: u64 = 60_000;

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
    let mut s = PrefixStore::<Payload, Payload>::new(StoreConfig { block_tokens: G, budget_bytes: 100_000, max_nodes: 64, policy: PolicyParams { retention_ms: 0, ..PolicyParams::default() } });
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

#[test]
fn a_hit_by_another_session_makes_a_shared_root_outlive_private_leaves() {
    // budget for the shared root chain + 3 private frontier leaves
    let mut s = store(STATE * 5 + BLOCK * 8);
    let root = tokens(0, 2, 2);
    put(&mut s, &root, 2, false);
    // sessions branch off the root, one after the other; every new session hits the root
    for session in 1..=6 {
        s.tick(100);
        let t = tokens(session, 2, 4);
        let m = s.longest_match(&t, t.len()).unwrap();
        assert!(m.tokens >= 2 * G);
        s.record_hit_as(&m, true);
        put(&mut s, &t, 4, true);
        s.check_invariants();
        assert!(s.bytes() <= s.config().budget_bytes);
    }
    // the root survives all the churn, the oldest private leaves went
    assert_eq!(s.longest_match(&root, root.len()).map(|m| m.tokens), Some(2 * G));
    assert!(s.longest_match(&tokens(1, 2, 4), 100).map(|m| m.tokens) == Some(2 * G), "session 1's leaf was evicted");
    assert_eq!(s.longest_match(&tokens(6, 2, 4), 100).map(|m| m.tokens), Some(4 * G), "the newest leaf stays");
}

#[test]
fn thinning_a_chain_keeps_the_deepest_node_and_the_blocks_it_needs() {
    let mut s = store(6 * STATE + 12 * BLOCK);
    let long = tokens(1, 0, 12);
    for k in 1..=12 {
        s.tick(100);
        put(&mut s, &long, k, k == 12);
        assert!(s.bytes() <= s.config().budget_bytes);
    }
    s.check_invariants();
    // the frontier is cached with its whole chain of blocks
    let m = s.longest_match(&long, long.len()).unwrap();
    assert_eq!(m.tokens, 12 * G);
    assert_eq!(s.blocks_from(m.key, 0).unwrap().len(), 12);
    assert!(s.node_count() <= 6, "{} nodes", s.node_count());
}

#[test]
fn the_budget_is_enforced_again_when_the_real_payload_is_bigger_than_the_estimate() {
    let mut s = store(STATE + BLOCK + 10);
    let a = tokens(1, 0, 1);
    match s.consider(&a, true, STATE, BLOCK) {
        Consider::Admit(c) => {
            s.commit(c, &a, Payload(STATE * 3), vec![(0, Payload(BLOCK))]).unwrap();
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(s.bytes(), 0, "the oversized node was dropped at once");
    assert_eq!(s.stats().rejected_after_build, 1);
    s.check_invariants();
}

#[test]
fn commit_refuses_blocks_that_are_not_the_candidates() {
    let mut s = store(10_000);
    let a = tokens(1, 0, 2);
    let Consider::Admit(c) = s.consider(&a, true, STATE, BLOCK) else { panic!() };
    assert_eq!(c.missing, vec![0, 1]);
    assert_eq!(s.commit(c, &a, Payload(STATE), vec![(0, Payload(BLOCK))]), Err(Reject::Mismatch));
    assert_eq!(s.bytes(), 0);
}

#[test]
fn a_colliding_block_is_never_cached_or_matched() {
    let mut s = store(10_000);
    let a = tokens(1, 0, 1);
    put(&mut s, &a, 1, true);
    // forge a block under a's chain value that holds other tokens
    let h = chain(&a, G)[0];
    s.blocks.get_mut(&h).unwrap().tokens = vec![9; G].into();
    assert_eq!(s.longest_match(&a, 100), None);
    assert_eq!(s.consider(&a, true, STATE, BLOCK), Consider::Rejected(Reject::Collision));
}

#[test]
fn the_node_cap_makes_room_by_value() {
    let mut s = PrefixStore::<Payload, Payload>::new(StoreConfig {
        block_tokens: G,
        budget_bytes: 1 << 20,
        max_nodes: 2,
        policy: PolicyParams::default(),
    });
    for session in 1..=4 {
        s.tick(10);
        put(&mut s, &tokens(session, 0, 1), 1, true);
        assert!(s.node_count() <= 2);
    }
    s.check_invariants();
    assert!(s.longest_match(&tokens(4, 0, 1), 100).is_some());
    assert!(s.longest_match(&tokens(1, 0, 1), 100).is_none());
}

#[test]
fn prefix_match_reports_the_deepest_known_chain_value() {
    let mut s = store(100_000);
    let a = tokens(1, 3, 6);
    put(&mut s, &a, 3, false);
    put(&mut s, &a, 6, true);
    let c = chain(&a, G);
    assert_eq!(s.prefix_match(&c), 6 * G);
    assert_eq!(s.prefix_match(&c[..4]), 3 * G);
    assert_eq!(s.prefix_match(&c[..2]), 0);
    let other = chain(&tokens(2, 3, 6), G);
    assert_eq!(s.prefix_match(&other), 3 * G);
    assert_eq!(s.prefix_match(&[]), 0);
    assert_eq!(s.heads().iter().map(|h| h.1).collect::<Vec<_>>(), vec![6 * G, 3 * G]);
    assert_eq!(s.heads_by_value().len(), 2);
}

#[test]
fn shrinking_the_budget_evicts_down_to_it() {
    let mut s = store(100_000);
    for session in 1..=5 {
        s.tick(10);
        put(&mut s, &tokens(session, 0, 2), 2, true);
    }
    assert_eq!(s.node_count(), 5);
    s.set_budget(2 * (STATE + 2 * BLOCK));
    assert!(s.bytes() <= 2 * (STATE + 2 * BLOCK));
    assert_eq!(s.node_count(), 2);
    s.check_invariants();
    s.clear();
    assert_eq!((s.bytes(), s.node_count(), s.block_count()), (0, 0, 0));
}

#[test]
fn a_long_agent_session_costs_a_sparse_chain_not_a_node_per_block() {
    // one session growing 1..=40 blocks, frontier each time; budget for ~8 states
    let mut s = store(8 * STATE + 40 * BLOCK);
    let t = tokens(1, 0, 40);
    for k in 1..=40 {
        s.tick(100);
        if let Some(m) = s.longest_match(&t, k * G) {
            s.record_hit_as(&m, false);
        }
        put(&mut s, &t, k, true);
        assert!(s.bytes() <= s.config().budget_bytes);
    }
    s.check_invariants();
    let m = s.longest_match(&t, t.len()).unwrap();
    assert_eq!(m.tokens, 40 * G, "the frontier is always kept");
    assert!(s.node_count() <= 8);
    // the surviving ancestors are spread, not clustered at the tail only
    let depths: Vec<usize> = s.heads().iter().map(|h| h.1 / G).collect();
    assert!(depths.iter().any(|d| *d < 39), "{depths:?}");
}

/// The pool at the production size, model-free: 12 agent sessions behind one runtime, an 8k shared system prompt, histories
/// growing by 4k tokens per request up to 180k, interleaved round robin, 2048-token blocks, the sizes a real node and block have
/// (127 MB of state, 29 MB per block) against a 13 GB budget. Checks the budget, the hit rate, the cost of the policy and of a
/// lookup over a 180k-token prompt.
#[test]
#[ignore = "scale simulation, seconds in release: cargo test --release -p leleka-runtime --lib -- --ignored twelve_sessions"]
fn twelve_sessions_growing_to_180k_tokens_stay_inside_the_budget_and_the_lookup_stays_fast() {
    const BLOCK_TOKENS: usize = 2048;
    const STATE_BYTES: usize = 127 << 20;
    const BLOCK_BYTES: usize = 29 << 20;
    let mut s = PrefixStore::<Payload, Payload>::new(StoreConfig {
        block_tokens: BLOCK_TOKENS,
        budget_bytes: 13 << 30,
        max_nodes: 1024,
        policy: PolicyParams::default(),
    });
    let token = |session: i32, i: usize| -> i32 {
        if i < 4 * BLOCK_TOKENS { (i as i32 * 31) % 247_000 + 1 } else { ((i64::from(session) * 1_000_003 + i as i64 * 7919) % 247_000 + 1) as i32 }
    };
    let sessions = 12;
    let mut lengths = vec![8_192usize; sessions];
    let (mut match_us, mut policy_us) = (Vec::new(), Vec::new());
    let (mut reused, mut prompt_total) = (0usize, 0usize);
    for _round in 0..43 {
        for session in 0..sessions {
            let n = lengths[session];
            let prompt: Vec<i32> = (0..n).map(|i| token(session as i32, i)).collect();
            s.tick(n);
            let limit = n - 1;
            let started = std::time::Instant::now();
            let hit = s.longest_match(&prompt, limit);
            match_us.push(started.elapsed().as_secs_f64() * 1e6);
            let resume = hit.map_or(0, |m| m.tokens);
            match hit {
                Some(m) => s.record_hit(&m),
                None => s.record_miss(),
            }
            reused += resume;
            prompt_total += limit;
            let last_grid = limit / BLOCK_TOKENS * BLOCK_TOKENS;
            let started = std::time::Instant::now();
            let mut end = (resume / BLOCK_TOKENS + 1) * BLOCK_TOKENS;
            while end <= last_grid {
                if let Consider::Admit(c) = s.consider(&prompt[..end], end == last_grid, STATE_BYTES, BLOCK_BYTES) {
                    let blocks = c.missing.iter().map(|j| (*j, Payload(BLOCK_BYTES))).collect();
                    s.commit(c, &prompt[..end], Payload(STATE_BYTES), blocks).unwrap();
                }
                end += BLOCK_TOKENS;
            }
            policy_us.push(started.elapsed().as_secs_f64() * 1e6);
            assert!(s.bytes() <= s.config().budget_bytes);
            lengths[session] += 4_096;
        }
    }
    s.check_invariants();
    let longest = lengths.iter().max().copied().unwrap();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let max = |v: &[f64]| v.iter().cloned().fold(0.0, f64::max);
    eprintln!(
        "scale: {} requests, longest prompt {longest}; reuse {:.1}%; lookup mean {:.0} us max {:.0} us; policy per request mean {:.0} us max {:.0} us;              nodes {} blocks {} bytes {} MiB of {}; admitted {} rejected {} evicted {}",
        match_us.len(),
        100.0 * reused as f64 / prompt_total as f64,
        mean(&match_us), max(&match_us), mean(&policy_us), max(&policy_us),
        s.node_count(), s.block_count(), s.bytes() >> 20, s.config().budget_bytes >> 20,
        s.stats().admitted, s.stats().rejected, s.stats().evicted
    );
    assert!(longest >= 170_000);
    // the cache is smaller than the sum of the histories (12 x ~90k tokens on average = 15 GB of blocks alone): it must have chosen
    assert!(s.stats().evicted > 0 || s.stats().rejected > 0);
    // a lookup over a 180k-token prompt (hashing and comparing every token) is milliseconds even in a debug build
    assert!(max(&match_us) < 200_000.0, "{} us", max(&match_us));
    assert!(max(&policy_us) < 2_000_000.0, "{} us", max(&policy_us));
    // sessions keep resuming close to their frontier: the hit rate stays high
    assert!(reused as f64 / prompt_total as f64 > 0.5);
}
