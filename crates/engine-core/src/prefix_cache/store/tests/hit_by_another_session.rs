//! Tests of tests by topic (moved out of the test file by STRA-338):
//! a_hit_by_another_session_makes_a_shared_root_outlive_private_leaves,
//! thinning_a_chain_keeps_the_deepest_node_and_the_blocks_it_needs,
//! the_budget_is_enforced_again_when_the_real_payload_is_bigger_than_the_estimate,
//! commit_refuses_blocks_that_are_not_the_candidates ....

use super::{
    BLOCK, Consider, G, Payload, PolicyParams, PrefixStore, Reject, STATE, StoreConfig, chain, put, store, tokens,
};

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

const SCALE_BLOCK_TOKENS: usize = 2048;
const SCALE_STATE_BYTES: usize = 127 << 20;
const SCALE_BLOCK_BYTES: usize = 29 << 20;

fn scale_token(session: i32, i: usize) -> i32 {
    if i < 4 * SCALE_BLOCK_TOKENS {
        (i as i32 * 31) % 247_000 + 1
    } else {
        ((i64::from(session) * 1_000_003 + i as i64 * 7919) % 247_000 + 1) as i32
    }
}

fn scale_mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn scale_max(v: &[f64]) -> f64 {
    v.iter().cloned().fold(0.0, f64::max)
}

/// The state of the scale simulation: the store, each session's history length and the measurements.
struct ScaleRun {
    s: PrefixStore<Payload, Payload>,
    lengths: Vec<usize>,
    match_us: Vec<f64>,
    policy_us: Vec<f64>,
    reused: usize,
    prompt_total: usize,
}

impl ScaleRun {
    fn new(sessions: usize) -> Self {
        let s = PrefixStore::<Payload, Payload>::new(StoreConfig {
            block_tokens: SCALE_BLOCK_TOKENS,
            budget_bytes: 13 << 30,
            max_nodes: 1024,
            policy: PolicyParams::default(),
        });
        Self {
            s,
            lengths: vec![8_192usize; sessions],
            match_us: Vec::new(),
            policy_us: Vec::new(),
            reused: 0,
            prompt_total: 0,
        }
    }

    /// One request of `session`: the lookup, the hit/miss record, then the admission of its grid points.
    fn request(&mut self, session: usize) {
        let n = self.lengths[session];
        let prompt: Vec<i32> = (0..n).map(|i| scale_token(session as i32, i)).collect();
        self.s.tick(n);
        let limit = n - 1;
        let started = std::time::Instant::now();
        let hit = self.s.longest_match(&prompt, limit);
        self.match_us.push(started.elapsed().as_secs_f64() * 1e6);
        let resume = hit.map_or(0, |m| m.tokens);
        match hit {
            Some(m) => self.s.record_hit(&m),
            None => self.s.record_miss(),
        }
        self.reused += resume;
        self.prompt_total += limit;
        self.admit_grid_points(&prompt, limit, resume);
        assert!(self.s.bytes() <= self.s.config().budget_bytes);
        self.lengths[session] += 4_096;
    }

    fn admit_grid_points(&mut self, prompt: &[i32], limit: usize, resume: usize) {
        let last_grid = limit / SCALE_BLOCK_TOKENS * SCALE_BLOCK_TOKENS;
        let started = std::time::Instant::now();
        let mut end = (resume / SCALE_BLOCK_TOKENS + 1) * SCALE_BLOCK_TOKENS;
        while end <= last_grid {
            let consider = self.s.consider(&prompt[..end], end == last_grid, SCALE_STATE_BYTES, SCALE_BLOCK_BYTES);
            if let Consider::Admit(c) = consider {
                let blocks = c.missing.iter().map(|j| (*j, Payload(SCALE_BLOCK_BYTES))).collect();
                self.s.commit(c, &prompt[..end], Payload(SCALE_STATE_BYTES), blocks).unwrap();
            }
            end += SCALE_BLOCK_TOKENS;
        }
        self.policy_us.push(started.elapsed().as_secs_f64() * 1e6);
    }

    fn report(&self, longest: usize) {
        let s = &self.s;
        eprintln!(
            concat!(
                "scale: {} requests, longest prompt {longest}; reuse {:.1}%; lookup mean {:.0} us max {:.0} us; ",
                "policy per request mean {:.0} us max {:.0} us;              ",
                "nodes {} blocks {} bytes {} MiB of {}; admitted {} rejected {} evicted {}"
            ),
            self.match_us.len(),
            100.0 * self.reused as f64 / self.prompt_total as f64,
            scale_mean(&self.match_us),
            scale_max(&self.match_us),
            scale_mean(&self.policy_us),
            scale_max(&self.policy_us),
            s.node_count(),
            s.block_count(),
            s.bytes() >> 20,
            s.config().budget_bytes >> 20,
            s.stats().admitted,
            s.stats().rejected,
            s.stats().evicted,
            longest = longest
        );
    }
}

/// The pool at the production size, model-free: 12 agent sessions behind one runtime, an 8k shared system prompt,
/// histories growing by 4k tokens per request up to 180k, interleaved round robin, 2048-token blocks, the sizes a real
/// node and block have (127 MB of state, 29 MB per block) against a 13 GB budget. Checks the budget, the hit rate, the
/// cost of the policy and of a lookup over a 180k-token prompt.
#[test]
#[ignore = "scale simulation, seconds in release: cargo test --release -p leleka-runtime --lib -- \
          --ignored twelve_sessions"]
fn twelve_sessions_growing_to_180k_tokens_stay_inside_the_budget_and_the_lookup_stays_fast() {
    let sessions = 12;
    let mut run = ScaleRun::new(sessions);
    for _round in 0..43 {
        for session in 0..sessions {
            run.request(session);
        }
    }
    run.s.check_invariants();
    let longest = run.lengths.iter().max().copied().unwrap();
    run.report(longest);
    assert!(longest >= 170_000);
    let s = &run.s;
    // the cache is smaller than the sum of the histories (12 x ~90k tokens on average = 15 GB of blocks alone): it must
    // have chosen
    assert!(s.stats().evicted > 0 || s.stats().rejected > 0);
    // a lookup over a 180k-token prompt (hashing and comparing every token) is milliseconds even in a debug build
    assert!(scale_max(&run.match_us) < 200_000.0, "{} us", scale_max(&run.match_us));
    assert!(scale_max(&run.policy_us) < 2_000_000.0, "{} us", scale_max(&run.policy_us));
    // sessions keep resuming close to their frontier: the hit rate stays high
    assert!(run.reused as f64 / run.prompt_total as f64 > 0.5);
}
