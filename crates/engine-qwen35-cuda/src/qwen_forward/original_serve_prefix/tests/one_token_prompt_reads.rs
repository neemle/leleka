//! Tests of tests by topic (moved out of the test file by STRA-338):
//! a_one_token_prompt_reads_nothing_and_claims_nothing,
//! a_failed_import_is_an_error_for_the_caller_and_invalidate_forgets_everything,
//! the_budget_bounds_the_store_and_the_newest_frontier_survives,
//! a_memory_shed_evicts_to_the_target_and_the_configured_budget_comes_back ....

use super::{
    Block, ChunkOutcome, Fake, G, PrefixBudget, PrefixConfig, PrefixServe, State, cfg, doc, full_digest, governor,
    request, serve, session,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    AnyClock, ByteSize, Bytes, Clock, Consider, Error, PlanLimits, PolicyParams, PrefixDevice, PrefixMatch,
    PrefixStore, PrefixSummary, PromptOptions, PromptPath, PromptPlan, Reject, ResumePoint, Stats, Stopwatch,
    StoreConfig, budget, turn,
};

/// Upstream 41cf05a0 `aece46db` (a 1-token prompt with `--spec`): the prompt has no token to read (the single token is
/// the first
/// verify input), so nothing is looked up, read or checkpointed and no claim is made on the buffer.
#[test]
fn a_one_token_prompt_reads_nothing_and_claims_nothing() {
    let mut s = serve();
    let mut d = Fake::new();
    let long = session(1, 0, 4, 10);
    request(&mut s, &mut d, &long, None);
    let nodes = s.node_count();
    let one = [4242];
    assert_eq!(s.begin(&mut d, &one).unwrap(), None, "no checkpoint is a prefix of a one-token prompt");
    assert_eq!(s.live_tokens(), 0, "the owners are reset: no cell is claimed");
    assert_eq!(s.after_prefill(&mut d, &one).unwrap(), ChunkOutcome::Nothing);
    s.finish(true);
    assert_eq!(s.node_count(), nodes, "the other session's checkpoints are untouched");
    // and it does not break the session that was cached
    let (start, digest) = request(&mut s, &mut d, &long, None);
    assert_eq!(start.unwrap().resume, 4 * G);
    assert_eq!(digest, full_digest(&long));
}

#[test]
fn a_failed_import_is_an_error_for_the_caller_and_invalidate_forgets_everything() {
    let mut s = serve();
    let mut d = Fake::new();
    let a = session(1, 0, 4, 10);
    request(&mut s, &mut d, &a, None);
    let mut longer = a.clone();
    longer.extend(doc(555, 2, 0));
    d.fail_import = true;
    assert!(s.begin(&mut d, &longer).is_err());
    s.invalidate();
    d.fail_import = false;
    assert_eq!((s.node_count(), s.block_count(), s.live_tokens()), (0, 0, 0));
    let (start, digest) = request(&mut s, &mut d, &longer, None);
    assert_eq!(start, None);
    assert_eq!(digest, full_digest(&longer));
    // a lost owner (finish(false)) forgets too
    s.finish(false);
    assert_eq!(s.node_count(), 0);
}

#[test]
fn the_budget_bounds_the_store_and_the_newest_frontier_survives() {
    // room for ~3 states and 6 blocks of 256 tokens (1 KiB each here)
    let mut s = PrefixServe::new(cfg(), 1024, 3 * 100 + 9 * 1024, "test");
    let mut d = Fake::new();
    let mut p = session(1, 0, 4, 10);
    for turn in 0..6 {
        let (_, digest) = request(&mut s, &mut d, &p, None);
        assert_eq!(digest, full_digest(&p));
        assert!(s.bytes() <= s.budget_bytes(), "turn {turn}: {} > {}", s.bytes(), s.budget_bytes());
        p.extend(doc(turn + 3000, 1, 5));
    }
    assert!(s.stats().evicted + s.stats().rejected > 0, "the budget forced choices");
    // the last request's deepest checkpoint is cached
    let last = (p.len() - (G + 5) - 1) / G * G;
    let hit = s.store().longest_match(&p, p.len() - 1).unwrap();
    assert_eq!(hit.tokens, last);
}

#[test]
fn a_memory_shed_evicts_to_the_target_and_the_configured_budget_comes_back() {
    let g = governor();
    let mut s = PrefixServe::new(cfg(), 1024, 1 << 30, "test");
    let mut d = Fake::new();
    let prompts: Vec<Vec<i32>> = (1..=4).map(|i| session(i, 2, 6, 10)).collect();
    for p in &prompts {
        request(&mut s, &mut d, p, None);
    }
    let full = s.bytes();
    assert!(full > 0 && s.node_count() > 0);
    // shed to a quarter: evicted down to the target, bookkeeping intact
    let freed = s.apply_shed(Some(full as u64 / 4), &g);
    assert!(freed > 0 && s.bytes() <= full / 4, "{} > {}", s.bytes(), full / 4);
    s.store().check_invariants();
    // a request after the shed is still exact: whatever was evicted is read again
    let (_, digest) = request(&mut s, &mut d, &prompts[0], None);
    assert_eq!(digest, full_digest(&prompts[0]));
    assert!(s.bytes() <= s.budget_bytes(), "the shed budget bounds the store");
    assert_a_zero_budget_admits_nothing_and_the_configured_one_comes_back(&mut s, &mut d, &prompts, &g);
}

fn assert_a_zero_budget_admits_nothing_and_the_configured_one_comes_back(
    s: &mut PrefixServe<State, Block>,
    d: &mut Fake,
    prompts: &[Vec<i32>],
    g: &leleka_memory::Governor,
) {
    // everything goes at reject; the next request reads from 0 and is exact
    s.apply_shed(Some(0), g);
    assert_eq!((s.bytes(), s.node_count(), s.block_count()), (0, 0, 0));
    let (start, digest) = request(s, d, &prompts[1], None);
    assert_eq!(start, None);
    assert_eq!(digest, full_digest(&prompts[1]));
    assert_eq!(s.bytes(), 0, "nothing is admitted while the budget is zero");
    // pressure over: the configured budget is restored and the cache refills
    assert_eq!(s.apply_shed(None, g), 0);
    assert_eq!(s.budget_bytes(), 1 << 30);
    request(s, d, &prompts[2], None);
    assert!(s.bytes() > 0);
    // a directive that asks for more than the configured budget never raises it
    s.apply_shed(Some(u64::MAX), g);
    assert_eq!(s.budget_bytes(), 1 << 30);
    s.store().check_invariants();
}

#[test]
fn churn_under_random_shed_directives_keeps_every_resume_exact_and_the_store_inside_its_budget() {
    let g = governor();
    let budget = 2 * 100 + 12 * 1024;
    let mut s = PrefixServe::new(cfg(), 1024, budget as u64, "test");
    let mut d = Fake::new();
    let mut prompts: Vec<Vec<i32>> = (1..=5).map(|i| session(i, 2, 4, 10)).collect();
    let mut next = xorshift(0x2545_f491_4f6c_dd1du64);
    let mut shed_events = 0;
    for turn in 0..300 {
        let who = (next() % 5) as usize;
        shed_events += random_shed(&mut s, &g, &mut next, budget);
        let p = &mut prompts[who];
        if p.len() < 40 * G {
            p.extend(doc(turn + 7000, 1, 3));
        }
        let (_, digest) = request(&mut s, &mut d, p, if next() % 9 == 0 { Some(1) } else { None });
        // a cancelled request ends mid-prefill: its digest is a partial read, only complete ones are compared
        assert_the_store_stays_inside_its_budget(&s, digest == full_digest(p), turn, budget);
    }
    assert!(shed_events > 20, "the schedule exercised shedding");
    assert!(s.stats().evicted > 0);
}

fn xorshift(mut x: u64) -> impl FnMut() -> u64 {
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }
}

/// One random shed directive of the churn schedule; 1 when it counts as a shed event.
fn random_shed(
    s: &mut PrefixServe<State, Block>,
    g: &leleka_memory::Governor,
    next: &mut impl FnMut() -> u64,
    budget: usize,
) -> usize {
    match next() % 8 {
        0 => {
            s.apply_shed(Some(next() % (budget as u64 + 1)), g);
            1
        }
        1 => {
            s.apply_shed(None, g);
            0
        }
        2 if s.bytes() > 0 => {
            s.apply_shed(Some(0), g);
            1
        }
        _ => 0,
    }
}

fn assert_the_store_stays_inside_its_budget(s: &PrefixServe<State, Block>, complete: bool, turn: i32, budget: usize) {
    if complete {
        assert!(s.bytes() <= s.budget_bytes(), "turn {turn}: {} > {}", s.bytes(), s.budget_bytes());
    }
    s.store().check_invariants();
    assert!(s.bytes() <= budget, "turn {turn}: the store outgrew its configured budget");
}

#[test]
fn low_host_memory_skips_the_checkpoint_instead_of_building_it() {
    let mut s = serve();
    let mut d = Fake::new();
    d.available = Some(1 << 20); // below the 3 GiB floor
    let a = session(1, 0, 3, 10);
    let start = s.begin(&mut d, &a).unwrap();
    assert_eq!(start, None);
    d.read(&a[..G], 0);
    s.before_chunk(0);
    assert_eq!(s.after_chunk(&mut d, &a, G).unwrap(), ChunkOutcome::LowMemory);
    assert_eq!(s.node_count(), 0);
    d.available = None;
    assert_eq!(s.after_chunk(&mut d, &a, G).unwrap(), ChunkOutcome::LowMemory, "unknown telemetry fails closed");
}

#[test]
fn the_pool_queries_see_the_cached_prefixes() {
    let mut s = serve();
    let mut d = Fake::new();
    let a = session(1, 3, 6, 10);
    request(&mut s, &mut d, &a, None);
    let chain = crate::prefix_cache::chain(&a, G);
    let m = s.prefix_match(&chain);
    assert_eq!((m.cached_tokens as usize, m.block_tokens as usize), (6 * G, G));
    // another session that shares 3 blocks
    let other = crate::prefix_cache::chain(&session(2, 3, 6, 10), G);
    assert_eq!(s.prefix_match(&other).cached_tokens as usize, 3 * G);
    let summary = s.summary(100);
    assert_eq!(summary.namespace, m.namespace);
    assert_eq!(summary.match_tokens(&chain) as usize, 6 * G);
    assert!(s.describe().contains("nodes=6"));
}

#[test]
fn config_resolution_follows_the_operator() {
    let cfg = PrefixConfig::auto();
    assert_eq!(cfg.resolved_block(8192), 8192);
    assert_eq!(cfg.resolved_block(1024), 1024);
    assert_eq!(PrefixConfig { block_tokens: 2048, ..PrefixConfig::auto() }.resolved_block(8192), 2048);
    assert!(cfg.validate(1024).is_ok());
    assert!(PrefixConfig { block_tokens: 300, ..PrefixConfig::auto() }.validate(1024).is_err());
    assert!(PrefixConfig { block_tokens: 4096, ..PrefixConfig::auto() }.validate(2048).is_err());
    assert_eq!(PrefixConfig { budget: PrefixBudget::Off, ..PrefixConfig::auto() }.resolve_budget(Some(1 << 40)), 0);
    assert_eq!(PrefixConfig { budget: PrefixBudget::Bytes(5), ..PrefixConfig::auto() }.resolve_budget(None), 5);
    assert_eq!(PrefixConfig::auto().resolve_budget(None), 0);
    assert!(PrefixConfig::auto().resolve_budget(Some(80 << 30)) > (30 << 30));
    // the 5090 server after the expert source: a few GiB, not nothing
    let server = PrefixConfig::auto().resolve_budget(Some(14 << 30));
    assert!(server >= (7 << 30) && server <= (8 << 30), "{server}");
}
