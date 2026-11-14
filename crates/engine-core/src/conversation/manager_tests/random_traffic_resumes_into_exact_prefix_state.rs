//! Property test of the conversation manager: random conversation traffic always resumes into the exact prefix state.
//! Its own file because it carries the generators of the random world and the traffic.

use super::{MAX_CELLS, ReplayedRequest, RequestStart, Rng, TURN, World, chat, gen_tokens, options, world};

fn random_world(rng: &mut Rng) -> World {
    let mut o = options();
    o.prompt_cache = 2 + rng.below(4) as i64;
    o.prompt_cache_every = if rng.below(3) == 0 { 8 + rng.below(30) as i64 } else { 1_000_000 };
    o.conversation_cache_slots = 1 + rng.below(4) as usize;
    o.conversation_cache_bytes = if rng.below(5) == 0 { 0 } else { (200 + rng.below(600)) as usize * 1024 };
    o.reread_checkpoints = rng.below(7) == 0;
    world(o, rng.below(4) == 0)
}

fn new_conversation(rng: &mut Rng) -> Vec<i32> {
    let shared = rng.below(2) == 0;
    let mut c = chat(if shared { 1 } else { 2 + rng.below(3) as i32 }, 14 + rng.below(8) as usize, &[]);
    c.extend([TURN]);
    c.extend((0..(3 + rng.below(12)) as i32).map(|i| 300 + i + rng.below(3) as i32));
    c
}

/// Extend a previous request's history, rewrite its tail, or repeat it.
fn derived_conversation(rng: &mut Rng, convs: &[Vec<i32>]) -> Vec<i32> {
    let base = convs[rng.below(convs.len() as u64) as usize].clone();
    match rng.below(3) {
        0 => {
            let mut c = base;
            c.extend([TURN]);
            c.extend((0..(2 + rng.below(8)) as i32).map(|i| 700 + i));
            c
        }
        1 => {
            let cut = 1 + rng.below(base.len() as u64 - 1) as usize;
            let mut c = base[..cut].to_vec();
            c.extend((0..(2 + rng.below(8)) as i32).map(|i| 800 + i + rng.below(2) as i32));
            c
        }
        _ => base,
    }
}

fn next_prompt(rng: &mut Rng, convs: &[Vec<i32>]) -> Vec<i32> {
    let pick = rng.below(4);
    if convs.is_empty() || pick == 0 { new_conversation(rng) } else { derived_conversation(rng, convs) }
}

/// Index of the resume path a request took: live, checkpoint, parked live, parked checkpoint, empty.
fn resume_path(s: &RequestStart) -> usize {
    match (s.restored, s.resume, s.from_live) {
        (Some((_, true)), _, _) => 2,
        (Some((_, false)), _, _) => 3,
        (None, 0, _) => 4,
        (None, _, true) => 0,
        (None, _, false) => 1,
    }
}

/// Invariants of the chain and the cache.
fn assert_chain_and_cache(w: &World, ctx: &str) {
    let checks = w.mgr.checkpoints();
    assert!(checks.len() as i64 <= w.mgr.options().prompt_cache, "{ctx}: chain capacity");
    let mut previous = 0;
    for c in checks {
        assert!(c.ids.len() > previous || previous == 0, "{ctx}: chain strictly deepens");
        previous = c.ids.len();
    }
    assert!(w.mgr.cache().bytes() <= w.mgr.cache().budget() || w.mgr.cache().budget() == 0, "{ctx}: budget");
    assert!(w.mgr.cache().size() <= w.mgr.cache().slots().max(1), "{ctx}: slots");
}

/// What a random trace has covered so far.
#[derive(Default)]
struct Coverage {
    paths: [usize; 5],
    parks: usize,
}

/// Run one request of the trace; returns whether it produced a live session (None: skipped).
fn random_request(
    w: &mut World,
    rng: &mut Rng,
    convs: &mut Vec<Vec<i32>>,
    cov: &mut Coverage,
    (seed, step): (u64, i32),
) -> Option<bool> {
    let ids = next_prompt(rng, convs);
    if ids.len() < 3 || ids.len() + 12 > MAX_CELLS {
        return None;
    }
    let cvec = rng.below(9) != 0;
    let stop = (rng.below(8) == 0).then(|| rng.below(3) as usize);
    let generated = gen_tokens(step, 1 + rng.below(8) as usize);
    let ctx = format!("seed {seed} step {step}");
    let run =
        w.request(ReplayedRequest::new(&ids, &[], cvec), &generated, stop, 8).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    cov.paths[resume_path(&run.start)] += 1;
    cov.parks += w.mgr.take_events().iter().filter(|e| e.contains("parked ")).count();
    let live = !run.consumed.is_empty();
    if live {
        convs.push(run.consumed.clone());
        assert_eq!(w.mgr.live(), &run.consumed[..], "{ctx}");
    } else {
        assert!(!w.mgr.live_ok(), "{ctx}");
    }
    assert_chain_and_cache(w, &ctx);
    Some(live)
}

#[test]
fn random_conversation_traffic_always_resumes_into_the_exact_prefix_state() {
    // How the resumes were reached, so the trace is known to cover every path.
    let mut cov = Coverage::default();
    for seed in 1..=16u64 {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let mut w = random_world(&mut rng);
        // A few conversations that share (or not) a system prompt, each a list of turns.
        let mut convs: Vec<Vec<i32>> = Vec::new();
        let mut live_requests = 0;
        for step in 0..60 {
            if random_request(&mut w, &mut rng, &mut convs, &mut cov, (seed, step)) == Some(true) {
                live_requests += 1;
            }
        }
        assert!(live_requests > 10, "the trace exercised real requests");
    }
    let paths = cov.paths;
    assert!(paths.iter().all(|&n| n >= 5), "every resume path was exercised: {paths:?}");
    assert!(cov.parks >= 20, "parking was exercised: {}", cov.parks);
}
