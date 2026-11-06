//! Tests of manager_tests by topic (moved out of the test file by STRA-338): random_conversation_traffic_always_resumes_into_the_exact_prefix_state.

#[allow(unused_imports)]
use super::*;


#[test]
fn random_conversation_traffic_always_resumes_into_the_exact_prefix_state() {
    // How the resumes were reached, so the trace is known to cover every path.
    let mut paths = [0usize; 5]; // live, checkpoint, parked live, parked checkpoint, empty
    let mut parks = 0usize;
    for seed in 1..=16u64 {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let mut o = options();
        o.prompt_cache = 2 + rng.below(4) as i64;
        o.prompt_cache_every = if rng.below(3) == 0 {
            8 + rng.below(30) as i64
        } else {
            1_000_000
        };
        o.conversation_cache_slots = 1 + rng.below(4) as usize;
        o.conversation_cache_bytes = if rng.below(5) == 0 {
            0
        } else {
            (200 + rng.below(600)) as usize * 1024
        };
        o.reread_checkpoints = rng.below(7) == 0;
        let mut w = world(o, rng.below(4) == 0);
        // A few conversations that share (or not) a system prompt, each a list of turns.
        let mut convs: Vec<Vec<i32>> = Vec::new();
        let mut live_requests = 0;
        for step in 0..60 {
            let pick = rng.below(4);
            let ids: Vec<i32> = if convs.is_empty() || pick == 0 {
                let shared = rng.below(2) == 0;
                let mut c = chat(
                    if shared { 1 } else { 2 + rng.below(3) as i32 },
                    14 + rng.below(8) as usize,
                    &[],
                );
                c.extend([TURN]);
                c.extend((0..(3 + rng.below(12)) as i32).map(|i| 300 + i + rng.below(3) as i32));
                c
            } else {
                // Extend a previous request's history, rewrite its tail, or repeat it.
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
                        c.extend(
                            (0..(2 + rng.below(8)) as i32).map(|i| 800 + i + rng.below(2) as i32),
                        );
                        c
                    }
                    _ => base,
                }
            };
            if ids.len() < 3 || ids.len() + 12 > MAX_CELLS {
                continue;
            }
            let cvec = rng.below(9) != 0;
            let stop = (rng.below(8) == 0).then(|| rng.below(3) as usize);
            let generated = gen_tokens(step, 1 + rng.below(8) as usize);
            let ctx = format!("seed {seed} step {step}");
            let run = w
                .request(&ids, &[], cvec, &generated, stop, 8)
                .unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let s = &run.start;
            let path = match (s.restored, s.resume, s.from_live) {
                (Some((_, true)), _, _) => 2,
                (Some((_, false)), _, _) => 3,
                (None, 0, _) => 4,
                (None, _, true) => 0,
                (None, _, false) => 1,
            };
            paths[path] += 1;
            parks += w
                .mgr
                .take_events()
                .iter()
                .filter(|e| e.contains("parked "))
                .count();
            if run.consumed.is_empty() {
                assert!(!w.mgr.live_ok(), "{ctx}");
            } else {
                live_requests += 1;
                convs.push(run.consumed.clone());
                assert_eq!(w.mgr.live(), &run.consumed[..], "{ctx}");
            }
            // Invariants of the chain and the cache.
            let checks = w.mgr.checkpoints();
            assert!(
                checks.len() as i64 <= w.mgr.options().prompt_cache,
                "{ctx}: chain capacity"
            );
            let mut previous = 0;
            for c in checks {
                assert!(
                    c.ids.len() > previous || previous == 0,
                    "{ctx}: chain strictly deepens"
                );
                previous = c.ids.len();
            }
            assert!(
                w.mgr.cache().bytes() <= w.mgr.cache().budget() || w.mgr.cache().budget() == 0,
                "{ctx}: budget"
            );
            assert!(
                w.mgr.cache().size() <= w.mgr.cache().slots().max(1),
                "{ctx}: slots"
            );
        }
        assert!(live_requests > 10, "the trace exercised real requests");
    }
    assert!(
        paths.iter().all(|&n| n >= 5),
        "every resume path was exercised: {paths:?}"
    );
    assert!(parks >= 20, "parking was exercised: {parks}");
}
