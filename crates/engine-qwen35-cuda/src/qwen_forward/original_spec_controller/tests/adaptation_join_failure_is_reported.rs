//! Tests of tests by topic (moved out of the test file by STRA-338):
//! adaptation_join_failure_is_reported_even_after_a_good_draft,
//! finish_round_refuses_a_receipt_from_another_controller, a_request_cannot_restart_while_a_draft_is_pending,
//! policy_and_adaptive_cadence_survive_across_requests ....

use super::{
    DraftPick, DraftPreparation, DraftSampling, Error, Fake, FirstSeedPoint, OriginalFirstDraftEngine,
    OriginalSpecController, Result, SpecConfig, SpecError, SpecWindow, VOCAB, begin, config, drive, expected, next,
    prompt,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    AdaptiveConfig, AdaptivePolicy, Choice, DraftBatch, DraftPlan, DraftPolicy, MAX_T, Offer, Origin,
    OriginalDraftEngine, OriginalSpecEngine, PrefixMemo, Rc, RoundFacts, SpecStats, SuffixDrafter, TargetSeedRow,
    VerifiedWindow,
};

#[test]
fn adaptation_join_failure_is_reported_even_after_a_good_draft() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    let round = c.verify_commit(&mut e, &mut || false).unwrap().unwrap();
    e.fail = Some(("join_adaptation", Error::CudaExecution));
    assert_eq!(
        c.finish_round(&mut e, round, || 1.0, &mut || false).err(),
        Some(SpecError::Forward(Error::CudaExecution))
    );
    assert_eq!(e.count("drain_verified"), 1);
    assert!(c.is_failed());
}

#[test]
fn finish_round_refuses_a_receipt_from_another_controller() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    let mut a = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    let mut b = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut a, &p, 8, &[]);
    begin(&mut b, &p, 8, &[]);
    let round = a.verify_commit(&mut e, &mut || false).unwrap().unwrap();
    assert_eq!(
        b.finish_round(&mut e, round, || 1.0, &mut || false).err(),
        Some(SpecError::Forward(Error::IdentityMismatch))
    );
    // the receipt was still drained and joined
    assert_eq!((e.count("join_adaptation"), e.count("drain_verified")), (1, 1));
}

#[test]
fn a_request_cannot_restart_while_a_draft_is_pending() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    let round = c.verify_commit(&mut e, &mut || false).unwrap().unwrap();
    assert_eq!(c.verify_commit(&mut e, &mut || false).err(), Some(SpecError::Forward(Error::IdentityMismatch)));
    assert_eq!(c.finish_request(&mut e), Err(Error::IdentityMismatch));
    c.finish_round(&mut e, round, || 1.0, &mut || false).unwrap();
    c.finish_request(&mut e).unwrap();
}

#[test]
fn policy_and_adaptive_cadence_survive_across_requests() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 6, &[]);
    drive(&mut c, &mut e, &mut || false).unwrap();
    c.finish_request(&mut e).unwrap();
    let rounds_first = e.count("begin_adaptation");
    let mut e2 = Fake::new(&p[..4]);
    begin(&mut c, &p, 6, &[]);
    drive(&mut c, &mut e2, &mut || false).unwrap();
    // the adaptive round numbers keep counting (Original `rounds`), the engine sees them
    assert!(rounds_first > 0 && e2.count("begin_adaptation") > 0);
    // the first window of a new request is again T=1: one input row committed
    assert_eq!(e2.committed.len(), 4 + 1 + 4 + 4, "windows of 1, 4, 4 input rows for max_new=6");
}

/// The fake model's orbit is a cycle: repeated, it makes the prompt of the suffix index.
fn cyclic_prompt() -> Vec<i32> {
    let mut x = 11;
    let mut seq = vec![x];
    let mut seen = std::collections::HashMap::new();
    let cycle = loop {
        if let Some(&at) = seen.get(&x) {
            break seq[at..seq.len() - 1].to_vec();
        }
        seen.insert(x, seq.len() - 1);
        x = next(x);
        seq.push(x);
    };
    assert!(cycle.len() >= 3);
    let mut seq = Vec::new();
    while seq.len() < 1200 {
        seq.extend_from_slice(&cycle);
    }
    seq
}

#[test]
fn suffix_lookup_takes_a_longer_window_when_it_agrees_with_the_first_draft() {
    // the fake model's orbit is a cycle: the suffix index proposes the continuation the MTP also drafts
    let prompt = cyclic_prompt();
    let mut e = Fake::new(&prompt[..prompt.len() - 1]);
    let mut c = OriginalSpecController::new(config(8, 2, 3)).unwrap();
    begin(&mut c, &prompt, 40, &[]);
    let mut windows = Vec::new();
    while let Some(round) = c.verify_commit(&mut e, &mut || false).unwrap() {
        windows.push((round.offered() + 1, round.used_lookup()));
        c.finish_round(&mut e, round, || 1.0, &mut || false).unwrap();
    }
    // first window T=1; a lookup then widens the window beyond the MTP's T=2
    assert_eq!(windows[0], (1, false));
    assert!(windows.iter().skip(1).any(|&(t, lookup)| lookup && t > 2), "{windows:?}");
}

/// The prompt and its greedy continuation every shape of the output-invariance test is compared with.
struct Greedy {
    p: Vec<i32>,
    full: Vec<i32>,
}

/// One cell of the output-invariance matrix.
#[derive(Clone, Copy)]
struct Shape {
    max_t: usize,
    mtp: usize,
    suffix: usize,
    bad: Option<usize>,
    pr: [f32; 8],
    min_p: f32,
    max_new: usize,
    eos_at: Option<usize>,
}

fn check_shape(g: &Greedy, shape: Shape) {
    let Shape { max_t, mtp, suffix, bad, pr, min_p, max_new, eos_at } = shape;
    let eos: Vec<i32> = eos_at.map(|i| g.full[i]).into_iter().collect();
    let mut e = Fake::new(&g.p[..g.p.len() - 1]);
    e.bad_draft = bad;
    e.probs = pr.to_vec();
    let mut c = OriginalSpecController::new(
        SpecConfig::new(SpecWindow { max_t: max_t, mtp_max_t: mtp }, 4096, VOCAB, suffix, false).unwrap(),
    )
    .unwrap();
    c.begin_request(&g.p, max_new, min_p, &eos).unwrap();
    let out = drive(&mut c, &mut e, &mut || false).unwrap();
    c.finish_request(&mut e).unwrap();
    let mut want = g.full[..max_new].to_vec();
    if let Some(i) = eos_at {
        if i < max_new {
            want.truncate(i + 1);
        }
    }
    let ctx = format!(
        "max_t {max_t} mtp {mtp} suffix {suffix} bad {bad:?} probs {:?} min_p {min_p} max_new {max_new} \
         eos {eos_at:?}",
        &pr[..3]
    );
    assert_greedy_run(&mut c, &e, (out, want), &ctx);
}

fn assert_greedy_run(c: &mut OriginalSpecController, e: &Fake, (out, want): (Vec<i32>, Vec<i32>), ctx: &str) {
    assert_eq!(out, want, "{ctx}");
    assert_eq!(c.consumed().unwrap(), e.committed.as_slice(), "{ctx}");
    assert_eq!(e.count("begin_adaptation"), e.count("join_adaptation"), "{ctx}");
    assert_eq!(e.count("drain_verified"), e.count("verify"), "{ctx}");
    assert_eq!(e.count("drain_draft"), e.count("seed"), "{ctx}");
    assert_eq!(e.count("restore_target") + e.count("restore_draft"), 0, "{ctx}");
}

fn check_stop_rules(g: &Greedy, base: Shape) {
    for min_p in [0.0f32, 0.5] {
        for max_new in [0usize, 1, 3, 17] {
            for eos_at in [None, Some(2usize), Some(9)] {
                check_shape(g, Shape { min_p, max_new, eos_at, ..base });
            }
        }
    }
}

fn check_noise(g: &Greedy, base: Shape) {
    let noisy = [None, Some(0), Some(1), Some(2), Some(5)];
    let probs: [[f32; 8]; 3] = [[0.9; 8], [0.9, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9], [0.02; 8]];
    for bad in noisy {
        for pr in probs {
            check_stop_rules(g, Shape { bad, pr, ..base });
        }
    }
}

#[test]
fn output_is_the_greedy_text_for_every_window_shape_noise_and_stop_rule() {
    // Output invariance: whatever the window sizes, the draft noise, the confidence floor, the suffix
    // lookup, EOS and max_new do, the emitted tokens are the greedy continuation (cut at the first EOS or
    // max_new) and the session ends up holding exactly the consumed tokens.
    let p = prompt(40);
    let full = expected(&p, 64);
    let g = Greedy { p, full };
    let base = Shape { max_t: 0, mtp: 0, suffix: 0, bad: None, pr: [0.9; 8], min_p: 0.0, max_new: 0, eos_at: None };
    for max_t in 1..=8usize {
        for mtp in [0usize, 1, 2, max_t, 9] {
            for suffix in [0usize, 3] {
                check_noise(&g, Shape { max_t, mtp, suffix, ..base });
            }
        }
    }
}

struct First {
    log: Vec<&'static str>,
    fail: bool,
}

impl OriginalFirstDraftEngine<u8> for First {
    fn replay_first_seed_kv(&mut self, _: &u8, t: usize, cell: i64, token: i32) -> Result<()> {
        self.log.push("replay");
        assert_eq!((t, cell, token), (4, 9, 5));
        Ok(())
    }
    fn full_first_seed(&mut self, _: &u8, _cell: i64, token: i32, _c: bool) -> Result<DraftPick> {
        self.log.push("seed");
        if self.fail {
            return Err(Error::CudaExecution);
        }
        Ok(DraftPick { token: next(token), probability: 0.9 })
    }
    fn first_chain_step(&mut self, _cell: i64, _j: usize, prev: i32, _c: bool) -> Result<DraftPick> {
        self.log.push("chain");
        Ok(DraftPick { token: next(prev), probability: 0.9 })
    }
    fn drain_first_seed(&mut self) -> Result<()> {
        self.log.push("drain");
        Ok(())
    }
}

#[test]
fn draft_first_entry_is_a_separate_literal_path_and_drains() {
    let prep = DraftPreparation::new(4, 3, VOCAB).unwrap();
    let (point, sampling) = (FirstSeedPoint { cell: 9, token: 5 }, DraftSampling { min_p: 0.0, coupled: false });
    let mut f = First { log: Vec::new(), fail: false };
    let b = prep.from_committed_seed(&mut f, &0u8, point, sampling).unwrap();
    assert_eq!(b.produced(), 3);
    assert_eq!(f.log, ["replay", "seed", "chain", "chain", "drain"]);
    let mut f = First { log: Vec::new(), fail: true };
    assert_eq!(prep.from_committed_seed(&mut f, &0u8, point, sampling).err(), Some(Error::CudaExecution));
    assert_eq!(f.log.last(), Some(&"drain"));
}
