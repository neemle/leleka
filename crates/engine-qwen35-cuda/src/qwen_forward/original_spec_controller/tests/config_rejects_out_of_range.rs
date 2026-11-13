//! Tests of tests by topic (moved out of the test file by STRA-338):
//! config_rejects_out_of_range_and_mtp_zero_means_max_t, host_budget_is_checked_and_grows_with_the_request,
//! begin_request_validates_tokens_and_rejects_a_live_request,
//! the_adaptive_window_emits_the_same_text_as_a_fixed_one_under_any_drafter ....

use super::{
    EndRunSetup, Error, Fake, NanGuard, OriginalSpecController, SpecConfig, SpecWindow, VOCAB, begin, config, drive,
    expected, prompt, run_to_the_end,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    AdaptiveConfig, AdaptivePolicy, Choice, DraftBatch, DraftPick, DraftPlan, DraftPolicy, DraftPreparation,
    DraftSampling, FirstSeedPoint, MAX_T, Offer, Origin, OriginalDraftEngine, OriginalFirstDraftEngine,
    OriginalSpecEngine, PrefixMemo, Rc, Result, RoundFacts, SpecStats, SuffixDrafter, TargetSeedRow, VerifiedWindow,
};

#[test]
fn config_rejects_out_of_range_and_mtp_zero_means_max_t() {
    assert!(SpecConfig::new(SpecWindow { max_t: 0, mtp_max_t: 0 }, 4096, VOCAB, 0, false).is_err());
    assert!(SpecConfig::new(SpecWindow { max_t: 9, mtp_max_t: 0 }, 4096, VOCAB, 0, false).is_err());
    assert!(SpecConfig::new(SpecWindow { max_t: 4, mtp_max_t: 0 }, 0, VOCAB, 0, false).is_err());
    assert!(SpecConfig::new(SpecWindow { max_t: 4, mtp_max_t: 0 }, 262145, VOCAB, 0, false).is_err());
    assert!(SpecConfig::new(SpecWindow { max_t: 4, mtp_max_t: 0 }, 4096, 0, 0, false).is_err());
    assert_eq!(SpecConfig::new(SpecWindow { max_t: 4, mtp_max_t: 0 }, 4096, VOCAB, 0, false).unwrap().mtp_t, 4);
    assert_eq!(SpecConfig::new(SpecWindow { max_t: 4, mtp_max_t: 9 }, 4096, VOCAB, 0, false).unwrap().mtp_t, 4);
    assert_eq!(SpecConfig::new(SpecWindow { max_t: 4, mtp_max_t: 2 }, 4096, VOCAB, 0, false).unwrap().mtp_t, 2);
}

#[test]
fn host_budget_is_checked_and_grows_with_the_request() {
    let c = config(4, 4, 0);
    let a = OriginalSpecController::planned_host_bytes(&c, 10, 10, 1).unwrap();
    let b = OriginalSpecController::planned_host_bytes(&c, 100, 10, 1).unwrap();
    assert!(b > a);
    assert!(OriginalSpecController::planned_host_bytes(&c, 0, 10, 1).is_err());
    assert!(OriginalSpecController::planned_host_bytes(&c, 5000, 10, 1).is_err());
    assert!(OriginalSpecController::planned_host_bytes(&c, 10, usize::MAX, 1).is_err());
}

#[test]
fn begin_request_validates_tokens_and_rejects_a_live_request() {
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    assert_eq!(c.begin_request(&[], 4, 0.0, &[]), Err(Error::InvalidDimension));
    assert_eq!(c.begin_request(&[1, 2000], 4, 0.0, &[]), Err(Error::InvalidToken));
    assert_eq!(c.begin_request(&[1, 2], 4, f32::NAN, &[]), Err(Error::InvalidDimension));
    assert_eq!(c.begin_request(&[1, 2], 4, 0.0, &[VOCAB as i32]), Err(Error::InvalidToken));
    begin(&mut c, &[1, 2, 3], 4, &[]);
    // the final prompt token is the first verify input, not yet consumed
    assert_eq!(c.consumed().unwrap(), &[1, 2]);
    assert_eq!(c.begin_request(&[1], 4, 0.0, &[]), Err(Error::IdentityMismatch));
}

#[test]
fn the_adaptive_window_emits_the_same_text_as_a_fixed_one_under_any_drafter() {
    use super::super::super::original_spec_adaptive::AdaptiveConfig;
    for bad in [None, Some(0), Some(1), Some(3)] {
        for probs in [vec![0.95; 8], vec![0.3; 8], vec![0.9, 0.8, 0.6, 0.5, 0.4, 0.9, 0.9, 0.9]] {
            for suffix in [0usize, 3] {
                let p = prompt(6);
                let mut e = Fake::new(&p[..5]);
                e.bad_draft = bad;
                e.probs = probs.clone();
                let mut c =
                    OriginalSpecController::new(config(6, 6, suffix).with_adaptive(Some(AdaptiveConfig::new(6, 5))))
                        .unwrap();
                begin(&mut c, &p, 70, &[]);
                let out = drive(&mut c, &mut e, &mut || false).unwrap();
                c.finish_request(&mut e).unwrap();
                assert_eq!(out, expected(&p, 70), "bad {bad:?} probs {probs:?} suffix {suffix}");
                let stats = c.take_stats();
                assert!(stats.rounds >= 2 && stats.tokens as usize >= stats.rounds as usize, "{}", stats.line());
                assert!(c.adaptive().is_some_and(|a| a.rounds() >= stats.rounds - 1));
            }
        }
    }
}

#[test]
fn the_adaptive_window_learns_to_verify_wide_when_the_drafter_is_perfect() {
    use super::super::super::original_spec_adaptive::AdaptiveConfig;
    let p = prompt(6);
    let mut e = Fake::new(&p[..5]);
    let mut c = OriginalSpecController::new(config(6, 6, 0).with_adaptive(Some(AdaptiveConfig::new(6, 5)))).unwrap();
    begin(&mut c, &p, 200, &[]);
    let mut widths = Vec::new();
    while let Some(round) = c.verify_commit(&mut e, &mut || false).unwrap() {
        widths.push(round.offered() + 1);
        // a wider window costs a little more in this fake clock
        let ms = 30.0 + 1.0 * (round.offered() as f64);
        c.finish_round(&mut e, round, move || ms, &mut || false).unwrap();
    }
    c.finish_request(&mut e).unwrap();
    let tail = &widths[widths.len() - 8..];
    assert!(tail.iter().all(|&t| t >= 5), "{widths:?}");
}

#[test]
fn perfect_drafter_accepts_whole_windows_and_emits_greedy_text() {
    let p = prompt(6);
    let mut e = Fake::new(&p[..5]);
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 12, &[]);
    let out = drive(&mut c, &mut e, &mut || false).unwrap();
    c.finish_request(&mut e).unwrap();
    assert_eq!(out, expected(&p, 12));
    assert!(c.finished());
    // first window is T=1 (nothing drafted yet); later windows verify 3 drafts + the input
    assert_eq!(e.committed.len(), 5 + 1 + 4 + 4 + 4, "windows commit input rows: 1 then 4 each");
    assert_eq!(e.count("verify"), 1 + (12 - 1 + 3) / 4);
    assert_eq!(e.count("wait_commit"), 1);
    // each committed round took a target AND a draft checkpoint restore-free path
    assert_eq!(e.count("restore_target") + e.count("restore_draft"), 0);
    assert_eq!(e.count("begin_adaptation"), e.count("join_adaptation"));
    assert_eq!(e.count("drain_verified"), e.count("verify"));
    assert_eq!(e.count("drain_draft"), e.count("seed"));
}

#[test]
fn rejected_draft_commits_only_the_accepted_prefix() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    e.bad_draft = Some(1); // the second draft token is wrong
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 9, &[]);
    let r1 = c.verify_commit(&mut e, &mut || false).unwrap().unwrap();
    assert_eq!((r1.offered(), r1.accepted(), r1.committed_input_rows()), (0, 0, 1));
    c.finish_round(&mut e, r1, || 1.0, &mut || false).unwrap();
    let r2 = c.verify_commit(&mut e, &mut || false).unwrap().unwrap();
    // inputs: x, d0 (right), d1 (wrong), d2 -> one draft accepted
    assert_eq!((r2.offered(), r2.accepted(), r2.committed_input_rows()), (3, 1, 2));
    assert_eq!(r2.tokens().len(), 2);
    assert!(!r2.used_lookup());
    c.finish_round(&mut e, r2, || 1.0, &mut || false).unwrap();
    // after any prefix the session holds exactly the consumed tokens
    assert_eq!(c.consumed().unwrap(), e.committed.as_slice());
}

#[test]
fn min_p_shrinks_the_window_and_the_draft_chain() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    e.probs = vec![0.9, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9];
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    c.begin_request(&p, 20, 0.5, &[]).unwrap();
    let r1 = c.verify_commit(&mut e, &mut || false).unwrap().unwrap();
    c.finish_round(&mut e, r1, || 1.0, &mut || false).unwrap();
    // the chain stopped after draft 1 (0.1 < min_p): seed + one chain step only
    assert_eq!(e.drafted, 2);
    let r2 = c.verify_commit(&mut e, &mut || false).unwrap().unwrap();
    // draft 0 passes min_p, draft 1 does not: T = 2
    assert_eq!(r2.offered(), 1);
    c.finish_round(&mut e, r2, || 1.0, &mut || false).unwrap();
}

#[test]
fn eos_stops_emission_skips_drafting_and_keeps_the_commit() {
    let p = prompt(5);
    let want = expected(&p, 12);
    let eos = want[5];
    let mut e = Fake::new(&p[..4]);
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 30, &[eos]);
    let out = drive(&mut c, &mut e, &mut || false).unwrap();
    assert_eq!(out, want[..6].to_vec());
    assert!(c.finished());
    let before = e.count("seed");
    // last round hit EOS: no draft was prepared for it
    assert!(e.count("verify") >= 2 && before < e.count("verify"));
    assert_eq!(e.count("begin_adaptation"), e.count("join_adaptation"));
    assert_eq!(e.count("drain_verified"), e.count("verify"));
}

#[test]
fn max_new_ends_inside_a_window_without_overshooting_output() {
    let p = prompt(4);
    let mut e = Fake::new(&p[..3]);
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 2, &[]);
    let out = drive(&mut c, &mut e, &mut || false).unwrap();
    assert_eq!(out.len(), 2);
    // zero new tokens means no work at all
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 0, &[]);
    assert!(c.finished());
    assert!(c.verify_commit(&mut e, &mut || false).unwrap().is_none());
}

#[test]
fn a_window_near_the_context_end_takes_only_the_rows_that_fit() {
    let p = prompt(4);
    let mut e = Fake::new(&p[..3]);
    let mut cfg = SpecConfig::new(SpecWindow { max_t: 4, mtp_max_t: 4 }, 6, VOCAB, 0, false).unwrap();
    cfg.max_context = 6;
    let mut c = OriginalSpecController::new(cfg).unwrap();
    begin(&mut c, &p, 100, &[]);
    let out = drive(&mut c, &mut e, &mut || false).unwrap();
    // position 3: T=1; position 4: T=4 does not fit (4 + 4 > 6), so the window shrinks to the 2 rows left, not to
    // "length"
    assert!(c.finished());
    assert_eq!(e.committed.len(), 6, "every cell of the context is used");
    assert_eq!(out, expected(&p, 3), "the tokens of rows 3, 4 and 5 are all emitted");
    assert!(e.max_end <= 6, "no row or draft past the context: {}", e.max_end);
}

#[test]
fn spec_windows_and_drafts_never_pass_max_context_at_any_distance_from_the_end() {
    // every distance k of the first window from the end, every window shape: fixed, min_p, suffix lookup, adaptive
    for max_t in [2usize, 4, 6, 8] {
        for k in 1..=(max_t as i64 + 3) {
            for (suffix, min_p, adaptive) in
                [(0usize, 0.0f32, false), (3, 0.0, false), (0, 0.5, false), (3, 0.5, true), (0, 0.0, true)]
            {
                let prompt_len = 10usize;
                let max_context = prompt_len as i64 - 1 + k;
                let setup = EndRunSetup { max_t, mtp: max_t, suffix, adaptive };
                let (e, out, c) = run_to_the_end(max_context, prompt_len, 1000, setup, min_p);
                let tag = format!("max_t {max_t} k {k} suffix {suffix} min_p {min_p} adaptive {adaptive}");
                assert!(e.max_end <= max_context, "{tag}: touched cell {} of {max_context}", e.max_end);
                // the request ended because the context is full, with the greedy text of every row that fits
                assert_eq!(e.committed.len() as i64, max_context, "{tag}");
                assert_eq!(out, expected(&prompt(prompt_len), k as usize), "{tag}");
                assert!(c.finished() && !c.is_failed(), "{tag}");
                assert_eq!(e.count("begin_adaptation"), e.count("join_adaptation"), "{tag}");
                assert_eq!(e.count("drain_verified"), e.count("verify"), "{tag}");
            }
        }
    }
}

#[test]
fn the_chain_is_shortened_near_the_end_and_restored_after_it() {
    // fixed window, perfect drafter: 4-wide windows, 3 drafts. The last round before the end drafts only the cells
    // left.
    let (e, _, _) = run_to_the_end(30, 10, 1000, EndRunSetup { max_t: 4, mtp: 4, suffix: 0, adaptive: false }, 0.0);
    assert!(e.max_end <= 30);
    // plans: a clamped chain is asked for explicitly, never longer than the cells left
    assert!(e.plans.iter().all(|&(n, _)| (1..=3).contains(&n)), "{:?}", e.plans);
    assert!(e.plans.iter().any(|&(n, _)| n < 3), "the last rounds draft fewer than the full chain: {:?}", e.plans);
    // a request that never gets near the end never sets a plan (the fixed chain needs none)
    let (e, _, _) = run_to_the_end(4096, 10, 40, EndRunSetup { max_t: 4, mtp: 4, suffix: 0, adaptive: false }, 0.0);
    assert!(e.plans.is_empty(), "{:?}", e.plans);
}

#[test]
fn a_chain_clamped_by_one_request_is_restored_for_the_next() {
    let p = prompt(10);
    let mut e = Fake::new(&p[..9]);
    let mut cfg = SpecConfig::new(SpecWindow { max_t: 4, mtp_max_t: 4 }, 64, VOCAB, 0, false).unwrap();
    cfg.max_context = 20;
    let mut c = OriginalSpecController::new(cfg).unwrap();
    c.begin_request(&p, 1000, 0.0, &[]).unwrap();
    drive(&mut c, &mut e, &mut || false).unwrap();
    c.finish_request(&mut e).unwrap();
    assert!(e.plans.last().is_some_and(|&(n, _)| n < 3), "the request ended on a clamped chain: {:?}", e.plans);
    // a short request on the same controller: its first drafting round puts the full chain back
    let mut e2 = Fake::new(&p[..9]);
    c.begin_request(&p, 3, 0.0, &[]).unwrap();
    drive(&mut c, &mut e2, &mut || false).unwrap();
    assert_eq!(e2.plans.first().map(|x| x.0), Some(3), "{:?}", e2.plans);
}

/// Upstream 41cf05a0 `aece46db`: position 0 was the CLI's "speculation not started" value, so a 1-token prompt on a
/// native pack (its only token is the first verify input, at position 0) never speculated. Here position 0 is a real
/// start.
#[test]
fn a_one_token_prompt_speculates_from_position_zero() {
    for (suffix, adaptive) in [(0usize, false), (3, false), (0, true)] {
        assert_one_token_prompt_speculates(suffix, adaptive);
    }
    let p = prompt(1);
    let mut e = Fake::new(&[]);
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 40, &[]);
    let out = drive(&mut c, &mut e, &mut || false).unwrap();
    assert_eq!(out, expected(&p, 40));
}

fn assert_one_token_prompt_speculates(suffix: usize, adaptive: bool) {
    use super::super::super::original_spec_adaptive::AdaptiveConfig;
    let p = prompt(1);
    let mut e = Fake::new(&[]);
    let mut cfg = config(4, 4, suffix);
    if adaptive {
        cfg = cfg.with_adaptive(Some(AdaptiveConfig::new(4, 3)));
    }
    let mut c = OriginalSpecController::new(cfg).unwrap();
    begin(&mut c, &p, 40, &[]);
    assert_eq!(c.consumed().unwrap().len(), 0);
    let mut widths = Vec::new();
    while let Some(round) = c.verify_commit(&mut e, &mut || false).unwrap() {
        widths.push(round.offered() + 1);
        c.finish_round(&mut e, round, || 1.0, &mut || false).unwrap();
    }
    c.finish_request(&mut e).unwrap();
    assert_eq!(widths[0], 1, "the first window has nothing drafted yet");
    assert!(
        widths[1..].iter().any(|&t| t > 1),
        "suffix {suffix} adaptive {adaptive}: no window ever speculated: {widths:?}"
    );
    assert!(e.count("verify") < 40, "suffix {suffix} adaptive {adaptive}: one window per token: {widths:?}");
    assert_eq!(
        e.committed.len(),
        widths.iter().sum::<usize>(),
        "every round committed its accepted rows only: windows {widths:?}"
    );
}

#[test]
fn the_guard_reads_its_three_switches_and_refuses_a_malformed_one() {
    assert_eq!(
        NanGuard::parse(None, None, None),
        Ok(if NanGuard::DEFAULT_ON { NanGuard::with_retries(NanGuard::DEFAULT_RETRIES) } else { NanGuard::off() })
    );
    assert_eq!(NanGuard::parse(Some("on"), None, None), Ok(NanGuard::with_retries(2)));
    assert_eq!(NanGuard::parse(Some(" ON "), Some("5"), None), Ok(NanGuard::with_retries(5)));
    assert_eq!(NanGuard::parse(Some("off"), Some("5"), None), Ok(NanGuard::off()));
    assert_eq!(NanGuard::parse(Some("1"), Some("0"), None), Ok(NanGuard::with_retries(0)));
    assert_eq!(NanGuard::parse(Some("on"), None, Some("3")), Ok(NanGuard::with_retries(2).with_injection(3, 1)));
    assert_eq!(NanGuard::parse(Some("on"), None, Some("4x2")), Ok(NanGuard::with_retries(2).with_injection(4, 2)));
    for bad in [
        (Some("maybe"), None, None),
        (Some("on"), Some("9"), None),
        (Some("on"), Some("x"), None),
        (Some("on"), None, Some("0")),
        (Some("on"), None, Some("2x0")),
        (Some("on"), None, Some("a")),
    ] {
        assert!(NanGuard::parse(bad.0, bad.1, bad.2).is_err(), "{bad:?}");
    }
    // an injection under a guard that is off does nothing: the guard has to be on to heal what it injects
    let off = NanGuard::parse(Some("off"), None, Some("2")).unwrap();
    assert!(!off.injects(2, 0));
    assert!(NanGuard::with_retries(2).with_injection(2, 1).injects(2, 0));
    assert!(!NanGuard::with_retries(2).with_injection(2, 1).injects(2, 1), "only the first attempt");
    assert!(!NanGuard::with_retries(2).with_injection(2, 1).injects(3, 0));
}
