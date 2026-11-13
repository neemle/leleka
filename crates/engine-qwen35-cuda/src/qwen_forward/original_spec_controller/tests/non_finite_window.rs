//! Tests of tests by topic (moved out of the test file by STRA-338):
//! a_non_finite_window_is_run_again_from_its_checkpoint_and_the_request_completes,
//! the_guard_costs_nothing_when_nothing_is_wrong, a_window_that_stays_non_finite_fails_the_request_after_the_retries,
//! only_a_non_finite_failure_is_retried_and_a_guard_that_is_off_retries_nothing ....

use super::{
    Error, Fake, NanGuard, OriginalSpecController, OriginalSpecEngine, SpecError, VOCAB, begin, config, drive,
    expected, guarded, prompt,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    AdaptiveConfig, AdaptivePolicy, Choice, DraftBatch, DraftPick, DraftPlan, DraftPolicy, DraftPreparation,
    DraftSampling, FirstSeedPoint, MAX_T, Offer, Origin, OriginalDraftEngine, OriginalFirstDraftEngine, PrefixMemo, Rc,
    Result, RoundFacts, SpecStats, SuffixDrafter, TargetSeedRow, VerifiedWindow,
};

#[test]
fn a_non_finite_window_is_run_again_from_its_checkpoint_and_the_request_completes() {
    let want = expected(&prompt(6), 20);
    for retries in [1u32, 2, 5] {
        let (mut e, mut c, p) = guarded(NanGuard::with_retries(retries), 20);
        e.fail = Some(("verify", Error::NonFinite));
        c.begin_request(&p, 20, 0.0, &[]).unwrap();
        let out = drive(&mut c, &mut e, &mut || false).unwrap();
        c.finish_request(&mut e).unwrap();
        assert_eq!(out, want, "retries {retries}: the text is the greedy one, nothing lost or repeated");
        assert!(!c.is_failed() && c.finished());
        // one restore of each checkpoint, and the window was run twice: one more verify than a clean run
        assert_eq!((e.count("restore_target"), e.count("restore_draft")), (1, 1));
        let (mut clean, mut cc, p2) = guarded(NanGuard::with_retries(retries), 20);
        cc.begin_request(&p2, 20, 0.0, &[]).unwrap();
        drive(&mut cc, &mut clean, &mut || false).unwrap();
        assert_eq!(e.count("verify"), clean.count("verify") + 1);
        assert_eq!(c.take_stats().healed, 1);
        // what the session committed is exactly what the clean run committed
        assert_eq!(e.committed, clean.committed);
    }
}

#[test]
fn the_guard_costs_nothing_when_nothing_is_wrong() {
    let (mut e, mut c, p) = guarded(NanGuard::with_retries(2), 30);
    c.begin_request(&p, 30, 0.0, &[]).unwrap();
    let out = drive(&mut c, &mut e, &mut || false).unwrap();
    assert_eq!(out, expected(&prompt(6), 30));
    assert_eq!((e.count("restore_target"), e.count("restore_draft")), (0, 0));
    assert_eq!(c.take_stats().healed, 0);
    // and the same request with the guard off runs the identical sequence of engine calls
    let mut off = Fake::new(&prompt(6)[..5]);
    let mut co = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    co.begin_request(&prompt(6), 30, 0.0, &[]).unwrap();
    drive(&mut co, &mut off, &mut || false).unwrap();
    assert_eq!(e.log, off.log);
}

#[test]
fn a_window_that_stays_non_finite_fails_the_request_after_the_retries() {
    for retries in [1u32, 2] {
        let (mut e, mut c, p) = guarded(NanGuard::with_retries(retries), 20);
        e.fail = Some(("verify", Error::NonFinite));
        e.fail_n = retries + 1;
        c.begin_request(&p, 20, 0.0, &[]).unwrap();
        let err = c.verify_commit(&mut e, &mut || false).err().unwrap();
        assert_eq!(err, SpecError::Forward(Error::NonFinite));
        assert!(
            c.finished() && !c.is_failed(),
            "the request ends, the controller stays usable (the checkpoints were restored)"
        );
        // retries restores for the retries, one more for the abort that gives up
        assert_eq!((e.count("restore_target"), e.count("restore_draft")), (retries as usize + 1, retries as usize + 1));
        assert_eq!(e.count("verify"), retries as usize + 1);
    }
}

#[test]
fn only_a_non_finite_failure_is_retried_and_a_guard_that_is_off_retries_nothing() {
    let (mut e, mut c, p) = guarded(NanGuard::with_retries(3), 20);
    e.fail = Some(("verify", Error::CudaExecution));
    c.begin_request(&p, 20, 0.0, &[]).unwrap();
    assert_eq!(c.verify_commit(&mut e, &mut || false).err(), Some(SpecError::Forward(Error::CudaExecution)));
    assert_eq!((e.count("verify"), e.count("restore_target")), (1, 1), "not retried");
    let (mut e, mut c, p) = guarded(NanGuard::off(), 20);
    e.fail = Some(("verify", Error::NonFinite));
    c.begin_request(&p, 20, 0.0, &[]).unwrap();
    assert_eq!(c.verify_commit(&mut e, &mut || false).err(), Some(SpecError::Forward(Error::NonFinite)));
    assert_eq!((e.count("verify"), e.count("restore_target")), (1, 1), "guard off: the first failure aborts as before");
    // a failed apply_pending of the adaptive tier is not a window either
    let (mut e, mut c, p) = guarded(NanGuard::with_retries(3), 20);
    e.fail = Some(("apply_pending", Error::CudaExecution));
    c.begin_request(&p, 20, 0.0, &[]).unwrap();
    assert!(c.verify_commit(&mut e, &mut || false).is_err());
    assert_eq!(e.count("verify"), 0);
}

#[test]
fn a_checkpoint_that_cannot_be_restored_ends_the_healing_with_the_original_error() {
    let (mut e, mut c, p) = guarded(NanGuard::with_retries(3), 20);
    e.fail = Some(("verify", Error::NonFinite));
    c.begin_request(&p, 20, 0.0, &[]).unwrap();
    // the restore the guard asks for fails: the state is unknown
    e.fail_restore_target = true;
    let err = c.verify_commit(&mut e, &mut || false).err().unwrap();
    assert_eq!(err, SpecError::Forward(Error::NonFinite), "the primary error is kept");
    assert!(c.is_failed() && c.finished(), "the controller is unusable: its state is unknown");
    assert_eq!(e.count("verify"), 1);
}

#[test]
fn the_injection_exercises_the_same_path_on_a_good_window_and_counts_windows_across_requests() {
    assert_injected_window_heals_once();
    assert_injection_retries_are_bounded();
    assert_windows_are_counted_across_requests();
}

fn assert_injected_window_heals_once() {
    // the 3rd checked window fails once: healed, text unchanged
    let (mut e, mut c, p) = guarded(NanGuard::with_retries(2).with_injection(3, 1), 20);
    c.begin_request(&p, 20, 0.0, &[]).unwrap();
    let out = drive(&mut c, &mut e, &mut || false).unwrap();
    assert_eq!(out, expected(&prompt(6), 20));
    assert_eq!(c.take_stats().healed, 1);
    assert_eq!((e.count("restore_target"), e.count("restore_draft")), (1, 1));
    assert_eq!(e.count("discard_window"), 1, "the injected window was taken back once");
    // the window that was injected was a real, good one: it was drained before the retry
    assert_eq!(e.count("drain_verified"), e.count("verify"));
}

fn assert_injection_retries_are_bounded() {
    // two failures in a row on one window, two retries: healed after two restarts
    let (mut e, mut c, p) = guarded(NanGuard::with_retries(2).with_injection(2, 2), 20);
    c.begin_request(&p, 20, 0.0, &[]).unwrap();
    assert_eq!(drive(&mut c, &mut e, &mut || false).unwrap(), expected(&prompt(6), 20));
    assert_eq!((e.count("restore_target"), e.count("restore_draft")), (2, 2));
    // three failures, two retries: the request fails and says why
    let (mut e, mut c, p) = guarded(NanGuard::with_retries(2).with_injection(2, 3), 20);
    c.begin_request(&p, 20, 0.0, &[]).unwrap();
    assert_eq!(drive(&mut c, &mut e, &mut || false).err(), Some(SpecError::Forward(Error::NonFinite)));
}

fn assert_windows_are_counted_across_requests() {
    // windows are counted across the requests of one controller
    let (mut e, mut c, p) = guarded(NanGuard::with_retries(2).with_injection(4, 1), 6);
    c.begin_request(&p, 6, 0.0, &[]).unwrap();
    drive(&mut c, &mut e, &mut || false).unwrap();
    c.finish_request(&mut e).unwrap();
    let first_request_windows = e.count("verify");
    assert!(first_request_windows < 4, "{first_request_windows}");
    let mut e2 = Fake::new(&p[..5]);
    c.begin_request(&p, 20, 0.0, &[]).unwrap();
    assert_eq!(drive(&mut c, &mut e2, &mut || false).unwrap(), expected(&p, 20));
    assert_eq!(e2.count("restore_target"), 1, "the injected window was one of the second request's");
}

#[test]
fn the_retry_takes_the_refused_window_back_before_it_stages_the_rows_again() {
    // the live stack's first failure: a completed window that nothing was committed for refuses the next one
    // (InvalidDimension)
    let (mut e, mut c, p) = guarded(NanGuard::with_retries(2).with_injection(1, 1), 20);
    c.begin_request(&p, 20, 0.0, &[]).unwrap();
    let _first = c.verify_commit(&mut e, &mut || false).unwrap().unwrap();
    assert!(!e.open, "the retried window was committed");
    assert_eq!(c.take_stats().healed, 1);
    // drain, restore both checkpoints, take the window back, then the same rows again
    let at = e.log.iter().position(|l| l == "drain_verified").unwrap();
    let order: Vec<&str> = e.log[at..at + 6].iter().map(String::as_str).collect();
    assert_eq!(
        order,
        ["drain_verified", "restore_target", "restore_draft", "discard_window", "apply_pending", "verify"]
    );
    assert_eq!(e.count("discard_window"), 1);
    // a clean request never takes anything back
    let (mut clean, mut cc, p2) = guarded(NanGuard::with_retries(2), 20);
    cc.begin_request(&p2, 20, 0.0, &[]).unwrap();
    drive(&mut cc, &mut clean, &mut || false).unwrap();
    assert_eq!(clean.count("discard_window"), 0);
}

#[test]
fn a_window_that_cannot_be_taken_back_ends_the_healing_with_the_original_error() {
    let (mut e, mut c, p) = guarded(NanGuard::with_retries(3).with_injection(1, 1), 20);
    e.fail = Some(("discard_window", Error::CudaExecution));
    c.begin_request(&p, 20, 0.0, &[]).unwrap();
    let err = c.verify_commit(&mut e, &mut || false).err().unwrap();
    assert_eq!(err, SpecError::Forward(Error::NonFinite), "the primary error is kept");
    assert!(c.is_failed() && c.finished(), "the controller is unusable: the verifier still holds the window");
    assert_eq!(
        (e.count("verify"), e.count("discard_window")),
        (1, 1),
        "no second attempt on a verifier that still holds the window"
    );
}

#[test]
fn verify_failure_restores_both_checkpoints_and_poisons_nothing_else() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    e.fail = Some(("verify", Error::CudaExecution));
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    let err = c.verify_commit(&mut e, &mut || false).err().unwrap();
    assert_eq!(err, SpecError::Forward(Error::CudaExecution));
    assert_eq!((e.count("restore_target"), e.count("restore_draft")), (1, 1));
    assert!(c.finished() && !c.is_failed());
    assert_eq!(e.committed.len(), 4);
}

#[test]
fn a_failed_window_preparation_also_restores_both_checkpoints() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    e.fail = Some(("apply_pending", Error::CudaExecution));
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    let err = c.verify_commit(&mut e, &mut || false).err().unwrap();
    assert_eq!(err, SpecError::Forward(Error::CudaExecution));
    assert_eq!(e.count("verify"), 0);
    assert_eq!((e.count("restore_target"), e.count("restore_draft")), (1, 1));
    assert!(!c.is_failed());
}

#[test]
fn restore_failure_makes_the_controller_unusable_but_keeps_the_primary_error() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    let target = e.checkpoint_target().unwrap();
    let draft = e.checkpoint_draft().unwrap();
    // the target restore fails: the draft restore must still be attempted
    e.fail = Some(("restore_target", Error::CudaExecution));
    let primary = c.abort(&mut e, &target, &draft, SpecError::Forward(Error::InputRead));
    assert_eq!(primary, SpecError::Forward(Error::InputRead));
    assert_eq!((e.count("restore_target"), e.count("restore_draft")), (1, 1));
    assert!(c.is_failed());
    assert_eq!(c.verify_commit(&mut e, &mut || false).err(), Some(SpecError::Forward(Error::IdentityMismatch)));
    // and a failing draft restore is equally fatal
    let mut e = Fake::new(&p[..4]);
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    e.fail = Some(("restore_draft", Error::CudaExecution));
    let _ = c.abort(&mut e, &target, &draft, SpecError::Cancelled);
    assert!(c.is_failed());
}

#[test]
fn commit_failure_joins_adaptation_drains_and_restores() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    e.fail = Some(("commit", Error::CudaExecution));
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    let err = c.verify_commit(&mut e, &mut || false).err().unwrap();
    assert_eq!(err, SpecError::Forward(Error::CudaExecution));
    assert_eq!((e.count("begin_adaptation"), e.count("join_adaptation")), (1, 1));
    assert_eq!(e.count("drain_verified"), 1);
    assert_eq!((e.count("restore_target"), e.count("restore_draft")), (1, 1));
    assert_eq!(e.committed.len(), 4);
}

#[test]
fn begin_adaptation_failure_drains_and_restores_without_committing() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    e.fail = Some(("begin_adaptation", Error::CudaExecution));
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    assert!(c.verify_commit(&mut e, &mut || false).is_err());
    assert_eq!(e.count("commit"), 0);
    assert_eq!(e.count("join_adaptation"), 0);
    assert_eq!(e.count("drain_verified"), 1);
    assert_eq!((e.count("restore_target"), e.count("restore_draft")), (1, 1));
}

#[test]
fn invalid_verified_output_is_refused_before_anything_commits() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    e.bad_output = Some((0, VOCAB as i32 + 5));
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    let err = c.verify_commit(&mut e, &mut || false).err().unwrap();
    assert_eq!(err, SpecError::Forward(Error::InvalidToken));
    assert_eq!((e.count("commit"), e.count("drain_verified"), e.count("restore_target")), (0, 1, 1));
}

#[test]
fn cancellation_before_verify_touches_nothing_and_after_verify_rolls_back() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    assert_eq!(c.verify_commit(&mut e, &mut || true).err(), Some(SpecError::Cancelled));
    assert_eq!(e.count("verify"), 0);
    assert_eq!(e.count("restore_target"), 0);
    // cancelled after the window ran: drained, both restored, no commit
    let mut e = Fake::new(&p[..4]);
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    let mut calls = 0;
    let r = c.verify_commit(&mut e, &mut || {
        calls += 1;
        calls == 2
    });
    assert_eq!(r.err(), Some(SpecError::Cancelled));
    assert_eq!((e.count("verify"), e.count("commit"), e.count("drain_verified")), (1, 0, 1));
    assert_eq!((e.count("restore_target"), e.count("restore_draft")), (1, 1));
    assert_eq!(e.committed.len(), 4);
}

#[test]
fn draft_failure_after_commit_keeps_the_commit_joins_and_fails_the_request() {
    let p = prompt(5);
    let mut e = Fake::new(&p[..4]);
    let mut c = OriginalSpecController::new(config(4, 4, 0)).unwrap();
    begin(&mut c, &p, 8, &[]);
    let round = c.verify_commit(&mut e, &mut || false).unwrap().unwrap();
    let tokens = round.tokens().to_vec();
    e.fail = Some(("seed", Error::CudaExecution));
    let err = c.finish_round(&mut e, round, || 1.0, &mut || false).err().unwrap();
    assert_eq!(err, SpecError::Forward(Error::CudaExecution));
    // the emitted prefix is real; pending adaptation was joined and the receipt drained
    assert_eq!(tokens.len(), 1);
    assert_eq!(e.committed.len(), 5);
    assert_eq!((e.count("join_adaptation"), e.count("drain_verified"), e.count("drain_draft")), (1, 1, 1));
    assert!(c.is_failed() && c.finished());
}
