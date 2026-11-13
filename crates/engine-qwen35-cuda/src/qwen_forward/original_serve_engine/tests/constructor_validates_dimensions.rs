//! Tests of tests by topic (moved out of the test file by STRA-338): constructor_validates_dimensions,
//! verify_returns_all_t_outputs_and_requires_a_drained_window, out_of_range_tokens_never_reach_the_port,
//! a_short_or_invalid_window_is_drained_not_leaked ....

use super::{
    Error, Fake, OriginalDraftEngine, OriginalServeEngine, OriginalSpecEngine, VOCAB, engine, events, idx, model,
    prompt, seed_row, verify_commit,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    AdaptiveConfig, DraftPick, DraftPreparation, DraftSampling, EnvSource, MAX_T, NanGuard, OriginalFirstDraftEngine,
    OriginalServePort, OriginalSpecController, Rc, RefCell, Result, ServeCallbacks, SpecConfig, SpecError, SpecWindow,
    SpeculativeRequest, TargetSeedRow, VerifiedWindow,
};

#[test]
fn constructor_validates_dimensions() {
    let (f, _) = Fake::new(&prompt());
    assert!(OriginalServeEngine::new(f, 0, 4, 3).is_err());
    let (f, _) = Fake::new(&prompt());
    assert!(OriginalServeEngine::new(f, VOCAB, 0, 0).is_err());
    let (f, _) = Fake::new(&prompt());
    assert!(OriginalServeEngine::new(f, VOCAB, 4, 4).is_err());
    let (f, _) = Fake::new(&prompt());
    assert!(OriginalServeEngine::new(f, VOCAB, 4, 3).is_ok());
}

#[test]
fn verify_returns_all_t_outputs_and_requires_a_drained_window() {
    let p = prompt();
    let (mut e, w) = engine(&p, 4);
    let consumed = &p[..2];
    let input = p[2];
    let mut v = e.verify(2, &[input], consumed).unwrap();
    assert_eq!(e.outputs(&v), &[model(input)]);
    e.validate_verified(&v, 2, &[input]).unwrap();
    assert_eq!(e.validate_verified(&v, 3, &[input]), Err(Error::IdentityMismatch));
    assert_eq!(e.validate_verified(&v, 2, &[input + 1]), Err(Error::IdentityMismatch));
    // a second window while one is live is refused before anything runs
    let runs = events(&w).iter().filter(|s| s.starts_with("run")).count();
    assert_eq!(e.verify(2, &[input], consumed).err(), Some(Error::IdentityMismatch));
    assert_eq!(events(&w).iter().filter(|s| s.starts_with("run")).count(), runs);
    e.commit_verified(&mut v, 1).unwrap();
    assert_eq!(v.committed_rows(), Some(1));
    e.drain_verified(v).unwrap();
    e.wait_commit().unwrap();
}

#[test]
fn out_of_range_tokens_never_reach_the_port() {
    let p = prompt();
    let (mut e, w) = engine(&p, 4);
    assert_eq!(e.verify(2, &[VOCAB as i32], &p[..2]).err(), Some(Error::InvalidToken));
    assert_eq!(e.verify(2, &[5], &[-1]).err(), Some(Error::InvalidToken));
    assert!(!events(&w).iter().any(|s| s.starts_with("run")));
    assert_eq!(e.verify(2, &[], &p[..2]).err(), Some(Error::IdentityMismatch));
    assert_eq!(e.verify(2, &[1, 2, 3, 4, 5], &p[..2]).err(), Some(Error::IdentityMismatch));
}

#[test]
fn a_short_or_invalid_window_is_drained_not_leaked() {
    let p = prompt();
    let (mut e, w) = engine(&p, 4);
    w.borrow_mut().fail = Some("short");
    assert_eq!(e.verify(2, &[p[2], model(p[2])], &p[..2]).err(), Some(Error::IdentityMismatch));
    assert!(events(&w).iter().any(|s| s == "drain-window"));
    w.borrow_mut().fail = Some("validate");
    assert_eq!(e.verify(2, &[p[2]], &p[..2]).err(), Some(Error::NonFinite));
    w.borrow_mut().fail = None;
    // nothing left live: a clean window works again
    let v = e.verify(2, &[p[2]], &p[..2]).unwrap();
    e.drain_verified(v).unwrap();
    assert!(!e.is_poisoned());
}

#[test]
fn commit_checks_the_accepted_prefix_and_only_once() {
    let p = prompt();
    let (mut e, _) = engine(&p, 4);
    let a = p[2];
    let good = model(a);
    let mut v = e.verify(2, &[a, good, good + 1], &p[..2]).unwrap();
    // row 2's input (good+1) != output 1 (model(good)) so keep=3 is not a legal prefix
    assert_eq!(e.commit_verified(&mut v, 3), Err(Error::IdentityMismatch));
    assert_eq!(e.commit_verified(&mut v, 0), Err(Error::IdentityMismatch));
    assert_eq!(e.commit_verified(&mut v, 4), Err(Error::IdentityMismatch));
    e.commit_verified(&mut v, 2).unwrap();
    assert_eq!(e.commit_verified(&mut v, 2), Err(Error::IdentityMismatch));
    e.drain_verified(v).unwrap();
    e.wait_commit().unwrap();
}

#[test]
fn commit_is_asynchronous_and_the_window_drain_waits_for_its_event() {
    let p = prompt();
    let (mut e, w) = engine(&p, 4);
    let v = verify_commit(&mut e, 2, &[p[2]], &p[..2], 1);
    assert!(e.commit_pending());
    // checkpoints and validation refuse to read the session mid-commit
    assert_eq!(e.checkpoint_target().err(), Some(Error::IdentityMismatch));
    assert_eq!(e.checkpoint_draft().err(), Some(Error::IdentityMismatch));
    assert_eq!(e.validate_current(&p[..2], p[2], 2), Err(Error::IdentityMismatch));
    assert_eq!(w.borrow().commit_waits, 0);
    // the draft (event-dependent) runs before the drain; the drain waits + publishes
    e.drain_verified(v).unwrap();
    assert_eq!(w.borrow().commit_waits, 1);
    assert!(!e.commit_pending());
    let ev = events(&w);
    assert!(idx(&ev, "wait-commit") < idx(&ev, "drain-window"), "{ev:?}");
    e.checkpoint_target().unwrap();
    // finish_request's wait_commit with nothing pending is a no-op
    e.wait_commit().unwrap();
    assert_eq!(w.borrow().commit_waits, 1);
}

#[test]
fn a_new_window_cannot_start_over_an_unwaited_commit_or_live_window() {
    let p = prompt();
    let (mut e, _) = engine(&p, 4);
    let v = verify_commit(&mut e, 2, &[p[2]], &p[..2], 1);
    assert_eq!(e.verify(3, &[model(p[2])], &p[..3]).err(), Some(Error::IdentityMismatch));
    e.drain_verified(v).unwrap();
    e.verify(3, &[model(p[2])], &p[..3]).map(|v| e.drain_verified(v)).unwrap().unwrap();
}

#[test]
fn a_failed_commit_wait_poisons_the_engine_and_still_drains_the_window() {
    let p = prompt();
    let (mut e, w) = engine(&p, 4);
    let v = verify_commit(&mut e, 2, &[p[2]], &p[..2], 1);
    w.borrow_mut().fail = Some("wait");
    assert!(e.drain_verified(v).is_err());
    assert!(e.is_poisoned());
    assert!(events(&w).iter().any(|s| s == "drain-window"), "the window must be released even when the wait fails");
    assert_eq!(e.apply_pending().err(), Some(Error::IdentityMismatch));
    assert_eq!(e.verify(3, &[1], &p[..3]).err(), Some(Error::IdentityMismatch));
}

#[test]
fn a_failed_commit_enqueue_leaves_the_event_outstanding_and_poisons() {
    let p = prompt();
    let (mut e, w) = engine(&p, 4);
    let mut v = e.verify(2, &[p[2]], &p[..2]).unwrap();
    w.borrow_mut().fail = Some("commit");
    assert!(e.commit_verified(&mut v, 1).is_err());
    assert!(e.is_poisoned() && e.commit_pending());
    // rollback still works and fences the unknown commit first
    w.borrow_mut().fail = None;
    let ckpt = (p.clone(), 0i64);
    e.restore_target(&ckpt).unwrap();
    assert!(!e.commit_pending());
    let _ = e.drain_verified(v);
}

#[test]
fn draft_requires_the_commit_before_and_the_literal_stage_order() {
    let p = prompt();
    let (mut e, _) = engine(&p, 2);
    let a = p[2];
    let mut v = e.verify(2, &[a], &p[..2]).unwrap();
    let outs = e.outputs(&v).to_vec();
    // before commit: no replay
    assert_eq!(e.replay_target_kv(&v, 2, &outs).err(), Some(Error::IdentityMismatch));
    e.commit_verified(&mut v, 1).unwrap();
    // wrong position / wrong outputs
    assert_eq!(e.replay_target_kv(&v, 3, &outs).err(), Some(Error::IdentityMismatch));
    assert_eq!(e.replay_target_kv(&v, 2, &[outs[0] + 1]).err(), Some(Error::IdentityMismatch));
    // seed before replay is refused
    assert_eq!(e.full_target_seed(&v, seed_row(0, 2, outs[0]), false).err(), Some(Error::IdentityMismatch));
    e.replay_target_kv(&v, 2, &outs).unwrap();
    // a second replay without drain
    assert_eq!(e.replay_target_kv(&v, 2, &outs).err(), Some(Error::IdentityMismatch));
    // seed row must be the accepted row, cell p+a, token the verified output
    assert_eq!(e.full_target_seed(&v, seed_row(1, 3, outs[0]), false).err(), Some(Error::IdentityMismatch));
    assert_eq!(e.full_target_seed(&v, seed_row(0, 3, outs[0]), false).err(), Some(Error::IdentityMismatch));
    assert_eq!(e.full_target_seed(&v, seed_row(0, 2, outs[0] + 1), false).err(), Some(Error::IdentityMismatch));
    let pick = e.full_target_seed(&v, seed_row(0, 2, outs[0]), false).unwrap();
    assert_eq!(pick.token, model(outs[0]));
    e.drain_draft().unwrap();
    e.drain_verified(v).unwrap();
}

#[test]
fn chain_steps_are_served_from_the_one_shot_completion_with_cell_and_token_checks() {
    let p = prompt();
    let (mut e, w) = engine(&p, 4);
    let a = p[2];
    let mut v = e.verify(2, &[a], &p[..2]).unwrap();
    let outs = e.outputs(&v).to_vec();
    e.commit_verified(&mut v, 1).unwrap();
    e.replay_target_kv(&v, 2, &outs).unwrap();
    let s = e.full_target_seed(&v, seed_row(0, 2, outs[0]), false).unwrap();
    // chain: cell p+a+j, previous token must be the previous pick
    assert_eq!(e.full_chain_step(4, 2, s.token, false).err(), Some(Error::IdentityMismatch));
    assert_eq!(e.full_chain_step(3, 1, s.token + 1, false).err(), Some(Error::IdentityMismatch));
    let c1 = e.full_chain_step(3, 1, s.token, false).unwrap();
    assert_eq!(c1.token, model(s.token));
    let c2 = e.full_chain_step(4, 2, c1.token, false).unwrap();
    assert_eq!(c2.token, model(c1.token));
    // the one-shot draft ran once
    assert_eq!(events(&w).iter().filter(|s| s.starts_with("draft a=")).count(), 1);
    e.drain_draft().unwrap();
    e.drain_verified(v).unwrap();
}

#[test]
fn running_past_the_one_shot_completion_is_refused() {
    let p = prompt();
    let (mut e, _) = engine(&p, 2);
    let a = p[2];
    let mut v = e.verify(2, &[a], &p[..2]).unwrap();
    let outs = e.outputs(&v).to_vec();
    e.commit_verified(&mut v, 1).unwrap();
    e.replay_target_kv(&v, 2, &outs).unwrap();
    let s = e.full_target_seed(&v, seed_row(0, 2, outs[0]), false).unwrap();
    // max_t=2 -> one draft only
    assert_eq!(e.full_chain_step(3, 1, s.token, false).err(), Some(Error::IdentityMismatch));
    e.drain_draft().unwrap();
    e.drain_verified(v).unwrap();
}

#[test]
fn coupled_draft_needs_this_windows_staged_history() {
    let p = prompt();
    let (mut e, w) = engine(&p, 2);
    let a = p[2];
    let mut v = e.verify(2, &[a], &p[..2]).unwrap();
    let outs = e.outputs(&v).to_vec();
    e.commit_verified(&mut v, 1).unwrap();
    e.replay_target_kv(&v, 2, &outs).unwrap();
    assert_eq!(e.full_target_seed(&v, seed_row(0, 2, outs[0]), true).err(), Some(Error::IdentityMismatch));
    e.stage_coupled_history(&p[..3], outs[0]).unwrap();
    assert!(events(&w).iter().any(|s| s.starts_with("history 3")));
    e.full_target_seed(&v, seed_row(0, 2, outs[0]), true).unwrap();
    e.drain_draft().unwrap();
    e.drain_verified(v).unwrap();
    // a staged history never carries into the next window
    e.apply_pending().unwrap();
    let mut v2 = e.verify(3, &[outs[0]], &p[..3]).unwrap();
    let o2 = e.outputs(&v2).to_vec();
    e.commit_verified(&mut v2, 1).unwrap();
    e.replay_target_kv(&v2, 3, &o2).unwrap();
    assert_eq!(e.full_target_seed(&v2, seed_row(0, 3, o2[0]), true).err(), Some(Error::IdentityMismatch));
    e.stage_coupled_history(&p[..3], -1).err();
    e.drain_draft().unwrap();
    e.drain_verified(v2).unwrap();
}

#[test]
fn stopping_the_chain_without_a_literal_reason_is_detected_at_drain() {
    let p = prompt();
    let (mut e, _) = engine(&p, 4);
    let mut v = e.verify(2, &[p[2]], &p[..2]).unwrap();
    let outs = e.outputs(&v).to_vec();
    e.commit_verified(&mut v, 1).unwrap();
    e.replay_target_kv(&v, 2, &outs).unwrap();
    e.full_target_seed(&v, seed_row(0, 2, outs[0]), false).unwrap();
    // 3 picks were produced at min_p 0 and the cap is 3: stopping after one is not literal
    assert_eq!(e.drain_draft().err(), Some(Error::IdentityMismatch));
    e.drain_verified(v).unwrap();
}

#[test]
fn a_confidence_stop_matches_the_floor() {
    let p = prompt();
    let (mut e, _) = engine(&p, 4);
    e.set_min_p(0.95).unwrap();
    let mut v = e.verify(2, &[p[2]], &p[..2]).unwrap();
    let outs = e.outputs(&v).to_vec();
    e.commit_verified(&mut v, 1).unwrap();
    e.replay_target_kv(&v, 2, &outs).unwrap();
    // the fake's first pick has probability 0.9 < 0.95, so it is the only one
    let s = e.full_target_seed(&v, seed_row(0, 2, outs[0]), false).unwrap();
    assert!(s.probability < 0.95);
    e.drain_draft().unwrap();
    e.drain_verified(v).unwrap();
    assert_eq!(e.set_min_p(f32::NAN).err(), Some(Error::InvalidDimension));
}

#[test]
fn stage_history_rejects_invalid_tokens_before_the_port() {
    let p = prompt();
    let (mut e, w) = engine(&p, 4);
    assert_eq!(e.stage_coupled_history(&p, -1), Err(Error::InvalidToken));
    assert_eq!(e.stage_coupled_history(&[VOCAB as i32], 1), Err(Error::InvalidToken));
    assert!(!events(&w).iter().any(|s| s.starts_with("history")));
}

#[test]
fn a_receipt_from_another_engine_is_refused() {
    let p = prompt();
    let (mut e1, _) = engine(&p, 4);
    let (mut e2, _) = engine(&p, 4);
    let mut v = e1.verify(2, &[p[2]], &p[..2]).unwrap();
    assert_eq!(e2.validate_verified(&v, 2, &[p[2]]), Err(Error::IdentityMismatch));
    assert_eq!(e2.commit_verified(&mut v, 1), Err(Error::IdentityMismatch));
    assert_eq!(e2.replay_target_kv(&v, 2, &[0]).err(), Some(Error::IdentityMismatch));
    assert_eq!(e2.drain_verified(v).err(), Some(Error::IdentityMismatch));
}

#[test]
fn adaptive_work_pairs_begin_and_join() {
    let p = prompt();
    let (mut e, w) = engine(&p, 4);
    let work = e.begin_adaptation(1).unwrap();
    assert_eq!(e.begin_adaptation(2).err(), Some(Error::IdentityMismatch));
    e.join_adaptation(work).unwrap();
    let work = e.begin_adaptation(2).unwrap();
    e.join_adaptation(work).unwrap();
    assert!(events(&w).iter().filter(|s| s.starts_with("begin-adapt")).count() == 2);
    w.borrow_mut().fail = Some("begin");
    assert!(e.begin_adaptation(3).is_err());
    w.borrow_mut().fail = Some("join");
    w.borrow_mut().fail = None;
    let work = e.begin_adaptation(3).unwrap();
    w.borrow_mut().fail = Some("join");
    assert!(e.join_adaptation(work).is_err());
    assert!(e.is_poisoned());
}
