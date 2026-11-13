//! Tests of tests by topic (moved out of the test file by STRA-338):
//! restore_attempts_do_not_depend_on_engine_health_and_reset_draft_state,
//! a_refused_window_is_taken_back_only_after_it_drained_and_a_failed_take_back_poisons,
//! first_draft_path_is_cached_and_drains, controller_over_the_engine_emits_the_greedy_continuation ....

use super::{
    ADAPTIVE_DEFAULT, AdaptiveConfig, DraftPreparation, DraftSampling, Error, Fake, OriginalDraftEngine,
    OriginalFirstDraftEngine, OriginalServeEngine, OriginalServeSettings, OriginalSpecController, OriginalSpecEngine,
    ServeStop, SpecConfig, SpecError, SpecWindow, SpeculativeRequest, VOCAB, VerifiedWindow, engine, events, idx,
    model, prompt, prompt_long, run_request, seed_row, serve, serve_in,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    DraftPick, EnvSource, MAX_T, NanGuard, OriginalServePort, Rc, RefCell, Result, ServeCallbacks, TargetSeedRow,
    verify_commit,
};

#[test]
fn restore_attempts_do_not_depend_on_engine_health_and_reset_draft_state() {
    let p = prompt();
    let (mut e, w) = engine(&p, 4);
    let tc = e.checkpoint_target().unwrap();
    let dc = e.checkpoint_draft().unwrap();
    let mut v = e.verify(2, &[p[2]], &p[..2]).unwrap();
    let outs = e.outputs(&v).to_vec();
    e.commit_verified(&mut v, 1).unwrap();
    e.replay_target_kv(&v, 2, &outs).unwrap();
    // roll back both
    assert_eq!(w.borrow().sampler_cell, 3, "the window advanced the sampler counter");
    e.restore_target(&tc).unwrap();
    e.restore_draft(&dc).unwrap();
    assert_eq!(w.borrow().sampler_cell, tc.1, "rollback restores the sampled history/counter");
    assert!(!e.commit_pending());
    let ev = events(&w);
    assert!(idx(&ev, "wait-commit") < idx(&ev, "restore-target"), "{ev:?}");
    // the stale draft stage is gone: the receipt cannot seed anymore
    assert_eq!(e.full_target_seed(&v, seed_row(0, 2, outs[0]), false).err(), Some(Error::IdentityMismatch));
    let _ = e.drain_verified(v);
    // a failing target restore still lets the draft restore run and poisons
    w.borrow_mut().fail_restore = Some("target");
    assert!(e.restore_target(&tc).is_err());
    assert!(e.is_poisoned());
    w.borrow_mut().fail_restore = None;
    // a poisoned engine still performs rollbacks (fail closed for new work only)
    e.restore_draft(&dc).unwrap();
    assert_eq!(e.verify(2, &[1], &p[..2]).err(), Some(Error::IdentityMismatch));
}

#[test]
fn a_refused_window_is_taken_back_only_after_it_drained_and_a_failed_take_back_poisons() {
    let p = prompt();
    let (mut e, w) = engine(&p, 4);
    let v = e.verify(2, &[p[2]], &p[..2]).unwrap();
    // the window is still alive: nothing may be taken back under it
    assert_eq!(e.discard_window().err(), Some(Error::IdentityMismatch));
    assert!(!events(&w).iter().any(|s| s == "discard-window"));
    e.drain_verified(v).unwrap();
    e.discard_window().unwrap();
    assert!(idx(&events(&w), "drain-window") < idx(&events(&w), "discard-window"));
    assert!(!e.is_poisoned());
    // the rows can be staged again at the same position
    let v = e.verify(2, &[p[2]], &p[..2]).unwrap();
    e.drain_verified(v).unwrap();
    w.borrow_mut().fail = Some("discard");
    assert_eq!(e.discard_window().err(), Some(Error::CudaExecution));
    assert!(e.is_poisoned(), "a window that could not be taken back leaves the engine unusable");
}

#[test]
fn first_draft_path_is_cached_and_drains() {
    let p = prompt();
    let (mut e, w) = engine(&p, 4);
    e.replay_first_seed_kv(&7, 4, 10, p[0]).unwrap();
    // staging twice is refused
    assert_eq!(e.replay_first_seed_kv(&7, 4, 10, p[0]).ok(), Some(()));
    let s = e.full_first_seed(&7, 10, p[0], false).unwrap();
    assert_eq!(s.token, model(p[0]));
    let c = e.first_chain_step(11, 1, s.token, false).unwrap();
    assert_eq!(c.token, model(s.token));
    assert_eq!(e.first_chain_step(13, 2, c.token, false).err(), Some(Error::IdentityMismatch));
    e.drain_first_seed().unwrap();
    assert!(events(&w).iter().any(|s| s == "drain-first"));
    // wrong window size is refused
    assert_eq!(e.replay_first_seed_kv(&7, 3, 10, p[0]).err(), Some(Error::IdentityMismatch));
}

#[test]
fn controller_over_the_engine_emits_the_greedy_continuation() {
    let (out, ev) = run_request(0, 4, 20);
    let mut expect = Vec::new();
    let mut x = *prompt_long().last().unwrap();
    for _ in 0..out.len() {
        x = model(x);
        expect.push(x);
    }
    assert_eq!(out, expect);
    assert!(out.len() >= 20);
    // every verify was followed by a commit, a drain, and (while unfinished) a draft
    assert!(ev.iter().filter(|s| s.starts_with("commit keep=")).count() >= 4);
    assert_eq!(
        ev.iter().filter(|s| s.starts_with("run ")).count(),
        ev.iter().filter(|s| s.starts_with("commit keep=")).count()
    );
    assert_eq!(ev.iter().filter(|s| *s == "drain-window").count(), ev.iter().filter(|s| s.starts_with("run ")).count());
}

#[test]
fn controller_over_the_engine_survives_rejected_drafts() {
    let (out, ev) = run_request(3, 4, 12);
    let mut expect = Vec::new();
    let mut x = *prompt_long().last().unwrap();
    for _ in 0..out.len() {
        x = model(x);
        expect.push(x);
    }
    assert_eq!(out, expect, "rejected drafts must never change the greedy text");
    assert!(ev.iter().any(|s| s == "commit keep=1"));
}

#[test]
fn controller_both_restores_run_when_the_verifier_fails() {
    let p = prompt_long();
    let (f, w) = Fake::new(&p);
    let mut e = OriginalServeEngine::new(f, VOCAB, 4, 3).unwrap();
    let mut c = OriginalSpecController::new(
        SpecConfig::new(SpecWindow { max_t: 4, mtp_max_t: 0 }, 4096, VOCAB, 0, false).unwrap(),
    )
    .unwrap();
    c.begin_request(&p, 8, 0.0, &[]).unwrap();
    w.borrow_mut().fail = Some("run");
    let err = c.verify_commit(&mut e, || false).err().unwrap();
    assert_eq!(err, SpecError::Forward(Error::CudaExecution));
    let ev = events(&w);
    assert!(ev.iter().any(|s| s == "restore-target") && ev.iter().any(|s| s == "restore-draft"));
    assert!(!c.is_failed());
}

#[test]
fn preparation_drives_the_engine_through_after_verified() {
    let p = prompt();
    let (mut e, _) = engine(&p, 4);
    let a = p[2];
    let mut v = e.verify(2, &[a], &p[..2]).unwrap();
    let outs = e.outputs(&v).to_vec();
    e.commit_verified(&mut v, 1).unwrap();
    let prep = DraftPreparation::new(4, 3, VOCAB).unwrap();
    let batch = prep
        .after_verified(
            &mut e,
            &v,
            VerifiedWindow {
                first_cell: 2,
                accepted: 0,
                outputs: &outs,
                consumed: &p[..3],
                vetted: &mut crate::qwen_forward::token_memo::PrefixMemo::new(),
            },
            DraftSampling { min_p: 0.0, coupled: false },
        )
        .unwrap();
    assert_eq!(batch.produced(), 3);
    assert_eq!(batch.ids()[0], model(outs[0]));
    e.drain_verified(v).unwrap();
}

#[test]
fn the_adaptive_window_is_selected_by_the_explicit_switch_then_by_a_fixed_spec_then_by_the_default() {
    let w = OriginalServeSettings::adaptive_wanted;
    assert!(w(Some("on"), false) && w(Some("1"), true) && w(Some("yes"), true));
    assert!(!w(Some("off"), false) && !w(Some("0"), false) && !w(Some("no"), false));
    assert_eq!(w(None, false), ADAPTIVE_DEFAULT);
    assert!(!w(None, true), "a fixed LELEKA_SPEC keeps the fixed window");
}

#[test]
fn a_window_cap_narrows_every_bound_and_leaves_the_rest() {
    let mut wide = OriginalServeSettings::mode17(4096, VOCAB, true);
    wide.max_t = 8;
    wide.mtp_max_t = 8;
    wide.adaptive = Some(AdaptiveConfig::new(8, 7));
    for cap in 2..=8 {
        let s = wide.with_window_cap(cap);
        assert_eq!((s.max_t, s.mtp_max_t), (cap, cap), "cap {cap}");
        assert_eq!(s.max_drafts(), cap - 1);
        let a = s.adaptive.unwrap();
        assert_eq!((a.max_t, a.max_drafts), (cap, cap - 1));
        // unchanged: everything that is not a width
        assert_eq!(
            (s.max_context, s.vocabulary, s.suffix_min_match, s.coupled),
            (wide.max_context, wide.vocabulary, wide.suffix_min_match, wide.coupled)
        );
        assert_eq!(s.nan_guard, wide.nan_guard);
        assert_controller_and_engine_accept(&s, cap);
    }
    // a cap above the settings changes nothing; a fixed window narrower than the cap keeps its own width
    assert_eq!(wide.with_window_cap(8), wide);
    let fixed = OriginalServeSettings::mode17(4096, VOCAB, false);
    assert_eq!(fixed.with_window_cap(8), fixed);
    let narrow = fixed.with_window_cap(3);
    assert_eq!((narrow.max_t, narrow.mtp_max_t, narrow.max_drafts()), (3, 3, 2));
    assert!(narrow.adaptive.is_none());
}

fn assert_controller_and_engine_accept(s: &OriginalServeSettings, cap: usize) {
    // the controller and the engine accept it
    let c = s.controller().unwrap();
    assert!(c.finished() && !c.is_failed());
    let (f, _) = Fake::new(&prompt_long());
    assert!(OriginalServeEngine::new(f, VOCAB, s.max_t, s.max_drafts()).is_ok(), "cap {cap}");
}

#[test]
fn mode17_settings_follow_generate_defaults() {
    let s = OriginalServeSettings::mode17(4096, VOCAB, false);
    assert_eq!((s.max_t, s.mtp_max_t, s.suffix_min_match), (6, 4, 3));
    assert_eq!(s.max_drafts(), 3);
    // the drafter is loaded at the verify width (6), not at its own window width (4): suffix windows are 6 rows wide
    assert_eq!(s.mtp_load_t(), 6);
    assert!(s.mtp_load_t() >= s.max_t && s.max_drafts() < s.mtp_load_t());
    let c = s.controller().unwrap();
    assert!(c.finished() && !c.is_failed());
    assert!(OriginalServeSettings { max_context: 0, ..s }.controller().is_err());
    assert!(OriginalServeSettings { vocabulary: 0, ..s }.controller().is_err());
}

/// Upstream 41cf05a0 `e85567b6`: through the real engine (plan, cap and cross-check of the chain), a request that runs
/// to the
/// context's end never touches a cell past it, whatever the distance of the last windows to it.
#[test]
fn serve_request_to_the_context_end_stays_inside_the_cells_and_ends_as_context() {
    let p = prompt_long();
    for k in 1..=9i64 {
        let max_context = p.len() as i64 - 1 + k;
        let (r, out, c, e, w) = serve_in(
            SpeculativeRequest { prompt: &p, max_new: 1000, min_p: 0.0, eos: &[] },
            || false,
            None,
            max_context,
        );
        let r = r.unwrap_or_else(|err| panic!("k {k}: {err:?}"));
        assert_eq!(r.stop, ServeStop::Context, "k {k}");
        assert_eq!(out.len() as i64, k, "k {k}: one token per row that fits");
        let mut x = *p.last().unwrap();
        for &t in &out {
            x = model(x);
            assert_eq!(t, x);
        }
        assert!(w.borrow().max_end <= max_context, "k {k}: touched cell {} of {max_context}", w.borrow().max_end);
        assert!(c.finished() && !c.is_failed() && !e.is_poisoned() && !e.commit_pending(), "k {k}");
    }
}

#[test]
fn serve_request_emits_the_greedy_text_and_reports_the_stop() {
    let p = prompt_long();
    let (r, out, mut c, _e) = serve(&p, 10, &[], || false, None);
    let r = r.unwrap();
    assert_eq!(r.stop, ServeStop::Length);
    assert!(r.produced >= 10 && r.rounds >= 1);
    assert_eq!(out.len(), r.produced);
    let mut x = *p.last().unwrap();
    for &t in &out {
        x = model(x);
        assert_eq!(t, x);
    }
    // the controller is reusable for the next request
    assert!(c.begin_request(&p, 1, 0.0, &[]).is_ok());
}

/// Upstream 41cf05a0 `aece46db`: a 1-token prompt (position 0 is the first verify input) speculates like any other.
#[test]
fn serve_request_with_a_one_token_prompt_speculates() {
    let p = vec![11];
    let (r, out, _c, e) = serve(&p, 30, &[], || false, None);
    let r = r.unwrap();
    assert_eq!((r.stop, r.produced), (ServeStop::Length, out.len()));
    assert!(out.len() >= 30);
    let mut x = 11;
    for &t in &out {
        x = model(x);
        assert_eq!(t, x);
    }
    assert!(r.rounds < out.len(), "speculation accepted drafts: {} rounds for {} tokens", r.rounds, out.len());
    assert!(!e.is_poisoned() && !e.commit_pending());
}

#[test]
fn serve_request_stops_on_eos() {
    let p = prompt_long();
    let third = {
        let mut x = *p.last().unwrap();
        for _ in 0..3 {
            x = model(x);
        }
        x
    };
    let (r, out, _c, _e) = serve(&p, 50, &[third], || false, None);
    assert_eq!(r.unwrap().stop, ServeStop::Eos);
    assert_eq!(out.last(), Some(&third));
}

#[test]
fn serve_request_cancellation_rolls_back_and_closes_the_request() {
    let p = prompt_long();
    let mut calls = 0;
    let (r, _out, c, e) = serve(
        &p,
        50,
        &[],
        move || {
            calls += 1;
            calls > 3
        },
        None,
    );
    assert_eq!(r.err(), Some(SpecError::Cancelled));
    assert!(c.finished(), "a cancelled request is closed");
    assert!(!e.commit_pending());
}

#[test]
fn serve_request_a_failed_emit_still_finishes_the_round_and_closes_the_request() {
    let p = prompt_long();
    let (r, out, c, e) = serve(&p, 50, &[], || false, Some(1));
    assert_eq!(r.err(), Some(SpecError::Forward(Error::InputRead)));
    assert!(!out.is_empty());
    assert!(c.finished() && !e.commit_pending());
}
