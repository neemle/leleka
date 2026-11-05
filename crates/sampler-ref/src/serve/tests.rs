//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

fn request(f: impl FnOnce(&mut SamplerParams)) -> SamplerParams {
    let mut p = SamplerParams {
        temperature: 0.8,
        ..SamplerParams::default()
    };
    f(&mut p);
    p
}

#[test]
fn request_parameters_follow_the_serve_loop() {
    let s = ServeSampling::new(&request(|p| p.counter = 77), 555, true);
    assert_eq!(
        (s.params().seed, s.params().counter),
        (555, 0),
        "seed 0 takes the clock; counter restarts"
    );
    let s = ServeSampling::new(&request(|p| p.seed = 9), 555, true);
    assert_eq!(s.params().seed, 9);
    let s = ServeSampling::new(&request(|p| p.min_p = 3.0), 1, true);
    assert_eq!(s.params().min_p, 1.0);
    let s = ServeSampling::new(&request(|p| p.min_p = -1.0), 1, true);
    assert_eq!(s.params().min_p, 0.0);
    let s = ServeSampling::new(&request(|p| p.penalty_last_n = -5), 1, true);
    assert_eq!((s.params().penalty_last_n, s.hist_n()), (0, 0));
    let s = ServeSampling::new(&request(|p| p.penalty_last_n = 100_000), 1, true);
    assert_eq!((s.params().penalty_last_n, s.hist_n()), (100_000, 4096));
    // greedy iff temperature <= 0, whatever else the request says
    for (t, greedy) in [(0.0, true), (-1.0, true), (0.01, false)] {
        let s = ServeSampling::new(&request(|p| p.temperature = t), 1, true);
        assert_eq!((s.params().greedy, s.sampled()), (greedy, !greedy));
    }
}

#[test]
fn coupled_drafting_needs_setup_and_a_sampled_request() {
    for (ready, temperature, active) in [
        (true, 0.8, true),
        (false, 0.8, false),
        (true, 0.0, false),
        (false, 0.0, false),
    ] {
        let s = ServeSampling::new(&request(|p| p.temperature = temperature), 1, ready);
        assert_eq!(s.coupled_active(), active);
        assert_eq!(s.draft_params().is_some(), active);
    }
}

#[test]
fn a_window_draws_counter_p_plus_row_over_the_literal_histories() {
    let s = ServeSampling::new(&request(|p| p.penalty_last_n = 3), 1, true);
    let stage = s.window(40, &[1, 2, 3, 4], &[9, 10, 11]).unwrap();
    assert_eq!(stage.params.counter, 40);
    assert_eq!(stage.rows, 3);
    // rows: last 3 of consumed ++ window[..=t]
    assert_eq!(stage.history, vec![3, 4, 9, 4, 9, 10, 9, 10, 11]);
    let off = ServeSampling::new(&request(|_| {}), 1, true);
    assert!(off.window(0, &[], &[5]).unwrap().history.is_empty());
    assert_eq!(off.window(0, &[], &[]).unwrap_err(), ServeError::WindowRows);
    assert_eq!(
        off.window(0, &[], &[0; 9]).unwrap_err(),
        ServeError::WindowRows
    );
    assert_eq!(off.window(0, &[-1], &[5]).unwrap_err(), ServeError::Token);
    assert_eq!(
        off.window(u64::MAX, &[], &[5]).unwrap_err(),
        ServeError::Position
    );
}

#[test]
fn the_draft_history_is_staged_only_when_it_will_be_read() {
    let s = ServeSampling::new(&request(|p| p.penalty_last_n = 4), 1, true);
    assert!(s.draft_history_due(false, 3, 10));
    assert!(
        !s.draft_history_due(true, 3, 10),
        "the request ended on a stop token"
    );
    assert!(!s.draft_history_due(false, 10, 10), "max_new reached");
    let off = ServeSampling::new(&request(|_| {}), 1, true);
    assert!(
        !off.draft_history_due(false, 0, 10),
        "no penalties, no history"
    );
    let no_setup = ServeSampling::new(&request(|p| p.penalty_last_n = 4), 1, false);
    assert!(!no_setup.draft_history_due(false, 0, 10));
    assert_eq!(s.draft_history(&[1, 2, 3], 9).unwrap(), vec![1, 2, 3, 9]);
    assert_eq!(s.draft_history(&[0, 1, 2, 3], 9).unwrap(), vec![1, 2, 3, 9]);
    assert_eq!(s.draft_history(&[], 9).unwrap(), vec![-1, -1, -1, 9]);
    assert_eq!(s.draft_history(&[], -1).unwrap_err(), ServeError::Token);
}

#[test]
fn draft_counters_are_the_verifying_rows() {
    // after a window at p with a accepted, draft j is verified by row j of the window at p + a + 1
    for p in [0i64, 1, 17, 1000] {
        for a in 0..8usize {
            for j in 0..7usize {
                assert_eq!(
                    ServeSampling::draft_counter(p, a, j).unwrap(),
                    (p + a as i64 + 1) as u64 + j as u64
                );
            }
        }
    }
    assert_eq!(
        ServeSampling::draft_counter(-1, 0, 0).unwrap(),
        0,
        "draft_first for a window at p = 0"
    );
    assert_eq!(
        ServeSampling::draft_counter(-2, 0, 0).unwrap_err(),
        ServeError::Position
    );
}

#[test]
fn window_rows_follow_the_confidence_floor() {
    assert_eq!(window_rows(5, 0.3, &[0.9; 4], true), 1);
    assert_eq!(window_rows(5, 0.0, &[], false), 5);
    assert_eq!(window_rows(5, 0.3, &[0.9, 0.5, 0.2, 0.9], false), 3);
    assert_eq!(window_rows(5, 0.3, &[0.1, 0.9, 0.9, 0.9], false), 1);
    assert_eq!(window_rows(5, 0.3, &[0.9, 0.9, 0.9, 0.9], false), 5);
    assert_eq!(window_rows(1, 0.3, &[0.9], false), 1);
}

#[test]
fn settling_a_window_follows_the_emit_loop() {
    // window [x, 7, 8, 9]; picks 7, 8, 5, 6: two drafts accepted, three picks emitted
    let s = settle_window(&[1, 7, 8, 9], &[7, 8, 5, 6], &[], 0, 100);
    assert_eq!(
        s,
        Settled {
            accepted: 2,
            emitted: 3,
            eos: false
        }
    );
    // a stop token among the emitted picks ends the request after it
    let s = settle_window(&[1, 7, 8, 9], &[7, 8, 5, 6], &[8], 0, 100);
    assert_eq!(
        s,
        Settled {
            accepted: 2,
            emitted: 2,
            eos: true
        }
    );
    // max_new cuts the emission
    let s = settle_window(&[1, 7, 8, 9], &[7, 8, 5, 6], &[], 98, 100);
    assert_eq!(
        s,
        Settled {
            accepted: 2,
            emitted: 2,
            eos: false
        }
    );
    let s = settle_window(&[1, 7, 8, 9], &[7, 8, 5, 6], &[], 100, 100);
    assert_eq!(s.emitted, 0);
    // nothing accepted: one pick
    assert_eq!(settle_window(&[1, 7], &[2, 3], &[], 0, 9).emitted, 1);
    assert_eq!(
        settle_window(&[1], &[2], &[], 0, 9),
        Settled {
            accepted: 0,
            emitted: 1,
            eos: false
        }
    );
}
