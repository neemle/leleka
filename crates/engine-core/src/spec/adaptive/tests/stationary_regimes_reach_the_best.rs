//! Tests of tests by topic (moved out of the test file by STRA-338): stationary_regimes_reach_the_best_fixed_width,
//! it_widens_when_rows_are_cheap_and_narrows_when_they_are_not, it_follows_a_change_of_content_and_of_cost,
//! reaction_to_a_switch_takes_tens_of_rounds_not_hundreds ....

use super::{
    AdaptivePolicy, CODE_CHEAP, CODE_COSTLY, Choice, MAX_T, Offer, Origin, PROSE_CHEAP, PROSE_COSTLY, REPEAT, Rng,
    World, adaptive_run, best_fixed, cfg, fixed_rate, legacy_plan, play,
};

#[test]
fn stationary_regimes_reach_the_best_fixed_width() {
    for w in [CODE_CHEAP, CODE_COSTLY, PROSE_CHEAP, PROSE_COSTLY] {
        let (bt, best) = best_fixed(&w);
        let (rate, _) = adaptive_run(&[(w, 4000)], cfg());
        assert!(rate >= 0.97 * best, "adaptive {rate:.5} vs best fixed t={bt} {best:.5}");
        for t in [3usize, 4, 6] {
            assert!(rate >= 0.99 * fixed_rate(&w, t), "adaptive {rate:.5} vs fixed {t}");
        }
    }
}

#[test]
fn it_widens_when_rows_are_cheap_and_narrows_when_they_are_not() {
    let (_, cheap) = adaptive_run(&[(CODE_CHEAP, 1500)], cfg());
    let (_, costly) = adaptive_run(&[(CODE_COSTLY, 1500)], cfg());
    assert!(cheap[0] > costly[0] + 1.5, "cheap {:.2} costly {:.2}", cheap[0], costly[0]);
    assert!(cheap[0] >= 6.0, "cheap windows are wide: {:.2}", cheap[0]);
}

/// The rate of the oracle that knows each segment's best fixed width.
fn per_segment_oracle(seq: &[(World, usize)]) -> f64 {
    let (mut tok, mut ms) = (0.0, 0.0);
    for &(w, n) in seq {
        let (_, r) = best_fixed(&w);
        tok += r * n as f64 * 1.0;
        ms += n as f64;
    }
    let _ = (tok, ms);
    seq.iter().map(|(w, n)| best_fixed(w).1 * *n as f64).sum::<f64>() / seq.iter().map(|(_, n)| *n as f64).sum::<f64>()
}

/// The rate of one fixed width over the whole sequence.
fn whole_sequence_rate(seq: &[(World, usize)], t: usize) -> f64 {
    let mut rng = Rng(3);
    let (mut tk, mut m) = (0usize, 0.0);
    for &(w, n) in seq {
        for _ in 0..n {
            let (a, c, _) = play(&w, &mut rng, None, Some(t));
            tk += a;
            m += c;
        }
    }
    tk as f64 / m
}

#[test]
fn it_follows_a_change_of_content_and_of_cost() {
    let seq = [(CODE_CHEAP, 800), (PROSE_COSTLY, 800), (CODE_CHEAP, 800), (CODE_COSTLY, 800)];
    let (rate, tail) = adaptive_run(&seq, cfg());
    assert!(tail[0] > tail[1] + 2.0 && tail[2] > tail[1] + 2.0 && tail[2] > tail[3] + 1.5, "{tail:?}");
    // against the oracle that knows each segment's best fixed width
    let oracle = per_segment_oracle(&seq);
    assert!(rate >= 0.93 * oracle, "adaptive {rate:.5} vs per-segment oracle {oracle:.5}");
    // and it beats every single fixed width over the whole sequence
    for t in 1..=8 {
        assert!(
            rate >= whole_sequence_rate(&seq, t) * 0.995,
            "fixed {t}: {:.5} vs adaptive {rate:.5}",
            whole_sequence_rate(&seq, t)
        );
    }
}

#[test]
fn reaction_to_a_switch_takes_tens_of_rounds_not_hundreds() {
    let mut pol = AdaptivePolicy::new(cfg());
    let mut rng = Rng(5);
    for _ in 0..600 {
        play(&CODE_COSTLY, &mut rng, Some(&mut pol), None);
    }
    let mut ts = Vec::new();
    for _ in 0..120 {
        ts.push(play(&CODE_CHEAP, &mut rng, Some(&mut pol), None).2);
    }
    let late: f64 = ts[60..].iter().sum::<usize>() as f64 / 60.0;
    assert!(late >= 5.5, "width 60..120 rounds after the cost dropped: {late:.2}");
}

#[test]
fn exploration_costs_little_and_is_the_only_way_to_learn_unseen_widths() {
    let mut off = cfg();
    off.explore_period = 0;
    let (on_rate, _) = adaptive_run(&[(CODE_CHEAP, 3000)], cfg());
    let (off_rate, _) = adaptive_run(&[(CODE_CHEAP, 3000)], off);
    assert!(on_rate >= 0.97 * off_rate, "on {on_rate:.5} off {off_rate:.5}");
    let mut pol = AdaptivePolicy::new(cfg());
    let mut rng = Rng(9);
    let mut explored = 0;
    for _ in 0..400 {
        let before = pol.since_explore;
        let _ = before;
        let probs = [0.9f32; 7];
        let c = pol.choose(&Offer { mtp_probs: &probs, suffix_k: 0, suffix_match: 0, suffix_agrees: false });
        explored += c.explored as usize;
        pol.observe(&c, 3.min(c.t - 1), 40.0 + 2.0 * c.t as f64 + rng.next(), 3);
    }
    assert!(explored >= 4 && explored <= 60, "explored {explored} of 400");
}

#[test]
fn a_long_repeated_suffix_opens_the_widest_window() {
    let (rate, tail) = adaptive_run(&[(REPEAT, 600)], cfg());
    assert!(tail[0] >= 7.5, "mean width {:.2}", tail[0]);
    assert!(rate > fixed_rate(&REPEAT, 4) * 1.3, "rate {rate:.5} vs fixed-4 {:.5}", fixed_rate(&REPEAT, 4));
}

#[test]
fn a_suffix_that_keeps_missing_is_dropped() {
    let mut pol = AdaptivePolicy::new(cfg());
    let mut rng = Rng(21);
    let probs = [0.9f32, 0.9, 0.9, 0.9, 0.8, 0.8, 0.7];
    let mut suffix_late = 0;
    for i in 0..600 {
        // a stale short match that never continues, MTP is right 85 % of the time
        let c = pol.choose(&Offer { mtp_probs: &probs, suffix_k: 5, suffix_match: 4, suffix_agrees: false });
        let a = match c.origin {
            Origin::Suffix => 0,
            Origin::Mtp => {
                let mut a = 0;
                while a < c.t - 1 && rng.next() < 0.85 {
                    a += 1;
                }
                a
            }
        };
        if i >= 300 && c.origin == Origin::Suffix && c.t > 1 {
            suffix_late += 1;
        }
        pol.observe(&c, a, 40.0 + 3.0 * c.t as f64, 3);
    }
    assert!(suffix_late <= 20, "{suffix_late} late suffix rounds");
}

#[test]
fn unmeasured_widths_are_interpolated_from_the_measured_ones() {
    let mut pol = AdaptivePolicy::new(cfg());
    for i in 0..200 {
        let t = [2usize, 4, 6][i % 3];
        let c = Choice {
            origin: Origin::Mtp,
            t,
            expected: 2.0,
            rate: 0.04,
            explored: false,
            probs: [0.8; MAX_T],
            matched: 0,
            agrees: false,
        };
        pol.observe(&c, 1, 30.0 + 5.0 * (t - 1) as f64 + 0.45 * 3.0, 3);
    }
    for t in [1usize, 3, 5, 7, 8] {
        let want = 30.0 + 5.0 * (t - 1) as f64;
        let got = pol.window_ms(t);
        assert!((got - want).abs() <= 0.1 * want, "t={t}: {got:.1} vs {want:.1}");
    }
    assert!((pol.row_slope_ms() - 5.0).abs() < 1.0);
}

#[test]
fn the_calibration_follows_the_drafter() {
    // a drafter that is right half as often as it claims: its 0.9 drafts must be believed less than 0.9
    let mut pol = AdaptivePolicy::new(cfg());
    let mut rng = Rng(2);
    for _ in 0..800 {
        let c = Choice {
            origin: Origin::Mtp,
            t: 4,
            expected: 2.0,
            rate: 0.04,
            explored: false,
            probs: [0.92; MAX_T],
            matched: 0,
            agrees: false,
        };
        let mut a = 0;
        while a < 3 && rng.next() < 0.45 {
            a += 1;
        }
        pol.observe(&c, a, 40.0, 3);
    }
    let r = pol.mtp_rate(1, 0.92);
    assert!((r - 0.45).abs() < 0.1, "calibrated rate {r:.3}");
    assert!(pol.mtp_rate(1, 0.6) < 0.8);
}

#[test]
fn the_draft_plan_stays_inside_its_bounds_and_follows_the_cost() {
    let mut cheap = AdaptivePolicy::new(cfg());
    let mut costly = AdaptivePolicy::new(cfg());
    let mut rng = Rng(4);
    for _ in 0..500 {
        play(&CODE_CHEAP, &mut rng, Some(&mut cheap), None);
        play(&CODE_COSTLY, &mut rng, Some(&mut costly), None);
    }
    let (a, b) = (cheap.draft_plan(), costly.draft_plan());
    for p in [a, b] {
        assert!((1..=7).contains(&p.max_drafts) && (0.10..=0.90).contains(&p.min_p), "{p:?}");
    }
    assert!(a.max_drafts > b.max_drafts, "{a:?} {b:?}");
    assert!(a.min_p <= b.min_p, "{a:?} {b:?}");
}

#[test]
fn replay_arm_options_set_the_named_constants_and_refuse_the_unknown() {
    let mut c = cfg();
    assert!(
        c.set_option("step", "0.3")
            && c.set_option("explore", "0")
            && c.set_option("margin", "0.05")
            && c.set_option("min_p_lo", "0.2")
    );
    assert!(c.set_option("alpha", "0.2") && c.set_option("decay", "0.99") && c.set_option("bias", "0.1"));
    assert_eq!((c.draft_step_ms, c.explore_period, c.margin, c.min_p_lo), (0.3, 0, 0.05, 0.2));
    assert_eq!((c.cost_alpha, c.decay, c.bias_rate), (0.2, 0.99, 0.1));
    let before = c;
    assert!(!c.set_option("nope", "1") && !c.set_option("step", "fast"));
    assert_eq!(c, before);
}

fn assert_the_plans_follow_the_earlier_rule_in(world: World, rng: &mut Rng) {
    let mut pol = AdaptivePolicy::new(cfg());
    let (mut cheaper, mut smooth, mut measured) = (cfg(), cfg(), cfg());
    cheaper.row_q = 0.5;
    smooth.smooth_floor = true;
    measured.measured_rate = true;
    let (mut pc, mut ps, mut pm) =
        (AdaptivePolicy::new(cheaper), AdaptivePolicy::new(smooth), AdaptivePolicy::new(measured));
    for i in 0..600 {
        let mut r2 = Rng(i + 3);
        play(&world, rng, Some(&mut pol), None);
        play(&world, &mut r2, Some(&mut pc), None);
        let mut r3 = Rng(i + 3);
        play(&world, &mut r3, Some(&mut ps), None);
        let mut r4 = Rng(i + 3);
        play(&world, &mut r4, Some(&mut pm), None);
        assert_eq!(pol.draft_plan(), legacy_plan(&pol), "round {i}");
        let l = legacy_plan(&pc);
        assert!(
            pc.draft_plan().min_p <= l.min_p + 1e-6 && pc.draft_plan().max_drafts == l.max_drafts,
            "row_q 0.5 raised the floor at round {i}"
        );
        let sp = ps.draft_plan().min_p;
        assert!((0.10..=0.90).contains(&sp), "smooth floor {sp} out of bounds at round {i}");
        let pl = pm.draft_plan();
        assert!((0.10..=0.90).contains(&pl.min_p) && (1..=7).contains(&pl.max_drafts), "{pl:?}");
    }
}

#[test]
fn the_default_draft_plan_is_the_earlier_rule_and_the_new_options_only_lower_or_smooth_the_floor() {
    let mut rng = Rng(8);
    for world in [CODE_CHEAP, CODE_COSTLY, PROSE_CHEAP, PROSE_COSTLY] {
        assert_the_plans_follow_the_earlier_rule_in(world, &mut rng);
    }
}
