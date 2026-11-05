//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

/// Deterministic generator for the synthetic traces.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}
/// A synthetic content regime: draft probabilities are drawn from `[p_lo, p_hi]` and a draft with probability p is
/// accepted with probability `clamp(p * calib)`; a window of t rows costs `base + slope (t-1)` ms (+ noise).
#[derive(Clone, Copy)]
struct World {
    p_lo: f64,
    p_hi: f64,
    calib: f64,
    base: f64,
    slope: f64,
    suffix_q: f64,
    suffix_len: usize,
    suffix_match: usize,
}
const CODE_CHEAP: World = World { p_lo: 0.6, p_hi: 1.0, calib: 0.97, base: 30.0, slope: 2.0, suffix_q: 0.0, suffix_len: 0, suffix_match: 0 };
const CODE_COSTLY: World = World { p_lo: 0.6, p_hi: 1.0, calib: 0.97, base: 30.0, slope: 11.0, suffix_q: 0.0, suffix_len: 0, suffix_match: 0 };
const PROSE_CHEAP: World = World { p_lo: 0.15, p_hi: 0.9, calib: 0.85, base: 30.0, slope: 2.0, suffix_q: 0.0, suffix_len: 0, suffix_match: 0 };
const PROSE_COSTLY: World = World { p_lo: 0.15, p_hi: 0.9, calib: 0.85, base: 30.0, slope: 11.0, suffix_q: 0.0, suffix_len: 0, suffix_match: 0 };
const REPEAT: World = World { p_lo: 0.5, p_hi: 1.0, calib: 0.9, base: 30.0, slope: 3.0, suffix_q: 0.995, suffix_len: 7, suffix_match: 40 };

/// One policy-driven (`fixed == None`) or fixed-width round; returns (tokens, ms, t).
fn play(world: &World, rng: &mut Rng, policy: Option<&mut AdaptivePolicy>, fixed: Option<usize>) -> (usize, f64, usize) {
    let max_t = 8;
    let probs: Vec<f32> = (0..max_t - 1).map(|_| (world.p_lo + (world.p_hi - world.p_lo) * rng.next()) as f32).collect();
    let hits = |rng: &mut Rng, q: f64, n: usize| -> usize {
        let mut a = 0;
        while a < n && rng.next() < q { a += 1; }
        a
    };
    let accept_mtp = |rng: &mut Rng, rows: usize| -> usize {
        let mut a = 0;
        while a < rows && rng.next() < (probs[a] as f64 * world.calib).min(0.999) { a += 1; }
        a
    };
    let noise = 1.0 + 0.04 * (rng.next() - 0.5);
    let cost = |t: usize| (world.base + world.slope * (t - 1) as f64) * noise;
    match (policy, fixed) {
        (Some(pol), _) => {
            let offer = Offer { mtp_probs: &probs, suffix_k: world.suffix_len, suffix_match: world.suffix_match, suffix_agrees: true };
            let c = pol.choose(&offer);
            let a = match c.origin {
                Origin::Mtp => accept_mtp(rng, c.t - 1),
                Origin::Suffix => hits(rng, world.suffix_q, c.t - 1),
            };
            let ms = cost(c.t) + 0.45 * probs.len().min(4) as f64;
            pol.observe(&c, a, ms, probs.len().min(4));
            (a + 1, ms, c.t)
        }
        (None, Some(t)) => {
            let a = if world.suffix_len > 0 && world.suffix_q > 0.9 && t - 1 <= world.suffix_len {
                hits(rng, world.suffix_q, t - 1)
            } else {
                accept_mtp(rng, t - 1)
            };
            (a + 1, cost(t) + 0.45 * 3.0, t)
        }
        _ => unreachable!(),
    }
}
fn fixed_rate(world: &World, t: usize) -> f64 {
    let mut rng = Rng(7);
    let (mut tok, mut ms) = (0usize, 0.0);
    for _ in 0..4000 {
        let (a, m, _) = play(world, &mut rng, None, Some(t));
        tok += a; ms += m;
    }
    tok as f64 / ms
}
fn best_fixed(world: &World) -> (usize, f64) {
    (1..=8).map(|t| (t, fixed_rate(world, t))).fold((1, 0.0), |b, x| if x.1 > b.1 { x } else { b })
}
fn adaptive_run(world_seq: &[(World, usize)], cfg: AdaptiveConfig) -> (f64, Vec<f64>) {
    let mut pol = AdaptivePolicy::new(cfg);
    let mut rng = Rng(11);
    let (mut tok, mut ms) = (0usize, 0.0);
    let mut mean_t = Vec::new();
    for (w, n) in world_seq {
        let mut sum_t = 0usize;
        let mut tail = 0usize;
        for i in 0..*n {
            let (a, m, t) = play(w, &mut rng, Some(&mut pol), None);
            tok += a; ms += m; sum_t += t;
            if i >= *n / 2 { tail += t; }
        }
        let _ = sum_t;
        mean_t.push(tail as f64 / (*n - *n / 2) as f64);
    }
    (tok as f64 / ms, mean_t)
}
fn cfg() -> AdaptiveConfig {
    AdaptiveConfig::new(8, 7)
}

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

#[test]
fn it_follows_a_change_of_content_and_of_cost() {
    let seq = [(CODE_CHEAP, 800), (PROSE_COSTLY, 800), (CODE_CHEAP, 800), (CODE_COSTLY, 800)];
    let (rate, tail) = adaptive_run(&seq, cfg());
    assert!(tail[0] > tail[1] + 2.0 && tail[2] > tail[1] + 2.0 && tail[2] > tail[3] + 1.5, "{tail:?}");
    // against the oracle that knows each segment's best fixed width
    let (mut tok, mut ms) = (0.0, 0.0);
    for (w, n) in seq {
        let (_, r) = best_fixed(&w);
        tok += r * n as f64 * 1.0;
        ms += n as f64;
    }
    let _ = (tok, ms);
    let oracle: f64 = seq.iter().map(|(w, n)| best_fixed(w).1 * *n as f64).sum::<f64>() / seq.iter().map(|(_, n)| *n as f64).sum::<f64>();
    assert!(rate >= 0.93 * oracle, "adaptive {rate:.5} vs per-segment oracle {oracle:.5}");
    // and it beats every single fixed width over the whole sequence
    let whole = |t: usize| -> f64 {
        let mut rng = Rng(3);
        let (mut tk, mut m) = (0usize, 0.0);
        for (w, n) in seq {
            for _ in 0..n {
                let (a, c, _) = play(&w, &mut rng, None, Some(t));
                tk += a; m += c;
            }
        }
        tk as f64 / m
    };
    for t in 1..=8 {
        assert!(rate >= whole(t) * 0.995, "fixed {t}: {:.5} vs adaptive {rate:.5}", whole(t));
    }
}

#[test]
fn reaction_to_a_switch_takes_tens_of_rounds_not_hundreds() {
    let mut pol = AdaptivePolicy::new(cfg());
    let mut rng = Rng(5);
    for _ in 0..600 { play(&CODE_COSTLY, &mut rng, Some(&mut pol), None); }
    let mut ts = Vec::new();
    for _ in 0..120 { ts.push(play(&CODE_CHEAP, &mut rng, Some(&mut pol), None).2); }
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
            Origin::Mtp => { let mut a = 0; while a < c.t - 1 && rng.next() < 0.85 { a += 1; } a }
        };
        if i >= 300 && c.origin == Origin::Suffix && c.t > 1 { suffix_late += 1; }
        pol.observe(&c, a, 40.0 + 3.0 * c.t as f64, 3);
    }
    assert!(suffix_late <= 20, "{suffix_late} late suffix rounds");
}

#[test]
fn unmeasured_widths_are_interpolated_from_the_measured_ones() {
    let mut pol = AdaptivePolicy::new(cfg());
    for i in 0..200 {
        let t = [2usize, 4, 6][i % 3];
        let c = Choice { origin: Origin::Mtp, t, expected: 2.0, rate: 0.04, explored: false, probs: [0.8; MAX_T], matched: 0, agrees: false };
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
        let c = Choice { origin: Origin::Mtp, t: 4, expected: 2.0, rate: 0.04, explored: false, probs: [0.92; MAX_T], matched: 0, agrees: false };
        let mut a = 0;
        while a < 3 && rng.next() < 0.45 { a += 1; }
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
    assert!(c.set_option("step", "0.3") && c.set_option("explore", "0") && c.set_option("margin", "0.05") && c.set_option("min_p_lo", "0.2"));
    assert!(c.set_option("alpha", "0.2") && c.set_option("decay", "0.99") && c.set_option("bias", "0.1"));
    assert_eq!((c.draft_step_ms, c.explore_period, c.margin, c.min_p_lo), (0.3, 0, 0.05, 0.2));
    assert_eq!((c.cost_alpha, c.decay, c.bias_rate), (0.2, 0.99, 0.1));
    let before = c;
    assert!(!c.set_option("nope", "1") && !c.set_option("step", "fast"));
    assert_eq!(c, before);
}

/// The earlier rule, kept as the reference: the floor is the lower edge of the first bucket whose calibrated acceptance clears the bar.
fn legacy_plan(pol: &AdaptivePolicy) -> DraftPlan {
    let max_drafts = ((pol.hold_t.ceil() as usize).max(2)).min(pol.cfg.max_drafts.max(1));
    let rate = if pol.rate_ewma > 0.0 { pol.rate_ewma } else { 0.04 };
    let a_req = (rate * (pol.row_slope_ms() + pol.cfg.draft_step_ms) / pol.survive_ewma.max(0.2)).clamp(0.0, 0.99);
    let mut min_p = pol.cfg.min_p_hi;
    for b in 0..P_BUCKETS {
        let r = sigmoid(logit(pol.mtp_bucket[b].rate(P_PRIOR[b], N0_BUCKET)) + pol.bias_mtp);
        if r >= a_req {
            min_p = P_EDGES[b];
            break;
        }
    }
    DraftPlan { max_drafts, min_p: min_p.clamp(pol.cfg.min_p_lo, pol.cfg.min_p_hi) }
}

#[test]
fn the_default_draft_plan_is_the_earlier_rule_and_the_new_options_only_lower_or_smooth_the_floor() {
    let mut rng = Rng(8);
    for world in [CODE_CHEAP, CODE_COSTLY, PROSE_CHEAP, PROSE_COSTLY] {
        let mut pol = AdaptivePolicy::new(cfg());
        let (mut cheaper, mut smooth, mut measured) = (cfg(), cfg(), cfg());
        cheaper.row_q = 0.5;
        smooth.smooth_floor = true;
        measured.measured_rate = true;
        let (mut pc, mut ps, mut pm) = (AdaptivePolicy::new(cheaper), AdaptivePolicy::new(smooth), AdaptivePolicy::new(measured));
        for i in 0..600 {
            let mut r2 = Rng(i + 3);
            play(&world, &mut rng, Some(&mut pol), None);
            play(&world, &mut r2, Some(&mut pc), None);
            let mut r3 = Rng(i + 3);
            play(&world, &mut r3, Some(&mut ps), None);
            let mut r4 = Rng(i + 3);
            play(&world, &mut r4, Some(&mut pm), None);
            assert_eq!(pol.draft_plan(), legacy_plan(&pol), "round {i}");
            let l = legacy_plan(&pc);
            assert!(pc.draft_plan().min_p <= l.min_p + 1e-6 && pc.draft_plan().max_drafts == l.max_drafts, "row_q 0.5 raised the floor at round {i}");
            let sp = ps.draft_plan().min_p;
            assert!((0.10..=0.90).contains(&sp), "smooth floor {sp} out of bounds at round {i}");
            let pl = pm.draft_plan();
            assert!((0.10..=0.90).contains(&pl.min_p) && (1..=7).contains(&pl.max_drafts), "{pl:?}");
        }
    }
}

#[test]
fn the_default_ceiling_is_the_new_one_and_the_legacy_switch_restores_the_old_policy_exactly() {
    let new = AdaptiveConfig::new(8, 7);
    assert_eq!(new.min_p_hi, FLOOR_CEILING);
    let legacy = new.with_policy(Some("legacy"));
    assert_eq!(legacy.min_p_hi, 0.90);
    // everything but the ceiling is the earlier policy's, field by field
    let earlier = AdaptiveConfig {
        max_t: 8, max_drafts: 7, margin: 0.02, explore_period: 32, min_p_lo: 0.10, min_p_hi: 0.90, draft_step_ms: 0.45,
        cost_alpha: 0.12, decay: 0.995, bias_rate: 0.06, row_q: 1.0, smooth_floor: false, measured_rate: false,
    };
    assert_eq!(legacy, earlier);
    assert_eq!(new.with_policy(Some("v1")), earlier);
    assert_eq!(new.with_policy(None), new);
    assert_eq!(new.with_policy(Some("current")), new);
    // a request that names a ceiling keeps it in both policies; one that does not gets the policy's
    for (cfg, want) in [(new, FLOOR_CEILING), (legacy, 0.90)] {
        let mut pol = AdaptivePolicy::new(cfg);
        pol.begin_request(0.0);
        assert_eq!(pol.cfg.min_p_hi, want);
        pol.begin_request(0.7);
        assert_eq!(pol.cfg.min_p_hi, 0.7);
        pol.begin_request(0.0);
        assert_eq!(pol.cfg.min_p_hi, want);
    }
    // the chain floor the plan asks for never exceeds the ceiling of the policy
    let mut pol = AdaptivePolicy::new(new);
    pol.begin_request(0.0);
    let mut rng = Rng(5);
    for _ in 0..600 {
        play(&CODE_COSTLY, &mut rng, Some(&mut pol), None);
        assert!(pol.draft_plan().min_p <= FLOOR_CEILING + 1e-6);
    }
}

#[test]
fn the_smooth_floor_moves_continuously_with_the_bar() {
    // synthetic, calibrated tables: the floor must not jump by a bucket for a small change of the bar
    let mut pol = AdaptivePolicy::new({ let mut c = cfg(); c.smooth_floor = true; c });
    for b in 0..P_BUCKETS {
        let centre = if b + 1 < P_BUCKETS { 0.5 * (P_EDGES[b] + P_EDGES[b + 1]) as f64 } else { 0.975 };
        for _ in 0..400 {
            pol.mtp_bucket[b].add(false, 1.0);
        }
        pol.mtp_bucket[b].ok = 400.0 * centre;
    }
    let mut last: Option<f32> = None;
    for step in 0..30 {
        pol.rate_ewma = 0.10 + 0.002 * step as f64;
        pol.survive_ewma = 0.5;
        let p = pol.draft_plan().min_p;
        if let Some(l) = last {
            assert!((p - l).abs() < 0.08, "floor jumped from {l} to {p} at step {step}");
            assert!(p >= l - 1e-6, "floor fell while the bar rose");
        }
        last = Some(p);
    }
}

#[test]
fn a_trace_is_reproducible() {
    let run = || {
        let mut pol = AdaptivePolicy::new(cfg());
        let mut rng = Rng(1);
        (0..300).map(|_| play(&PROSE_CHEAP, &mut rng, Some(&mut pol), None).2).collect::<Vec<_>>()
    };
    assert_eq!(run(), run());
}

#[test]
fn stats_line_reports_the_histograms() {
    let mut s = SpecStats::default();
    s.record(4, 3, false, false, 50.0);
    s.record(6, 0, true, true, 60.0);
    let l = s.line();
    assert!(l.contains("rounds=2 tokens=5 tok_per_round=2.500") && l.contains("lookup_rounds=1 explored=1"), "{l}");
    assert!(l.contains("accepted=3/8"), "{l}");
}
