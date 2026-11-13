//! Tests of tests by topic (moved out of the test file by STRA-338):
//! the_default_ceiling_is_the_new_one_and_the_legacy_switch_restores_the_old_policy_exactly,
//! the_smooth_floor_moves_continuously_with_the_bar, a_trace_is_reproducible, stats_line_reports_the_histograms.

use super::{
    AdaptiveConfig, AdaptivePolicy, CODE_COSTLY, FLOOR_CEILING, P_BUCKETS, P_EDGES, PROSE_CHEAP, Rng, RoundFlags,
    SpecStats, cfg, play,
};

fn assert_legacy_is_the_earlier_policy_but_for_the_ceiling(new: AdaptiveConfig, legacy: AdaptiveConfig) {
    // everything but the ceiling is the earlier policy's, field by field
    let earlier = AdaptiveConfig {
        max_t: 8,
        max_drafts: 7,
        margin: 0.02,
        explore_period: 32,
        min_p_lo: 0.10,
        min_p_hi: 0.90,
        draft_step_ms: 0.45,
        cost_alpha: 0.12,
        decay: 0.995,
        bias_rate: 0.06,
        row_q: 1.0,
        smooth_floor: false,
        measured_rate: false,
    };
    assert_eq!(legacy, earlier);
    assert_eq!(new.with_policy(Some("v1")), earlier);
    assert_eq!(new.with_policy(None), new);
    assert_eq!(new.with_policy(Some("current")), new);
}

#[test]
fn the_default_ceiling_is_the_new_one_and_the_legacy_switch_restores_the_old_policy_exactly() {
    let new = AdaptiveConfig::new(8, 7);
    assert_eq!(new.min_p_hi, FLOOR_CEILING);
    let legacy = new.with_policy(Some("legacy"));
    assert_eq!(legacy.min_p_hi, 0.90);
    assert_legacy_is_the_earlier_policy_but_for_the_ceiling(new, legacy);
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
    let mut pol = AdaptivePolicy::new({
        let mut c = cfg();
        c.smooth_floor = true;
        c
    });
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
    s.record(4, 3, RoundFlags { from_lookup: false, was_explored: false }, 50.0);
    s.record(6, 0, RoundFlags { from_lookup: true, was_explored: true }, 60.0);
    let l = s.line();
    assert!(l.contains("rounds=2 tokens=5 tok_per_round=2.500") && l.contains("lookup_rounds=1 explored=1"), "{l}");
    assert!(l.contains("accepted=3/8"), "{l}");
}
