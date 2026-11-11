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
const CODE_CHEAP: World =
    World { p_lo: 0.6, p_hi: 1.0, calib: 0.97, base: 30.0, slope: 2.0, suffix_q: 0.0, suffix_len: 0, suffix_match: 0 };
const CODE_COSTLY: World =
    World { p_lo: 0.6, p_hi: 1.0, calib: 0.97, base: 30.0, slope: 11.0, suffix_q: 0.0, suffix_len: 0, suffix_match: 0 };
const PROSE_CHEAP: World =
    World { p_lo: 0.15, p_hi: 0.9, calib: 0.85, base: 30.0, slope: 2.0, suffix_q: 0.0, suffix_len: 0, suffix_match: 0 };
const PROSE_COSTLY: World = World {
    p_lo: 0.15,
    p_hi: 0.9,
    calib: 0.85,
    base: 30.0,
    slope: 11.0,
    suffix_q: 0.0,
    suffix_len: 0,
    suffix_match: 0,
};
const REPEAT: World = World {
    p_lo: 0.5,
    p_hi: 1.0,
    calib: 0.9,
    base: 30.0,
    slope: 3.0,
    suffix_q: 0.995,
    suffix_len: 7,
    suffix_match: 40,
};

/// Number of leading draws below `q`, at most `n`.
fn sim_hits(rng: &mut Rng, q: f64, n: usize) -> usize {
    let mut a = 0;
    while a < n && rng.next() < q {
        a += 1;
    }
    a
}

fn sim_accept_mtp(rng: &mut Rng, world: &World, probs: &[f32], rows: usize) -> usize {
    let mut a = 0;
    while a < rows && rng.next() < (probs[a] as f64 * world.calib).min(0.999) {
        a += 1;
    }
    a
}

fn sim_cost(world: &World, noise: f64, t: usize) -> f64 {
    (world.base + world.slope * (t - 1) as f64) * noise
}

fn play_policy(
    world: &World,
    rng: &mut Rng,
    pol: &mut AdaptivePolicy,
    probs: &[f32],
    noise: f64,
) -> (usize, f64, usize) {
    let offer =
        Offer { mtp_probs: probs, suffix_k: world.suffix_len, suffix_match: world.suffix_match, suffix_agrees: true };
    let c = pol.choose(&offer);
    let a = match c.origin {
        Origin::Mtp => sim_accept_mtp(rng, world, probs, c.t - 1),
        Origin::Suffix => sim_hits(rng, world.suffix_q, c.t - 1),
    };
    let ms = sim_cost(world, noise, c.t) + 0.45 * probs.len().min(4) as f64;
    pol.observe(&c, a, ms, probs.len().min(4));
    (a + 1, ms, c.t)
}

fn play_fixed(world: &World, rng: &mut Rng, t: usize, probs: &[f32], noise: f64) -> (usize, f64, usize) {
    let a = if world.suffix_len > 0 && world.suffix_q > 0.9 && t - 1 <= world.suffix_len {
        sim_hits(rng, world.suffix_q, t - 1)
    } else {
        sim_accept_mtp(rng, world, probs, t - 1)
    };
    (a + 1, sim_cost(world, noise, t) + 0.45 * 3.0, t)
}

/// One policy-driven (`fixed == None`) or fixed-width round; returns (tokens, ms, t).
fn play(
    world: &World,
    rng: &mut Rng,
    policy: Option<&mut AdaptivePolicy>,
    fixed: Option<usize>,
) -> (usize, f64, usize) {
    let max_t = 8;
    let probs: Vec<f32> =
        (0..max_t - 1).map(|_| (world.p_lo + (world.p_hi - world.p_lo) * rng.next()) as f32).collect();
    let noise = 1.0 + 0.04 * (rng.next() - 0.5);
    match (policy, fixed) {
        (Some(pol), _) => play_policy(world, rng, pol, &probs, noise),
        (None, Some(t)) => play_fixed(world, rng, t, &probs, noise),
        _ => unreachable!(),
    }
}
fn fixed_rate(world: &World, t: usize) -> f64 {
    let mut rng = Rng(7);
    let (mut tok, mut ms) = (0usize, 0.0);
    for _ in 0..4000 {
        let (a, m, _) = play(world, &mut rng, None, Some(t));
        tok += a;
        ms += m;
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
            tok += a;
            ms += m;
            sum_t += t;
            if i >= *n / 2 {
                tail += t;
            }
        }
        let _ = sum_t;
        mean_t.push(tail as f64 / (*n - *n / 2) as f64);
    }
    (tok as f64 / ms, mean_t)
}
fn cfg() -> AdaptiveConfig {
    AdaptiveConfig::new(8, 7)
}

/// The earlier rule, kept as the reference: the floor is the lower edge of the first bucket whose calibrated acceptance
/// clears the bar.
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

#[path = "tests/default_ceiling.rs"]
mod default_ceiling;
#[path = "tests/stationary_regimes_reach_the_best.rs"]
mod stationary_regimes_reach_the_best;
