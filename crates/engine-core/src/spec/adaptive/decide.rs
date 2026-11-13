//! The decision of one round: which origin and width to verify, the exploration of neighbouring widths, and how deep
//! the next MTP chain should go.

use super::{
    AdaptivePolicy, Cand, Choice, DraftPlan, MAX_T, N0_BUCKET, Offer, P_BUCKETS, P_EDGES, P_PRIOR, logit, sigmoid,
};

/// The candidate with the highest rate (the first one on a tie).
fn best_candidate(cands: &[Cand]) -> Cand {
    let mut best = cands[0];
    for c in cands {
        if c.rate > best.rate {
            best = *c;
        }
    }
    best
}

/// A neighbouring width (one row more or fewer than `best`) whose model says it is nearly as good.
fn is_neighbour_in_reach(c: &Cand, best: &Cand) -> bool {
    c.t != best.t && (c.t as i64 - best.t as i64).abs() == 1 && !(c.rate < 0.88 * best.rate)
}

/// The decision, with the probabilities and the suffix match the learning needs.
fn choice_of(best: Cand, explored: bool, offer: &Offer<'_>) -> Choice {
    let mut probs = [0.0f32; MAX_T];
    for (d, &p) in offer.mtp_probs.iter().take(MAX_T).enumerate() {
        probs[d] = p;
    }
    Choice {
        origin: best.origin,
        t: best.t,
        expected: best.expected,
        rate: best.rate,
        explored,
        probs,
        matched: offer.suffix_match,
        agrees: offer.suffix_agrees,
    }
}

/// The smallest draft probability at which the calibrated acceptance (linear between the bucket centres) reaches the
/// bar `a_req`; `None` when no bucket does.
fn smooth_floor(rates: &[f64; P_BUCKETS], a_req: f64) -> Option<f64> {
    let centre =
        |b: usize| -> f64 { if b + 1 < P_BUCKETS { 0.5 * (P_EDGES[b] + P_EDGES[b + 1]) as f64 } else { 0.975 } };
    let b = rates.iter().position(|&r| r >= a_req)?;
    if b == 0 {
        return Some(0.0);
    }
    let (c0, c1, r0, r1) = (centre(b - 1), centre(b), rates[b - 1], rates[b]);
    Some(c0 + (c1 - c0) * ((a_req - r0) / (r1 - r0).max(1e-9)).clamp(0.0, 1.0))
}

/// The lower edge of the first bucket whose calibrated acceptance reaches the bar `a_req`.
fn bucket_floor(rates: &[f64; P_BUCKETS], a_req: f64) -> Option<f32> {
    rates.iter().position(|&r| r >= a_req).map(|b| P_EDGES[b])
}

impl AdaptivePolicy {
    /// Keep the previous round's (origin, width) unless the best is clearly better.
    fn keep_previous(&self, cands: &[Cand], best: Cand) -> Cand {
        let Some((o, t)) = self.last else { return best };
        match cands.iter().find(|c| c.origin == o && c.t == t) {
            Some(prev) if prev.rate * (1.0 + self.cfg.margin) >= best.rate => *prev,
            _ => best,
        }
    }

    /// Continue the probe while its width is still on offer; true when it did (and `best` is the probed candidate).
    fn continue_probe(&mut self, cands: &[Cand], best: &mut Cand) -> bool {
        let Some((t, left)) = self.probe else { return false };
        match cands.iter().filter(|c| c.t == t).max_by(|a, b| a.rate.total_cmp(&b.rate)) {
            Some(c) if left > 0 => {
                *best = *c;
                self.probe = Some((t, left - 1));
                true
            }
            _ => {
                self.probe = None;
                false
            }
        }
    }

    /// The width `t` was measured at least three times, the last one within 48 rounds.
    fn measured_lately(&self, t: usize) -> bool {
        self.cost_n[t] >= 3.0 && self.rounds.saturating_sub(self.seen[t]) < 48
    }

    /// `c` has fewer measurements than `p`, or as many and a better rate.
    fn less_measured(&self, c: &Cand, p: &Cand) -> bool {
        self.cost_n[c.t] < self.cost_n[p.t] || (self.cost_n[c.t] == self.cost_n[p.t] && c.rate > p.rate)
    }

    /// The neighbouring width to explore: nearly as good as `best` by the model, and not measured lately.
    fn stale_neighbour(&self, cands: &[Cand], best: Cand) -> Option<Cand> {
        let mut pick: Option<Cand> = None;
        for c in cands {
            if !is_neighbour_in_reach(c, &best) || self.measured_lately(c.t) {
                continue;
            }
            if pick.is_none_or(|p| self.less_measured(c, &p)) {
                pick = Some(*c);
            }
        }
        pick
    }

    /// Exploration: when it is due, a neighbouring width whose model says it is nearly as good, when it has not been
    /// measured lately; the probe of it is armed for the next three rounds.
    fn explore(&mut self, cands: &[Cand], best: Cand) -> Option<Cand> {
        let period = if self.rounds < 24 { (self.cfg.explore_period / 4).max(2) } else { self.cfg.explore_period };
        if self.cfg.explore_period == 0 || self.since_explore < period {
            return None;
        }
        let pick = self.stale_neighbour(cands, best)?;
        self.since_explore = 0;
        self.probe = Some((pick.t, 3));
        Some(pick)
    }

    pub fn choose(&mut self, offer: &Offer<'_>) -> Choice {
        let mut cands = Vec::with_capacity(2 * MAX_T);
        self.candidates(offer, &mut cands);
        let mut best = self.keep_previous(&cands, best_candidate(&cands));
        let mut explored = self.continue_probe(&cands, &mut best);
        self.since_explore += 1;
        if !explored && let Some(p) = self.explore(&cands, best) {
            best = p;
            explored = true;
        }
        choice_of(best, explored, offer)
    }

    // ---- next draft chain -------------------------------------------------------------------------------------

    /// The calibrated acceptance a further draft must promise to be worth producing: `rate * (row_q * row slope + chain
    /// step) / survival` (see `draft_plan`).
    pub fn bar(&self) -> f64 {
        let rate = if self.cfg.measured_rate && self.meas_ms > 0.0 {
            self.meas_tok / self.meas_ms
        } else if self.rate_ewma > 0.0 {
            self.rate_ewma
        } else {
            0.04
        };
        (rate * (self.cfg.row_q * self.row_slope_ms() + self.cfg.draft_step_ms) / self.survive_ewma.max(0.2))
            .clamp(0.0, 0.99)
    }

    /// How deep the next MTP chain should go and the draft probability below which it stops. A chain step costs
    /// `draft_step_ms`; a verified row costs `row_slope_ms` and is worth it when `survival * a / slope` beats the
    /// current tokens-per-ms, so the floor is the smallest draft probability whose calibrated acceptance clears that
    /// bar.
    pub fn draft_plan(&self) -> DraftPlan {
        let max_drafts = ((self.hold_t.ceil() as usize).max(2)).min(self.cfg.max_drafts.max(1));
        let a_req = self.bar();
        let rates: [f64; P_BUCKETS] =
            std::array::from_fn(|b| sigmoid(logit(self.mtp_bucket[b].rate(P_PRIOR[b], N0_BUCKET)) + self.bias_mtp));
        let found = if self.cfg.smooth_floor {
            smooth_floor(&rates, a_req).map(|p| p as f32)
        } else {
            bucket_floor(&rates, a_req)
        };
        let min_p = found.unwrap_or(self.cfg.min_p_hi);
        DraftPlan { max_drafts, min_p: min_p.clamp(self.cfg.min_p_lo, self.cfg.min_p_hi) }
    }
}
