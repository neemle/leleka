//! Moved out of the parent module by STRA-338: impl AdaptivePolicy.

#[allow(unused_imports)]
use super::*;

impl AdaptivePolicy {
    pub fn new(cfg: AdaptiveConfig) -> Self {
        Self {
            cfg,
            hi_default: cfg.min_p_hi,
            mtp_bucket: [Cell::default(); P_BUCKETS],
            mtp_depth: [[Cell::default(); P_BUCKETS]; MAX_T],
            suf_first: [[Cell::default(); M_BUCKETS]; 2],
            suf_cont: [[Cell::default(); M_BUCKETS]; 2],
            bias_mtp: 0.0,
            bias_suf: [0.0; 2],
            cost: [0.0; MAX_T + 1],
            cost_n: [0.0; MAX_T + 1],
            seen: [0; MAX_T + 1],
            fitstat: [0.0; 6],
            rounds: 0,
            since_explore: 0,
            last: None,
            probe: None,
            hold_t: 4.0,
            drafts_ewma: 3.0,
            survive_ewma: 0.5,
            rate_ewma: 0.0,
            meas_tok: 0.0,
            meas_ms: 0.0,
        }
    }
    pub fn config(&self) -> &AdaptiveConfig {
        &self.cfg
    }
    pub fn rounds(&self) -> u64 {
        self.rounds
    }
    /// A new request: the content changes, so the fast biases restart (the cell statistics and the costs persist).
    /// `min_p`: the request's chain floor, the policy's upper bound (0 = none given: the default bound).
    pub fn begin_request(&mut self, min_p: f32) {
        self.cfg.min_p_hi =
            if min_p > 0.0 && min_p.is_finite() { min_p.max(self.cfg.min_p_lo) } else { self.hi_default };
        self.bias_mtp = 0.0;
        self.bias_suf = [0.0; 2];
        self.last = None;
        self.probe = None;
        self.hold_t = self.hold_t.max(4.0);
    }

    // ---- acceptance -------------------------------------------------------------------------------------------

    /// Calibrated acceptance of MTP draft number `depth` (1-based) with own probability `p`, given the earlier ones.
    pub fn mtp_rate(&self, depth: usize, p: f32) -> f64 {
        let b = p_bucket(p);
        let base = self.mtp_bucket[b].rate(P_PRIOR[b], N0_BUCKET);
        let r = self.mtp_depth[depth.min(MAX_T - 1)][b].rate(base, N0_DEPTH);
        sigmoid(logit(r) + self.bias_mtp)
    }
    pub(super) fn suffix_row_rate(&self, row: usize, matched: usize, agrees: bool) -> f64 {
        let (c, m) = (agrees as usize ^ 1, m_bucket(matched));
        let r = if row == 1 {
            let prior = if agrees { S_FIRST_AGREE[m] } else { S_FIRST_OTHER[m] };
            self.suf_first[c][m].rate(prior, N0_SUFFIX)
        } else {
            let prior = if agrees { S_CONT_AGREE[m] } else { S_CONT_OTHER[m] };
            self.suf_cont[c][m].rate(prior, N0_SUFFIX)
        };
        sigmoid(logit(r) + self.bias_suf[c])
    }

    // ---- cost -------------------------------------------------------------------------------------------------

    /// Trust in the per-width mean: it fades as it ages (the machine's state drifts), so a stale width falls back to what
    /// the recent rounds imply.
    pub(super) fn weight(&self, t: usize) -> f64 {
        let age = self.rounds.saturating_sub(self.seen[t]) as f64;
        self.cost_n[t].min(10.0) * (-age / 24.0).exp()
    }
    /// `y = a + c x` (x = t-1) through the recent rounds (forgetting 0.97 per round) with the slope pulled toward a
    /// typical 15 % of the level per row, so a run at one width still extrapolates sensibly.
    pub(super) fn fit(&self) -> Option<(f64, f64)> {
        let [sw, sx, sxx, sy, sxy, sr] = self.fitstat;
        if sw <= 1e-6 {
            return None;
        }
        let c0 = PRIOR_SLOPE * sr / sw;
        let lambda = 6.0;
        // minimise sum w (y - a - c x)^2 + lambda (c - c0)^2
        let (m11, m12, m22) = (sw, sx, sxx + lambda);
        let (b1, b2) = (sy, sxy + lambda * c0);
        let det = m11 * m22 - m12 * m12;
        if det.abs() < 1e-9 {
            return Some((sy / sw, c0));
        }
        let a = (b1 * m22 - b2 * m12) / det;
        let c = (m11 * b2 - m12 * b1) / det;
        Some((a, c.max(0.0)))
    }
    /// Expected ms of a t-row window (excluding the chain).
    pub fn window_ms(&self, t: usize) -> f64 {
        let t = t.clamp(1, MAX_T);
        let fit = self.fit().map_or(40.0 * (1.0 + PRIOR_SLOPE * (t - 1) as f64), |(a, c)| a + c * (t - 1) as f64);
        let wt = self.weight(t);
        let w = wt / (wt + 4.0);
        (w * self.cost[t] + (1.0 - w) * fit).max(1.0)
    }
    /// ms per extra row.
    pub fn row_slope_ms(&self) -> f64 {
        self.fit().map_or(8.0, |(_, c)| c.max(0.2))
    }

    // ---- decision ---------------------------------------------------------------------------------------------

    pub(super) fn candidates(&self, offer: &Offer<'_>, out: &mut Vec<Cand>) {
        let overhead = self.cfg.draft_step_ms * self.drafts_ewma;
        let w1 = self.window_ms(1) + overhead;
        out.push(Cand { origin: Origin::Mtp, t: 1, expected: 1.0, rate: 1.0 / w1 });
        let (mut e, mut cum) = (1.0, 1.0);
        for (j, &p) in offer.mtp_probs.iter().enumerate().take(self.cfg.max_t - 1) {
            cum *= self.mtp_rate(j + 1, p);
            e += cum;
            let t = j + 2;
            out.push(Cand { origin: Origin::Mtp, t, expected: e, rate: e / (self.window_ms(t) + overhead) });
        }
        if offer.suffix_k > 0 {
            let (mut e, mut cum) = (1.0, 1.0);
            for row in 1..=offer.suffix_k.min(self.cfg.max_t - 1) {
                cum *= self.suffix_row_rate(row, offer.suffix_match, offer.suffix_agrees);
                e += cum;
                let t = row + 1;
                out.push(Cand { origin: Origin::Suffix, t, expected: e, rate: e / (self.window_ms(t) + overhead) });
            }
        }
    }

    pub fn choose(&mut self, offer: &Offer<'_>) -> Choice {
        let mut cands = Vec::with_capacity(2 * MAX_T);
        self.candidates(offer, &mut cands);
        let mut best = cands[0];
        for c in &cands {
            if c.rate > best.rate {
                best = *c;
            }
        }
        // hysteresis: keep the previous round's (origin, width) unless the best is clearly better
        if let Some((o, t)) = self.last {
            if let Some(prev) = cands.iter().find(|c| c.origin == o && c.t == t) {
                if prev.rate * (1.0 + self.cfg.margin) >= best.rate {
                    best = *prev;
                }
            }
        }
        // exploration: a neighbouring width whose model says it is nearly as good, when it has not been measured lately
        let mut explored = false;
        if let Some((t, left)) = self.probe {
            // continue the probe while its width is still on offer
            match cands.iter().filter(|c| c.t == t).max_by(|a, b| a.rate.total_cmp(&b.rate)) {
                Some(c) if left > 0 => {
                    best = *c;
                    explored = true;
                    self.probe = Some((t, left - 1));
                }
                _ => self.probe = None,
            }
        }
        self.since_explore += 1;
        let period = if self.rounds < 24 { (self.cfg.explore_period / 4).max(2) } else { self.cfg.explore_period };
        if self.cfg.explore_period > 0 && !explored && self.since_explore >= period {
            let mut pick: Option<Cand> = None;
            for c in &cands {
                if c.t == best.t || (c.t as i64 - best.t as i64).abs() != 1 || c.rate < 0.88 * best.rate {
                    continue;
                }
                let stale = self.rounds.saturating_sub(self.seen[c.t]);
                if self.cost_n[c.t] >= 3.0 && stale < 48 {
                    continue;
                }
                if pick.is_none_or(|p| {
                    self.cost_n[c.t] < self.cost_n[p.t] || (self.cost_n[c.t] == self.cost_n[p.t] && c.rate > p.rate)
                }) {
                    pick = Some(*c);
                }
            }
            if let Some(p) = pick {
                best = p;
                explored = true;
                self.since_explore = 0;
                self.probe = Some((p.t, 3));
            }
        }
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

    // ---- learning ---------------------------------------------------------------------------------------------

    /// `accepted` of the `t-1` offered rows were accepted; `round_ms` is the whole round (verify, commit, emit, draft,
    /// adaptation) and `drafts_after` the MTP drafts that round's chain produced.
    pub fn observe(&mut self, c: &Choice, accepted: usize, round_ms: f64, drafts_after: usize) {
        self.rounds += 1;
        let tested = (accepted + 1).min(c.t - 1);
        let (decay, eta) = (self.cfg.decay, self.cfg.bias_rate);
        for j in 1..=tested {
            let hit = j <= accepted;
            match c.origin {
                Origin::Mtp => {
                    let p = c.probs[j - 1];
                    let b = p_bucket(p);
                    let predicted = self.mtp_rate(j, p);
                    self.mtp_bucket[b].add(hit, decay);
                    self.mtp_depth[j.min(MAX_T - 1)][b].add(hit, decay);
                    self.bias_mtp = (self.bias_mtp + eta * ((hit as u8 as f64) - predicted)).clamp(-2.5, 2.5);
                }
                Origin::Suffix => {
                    let (cl, m) = (c.agrees as usize ^ 1, m_bucket(c.matched));
                    let predicted = self.suffix_row_rate(j, c.matched, c.agrees);
                    if j == 1 {
                        self.suf_first[cl][m].add(hit, decay)
                    } else {
                        self.suf_cont[cl][m].add(hit, decay)
                    }
                    self.bias_suf[cl] = (self.bias_suf[cl] + eta * ((hit as u8 as f64) - predicted)).clamp(-2.5, 2.5);
                }
            }
        }
        // the bias fades back to the cell statistics
        self.bias_mtp *= 0.995;
        for b in &mut self.bias_suf {
            *b *= 0.995;
        }
        if round_ms.is_finite() && round_ms > 0.0 {
            let y = (round_ms - self.cfg.draft_step_ms * drafts_after as f64).max(1.0);
            let t = c.t.clamp(1, MAX_T);
            // a probe that came out clearly cheaper than the model said: the machine is in another state, look further now
            if c.explored && y < 0.9 * self.window_ms(t) {
                self.since_explore = u64::MAX / 2;
            }
            if self.cost_n[t] <= 0.0 {
                self.cost[t] = y;
            } else {
                let m = self.cost[t];
                let w = if self.cost_n[t] < 3.0 { 0.35 } else { self.cfg.cost_alpha };
                let yc = y.clamp(0.6 * m, 1.8 * m);
                self.cost[t] = m + w * (yc - m);
                // a change of the machine's state (tier hit rate, CPU leg, context) moves every width: the other
                // widths follow part of the way so they are not judged by stale numbers
                let ratio = yc / m;
                for u in 1..=MAX_T {
                    if u != t && self.cost_n[u] > 0.0 {
                        self.cost[u] *= 1.0 + 0.5 * w * (ratio - 1.0);
                    }
                }
            }
            self.cost_n[t] += 1.0;
            self.seen[t] = self.rounds;
            let x = (t - 1) as f64;
            let f = &mut self.fitstat;
            for v in f.iter_mut() {
                *v *= 0.97;
            }
            f[0] += 1.0;
            f[1] += x;
            f[2] += x * x;
            f[3] += y;
            f[4] += x * y;
            f[5] += y / (1.0 + PRIOR_SLOPE * x);
        }
        self.drafts_ewma += 0.1 * (drafts_after as f64 - self.drafts_ewma);
        self.hold_t = (c.t as f64).max(self.hold_t * 0.92);
        let surv = if c.t > 1 { (c.expected - self.expected_without_last(c)).clamp(0.0, 1.0) } else { 0.0 };
        if c.t > 1 {
            self.survive_ewma += 0.1 * (surv - self.survive_ewma);
        }
        self.rate_ewma = if self.rate_ewma > 0.0 { self.rate_ewma + 0.1 * (c.rate - self.rate_ewma) } else { c.rate };
        if round_ms.is_finite() && round_ms > 0.0 {
            self.meas_tok = 0.95 * self.meas_tok + (accepted + 1) as f64;
            self.meas_ms = 0.95 * self.meas_ms + round_ms;
        }
        self.last = Some((c.origin, c.t));
    }
    /// E of the chosen window without its last row (`expected` is a prefix sum of the cumulative acceptances).
    pub(super) fn expected_without_last(&self, c: &Choice) -> f64 {
        let (mut e, mut cum) = (1.0, 1.0);
        for j in 1..c.t - 1 {
            cum *= match c.origin {
                Origin::Mtp => self.mtp_rate(j, c.probs[j - 1]),
                Origin::Suffix => self.suffix_row_rate(j, c.matched, c.agrees),
            };
            e += cum;
        }
        e
    }

    // ---- next draft chain -------------------------------------------------------------------------------------

    /// The calibrated acceptance a further draft must promise to be worth producing: `rate * (row_q * row slope + chain step) / survival` (see `draft_plan`).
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
    /// `draft_step_ms`; a verified row costs `row_slope_ms` and is worth it when `survival * a / slope` beats the current
    /// tokens-per-ms, so the floor is the smallest draft probability whose calibrated acceptance clears that bar.
    pub fn draft_plan(&self) -> DraftPlan {
        let max_drafts = ((self.hold_t.ceil() as usize).max(2)).min(self.cfg.max_drafts.max(1));
        let a_req = self.bar();
        let rates: [f64; P_BUCKETS] =
            std::array::from_fn(|b| sigmoid(logit(self.mtp_bucket[b].rate(P_PRIOR[b], N0_BUCKET)) + self.bias_mtp));
        let mut min_p = self.cfg.min_p_hi;
        if self.cfg.smooth_floor {
            // the smallest p at which the calibrated acceptance (linear between the bucket centres) reaches the bar
            let centre = |b: usize| -> f64 {
                if b + 1 < P_BUCKETS { 0.5 * (P_EDGES[b] + P_EDGES[b + 1]) as f64 } else { 0.975 }
            };
            let mut found = None;
            for b in 0..P_BUCKETS {
                if rates[b] >= a_req {
                    found = Some(if b == 0 {
                        0.0
                    } else {
                        let (c0, c1, r0, r1) = (centre(b - 1), centre(b), rates[b - 1], rates[b]);
                        c0 + (c1 - c0) * ((a_req - r0) / (r1 - r0).max(1e-9)).clamp(0.0, 1.0)
                    });
                    break;
                }
            }
            if let Some(p) = found {
                min_p = p as f32;
            }
        } else {
            for b in 0..P_BUCKETS {
                if rates[b] >= a_req {
                    min_p = P_EDGES[b];
                    break;
                }
            }
        }
        DraftPlan { max_drafts, min_p: min_p.clamp(self.cfg.min_p_lo, self.cfg.min_p_hi) }
    }
}
