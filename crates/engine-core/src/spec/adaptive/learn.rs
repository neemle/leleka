//! What one finished round teaches the policy: the acceptance cells and biases, the per-width costs and the fit
//! through them, and the running rates the next draft chain is judged by.

use super::{AdaptivePolicy, Choice, MAX_T, Origin, PRIOR_SLOPE, m_bucket, p_bucket};

impl AdaptivePolicy {
    /// The row `j` (1-based) of an MTP window: its draft probability's cell and the global bias learn the outcome.
    fn learn_mtp_row(&mut self, c: &Choice, j: usize, hit: bool) {
        let (decay, eta) = (self.cfg.decay, self.cfg.bias_rate);
        let p = c.probs[j - 1];
        let b = p_bucket(p);
        let predicted = self.mtp_rate(j, p);
        self.mtp_bucket[b].add(hit, decay);
        self.mtp_depth[j.min(MAX_T - 1)][b].add(hit, decay);
        self.bias_mtp = (self.bias_mtp + eta * ((hit as u8 as f64) - predicted)).clamp(-2.5, 2.5);
    }

    /// The row `j` (1-based) of a suffix window: the cell of the match length and the class bias learn the outcome.
    fn learn_suffix_row(&mut self, c: &Choice, j: usize, hit: bool) {
        let (decay, eta) = (self.cfg.decay, self.cfg.bias_rate);
        let (cl, m) = (c.agrees as usize ^ 1, m_bucket(c.matched));
        let predicted = self.suffix_row_rate(j, c.matched, c.agrees);
        if j == 1 {
            self.suf_first[cl][m].add(hit, decay)
        } else {
            self.suf_cont[cl][m].add(hit, decay)
        }
        self.bias_suf[cl] = (self.bias_suf[cl] + eta * ((hit as u8 as f64) - predicted)).clamp(-2.5, 2.5);
    }

    /// Learn the outcome of every tested row of the window, then let the biases fade back to the cell statistics.
    fn learn_rows(&mut self, c: &Choice, accepted: usize) {
        let tested = (accepted + 1).min(c.t - 1);
        for j in 1..=tested {
            let hit = j <= accepted;
            match c.origin {
                Origin::Mtp => self.learn_mtp_row(c, j, hit),
                Origin::Suffix => self.learn_suffix_row(c, j, hit),
            }
        }
        self.bias_mtp *= 0.995;
        for b in &mut self.bias_suf {
            *b *= 0.995;
        }
    }

    /// Fold the measured window cost `y` (ms) of width `t` into the per-width mean. A change of the machine's state
    /// (tier hit rate, CPU leg, context) moves every width: the other widths follow part of the way so they are not
    /// judged by stale numbers.
    fn learn_width_cost(&mut self, t: usize, y: f64) {
        if self.cost_n[t] <= 0.0 {
            self.cost[t] = y;
            return;
        }
        let m = self.cost[t];
        let w = if self.cost_n[t] < 3.0 { 0.35 } else { self.cfg.cost_alpha };
        let yc = y.clamp(0.6 * m, 1.8 * m);
        self.cost[t] = m + w * (yc - m);
        let ratio = yc / m;
        for u in 1..=MAX_T {
            if u != t && self.cost_n[u] > 0.0 {
                self.cost[u] *= 1.0 + 0.5 * w * (ratio - 1.0);
            }
        }
    }

    /// Add the point `(t - 1, y)` to the decayed sums of the line fit.
    fn learn_fit(&mut self, t: usize, y: f64) {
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

    /// The whole round took `round_ms`; its window cost is that less the chain steps.
    fn learn_cost(&mut self, c: &Choice, round_ms: f64, drafts_after: usize) {
        let y = (round_ms - self.cfg.draft_step_ms * drafts_after as f64).max(1.0);
        let t = c.t.clamp(1, MAX_T);
        // a probe that came out clearly cheaper than the model said: the machine is in another state, look further
        // now
        if c.explored && y < 0.9 * self.window_ms(t) {
            self.since_explore = u64::MAX / 2;
        }
        self.learn_width_cost(t, y);
        self.cost_n[t] += 1.0;
        self.seen[t] = self.rounds;
        self.learn_fit(t, y);
    }

    /// `accepted` of the `t-1` offered rows were accepted; `round_ms` is the whole round (verify, commit, emit, draft,
    /// adaptation) and `drafts_after` the MTP drafts that round's chain produced.
    pub fn observe(&mut self, c: &Choice, accepted: usize, round_ms: f64, drafts_after: usize) {
        self.rounds += 1;
        self.learn_rows(c, accepted);
        let timed = round_ms.is_finite() && round_ms > 0.0;
        if timed {
            self.learn_cost(c, round_ms, drafts_after);
        }
        self.drafts_ewma += 0.1 * (drafts_after as f64 - self.drafts_ewma);
        self.hold_t = (c.t as f64).max(self.hold_t * 0.92);
        if c.t > 1 {
            let surv = (c.expected - self.expected_without_last(c)).clamp(0.0, 1.0);
            self.survive_ewma += 0.1 * (surv - self.survive_ewma);
        }
        self.rate_ewma = if self.rate_ewma > 0.0 { self.rate_ewma + 0.1 * (c.rate - self.rate_ewma) } else { c.rate };
        if timed {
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
}
