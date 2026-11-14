//! State and calibration of the adaptive window policy: per-request reset, the acceptance rate of an MTP draft or a
//! suffix row, the per-width cost mean and its fit, and the candidate widths offered to the decision.

use super::{
    AdaptiveConfig, AdaptivePolicy, Cand, Cell, M_BUCKETS, MAX_T, N0_BUCKET, N0_DEPTH, N0_SUFFIX, Offer, Origin,
    P_BUCKETS, P_PRIOR, PRIOR_SLOPE, S_CONT_AGREE, S_CONT_OTHER, S_FIRST_AGREE, S_FIRST_OTHER, logit, m_bucket,
    p_bucket, sigmoid,
};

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

    /// Trust in the per-width mean: it fades as it ages (the machine's state drifts), so a stale width falls back to
    /// what the recent rounds imply.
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
}
