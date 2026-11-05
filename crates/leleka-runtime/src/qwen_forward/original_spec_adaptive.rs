//! Adaptive speculative window (flag-gated, `LELEKA_SPEC_ADAPTIVE=on`; design in `docs/adaptive-spec.md`).
//!
//! The Original verifies a fixed window: the MTP chain stops at `--spec-min-p`, the suffix drafter is a yes/no
//! alternative chosen by `DraftPolicy`. This policy instead picks, per round, the number of rows to verify and the
//! draft source by maximising  E[tokens committed by the round] / T(t)  where
//!   * E(t) = 1 + sum_{j<t} prod_{i<=j} a_i  with a_i the CALIBRATED probability that draft i is accepted given that
//!     drafts 1..i-1 were (online estimates, below),
//!   * T(t) the measured round time of a t-row window (windows are separate graphs; unmeasured widths come from a
//!     two-parameter fit through the measured ones).
//! Verification is untouched: whatever the policy picks, the target still checks every row, so the committed tokens are
//! exactly those of any other window (up to the batch-rounding envelope of the verifier itself).
//!
//! Estimators (all decayed counts, no randomness, so a trace is reproducible):
//!   * MTP draft i with own probability p: `a = cell[depth][bucket(p)]`, shrunk toward the depth-independent
//!     `cell[bucket(p)]`, shrunk toward a prior calibrated from the bucket centre; plus a fast scalar logit bias that
//!     tracks the current content (code edit vs prose vs tool-call JSON) with a rate of a few rounds.
//!   * suffix rows: first row and continuation rows by match-length bucket, separately for suffix tokens that AGREE with
//!     the MTP's first draft and for those that do not (the Original only ever used the agreeing ones).
//!   * T(t): decayed mean of (round ms - draft ms) per width, winsorised, blended with a fit `a + c (t-1)` whose slope
//!     is ridge-regularised toward a typical value; the slope is what the expert tier / CPU pool / PCIe state shows up as.
use super::original_spec_policy::MAX_T;

const P_BUCKETS: usize = 8;
const P_EDGES: [f32; P_BUCKETS + 1] = [0.0, 0.25, 0.4, 0.55, 0.7, 0.8, 0.9, 0.95, f32::INFINITY];
/// Acceptance prior of a bucket (slightly under its centre: drafts are a little over-confident).
const P_PRIOR: [f64; P_BUCKETS] = [0.12, 0.28, 0.42, 0.57, 0.70, 0.80, 0.88, 0.95];
const M_BUCKETS: usize = 5;
/// First-row / continuation-row acceptance prior of a suffix match, by match-length bucket (<6, <12, <24, <48, 48+).
const S_FIRST_AGREE: [f64; M_BUCKETS] = [0.75, 0.88, 0.93, 0.96, 0.97];
const S_FIRST_OTHER: [f64; M_BUCKETS] = [0.25, 0.35, 0.45, 0.55, 0.65];
const S_CONT_AGREE: [f64; M_BUCKETS] = [0.88, 0.93, 0.96, 0.97, 0.98];
const S_CONT_OTHER: [f64; M_BUCKETS] = [0.75, 0.85, 0.90, 0.93, 0.95];
/// Upper bound of the chain's confidence floor when the request carries none (`spec_min_p` 0, the product profile). The computed floor (`draft_plan`) is the
/// lower edge of the first probability bucket whose calibrated acceptance clears the bar of a further draft; at 245k context (1.8 ms per verified row, a faster
/// draft round) that bar sits at the acceptance of the 0.7-0.8 bucket, so the floor flips between 0.7 and 0.8 and every flip prunes a tenth of the chain's
/// continuations, drafts that the verify-time choice (calibrated acceptance of the actual row, a better-informed test than one draft's own probability)
/// would have kept. A lower ceiling leaves that choice to `choose`. `LELEKA_SPEC_POLICY=legacy` restores [`FLOOR_CEILING_LEGACY`].
pub(crate) const FLOOR_CEILING: f32 = 0.60;
/// The ceiling the policy shipped with (a request with `spec_min_p` 0 meant 0.9).
pub(crate) const FLOOR_CEILING_LEGACY: f32 = 0.90;
const N0_BUCKET: f64 = 6.0;
const N0_DEPTH: f64 = 10.0;
const N0_SUFFIX: f64 = 4.0;
/// Typical extra cost per verified row as a fraction of the one-row window (docs/roofline.md: chain 8 + 1.6 T ms plus the expert
/// misses; about 0.12-0.2 with a converged tier, more with a cold one). Only the prior of the slope fit.
const PRIOR_SLOPE: f64 = 0.15;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Origin {
    Mtp,
    Suffix,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AdaptiveConfig {
    /// Widest window (rows) the verifier can run.
    pub(crate) max_t: usize,
    /// Cap of the MTP chain (drafts).
    pub(crate) max_drafts: usize,
    /// Relative advantage a new width needs over the previous round's width.
    pub(crate) margin: f64,
    /// Rounds between exploration probes of an adjacent width (0 = never).
    pub(crate) explore_period: u64,
    /// Chain stop floor bounds. `min_p_hi` is the operator's static value (the policy only lowers it).
    pub(crate) min_p_lo: f32,
    pub(crate) min_p_hi: f32,
    /// Cost of one MTP chain step in ms (the round time contains the chain; it is not a property of the window width).
    pub(crate) draft_step_ms: f64,
    /// Weight of a new round time in the width cost.
    pub(crate) cost_alpha: f64,
    /// Decay applied to a cell on each update.
    pub(crate) decay: f64,
    /// Rate of the fast content bias.
    pub(crate) bias_rate: f64,
    /// Share of a verified row's cost that a DRAFTED row is expected to cost: a draft is produced for `draft_step_ms` and is verified (pays the row slope) only when
    /// the next round chooses it (1.0 = the earlier rule, every produced draft is verified).
    pub(crate) row_q: f64,
    /// The draft floor follows the calibrated acceptance curve continuously (linear between the bucket centres) instead of jumping between the bucket edges.
    pub(crate) smooth_floor: bool,
    /// The draft floor's bar uses the measured token rate of the recent rounds instead of the rate the chosen candidate was predicted to have.
    pub(crate) measured_rate: bool,
}
impl AdaptiveConfig {
    pub(crate) fn new(max_t: usize, max_drafts: usize) -> Self {
        let max_t = max_t.clamp(1, MAX_T);
        Self {
            max_t,
            max_drafts: max_drafts.min(max_t - 1),
            margin: 0.02,
            explore_period: 32,
            min_p_lo: 0.10,
            min_p_hi: FLOOR_CEILING,
            draft_step_ms: 0.45,
            cost_alpha: 0.12,
            decay: 0.995,
            bias_rate: 0.06,
            row_q: 1.0,
            smooth_floor: false,
            measured_rate: false,
        }
    }
    /// `LELEKA_SPEC_EXPLORE` (period), `_MARGIN`, `_MIN_P_LO`, `_DRAFT_STEP_MS`, `_COST_ALPHA`, `_DECAY`, `_BIAS_RATE`, `_FLOOR_CEILING`; `LELEKA_SPEC_POLICY=legacy`
    /// first restores the constants the policy shipped with before the draft-round change (see [`Self::with_policy`]).
    pub(crate) fn from_environment(mut self) -> Self {
        fn num<T: std::str::FromStr>(name: &str) -> Option<T> {
            std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
        }
        self = self.with_policy(std::env::var("LELEKA_SPEC_POLICY").ok().as_deref());
        if let Some(v) = num("LELEKA_SPEC_FLOOR_CEILING") { self.min_p_hi = v; }
        if let Some(v) = num("LELEKA_SPEC_EXPLORE") { self.explore_period = v; }
        if let Some(v) = num("LELEKA_SPEC_MARGIN") { self.margin = v; }
        if let Some(v) = num("LELEKA_SPEC_MIN_P_LO") { self.min_p_lo = v; }
        if let Some(v) = num("LELEKA_SPEC_DRAFT_STEP_MS") { self.draft_step_ms = v; }
        if let Some(v) = num("LELEKA_SPEC_COST_ALPHA") { self.cost_alpha = v; }
        if let Some(v) = num("LELEKA_SPEC_DECAY") { self.decay = v; }
        if let Some(v) = num("LELEKA_SPEC_BIAS_RATE") { self.bias_rate = v; }
        self
    }
    /// `LELEKA_SPEC_POLICY`: unset / `current` = the defaults of [`Self::new`]; `legacy` (also `v1`) = the constants of the earlier policy (the draft-floor ceiling 0.9).
    pub(crate) fn with_policy(mut self, policy: Option<&str>) -> Self {
        if matches!(policy.map(str::trim), Some("legacy" | "v1")) {
            self.min_p_hi = FLOOR_CEILING_LEGACY;
        }
        self
    }
    /// One named constant of a replay arm (`adaptive@0~step=0.3~explore=0`, `OriginalServeSettings::arms_from_environment`): the same
    /// constants as the `LELEKA_SPEC_*` variables, so that policy variants can be compared inside one process on the same forced text.
    /// False when the key or the value is not understood.
    pub(crate) fn set_option(&mut self, key: &str, value: &str) -> bool {
        let Ok(v) = value.trim().parse::<f64>() else { return false };
        match key {
            "explore" => self.explore_period = v as u64,
            "margin" => self.margin = v,
            "min_p_lo" => self.min_p_lo = v as f32,
            "step" => self.draft_step_ms = v,
            "alpha" => self.cost_alpha = v,
            "decay" => self.decay = v,
            "bias" => self.bias_rate = v,
            "ceil" => self.min_p_hi = v as f32,
            "rowq" => self.row_q = v,
            "smooth" => self.smooth_floor = v != 0.0,
            "measured" => self.measured_rate = v != 0.0,
            _ => return false,
        }
        true
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct Cell {
    ok: f64,
    n: f64,
}
impl Cell {
    fn rate(&self, prior: f64, n0: f64) -> f64 {
        (self.ok + n0 * prior) / (self.n + n0)
    }
    fn add(&mut self, hit: bool, decay: f64) {
        self.ok = self.ok * decay + if hit { 1.0 } else { 0.0 };
        self.n = self.n * decay + 1.0;
    }
}

fn p_bucket(p: f32) -> usize {
    (1..P_BUCKETS).find(|&b| p < P_EDGES[b]).map_or(P_BUCKETS - 1, |b| b - 1)
}
fn m_bucket(n: usize) -> usize {
    if n < 6 { 0 } else if n < 12 { 1 } else if n < 24 { 2 } else if n < 48 { 3 } else { 4 }
}
fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-4, 1.0 - 1e-4);
    (p / (1.0 - p)).ln()
}
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// What the drafters offer this round.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Offer<'a> {
    /// Probabilities of the drafted MTP tokens, in chain order (so `len() + 1` rows are available).
    pub(crate) mtp_probs: &'a [f32],
    /// Suffix continuation tokens available (0 = none), the length of the match behind them, and whether the first of
    /// them equals the MTP's first draft.
    pub(crate) suffix_k: usize,
    pub(crate) suffix_match: usize,
    pub(crate) suffix_agrees: bool,
}

/// The decision of one round and what `observe` needs to learn from it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Choice {
    pub(crate) origin: Origin,
    /// Rows verified (1 = the input token alone).
    pub(crate) t: usize,
    pub(crate) expected: f64,
    pub(crate) rate: f64,
    pub(crate) explored: bool,
    probs: [f32; MAX_T],
    matched: usize,
    agrees: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DraftPlan {
    pub(crate) max_drafts: usize,
    pub(crate) min_p: f32,
}

#[derive(Clone, Copy, Debug)]
struct Cand {
    origin: Origin,
    t: usize,
    expected: f64,
    rate: f64,
}

#[derive(Clone)]
pub(crate) struct AdaptivePolicy {
    cfg: AdaptiveConfig,
    hi_default: f32,
    mtp_bucket: [Cell; P_BUCKETS],
    mtp_depth: [[Cell; P_BUCKETS]; MAX_T],
    suf_first: [[Cell; M_BUCKETS]; 2],
    suf_cont: [[Cell; M_BUCKETS]; 2],
    bias_mtp: f64,
    bias_suf: [f64; 2],
    cost: [f64; MAX_T + 1],
    cost_n: [f64; MAX_T + 1],
    seen: [u64; MAX_T + 1],
    /// Forgetting sufficient statistics [sum w, sum w x, sum w x^2, sum w y, sum w x y, sum w y/(1+0.3x)] of (t-1, ms).
    fitstat: [f64; 6],
    rounds: u64,
    since_explore: u64,
    last: Option<(Origin, usize)>,
    /// A probe in progress: the width being measured and how many more rounds it runs (a single sample moves a decayed mean too little).
    probe: Option<(usize, u32)>,
    hold_t: f64,
    drafts_ewma: f64,
    survive_ewma: f64,
    rate_ewma: f64,
    /// Decayed tokens and ms of the recent rounds (their ratio is the measured token rate).
    meas_tok: f64,
    meas_ms: f64,
}

impl AdaptivePolicy {
    pub(crate) fn new(cfg: AdaptiveConfig) -> Self {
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
    pub(crate) fn config(&self) -> &AdaptiveConfig {
        &self.cfg
    }
    pub(crate) fn rounds(&self) -> u64 {
        self.rounds
    }
    /// A new request: the content changes, so the fast biases restart (the cell statistics and the costs persist).
    /// `min_p`: the request's chain floor, the policy's upper bound (0 = none given: the default bound).
    pub(crate) fn begin_request(&mut self, min_p: f32) {
        self.cfg.min_p_hi = if min_p > 0.0 && min_p.is_finite() { min_p.max(self.cfg.min_p_lo) } else { self.hi_default };
        self.bias_mtp = 0.0;
        self.bias_suf = [0.0; 2];
        self.last = None;
        self.probe = None;
        self.hold_t = self.hold_t.max(4.0);
    }

    // ---- acceptance -------------------------------------------------------------------------------------------

    /// Calibrated acceptance of MTP draft number `depth` (1-based) with own probability `p`, given the earlier ones.
    pub(crate) fn mtp_rate(&self, depth: usize, p: f32) -> f64 {
        let b = p_bucket(p);
        let base = self.mtp_bucket[b].rate(P_PRIOR[b], N0_BUCKET);
        let r = self.mtp_depth[depth.min(MAX_T - 1)][b].rate(base, N0_DEPTH);
        sigmoid(logit(r) + self.bias_mtp)
    }
    fn suffix_row_rate(&self, row: usize, matched: usize, agrees: bool) -> f64 {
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
    fn weight(&self, t: usize) -> f64 {
        let age = self.rounds.saturating_sub(self.seen[t]) as f64;
        self.cost_n[t].min(10.0) * (-age / 24.0).exp()
    }
    /// `y = a + c x` (x = t-1) through the recent rounds (forgetting 0.97 per round) with the slope pulled toward a
    /// typical 15 % of the level per row, so a run at one width still extrapolates sensibly.
    fn fit(&self) -> Option<(f64, f64)> {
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
    pub(crate) fn window_ms(&self, t: usize) -> f64 {
        let t = t.clamp(1, MAX_T);
        let fit = self.fit().map_or(40.0 * (1.0 + PRIOR_SLOPE * (t - 1) as f64), |(a, c)| a + c * (t - 1) as f64);
        let wt = self.weight(t);
        let w = wt / (wt + 4.0);
        (w * self.cost[t] + (1.0 - w) * fit).max(1.0)
    }
    /// ms per extra row.
    pub(crate) fn row_slope_ms(&self) -> f64 {
        self.fit().map_or(8.0, |(_, c)| c.max(0.2))
    }

    // ---- decision ---------------------------------------------------------------------------------------------

    fn candidates(&self, offer: &Offer<'_>, out: &mut Vec<Cand>) {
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

    pub(crate) fn choose(&mut self, offer: &Offer<'_>) -> Choice {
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
                if pick.is_none_or(|p| self.cost_n[c.t] < self.cost_n[p.t] || (self.cost_n[c.t] == self.cost_n[p.t] && c.rate > p.rate)) {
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
        Choice { origin: best.origin, t: best.t, expected: best.expected, rate: best.rate, explored, probs, matched: offer.suffix_match, agrees: offer.suffix_agrees }
    }

    // ---- learning ---------------------------------------------------------------------------------------------

    /// `accepted` of the `t-1` offered rows were accepted; `round_ms` is the whole round (verify, commit, emit, draft,
    /// adaptation) and `drafts_after` the MTP drafts that round's chain produced.
    pub(crate) fn observe(&mut self, c: &Choice, accepted: usize, round_ms: f64, drafts_after: usize) {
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
                    if j == 1 { self.suf_first[cl][m].add(hit, decay) } else { self.suf_cont[cl][m].add(hit, decay) }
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
            f[0] += 1.0; f[1] += x; f[2] += x * x; f[3] += y; f[4] += x * y; f[5] += y / (1.0 + PRIOR_SLOPE * x);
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
    fn expected_without_last(&self, c: &Choice) -> f64 {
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
    pub(crate) fn bar(&self) -> f64 {
        let rate = if self.cfg.measured_rate && self.meas_ms > 0.0 {
            self.meas_tok / self.meas_ms
        } else if self.rate_ewma > 0.0 {
            self.rate_ewma
        } else {
            0.04
        };
        (rate * (self.cfg.row_q * self.row_slope_ms() + self.cfg.draft_step_ms) / self.survive_ewma.max(0.2)).clamp(0.0, 0.99)
    }

    /// How deep the next MTP chain should go and the draft probability below which it stops. A chain step costs
    /// `draft_step_ms`; a verified row costs `row_slope_ms` and is worth it when `survival * a / slope` beats the current
    /// tokens-per-ms, so the floor is the smallest draft probability whose calibrated acceptance clears that bar.
    pub(crate) fn draft_plan(&self) -> DraftPlan {
        let max_drafts = ((self.hold_t.ceil() as usize).max(2)).min(self.cfg.max_drafts.max(1));
        let a_req = self.bar();
        let rates: [f64; P_BUCKETS] = std::array::from_fn(|b| sigmoid(logit(self.mtp_bucket[b].rate(P_PRIOR[b], N0_BUCKET)) + self.bias_mtp));
        let mut min_p = self.cfg.min_p_hi;
        if self.cfg.smooth_floor {
            // the smallest p at which the calibrated acceptance (linear between the bucket centres) reaches the bar
            let centre = |b: usize| -> f64 { if b + 1 < P_BUCKETS { 0.5 * (P_EDGES[b] + P_EDGES[b + 1]) as f64 } else { 0.975 } };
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

/// Counters of what rounds did, kept by the controller for every policy (fixed windows included) and printed per
/// request by `LELEKA_SPEC_STATS=1`.
#[derive(Clone, Debug, Default)]
pub(crate) struct SpecStats {
    pub(crate) rounds: u64,
    pub(crate) tokens: u64,
    pub(crate) lookup_rounds: u64,
    pub(crate) explored: u64,
    pub(crate) by_t: [u64; MAX_T + 1],
    pub(crate) ms_by_t: [f64; MAX_T + 1],
    pub(crate) acc_hist: [u64; MAX_T + 1],
    pub(crate) offered: u64,
    pub(crate) accepted: u64,
    pub(crate) total_ms: f64,
    /// Windows the NaN guard ran again from their checkpoint and that then passed.
    pub(crate) healed: u64,
}
impl SpecStats {
    pub(crate) fn record(&mut self, t: usize, accepted: usize, lookup: bool, explored: bool, ms: f64) {
        self.rounds += 1;
        self.tokens += accepted as u64 + 1;
        self.offered += (t - 1) as u64;
        self.accepted += accepted as u64;
        self.lookup_rounds += lookup as u64;
        self.explored += explored as u64;
        self.by_t[t.min(MAX_T)] += 1;
        self.ms_by_t[t.min(MAX_T)] += ms;
        self.acc_hist[accepted.min(MAX_T)] += 1;
        self.total_ms += ms;
    }
    pub(crate) fn line(&self) -> String {
        let hist = |h: &[u64]| h.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",");
        let mean_ms: Vec<String> = (0..=MAX_T)
            .map(|t| if self.by_t[t] > 0 { format!("{:.1}", self.ms_by_t[t] / self.by_t[t] as f64) } else { "-".into() })
            .collect();
        format!(
            "rounds={} tokens={} tok_per_round={:.3} lookup_rounds={} explored={} accepted={}/{} round_ms={:.2} T_hist[0..={}]={} acc_hist={} ms_by_T={} healed={}",
            self.rounds, self.tokens,
            self.tokens as f64 / self.rounds.max(1) as f64, self.lookup_rounds, self.explored, self.accepted, self.offered,
            self.total_ms / self.rounds.max(1) as f64, MAX_T, hist(&self.by_t), hist(&self.acc_hist), mean_ms.join(","), self.healed
        )
    }
}

#[cfg(test)]
mod tests;
