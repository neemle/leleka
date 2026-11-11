//! Literal translations of Original spec/draft_policy.cpp and spec/controller.cpp.
//! The serve loop uses DraftPolicy; CostController remains the separate P6 policy.
use super::SpecError as Error;
type Result<T> = core::result::Result<T, Error>;
pub const MAX_T: usize = 8;
const SHAPE: [f64; 9] = [0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6];
const PRIOR_Q: [f64; 4] = [0.75, 0.88, 0.93, 0.96];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick {
    pub lookup: bool,
    pub t: usize,
}
/// What a verified round did, as `observe` learns from it: drawn from the lookup drafter or not, the rows verified
/// (`t`), the drafts accepted and the lookup match length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundOutcome {
    pub from_lookup: bool,
    pub t: usize,
    pub accepted: usize,
    pub matched: usize,
}
#[derive(Clone)]
pub struct DraftPolicy {
    max_t: usize,
    margin: f64,
    cost: [f64; 9],
    cost_n: [f64; 9],
    mtp_tok: [f64; 9],
    mtp_n: [f64; 9],
    ok: [f64; 4],
    bad: [f64; 4],
}
impl DraftPolicy {
    pub fn new(max_t: usize, margin: f64) -> Result<Self> {
        if !(1..=MAX_T).contains(&max_t) || !margin.is_finite() {
            return Err(Error::InvalidDimension);
        }
        Ok(Self {
            max_t,
            margin,
            cost: [0.0; 9],
            cost_n: [0.0; 9],
            mtp_tok: [0.0; 9],
            mtp_n: [0.0; 9],
            ok: [0.0; 4],
            bad: [0.0; 4],
        })
    }
    fn bucket(n: usize) -> usize {
        if n < 6 {
            0
        } else if n < 12 {
            1
        } else if n < 24 {
            2
        } else {
            3
        }
    }
    pub fn lookup_rate(&self, n: usize) -> f64 {
        let b = Self::bucket(n);
        (self.ok[b] + 4.0 * PRIOR_Q[b]) / (self.ok[b] + self.bad[b] + 4.0)
    }
    pub fn cost_ms(&self, t: usize) -> f64 {
        let t = t.clamp(1, MAX_T);
        if self.cost_n[t] > 0.0 {
            return self.cost[t];
        }
        let (mut num, mut den) = (0.0, 0.0);
        for u in 1..=MAX_T {
            if self.cost_n[u] > 0.0 {
                let w = self.cost_n[u].min(20.0);
                num += w * self.cost[u] * SHAPE[t] / SHAPE[u];
                den += w;
            }
        }
        if den > 0.0 { num / den } else { SHAPE[t] }
    }
    fn mtp_tokens(&self, t: usize) -> f64 {
        if self.mtp_n[t] > 0.0 { self.mtp_tok[t] } else { 1.0 + 0.7 * (t as f64 - 1.0) }
    }
    pub fn choose(&self, t_mtp: usize, lookup_k: usize, matched: usize) -> Pick {
        let mut p = Pick { lookup: false, t: t_mtp.clamp(1, self.max_t) };
        if lookup_k == 0 {
            return p;
        }
        let base = self.mtp_tokens(p.t) / self.cost_ms(p.t);
        let q = self.lookup_rate(matched);
        let (mut e, mut qi, mut best, mut best_t) = (1.0, 1.0, 0.0, 0);
        for k in 1..=lookup_k.min(self.max_t - 1) {
            qi *= q;
            e += qi;
            let r = e / self.cost_ms(k + 1);
            if r > best {
                best = r;
                best_t = k + 1;
            }
        }
        if best_t > 0 && best > base * (1.0 + self.margin) {
            return Pick { lookup: true, t: best_t };
        }
        let t_full = lookup_k.min(self.max_t - 1) + 1;
        if t_full > p.t && self.cost_n[t_full] < 3.0 && q >= 0.85 {
            p.lookup = true;
            p.t = t_full;
        }
        p
    }
    pub fn observe(&mut self, round: RoundOutcome, round_ms: f64) -> Result<()> {
        let RoundOutcome { from_lookup: lookup, t, accepted, matched } = round;
        if !(1..=MAX_T).contains(&t) || accepted >= t || !round_ms.is_finite() {
            return Err(Error::InvalidDimension);
        }
        if round_ms > 0.0 {
            self.cost[t] = if self.cost_n[t] > 0.0 { (1.0 - 0.1) * self.cost[t] + 0.1 * round_ms } else { round_ms };
            self.cost_n[t] += 1.0;
        }
        if lookup {
            let b = Self::bucket(matched);
            self.ok[b] = 0.97 * self.ok[b] + accepted as f64;
            self.bad[b] = 0.97 * self.bad[b] + if accepted < t - 1 { 1.0 } else { 0.0 };
        } else {
            let got = accepted as f64 + 1.0;
            self.mtp_tok[t] = if self.mtp_n[t] > 0.0 { (1.0 - 0.05) * self.mtp_tok[t] + 0.05 * got } else { got };
            self.mtp_n[t] += 1.0;
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct CostModel {
    pub dense_ms: f64,
    pub dense_ratio: [f64; 9],
    pub cpu_all_miss_ms: f64,
    pub hit_rate: f64,
    pub distinct_ratio: [f64; 9],
    pub extra_use_cost: f64,
    pub sync_ms: f64,
    pub mtp_draft_ms: f64,
    pub lookup_draft_ms: f64,
}
impl Default for CostModel {
    fn default() -> Self {
        Self {
            dense_ms: 11.0,
            dense_ratio: [1.0, 1.05, 1.3, 1.45, 1.85, 2.2, 2.6, 3.0, 3.3],
            cpu_all_miss_ms: 15.8,
            hit_rate: 0.55,
            distinct_ratio: [1.0, 1.70, 2.31, 2.88, 3.40, 3.89, 4.35, 4.80, 5.2],
            extra_use_cost: 0.25,
            sync_ms: 2.4,
            mtp_draft_ms: 1.2,
            lookup_draft_ms: 0.01,
        }
    }
}
impl CostModel {
    pub fn step_ms(&self, k: usize, mtp: bool) -> f64 {
        let n = k.saturating_add(1).clamp(1, 9);
        let dense = self.dense_ms * self.dense_ratio[n - 1];
        let u = self.distinct_ratio[n - 1];
        let uses = n as f64 / u;
        let cpu = (1.0 - self.hit_rate) * self.cpu_all_miss_ms * u * (1.0 + self.extra_use_cost * (uses - 1.0));
        let draft = k as f64 * if mtp { self.mtp_draft_ms } else { self.lookup_draft_ms };
        dense + cpu + self.sync_ms + draft
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Source {
    None,
    Lookup,
    Mtp,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Choice {
    pub source: Source,
    pub k: usize,
    pub expected_tokens: f64,
    pub tokens_per_ms: f64,
}
pub struct CostController {
    cost: CostModel,
    min_gain: f64,
    ema: f64,
    mtp_p: [f64; 8],
    lookup_q: [f64; 4],
}
impl CostController {
    pub fn new(cost: CostModel, min_gain: f64, ema: f64) -> Self {
        Self { cost, min_gain, ema, mtp_p: [0.86; 8], lookup_q: [0.35, 0.6, 0.8, 0.92] }
    }
    fn bucket(n: usize) -> usize {
        if n >= 16 {
            3
        } else if n >= 8 {
            2
        } else if n >= 5 {
            1
        } else {
            0
        }
    }
    fn expected(p: &[f64], k: usize, same: bool) -> f64 {
        let (mut e, mut run) = (1.0, 1.0);
        for i in 0..k {
            run *= p[if same { 0 } else { i }];
            e += run;
        }
        e
    }
    pub fn choose(&self, lookup_available: usize, lookup_match: usize, mtp_ready: bool) -> Choice {
        let baseline = 1.0 / self.cost.step_ms(0, false);
        let mut best = Choice { source: Source::None, k: 0, expected_tokens: 1.0, tokens_per_ms: baseline };
        let mut consider = |source, k, e| {
            let rate = e / self.cost.step_ms(k, source == Source::Mtp);
            if rate > best.tokens_per_ms {
                best = Choice { source, k, expected_tokens: e, tokens_per_ms: rate };
            }
        };
        let q = self.lookup_q[Self::bucket(lookup_match)];
        for k in 1..=lookup_available.min(8) {
            consider(Source::Lookup, k, Self::expected(&[q], k, true));
        }
        if mtp_ready {
            for k in 1..=8 {
                consider(Source::Mtp, k, Self::expected(&self.mtp_p, k, false));
            }
        }
        if best.source != Source::None && best.tokens_per_ms < baseline * (1.0 + self.min_gain) {
            Choice { source: Source::None, k: 0, expected_tokens: 1.0, tokens_per_ms: baseline }
        } else {
            best
        }
    }
    /// The row `i` of a window was accepted (`hit` 1) or not (0): move the estimate of its source toward it.
    fn learn_row(&mut self, source: Source, i: usize, hit: f64, matched: usize) {
        if source == Source::Mtp {
            self.mtp_p[i] += self.ema * (hit - self.mtp_p[i]);
        } else {
            let b = Self::bucket(matched);
            self.lookup_q[b] += self.ema * (hit - self.lookup_q[b]);
        }
    }
    pub fn observe(&mut self, c: Choice, accepted: usize, matched: usize) -> Result<()> {
        if c.source == Source::None || c.k == 0 {
            return Ok(());
        }
        if c.k > 8 {
            return Err(Error::InvalidDimension);
        }
        let a = accepted.min(c.k);
        for i in 0..c.k.min(a + 1) {
            self.learn_row(c.source, i, if i < a { 1.0 } else { 0.0 }, matched);
        }
        if c.source == Source::Mtp && a == c.k && c.k < 8 {
            for i in c.k..8 {
                self.mtp_p[i] += self.ema * (self.mtp_p[c.k - 1] - self.mtp_p[i]);
            }
        }
        Ok(())
    }
}
