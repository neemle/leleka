//! Constants of the adaptive window policy: construction, the `LELEKA_SPEC_POLICY` presets, named options for replay
//! arms, the acceptance `Cell` statistics, and the probability bucketing and logit helpers.

use super::{AdaptiveConfig, Cell, FLOOR_CEILING, FLOOR_CEILING_LEGACY, MAX_T, P_BUCKETS, P_EDGES};

impl AdaptiveConfig {
    pub fn new(max_t: usize, max_drafts: usize) -> Self {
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
    /// `LELEKA_SPEC_POLICY`: unset / `current` = the defaults of [`Self::new`]; `legacy` (also `v1`) = the constants of
    /// the earlier policy (the draft-floor ceiling 0.9).
    pub fn with_policy(mut self, policy: Option<&str>) -> Self {
        if matches!(policy.map(str::trim), Some("legacy" | "v1")) {
            self.min_p_hi = FLOOR_CEILING_LEGACY;
        }
        self
    }
    /// One named constant of a replay arm (`adaptive@0~step=0.3~explore=0`,
    /// `OriginalServeSettings::arms_from_environment`): the same constants as the `LELEKA_SPEC_*` variables, so that
    /// policy variants can be compared inside one process on the same forced text. False when the key or the value is
    /// not understood.
    pub fn set_option(&mut self, key: &str, value: &str) -> bool {
        let Ok(v) = value.trim().parse::<f64>() else { return false };
        self.set_tuning(key, v) || self.set_shape(key, v)
    }

    /// The constants of the cost model and the exploration.
    fn set_tuning(&mut self, key: &str, v: f64) -> bool {
        match key {
            "explore" => self.explore_period = v as u64,
            "margin" => self.margin = v,
            "min_p_lo" => self.min_p_lo = v as f32,
            "step" => self.draft_step_ms = v,
            "alpha" => self.cost_alpha = v,
            "decay" => self.decay = v,
            _ => return false,
        }
        true
    }

    /// The constants of the draft chain.
    fn set_shape(&mut self, key: &str, v: f64) -> bool {
        match key {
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
impl Cell {
    pub(super) fn rate(&self, prior: f64, n0: f64) -> f64 {
        (self.ok + n0 * prior) / (self.n + n0)
    }
    pub(super) fn add(&mut self, hit: bool, decay: f64) {
        self.ok = self.ok * decay + if hit { 1.0 } else { 0.0 };
        self.n = self.n * decay + 1.0;
    }
}

pub(super) fn p_bucket(p: f32) -> usize {
    (1..P_BUCKETS).find(|&b| p < P_EDGES[b]).map_or(P_BUCKETS - 1, |b| b - 1)
}
pub(super) fn m_bucket(n: usize) -> usize {
    if n < 6 {
        0
    } else if n < 12 {
        1
    } else if n < 24 {
        2
    } else if n < 48 {
        3
    } else {
        4
    }
}
pub(super) fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-4, 1.0 - 1e-4);
    (p / (1.0 - p)).ln()
}
pub(super) fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
