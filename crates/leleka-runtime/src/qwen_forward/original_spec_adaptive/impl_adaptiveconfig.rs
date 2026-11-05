//! Moved out of the parent module by STRA-338: impl AdaptiveConfig, impl Cell, fn p_bucket, fn m_bucket, fn logit, fn sigmoid.

#[allow(unused_imports)]
use super::*;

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
    pub(crate) fn from_environment(mut self, env: &impl crate::settings::EnvSource) -> Self {
        fn num<T: std::str::FromStr>(env: &impl crate::settings::EnvSource, name: &str) -> Option<T> {
            env.get(name).and_then(|v| v.trim().parse().ok())
        }
        self = self.with_policy(env.get("LELEKA_SPEC_POLICY").as_deref());
        if let Some(v) = num(env, "LELEKA_SPEC_FLOOR_CEILING") { self.min_p_hi = v; }
        if let Some(v) = num(env, "LELEKA_SPEC_EXPLORE") { self.explore_period = v; }
        if let Some(v) = num(env, "LELEKA_SPEC_MARGIN") { self.margin = v; }
        if let Some(v) = num(env, "LELEKA_SPEC_MIN_P_LO") { self.min_p_lo = v; }
        if let Some(v) = num(env, "LELEKA_SPEC_DRAFT_STEP_MS") { self.draft_step_ms = v; }
        if let Some(v) = num(env, "LELEKA_SPEC_COST_ALPHA") { self.cost_alpha = v; }
        if let Some(v) = num(env, "LELEKA_SPEC_DECAY") { self.decay = v; }
        if let Some(v) = num(env, "LELEKA_SPEC_BIAS_RATE") { self.bias_rate = v; }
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
    if n < 6 { 0 } else if n < 12 { 1 } else if n < 24 { 2 } else if n < 48 { 3 } else { 4 }
}
pub(super) fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-4, 1.0 - 1e-4);
    (p / (1.0 - p)).ln()
}
pub(super) fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
