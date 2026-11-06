//! The `LELEKA_SPEC_*` variables of the adaptive window policy, read through the settings source (the pure policy lives in
//! `leleka-engine-core::spec::adaptive`; it does not know where its constants come from).

use leleka_engine_core::spec::adaptive::AdaptiveConfig;

/// `LELEKA_SPEC_EXPLORE` (period), `_MARGIN`, `_MIN_P_LO`, `_DRAFT_STEP_MS`, `_COST_ALPHA`, `_DECAY`, `_BIAS_RATE`, `_FLOOR_CEILING`; `LELEKA_SPEC_POLICY=legacy`
/// first restores the constants the policy shipped with before the draft-round change (see `AdaptiveConfig::with_policy`).
pub(crate) fn from_environment(mut config: AdaptiveConfig, env: &impl crate::settings::EnvSource) -> AdaptiveConfig {
    fn num<T: std::str::FromStr>(env: &impl crate::settings::EnvSource, name: &str) -> Option<T> {
        env.get(name).and_then(|v| v.trim().parse().ok())
    }
    config = config.with_policy(env.get("LELEKA_SPEC_POLICY").as_deref());
    if let Some(v) = num(env, "LELEKA_SPEC_FLOOR_CEILING") {
        config.min_p_hi = v;
    }
    if let Some(v) = num(env, "LELEKA_SPEC_EXPLORE") {
        config.explore_period = v;
    }
    if let Some(v) = num(env, "LELEKA_SPEC_MARGIN") {
        config.margin = v;
    }
    if let Some(v) = num(env, "LELEKA_SPEC_MIN_P_LO") {
        config.min_p_lo = v;
    }
    if let Some(v) = num(env, "LELEKA_SPEC_DRAFT_STEP_MS") {
        config.draft_step_ms = v;
    }
    if let Some(v) = num(env, "LELEKA_SPEC_COST_ALPHA") {
        config.cost_alpha = v;
    }
    if let Some(v) = num(env, "LELEKA_SPEC_DECAY") {
        config.decay = v;
    }
    if let Some(v) = num(env, "LELEKA_SPEC_BIAS_RATE") {
        config.bias_rate = v;
    }
    config
}
