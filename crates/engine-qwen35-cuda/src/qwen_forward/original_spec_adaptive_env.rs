//! The `LELEKA_SPEC_*` variables of the adaptive window policy, read through the settings source (the pure policy
//! lives in `leleka-engine-core::spec::adaptive`; it does not know where its constants come from).

use leleka_engine_core::spec::adaptive::AdaptiveConfig;

/// `LELEKA_SPEC_EXPLORE` (period), `_MARGIN`, `_MIN_P_LO`, `_DRAFT_STEP_MS`, `_COST_ALPHA`, `_DECAY`, `_BIAS_RATE`,
/// `_FLOOR_CEILING`; `LELEKA_SPEC_POLICY=legacy` first restores the constants the policy shipped with before the
/// draft-round change (see `AdaptiveConfig::with_policy`).
pub(crate) fn from_environment(mut config: AdaptiveConfig, env: &impl crate::settings::EnvSource) -> AdaptiveConfig {
    config = config.with_policy(env.get("LELEKA_SPEC_POLICY").as_deref());
    override_with(env, "LELEKA_SPEC_FLOOR_CEILING", &mut config.min_p_hi);
    override_with(env, "LELEKA_SPEC_EXPLORE", &mut config.explore_period);
    override_with(env, "LELEKA_SPEC_MARGIN", &mut config.margin);
    override_with(env, "LELEKA_SPEC_MIN_P_LO", &mut config.min_p_lo);
    override_with(env, "LELEKA_SPEC_DRAFT_STEP_MS", &mut config.draft_step_ms);
    override_with(env, "LELEKA_SPEC_COST_ALPHA", &mut config.cost_alpha);
    override_with(env, "LELEKA_SPEC_DECAY", &mut config.decay);
    override_with(env, "LELEKA_SPEC_BIAS_RATE", &mut config.bias_rate);
    config
}

/// Replaces `slot` with the variable's value when it is set and parses.
fn override_with<T: std::str::FromStr>(env: &impl crate::settings::EnvSource, name: &str, slot: &mut T) {
    if let Some(v) = env.get(name).and_then(|v| v.trim().parse().ok()) {
        *slot = v;
    }
}
