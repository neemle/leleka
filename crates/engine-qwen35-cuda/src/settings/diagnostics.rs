//! Settings of the bring-up and operator diagnostics. They only decide what is printed or profiled on stderr; none
//! of them changes what the engine computes.
use super::parse::set_and_not_zero;
use super::source::EnvSource;

/// What the operator asked to see.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DiagnosticsSettings {
    /// `LELEKA_TRACE_PLE` is set (to anything).
    pub(crate) trace_ple: bool,
    /// `LELEKA_TRACE_PREFILL_R` is set (to anything): the hash of every prefill chunk's final residual.
    pub(crate) trace_prefill_r: bool,
    /// `LELEKA_SEED_TRACE` is set (to anything).
    pub(crate) seed_trace: bool,
    /// `LELEKA_PREFIX_TRACE` is set (to anything).
    pub(crate) prefix_trace: bool,
    /// `LELEKA_SERVE_PROFILE_TIER_CROSS`: set, non-empty and not `0`; the cross-layer swap estimate of the profile.
    /// It sorts the usage of all 24,576 experts at every adaptation: about 0.6 ms of host time in the draft's shadow.
    pub(crate) profile_tier_cross: bool,
}

impl DiagnosticsSettings {
    pub(super) fn from_source(env: &impl EnvSource) -> Self {
        Self {
            trace_ple: env.is_set("LELEKA_TRACE_PLE"),
            trace_prefill_r: env.is_set("LELEKA_TRACE_PREFILL_R"),
            seed_trace: env.is_set("LELEKA_SEED_TRACE"),
            prefix_trace: env.is_set("LELEKA_PREFIX_TRACE"),
            profile_tier_cross: set_and_not_zero(env, "LELEKA_SERVE_PROFILE_TIER_CROSS"),
        }
    }
}
