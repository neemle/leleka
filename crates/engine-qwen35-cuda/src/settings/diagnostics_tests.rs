//! Golden cases of the diagnostics topic: each row is what the call site this field replaced returned for that value.
use super::{DiagnosticsSettings, MapEnv};

fn diag(pairs: &[(&str, &str)]) -> DiagnosticsSettings {
    DiagnosticsSettings::from_source(&MapEnv::of(pairs))
}

/// A switch that is on when the variable is set to anything, the empty string and `0` included.
fn set_ness(key: &str, field: fn(&DiagnosticsSettings) -> bool) {
    assert!(!field(&diag(&[])), "{key} unset");
    for value in ["1", "0", "", "off"] {
        assert!(field(&diag(&[(key, value)])), "{key}={value:?}");
    }
}

#[test]
fn the_trace_switches_are_on_when_set_to_anything() {
    set_ness("LELEKA_TRACE_PLE", |d| d.trace_ple);
    set_ness("LELEKA_TRACE_PREFILL_R", |d| d.trace_prefill_r);
    set_ness("LELEKA_SEED_TRACE", |d| d.seed_trace);
    set_ness("LELEKA_PREFIX_TRACE", |d| d.prefix_trace);
}

#[test]
fn a_raw_os_value_counts_as_set() {
    let raw = std::ffi::OsString::from("x");
    let settings = DiagnosticsSettings::from_source(&MapEnv::new().with_os("LELEKA_TRACE_PLE", raw));
    assert!(settings.trace_ple);
}

#[test]
fn the_tier_cross_estimate_is_set_non_empty_and_not_zero() {
    assert!(!diag(&[]).profile_tier_cross);
    for (value, want) in [("1", true), ("on", true), ("0", false), ("", false)] {
        assert_eq!(diag(&[("LELEKA_SERVE_PROFILE_TIER_CROSS", value)]).profile_tier_cross, want, "{value:?}");
    }
}
