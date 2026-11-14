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
    set_ness("LELEKA_BRINGUP_TRACE", |d| d.bringup_trace);
    set_ness("LELEKA_TRACE_DRIVER_ERRORS", |d| d.trace_driver_errors);
    set_ness("LELEKA_TRACE_PLE", |d| d.trace_ple);
    set_ness("LELEKA_TRACE_PREFILL_R", |d| d.trace_prefill_r);
    set_ness("LELEKA_SEED_TRACE", |d| d.seed_trace);
    set_ness("LELEKA_PREFIX_TRACE", |d| d.prefix_trace);
    set_ness("LELEKA_PREFILL_PROFILE_SYNC", |d| d.prefill_profile_sync);
}

#[test]
fn a_raw_os_value_counts_as_set() {
    let raw = std::ffi::OsString::from("x");
    let settings = DiagnosticsSettings::from_source(&MapEnv::new().with_os("LELEKA_TRACE_PLE", raw));
    assert!(settings.trace_ple);
}

#[test]
fn the_serve_profile_is_set_non_empty_and_not_zero() {
    assert!(!diag(&[]).serve_profile);
    for (value, want) in [("1", true), ("on", true), ("00", true), ("0", false), ("", false)] {
        assert_eq!(diag(&[("LELEKA_SERVE_PROFILE", value)]).serve_profile, want, "{value:?}");
    }
}

#[test]
fn driver_errors_print_under_either_trace() {
    assert!(!diag(&[]).traces_driver_errors());
    assert!(diag(&[("LELEKA_BRINGUP_TRACE", "")]).traces_driver_errors());
    assert!(diag(&[("LELEKA_TRACE_DRIVER_ERRORS", "")]).traces_driver_errors());
    assert!(!diag(&[("LELEKA_TRACE_PLE", "1")]).traces_driver_errors());
}

#[test]
fn the_tier_cross_estimate_is_set_non_empty_and_not_zero() {
    assert!(!diag(&[]).profile_tier_cross);
    for (value, want) in [("1", true), ("on", true), ("0", false), ("", false)] {
        assert_eq!(diag(&[("LELEKA_SERVE_PROFILE_TIER_CROSS", value)]).profile_tier_cross, want, "{value:?}");
    }
}
