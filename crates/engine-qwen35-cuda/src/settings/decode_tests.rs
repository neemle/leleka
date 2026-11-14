//! Golden cases of the decode topic: each row is what the call site this field replaced returned for that value.
use super::{DecodeSettings, MapEnv, PleOnChain};

fn decode(pairs: &[(&str, &str)]) -> DecodeSettings {
    DecodeSettings::from_source(&MapEnv::of(pairs))
}

/// `values` as (spelling, expected) rows checked against one field.
fn rows(key: &str, field: fn(&DecodeSettings) -> bool, unset: bool, values: &[(&str, bool)]) {
    assert_eq!(field(&decode(&[])), unset, "{key} unset");
    for (value, want) in values {
        assert_eq!(field(&decode(&[(key, value)])), *want, "{key}={value:?}");
    }
}

#[test]
fn coupled_is_set_non_empty_and_not_zero() {
    let spellings = [("1", true), ("yes", true), ("00", true), (" ", true), ("0", false), ("", false)];
    rows("STRATA_SPEC_COUPLED", |d| d.coupled, false, &spellings);
}

#[test]
fn the_trace_switches_are_set_non_empty_and_not_zero() {
    let spellings = [("1", true), ("on", true), ("0", false), ("", false)];
    rows("LELEKA_SPEC_TRACE", |d| d.spec_trace, false, &spellings);
    rows("LELEKA_SPEC_STATS", |d| d.spec_stats, false, &spellings);
}

#[test]
fn overlap_and_adapt_defer_are_on_unless_off_or_zero() {
    let spellings = [("off", false), ("0", false), ("on", true), ("1", true), ("OFF", true), ("", true), ("no", true)];
    rows("LELEKA_SERVE_OVERLAP", |d| d.overlap, true, &spellings);
    rows("LELEKA_SERVE_ADAPT_DEFER", |d| d.adapt_defer, true, &spellings);
}

#[test]
fn the_draft_waits_for_the_commit_only_on_or_one() {
    let spellings =
        [("on", true), ("1", true), ("", false), ("off", false), ("0", false), ("yes please", false), ("ON", false)];
    rows("LELEKA_SERVE_DRAFT_AFTER_COMMIT", |d| d.draft_after_commit, false, &spellings);
}

#[test]
fn serial_publish_and_full_suffix_reset_are_exact_words() {
    let serial = [("serial", true), ("Serial", false), ("batched", false), ("", false)];
    rows("LELEKA_SERVE_PUBLISH", |d| d.publish_serial, false, &serial);
    let reset = [("full", false), ("FULL", true), ("sparse", true), ("", true)];
    rows("LELEKA_SUFFIX_RESET", |d| d.suffix_reset_sparse, true, &reset);
    rows("LELEKA_TRACE_DRAFT", |d| d.trace_draft, false, &[("1", true), ("on", false), ("0", false), ("", false)]);
}

#[test]
fn logprob_trace_depth_is_an_untrimmed_usize_above_zero() {
    assert_eq!(decode(&[]).trace_logprobs, None);
    for (value, want) in [
        ("5", Some(5)),
        ("20", Some(20)),
        ("0", None),
        ("-1", None),
        (" 5", None),
        ("5 ", None),
        ("x", None),
        ("", None),
    ] {
        assert_eq!(decode(&[("LELEKA_TRACE_LOGPROBS", value)]).trace_logprobs, want, "{value:?}");
    }
}

#[test]
fn the_residual_trace_directory_is_kept_as_set() {
    assert_eq!(decode(&[]).trace_residual, None);
    assert_eq!(decode(&[("LELEKA_TRACE_RESIDUAL", "")]).trace_residual, Some(std::ffi::OsString::new()));
    assert_eq!(decode(&[("LELEKA_TRACE_RESIDUAL", "/t")]).trace_residual, Some(std::ffi::OsString::from("/t")));
}

#[test]
fn ple_on_chain_is_off_unless_on_one_or_verify() {
    assert_eq!(decode(&[]).ple_on_chain, PleOnChain::Off);
    for (value, want) in [
        ("on", PleOnChain::On),
        ("1", PleOnChain::On),
        ("verify", PleOnChain::Verify),
        ("off", PleOnChain::Off),
        ("0", PleOnChain::Off),
        ("", PleOnChain::Off),
        ("ON", PleOnChain::Off),
        ("yes", PleOnChain::Off),
    ] {
        assert_eq!(decode(&[("LELEKA_PLE_ON_CHAIN", value)]).ple_on_chain, want, "LELEKA_PLE_ON_CHAIN={value:?}");
    }
}
