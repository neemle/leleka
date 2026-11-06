//! Golden cases of the speculative-decode settings parsers that read the captured environment
//! (`OriginalServeSettings::from_environment`, `arms_from_environment`, `AdaptiveConfig::from_environment`,
//! `NanGuard::from_environment`): what each spelling selects, and which malformed values are ignored.
use super::super::original_spec_adaptive::{AdaptiveConfig, FLOOR_CEILING_LEGACY};
use super::super::original_spec_controller::NanGuard;
use super::*;
use crate::settings::MapEnv;

const VOCAB: u32 = 1000;

fn engine(pairs: &[(&str, &str)]) -> OriginalServeSettings {
    OriginalServeSettings::from_environment(4096, VOCAB, false, &MapEnv::of(pairs))
}

#[test]
fn nothing_set_selects_the_adaptive_window_at_full_width() {
    let s = engine(&[]);
    assert_eq!(
        (s.max_t, s.mtp_max_t, s.suffix_min_match),
        (MAX_T, MAX_T, 3)
    );
    assert_eq!(s.adaptive, Some(AdaptiveConfig::new(MAX_T, MAX_T - 1)));
    assert_eq!(
        (s.max_context, s.vocabulary, s.coupled),
        (4096, VOCAB, false)
    );
}

#[test]
fn a_fixed_spec_is_clamped_and_turns_the_default_adaptive_window_off() {
    for (value, max_t, mtp) in [
        ("3", 5, 3),
        ("4", 6, 4),
        ("8", 8, 8),
        ("99", 8, 8),
        ("1", 4, 2),
        ("0", 4, 2),
        (" 3 ", 5, 3),
    ] {
        let s = engine(&[("LELEKA_SPEC", value)]);
        assert_eq!(
            (s.max_t, s.mtp_max_t, s.adaptive),
            (max_t, mtp, None),
            "LELEKA_SPEC={value:?}"
        );
    }
}

#[test]
fn a_malformed_spec_is_ignored_as_a_number_but_still_counts_as_set() {
    // the numeric reading ignores it (mode17 widths stay), the set-ness reading keeps the default adaptive window off
    for value in ["x", "", "-1", "4.5"] {
        let s = engine(&[("LELEKA_SPEC", value)]);
        assert_eq!(
            (s.max_t, s.mtp_max_t, s.adaptive),
            (6, 4, None),
            "LELEKA_SPEC={value:?}"
        );
    }
}

#[test]
fn the_mtp_cap_and_the_suffix_floor_follow_their_own_words() {
    let spec4 = |key: &str, value: &str| engine(&[("LELEKA_SPEC", "4"), (key, value)]);
    for (value, want) in [("0", 4), ("3", 3), ("9", 6), (" 5 ", 5), ("x", 4)] {
        assert_eq!(
            spec4("LELEKA_SPEC_MTP_MAX_T", value).mtp_max_t,
            want,
            "MTP_MAX_T={value:?}"
        );
    }
    for (value, want) in [("0", 0), ("5", 5), (" 2 ", 2), ("x", 3), ("-1", 3)] {
        assert_eq!(
            spec4("LELEKA_SPEC_SUFFIX", value).suffix_min_match,
            want,
            "SUFFIX={value:?}"
        );
    }
}

#[test]
#[rustfmt::skip]
fn the_adaptive_switch_wins_over_a_fixed_spec() {
    let words = [("on", true), ("1", true), ("yes", true), ("off", false), ("0", false), ("no", false)];
    for (value, adaptive) in words {
        let s = engine(&[("LELEKA_SPEC", "4"), ("LELEKA_SPEC_ADAPTIVE", value)]);
        assert_eq!(s.adaptive.is_some(), adaptive, "ADAPTIVE={value:?} with a fixed spec");
    }
    assert!(engine(&[("LELEKA_SPEC_ADAPTIVE", "off")]).adaptive.is_none());
    // an unknown word falls back to the default rule: adaptive unless a fixed spec is set
    assert!(engine(&[("LELEKA_SPEC_ADAPTIVE", "maybe")]).adaptive.is_some());
    assert!(engine(&[("LELEKA_SPEC", "4"), ("LELEKA_SPEC_ADAPTIVE", "maybe")]).adaptive.is_none());
}

#[test]
fn the_adaptive_window_width_is_clamped_and_sets_both_widths() {
    for (value, width) in [
        ("5", 5),
        ("2", 2),
        ("1", 2),
        ("99", 8),
        (" 6 ", 6),
        ("x", 8),
    ] {
        let s = engine(&[("LELEKA_SPEC_ADAPTIVE_MAX_T", value)]);
        assert_eq!(
            (s.max_t, s.mtp_max_t),
            (width, width),
            "ADAPTIVE_MAX_T={value:?}"
        );
        assert_eq!(
            s.adaptive.map(|a| (a.max_t, a.max_drafts)),
            Some((width, width - 1))
        );
    }
}

const CONSTANTS: [(&str, &str, &str); 8] = [
    ("LELEKA_SPEC_MARGIN", "margin", "0.5"),
    ("LELEKA_SPEC_EXPLORE", "explore", "16"),
    ("LELEKA_SPEC_MIN_P_LO", "min_p_lo", "0.2"),
    ("LELEKA_SPEC_DRAFT_STEP_MS", "step", "0.3"),
    ("LELEKA_SPEC_COST_ALPHA", "alpha", "0.25"),
    ("LELEKA_SPEC_DECAY", "decay", "0.9"),
    ("LELEKA_SPEC_BIAS_RATE", "bias", "0.1"),
    ("LELEKA_SPEC_FLOOR_CEILING", "ceil", "0.75"),
];

fn adaptive_with(pairs: &[(&str, &str)]) -> AdaptiveConfig {
    super::super::original_spec_adaptive_env::from_environment(AdaptiveConfig::new(8, 7), &MapEnv::of(pairs))
}

#[test]
#[rustfmt::skip]
fn the_adaptive_constants_are_trimmed_numbers_and_malformed_ones_are_ignored() {
    assert_eq!(adaptive_with(&[]), AdaptiveConfig::new(8, 7));
    let mut all = AdaptiveConfig::new(8, 7);
    for (key, option, value) in CONSTANTS {
        let mut one = AdaptiveConfig::new(8, 7);
        assert!(one.set_option(option, value) && all.set_option(option, value));
        assert_eq!(adaptive_with(&[(key, &format!(" {value} "))]), one, "{key}");
        assert_eq!(adaptive_with(&[(key, "x")]), AdaptiveConfig::new(8, 7), "{key}=x");
    }
    let pairs: Vec<(&str, &str)> = CONSTANTS.iter().map(|(key, _, value)| (*key, *value)).collect();
    assert_eq!(adaptive_with(&pairs), all);
}

#[test]
#[rustfmt::skip]
fn the_legacy_policy_lowers_the_ceiling_before_an_explicit_ceiling_overrides_it() {
    assert_eq!(adaptive_with(&[("LELEKA_SPEC_POLICY", "legacy")]).min_p_hi, FLOOR_CEILING_LEGACY);
    assert_eq!(adaptive_with(&[("LELEKA_SPEC_POLICY", " v1 ")]).min_p_hi, FLOOR_CEILING_LEGACY);
    assert_eq!(adaptive_with(&[("LELEKA_SPEC_POLICY", "current")]).min_p_hi, AdaptiveConfig::new(8, 7).min_p_hi);
    assert_eq!(adaptive_with(&[("LELEKA_SPEC_POLICY", "legacy"), ("LELEKA_SPEC_FLOOR_CEILING", "0.5")]).min_p_hi, 0.5);
}

fn arms(list: &str) -> Vec<(String, OriginalServeSettings)> {
    let env = MapEnv::of(&[("LELEKA_SPEC_ARMS", list)]);
    OriginalServeSettings::arms_from_environment(4096, VOCAB, false, &env)
}

fn arm_labels(list: &str) -> Vec<String> {
    arms(list).into_iter().map(|(label, _)| label).collect()
}

#[test]
#[rustfmt::skip]
fn the_arm_list_builds_one_setting_per_known_arm() {
    assert!(OriginalServeSettings::arms_from_environment(4096, VOCAB, false, &MapEnv::new()).is_empty());
    assert_eq!(arm_labels("fixed3, fixed6 ,adaptive@0.5,bogus,"), ["fixed3", "fixed6", "adaptive@0.5"]);
    let fixed = arms("fixed3").remove(0).1;
    assert_eq!((fixed.max_t, fixed.mtp_max_t, fixed.suffix_min_match, fixed.adaptive), (5, 3, 3, None));
    let adaptive = arms("adaptive@0.25").remove(0).1;
    assert_eq!((adaptive.max_t, adaptive.mtp_max_t, adaptive.request_min_p), (MAX_T, MAX_T, Some(0.25)));
    assert!(adaptive.adaptive.is_some());
    // an unknown policy constant drops the arm
    assert!(arm_labels("adaptive~nope=1").is_empty());
    assert_eq!(arm_labels("adaptive~step=0.3"), ["adaptive~step=0.3"]);
}

#[test]
fn the_nan_guard_reads_its_three_words_and_keeps_its_default_on_a_malformed_one() {
    let read = |pairs: &[(&str, &str)]| NanGuard::from_environment(&MapEnv::of(pairs));
    let default = NanGuard::parse(None, None, None).unwrap();
    assert_eq!(read(&[]), default);
    assert_eq!(
        read(&[("LELEKA_ORIGINAL_SERVE_NAN_GUARD", "on")]),
        NanGuard::with_retries(2)
    );
    let retries = [
        ("LELEKA_ORIGINAL_SERVE_NAN_GUARD", "on"),
        ("LELEKA_ORIGINAL_SERVE_NAN_GUARD_RETRIES", "5"),
    ];
    assert_eq!(read(&retries), NanGuard::with_retries(5));
    let inject = [
        ("LELEKA_ORIGINAL_SERVE_NAN_GUARD", "on"),
        ("LELEKA_ORIGINAL_SERVE_NAN_INJECT", "4x2"),
    ];
    assert_eq!(
        read(&inject),
        NanGuard::with_retries(2).with_injection(4, 2)
    );
    assert_eq!(
        read(&[("LELEKA_ORIGINAL_SERVE_NAN_GUARD", "maybe")]),
        default
    );
    assert_eq!(
        read(&[("LELEKA_ORIGINAL_SERVE_NAN_GUARD_RETRIES", "9")]),
        default
    );
}
