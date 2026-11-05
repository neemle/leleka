//! Golden cases of the serve topic: each row is what the call site this field replaced returned for that value.
use super::parse::*;
use super::*;

fn serve(pairs: &[(&str, &str)]) -> ServeSettings {
    ServeSettings::from_source(&MapEnv::of(pairs))
}

#[test]
fn gguf_ple_is_exactly_one() {
    let key = "LELEKA_ORIGINAL_SERVE_GGUF_PLE";
    assert!(!serve(&[]).gguf_ple);
    for (value, want) in [
        ("1", true),
        ("0", false),
        ("on", false),
        ("yes", false),
        ("true", false),
        (" 1", false),
        ("", false),
    ] {
        assert_eq!(serve(&[(key, value)]).gguf_ple, want, "{value:?}");
    }
}

#[test]
fn public_evaluation_is_exactly_yes() {
    let key = "LELEKA_PUBLIC_EVALUATION";
    assert!(!serve(&[]).public_evaluation);
    for (value, want) in [
        ("yes", true),
        ("YES", false),
        ("1", false),
        ("true", false),
        ("", false),
    ] {
        assert_eq!(serve(&[(key, value)]).public_evaluation, want, "{value:?}");
    }
}

#[test]
fn profile_names_are_kept_as_set() {
    let none = serve(&[]);
    assert_eq!(
        (none.profile, none.profile_sha256, none.capture_dir),
        (None, None, None)
    );
    let set = serve(&[
        ("LELEKA_PROFILE", " p "),
        ("LELEKA_PROFILE_SHA256", ""),
        ("LELEKA_CAPTURE_DIR", "/tmp/c"),
    ]);
    assert_eq!(set.profile.as_deref(), Some(" p "));
    assert_eq!(set.profile_sha256.as_deref(), Some(""));
    assert_eq!(set.capture_dir, Some(std::ffi::OsString::from("/tmp/c")));
}

#[test]
fn a_gib_budget_is_finite_and_above_zero_and_untrimmed() {
    for key in [
        "LELEKA_MAPPED_WORKING_SET_GIB",
        "LELEKA_ORIGINAL_SERVE_RESIDENT_BUDGET_GIB",
    ] {
        let env = |v: &str| MapEnv::of(&[(key, v)]);
        assert_eq!(positive_gib(&MapEnv::new(), key), None);
        for (value, want) in [
            ("12", Some(12.0)),
            ("0.5", Some(0.5)),
            ("1e1", Some(10.0)),
            ("0", None),
            ("-1", None),
            ("inf", None),
            ("NaN", None),
            ("abc", None),
            ("", None),
            (" 12", None),
            ("12 ", None),
        ] {
            assert_eq!(positive_gib(&env(value), key), want, "{key}={value:?}");
        }
    }
    let both = serve(&[
        ("LELEKA_MAPPED_WORKING_SET_GIB", "8"),
        ("LELEKA_ORIGINAL_SERVE_RESIDENT_BUDGET_GIB", "3.5"),
    ]);
    assert_eq!(
        (both.mapped_working_set_gib, both.resident_budget_gib),
        (Some(8.0), Some(3.5))
    );
}

#[test]
fn cpu_workers_is_an_i32_in_one_to_sixty_four() {
    let key = "LELEKA_ORIGINAL_SERVE_CPU_WORKERS";
    assert_eq!(serve(&[]).cpu_workers, None);
    for (value, want) in [
        ("1", Some(1)),
        ("15", Some(15)),
        ("64", Some(64)),
        ("+8", Some(8)),
        ("0", None),
        ("65", None),
        ("-3", None),
        ("8.0", None),
        ("auto", None),
        ("", None),
        (" 8", None),
        ("8 ", None),
        ("99999999999", None),
    ] {
        assert_eq!(serve(&[(key, value)]).cpu_workers, want, "{value:?}");
    }
}

#[test]
fn pool_plan_is_exactly_on_and_loan_tiers_are_one_or_on() {
    assert!(!serve(&[]).cpu_pool_plan && !serve(&[]).prefill_loan_tiers);
    for (value, want) in [
        ("on", true),
        ("1", false),
        ("yes", false),
        ("off", false),
        ("", false),
    ] {
        assert_eq!(
            serve(&[("LELEKA_CPU_POOL_PLAN", value)]).cpu_pool_plan,
            want,
            "plan {value:?}"
        );
    }
    for (value, want) in [
        ("1", true),
        ("on", true),
        ("0", false),
        ("off", false),
        ("yes", false),
        ("true", false),
        ("", false),
    ] {
        assert_eq!(
            serve(&[("LELEKA_PREFILL_LOAN_TIERS", value)]).prefill_loan_tiers,
            want,
            "tiers {value:?}"
        );
    }
}
