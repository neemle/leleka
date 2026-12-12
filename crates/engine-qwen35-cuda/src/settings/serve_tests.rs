//! Golden cases of the serve topic: each row is what the call site this field replaced returned for that value.
use super::parse::*;
use super::{MapEnv, ServeSettings};

fn serve(pairs: &[(&str, &str)]) -> ServeSettings {
    ServeSettings::from_source(&MapEnv::of(pairs))
}

#[test]
fn gguf_ple_is_exactly_one() {
    let key = "LELEKA_ORIGINAL_SERVE_GGUF_PLE";
    assert!(!serve(&[]).gguf_ple);
    for (value, want) in
        [("1", true), ("0", false), ("on", false), ("yes", false), ("true", false), (" 1", false), ("", false)]
    {
        assert_eq!(serve(&[(key, value)]).gguf_ple, want, "{value:?}");
    }
}

#[test]
fn public_evaluation_is_exactly_yes() {
    let key = "LELEKA_PUBLIC_EVALUATION";
    assert!(!serve(&[]).public_evaluation);
    for (value, want) in [("yes", true), ("YES", false), ("1", false), ("true", false), ("", false)] {
        assert_eq!(serve(&[(key, value)]).public_evaluation, want, "{value:?}");
    }
}

#[test]
fn profile_names_are_kept_as_set() {
    let none = serve(&[]);
    assert_eq!((none.profile, none.profile_sha256, none.capture_dir), (None, None, None));
    let set = serve(&[("LELEKA_PROFILE", " p "), ("LELEKA_PROFILE_SHA256", ""), ("LELEKA_CAPTURE_DIR", "/tmp/c")]);
    assert_eq!(set.profile.as_deref(), Some(" p "));
    assert_eq!(set.profile_sha256.as_deref(), Some(""));
    assert_eq!(set.capture_dir, Some(std::ffi::OsString::from("/tmp/c")));
}

#[test]
#[rustfmt::skip]
fn a_gib_budget_is_finite_and_above_zero_and_untrimmed() {
    let rows = [
        ("12", Some(12.0)), ("0.5", Some(0.5)), ("1e1", Some(10.0)), ("0", None), ("-1", None), ("inf", None),
        ("NaN", None), ("abc", None), ("", None), (" 12", None), ("12 ", None),
    ];
    for key in ["LELEKA_MAPPED_WORKING_SET_GIB", "LELEKA_ORIGINAL_SERVE_RESIDENT_BUDGET_GIB"] {
        assert_eq!(positive_gib(&MapEnv::new(), key), None);
        for (value, want) in rows {
            assert_eq!(positive_gib(&MapEnv::of(&[(key, value)]), key), want, "{key}={value:?}");
        }
    }
    let both = serve(&[("LELEKA_MAPPED_WORKING_SET_GIB", "8"), ("LELEKA_ORIGINAL_SERVE_RESIDENT_BUDGET_GIB", "3.5")]);
    assert_eq!((both.mapped_working_set_gib, both.resident_budget_gib), (Some(8.0), Some(3.5)));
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
#[rustfmt::skip]
fn pool_plan_is_exactly_on_and_loan_tiers_are_one_or_on() {
    assert!(!serve(&[]).cpu_pool_plan && !serve(&[]).prefill_loan_tiers);
    for (value, want) in [("on", true), ("1", false), ("yes", false), ("off", false), ("", false)] {
        assert_eq!(serve(&[("LELEKA_CPU_POOL_PLAN", value)]).cpu_pool_plan, want, "plan {value:?}");
    }
    let tiers = [("1", true), ("on", true), ("0", false), ("off", false), ("yes", false), ("true", false), ("", false)];
    for (value, want) in tiers {
        assert_eq!(serve(&[("LELEKA_PREFILL_LOAN_TIERS", value)]).prefill_loan_tiers, want, "tiers {value:?}");
    }
}

#[test]
fn the_draft_chain_pipeline_is_one_or_on_and_off_by_default() {
    assert!(!serve(&[]).draft_chain_pipeline);
    for (value, want) in [("1", true), ("on", true), ("0", false), ("off", false), ("yes", false), ("", false)] {
        assert_eq!(serve(&[("LELEKA_DRAFT_CHAIN_PIPELINE", value)]).draft_chain_pipeline, want, "pipeline {value:?}");
    }
}

#[test]
fn the_prefix_park_switches_are_one_or_on_and_off_by_default() {
    let defaults = serve(&[]);
    assert!(!defaults.prefix_park_fast && !defaults.prefix_park_async);
    for (value, want) in [("1", true), ("on", true), ("0", false), ("off", false), ("yes", false), ("", false)] {
        assert_eq!(serve(&[("LELEKA_PREFIX_PARK_FAST", value)]).prefix_park_fast, want, "fast {value:?}");
        assert_eq!(serve(&[("LELEKA_PREFIX_PARK_ASYNC", value)]).prefix_park_async, want, "async {value:?}");
    }
    let fast_only = serve(&[("LELEKA_PREFIX_PARK_FAST", "1")]);
    assert!(fast_only.prefix_park_fast && !fast_only.prefix_park_async, "the two switches are independent");
}

#[test]
fn the_decode_graph_reuse_is_on_off_or_left_to_the_stack() {
    assert_eq!(serve(&[]).decode_graph_reuse, None);
    for (value, want) in
        [("1", Some(true)), ("on", Some(true)), ("0", Some(false)), ("off", Some(false)), ("yes", None), ("", None)]
    {
        assert_eq!(serve(&[("LELEKA_DECODE_GRAPH_REUSE", value)]).decode_graph_reuse, want, "reuse {value:?}");
    }
}

#[test]
fn the_draft_check_merge_is_one_or_on_and_off_by_default() {
    assert!(!serve(&[]).draft_check_merge);
    for (value, want) in [("1", true), ("on", true), ("0", false), ("off", false), ("yes", false), ("", false)] {
        assert_eq!(serve(&[("LELEKA_DRAFT_CHECK_MERGE", value)]).draft_check_merge, want, "merge {value:?}");
    }
}

#[test]
fn the_ring_prefetch_is_one_on_or_a_top_k_and_off_by_default() {
    use leleka_cuda_driver::ring_prefetch::RingPrefetchPolicy as P;
    let key = "LELEKA_PREFILL_RING_PREFETCH";
    assert_eq!(serve(&[]).prefill_ring_prefetch, None);
    let default = Some(P::new(P::DEFAULT_TOP_K, P::DEFAULT_WINDOW));
    #[rustfmt::skip]
    let rows = [
        ("1", default), ("on", default), ("200", Some(P::new(200, 8))), ("2", Some(P::new(2, 8))),
        ("512", Some(P::new(512, 8))), ("0", None), ("513", None), ("off", None), ("yes", None), (" 1", None),
        ("", None),
    ];
    for (value, want) in rows {
        assert_eq!(serve(&[(key, value)]).prefill_ring_prefetch, want, "{value:?}");
    }
    let window = |w: &str| serve(&[(key, "on"), ("LELEKA_PREFILL_RING_PREFETCH_WINDOW", w)]).prefill_ring_prefetch;
    assert_eq!(window("16"), Some(P::new(P::DEFAULT_TOP_K, 16)));
    for invalid in ["0", "65", "x", ""] {
        assert_eq!(window(invalid), default, "window {invalid:?} keeps the default");
    }
    assert_eq!(serve(&[("LELEKA_PREFILL_RING_PREFETCH_WINDOW", "4")]).prefill_ring_prefetch, None, "no switch: off");
    let detach = |v: &str| serve(&[(key, "on"), ("LELEKA_PREFILL_RING_PREFETCH_DETACH", v)]).prefill_ring_prefetch;
    assert_eq!(detach("1"), default.map(|p| p.with_detached_drains(true)));
    assert_eq!(detach("on"), default.map(|p| p.with_detached_drains(true)));
    for off in ["0", "yes", ""] {
        assert_eq!(detach(off), default, "detach {off:?} stays off");
    }
}

#[test]
fn the_prefill_gdn_tensor_core_scan_is_one_or_on_and_off_by_default() {
    assert!(!serve(&[]).prefill_gdn_tc);
    for (value, want) in
        [("1", true), ("on", true), ("0", false), ("off", false), ("yes", false), ("true", false), ("", false)]
    {
        assert_eq!(serve(&[("LELEKA_PREFILL_GDN_TC", value)]).prefill_gdn_tc, want, "gdn tc {value:?}");
    }
}
