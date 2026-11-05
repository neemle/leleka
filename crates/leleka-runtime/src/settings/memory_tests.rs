//! Golden cases of the memory topic: each row is what the call site this field replaced returned for that value.
use super::*;

fn memory(pairs: &[(&str, &str)]) -> MemorySettings {
    MemorySettings::from_source(&MapEnv::of(pairs))
}

fn rows(key: &str, field: fn(&MemorySettings) -> bool, unset: bool, values: &[(&str, bool)]) {
    assert_eq!(field(&memory(&[])), unset, "{key} unset");
    for (value, want) in values {
        assert_eq!(field(&memory(&[(key, value)])), *want, "{key}={value:?}");
    }
}

#[test]
fn span_cache_and_swap_wait_are_on_unless_off_or_zero() {
    let spellings = [
        ("off", false),
        ("0", false),
        ("on", true),
        ("1", true),
        ("OFF", true),
        ("", true),
    ];
    rows("LELEKA_SPAN_CACHE", |m| m.span_cache, true, &spellings);
    rows("LELEKA_SERVE_SWAP_WAIT", |m| m.swap_wait, true, &spellings);
    rows(
        "LELEKA_CPU_ADMIT_EAGER",
        |m| m.cpu_admit_eager,
        true,
        &spellings,
    );
}

#[test]
fn refill_defer_and_locked_only_are_on_or_one() {
    let spellings = [
        ("on", true),
        ("1", true),
        ("off", false),
        ("0", false),
        ("yes", false),
        ("", false),
    ];
    rows("LELEKA_REFILL_DEFER", |m| m.refill_defer, false, &spellings);
    rows(
        "LELEKA_PCIE_LOCKED_ONLY",
        |m| m.pcie_locked_only,
        false,
        &spellings,
    );
}

#[test]
fn the_pcie_auto_modes_are_exact_words() {
    rows(
        "LELEKA_PCIE_AUTO",
        |m| m.pcie_auto_lag,
        false,
        &[("lag", true), ("on", false), ("LAG", false), ("", false)],
    );
    rows(
        "LELEKA_PCIE_AUTO",
        |m| m.pcie_auto_on,
        false,
        &[("on", true), ("lag", false), ("1", false), ("", false)],
    );
}

#[test]
fn the_pool_switches_are_exact_words() {
    rows(
        "LELEKA_CPU_POOL_FENCE",
        |m| m.cpu_pool_group_fence,
        true,
        &[("job", false), ("group", true), ("JOB", true), ("", true)],
    );
    rows(
        "LELEKA_CPU_POOL_LOOKAHEAD",
        |m| m.cpu_pool_lookahead,
        false,
        &[("on", true), ("1", false), ("off", false)],
    );
    rows(
        "LELEKA_OPEN_CACHE",
        |m| m.open_cache,
        false,
        &[("on", true), ("1", false), ("off", false)],
    );
}

#[test]
fn per_layer_sizing_is_on_unless_exactly_zero() {
    let key = "LELEKA_ORIGINAL_SERVE_PER_LAYER_SIZED";
    rows(
        key,
        |m| m.per_layer_sized,
        true,
        &[
            ("0", false),
            ("off", true),
            ("1", true),
            ("", true),
            ("00", true),
        ],
    );
}

#[test]
fn the_adaptive_tuning_numbers_are_finite_f32_or_the_default() {
    let (count, margin) = ("LELEKA_ADAPT_MIN_COUNT", "LELEKA_ADAPT_MARGIN");
    assert_eq!(
        (memory(&[]).adapt_min_count, memory(&[]).adapt_margin),
        (2.0, 1.5)
    );
    for (value, want) in [
        ("3", 3.0),
        ("0.5", 0.5),
        ("-1", -1.0),
        ("inf", 2.0),
        ("NaN", 2.0),
        ("x", 2.0),
        (" 3", 2.0),
        ("", 2.0),
    ] {
        assert_eq!(
            memory(&[(count, value)]).adapt_min_count,
            want,
            "{count}={value:?}"
        );
    }
    for (value, want) in [("2", 2.0), ("inf", 1.5), ("x", 1.5), ("3 ", 1.5)] {
        assert_eq!(
            memory(&[(margin, value)]).adapt_margin,
            want,
            "{margin}={value:?}"
        );
    }
}

#[test]
fn the_adaptive_decay_is_kept_as_set_for_its_range_check() {
    assert_eq!(memory(&[]).adapt_decay, None);
    assert_eq!(
        memory(&[("LELEKA_ADAPT_DECAY", " 0.5 ")])
            .adapt_decay
            .as_deref(),
        Some(" 0.5 ")
    );
}

#[test]
fn the_tail_skip_numbers_are_trimmed() {
    assert_eq!(memory(&[]).route_tail_skip, None);
    for (value, want) in [
        ("7", Some(7)),
        (" 7 ", Some(7)),
        ("0", Some(0)),
        ("-1", None),
        ("7.0", None),
        ("x", None),
        ("", None),
    ] {
        assert_eq!(
            memory(&[("LELEKA_ROUTE_TAIL_SKIP", value)]).route_tail_skip,
            want,
            "{value:?}"
        );
    }
    let key = "LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED";
    assert_eq!(memory(&[]).route_tail_skip_max_cached, 90.0);
    for (value, want) in [
        ("50", 50.0),
        (" 50 ", 50.0),
        ("0", 0.0),
        ("-5", -5.0),
        ("x", 90.0),
        ("", 90.0),
    ] {
        assert_eq!(
            memory(&[(key, value)]).route_tail_skip_max_cached,
            want,
            "{value:?}"
        );
    }
    assert!(
        memory(&[(key, "NaN")]).route_tail_skip_max_cached.is_nan(),
        "a NaN limit is not replaced"
    );
    assert!(
        memory(&[(key, "inf")])
            .route_tail_skip_max_cached
            .is_infinite()
    );
}

#[test]
fn the_cache_fail_count_is_an_untrimmed_i32() {
    let key = "STRATA_TEST_CACHE_FAIL";
    assert_eq!(memory(&[]).test_cache_fail, 0);
    for (value, want) in [
        ("2", 2),
        ("-1", -1),
        ("x", 0),
        (" 2", 0),
        ("2.5", 0),
        ("", 0),
    ] {
        assert_eq!(memory(&[(key, value)]).test_cache_fail, want, "{value:?}");
    }
}

#[test]
fn the_pool_words_and_paths_are_kept_as_set() {
    let none = memory(&[]);
    assert_eq!(
        (
            none.cpu_pool,
            none.cpu_prefetch,
            none.dump_routing,
            none.cpu_prefetch_off_file
        ),
        (None, None, None, None)
    );
    let set = memory(&[
        ("LELEKA_CPU_POOL", "legacy"),
        ("LELEKA_CPU_PREFETCH", "auto"),
        ("LELEKA_ORIGINAL_SERVE_DUMP_ROUTING", "/tmp/r"),
        ("LELEKA_CPU_PREFETCH_OFF_FILE", "/tmp/off"),
    ]);
    assert_eq!(set.cpu_pool.as_deref(), Some("legacy"));
    assert_eq!(set.cpu_prefetch.as_deref(), Some("auto"));
    assert_eq!(set.dump_routing, Some(std::ffi::OsString::from("/tmp/r")));
    assert_eq!(
        set.cpu_prefetch_off_file,
        Some(std::ffi::OsString::from("/tmp/off"))
    );
}
