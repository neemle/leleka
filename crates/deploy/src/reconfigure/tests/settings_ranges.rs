//! Runtime settings become profile fields within the engine's ranges; invalid and unsafe values change nothing.

use super::{
    BTreeMap, CPU_WORKERS_ENV, Dirs, Facts, Ports, Preset, Profile, Request, RunConfig, apply_settings, big_host, gpu,
    host, json, optimistic, plan, request, server_config,
};

#[test]
fn runtime_settings_become_profile_fields_with_the_engines_ranges() {
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    let settings = json!({
        "context_tokens": 131072, "prefill_capacity": 4096, "kv_resident": 0, "prefix_cache_mib": "20480",
        "prefix_cache_tail": "reply", "prefix_cache_block": 4096, "prefix_retention_min": 30,
        "cpu_workers": 6, "spec_min_p": 0.5
    });
    let changed = apply_settings(&mut profile, settings.as_object().unwrap()).unwrap();
    for name in [
        "context_tokens",
        "prefill_capacity",
        "prefix_cache_mib",
        "prefix_cache_block",
        "prefix_retention_min",
        "cpu_workers",
        "spec_min_p",
    ] {
        assert!(changed.iter().any(|c| c == name), "{name} in {changed:?}");
    }
    check_profile_fields(&profile);
    // the same document again changes nothing
    assert!(
        apply_settings(&mut profile, settings.as_object().unwrap())
            .unwrap()
            .is_empty()
    );
    // and they reach the engine as flags and environment
    check_engine_flags(profile);
}

fn check_profile_fields(profile: &Profile) {
    assert_eq!(
        (
            profile.context_tokens,
            profile.prefill_capacity,
            profile.kv_resident
        ),
        (131072, Some(4096), Some(0))
    );
    assert_eq!(profile.memory.prefix_cache_mib.as_deref(), Some("20480"));
    assert_eq!(profile.memory.prefix_cache_tail.as_deref(), Some("reply"));
    assert_eq!(
        (
            profile.memory.prefix_cache_block,
            profile.memory.prefix_retention_min
        ),
        (Some(4096), Some(30))
    );
    assert_eq!(
        profile.engine_env.get(CPU_WORKERS_ENV).map(String::as_str),
        Some("6")
    );
    assert_eq!(profile.spec_min_p, Some(0.5));
}

fn check_engine_flags(profile: Profile) {
    let config = RunConfig::new(
        &Dirs {
            prefix: "/p".into(),
            state: "/s".into(),
            assets: "/a".into(),
        },
        Ports {
            api: "127.0.0.1:1".into(),
            engine: "127.0.0.1:2".into(),
            daemon: "127.0.0.1:3".into(),
        },
        0,
        profile,
        BTreeMap::new(),
    );
    check_engine_arguments(&config);
    check_engine_environment(&config);
}

fn check_engine_arguments(config: &RunConfig) {
    let args = config.engine_args(crate::config::KarArg::Fd).join(" ");
    assert!(
        args.contains("--context-tokens 131072")
            && args.contains("--original-prefill-capacity 4096"),
        "{args}"
    );
    assert!(
        args.contains("--kv-resident 0") && args.contains("--prefix-cache-mib 20480"),
        "{args}"
    );
    assert!(
        args.contains("--prefix-cache-tail reply") && args.contains("--prefix-cache-block 4096"),
        "{args}"
    );
    assert!(args.contains("--spec-min-p 0.5"), "{args}");
}

fn check_engine_environment(config: &RunConfig) {
    let env = config.engine_environment();
    assert_eq!(
        env.get("LELEKA_PREFIX_RETENTION_S").map(String::as_str),
        Some("1800")
    );
    assert_eq!(env.get(CPU_WORKERS_ENV).map(String::as_str), Some("6"));
}

#[test]
fn invalid_settings_change_nothing_and_say_why() {
    for (bad, why) in [
        (json!({"context_tokens": 0}), "context_tokens"),
        (json!({"context_tokens": 300000}), "context_tokens"),
        (json!({"context_tokens": "big"}), "whole number"),
        (json!({"prefill_capacity": 5000}), "prefill_capacity"),
        (json!({"kv_resident": 1000}), "kv_resident"),
        (json!({"cpu_workers": 0}), "cpu_workers"),
        (json!({"cpu_workers": 65}), "cpu_workers"),
        (json!({"spec_min_p": 1.5}), "spec_min_p"),
        (json!({"prefix_cache_tail": "always"}), "prefix_cache_tail"),
        (json!({"prefix_cache_mib": "lots"}), "prefix_cache_mib"),
        (json!({"prefix_cache_block": 300}), "multiple of 256"),
        (
            json!({"prefill_capacity": 4096, "prefix_cache_block": 8192}),
            "larger than the prefill chunk",
        ),
        (json!({"nonsense": 1}), "unknown setting"),
    ] {
        let mut profile = Profile::builtin("rtx5090-32g").unwrap();
        let before = profile.clone();
        let error = apply_settings(&mut profile, bad.as_object().unwrap()).unwrap_err();
        assert!(error.contains(why), "{bad}: {error}");
        assert_eq!(profile, before, "{bad} must change nothing");
    }
}

#[test]
fn the_prefix_cache_can_be_switched_off_and_a_member_alone_turns_it_on() {
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    // a `ple_only` profile refuses an `auto` cache (the freed RAM would be refilled); the full form accepts it
    profile.memfd_extents = crate::profile::MemfdExtents::Full;
    profile.memory.prefix_cache_mib = None;
    apply_settings(
        &mut profile,
        json!({"prefix_cache_tail": "prompt"}).as_object().unwrap(),
    )
    .unwrap();
    assert_eq!(
        profile.memory.prefix_cache_mib.as_deref(),
        Some("auto"),
        "the engine opens an auto cache for a lone member"
    );
    apply_settings(
        &mut profile,
        json!({"prefix_cache_mib": "off"}).as_object().unwrap(),
    )
    .unwrap();
    assert_eq!(profile.memory.prefix_cache_mib.as_deref(), Some("0"));
    profile.memory.prefix_cache_block = Some(512);
    let mut config = server_config();
    config.profile = profile;
    let args = config.engine_args(crate::config::KarArg::Fd).join(" ");
    assert!(
        !args.contains("--prefix-cache-block"),
        "a block is not passed while the cache is off: {args}"
    );
}

/// The refusal `plan` gives for a request on the server configuration, the archive being resident.
fn refused(request: Request, facts: &Facts) -> String {
    plan(&server_config(), &request, facts, true).unwrap_err()
}

#[test]
fn unsafe_values_are_refused_by_the_planner() {
    check_a_budget_beyond_the_card_is_refused();
    check_a_budget_outside_the_range_is_refused();
    check_a_busy_card_is_refused_only_once_the_engine_is_stopped();
    check_the_workstation_preset_never_shrinks_silently();
    // a bad runtime setting riding along refuses the whole request
    assert!(
        refused(
            request(Some(24), None, json!({"cpu_workers": 99})),
            &big_host()
        )
        .contains("cpu_workers")
    );
    // a host too small to keep the sealed archive and the preset's free memory: refused rather than switched to the
    // file form
    let small = host(32, 64, 10, vec![gpu(32607, 32100)]);
    let error = refused(request(None, Some(Preset::Workstation), json!({})), &small);
    assert!(
        error.contains("file-backed form") || error.contains("leleka up"),
        "{error}"
    );
}

fn check_a_budget_beyond_the_card_is_refused() {
    // more than the card has
    let error = refused(request(Some(40), None, json!({})), &big_host());
    assert!(error.contains("does not fit the 32607 MiB"), "{error}");
}

fn check_a_budget_outside_the_range_is_refused() {
    // not a budget at all
    assert!(refused(request(Some(0), None, json!({})), &big_host()).contains("1..1024"));
    assert!(refused(request(Some(5000), None, json!({})), &big_host()).contains("1..1024"));
}

fn check_a_busy_card_is_refused_only_once_the_engine_is_stopped() {
    // another process holds the card (checked once the engine is stopped)
    let busy = host(32, 121, 100, vec![gpu(32607, 9000)]);
    let error = refused(request(Some(24), None, json!({})), &busy);
    assert!(
        error.contains("9000 MiB free") && error.contains("needs"),
        "{error}"
    );
    // the optimistic view, used before the engine is stopped, does not charge the engine's own VRAM
    assert!(
        plan(
            &server_config(),
            &request(Some(24), None, json!({})),
            &optimistic(&busy),
            true
        )
        .is_ok()
    );
}

fn check_the_workstation_preset_never_shrinks_silently() {
    // the workstation preset on a card that is mostly taken is a problem, not a silent shrink
    let taken = host(32, 121, 100, vec![gpu(32607, 12000)]);
    let error = refused(request(None, Some(Preset::Workstation), json!({})), &taken);
    assert!(error.contains("workstation preset"), "{error}");
    // an explicit budget the preset cannot give
    let error = refused(
        request(Some(30), Some(Preset::Workstation), json!({})),
        &big_host(),
    );
    assert!(error.contains("asks for more"), "{error}");
}
