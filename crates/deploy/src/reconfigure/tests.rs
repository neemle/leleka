//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use crate::{config::Ports, facts::Memory, layout::Dirs, profile::KarSource};
use std::collections::BTreeMap;

fn gpu(total: u64, free: u64) -> Gpu {
    Gpu {
        index: 0,
        name: "NVIDIA GeForce RTX 5090".into(),
        driver: "595.99".into(),
        vram_total_mib: total,
        vram_free_mib: free,
        sm: Some(120),
    }
}

fn host(cores: u32, ram_gib: u64, avail_gib: u64, gpus: Vec<Gpu>) -> Facts {
    Facts {
        cpu_cores: cores,
        memory: Memory {
            total: ram_gib * GIB,
            available: avail_gib * GIB,
            swap_total: 0,
        },
        gpus,
        ..Facts::default()
    }
}

/// The server as `leleka up` left it (no preset): the dedicated profile of the RTX 5090.
fn server_config() -> RunConfig {
    let dirs = Dirs {
        prefix: "/opt/leleka".into(),
        state: "/var/lib/leleka/state".into(),
        assets: "/data".into(),
    };
    let ports = Ports {
        api: "127.0.0.1:8081".into(),
        engine: "127.0.0.1:18766".into(),
        daemon: "127.0.0.1:18080".into(),
    };
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    profile.memfd_extents = crate::profile::MemfdExtents::Full; // the tests describe the full copy; the shipped profile is `ple_only`
    // `up` resolved the dedicated preset's worker count into the environment
    let env = BTreeMap::from([(CPU_WORKERS_ENV.to_owned(), "15".to_owned())]);
    let mut config = RunConfig::new(&dirs, ports, 0, profile.clone(), env);
    config.base_profile = Some(profile);
    config
}

fn request(budget: Option<u64>, preset: Option<Preset>, settings: Value) -> Request {
    Request {
        id: "t".into(),
        gpu_budget_gib: budget,
        preset,
        settings: settings.as_object().cloned().unwrap_or_default(),
        persist: false,
    }
}

fn big_host() -> Facts {
    host(32, 121, 100, vec![gpu(32607, 32100)])
}

#[test]
fn runtime_settings_become_profile_fields_with_the_engines_ranges() {
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    let settings = json!({
        "context_tokens": 131072, "prefill_capacity": 4096, "kv_resident": 0, "prefix_cache_mib": "20480",
        "prefix_cache_tail": "reply", "prefix_cache_block": 4096, "prefix_retention_min": 30, "cpu_workers": 6, "spec_min_p": 0.5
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
    // the same document again changes nothing
    assert!(
        apply_settings(&mut profile, settings.as_object().unwrap())
            .unwrap()
            .is_empty()
    );
    // and they reach the engine as flags and environment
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
        args.contains("--prefix-cache-tail reply")
            && args.contains("--prefix-cache-block 4096"),
        "{args}"
    );
    assert!(args.contains("--spec-min-p 0.5"), "{args}");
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

#[test]
fn a_budget_change_is_planned_against_the_host_and_keeps_everything_else() {
    let config = server_config();
    let planned = plan(
        &config,
        &request(Some(24), None, json!({})),
        &big_host(),
        true,
    )
    .unwrap();
    assert!(!planned.unchanged);
    assert_eq!(planned.config.profile.gpu_budget_bytes, 24 * GIB);
    assert_eq!(
        planned
            .config
            .base_profile
            .as_ref()
            .unwrap()
            .gpu_budget_bytes,
        24 * GIB
    );
    assert_eq!(
        planned.config.profile.context_tokens,
        config.profile.context_tokens
    );
    assert_eq!(planned.config.preset, Preset::Dedicated);
    let args = planned
        .config
        .engine_args(crate::config::KarArg::Fd)
        .join(" ");
    assert!(
        args.contains(&format!("--gpu-budget {}", 24 * GIB)),
        "{args}"
    );
    // the same budget again is a no-op, not a five-minute restart
    // (the shipped 5090 budget is 31,299 MiB, which a whole-GiB request cannot restate: the no-op is checked on the 24 GiB just planned)
    let same = plan(
        &planned.config,
        &request(Some(24), None, json!({})),
        &big_host(),
        true,
    )
    .unwrap();
    assert!(same.unchanged, "the profile already has a 24 GiB budget");
}

#[test]
fn the_workstation_preset_applies_and_dedicated_undoes_it() {
    let config = server_config();
    let to_workstation = plan(
        &config,
        &request(None, Some(Preset::Workstation), json!({})),
        &big_host(),
        true,
    )
    .unwrap();
    let ws = &to_workstation.config;
    assert_eq!(ws.preset, Preset::Workstation);
    assert_eq!(
        ws.profile.gpu_budget_bytes,
        29 * GIB,
        "32100 MiB free minus the 2 GiB left to the desktop"
    );
    assert_eq!(ws.profile.memory.soft_floor_mib, Some(16384));
    assert_eq!(
        ws.engine_env.get(CPU_WORKERS_ENV).map(String::as_str),
        Some("15")
    );
    // back: the unmodified profile is restored from the recorded base
    let back = plan(
        ws,
        &request(None, Some(Preset::Dedicated), json!({})),
        &big_host(),
        true,
    )
    .unwrap();
    assert_eq!(back.config.profile, config.profile);
    assert_eq!(back.config.preset, Preset::Dedicated);
    // `--gpu-budget-gib N --preset workstation`: the explicit budget is what the engine gets, if the preset allows it
    let both = plan(
        &config,
        &request(Some(24), Some(Preset::Workstation), json!({})),
        &big_host(),
        true,
    )
    .unwrap();
    assert_eq!(both.config.profile.gpu_budget_bytes, 24 * GIB);
    assert_eq!(both.config.preset, Preset::Workstation);
    assert_eq!(both.config.profile.memory.soft_floor_mib, Some(16384));
}

#[test]
fn an_old_installation_without_a_recorded_base_cannot_undo_the_workstation_preset() {
    let mut config = server_config();
    config.base_profile = None;
    config.preset = Preset::Workstation;
    let error = plan(
        &config,
        &request(None, Some(Preset::Dedicated), json!({})),
        &big_host(),
        true,
    )
    .unwrap_err();
    assert!(error.contains("leleka up --preset dedicated"), "{error}");
    // staying on workstation, or going to it from dedicated, works without a base
    assert!(
        plan(
            &config,
            &request(Some(20), None, json!({})),
            &big_host(),
            true
        )
        .is_ok()
    );
    config.preset = Preset::Dedicated;
    assert!(
        plan(
            &config,
            &request(None, Some(Preset::Workstation), json!({})),
            &big_host(),
            true
        )
        .is_ok()
    );
}

#[test]
fn unsafe_values_are_refused_by_the_planner() {
    let config = server_config();
    let refused = |request: Request, facts: &Facts, resident: bool| {
        plan(&config, &request, facts, resident).unwrap_err()
    };
    // more than the card has
    let error = refused(request(Some(40), None, json!({})), &big_host(), true);
    assert!(error.contains("does not fit the 32607 MiB"), "{error}");
    // not a budget at all
    assert!(refused(request(Some(0), None, json!({})), &big_host(), true).contains("1..1024"));
    assert!(
        refused(request(Some(5000), None, json!({})), &big_host(), true).contains("1..1024")
    );
    // another process holds the card (checked once the engine is stopped)
    let busy = host(32, 121, 100, vec![gpu(32607, 9000)]);
    let error = refused(request(Some(24), None, json!({})), &busy, true);
    assert!(
        error.contains("9000 MiB free") && error.contains("needs"),
        "{error}"
    );
    // the optimistic view, used before the engine is stopped, does not charge the engine's own VRAM
    assert!(
        plan(
            &config,
            &request(Some(24), None, json!({})),
            &optimistic(&busy),
            true
        )
        .is_ok()
    );
    // the workstation preset on a card that is mostly taken is a problem, not a silent shrink
    let taken = host(32, 121, 100, vec![gpu(32607, 12000)]);
    let error = refused(
        request(None, Some(Preset::Workstation), json!({})),
        &taken,
        true,
    );
    assert!(error.contains("workstation preset"), "{error}");
    // an explicit budget the preset cannot give
    let error = refused(
        request(Some(30), Some(Preset::Workstation), json!({})),
        &big_host(),
        true,
    );
    assert!(error.contains("asks for more"), "{error}");
    // a bad runtime setting riding along refuses the whole request
    assert!(
        refused(
            request(Some(24), None, json!({"cpu_workers": 99})),
            &big_host(),
            true
        )
        .contains("cpu_workers")
    );
    // a host too small to keep the sealed archive and the preset's free memory: refused rather than switched to the file form
    let small = host(32, 64, 10, vec![gpu(32607, 32100)]);
    let error = refused(
        request(None, Some(Preset::Workstation), json!({})),
        &small,
        true,
    );
    assert!(
        error.contains("file-backed form") || error.contains("leleka up"),
        "{error}"
    );
}

#[test]
fn the_resident_archive_is_not_charged_twice_to_the_host() {
    // 121 GiB host, 66 GiB available *with* the 55 GB memfd already resident (what the supervisor sees): fits the dedicated preset
    let config = server_config();
    assert!(
        plan(
            &config,
            &request(Some(20), None, json!({})),
            &host(32, 121, 66, vec![gpu(32607, 32100)]),
            true
        )
        .is_ok()
    );
    // a profile that reads the archive from a file keeps charging it to the planner as before
    let mut file = server_config();
    file.profile.kar_source = KarSource::File;
    file.base_profile = Some(file.profile.clone());
    assert!(
        plan(
            &file,
            &request(Some(20), None, json!({})),
            &host(32, 121, 40, vec![gpu(32607, 32100)]),
            false
        )
        .is_ok()
    );
}

#[test]
fn recording_settings_updates_the_profile_and_the_base_and_lets_an_explicit_worker_count_win() {
    let mut config = plan(
        &server_config(),
        &request(None, Some(Preset::Workstation), json!({})),
        &big_host(),
        true,
    )
    .unwrap()
    .config;
    assert_eq!(
        config.engine_env.get(CPU_WORKERS_ENV).map(String::as_str),
        Some("15")
    );
    let changed = record_settings(
        &mut config,
        json!({"context_tokens": 65536, "cpu_workers": 5})
            .as_object()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        changed,
        vec!["context_tokens".to_owned(), "cpu_workers".to_owned()]
    );
    assert_eq!(config.profile.context_tokens, 65536);
    assert_eq!(config.base_profile.as_ref().unwrap().context_tokens, 65536);
    assert_eq!(
        config
            .engine_environment()
            .get(CPU_WORKERS_ENV)
            .map(String::as_str),
        Some("5")
    );
    // an invalid document leaves the configuration alone
    let before = config.clone();
    assert!(
        record_settings(
            &mut config,
            json!({"context_tokens": 0}).as_object().unwrap()
        )
        .is_err()
    );
    assert_eq!(config, before);
    // switching preset afterwards keeps the explicit setting
    let again = plan(
        &config,
        &request(None, Some(Preset::Dedicated), json!({})),
        &big_host(),
        true,
    )
    .unwrap()
    .config;
    assert_eq!(again.profile.context_tokens, 65536);
    assert_eq!(
        again
            .engine_environment()
            .get(CPU_WORKERS_ENV)
            .map(String::as_str),
        Some("5")
    );
}

#[test]
fn the_request_and_answer_files_round_trip_and_a_request_runs_once() {
    let root = std::env::temp_dir().join(format!("leleka-reconf-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dirs = Dirs {
        prefix: root.join("p"),
        state: root.join("s"),
        assets: root.join("a"),
    };
    let paths = dirs.paths();
    std::fs::create_dir_all(paths.run_dir()).unwrap();
    assert!(take_request(&paths).is_none());
    let asked = request(
        Some(24),
        Some(Preset::Workstation),
        json!({"context_tokens": 65536}),
    );
    write_request(&paths, &asked).unwrap();
    assert!(
        write_request(&paths, &asked)
            .unwrap_err()
            .contains("waiting")
    );
    assert_eq!(take_request(&paths).unwrap().unwrap(), asked);
    assert!(take_request(&paths).is_none(), "the file is consumed");
    // a corrupt request is reported, not retried forever
    std::fs::write(paths.reconfigure_request(), "{not json").unwrap();
    assert!(
        take_request(&paths)
            .unwrap()
            .unwrap_err()
            .contains("invalid")
    );
    assert!(!paths.reconfigure_request().exists());
    let outcome = Outcome {
        id: asked.id.clone(),
        state: State::Refused,
        message: "no".into(),
        effective: None,
        persisted: false,
    };
    write_outcome(&paths, &outcome).unwrap();
    assert_eq!(read_outcome(&paths, &asked.id), Some(outcome));
    assert_eq!(read_outcome(&paths, "other"), None);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn persisting_writes_a_private_config_that_reads_back_and_refreshes_the_api_context() {
    let root = std::env::temp_dir().join(format!("leleka-persist-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dirs = Dirs {
        prefix: root.join("p"),
        state: root.join("s"),
        assets: root.join("a"),
    };
    let paths = dirs.paths();
    std::fs::create_dir_all(paths.run_dir()).unwrap();
    let mut config = server_config();
    config.prefix = dirs.prefix.display().to_string();
    config.state = dirs.state.display().to_string();
    config.assets = dirs.assets.display().to_string();
    persist(&paths, &config).unwrap();
    let changed = persist_offline(
        &paths,
        json!({"context_tokens": 100000, "prefix_cache_tail": "prompt"})
            .as_object()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(changed.len(), 2);
    let back = RunConfig::read(&paths.run_config()).unwrap();
    assert_eq!(back.profile.context_tokens, 100000);
    assert_eq!(
        back.profile.memory.prefix_cache_tail.as_deref(),
        Some("prompt")
    );
    let strata: Value =
        serde_json::from_str(&std::fs::read_to_string(paths.strata_config()).unwrap()).unwrap();
    assert_eq!(strata["runtime"]["max_context"], 100000);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(paths.run_config())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn the_effective_summary_names_the_numbers_in_force() {
    let summary = effective(&server_config());
    // the 5090 profile ships 32819404800 bytes (31,299 MiB, "31,300 MiB" in the slots-footprint notes), the budget the dense-slab slot gain needs
    assert_eq!(
        summary["gpu_budget_gib"],
        32819404800_f64 / (1u64 << 30) as f64
    );
    assert_eq!(summary["preset"], "dedicated");
    assert_eq!(summary["context_tokens"], 262144);
    assert_eq!(summary["cpu_workers"], 15);
}
