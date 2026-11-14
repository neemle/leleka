//! Recording the settings, the request and answer files, persisting the config and the effective summary.

use super::{
    CPU_WORKERS_ENV, Dirs, Outcome, Paths, Preset, Request, RunConfig, State, Value, big_host, effective, json,
    persist, persist_offline, plan, plan_on_big_host, read_outcome, record_settings, request, server_config,
    take_request, write_outcome, write_request,
};

#[test]
fn recording_settings_updates_the_profile_and_the_base_and_lets_an_explicit_worker_count_win() {
    let mut config = plan_on_big_host(&server_config(), None, Some(Preset::Workstation))
        .unwrap()
        .config;
    assert_eq!(
        config.engine_env.get(CPU_WORKERS_ENV).map(String::as_str),
        Some("15")
    );
    assert_two_settings_are_recorded(&mut config);
    assert_eq!(config.profile.context_tokens, 65536);
    assert_eq!(config.base_profile.as_ref().unwrap().context_tokens, 65536);
    assert_eq!(
        config
            .engine_environment()
            .get(CPU_WORKERS_ENV)
            .map(String::as_str),
        Some("5")
    );
    check_an_invalid_document_leaves_the_config_alone(config.clone());
    check_a_preset_switch_keeps_the_explicit_setting(config);
}

fn assert_two_settings_are_recorded(config: &mut RunConfig) {
    let changed = record_settings(
        config,
        json!({"context_tokens": 65536, "cpu_workers": 5})
            .as_object()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        changed,
        vec!["context_tokens".to_owned(), "cpu_workers".to_owned()]
    );
}

fn check_an_invalid_document_leaves_the_config_alone(mut config: RunConfig) {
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
}

fn check_a_preset_switch_keeps_the_explicit_setting(config: RunConfig) {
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
    let (root, dirs) = scratch_dirs("leleka-reconf");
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
    check_corrupt_request_is_reported(&paths);
    check_outcome_round_trips(&paths, &asked);
    let _ = std::fs::remove_dir_all(&root);
}

fn check_corrupt_request_is_reported(paths: &Paths) {
    // a corrupt request is reported, not retried forever
    std::fs::write(paths.reconfigure_request(), "{not json").unwrap();
    assert!(
        take_request(paths)
            .unwrap()
            .unwrap_err()
            .contains("invalid")
    );
    assert!(!paths.reconfigure_request().exists());
}

fn check_outcome_round_trips(paths: &Paths, asked: &Request) {
    let outcome = Outcome {
        id: asked.id.clone(),
        state: State::Refused,
        message: "no".into(),
        effective: None,
        persisted: false,
    };
    write_outcome(paths, &outcome).unwrap();
    assert_eq!(read_outcome(paths, &asked.id), Some(outcome));
    assert_eq!(read_outcome(paths, "other"), None);
}

/// A fresh scratch directory with the three directories of an installation under it.
fn scratch_dirs(prefix: &str) -> (std::path::PathBuf, Dirs) {
    let root = std::env::temp_dir().join(format!("{prefix}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dirs = Dirs {
        prefix: root.join("p"),
        state: root.join("s"),
        assets: root.join("a"),
    };
    (root, dirs)
}

#[test]
fn persisting_writes_a_private_config_that_reads_back_and_refreshes_the_api_context() {
    let (root, dirs) = scratch_dirs("leleka-persist");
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
    check_strata_and_mode(&paths);
    let _ = std::fs::remove_dir_all(&root);
}

fn check_strata_and_mode(paths: &Paths) {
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
}

#[test]
fn the_effective_summary_names_the_numbers_in_force() {
    let summary = effective(&server_config());
    // the 5090 profile ships 32819404800 bytes (31,299 MiB, "31,300 MiB" in the slots-footprint notes), the budget the
    // dense-slab slot gain needs
    assert_eq!(
        summary["gpu_budget_gib"],
        32819404800_f64 / (1u64 << 30) as f64
    );
    assert_eq!(summary["preset"], "dedicated");
    assert_eq!(summary["context_tokens"], 262144);
    assert_eq!(summary["cpu_workers"], 15);
}
