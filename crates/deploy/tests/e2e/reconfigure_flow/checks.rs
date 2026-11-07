//! Checks of the reconfigure scenarios: what the new, the restored and the unchanged engine must show.

use super::*;

pub(super) fn check_only_the_engine_was_replaced(
    fixture: &Fixture,
    (engine, gateway, api): (u64, u64, u64),
) {
    let after = fixture.wait_for("ready again", Duration::from_secs(60), |s| {
        s["phase"] == "ready"
    });
    assert_ne!(
        after["engine_pid"].as_u64().unwrap(),
        engine,
        "the engine process is new"
    );
    assert!(!pid_alive(engine), "the old engine is gone");
    assert_eq!(
        after["gateway_pid"].as_u64().unwrap(),
        gateway,
        "the gateway keeps its process"
    );
    assert_eq!(
        after["api_pid"].as_u64().unwrap(),
        api,
        "the API keeps its process"
    );
    assert_eq!(
        after["engine_restarts"], 0,
        "a planned restart is not a crash"
    );
    assert_eq!(fixture.http_status("/ready"), 200);
}

/// The second engine has the new budget and is handed the first one's verified sealed descriptor.
pub(super) fn check_new_engine_arguments(service: &Service) {
    let fixture = &service.fixture;
    let starts = service.starts();
    assert_eq!(starts.len(), 2, "{starts:?}");
    assert!(
        starts[0].contains(&format!("--gpu-budget {}", 15 * GIB)),
        "{}",
        starts[0]
    );
    assert!(
        starts[1].contains(&format!("--gpu-budget {}", 2 * GIB)),
        "{}",
        starts[1]
    );
    // the sealed descriptor of the first engine was handed on, and it is the one already verified
    assert!(
        starts[1].contains("--kar-archive-fd") && starts[1].contains("--kar-attested-by-stamp"),
        "{}",
        starts[1]
    );
    let engine_log = fs::read_to_string(fixture.dirs.paths().logs().join("engine.log")).unwrap();
    assert_eq!(engine_log.matches("kar fd ").count(), 2, "{engine_log}");
}

pub(super) fn check_the_budget_change_was_not_persisted(service: &Service, before: &str) {
    let fixture = &service.fixture;
    // not persisted: the file still has the old budget
    assert_eq!(
        fs::read_to_string(fixture.dirs.paths().run_config()).unwrap(),
        before
    );
}

pub(super) fn check_the_same_budget_is_a_noop(service: &Service) {
    let fixture = &service.fixture;
    // asking for what is in force is answered at once, without another restart
    let same = ask(
        fixture,
        &request("same", Some(2), None, json!({}), false),
        Duration::from_secs(20),
    );
    assert_eq!(
        (same.state, same.message.contains("already")),
        (State::Done, true),
        "{}",
        same.message
    );
    assert_eq!(service.starts().len(), 2);
}

pub(super) fn check_persisted_numbers_survive(
    service: &Service,
    gateway: u64,
    api: u64,
    config: &RunConfig,
) {
    let fixture = &service.fixture;
    check_the_base_profile_is_kept(config);
    check_the_cpu_workers_are_three(config);
    // the API advertises the new context: its process was restarted on the same port, the gateway was not
    let strata: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(fixture.dirs.paths().strata_config()).unwrap())
            .unwrap();
    assert_eq!(strata["runtime"]["max_context"], 4096);
    let after = fixture.wait_for("ready again", Duration::from_secs(60), |s| {
        s["phase"] == "ready"
    });
    assert_ne!(after["api_pid"].as_u64().unwrap(), api);
    assert_eq!(after["gateway_pid"].as_u64().unwrap(), gateway);
    assert_eq!(fixture.http_status("/ready"), 200);
    check_crash_restart_keeps_the_new_numbers(service, &after);
}

fn check_the_base_profile_is_kept(config: &RunConfig) {
    assert!(
        config.base_profile.is_some(),
        "the unmodified profile is kept to undo the preset"
    );
}

fn check_the_cpu_workers_are_three(config: &RunConfig) {
    assert_eq!(
        config
            .engine_environment()
            .get("LELEKA_ORIGINAL_SERVE_CPU_WORKERS")
            .map(String::as_str),
        Some("3")
    );
}

pub(super) fn check_crash_restart_keeps_the_new_numbers(
    service: &Service,
    after: &serde_json::Value,
) {
    let fixture = &service.fixture;
    // a crash of the new engine restarts it with the new numbers, not the old ones
    signal(after["engine_pid"].as_u64().unwrap(), "KILL");
    let again = fixture.wait_for("crash restart", Duration::from_secs(60), |s| {
        s["phase"] == "ready" && s["engine_restarts"] == 1
    });
    assert_ne!(again["engine_pid"], after["engine_pid"]);
    let starts = service.starts();
    let last = starts.last().unwrap();
    assert!(
        last.contains(&format!("--gpu-budget {}", 3 * GIB))
            && last.contains("--context-tokens 4096"),
        "{last}"
    );
}

pub(super) fn check_an_unpersisted_document_is_not_stored(service: &Service) {
    let fixture = &service.fixture;
    // not persisted: in force for this supervisor only
    let quiet = ask(
        fixture,
        &request("quiet", None, None, json!({"context_tokens": 2048}), false),
        Duration::from_secs(30),
    );
    assert_eq!((quiet.state, quiet.persisted), (State::Done, false));
    let file = leleka_deploy::config::RunConfig::read(&fixture.dirs.paths().run_config()).unwrap();
    assert_ne!(file.profile.context_tokens, 2048);
}

pub(super) fn check_an_invalid_document_is_refused(service: &Service) {
    let fixture = &service.fixture;
    // an invalid document is refused and changes nothing
    let bad = ask(
        fixture,
        &request("bad", None, None, json!({"cpu_workers": 99}), true),
        Duration::from_secs(30),
    );
    assert_eq!(bad.state, State::Refused);
    assert!(bad.message.contains("cpu_workers"), "{}", bad.message);
}

pub(super) fn check_failed_new_engine_restores_the_old_one(service: &Service, engine: u64) {
    let fixture = &service.fixture;
    // a budget the new engine cannot start with: the previous engine is started again with the previous numbers
    fs::write(
        fixture.fake_dir().join("fail-engine-budget"),
        (4 * GIB).to_string(),
    )
    .unwrap();
    let outcome = ask(
        fixture,
        &request("fails", Some(4), None, json!({}), true),
        Duration::from_secs(180),
    );
    assert_eq!(
        outcome.state,
        State::Refused,
        "{}\n{}",
        outcome.message,
        fixture.logs()
    );
    assert!(
        outcome.message.contains("previous settings are back"),
        "{}",
        outcome.message
    );
    check_restored_engine(service, engine);
}

pub(super) fn check_restored_engine(service: &Service, engine: u64) {
    let fixture = &service.fixture;
    let restored = fixture.wait_for("restored", Duration::from_secs(60), |s| {
        s["phase"] == "ready"
    });
    assert_ne!(restored["engine_pid"].as_u64().unwrap(), engine);
    assert_eq!(fixture.http_status("/ready"), 200);
    let starts = service.starts();
    assert_eq!(starts.len(), 3, "{starts:?}");
    assert!(
        starts[1].contains(&format!("--gpu-budget {}", 4 * GIB))
            && starts[2].contains(&format!("--gpu-budget {}", 15 * GIB)),
        "{starts:?}"
    );
    // nothing was persisted from the failed attempt
    let config =
        leleka_deploy::config::RunConfig::read(&fixture.dirs.paths().run_config()).unwrap();
    assert_eq!(config.profile.gpu_budget_bytes, 15 * GIB);
}
