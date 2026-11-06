//! Reconfigure flows against the fake runtime: planning, persisting, restart and rollback.

use crate::harness::*;
use leleka_deploy::config::RunConfig;
use leleka_deploy::profile::{KarSource, Profile};
use leleka_deploy::reconfigure::{Outcome, Request, State, read_outcome, write_request};
use leleka_deploy::resources::Preset;
use serde_json::json;
use std::{
    fs,
    process::{Child, Command as Process},
    time::{Duration, Instant},
};

const GIB: u64 = 1 << 30;

#[test]
fn a_new_budget_restarts_only_the_engine_with_the_same_sealed_archive() {
    let service = start("reconf-budget");
    let fixture = &service.fixture;
    let (engine, gateway, api) = (
        service.first["engine_pid"].as_u64().unwrap(),
        service.first["gateway_pid"].as_u64().unwrap(),
        service.first["api_pid"].as_u64().unwrap(),
    );
    let before = fs::read_to_string(fixture.dirs.paths().run_config()).unwrap();
    let outcome = ask(
        fixture,
        &request("budget", Some(2), None, json!({}), false),
        Duration::from_secs(120),
    );
    assert_eq!(
        outcome.state,
        State::Done,
        "{}\n{}",
        outcome.message,
        fixture.logs()
    );
    assert!(!outcome.persisted);
    assert_eq!(outcome.effective.as_ref().unwrap()["gpu_budget_gib"], 2.0);
    check_only_the_engine_was_replaced(fixture, (engine, gateway, api));
    check_new_engine_arguments(&service);
    check_not_persisted_and_same_budget_is_a_noop(&service, &before);
    service.stop();
}

fn check_only_the_engine_was_replaced(fixture: &Fixture, (engine, gateway, api): (u64, u64, u64)) {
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
fn check_new_engine_arguments(service: &Service) {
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

fn check_not_persisted_and_same_budget_is_a_noop(service: &Service, before: &str) {
    let fixture = &service.fixture;
    // not persisted: the file still has the old budget
    assert_eq!(
        fs::read_to_string(fixture.dirs.paths().run_config()).unwrap(),
        before
    );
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

#[test]
fn persist_writes_the_files_and_a_crash_restart_keeps_the_new_numbers() {
    let service = start("reconf-persist");
    let fixture = &service.fixture;
    let gateway = service.first["gateway_pid"].as_u64().unwrap();
    let api = service.first["api_pid"].as_u64().unwrap();
    let outcome = ask(
        fixture,
        &request(
            "persist",
            Some(3),
            Some(Preset::Workstation),
            json!({"context_tokens": 4096, "cpu_workers": 3}),
            true,
        ),
        Duration::from_secs(120),
    );
    assert_eq!(
        outcome.state,
        State::Done,
        "{}\n{}",
        outcome.message,
        fixture.logs()
    );
    assert!(outcome.persisted, "{}", outcome.message);
    let config =
        leleka_deploy::config::RunConfig::read(&fixture.dirs.paths().run_config()).unwrap();
    assert_eq!(config.profile.gpu_budget_bytes, 3 * GIB);
    assert_eq!(config.profile.context_tokens, 4096);
    assert_eq!(config.preset, Preset::Workstation);
    check_persisted_numbers_survive(&service, gateway, api, &config);
    service.stop();
}

fn check_persisted_numbers_survive(service: &Service, gateway: u64, api: u64, config: &RunConfig) {
    let fixture = &service.fixture;
    assert!(
        config.base_profile.is_some(),
        "the unmodified profile is kept to undo the preset"
    );
    assert_eq!(
        config
            .engine_environment()
            .get("LELEKA_ORIGINAL_SERVE_CPU_WORKERS")
            .map(String::as_str),
        Some("3")
    );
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

fn check_crash_restart_keeps_the_new_numbers(service: &Service, after: &serde_json::Value) {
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

#[test]
fn settings_alone_are_recorded_and_persisted_without_a_restart() {
    let service = start("reconf-record");
    let fixture = &service.fixture;
    let engine = service.first["engine_pid"].as_u64().unwrap();
    let outcome = ask(
        fixture,
        &request(
            "record",
            None,
            None,
            json!({"prefix_cache_tail": "prompt", "spec_min_p": 0.25}),
            true,
        ),
        Duration::from_secs(30),
    );
    assert_eq!(
        (outcome.state, outcome.persisted),
        (State::Done, true),
        "{}",
        outcome.message
    );
    let config =
        leleka_deploy::config::RunConfig::read(&fixture.dirs.paths().run_config()).unwrap();
    assert_eq!(
        config.profile.memory.prefix_cache_tail.as_deref(),
        Some("prompt")
    );
    assert_eq!(config.profile.spec_min_p, Some(0.25));
    assert_eq!(
        fixture.status().unwrap()["engine_pid"].as_u64().unwrap(),
        engine,
        "no restart"
    );
    assert_eq!(service.starts().len(), 1);
    check_unpersisted_and_invalid_documents(&service);
    service.stop();
}

fn check_unpersisted_and_invalid_documents(service: &Service) {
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
    // an invalid document is refused and changes nothing
    let bad = ask(
        fixture,
        &request("bad", None, None, json!({"cpu_workers": 99}), true),
        Duration::from_secs(30),
    );
    assert_eq!(bad.state, State::Refused);
    assert!(bad.message.contains("cpu_workers"), "{}", bad.message);
}

#[test]
fn what_the_planner_refuses_changes_nothing_and_a_failing_new_engine_restores_the_old_one() {
    let service = start("reconf-refuse");
    let fixture = &service.fixture;
    let engine = service.first["engine_pid"].as_u64().unwrap();
    // refused before the engine is touched
    let bad = ask(
        fixture,
        &request("bad", Some(2), None, json!({"cpu_workers": 99}), false),
        Duration::from_secs(30),
    );
    assert_eq!(bad.state, State::Refused);
    assert!(
        bad.message.contains("nothing was changed"),
        "{}",
        bad.message
    );
    let unknown = ask(
        fixture,
        &request("unknown", Some(2), None, json!({"nonsense": 1}), false),
        Duration::from_secs(30),
    );
    assert_eq!(unknown.state, State::Refused);
    assert_eq!(
        fixture.status().unwrap()["engine_pid"].as_u64().unwrap(),
        engine,
        "the engine was not stopped"
    );
    assert!(pid_alive(engine));
    check_failed_new_engine_restores_the_old_one(&service, engine);
    service.stop();
}

fn check_failed_new_engine_restores_the_old_one(service: &Service, engine: u64) {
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

fn check_restored_engine(service: &Service, engine: u64) {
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

#[test]
fn the_cli_asks_the_supervisor_and_prints_the_answer() {
    let service = start("reconf-cli");
    let dirs = service.fixture.dirs.clone();
    let run = |args: &[&str]| {
        Process::new(LELEKA)
            .arg("reconfigure")
            .args(args)
            .arg("--state-dir")
            .arg(&dirs.state)
            .arg("--assets")
            .arg(&dirs.assets)
            .arg("--prefix")
            .arg(&dirs.prefix)
            .output()
            .unwrap()
    };
    let output = run(&["--gpu-budget-gib", "5", "--persist"]);
    let text = String::from_utf8_lossy(&output.stdout).into_owned()
        + &String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "{text}\n{}",
        service.fixture.logs()
    );
    assert!(
        text.contains("reconfigured") && text.contains("gpu_budget_gib"),
        "{text}"
    );
    let config = leleka_deploy::config::RunConfig::read(&dirs.paths().run_config()).unwrap();
    assert_eq!(config.profile.gpu_budget_bytes, 5 * GIB);
    // a refusal is a non-zero exit with the reason
    let refused = run(&["--gpu-budget-gib", "6", "--cpu-workers", "70"]);
    assert!(!refused.status.success());
    let text = String::from_utf8_lossy(&refused.stderr);
    assert!(
        text.contains("cpu_workers") || text.contains("1..=64") || text.contains("cpu-workers"),
        "{text}"
    );
    service.stop();
    // without a supervisor the restart path says what to do instead of hanging
    let stopped = run(&["--preset", "workstation"]);
    assert!(!stopped.status.success());
    assert!(
        String::from_utf8_lossy(&stopped.stderr).contains("no supervisor runs"),
        "{}",
        String::from_utf8_lossy(&stopped.stderr)
    );
}

#[test]
fn when_not_even_the_previous_engine_comes_back_the_service_fails_with_an_answer() {
    let mut service = start("reconf-lost");
    let fixture = &service.fixture;
    // from now on no engine starts at all: the new one fails, and so does the restored one
    fs::write(fixture.fake_dir().join("fail-engine"), "").unwrap();
    let outcome = ask(
        fixture,
        &request("lost", Some(4), None, json!({}), false),
        Duration::from_secs(120),
    );
    assert_eq!(
        outcome.state,
        State::Failed,
        "{}\n{}",
        outcome.message,
        fixture.logs()
    );
    assert!(
        outcome.message.contains("could not be restored"),
        "{}",
        outcome.message
    );
    let status = wait_exit(&mut service.supervisor, Duration::from_secs(60))
        .expect("the supervisor must give up");
    assert_eq!(status.code(), Some(1));
    assert_eq!(fixture.status().unwrap()["phase"], "failed");
}

mod service;
use service::{Service, ask, request, start};
