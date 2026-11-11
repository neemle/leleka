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

fn assert_done(fixture: &Fixture, outcome: &Outcome) {
    assert_eq!(
        outcome.state,
        State::Done,
        "{}\n{}",
        outcome.message,
        fixture.logs()
    );
}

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
    check_the_budget_change_was_not_persisted(&service, &before);
    check_the_same_budget_is_a_noop(&service);
    service.stop();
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
    assert_done(fixture, &outcome);
    assert!(outcome.persisted, "{}", outcome.message);
    let config =
        leleka_deploy::config::RunConfig::read(&fixture.dirs.paths().run_config()).unwrap();
    assert_eq!(config.profile.gpu_budget_bytes, 3 * GIB);
    assert_eq!(config.profile.context_tokens, 4096);
    assert_eq!(config.preset, Preset::Workstation);
    check_persisted_numbers_survive(&service, gateway, api, &config);
    service.stop();
}

fn check_the_settings_are_in_the_persisted_config(fixture: &Fixture) {
    let config =
        leleka_deploy::config::RunConfig::read(&fixture.dirs.paths().run_config()).unwrap();
    assert_eq!(
        config.profile.memory.prefix_cache_tail.as_deref(),
        Some("prompt")
    );
    assert_eq!(config.profile.spec_min_p, Some(0.25));
}

fn ask_to_record_settings(fixture: &Fixture) -> Outcome {
    ask(
        fixture,
        &request(
            "record",
            None,
            None,
            json!({"prefix_cache_tail": "prompt", "spec_min_p": 0.25}),
            true,
        ),
        Duration::from_secs(30),
    )
}

#[test]
fn settings_alone_are_recorded_and_persisted_without_a_restart() {
    let service = start("reconf-record");
    let fixture = &service.fixture;
    let engine = service.first["engine_pid"].as_u64().unwrap();
    let outcome = ask_to_record_settings(fixture);
    assert_eq!(
        (outcome.state, outcome.persisted),
        (State::Done, true),
        "{}",
        outcome.message
    );
    check_the_settings_are_in_the_persisted_config(fixture);
    assert_eq!(
        fixture.status().unwrap()["engine_pid"].as_u64().unwrap(),
        engine,
        "no restart"
    );
    assert_eq!(service.starts().len(), 1);
    check_an_unpersisted_document_is_not_stored(&service);
    check_an_invalid_document_is_refused(&service);
    service.stop();
}

#[test]
fn what_the_planner_refuses_changes_nothing_and_a_failing_new_engine_restores_the_old_one() {
    let service = start("reconf-refuse");
    let fixture = &service.fixture;
    let engine = service.first["engine_pid"].as_u64().unwrap();
    check_refused_requests_leave_the_engine_alone(fixture, engine);
    check_failed_new_engine_restores_the_old_one(&service, engine);
    service.stop();
}

fn check_refused_requests_leave_the_engine_alone(fixture: &Fixture, engine: u64) {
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
}

fn run_reconfigure(dirs: &leleka_deploy::layout::Dirs, args: &[&str]) -> std::process::Output {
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
}

#[test]
fn the_cli_asks_the_supervisor_and_prints_the_answer() {
    let service = start("reconf-cli");
    let dirs = service.fixture.dirs.clone();
    let output = run_reconfigure(&dirs, &["--gpu-budget-gib", "5", "--persist"]);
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
    check_a_refusal_is_a_nonzero_exit_with_the_reason(&dirs);
    service.stop();
    check_without_a_supervisor_the_restart_path_says_what_to_do(&dirs);
}

fn check_a_refusal_is_a_nonzero_exit_with_the_reason(dirs: &leleka_deploy::layout::Dirs) {
    // a refusal is a non-zero exit with the reason
    let refused = run_reconfigure(dirs, &["--gpu-budget-gib", "6", "--cpu-workers", "70"]);
    assert!(!refused.status.success());
    let text = String::from_utf8_lossy(&refused.stderr);
    assert!(
        text.contains("cpu_workers") || text.contains("1..=64") || text.contains("cpu-workers"),
        "{text}"
    );
}

fn check_without_a_supervisor_the_restart_path_says_what_to_do(dirs: &leleka_deploy::layout::Dirs) {
    // without a supervisor the restart path says what to do instead of hanging
    let stopped = run_reconfigure(dirs, &["--preset", "workstation"]);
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

mod checks;
mod service;
use checks::{
    check_failed_new_engine_restores_the_old_one, check_new_engine_arguments,
    check_the_budget_change_was_not_persisted, check_the_same_budget_is_a_noop,
    check_only_the_engine_was_replaced, check_persisted_numbers_survive,
    check_an_unpersisted_document_is_not_stored, check_an_invalid_document_is_refused,
};
use service::{Service, ask, request, start};
