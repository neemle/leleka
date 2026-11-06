//! Checks of the Windows supervisor test, one function per stage (moved out of `e2e_windows.rs`, file size limit).

use super::*;

pub(super) fn check_status_text_output(fixture: &Fixture) {
    // `leleka status` reads the files and the API of this state directory.
    let (code, out, err) = fixture.cli(&["status"]);
    assert_eq!(code, 0, "{out}{err}");
    assert!(
        out.contains("ready: true") && out.contains("supervisor: phase ready"),
        "{out}"
    );
    assert!(
        out.contains("engine load (idle)") && out.contains("context  0 of 8192 tokens"),
        "{out}"
    );
}

pub(super) fn check_status_json_output(fixture: &Fixture) {
    let (code, out, _) = fixture.cli(&["status", "--json"]);
    assert_eq!(code, 0);
    let document: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(document["ready"], true);
}

pub(super) fn check_reconfigure_keeps_gateway_and_api_and_replaces_the_engine(
    fixture: &Fixture,
    status: &serde_json::Value,
    engine: u32,
) {
    check_reconfigure_over_http(fixture);
    // A change that needs a new engine process goes through the supervisor and keeps the other two programs.
    let (gateway, api) = (status["gateway_pid"].clone(), status["api_pid"].clone());
    let (code, out, err) = fixture.cli(&["reconfigure", "--gpu-budget-gib", "12"]);
    assert_eq!(code, 0, "{out}{err}@@NL@@{}", fixture.logs());
    let again = ready(fixture);
    assert_eq!(
        again["engine_restarts"], 0,
        "a planned restart is not a crash"
    );
    assert_eq!(
        (again["gateway_pid"].clone(), again["api_pid"].clone()),
        (gateway, api),
        "gateway and API survive"
    );
    assert_ne!(
        fixture.engine_pid(),
        Some(engine),
        "the engine is a new process"
    );
}

pub(super) fn check_reconfigure_over_http(fixture: &Fixture) {
    // `leleka reconfigure` over HTTP.
    let (code, out, err) = fixture.cli(&[
        "reconfigure",
        "--context-tokens",
        "4096",
        "--cpu-workers",
        "3",
    ]);
    assert_eq!(code, 0, "{out}{err}");
    assert!(
        out.contains("reconfigured") && out.contains("4096"),
        "{out}
{}",
        fixture.logs()
    );
}

pub(super) fn check_ctrl_break_stops_everything(fixture: &Fixture, supervisor: &mut Child) {
    // Ctrl-Break aimed at the supervisor's process group: the API drains, then the gateway and the engine stop.
    let engine = fixture.engine_pid().unwrap();
    if !leleka_deploy::winsys::send_ctrl_break(supervisor.id()) {
        eprintln!(
            "no console to send Ctrl-Break through; the stop-file test covers the shutdown path"
        );
        let _ = fixture.cli(&["down"]);
    }
    let exit = wait_exit(supervisor, Duration::from_secs(60));
    if exit.is_none() {
        kill_tree(supervisor);
        panic!("the supervisor did not stop\n{}", fixture.logs());
    }
    assert!(exit.unwrap().success(), "{:?}\n{}", exit, fixture.logs());
    let last = fixture.status().unwrap();
    assert_eq!(last["phase"], "stopped", "{last}");
    std::thread::sleep(Duration::from_millis(500));
    assert!(!alive(engine), "the engine must be gone");
    assert_eq!(
        fixture.http_status("/ready"),
        0,
        "nothing listens on the API port any more"
    );
}

pub(super) fn check_nothing_runs_after_down(fixture: &Fixture) {
    // Nothing runs now: `down` says so, `status` reports not ready.
    let (code, _, err) = fixture.cli(&["down"]);
    assert_eq!(code, 0);
    assert!(err.contains("no running supervisor"), "{err}");
    let (code, out, _) = fixture.cli(&["status"]);
    assert_eq!(code, 1, "{out}");
}
