//! The Windows front's `status`, `reconfigure` and `down`.

use leleka_obs::time::{Clock as _, SystemClock};
use super::{
    Bridge, Duration, PathBuf, Session, StatusReport, Value, fetch_status_with_key, forward, linux_to_unc, note,
    open_session, print_status, probe_ready_with_key, send_reconfigure, split_reconfigure,
};

pub(super) async fn status(args: &[String]) -> i32 {
    let session = match open_session(args, false) {
        Ok(session) => session,
        Err(message) => return print_not_running(args, message),
    };
    let json = session.forwarded.args.iter().any(|a| a == "--json");
    let state_dir = session.state_dir();
    let api = session.api(&state_dir);
    let supervisor = supervisor_status(&session.bridge, &state_dir);
    let key = session.bridge.read_file(&format!("{state_dir}/api-key"));
    let (ready, gateway) = probe_gateway(key.as_deref(), &api).await;
    if !json && key.is_none() {
        note(&format!(
            "no API key in {state_dir}/api-key of {} (has `leleka up` run? other state? pass --state-dir)",
            session.bridge.distro
        ));
    }
    let expert_tier = expert_tier_of(&session, &state_dir);
    let run_dir = linux_to_unc(&session.bridge.distro, &format!("{state_dir}/run"));
    let report = StatusReport {
        ready,
        unit: None,
        supervisor,
        gateway: gateway.as_ref(),
        expert_tier: expert_tier.as_ref(),
        run_dir: &run_dir,
        requests: None,
    };
    print_status(json, report)
}

/// Is the API ready, and what does the gateway say (only asked when it is)?
async fn probe_gateway(key: Option<&str>, api: &str) -> (bool, Option<Value>) {
    let ready = match key {
        Some(key) => probe_ready_with_key(key, api).await,
        None => false,
    };
    let gateway = match (key, ready) {
        (Some(key), true) => fetch_status_with_key(key, api).await,
        _ => None,
    };
    (ready, gateway)
}

/// Not an error of the tool: nothing is running. Same shape as a native "not ready".
fn print_not_running(args: &[String], message: String) -> i32 {
    let json = args.iter().any(|a| a == "--json");
    if json {
        println!(
            "{{\"ready\": false, \"reason\": {}}}",
            Value::String(message)
        );
    } else {
        println!("ready: false\n{message}");
    }
    1
}

/// `run/status.json` of the supervisor inside the distribution.
fn supervisor_status(bridge: &Bridge, state_dir: &str) -> Option<Value> {
    bridge
        .read_file(&format!("{state_dir}/run/status.json"))
        .and_then(|text| serde_json::from_str(&text).ok())
}

/// The table lives in the distribution: the digest is taken there (`sha256sum`), the report is the same as on a Linux
/// host.
fn expert_tier_of(session: &Session, state_dir: &str) -> Option<crate::expert_profile::TierReport> {
    session
        .bridge
        .read_file(&format!("{state_dir}/leleka.json"))
        .and_then(|text| serde_json::from_str::<crate::config::RunConfig>(&text).ok())
        .map(|config| {
            let expected = crate::expert_profile::expected_digest(&config.profile).to_owned();
            let path = config
                .profile
                .expert_profile
                .as_ref()
                .map(|relative| format!("{}/{relative}", config.assets.trim_end_matches('/')))
                .unwrap_or_default();
            crate::expert_profile::tier_report_with(&config, &path, || {
                let observed = session
                    .bridge
                    .capture("sha256sum", &[path.as_str()])
                    .ok()
                    .and_then(|out| out.split_whitespace().next().map(str::to_owned));
                crate::expert_profile::FileState::from_digest(observed.as_deref(), &expected)
            })
        })
}

pub(super) async fn reconfigure(args: &[String]) -> i32 {
    let (rest, extra) = match split_reconfigure(args) {
        Ok(pair) => pair,
        Err(message) => {
            note(&message);
            return 2;
        }
    };
    // A restart of the engine process or a persisted change needs the supervisor and the files inside the distribution:
    // run the Linux command there.
    if extra.needs_restart() || extra.persist {
        return forward("reconfigure", args).await;
    }
    let document = serde_json::Value::Object(extra.settings.clone()).to_string();
    let session = match open_session(&rest, false) {
        Ok(session) => session,
        Err(message) => {
            note(&message);
            return 1;
        }
    };
    let (key, address) = match reachable_api(&session) {
        Ok(found) => found,
        Err(code) => return code,
    };
    let json = session.forwarded.args.iter().any(|a| a == "--json");
    send_reconfigure(address, key.trim_end(), &document, json, None).await
}

/// The API key of the service in the distribution and the loopback address of its API.
fn reachable_api(session: &Session) -> Result<(String, std::net::SocketAddr), i32> {
    let state_dir = session.state_dir();
    let api = session.api(&state_dir);
    let Some(key) = session.bridge.read_file(&format!("{state_dir}/api-key")) else {
        note(&format!(
            "no API key in {state_dir}/api-key of {} (is the service prepared?)",
            session.bridge.distro
        ));
        return Err(1);
    };
    let Some(address) = crate::config::probe_address(&api) else {
        note(&format!("cannot reach the API address {api}"));
        return Err(1);
    };
    Ok((key, address))
}

pub(super) async fn down(args: &[String]) -> i32 {
    let session = match open_session(args, false) {
        Ok(session) => session,
        Err(message) => {
            note(&format!("nothing to stop: {message}"));
            return 0;
        }
    };
    let state_dir = session.state_dir();
    let bridge = &session.bridge;
    if let Some(code) = stop_user_unit(bridge) {
        return code;
    }
    let Some(pid) = running_supervisor(bridge, &state_dir) else {
        note("no running supervisor was found in this state directory");
        return 0;
    };
    let pid_text = pid.to_string();
    if bridge.capture("kill", &["-0", &pid_text]).is_err() {
        note(&format!(
            "the supervisor (pid {pid}) is not running any more"
        ));
        return 0;
    }
    interrupt_and_wait(bridge, pid, &pid_text).await
}

/// SIGINT to the supervisor, then wait for it to drain.
async fn interrupt_and_wait(bridge: &Bridge, pid: u64, pid_text: &str) -> i32 {
    note(&format!(
        "stopping the supervisor (pid {pid}) with SIGINT: the API drains first, then the gateway and the engine"
    ));
    if let Err(message) = bridge.capture("kill", &["-INT", pid_text]) {
        note(&message);
        return 1;
    }
    wait_until_gone(bridge, pid_text).await
}

/// A systemd user unit inside the distribution? Stop it: the exit code of `down`, or `None` when there is no active
/// unit.
fn stop_user_unit(bridge: &Bridge) -> Option<i32> {
    let unit = bridge
        .capture("systemctl", &["--user", "is-active", "leleka.service"])
        .unwrap_or_default();
    if unit.trim() != "active" && unit.trim() != "activating" {
        return None;
    }
    Some(
        match bridge.capture("systemctl", &["--user", "stop", "leleka.service"]) {
            Ok(_) => {
                note("stopped leleka.service (user unit in WSL)");
                0
            }
            Err(message) => {
                note(&message);
                1
            }
        },
    )
}

/// The pid of the supervisor that is neither stopped nor failed, from its status file.
fn running_supervisor(bridge: &Bridge, state_dir: &str) -> Option<u64> {
    let supervisor = supervisor_status(bridge, state_dir);
    let pid = supervisor
        .as_ref()
        .and_then(|s| s["supervisor_pid"].as_u64());
    let phase = supervisor
        .as_ref()
        .and_then(|s| s["phase"].as_str())
        .unwrap_or("")
        .to_owned();
    pid.filter(|_| !matches!(phase.as_str(), "stopped" | "failed"))
}

/// Wait up to two minutes for the supervisor to exit after the SIGINT.
async fn wait_until_gone(bridge: &Bridge, pid_text: &str) -> i32 {
    let started = SystemClock.now();
    while started.elapsed() < Duration::from_secs(120) {
        tokio::time::sleep(Duration::from_secs(2)).await;
        if bridge.capture("kill", &["-0", pid_text]).is_err() {
            note("stopped");
            return 0;
        }
    }
    note(
        "the supervisor is still draining after 120 s; check `leleka status` (it escalates to SIGKILL itself after its \
        grace period)",
    );
    1
}

/// The repository checkout that holds `scripts\windows`, found by walking up from the executable
/// (`target\release\leleka.exe`, `dist\bin\leleka.exe`) or from the current directory.
pub(super) fn find_repo() -> Option<PathBuf> {
    let starts = [std::env::current_exe().ok(), std::env::current_dir().ok()];
    for start in starts.into_iter().flatten() {
        for dir in start.ancestors() {
            if dir
                .join("scripts")
                .join("windows")
                .join("fetch-cublas.ps1")
                .is_file()
            {
                return Some(dir.to_path_buf());
            }
        }
    }
    None
}
