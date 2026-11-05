//! Moved out of the parent module by STRA-338: fn status, fn reconfigure, fn down, fn find_repo.

#[allow(unused_imports)]
use super::*;

pub(super) async fn status(args: &[String]) -> i32 {
    let session = match open_session(args, false) {
        Ok(session) => session,
        Err(message) => {
            // Not an error of the tool: nothing is running. Same shape as a native "not ready".
            let json = args.iter().any(|a| a == "--json");
            if json {
                println!(
                    "{{\"ready\": false, \"reason\": {}}}",
                    Value::String(message)
                );
            } else {
                println!("ready: false\n{message}");
            }
            return 1;
        }
    };
    let json = session.forwarded.args.iter().any(|a| a == "--json");
    let state_dir = session.state_dir();
    let api = session.api(&state_dir);
    let supervisor: Option<Value> = session
        .bridge
        .read_file(&format!("{state_dir}/run/status.json"))
        .and_then(|text| serde_json::from_str(&text).ok());
    let key = session.bridge.read_file(&format!("{state_dir}/api-key"));
    let ready = match &key {
        Some(key) => probe_ready_with_key(key, &api).await,
        None => false,
    };
    let gateway = match (&key, ready) {
        (Some(key), true) => fetch_status_with_key(key, &api).await,
        _ => None,
    };
    if !json && key.is_none() {
        note(&format!(
            "no API key in {state_dir}/api-key of {} (has `leleka up` run? other state? pass --state-dir)",
            session.bridge.distro
        ));
    }
    // The table lives in the distribution: the digest is taken there (`sha256sum`), the report is the same as on a Linux host.
    let expert_tier = session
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
        });
    print_status(
        json,
        ready,
        None,
        supervisor,
        gateway.as_ref(),
        expert_tier.as_ref(),
        &linux_to_unc(&session.bridge.distro, &format!("{state_dir}/run")),
        None,
    )
}

pub(super) async fn reconfigure(args: &[String]) -> i32 {
    let (rest, extra) = match split_reconfigure(args) {
        Ok(pair) => pair,
        Err(message) => {
            note(&message);
            return 2;
        }
    };
    // A restart of the engine process or a persisted change needs the supervisor and the files inside the distribution: run the Linux command there.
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
    let state_dir = session.state_dir();
    let api = session.api(&state_dir);
    let Some(key) = session.bridge.read_file(&format!("{state_dir}/api-key")) else {
        note(&format!(
            "no API key in {state_dir}/api-key of {} (is the service prepared?)",
            session.bridge.distro
        ));
        return 1;
    };
    let Some(address) = crate::config::probe_address(&api) else {
        note(&format!("cannot reach the API address {api}"));
        return 1;
    };
    let json = session.forwarded.args.iter().any(|a| a == "--json");
    send_reconfigure(address, key.trim_end(), &document, json, None).await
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
    // A systemd user unit inside the distribution?
    let unit = bridge
        .capture("systemctl", &["--user", "is-active", "leleka.service"])
        .unwrap_or_default();
    if unit.trim() == "active" || unit.trim() == "activating" {
        return match bridge.capture("systemctl", &["--user", "stop", "leleka.service"]) {
            Ok(_) => {
                note("stopped leleka.service (user unit in WSL)");
                0
            }
            Err(message) => {
                note(&message);
                1
            }
        };
    }
    let supervisor: Option<Value> = bridge
        .read_file(&format!("{state_dir}/run/status.json"))
        .and_then(|text| serde_json::from_str(&text).ok());
    let pid = supervisor
        .as_ref()
        .and_then(|s| s["supervisor_pid"].as_u64());
    let phase = supervisor
        .as_ref()
        .and_then(|s| s["phase"].as_str())
        .unwrap_or("")
        .to_owned();
    let Some(pid) = pid.filter(|_| !matches!(phase.as_str(), "stopped" | "failed")) else {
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
    note(&format!(
        "stopping the supervisor (pid {pid}) with SIGINT: the API drains first, then the gateway and the engine"
    ));
    if let Err(message) = bridge.capture("kill", &["-INT", &pid_text]) {
        note(&message);
        return 1;
    }
    let started = std::time::Instant::now();
    while started.elapsed() < Duration::from_secs(120) {
        tokio::time::sleep(Duration::from_secs(2)).await;
        if bridge.capture("kill", &["-0", &pid_text]).is_err() {
            note("stopped");
            return 0;
        }
    }
    note(
        "the supervisor is still draining after 120 s; check `leleka status` (it escalates to SIGKILL itself after its grace period)",
    );
    1
}

/// The repository checkout that holds `scripts\windows`, found by walking up from the executable (`target\release\leleka.exe`,
/// `dist\bin\leleka.exe`) or from the current directory.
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
