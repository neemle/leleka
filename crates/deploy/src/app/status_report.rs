//! `leleka status`: the installed scope, the supervisor document and its human rendering.

use super::{PathBuf, UnitScopeTag, UpOptions, Value, json, render_machine, steps, supervisor};

/// Which systemd unit of this deployment exists (system first), judged by the unit file.
pub(super) fn installed_scope(paths: &crate::layout::Paths) -> Option<UnitScopeTag> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    [UnitScopeTag::System, UnitScopeTag::User]
        .into_iter()
        .find(|scope| {
            crate::units::unit_path(scope.scope(), home.as_deref(), paths.unit_name())
                .is_ok_and(|path| path.is_file())
        })
}

/// Cheap by design (the container health check runs it every 30 s): no GPU probe, no hashing.
pub(super) async fn status(opts: UpOptions) -> i32 {
    let paths = opts.dirs.paths();
    let api = crate::config::RunConfig::read(&paths.run_config())
        .map(|config| config.ports.api)
        .unwrap_or_else(|_| opts.ports.api.clone());
    let status: Option<Value> = std::fs::read_to_string(paths.status_file())
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok());
    let ready = steps::probe_ready_at(&paths, &api).await;
    let expert_tier = crate::config::RunConfig::read(&paths.run_config())
        .ok()
        .map(|config| crate::expert_profile::tier_report(&config, &config.dirs().assets));
    let gateway = if ready {
        steps::fetch_status(&paths, &api).await
    } else {
        None
    };
    let unit = unit_state(&paths).await;
    let requests = crate::logview::recent_requests_line(&paths.logs(), leleka_obs::now_ms());
    let report = StatusReport {
        ready,
        unit: unit.map(|state| (paths.unit_name().to_owned(), state)),
        supervisor: status,
        gateway: gateway.as_ref(),
        expert_tier: expert_tier.as_ref(),
        run_dir: &paths.run_dir().display().to_string(),
        requests: requests.as_deref(),
    };
    print_status(opts.json, report)
}

/// `systemctl is-active` of the installed unit, when there is one.
async fn unit_state(paths: &crate::layout::Paths) -> Option<String> {
    let scope = installed_scope(paths)?;
    let mut command = tokio::process::Command::new("systemctl");
    if scope == UnitScopeTag::User {
        command.arg("--user");
    }
    command.args(["is-active", paths.unit_name()]);
    command
        .output()
        .await
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
}

/// The pieces of a `leleka status` gathered on this host or through the WSL bridge.
pub struct StatusReport<'a> {
    pub ready: bool,
    /// The installed systemd unit and its state.
    pub unit: Option<(String, String)>,
    pub supervisor: Option<Value>,
    pub gateway: Option<&'a Value>,
    pub expert_tier: Option<&'a crate::expert_profile::TierReport>,
    pub run_dir: &'a str,
    pub requests: Option<&'a str>,
}

/// The `leleka status` output from the pieces gathered on this host or through the WSL bridge. Exit code 1 when not
/// ready.
pub fn print_status(json: bool, report: StatusReport<'_>) -> i32 {
    let StatusReport {
        ready,
        unit,
        supervisor,
        gateway,
        expert_tier,
        run_dir,
        requests,
    } = report;
    let machine = machine_of(gateway);
    if json {
        let document = json!({"ready": ready, "unit": unit.as_ref().map(|(_, state)| state),
            "supervisor": supervisor, "machine": machine, "prefix_cache": gateway.map(|g| g["prefix_cache"].clone()),
            "expert_tier": expert_tier, "requests": requests});
        println!(
            "{}",
            serde_json::to_string_pretty(&document).expect("serializable")
        );
    } else {
        println!("ready: {ready}");
        if let Some((name, state)) = unit {
            println!("systemd unit {name}: {state}");
        }
        print_status_text(supervisor, expert_tier, run_dir, requests);
        print_machine(machine.as_ref(), ready);
    }
    i32::from(!ready)
}

/// The engine telemetry block of the gateway status, when it has one.
fn machine_of(gateway: Option<&Value>) -> Option<Value> {
    gateway
        .map(|g| g["machine"].clone())
        .filter(Value::is_object)
}

/// The telemetry of the engine, or why there is none.
fn print_machine(machine: Option<&Value>, ready: bool) {
    if let Some(machine) = machine {
        print!("{}", render_machine(machine));
    } else if ready {
        println!("engine load: the engine reports no telemetry yet");
    }
}

/// The supervisor document, the expert tier and the request line of the text form.
fn print_status_text(
    supervisor: Option<Value>,
    expert_tier: Option<&crate::expert_profile::TierReport>,
    run_dir: &str,
    requests: Option<&str>,
) {
    match supervisor {
        Some(s) => print!("{}", render_supervisor(&s, unix_now())),
        None => println!("supervisor: no status file in {run_dir} (never started?)"),
    }
    if let Some(tier) = expert_tier {
        println!("{}", tier.line());
    }
    if let Some(line) = requests {
        println!("{line}");
    }
}

pub(super) fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// `3 min`, `2 h 05 min`, `4 days 3 h`: how long ago, for people.
pub fn age_text(seconds: u64) -> String {
    duration_text(seconds)
}

pub(super) fn duration_text(seconds: u64) -> String {
    match seconds {
        s if s < 120 => format!("{s} s"),
        s if s < 7200 => format!("{} min", s / 60),
        s if s < 172_800 => format!("{} h {:02} min", s / 3600, s % 3600 / 60),
        s => format!("{} days {} h", s / 86_400, s % 86_400 / 3600),
    }
}

/// The supervisor part of `leleka status`: what it does, for how long, what it restarted and why, whether it is alive.
pub fn render_supervisor(s: &Value, now: u64) -> String {
    let updated = s["updated_unix"].as_u64().unwrap_or(0);
    let age = now.saturating_sub(updated);
    let mut out = format!(
        "supervisor: phase {} (pid {}), updated {} ({} ago)\n  {}\n",
        s["phase"].as_str().unwrap_or("?"),
        s["supervisor_pid"],
        supervisor::format_utc(updated),
        duration_text(age),
        s["message"].as_str().unwrap_or("")
    );
    // The supervisor rewrites its status at least every 30 s while it lives.
    let live = !matches!(s["phase"].as_str(), Some("stopped" | "failed"));
    if live && age > 120 {
        out.push_str(&format!(
            "  WARNING: the status is {} old although the phase is {}: the supervisor is not running (crashed or \
            killed)\n",
            duration_text(age),
            s["phase"].as_str().unwrap_or("?")
        ));
    }
    out.push_str(&uptime_lines(s, now));
    if let Some(health) = s["health"].as_str() {
        out.push_str(&format!(
            "  health: {health}; logs {} MiB\n",
            s["log_bytes"].as_u64().unwrap_or(0) >> 20
        ));
    }
    out
}

/// How long the service has been up and what it restarted, or just the restart count of an older status file.
fn uptime_lines(s: &Value, now: u64) -> String {
    let Some(started) = s["started_unix"].as_u64() else {
        return format!("  engine restarts {}\n", s["engine_restarts"]);
    };
    let mut out = format!("  up {}", duration_text(now.saturating_sub(started)));
    out.push_str(&format!(
        ", engine restarts {} in total ({} in a row)",
        s["restarts_total"].as_u64().unwrap_or(0),
        s["engine_restarts"].as_u64().unwrap_or(0)
    ));
    if let (Some(at), Some(why)) = (
        s["last_restart_unix"].as_u64(),
        s["last_restart_reason"].as_str(),
    ) {
        out.push_str(&format!(
            "\n  last restart {} ago: {why}",
            duration_text(now.saturating_sub(at))
        ));
    }
    out.push('\n');
    out
}
