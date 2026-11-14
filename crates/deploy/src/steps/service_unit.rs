//! The service user, the systemd unit, the start and the readiness wait.

use leleka_obs::time::{Clock as _, SystemClock};
use super::{
    ARCHIVE_BYTES, Changes, Command, Context, Duration, Instant, Mode, Path, Stdio, Step, StepState, UnitScopeTag,
    probe_ready, run_tool, say, unit_text,
};
#[cfg(unix)]
use super::lookup_user;

#[cfg(unix)]
pub async fn ensure_service_user(ctx: &Context) -> Result<(), String> {
    let name = &ctx.service_user;
    if name == "root" || lookup_user(name).is_some() {
        return Ok(());
    }
    say(&format!(
        "creating the system account {name} (no login shell, home {})",
        ctx.opts.dirs.state.display()
    ));
    let args: Vec<String> = [
        "--system",
        "--no-create-home",
        "--home-dir",
        &ctx.opts.dirs.state.display().to_string(),
        "--shell",
        "/usr/sbin/nologin",
        name,
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    run_tool(
        "useradd",
        Path::new("useradd"),
        &args,
        &ctx.paths.logs().join("install.log"),
    )
    .await
}

#[cfg(unix)]
pub fn chown_tree(root: &Path, uid: u32, gid: u32) -> Result<(), String> {
    use std::os::unix::fs::chown;
    if let Ok(meta) = std::fs::symlink_metadata(root) {
        if meta.file_type().is_symlink() {
            return Ok(());
        }
        chown(root, Some(uid), Some(gid)).map_err(|e| format!("chown {}: {e}", root.display()))?;
        if meta.is_dir() {
            for entry in std::fs::read_dir(root)
                .map_err(|e| e.to_string())?
                .flatten()
            {
                chown_tree(&entry.path(), uid, gid)?;
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
pub fn hand_over_to_service_user(ctx: &Context) -> Result<(), String> {
    if !matches!(ctx.mode, Mode::Systemd(UnitScopeTag::System)) || ctx.service_user == "root" {
        return Ok(());
    }
    let (uid, gid) = lookup_user(&ctx.service_user)
        .ok_or_else(|| format!("service user {} does not exist", ctx.service_user))?;
    chown_tree(&ctx.paths.dirs.state, uid, gid)?;
    chown_tree(&ctx.paths.dirs.assets, uid, gid)
}

// ---------------------------------------------------------------------------------------------------------------
// systemd

pub(super) async fn systemctl(
    scope: UnitScopeTag,
    args: &[&str],
    log: &Path,
) -> Result<(), String> {
    let mut all: Vec<String> = Vec::new();
    if scope == UnitScopeTag::User {
        all.push("--user".into());
    }
    all.extend(args.iter().map(|s| s.to_string()));
    run_tool("systemctl", Path::new("systemctl"), &all, log).await
}

pub(super) async fn systemctl_query(scope: UnitScopeTag, args: &[&str]) -> String {
    let mut command = Command::new("systemctl");
    if scope == UnitScopeTag::User {
        command.arg("--user");
    }
    match command
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .await
    {
        Ok(output) => String::from_utf8_lossy(&output.stdout).trim().to_owned(),
        Err(_) => String::new(),
    }
}

pub async fn install_unit(ctx: &Context, scope: UnitScopeTag) -> Result<bool, String> {
    let (path, text) = unit_text(ctx, scope)?;
    let changed = std::fs::read_to_string(&path).ok().as_deref() != Some(text.as_str());
    if changed {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        std::fs::write(&path, &text)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    }
    let log = ctx.paths.logs().join("install.log");
    if changed {
        systemctl(scope, &["daemon-reload"], &log).await?;
    }
    systemctl(scope, &["enable", ctx.paths.unit_name()], &log).await?;
    Ok(changed)
}

pub async fn start_unit(
    ctx: &Context,
    scope: UnitScopeTag,
    unit_changed: bool,
) -> Result<(), String> {
    let log = ctx.paths.logs().join("install.log");
    let active = systemctl_query(scope, &["is-active", ctx.paths.unit_name()]).await;
    if active == "active" && unit_changed {
        say("the unit changed while the service runs: restarting it");
        systemctl(scope, &["restart", ctx.paths.unit_name()], &log).await
    } else if active == "active" || active == "activating" {
        say("the service is already running; waiting for it to become ready");
        Ok(())
    } else {
        systemctl(scope, &["start", ctx.paths.unit_name()], &log).await
    }
}

/// Poll `/ready`, printing the supervisor's phase every 15 s. Fails fast when the unit or supervisor failed.
pub async fn wait_ready(ctx: &Context, scope: Option<UnitScopeTag>) -> Result<(), String> {
    let started = SystemClock.now();
    let limit = Duration::from_secs(ctx.opts.timeout_s);
    let mut last_phase = String::new();
    let mut last_print = SystemClock.now() - Duration::from_secs(60);
    loop {
        if probe_ready(ctx).await {
            return Ok(());
        }
        let (status, phase) = supervisor_phase(ctx);
        check_not_failed(ctx, status.as_ref(), &phase)?;
        if let Some(scope) = scope {
            check_unit_not_failed(ctx, scope).await?;
        }
        if phase != last_phase || last_print.elapsed() >= Duration::from_secs(30) {
            say_waiting(&phase, started);
            last_phase = phase;
            last_print = SystemClock.now();
        }
        if started.elapsed() > limit {
            return Err(format!(
                "not ready after {} s (phase {last_phase}); the service keeps running; logs in {}",
                limit.as_secs(),
                ctx.paths.logs().display()
            ));
        }
        tokio::time::sleep(Duration::from_secs(3)).await;
    }
}

/// The status document of the supervisor and its phase (`not started` without one).
fn supervisor_phase(ctx: &Context) -> (Option<serde_json::Value>, String) {
    let status: Option<serde_json::Value> = std::fs::read_to_string(ctx.paths.status_file())
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok());
    let phase = status
        .as_ref()
        .and_then(|s| s.get("phase"))
        .and_then(|v| v.as_str())
        .unwrap_or("not started")
        .to_owned();
    (status, phase)
}

/// The supervisor says it failed: end the wait with its message and the log tail.
fn check_not_failed(
    ctx: &Context,
    status: Option<&serde_json::Value>,
    phase: &str,
) -> Result<(), String> {
    if phase != "failed" {
        return Ok(());
    }
    let message = status
        .and_then(|s| s.get("message"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    Err(format!("the service failed: {message}\n{}", log_tail(ctx)))
}

async fn check_unit_not_failed(ctx: &Context, scope: UnitScopeTag) -> Result<(), String> {
    let active = systemctl_query(scope, &["is-active", ctx.paths.unit_name()]).await;
    if active == "failed" {
        return Err(format!(
            "{} failed\n{}",
            ctx.paths.unit_name(),
            log_tail(ctx)
        ));
    }
    Ok(())
}

fn say_waiting(phase: &str, started: Instant) {
    say(&format!(
        "waiting for ready: {phase} ({:.0}s)",
        started.elapsed().as_secs_f32()
    ));
}

pub(super) fn log_tail(ctx: &Context) -> String {
    let mut out = String::new();
    for name in ["leleka.log", "engine.log"] {
        if let Ok(text) = std::fs::read_to_string(ctx.paths.logs().join(name)) {
            let lines: Vec<&str> = text.lines().collect();
            let tail = &lines[lines.len().saturating_sub(12)..];
            out.push_str(&format!(
                "--- last lines of {} ---\n{}\n",
                ctx.paths.logs().join(name).display(),
                tail.join("\n")
            ));
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// the whole plan

/// Will the `kar` step run `ensure-sharded-streamed`? That tool fetches and verifies the shards itself.
pub(super) fn kar_runs_tool(ctx: &Context, steps: &[Step]) -> bool {
    let kar_todo = steps
        .iter()
        .any(|s| s.id == "kar" && matches!(s.state, StepState::Todo(_)));
    let present = std::fs::metadata(ctx.paths.kar()).is_ok_and(|m| m.len() == ARCHIVE_BYTES)
        && ctx.paths.kar_provenance().is_file();
    kar_todo && !(ctx.opts.trust_archive && present)
}

impl Changes {
    pub fn needs_restart(&self) -> bool {
        self.binaries > 0 || self.configs > 0
    }
}
