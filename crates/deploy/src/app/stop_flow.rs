//! `leleka down`: stop the service (or the foreground supervisor) and wait for the drain.

#[cfg(windows)]
use leleka_obs::time::{Clock as _, SystemClock};
use super::{UnitScopeTag, UpOptions, installed_scope};
#[cfg(windows)]
use super::supervisor;

pub(super) async fn down(opts: UpOptions) -> i32 {
    let paths = opts.dirs.paths();
    match installed_scope(&paths) {
        Some(scope) => stop_unit(scope, &paths).await,
        None => {
            #[cfg(windows)]
            {
                return stop_foreground(&paths).await;
            }
            #[cfg(not(windows))]
            {
                eprintln!(
                    "leleka: no systemd unit is installed for this deployment; a foreground service stops with Ctrl-C \
                    (SIGINT/SIGTERM drain the API, then stop the gateway and the engine)"
                );
                0
            }
        }
    }
}

/// `systemctl stop` of the installed unit.
async fn stop_unit(scope: UnitScopeTag, paths: &crate::layout::Paths) -> i32 {
    let mut command = tokio::process::Command::new("systemctl");
    if scope == UnitScopeTag::User {
        command.arg("--user");
    }
    match command.args(["stop", paths.unit_name()]).status().await {
        Ok(status) if status.success() => {
            eprintln!("leleka: stopped {}", paths.unit_name());
            0
        }
        Ok(status) => {
            eprintln!("leleka: systemctl stop failed ({status})");
            1
        }
        Err(error) => {
            eprintln!("leleka: cannot run systemctl: {error}");
            1
        }
    }
}

/// Windows: a supervisor in another console cannot be sent Ctrl-C, so it watches for a stop file in its run directory.
#[cfg(windows)]
pub async fn stop_foreground(paths: &crate::layout::Paths) -> i32 {
    if !crate::plan::service_running(paths) {
        eprintln!(
            "leleka: no running supervisor for {} (Ctrl-C stops one that runs in a terminal)",
            paths.dirs.state.display()
        );
        return 0;
    }
    let request = paths.run_dir().join(supervisor::STOP_REQUEST_FILE);
    if let Err(error) = std::fs::write(
        &request, b"stop
",
    ) {
        eprintln!("leleka: cannot write {}: {error}", request.display());
        return 1;
    }
    eprintln!("leleka: stop requested: the API drains first, then the gateway and the engine");
    let started = SystemClock.now();
    while started.elapsed() < std::time::Duration::from_secs(120) {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        if !crate::plan::service_running(paths) {
            eprintln!("leleka: stopped");
            return 0;
        }
    }
    eprintln!("leleka: the supervisor is still draining after 120 s; check `leleka status`");
    1
}
