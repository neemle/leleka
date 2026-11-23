//! Stop requests (SIGTERM/SIGINT, Ctrl-C, a stop file) and the interrupt sent to a child.

use super::{Child, PathBuf, watch};
#[cfg(windows)]
use super::{Duration, STOP_REQUEST_FILE};

pub(super) fn spawn_signal_task(stop: watch::Sender<bool>, run_dir: PathBuf) {
    #[cfg(windows)]
    stop_on_console_events(stop, run_dir);
    #[cfg(unix)]
    {
        let _ = run_dir;
        stop_on_unix_signals(stop);
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = run_dir;
        drop(stop);
    }
}

/// Windows: Ctrl-C / Ctrl-Break / console close in this terminal, or `leleka down` from another one (a stop file).
#[cfg(windows)]
fn stop_on_console_events(stop: watch::Sender<bool>, run_dir: PathBuf) {
    let request = run_dir.join(STOP_REQUEST_FILE);
    let _ = std::fs::remove_file(&request);
    tokio::spawn(async move {
        let mut ctrl_break = tokio::signal::windows::ctrl_break().ok();
        let mut ctrl_close = tokio::signal::windows::ctrl_close().ok();
        loop {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => break,
                _ = recv_or_never(ctrl_break.as_mut().map(|s| s.recv())) => break,
                _ = recv_or_never(ctrl_close.as_mut().map(|s| s.recv())) => break,
                _ = tokio::time::sleep(Duration::from_millis(500)) => {
                    if request.exists() {
                        let _ = std::fs::remove_file(&request);
                        break;
                    }
                }
            }
        }
        let _ = stop.send(true);
    });
}

/// Wait for the event when the signal could be registered; never ends when it could not.
#[cfg(windows)]
async fn recv_or_never(event: Option<impl std::future::Future<Output = Option<()>>>) {
    match event {
        Some(event) => {
            event.await;
        }
        None => std::future::pending::<()>().await,
    }
}

#[cfg(unix)]
fn stop_on_unix_signals(stop: watch::Sender<bool>) {
    tokio::spawn(async move {
        use tokio::signal::unix::{SignalKind, signal};
        let (Ok(mut term), Ok(mut int)) = (
            signal(SignalKind::terminate()),
            signal(SignalKind::interrupt()),
        ) else {
            return;
        };
        tokio::select! {
            _ = term.recv() => {}
            _ = int.recv() => {}
        }
        let _ = stop.send(true);
    });
}

#[cfg(target_os = "linux")]
pub(super) fn interrupt(child: &Child) {
    if let Some(pid) = child
        .id()
        .and_then(|pid| i32::try_from(pid).ok())
        .and_then(rustix::process::Pid::from_raw)
    {
        let _ = rustix::process::kill_process(pid, rustix::process::Signal::INT);
    }
}

#[cfg(windows)]
pub(super) fn interrupt(child: &Child) {
    // The child leads its own process group (`own_group`), so its pid is the group id Ctrl-Break is aimed at.
    if let Some(pid) = child.id() {
        let _ = crate::winsys::send_ctrl_break(pid);
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
pub(super) fn interrupt(_child: &Child) {}
