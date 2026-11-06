//! The actions of `leleka service ...` on the WSL route: the user unit inside the distribution and the logon task.

use super::{current_user, note, print_task_state, register, schtasks};
use crate::{
    service::{WSL_TASK, WSL_UNIT, wsl_task},
    wsl::Bridge,
};
use std::time::Duration;

/// Does the distribution have the user unit that `leleka up` installs?
fn unit_exists(bridge: &Bridge) -> bool {
    bridge
        .capture(
            "sh",
            &[
                "-c",
                "test -f \"$HOME/.config/systemd/user/leleka.service\" && echo yes",
            ],
        )
        .unwrap_or_default()
        .trim()
        == "yes"
}

fn note_missing_unit(distro: &str) {
    note(&format!(
        concat!(
            "the user unit leleka.service does not exist in {} yet: run `leleka ",
            "up` once (with systemd enabled in the distribution) so that it ",
            "installs the unit"
        ),
        distro
    ));
}

/// Where the task definition is written before `schtasks` reads it.
fn task_xml_dir() -> std::path::PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(|d| std::path::PathBuf::from(d).join("leleka"))
        .unwrap_or_else(|| std::path::PathBuf::from("."))
}

pub(super) fn install(bridge: &Bridge) -> i32 {
    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "leleka.exe".into());
    let xml_dir = task_xml_dir();
    if !unit_exists(bridge) {
        note_missing_unit(&bridge.distro);
        return 1;
    }
    if let Err(message) = bridge.capture("systemctl", &["--user", "enable", WSL_UNIT]) {
        note(&message);
        return 1;
    }
    let spec = wsl_task(&exe, &bridge.distro, &current_user());
    match register(&spec, &xml_dir) {
        Ok(()) => {
            say_installed(&bridge.distro, &spec.user);
            0
        }
        Err(message) => {
            note(&format!(
                "the unit is enabled, but the task could not be registered: {message}"
            ));
            1
        }
    }
}

fn say_installed(distro: &str, user: &str) {
    println!(
        concat!(
            "enabled {} in {} and installed the scheduled task {}: at logon of {} it starts the unit ",
            "and keeps the WSL2 VM alive (no window)"
        ),
        WSL_UNIT, distro, WSL_TASK, user
    );
    println!("start now: `leleka service start`; remove: `leleka service uninstall`");
}

pub(super) fn uninstall(bridge: &Bridge) -> i32 {
    let _ = bridge.capture("systemctl", &["--user", "disable", "--now", WSL_UNIT]);
    match schtasks(&["/Delete", "/TN", WSL_TASK, "/F"]) {
        Ok(_) => println!(
            "disabled {WSL_UNIT} in {} and removed the task {WSL_TASK}",
            bridge.distro
        ),
        Err(message) => note(&format!("unit disabled; task not removed: {message}")),
    }
    0
}

pub(super) fn start(bridge: &Bridge) -> i32 {
    match bridge.capture("systemctl", &["--user", "start", WSL_UNIT]) {
        Ok(_) => {
            println!(
                "started {WSL_UNIT} in {}; `leleka status` shows the load",
                bridge.distro
            );
            0
        }
        Err(message) => {
            note(&message);
            1
        }
    }
}

pub(super) fn stop(bridge: &Bridge) -> i32 {
    match bridge.capture("systemctl", &["--user", "stop", WSL_UNIT]) {
        Ok(_) => {
            println!("stopped {WSL_UNIT} in {}", bridge.distro);
            0
        }
        Err(message) => {
            note(&message);
            1
        }
    }
}

pub(super) fn status(bridge: &Bridge) -> i32 {
    let unit_state = bridge
        .capture("systemctl", &["--user", "is-active", WSL_UNIT])
        .unwrap_or_default()
        .trim()
        .to_owned();
    println!(
        "unit {WSL_UNIT} in {}: {} ({})",
        bridge.distro,
        unit_state,
        bridge
            .capture("systemctl", &["--user", "is-enabled", WSL_UNIT])
            .unwrap_or_else(|_| "not installed".into())
            .trim()
    );
    let installed = print_task_state(WSL_TASK);
    i32::from(!installed)
}

/// The logon task: start the unit, then hold the VM up with a `wsl.exe` that never ends.
pub(super) async fn hold(bridge: &Bridge, hidden: bool) -> i32 {
    if hidden {
        #[cfg(windows)]
        crate::winsys::hide_console();
    }
    let _ = bridge.capture("systemctl", &["--user", "start", WSL_UNIT]);
    // A wsl.exe process that never ends keeps the VM (and with it the unit) alive; it ends when the task is stopped.
    let mut command = bridge.command("sleep", &["infinity".to_owned()]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    match command.spawn() {
        Ok(mut child) => {
            let _ = child.wait();
            0
        }
        Err(error) => {
            note(&format!("cannot start wsl.exe: {error}"));
            tokio::time::sleep(Duration::from_secs(1)).await;
            1
        }
    }
}
