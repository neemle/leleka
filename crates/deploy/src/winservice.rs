//! The runtime side of `leleka service ...`: `schtasks.exe` and the systemd user unit inside the distribution.
//! The generated text is in `service.rs` (unit-tested); this file only runs programs and prints.
use crate::{
    cli::{ServiceAction, UpOptions},
    service::{
        NATIVE_TASK, TaskSpec, WSL_TASK, WSL_UNIT, native_task, parse_schtasks_query, task_xml,
        utf16le_with_bom, wsl_task,
    },
    wsl::Bridge,
};
use std::{path::Path, process::Command, time::Duration};

fn note(message: &str) {
    eprintln!("leleka: {message}");
}

/// `DOMAIN\user` of the account that runs the command.
pub fn current_user() -> String {
    let user = std::env::var("USERNAME").unwrap_or_else(|_| "user".into());
    match std::env::var("USERDOMAIN") {
        Ok(domain) if !domain.is_empty() => format!("{domain}\\{user}"),
        _ => user,
    }
}

pub fn schtasks(args: &[&str]) -> Result<String, String> {
    let output = Command::new("schtasks.exe")
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("cannot run schtasks.exe: {e}"))?;
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    if output.status.success() {
        Ok(text)
    } else {
        Err(text.trim().to_owned())
    }
}

/// Register `spec` (replacing a task of the same name). Writes the XML next to `xml_dir` first.
fn register(spec: &TaskSpec, xml_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(xml_dir)
        .map_err(|e| format!("cannot create {}: {e}", xml_dir.display()))?;
    let file = xml_dir.join(format!("task-{}.xml", spec.name));
    std::fs::write(&file, utf16le_with_bom(&task_xml(spec)))
        .map_err(|e| format!("cannot write {}: {e}", file.display()))?;
    schtasks(&[
        "/Create",
        "/TN",
        &spec.name,
        "/XML",
        &file.display().to_string(),
        "/F",
    ])
    .map(|_| ())
}

pub fn print_task_state(name: &str) -> bool {
    match schtasks(&["/Query", "/TN", name, "/FO", "LIST", "/V"]) {
        Ok(text) => {
            let state = parse_schtasks_query(&text);
            println!(
                "task {name}: {} (last run {}, last result {}, next run {})",
                state.status.as_deref().unwrap_or("?"),
                state.last_run.as_deref().unwrap_or("?"),
                state.last_result.as_deref().unwrap_or("?"),
                state.next_run.as_deref().unwrap_or("?")
            );
            true
        }
        Err(_) => {
            println!("task {name}: not installed");
            false
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// native route

/// `leleka service ...` on this host (the native route). Windows only; elsewhere systemd does this job.
pub async fn run_native(action: ServiceAction, opts: UpOptions) -> i32 {
    if !cfg!(windows) {
        note(
            "`leleka service` manages a Windows scheduled task; on Linux `leleka up` installs the systemd unit",
        );
        return 2;
    }
    let paths = opts.dirs.paths();
    match action {
        ServiceAction::Hold => {
            note("`service hold` belongs to the WSL route (--wsl)");
            2
        }
        ServiceAction::Install => {
            if crate::config::RunConfig::read(&paths.run_config()).is_err() {
                note(&format!(
                    "{} is missing or invalid: prepare the service first, e.g. `leleka up --native --mode none --assets DIR`",
                    paths.run_config().display()
                ));
                return 1;
            }
            let exe = paths.bin("leleka");
            if !exe.is_file() {
                note(&format!(
                    "{} is missing; `leleka up --native` installs the programs there",
                    exe.display()
                ));
                return 1;
            }
            let spec = native_task(
                &exe.display().to_string(),
                &paths.run_config().display().to_string(),
                &current_user(),
            );
            if opts.dry_run {
                println!("--dry-run: nothing is registered. `schtasks /Create /TN {} /XML <file> /F` with this task definition:
{}", spec.name, task_xml(&spec));
                return 0;
            }
            match register(&spec, &opts.dirs.state) {
                Ok(()) => {
                    println!(
                        "installed the scheduled task {NATIVE_TASK}: `leleka.exe run --config {}` at logon of {}, restarted up to 3 times when it fails, no window",
                        paths.run_config().display(),
                        spec.user
                    );
                    println!(
                        "start it now with `leleka service start`; stop it with `leleka service stop`; remove it with `leleka service uninstall`"
                    );
                    0
                }
                Err(message) => {
                    note(&format!("cannot register the task: {message}"));
                    1
                }
            }
        }
        ServiceAction::Uninstall => {
            #[cfg(windows)]
            if crate::plan::service_running(&paths) {
                crate::app::stop_foreground(&paths).await;
            }
            match schtasks(&["/Delete", "/TN", NATIVE_TASK, "/F"]) {
                Ok(_) => {
                    println!("removed the scheduled task {NATIVE_TASK}");
                    0
                }
                Err(message) => {
                    note(&format!("nothing removed: {message}"));
                    1
                }
            }
        }
        ServiceAction::Start => match schtasks(&["/Run", "/TN", NATIVE_TASK]) {
            Ok(_) => {
                println!(
                    "started the task {NATIVE_TASK}; `leleka status` shows the load (the model takes minutes)"
                );
                0
            }
            Err(message) => {
                note(&format!(
                    "cannot start the task (is it installed? `leleka service install`): {message}"
                ));
                1
            }
        },
        ServiceAction::Stop => {
            #[cfg(windows)]
            {
                crate::app::stop_foreground(&paths).await
            }
            #[cfg(not(windows))]
            {
                0
            }
        }
        ServiceAction::Status => {
            let installed = print_task_state(NATIVE_TASK);
            let running = crate::plan::service_running(&paths);
            println!(
                "supervisor: {}",
                if running { "running" } else { "not running" }
            );
            i32::from(!installed)
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// WSL route

/// `leleka service ...` for the WSL route. `hidden` is the logon task's own invocation of `hold`.
pub async fn run_wsl(action: ServiceAction, bridge: &Bridge, hidden: bool) -> i32 {
    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "leleka.exe".into());
    let xml_dir = std::env::var_os("LOCALAPPDATA")
        .map(|d| std::path::PathBuf::from(d).join("leleka"))
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    let unit_state = || {
        bridge
            .capture("systemctl", &["--user", "is-active", WSL_UNIT])
            .unwrap_or_default()
            .trim()
            .to_owned()
    };
    match action {
        ServiceAction::Install => {
            if bridge
                .capture(
                    "sh",
                    &[
                        "-c",
                        "test -f \"$HOME/.config/systemd/user/leleka.service\" && echo yes",
                    ],
                )
                .unwrap_or_default()
                .trim()
                != "yes"
            {
                note(&format!(
                    "the user unit leleka.service does not exist in {} yet: run `leleka up` once (with systemd enabled in the distribution) so that it installs the unit",
                    bridge.distro
                ));
                return 1;
            }
            if let Err(message) = bridge.capture("systemctl", &["--user", "enable", WSL_UNIT]) {
                note(&message);
                return 1;
            }
            let spec = wsl_task(&exe, &bridge.distro, &current_user());
            match register(&spec, &xml_dir) {
                Ok(()) => {
                    println!(
                        "enabled {WSL_UNIT} in {} and installed the scheduled task {WSL_TASK}: at logon of {} it starts the unit and keeps the WSL2 VM alive (no window)",
                        bridge.distro, spec.user
                    );
                    println!(
                        "start now: `leleka service start`; remove: `leleka service uninstall`"
                    );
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
        ServiceAction::Uninstall => {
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
        ServiceAction::Start => match bridge.capture("systemctl", &["--user", "start", WSL_UNIT]) {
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
        },
        ServiceAction::Stop => match bridge.capture("systemctl", &["--user", "stop", WSL_UNIT]) {
            Ok(_) => {
                println!("stopped {WSL_UNIT} in {}", bridge.distro);
                0
            }
            Err(message) => {
                note(&message);
                1
            }
        },
        ServiceAction::Status => {
            println!(
                "unit {WSL_UNIT} in {}: {} ({})",
                bridge.distro,
                unit_state(),
                bridge
                    .capture("systemctl", &["--user", "is-enabled", WSL_UNIT])
                    .unwrap_or_else(|_| "not installed".into())
                    .trim()
            );
            let installed = print_task_state(WSL_TASK);
            i32::from(!installed)
        }
        ServiceAction::Hold => {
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
    }
}
