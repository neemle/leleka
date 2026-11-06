//! The runtime side of `leleka service ...`: `schtasks.exe` and the systemd user unit inside the distribution.
//! The generated text is in `service.rs` (unit-tested); this file only runs programs and prints.
use crate::{
    cli::{ServiceAction, UpOptions},
    service::{TaskSpec, parse_schtasks_query, task_xml, utf16le_with_bom},
    wsl::Bridge,
};
use std::{path::Path, process::Command};

mod native_actions;
mod wsl_actions;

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
        ServiceAction::Install => native_actions::install(&paths, &opts),
        ServiceAction::Uninstall => native_actions::uninstall(&paths).await,
        ServiceAction::Start => native_actions::start(),
        ServiceAction::Stop => native_actions::stop(&paths).await,
        ServiceAction::Status => native_actions::status(&paths),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// WSL route

/// `leleka service ...` for the WSL route. `hidden` is the logon task's own invocation of `hold`.
pub async fn run_wsl(action: ServiceAction, bridge: &Bridge, hidden: bool) -> i32 {
    match action {
        ServiceAction::Install => wsl_actions::install(bridge),
        ServiceAction::Uninstall => wsl_actions::uninstall(bridge),
        ServiceAction::Start => wsl_actions::start(bridge),
        ServiceAction::Stop => wsl_actions::stop(bridge),
        ServiceAction::Status => wsl_actions::status(bridge),
        ServiceAction::Hold => wsl_actions::hold(bridge, hidden).await,
    }
}
