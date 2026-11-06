//! The actions of `leleka service ...` on the native Windows route: the scheduled task that runs the supervisor.

use super::{current_user, note, print_task_state, register, schtasks};
use crate::{
    cli::UpOptions,
    layout::Paths,
    service::{NATIVE_TASK, native_task, task_xml},
};

/// The programs and the configuration the task needs; the exit code of the refusal when they are not there.
fn installed_executable(paths: &Paths) -> Result<std::path::PathBuf, i32> {
    if crate::config::RunConfig::read(&paths.run_config()).is_err() {
        note(&format!(
            "{} is missing or invalid: prepare the service first, e.g. `leleka up --native --mode none --assets DIR`",
            paths.run_config().display()
        ));
        return Err(1);
    }
    let exe = paths.bin("leleka");
    if !exe.is_file() {
        note(&format!(
            "{} is missing; `leleka up --native` installs the programs there",
            exe.display()
        ));
        return Err(1);
    }
    Ok(exe)
}

pub(super) fn install(paths: &Paths, opts: &UpOptions) -> i32 {
    let exe = match installed_executable(paths) {
        Ok(exe) => exe,
        Err(code) => return code,
    };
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
            say_installed(paths, &spec.user);
            0
        }
        Err(message) => {
            note(&format!("cannot register the task: {message}"));
            1
        }
    }
}

fn say_installed(paths: &Paths, user: &str) {
    println!(
        concat!(
            "installed the scheduled task {}: `leleka.exe run --config {}` at logon of {}, ",
            "restarted up to 3 times when it fails, no window"
        ),
        NATIVE_TASK,
        paths.run_config().display(),
        user
    );
    println!(concat!(
        "start it now with `leleka service start`; stop it with `leleka service stop`; ",
        "remove it with `leleka service uninstall`"
    ));
}

pub(super) async fn uninstall(paths: &Paths) -> i32 {
    #[cfg(windows)]
    if crate::plan::service_running(paths) {
        crate::app::stop_foreground(paths).await;
    }
    #[cfg(not(windows))]
    let _ = paths;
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

pub(super) fn start() -> i32 {
    match schtasks(&["/Run", "/TN", NATIVE_TASK]) {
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
    }
}

pub(super) async fn stop(paths: &Paths) -> i32 {
    #[cfg(windows)]
    {
        crate::app::stop_foreground(paths).await
    }
    #[cfg(not(windows))]
    {
        let _ = paths;
        0
    }
}

pub(super) fn status(paths: &Paths) -> i32 {
    let installed = print_task_state(NATIVE_TASK);
    let running = crate::plan::service_running(paths);
    println!(
        "supervisor: {}",
        if running { "running" } else { "not running" }
    );
    i32::from(!installed)
}
