//! Moved out of the parent module by STRA-338: fn split_route, fn local_app_data, fn note, fn native_service_alive, fn dispatch, fn native_prepared ....

#[allow(unused_imports)]
use super::*;

/// Remove `--wsl` / `--native` from `args`; the flag wins over `LELEKA_ROUTE`.
pub fn split_route(
    args: &[String],
    env_route: Option<&str>,
) -> Result<(Option<Route>, Vec<String>), String> {
    let mut route = match env_route {
        Some("wsl") => Some(Route::Wsl),
        Some("native") => Some(Route::Native),
        Some("") | None => None,
        Some(other) => return Err(format!("LELEKA_ROUTE must be wsl or native, not {other:?}")),
    };
    let mut rest = Vec::new();
    for arg in args {
        match arg.as_str() {
            "--wsl" => route = Some(Route::Wsl),
            "--native" => route = Some(Route::Native),
            _ => rest.push(arg.clone()),
        }
    }
    Ok((route, rest))
}

pub(super) fn local_app_data() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("USERPROFILE")
                .map(|home| PathBuf::from(home).join("AppData").join("Local"))
        })
        .unwrap_or_else(|| PathBuf::from("."))
}

pub(super) fn note(message: &str) {
    eprintln!("leleka: {message}");
}

/// Is a native (Windows) supervisor of the default state directory alive? Decides the route of `status`/`down` when no flag is given.
pub(super) fn native_service_alive() -> bool {
    let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    let home = std::env::var_os("USERPROFILE").map(PathBuf::from);
    let dirs = crate::layout::Dirs::defaults(false, home.as_deref(), &var);
    crate::plan::service_running(&dirs.paths())
}

pub async fn dispatch(args: &[String]) -> Option<i32> {
    let env_route = std::env::var("LELEKA_ROUTE").ok();
    let (explicit, args) = match split_route(args, env_route.as_deref()) {
        Ok(pair) => pair,
        Err(message) => {
            note(&message);
            return Some(2);
        }
    };
    let command = args.first()?.clone();
    match command.as_str() {
        "doctor" => return Some(doctor(&args[1..]).await),
        "up" | "preflight" | "verify" | "status" | "reconfigure" | "down" | "service" | "logs"
        | "report" => {}
        _ => return None,
    }
    let have_wsl = wsl_exe().is_some();
    let route = match explicit {
        Some(route) => route,
        None if !have_wsl => Route::Native,
        // A service is installed for the route that was prepared: the WSL bridge state, unless a native configuration exists.
        None if command == "service" => {
            if BridgeState::read(&local_app_data()).is_some() && !native_prepared() {
                Route::Wsl
            } else {
                Route::Native
            }
        }
        None if matches!(
            command.as_str(),
            "status" | "reconfigure" | "down" | "logs" | "report"
        ) && native_service_alive() =>
        {
            Route::Native
        }
        None => Route::Wsl,
    };
    if route == Route::Native {
        // The ordinary command code, with the route flags removed.
        let rest: Vec<String> = args.clone();
        return Some(crate::app::main_native(rest).await);
    }
    if !have_wsl {
        note("wsl.exe was not found; install WSL2 (`wsl --install -d Ubuntu`) or use --native");
        return Some(1);
    }
    if command == "service" {
        return Some(service_wsl(&args[1..]).await);
    }
    Some(wsl_route(&command, &args[1..]).await)
}

/// Has `leleka up --native` written a run configuration in the default state directory?
pub(super) fn native_prepared() -> bool {
    let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    let home = std::env::var_os("USERPROFILE").map(PathBuf::from);
    crate::layout::Dirs::defaults(false, home.as_deref(), &var)
        .paths()
        .run_config()
        .is_file()
}

pub(super) async fn service_wsl(args: &[String]) -> i32 {
    use crate::cli::ServiceAction;
    let action = match args.first().map(String::as_str) {
        Some("install") => ServiceAction::Install,
        Some("uninstall") => ServiceAction::Uninstall,
        Some("status") => ServiceAction::Status,
        Some("start") => ServiceAction::Start,
        Some("stop") => ServiceAction::Stop,
        Some("hold") => ServiceAction::Hold,
        _ => {
            note("usage: leleka service install|uninstall|status|start|stop [--wsl-distro NAME]");
            return 2;
        }
    };
    let hidden = args.iter().any(|a| a == "--hidden");
    let rest: Vec<String> = args[1..]
        .iter()
        .filter(|a| *a != "--hidden")
        .cloned()
        .collect();
    if action == ServiceAction::Install && args.iter().any(|a| a == "--dry-run") {
        let exe = std::env::current_exe()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "leleka.exe".into());
        let spec =
            crate::service::wsl_task(&exe, "<distribution>", &crate::winservice::current_user());
        println!(
            "--dry-run: nothing is changed. In the distribution: `systemctl --user enable {}`; on Windows: `schtasks /Create /TN {} /XML <file> /F` with this task definition:
{}",
            crate::service::WSL_UNIT,
            spec.name,
            crate::service::task_xml(&spec)
        );
        return 0;
    }
    let begin = matches!(
        action,
        ServiceAction::Install | ServiceAction::Start | ServiceAction::Hold
    );
    match open_session(&rest, begin) {
        Ok(session) => crate::winservice::run_wsl(action, &session.bridge, hidden).await,
        Err(message) => match action {
            ServiceAction::Status => {
                println!("unit {}: {message}", crate::service::WSL_UNIT);
                crate::winservice::print_task_state(crate::service::WSL_TASK);
                1
            }
            ServiceAction::Uninstall => {
                match crate::winservice::schtasks(&[
                    "/Delete",
                    "/TN",
                    crate::service::WSL_TASK,
                    "/F",
                ]) {
                    Ok(_) => println!("removed the task {}", crate::service::WSL_TASK),
                    Err(why) => note(&format!("task not removed: {why}")),
                }
                0
            }
            _ => {
                note(&message);
                1
            }
        },
    }
}

/// Choose the distribution, translate the arguments. `start` is false for read-only commands: they must not boot a stopped VM.
pub(super) fn open_session(args: &[String], start: bool) -> Result<Session, String> {
    let wsl = wsl_exe().ok_or("wsl.exe was not found")?;
    let saved = BridgeState::read(&local_app_data());
    // The distribution can be named before the other flags are translated (UNC paths name it too).
    let mut requested = std::env::var("LELEKA_WSL_DISTRO")
        .ok()
        .filter(|v| !v.is_empty());
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if let Some(value) = arg
            .strip_prefix("--wsl-distro=")
            .or_else(|| arg.strip_prefix("--distro="))
        {
            requested = Some(value.to_owned());
        } else if arg == "--wsl-distro" || arg == "--distro" {
            requested = iter.next().cloned();
        }
    }
    if requested.is_none() {
        requested = saved.as_ref().map(|s| s.distro.clone());
    }
    let list = list_distros(&wsl)?;
    let distro = pick_distro(&list, requested.as_deref())?;
    let running = list
        .iter()
        .any(|d| d.name == distro && d.state.eq_ignore_ascii_case("running"));
    if !start && !running {
        return Err(format!(
            "the WSL distribution {distro} is not running, so neither is the engine (start it with `leleka up`)"
        ));
    }
    let bridge = Bridge {
        wsl,
        distro: distro.clone(),
    };
    let home = bridge.home()?;
    let forwarded = translate_args(args, &distro, Some(&home))?;
    Ok(Session {
        bridge,
        home,
        forwarded,
        saved,
    })
}
