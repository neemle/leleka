//! Explicit per-user systemd installation. Never replaces a different unit.
use std::path::{Path, PathBuf};

const USAGE: &str = "usage: strata-next service-install --config ABSOLUTE_FILE --working-dir ABSOLUTE_DIR [--env-file ABSOLUTE_FILE] [--unit strata-next[-NAME].service] [--enable] [--start]";
const INSTALL_READY_USAGE: &str = "service-install --start-ready requires --ready-url LOOPBACK_ORIGIN --ready-model ID [--ready-key-file FILE] [--ready-timeout-s N]; do not combine with --start";

#[derive(Debug)]
struct Options {
    config: PathBuf,
    working_dir: PathBuf,
    env_file: Option<PathBuf>,
    unit: String,
    start: bool,
    enable: bool,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut values = std::collections::BTreeMap::new();
    let mut start = false;
    let mut enable = false;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        if flag == "--start" && !start {
            start = true;
        } else if flag == "--enable" && !enable {
            enable = true;
        } else if matches!(
            flag.as_str(),
            "--config" | "--working-dir" | "--env-file" | "--unit"
        ) {
            let value = args.next().ok_or(USAGE)?;
            if values.insert(flag.as_str(), value).is_some() {
                return Err(USAGE.into());
            }
        } else {
            return Err(USAGE.into());
        }
    }
    let unit = values
        .get("--unit")
        .map(|s| s.as_str())
        .unwrap_or("strata-next.service");
    validate_name(unit)?;
    Ok(Options {
        config: PathBuf::from(values.get("--config").ok_or(USAGE)?),
        working_dir: PathBuf::from(values.get("--working-dir").ok_or(USAGE)?),
        env_file: values.get("--env-file").map(PathBuf::from),
        unit: unit.into(),
        start,
        enable,
    })
}

fn validate_name(name: &str) -> Result<(), String> {
    let suffix = name
        .strip_prefix("strata-next")
        .and_then(|s| s.strip_suffix(".service"));
    if name.len() <= 120
        && suffix.is_some_and(|s| {
            s.is_empty()
                || (s.starts_with('-')
                    && s.len() > 1
                    && s[1..]
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'))
        })
    {
        Ok(())
    } else {
        Err("unit must be strata-next.service or strata-next-NAME.service (ASCII letters, digits, dash, underscore)".into())
    }
}

fn install_options(args: &[String]) -> Result<(Options, Option<Vec<String>>), String> {
    let mut service = Vec::new();
    let mut readiness = Vec::new();
    let mut start_ready = false;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        if flag == "--start-ready" {
            if start_ready {
                return Err(INSTALL_READY_USAGE.into());
            }
            start_ready = true;
        } else if matches!(
            flag.as_str(),
            "--ready-url" | "--ready-model" | "--ready-key-file" | "--ready-timeout-s"
        ) {
            readiness.push(flag.replacen("--ready-", "--", 1));
            readiness.push(args.next().ok_or(INSTALL_READY_USAGE)?.clone());
        } else {
            service.push(flag.clone());
            if matches!(
                flag.as_str(),
                "--config" | "--working-dir" | "--env-file" | "--unit"
            ) {
                service.push(args.next().ok_or(USAGE)?.clone());
            }
        }
    }
    let mut options = parse(&service)?;
    if start_ready {
        if options.start {
            return Err(INSTALL_READY_USAGE.into());
        }
        crate::wait_ready::validate(&readiness)?;
        options.start = true;
    } else if !readiness.is_empty() {
        return Err(INSTALL_READY_USAGE.into());
    }
    Ok((options, start_ready.then_some(readiness)))
}

fn ready_control_args(options: &Options, readiness: &[String]) -> Vec<String> {
    let mut args = vec![
        "start-ready".into(),
        "--config".into(),
        options.config.to_string_lossy().into_owned(),
        "--working-dir".into(),
        options.working_dir.to_string_lossy().into_owned(),
        "--unit".into(),
        options.unit.clone(),
    ];
    if let Some(file) = &options.env_file {
        args.extend(["--env-file".into(), file.to_string_lossy().into_owned()]);
    }
    for [flag, value] in readiness.as_chunks::<2>().0 {
        args.extend([flag.replacen("--", "--ready-", 1), value.clone()]);
    }
    args
}

const CONTROL_USAGE: &str = "usage: strata-next service-control status|start|stop|restart|enable|disable|start-ready|restart-ready|drain-stop|resume --config ABSOLUTE_FILE --working-dir ABSOLUTE_DIR [--env-file ABSOLUTE_FILE] [--unit strata-next[-NAME].service] [--ready-url LOOPBACK_ORIGIN --ready-model ID [--ready-key-file FILE] [--ready-timeout-s N]]";

fn control_options(args: &[String]) -> Result<(&str, Options, Option<Vec<String>>), String> {
    let (action, args) = args.split_first().ok_or(CONTROL_USAGE)?;
    if !matches!(
        action.as_str(),
        "status"
            | "start"
            | "stop"
            | "restart"
            | "enable"
            | "disable"
            | "start-ready"
            | "restart-ready"
            | "drain-stop"
            | "resume"
    ) {
        return Err(CONTROL_USAGE.into());
    }
    let mut service_args = Vec::new();
    let mut readiness_args = Vec::new();
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        if matches!(
            flag.as_str(),
            "--ready-url" | "--ready-model" | "--ready-key-file" | "--ready-timeout-s"
        ) {
            readiness_args.push(flag.replacen("--ready-", "--", 1));
            readiness_args.push(args.next().ok_or(CONTROL_USAGE)?.clone());
        } else {
            service_args.push(flag.clone());
            if matches!(
                flag.as_str(),
                "--config" | "--working-dir" | "--env-file" | "--unit"
            ) {
                service_args.push(args.next().ok_or(CONTROL_USAGE)?.clone());
            }
        }
    }
    let ready = matches!(
        action.as_str(),
        "start-ready" | "restart-ready" | "drain-stop" | "resume"
    );
    if ready {
        crate::wait_ready::validate(&readiness_args)?;
    } else if !readiness_args.is_empty() {
        return Err(CONTROL_USAGE.into());
    }
    let options =
        parse(&service_args).map_err(|e| if e == USAGE { CONTROL_USAGE.into() } else { e })?;
    if options.start || options.enable {
        return Err(CONTROL_USAGE.into());
    }
    Ok((action, options, ready.then_some(readiness_args)))
}

#[cfg(unix)]
fn unit_directory() -> Result<PathBuf, String> {
    let config = match std::env::var_os("XDG_CONFIG_HOME") {
        Some(value) if !value.is_empty() => PathBuf::from(value),
        _ => PathBuf::from(std::env::var_os("HOME").ok_or("HOME is missing")?).join(".config"),
    };
    if !config.is_absolute() {
        return Err("user config directory must be absolute".into());
    }
    Ok(config.join("systemd/user"))
}

pub async fn control(args: &[String]) -> Result<serde_json::Value, String> {
    let (action, options, readiness_args) = control_options(args)?;
    if !cfg!(target_os = "linux") {
        return Err("service-control requires Linux with a running systemd user manager".into());
    }
    let waiter = readiness_args
        .as_ref()
        .map(|args| crate::wait_ready::Waiter::new(args))
        .transpose()?;
    #[cfg(unix)]
    {
        let content = crate::service_unit::render(
            &std::env::current_exe().map_err(|e| e.to_string())?,
            &options.config,
            &options.working_dir,
            options.env_file.as_deref(),
        )?;
        let directory = unit_directory()?;
        unix::check_directory(&directory)?;
        let path = directory.join(&options.unit);
        unix::same_file(&path, content.as_bytes())
            .map_err(|e| format!("refusing service control: {e}; use the installed executable and exact unit configuration"))?;
        unix::verify_loaded_unit(&options.unit, &path).await?;
        if matches!(action, "enable" | "disable") {
            unix::check_activation_link(&path)?;
        }
        if matches!(action, "drain-stop" | "resume") {
            let manager = unix::status(&options.unit).await?;
            let pid = active_pid(&manager)?;
            let admission = waiter.ok_or("missing lifecycle client")?.admission(pid, action == "drain-stop").await
                .map_err(|e| format!("{e}; no manager stop requested; admission may have changed, reconcile explicitly"))?;
            unix::same_file(&path, content.as_bytes())
                .map_err(|_| "unit changed during drain; no stop requested")?;
            unix::verify_loaded_unit(&options.unit, &path).await?;
            let current = unix::status(&options.unit).await?;
            if active_pid(&current)? != pid {
                return Err(
                    "managed process changed; no stop requested, reconcile admission explicitly"
                        .into(),
                );
            }
            let manager = if action == "drain-stop" {
                unix::systemctl("stop", &options.unit, std::time::Duration::from_secs(60))
                    .await
                    .map_err(|e| {
                        format!("{e}; stop may be pending; inspect status before retrying")
                    })?;
                unix::status(&options.unit).await?
            } else {
                current
            };
            if action == "drain-stop"
                && (manager["main_pid"] != 0 || manager["active_state"] != "inactive")
            {
                return Err(
                    "stop was requested but service is not inactive; reconcile explicitly".into(),
                );
            }
            return Ok(
                serde_json::json!({"unit":options.unit,"action":action,"manager":manager,
                "action_requested":true,"model_readiness":"not_checked", "admission":admission}),
            );
        }
        if action != "status" {
            let manager_action = match action {
                "start-ready" => "start",
                "restart-ready" => "restart",
                other => other,
            };
            unix::systemctl(manager_action, &options.unit, std::time::Duration::from_secs(60)).await
                .map_err(|e| format!("{e}; manager action may be pending; inspect service-control status before retrying"))?;
        }
        if matches!(action, "enable" | "disable") {
            unix::verify_loaded_unit(&options.unit, &path)
                .await
                .map_err(|e| {
                    format!(
                        "{e}; {action} was requested; reconcile identity before further control"
                    )
                })?;
        }
        let manager = unix::status(&options.unit).await.map_err(|e| {
            format!("{e}; {action} outcome needs reconciliation; no action was replayed")
        })?;
        let mut result = serde_json::json!({"unit":options.unit,"action":action,"manager":manager,
            "action_requested":action != "status", "model_readiness":"not_checked"});
        if let Some(waiter) = waiter {
            let pid = active_pid(&manager)?;
            let readiness = waiter.wait(Some(pid)).await.map_err(|error| format!(
                "{error}; {action} was requested; service left for explicit reconciliation, no lifecycle action was replayed"
            ))?;
            unix::same_file(&path, content.as_bytes())
                .map_err(|_| "unit changed during readiness wait; reconcile explicitly")?;
            unix::verify_loaded_unit(&options.unit, &path).await?;
            let current = unix::status(&options.unit).await?;
            if active_pid(&current)? != pid {
                return Err(
                    "managed process changed during readiness wait; reconcile explicitly".into(),
                );
            }
            result["manager"] = current;
            result["model_readiness"] = serde_json::json!("ready");
            result["readiness"] = readiness;
        }
        Ok(result)
    }
    #[cfg(not(unix))]
    Err("service-control requires Linux".into())
}

fn active_pid(manager: &serde_json::Value) -> Result<u32, String> {
    if manager["active_state"] != "active" || manager["sub_state"] != "running" {
        return Err("managed service is not running; readiness cannot be confirmed".into());
    }
    manager["main_pid"]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n > 0)
        .ok_or_else(|| "managed service has no valid active PID".into())
}

pub async fn run(args: &[String]) -> Result<serde_json::Value, String> {
    let (options, readiness) = install_options(args)?;
    // Validate private credentials and client policy before publishing anything.
    if let Some(args) = &readiness {
        let _ = crate::wait_ready::Waiter::new(args)?;
    }
    let content = crate::service_unit::render(
        &std::env::current_exe().map_err(|e| e.to_string())?,
        &options.config,
        &options.working_dir,
        options.env_file.as_deref(),
    )?;
    if !cfg!(target_os = "linux") {
        return Err("service-install requires Linux with a running systemd user manager".into());
    }
    #[cfg(unix)]
    {
        let directory = unit_directory()?;
        let path = directory.join(&options.unit);
        let created = unix::publish(&directory, &options.unit, content.as_bytes())?;
        let mut actions = vec!["daemon-reload"];
        if options.enable {
            actions.push("enable");
        }
        if options.start && readiness.is_none() {
            actions.push("start");
        }
        for action in actions {
            if matches!(action, "start" | "enable") {
                unix::verify_loaded_unit(&options.unit, &path)
                    .await
                    .map_err(|e| {
                        format!(
                            "{e}; unit retained at {}; {action} was not requested",
                            path.display()
                        )
                    })?;
            }
            if action == "enable" {
                unix::check_activation_link(&path)?;
            }
            unix::systemctl(action, &options.unit, std::time::Duration::from_secs(30)).await
                .map_err(|e| format!("{e}; unit retained at {} for explicit retry. Activation may be pending; inspect systemctl --user status {}. Model readiness has not been checked", path.display(), options.unit))?;
            if action == "enable" {
                unix::verify_loaded_unit(&options.unit, &path).await?;
            }
        }
        let mut result = serde_json::json!({"unit":options.unit,"path":path,"created":created,"reused":!created,"daemon_reloaded":true,"start_requested":options.start,"model_readiness":"not_checked","enable_requested":options.enable});
        if let Some(readiness) = readiness {
            let started = control(&ready_control_args(&options, &readiness)).await
                .map_err(|error| format!("{error}; installed unit retained at {}; inspect status before another lifecycle action",path.display()))?;
            result["model_readiness"] = started["model_readiness"].clone();
            result["manager"] = started["manager"].clone();
            result["readiness"] = started["readiness"].clone();
        }
        Ok(result)
    }
    #[cfg(not(unix))]
    Err("service-install requires Linux".into())
}

#[cfg(unix)]
mod unix {
    use super::*;
    use std::{
        fs::{self, OpenOptions},
        io::{Read, Write},
        os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
        process::Stdio,
        time::Duration,
    };

    pub(super) fn publish(directory: &Path, name: &str, content: &[u8]) -> Result<bool, String> {
        validate_name(name)?;
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder
            .create(directory)
            .map_err(|e| format!("create user unit directory: {e}"))?;
        check_directory(directory)?;
        let path = directory.join(name);
        match same_file(&path, content) {
            Ok(()) => return Ok(false),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(format!("refusing existing unit {}: {e}", path.display())),
        }
        let temp = directory.join(format!(
            ".strata-unit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|e| e.to_string())?
                .as_nanos()
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temp)
            .map_err(|e| e.to_string())?;
        let result = (|| {
            file.write_all(content)?;
            file.sync_all()?;
            let created = match fs::hard_link(&temp, &path) {
                Ok(()) => true,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    same_file(&path, content)?;
                    false
                }
                Err(e) => return Err(e),
            };
            fs::File::open(directory)?.sync_all()?;
            Ok(created)
        })();
        let cleanup = fs::remove_file(&temp);
        result
            .map_err(|e: std::io::Error| format!("publish unit: {e}"))
            .and_then(|created| {
                cleanup.map_err(|e| format!("remove unit staging file: {e}"))?;
                Ok(created)
            })
    }

    pub(super) fn check_directory(directory: &Path) -> Result<(), String> {
        let metadata = fs::symlink_metadata(directory).map_err(|e| e.to_string())?;
        if !metadata.is_dir()
            || metadata.uid() != unsafe { libc::geteuid() }
            || metadata.mode() & 0o022 != 0
        {
            return Err(
                "user unit directory must be an owned directory, not writable by other users"
                    .into(),
            );
        }
        Ok(())
    }

    pub(super) fn same_file(path: &Path, content: &[u8]) -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file()
            || metadata.uid() != unsafe { libc::geteuid() }
            || metadata.mode() & 0o077 != 0
            || metadata.len() != content.len() as u64
        {
            return Err(std::io::Error::other(
                "requires an owned private regular file with identical content",
            ));
        }
        let mut actual = Vec::new();
        (&mut file)
            .take(content.len() as u64 + 1)
            .read_to_end(&mut actual)?;
        if actual != content {
            return Err(std::io::Error::other(
                "different unit content; choose a new unit name",
            ));
        }
        Ok(())
    }

    // Never replace/remove a conflicting activation link even for a valid unit.
    pub(super) fn check_activation_link(path: &Path) -> Result<(), String> {
        let directory = path
            .parent()
            .ok_or("unit parent absent")?
            .join("default.target.wants");
        match fs::symlink_metadata(&directory) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Ok(meta) if meta.is_dir() && meta.uid() == unsafe { libc::geteuid() }
                && meta.mode() & 0o022 == 0 => (),
            _ => return Err("activation directory must be an owned real directory without group/other write access".into()),
        }
        let link = directory.join(path.file_name().ok_or("unit name absent")?);
        match fs::symlink_metadata(&link) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Ok(meta)
                if meta.file_type().is_symlink()
                    && link.canonicalize().ok()
                        == Some(path.canonicalize().map_err(|e| e.to_string())?) =>
            {
                Ok(())
            }
            _ => Err(
                "conflicting activation link; reconcile it explicitly before enable/disable".into(),
            ),
        }
    }

    // The manager may have different XDG paths or higher-priority runtime units.
    // Refuse to start a different service or a unit modified by existing drop-ins.
    pub(super) async fn verify_loaded_unit(unit: &str, path: &Path) -> Result<(), String> {
        let output = show(unit, &["FragmentPath", "DropInPaths", "NeedDaemonReload"]).await?;
        let fragment = output
            .lines()
            .find_map(|s| s.strip_prefix("FragmentPath="))
            .ok_or("manager has no unit fragment")?;
        let drop_ins = output
            .lines()
            .find_map(|s| s.strip_prefix("DropInPaths="))
            .ok_or("manager did not report drop-ins")?;
        let reload = output
            .lines()
            .find_map(|s| s.strip_prefix("NeedDaemonReload="));
        if reload != Some("no") {
            return Err("systemd unit is stale or reload state is unknown; reconcile the unit and run daemon-reload explicitly before control".into());
        }
        if !drop_ins.is_empty()
            || Path::new(fragment).canonicalize().ok()
                != Some(path.canonicalize().map_err(|e| e.to_string())?)
        {
            return Err("systemd resolves a different unit or existing drop-ins; use the manager's config directory and a new unit name".into());
        }
        Ok(())
    }

    async fn show(unit: &str, properties: &[&str]) -> Result<String, String> {
        use tokio::io::AsyncReadExt;
        let mut child = tokio::process::Command::new("systemctl")
            .args(["--user", "--no-pager", "show"])
            .args(properties.iter().map(|p| format!("--property={p}")))
            .args(["--", unit])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| format!("verify loaded unit: {e}"))?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or("missing systemctl output pipe")?
            .take(16385);
        let mut bytes = Vec::new();
        let result = tokio::time::timeout(Duration::from_secs(30), async {
            stdout.read_to_end(&mut bytes).await?;
            if bytes.len() > 16384 {
                return Err(std::io::Error::other("systemctl output exceeded limit"));
            }
            let status = child.wait().await?;
            if !status.success() {
                return Err(std::io::Error::other("systemctl show failed"));
            }
            Ok(())
        })
        .await;
        if !matches!(result, Ok(Ok(()))) {
            let _ = child.kill().await;
            return Err(format!("verify loaded unit failed: {result:?}"));
        }
        String::from_utf8(bytes).map_err(|_| "invalid systemctl output".into())
    }

    pub(super) async fn status(unit: &str) -> Result<serde_json::Value, String> {
        parse_status(
            &show(
                unit,
                &["ActiveState", "SubState", "MainPID", "UnitFileState"],
            )
            .await?,
        )
    }

    fn parse_status(output: &str) -> Result<serde_json::Value, String> {
        let mut values = std::collections::BTreeMap::new();
        for line in output.lines() {
            let (key, value) = line.split_once('=').ok_or("malformed manager status")?;
            if !matches!(
                key,
                "ActiveState" | "SubState" | "MainPID" | "UnitFileState"
            ) || values.insert(key, value).is_some()
            {
                return Err("unexpected or duplicate manager status property".into());
            }
        }
        let state = |key| -> Result<&str, String> {
            let value = *values.get(key).ok_or("incomplete manager status")?;
            if value.is_empty()
                || value.len() > 64
                || !value
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b"-_".contains(&b))
            {
                return Err("invalid manager state".into());
            }
            Ok(value)
        };
        let pid = *values.get("MainPID").ok_or("manager PID absent")?;
        if pid.is_empty() || !pid.bytes().all(|b| b.is_ascii_digit()) {
            return Err("invalid manager PID".into());
        }
        let pid = pid.parse::<u32>().map_err(|_| "invalid manager PID")?;
        Ok(
            serde_json::json!({"active_state":state("ActiveState")?,"sub_state":state("SubState")?,"main_pid":pid,"unit_file_state":state("UnitFileState")?}),
        )
    }

    pub(super) async fn systemctl(
        action: &str,
        unit: &str,
        timeout: Duration,
    ) -> Result<(), String> {
        let mut command = tokio::process::Command::new("systemctl");
        command.args(["--user", "--no-pager", action]);
        match action {
            "daemon-reload" => (),
            "start" | "stop" | "restart" | "enable" | "disable" => {
                command.args(["--", unit]);
            }
            _ => return Err("unsupported systemctl action".into()),
        }
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        bounded(&mut command, timeout)
            .await
            .map_err(|e| format!("systemctl --user {action}: {e}"))
    }

    async fn bounded(
        command: &mut tokio::process::Command,
        timeout: Duration,
    ) -> Result<(), String> {
        let mut child = command.spawn().map_err(|e| e.to_string())?;
        match tokio::time::timeout(timeout, child.wait()).await {
            Ok(Ok(status)) if status.success() => Ok(()),
            Ok(result) => Err(format!("command failed: {result:?}")),
            Err(_) => {
                child
                    .kill()
                    .await
                    .map_err(|e| format!("timed out; kill/reap failed: {e}"))?;
                Err("timed out; client killed and reaped (manager job may still be pending)".into())
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::os::unix::fs::{PermissionsExt, symlink};
        #[test]
        fn atomic_reuse_and_conflicts_preserve_bytes() {
            let root = std::env::temp_dir().join(format!(
                "strata-unit-test-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let name = "strata-next-test.service";
            assert!(publish(&root, name, b"one").unwrap());
            let path = root.join(name);
            let inode = fs::metadata(&path).unwrap().ino();
            assert!(!publish(&root, name, b"one").unwrap());
            assert!(publish(&root, name, b"two").is_err());
            assert_eq!(fs::read(&path).unwrap(), b"one");
            assert_eq!(fs::metadata(&path).unwrap().ino(), inode);
            assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
            fs::remove_file(&path).unwrap();
            symlink(root.join("missing"), &path).unwrap();
            assert!(publish(&root, name, b"one").is_err());
            fs::remove_file(&path).unwrap();
            fs::create_dir(&path).unwrap();
            assert!(publish(&root, name, b"one").is_err());
            fs::remove_dir(&path).unwrap();
            assert!(publish(&root, name, b"one").unwrap());
            fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
            assert!(publish(&root, name, b"one").is_err());
            assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
            fs::remove_dir_all(root).unwrap();
        }
        #[test]
        fn manager_status_is_limited_and_strict() {
            let good =
                "ActiveState=active\nSubState=running\nMainPID=123\nUnitFileState=disabled\n";
            let value = parse_status(good).unwrap();
            assert_eq!(value["main_pid"], 123);
            assert_eq!(value["active_state"], "active");
            assert_eq!(value["unit_file_state"], "disabled");
            assert_eq!(
                parse_status(
                    "MainPID=0\nSubState=dead\nActiveState=inactive\nUnitFileState=enabled\n"
                )
                .unwrap()["main_pid"],
                0
            );
            for bad in [
                "",
                "MainPID=1\n",
                "ActiveState=active\nSubState=running\nMainPID=-1\n",
                "ActiveState=active\nSubState=running\nMainPID=4294967296\n",
                "ActiveState=active\nSubState=running\nMainPID=+1\n",
                "ActiveState=active\nSubState=secret text\nMainPID=1\n",
            ] {
                assert!(parse_status(bad).is_err());
            }
            assert!(parse_status(&format!("{good}MainPID=2\n")).is_err());
            assert!(parse_status(&format!("{good}Environment=secret\n")).is_err());
            assert!(parse_status(&good.replace("disabled", "")).is_err());
            assert!(parse_status(&format!("{good}UnitFileState=enabled\n")).is_err());
        }

        #[test]
        fn activation_link_conflicts_are_preserved() {
            let root = std::env::temp_dir().join(format!(
                "strata-activation-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let name = "strata-next-activation.service";
            publish(&root, name, b"owned unit").unwrap();
            let path = root.join(name);
            assert!(check_activation_link(&path).is_ok());
            let wants = root.join("default.target.wants");
            fs::create_dir(&wants).unwrap();
            fs::set_permissions(&wants, fs::Permissions::from_mode(0o755)).unwrap();
            let link = wants.join(name);
            symlink(Path::new("..").join(name), &link).unwrap();
            assert!(check_activation_link(&path).is_ok());
            fs::remove_file(&link).unwrap();
            symlink(root.join("foreign"), &link).unwrap();
            let inode = fs::symlink_metadata(&link).unwrap().ino();
            assert!(check_activation_link(&path).is_err());
            assert_eq!(fs::symlink_metadata(&link).unwrap().ino(), inode);
            fs::remove_file(&link).unwrap();
            fs::write(&link, "foreign bytes").unwrap();
            assert!(check_activation_link(&path).is_err());
            assert_eq!(fs::read(&link).unwrap(), b"foreign bytes");
            fs::remove_file(&link).unwrap();
            fs::set_permissions(&wants, fs::Permissions::from_mode(0o777)).unwrap();
            assert!(check_activation_link(&path).is_err());
            fs::remove_dir(&wants).unwrap();
            symlink(&root, &wants).unwrap();
            assert!(check_activation_link(&path).is_err());
            fs::remove_file(&wants).unwrap();
            fs::remove_dir_all(root).unwrap();
        }

        #[tokio::test]
        async fn failed_and_timed_out_clients_are_reported_and_reaped() {
            assert!(
                bounded(
                    tokio::process::Command::new("false").kill_on_drop(true),
                    Duration::from_secs(1)
                )
                .await
                .is_err()
            );
            let mut command = tokio::process::Command::new("sleep");
            command.arg("30").kill_on_drop(true);
            let start = std::time::Instant::now();
            let error = bounded(&mut command, Duration::from_millis(20))
                .await
                .unwrap_err();
            assert!(error.contains("killed and reaped"));
            assert!(start.elapsed() < Duration::from_secs(2));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ready_install_is_explicit_and_control_compatible() {
        let base = ["--config", "/config", "--working-dir", "/work"]
            .map(str::to_owned)
            .to_vec();
        let ready = [
            "--start-ready",
            "--ready-url",
            "http://127.0.0.1:8080",
            "--ready-model",
            "test",
        ]
        .map(str::to_owned);
        let mut args = base.clone();
        args.extend(ready.clone());
        let (options, readiness) = install_options(&args).unwrap();
        assert!(options.start && !options.enable);
        let control = ready_control_args(&options, &readiness.unwrap());
        assert_eq!(control_options(&control).unwrap().0, "start-ready");
        for suffix in [
            vec!["--start"],
            vec!["--start-ready"],
            vec!["--ready-timeout-s", "0"],
            vec!["--ready-model", "duplicate"],
        ] {
            let mut bad = args.clone();
            bad.extend(suffix.into_iter().map(str::to_owned));
            assert!(install_options(&bad).is_err());
        }
        let mut without = base.clone();
        without.extend(ready[1..].iter().cloned());
        assert!(install_options(&without).is_err());
        let mut missing = base.clone();
        missing.push("--start-ready".into());
        assert!(install_options(&missing).is_err());
        assert!(install_options(&base).unwrap().1.is_none());
        let mut old = base;
        old.push("--start".into());
        assert!(install_options(&old).unwrap().0.start);
    }
    #[test]
    fn control_only_explicit_scoped_actions() {
        let args = ["--config", "/a", "--working-dir", "/b"];
        for action in ["status", "start", "stop", "restart", "enable", "disable"] {
            let values = std::iter::once(action)
                .chain(args)
                .map(str::to_owned)
                .collect::<Vec<_>>();
            assert_eq!(control_options(&values).unwrap().0, action);
            let mut values = values;
            values.push("--start".into());
            assert!(control_options(&values).is_err());
        }
        for action in ["kill", "daemon-reload", "--all", ""] {
            let values = std::iter::once(action)
                .chain(args)
                .map(str::to_owned)
                .collect::<Vec<_>>();
            assert!(control_options(&values).is_err());
        }
    }

    #[test]
    fn arguments_and_scoped_names() {
        for name in ["strata-next.service", "strata-next-prod_2.service"] {
            assert!(validate_name(name).is_ok());
        }
        for name in [
            "other.service",
            "strata-next-.service",
            "strata-next@a.service",
            "strata-next-../a.service",
            "strata-next-a\n.service",
        ] {
            assert!(validate_name(name).is_err());
        }
        for args in [
            vec![],
            vec!["--start", "--start"],
            vec!["--enable", "--enable"],
            vec!["--config", "/a", "--config", "/b"],
            vec!["--enable"],
        ] {
            assert!(parse(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>()).is_err());
        }
        let options =
            parse(&["--config", "/a", "--working-dir", "/b", "--start"].map(str::to_owned))
                .unwrap();
        assert!(options.start);
        assert!(!options.enable);
        let enabled =
            parse(&["--config", "/a", "--working-dir", "/b", "--enable"].map(str::to_owned))
                .unwrap();
        assert!(enabled.enable && !enabled.start);
        let invalid_control =
            ["start", "--config", "/a", "--working-dir", "/b", "--enable"].map(str::to_owned);
        assert!(control_options(&invalid_control).is_err());
        assert_eq!(options.unit, "strata-next.service");
    }
    #[test]
    fn managed_readiness_options_and_active_process_are_strict() {
        let base = ["start-ready", "--config", "/a", "--working-dir", "/b"];
        let mut args = base.map(str::to_owned).to_vec();
        assert!(control_options(&args).is_err());
        args.extend(
            [
                "--ready-url",
                "http://127.0.0.1:8080",
                "--ready-model",
                "fixture",
            ]
            .map(str::to_owned),
        );
        assert!(control_options(&args).unwrap().2.is_some());
        for action in ["restart-ready", "drain-stop", "resume"] {
            args[0] = action.into();
            assert!(control_options(&args).is_ok());
        }
        for action in ["status", "start", "restart", "enable"] {
            args[0] = action.into();
            assert!(control_options(&args).is_err());
        }
        args[0] = "start-ready".into();
        args.extend(["--ready-timeout-s", "0"].map(str::to_owned));
        assert!(control_options(&args).is_err());
        let good =
            serde_json::json!({"active_state":"active", "sub_state":"running", "main_pid":123});
        assert_eq!(active_pid(&good).unwrap(), 123);
        for (key, value) in [
            ("main_pid", serde_json::json!(0)),
            ("main_pid", serde_json::json!(4294967296u64)),
            ("main_pid", serde_json::json!("123")),
            ("active_state", serde_json::json!("inactive")),
            ("sub_state", serde_json::json!("dead")),
        ] {
            let mut bad = good.clone();
            bad[key] = value;
            assert!(active_pid(&bad).is_err());
        }
    }
}
