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

const CONTROL_USAGE: &str = "usage: strata-next service-control status|start|stop|restart|enable|disable|start-ready|restart-ready|drain-stop|resume --config ABSOLUTE_FILE --working-dir ABSOLUTE_DIR [--env-file ABSOLUTE_FILE] [--unit strata-next[-NAME].service] [--ready-url LOOPBACK_ORIGIN --ready-model ID [--ready-key-file FILE] [--ready-timeout-s N]]";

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
mod tests;

mod parse;
#[allow(unused_imports)]
pub use parse::*;
mod control;
#[allow(unused_imports)]
pub use control::*;
