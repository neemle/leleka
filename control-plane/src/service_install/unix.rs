//! Unix side of the unit installer: private publication of the unit file and the `systemctl --user` calls.

use super::{Path, validate_name};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    process::Stdio,
    time::Duration,
};

pub(super) fn publish(directory: &Path, name: &str, content: &[u8]) -> Result<bool, String> {
    validate_name(name)?;
    create_unit_directory(directory)?;
    let path = directory.join(name);
    match same_file(&path, content) {
        Ok(()) => return Ok(false),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(format!("refusing existing unit {}: {e}", path.display())),
    }
    publish_staged(directory, &path, content)
}

fn create_unit_directory(directory: &Path) -> Result<(), String> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true).mode(0o700);
    builder
        .create(directory)
        .map_err(|e| format!("create user unit directory: {e}"))?;
    check_directory(directory)
}

/// Write the unit to a private staging file, hard-link it to `path` and remove the staging file.
fn publish_staged(directory: &Path, path: &Path, content: &[u8]) -> Result<bool, String> {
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
    let result = link_staged(&mut file, &temp, path, directory, content);
    let cleanup = fs::remove_file(&temp);
    result
        .map_err(|e: std::io::Error| format!("publish unit: {e}"))
        .and_then(|created| {
            cleanup.map_err(|e| format!("remove unit staging file: {e}"))?;
            Ok(created)
        })
}

/// `true` when this call created `path`; `false` when an identical unit appeared meanwhile.
fn link_staged(
    file: &mut fs::File,
    temp: &Path,
    path: &Path,
    directory: &Path,
    content: &[u8],
) -> std::io::Result<bool> {
    file.write_all(content)?;
    file.sync_all()?;
    let created = match fs::hard_link(temp, path) {
        Ok(()) => true,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            same_file(path, content)?;
            false
        }
        Err(e) => return Err(e),
    };
    fs::File::open(directory)?.sync_all()?;
    Ok(created)
}

pub(super) fn check_directory(directory: &Path) -> Result<(), String> {
    let metadata = fs::symlink_metadata(directory).map_err(|e| e.to_string())?;
    if !metadata.is_dir()
        || metadata.uid() != unsafe { libc::geteuid() }
        || metadata.mode() & 0o022 != 0
    {
        return Err(
            "user unit directory must be an owned directory, not writable by other users".into(),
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

/// Whether `default.target.wants` exists and is an owned real directory without group/other write access;
/// `false` when it does not exist, an error when it exists and is unsafe.
fn wants_directory_is_safe(directory: &Path) -> Result<bool, String> {
    match fs::symlink_metadata(directory) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Ok(meta)
            if meta.is_dir()
                && meta.uid() == unsafe { libc::geteuid() }
                && meta.mode() & 0o022 == 0 =>
        {
            Ok(true)
        }
        _ => Err(
            "activation directory must be an owned real directory without group/other write access"
                .into(),
        ),
    }
}

// Never replace/remove a conflicting activation link even for a valid unit.
pub(super) fn check_activation_link(path: &Path) -> Result<(), String> {
    let directory = path
        .parent()
        .ok_or("unit parent absent")?
        .join("default.target.wants");
    if !wants_directory_is_safe(&directory)? {
        return Ok(());
    }
    let link = directory.join(path.file_name().ok_or("unit name absent")?);
    check_link(&link, path)
}

/// `link` is absent or is the symlink to the unit file `path`.
fn check_link(link: &Path, path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(link) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Ok(meta) if meta.file_type().is_symlink() && links_to(link, path)? => Ok(()),
        _ => {
            Err("conflicting activation link; reconcile it explicitly before enable/disable".into())
        }
    }
}

/// Whether the symlink `link` resolves to the unit file `path`.
fn links_to(link: &Path, path: &Path) -> Result<bool, String> {
    Ok(link.canonicalize().ok() == Some(path.canonicalize().map_err(|e| e.to_string())?))
}

const STALE_UNIT: &str = concat!(
    "systemd unit is stale or reload state is unknown; reconcile the unit and run ",
    "daemon-reload explicitly before control"
);
const DIFFERENT_UNIT: &str = concat!(
    "systemd resolves a different unit or existing drop-ins; ",
    "use the manager's config directory and a new unit name"
);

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
        return Err(STALE_UNIT.into());
    }
    if !drop_ins.is_empty()
        || Path::new(fragment).canonicalize().ok()
            != Some(path.canonicalize().map_err(|e| e.to_string())?)
    {
        return Err(DIFFERENT_UNIT.into());
    }
    Ok(())
}

/// `systemctl --user show` of `properties` of `unit`, with a piped stdout and no stdin or stderr.
fn spawn_show(unit: &str, properties: &[&str]) -> Result<tokio::process::Child, String> {
    tokio::process::Command::new("systemctl")
        .args(["--user", "--no-pager", "show"])
        .args(properties.iter().map(|p| format!("--property={p}")))
        .args(["--", unit])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("verify loaded unit: {e}"))
}

async fn show(unit: &str, properties: &[&str]) -> Result<String, String> {
    use tokio::io::AsyncReadExt;
    let mut child = spawn_show(unit, properties)?;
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

const STATUS_PROPERTIES: [&str; 4] = ["ActiveState", "SubState", "MainPID", "UnitFileState"];

fn parse_status(output: &str) -> Result<serde_json::Value, String> {
    let mut values = std::collections::BTreeMap::new();
    for line in output.lines() {
        let (key, value) = line.split_once('=').ok_or("malformed manager status")?;
        if !STATUS_PROPERTIES.contains(&key) || values.insert(key, value).is_some() {
            return Err("unexpected or duplicate manager status property".into());
        }
    }
    let state = |key| status_state(&values, key);
    let pid = manager_pid(&values)?;
    Ok(
        serde_json::json!({"active_state":state("ActiveState")?,"sub_state":state("SubState")?,
        "main_pid":pid,"unit_file_state":state("UnitFileState")?}),
    )
}

/// The `MainPID` property: decimal digits that fit a `u32`.
fn manager_pid(values: &std::collections::BTreeMap<&str, &str>) -> Result<u32, String> {
    let pid = *values.get("MainPID").ok_or("manager PID absent")?;
    if pid.is_empty() || !pid.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid manager PID".into());
    }
    pid.parse::<u32>().map_err(|_| "invalid manager PID".into())
}

/// The value of a manager state property: lowercase letters, dash and underscore, at most 64 bytes.
fn status_state<'a>(
    values: &std::collections::BTreeMap<&str, &'a str>,
    key: &str,
) -> Result<&'a str, String> {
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
}

pub(super) async fn systemctl(action: &str, unit: &str, timeout: Duration) -> Result<(), String> {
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

async fn bounded(command: &mut tokio::process::Command, timeout: Duration) -> Result<(), String> {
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
mod tests;
