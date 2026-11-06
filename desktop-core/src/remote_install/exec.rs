//! The SSH leg of an installation: command line, upload, reply and its classification.
use super::{Prepared, SCRIPT, Target, hex_hash, quote};
use std::{process::ExitStatus, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{ChildStdin, ChildStdout, Command},
};

const SSH_OPTIONS: [&str; 6] = [
    "ControlMaster=no",
    "ControlPath=none",
    "ControlPersist=no",
    "ForwardX11=no",
    "ServerAliveInterval=10",
    "ServerAliveCountMax=3",
];
/// Refusals the remote script reports as `error:<code>`.
const REJECTIONS: &[&str] = &[
    "target_os",
    "target_arch",
    "directory_symlink",
    "directory_create",
    "directory_type",
    "directory_permissions",
    "runtime_type",
    "profile_type",
    "runtime_digest",
    "profile_digest",
    "profile_validation",
    "slot_locked",
    "marker_symlink",
    "marker_type",
    "stale_marker",
    "disk_probe",
    "disk_capacity",
    "upload_size",
    "runtime_size",
    "profile_size",
    "release_missing",
];
const INTERRUPTED: &str = concat!(
    "SSH installation interrupted; ",
    "activation outcome unknown, retry with the same pins"
);
const FAILED: &str = concat!(
    "remote installation failed; inspect target permissions, capacity, platform and worker profile; ",
    "activation may require reconciliation"
);

/// The release id pinned by platform, runtime and profile.
pub(super) fn release(os: &str, arch: &str, binary_hash: &str, profile_hash: &str) -> String {
    hex_hash(format!("v1:{os}:{arch}:{binary_hash}:{profile_hash}").as_bytes())
}

pub(super) struct Pins<'a> {
    pub os: &'a str,
    pub arch: &'a str,
    pub binary_hash: &'a str,
    pub profile_hash: &'a str,
    pub release: &'a str,
}

/// The `sh -c` line the remote end runs.
pub(super) fn remote_command(target: &Target, pins: &Pins, prepared: Option<&Prepared>) -> String {
    let Pins {
        os,
        arch,
        binary_hash,
        profile_hash,
        release,
    } = pins;
    let action = if prepared.is_some() {
        "install"
    } else {
        "activate"
    };
    let (size, profile_size) = prepared
        .map(|p| (p.size, p.profile.len()))
        .unwrap_or_default();
    format!(
        "sh -c {} strata-install {action} {} {os} {arch} {binary_hash} {profile_hash} {release} {size} {profile_size}",
        quote(SCRIPT),
        target.slot
    )
}

pub(super) fn ssh_args(target: &Target, remote_command: String) -> Result<Vec<String>, String> {
    let mut args = target.ssh.arguments()?;
    args.truncate(args.len() - 4);
    for option in SSH_OPTIONS {
        args.extend(["-o".into(), option.into()]);
    }
    args.extend(["--".into(), target.ssh.host.clone(), remote_command]);
    Ok(args)
}

async fn upload(mut stdin: ChildStdin, prepared: Option<Prepared>) -> std::io::Result<()> {
    if let Some(p) = prepared {
        let mut file = tokio::fs::File::from_std(p.binary).take(p.size);
        let copied = tokio::io::copy(&mut file, &mut stdin).await?;
        if copied != p.size {
            return Err(std::io::Error::other("runtime truncated during transfer"));
        }
        stdin.write_all(&p.profile).await?;
    }
    stdin.shutdown().await
}

async fn receive(stdout: ChildStdout) -> std::io::Result<Vec<u8>> {
    let mut data = Vec::new();
    stdout.take(8193).read_to_end(&mut data).await?;
    if data.len() > 8192 {
        return Err(std::io::Error::other("installer output too large"));
    }
    Ok(data)
}

/// Runs `ssh`, streams the artifacts and returns the installer's reply with its exit status.
pub(super) async fn run(
    args: Vec<String>,
    prepared: Option<Prepared>,
) -> Result<(Vec<u8>, ExitStatus), String> {
    let mut child = Command::new("ssh")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| "cannot start SSH installer")?;
    let stdin = child.stdin.take().ok_or("missing SSH stdin")?;
    let stdout = child.stdout.take().ok_or("missing SSH stdout")?;
    let result = tokio::time::timeout(Duration::from_secs(180), async {
        tokio::join!(upload(stdin, prepared), receive(stdout), child.wait())
    })
    .await;
    match result {
        Ok((uploaded, Ok(bytes), Ok(status))) if uploaded.is_ok() || !status.success() => {
            Ok((bytes, status))
        }
        _ => {
            let _ = child.kill().await;
            let _ = child.wait().await;
            Err(INTERRUPTED.into())
        }
    }
}

/// What the installer did, or why the remote end refused.
pub(super) fn outcome(success: bool, bytes: &[u8]) -> Result<&'static str, String> {
    if !success {
        for code in REJECTIONS {
            if bytes == format!("error:{code}\n").as_bytes() {
                return Err(format!("remote installation rejected: {code}"));
            }
        }
    }
    match (success, bytes) {
        (true, b"ok:installed\n") => Ok("installed"),
        (true, b"ok:reused\n") => Ok("reused"),
        (true, b"ok:activated\n") => Ok("activated"),
        _ => Err(FAILED.into()),
    }
}
