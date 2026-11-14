//! Readiness probes, the status fetch, unit text, tool runs and the directory and binary install.

use super::{
    AsyncReadExt, AsyncWriteExt, BINARIES, Command, Context, Duration, Path, PathBuf, Paths, Stdio, UnitScopeTag, http,
    say, sha256_file, units,
};

/// `GET /ready` with the key of `paths`. False on any failure (no key, nothing listening, 503).
pub async fn probe_ready_at(paths: &Paths, api: &str) -> bool {
    let Ok(key) = std::fs::read_to_string(paths.api_key()) else {
        return false;
    };
    probe_ready_with_key(&key, api).await
}

/// `GET /ready` with an API key read elsewhere (the WSL bridge reads it through `wsl.exe`).
pub async fn probe_ready_with_key(key: &str, api: &str) -> bool {
    let Some(address) = crate::config::probe_address(api) else {
        return false;
    };
    matches!(http::get(address, "/ready", Some(key.trim_end()), Duration::from_secs(3)).await, Ok(r) if r.status == 200)
}

/// `GET /v1/status` with the key of `paths`: the gateway's status document (`machine` carries the engine telemetry).
pub async fn fetch_status(paths: &Paths, api: &str) -> Option<serde_json::Value> {
    let key = std::fs::read_to_string(paths.api_key()).ok()?;
    fetch_status_with_key(&key, api).await
}

/// `GET /v1/status` with an API key read elsewhere.
pub async fn fetch_status_with_key(key: &str, api: &str) -> Option<serde_json::Value> {
    let address = crate::config::probe_address(api)?;
    let response = http::get(
        address,
        "/v1/status",
        Some(key.trim_end()),
        Duration::from_secs(3),
    )
    .await
    .ok()?;
    if response.status != 200 {
        return None;
    }
    serde_json::from_str(&response.body).ok()
}

pub fn unit_text(ctx: &Context, scope: UnitScopeTag) -> Result<(PathBuf, String), String> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let text = units::render(
        scope.scope(),
        &ctx.opts.dirs.prefix,
        &ctx.opts.dirs.state,
        Some(&ctx.service_user),
    )?;
    let path = units::unit_path(scope.scope(), home.as_deref(), ctx.paths.unit_name())?;
    Ok((path, text))
}

// ---------------------------------------------------------------------------------------------------------------
// running tools

/// Run `program` with its output forwarded to stderr and appended to `log`. The environment is inherited (so
/// `HF_TOKEN` reaches `model fetch`); the command line printed here never contains a secret.
pub async fn run_tool(
    label: &str,
    program: &Path,
    args: &[String],
    log: &Path,
) -> Result<(), String> {
    say(&format!("$ {} {}", program.display(), args.join(" ")));
    let mut log_file = open_install_log(log).await?;
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("cannot start {}: {e}", program.display()))?;
    let stdout = child.stdout.take().expect("piped");
    let stderr = child.stderr.take().expect("piped");
    forward_both(stdout, stderr, &mut log_file).await;
    let status = child
        .wait()
        .await
        .map_err(|e| format!("{label}: wait failed: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{label} failed ({status}); see {}", log.display()))
    }
}

async fn open_install_log(log: &Path) -> Result<tokio::fs::File, String> {
    tokio::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)
        .await
        .map_err(|e| format!("cannot open {}: {e}", log.display()))
}

/// Copy what the tool prints on both streams to standard error and the log, until both are closed.
async fn forward_both(
    mut stdout: tokio::process::ChildStdout,
    mut stderr: tokio::process::ChildStderr,
    log_file: &mut tokio::fs::File,
) {
    let (mut out_buf, mut err_buf) = (vec![0u8; 8192], vec![0u8; 8192]);
    let (mut out_open, mut err_open) = (true, true);
    while out_open || err_open {
        tokio::select! {
            read = stdout.read(&mut out_buf), if out_open => match read {
                Ok(0) | Err(_) => out_open = false,
                Ok(n) => { forward(log_file, &out_buf[..n]).await; }
            },
            read = stderr.read(&mut err_buf), if err_open => match read {
                Ok(0) | Err(_) => err_open = false,
                Ok(n) => { forward(log_file, &err_buf[..n]).await; }
            },
        }
    }
}

pub(super) async fn forward(log: &mut tokio::fs::File, bytes: &[u8]) {
    use std::io::Write;
    let _ = std::io::stderr().write_all(bytes);
    let _ = log.write_all(bytes).await;
}

// ---------------------------------------------------------------------------------------------------------------
// the steps

pub fn make_dirs(ctx: &Context) -> Result<(), String> {
    let paths = &ctx.paths;
    let private = [
        paths.dirs.state.clone(),
        paths.logs(),
        paths.run_dir(),
        paths.stamps(),
        paths.engine_stamps(),
        paths.mtp_staging(),
    ];
    let shared = [
        paths.bin_dir(),
        paths.dirs.assets.clone(),
        paths.model_dir(),
        paths.dirs.assets.join("data"),
    ];
    for dir in private.iter().chain(shared.iter()) {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for dir in &private {
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
                .map_err(|e| format!("cannot restrict {}: {e}", dir.display()))?;
        }
    }
    Ok(())
}

pub fn install_binaries(ctx: &Context) -> Result<usize, String> {
    let (src_dir, dst_dir) = (&ctx.bin_src, ctx.paths.bin_dir());
    let manifest = ctx.manifest.as_ref().and_then(|m| m.as_ref().ok());
    let mut installed = 0;
    for name in BINARIES {
        if install_binary(name, src_dir, &dst_dir, manifest)? {
            installed += 1;
        }
    }
    Ok(installed)
}

/// Copy one binary next to the others when it differs; true when it was installed.
fn install_binary(
    name: &str,
    src_dir: &Path,
    dst_dir: &Path,
    manifest: Option<&crate::manifest::Manifest>,
) -> Result<bool, String> {
    let (src, dst) = (src_dir.join(name), dst_dir.join(name));
    if !src.is_file() {
        if dst.is_file() {
            return Ok(false);
        }
        return Err(missing_binary(name, src_dir, dst_dir));
    }
    let digest = sha256_file(&src).map_err(|e| format!("cannot read {}: {e}", src.display()))?;
    if let Some(expected) = manifest.and_then(|m| m.binaries.get(name))
        && *expected != digest
    {
        return Err(format!(
            "{} does not match MANIFEST.json (corrupt download?)",
            src.display()
        ));
    }
    if dst.is_file() && sha256_file(&dst).ok().as_deref() == Some(digest.as_str()) {
        return Ok(false);
    }
    copy_into_place(name, &src, &dst, dst_dir)?;
    Ok(true)
}

fn missing_binary(name: &str, src_dir: &Path, dst_dir: &Path) -> String {
    format!(
        "{} is missing (looked in {} and {})",
        name,
        src_dir.display(),
        dst_dir.display()
    )
}

/// Copy `src` to a temporary name next to `dst`, make it executable and rename it over `dst`.
fn copy_into_place(name: &str, src: &Path, dst: &Path, dst_dir: &Path) -> Result<(), String> {
    let tmp = dst_dir.join(format!(".{name}.new"));
    std::fs::copy(src, &tmp).map_err(|e| format!("cannot copy {name}: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755))
            .map_err(|e| e.to_string())?;
    }
    // rename over a running binary is safe (a new inode); a plain overwrite would fail with ETXTBSY.
    std::fs::rename(&tmp, dst).map_err(|e| format!("cannot install {name}: {e}"))
}
