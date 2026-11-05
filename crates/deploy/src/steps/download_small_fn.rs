//! Moved out of the parent module by STRA-338: fn download_small, fn provision_expert_profile, fn install_cublas, fn write_secrets_and_env, fn init_api_key.

#[allow(unused_imports)]
use super::*;

/// Download `url` to `part` with curl (or wget), https only, at most 1 MiB; output goes to `log`.
pub(super) fn download_small(tool: &str, url: &str, part: &Path, log: &Path) -> Result<(), String> {
    use std::io::Write;
    let part_text = part.display().to_string();
    let args: Vec<&str> = if tool == "wget" {
        vec![
            "-q",
            "--tries=3",
            "--timeout=60",
            "--https-only",
            "-O",
            &part_text,
            url,
        ]
    } else {
        vec![
            "-fsSL",
            "--proto",
            "=https",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--max-time",
            "120",
            "--max-filesize",
            "1048576",
            "-o",
            &part_text,
            url,
        ]
    };
    let output = std::process::Command::new(tool)
        .args(&args)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("cannot run {tool}: {e}"))?;
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)
    {
        let _ = writeln!(file, "$ {tool} {}", args.join(" "));
        let _ = file.write_all(&output.stderr);
    }
    if output.status.success() {
        Ok(())
    } else {
        let detail = String::from_utf8_lossy(&output.stderr);
        Err(format!(
            "{tool} failed ({}){}",
            output.status,
            if detail.trim().is_empty() {
                String::new()
            } else {
                format!(": {}", detail.trim())
            }
        ))
    }
}

/// The `expert-profile` step: install the pinned upstream table from `--expert-profile-file`, else from the bytes embedded in
/// this binary, else by download, verified against the profile's digest, atomically; fails closed (`expert_profile::provision`).
pub fn provision_expert_profile(ctx: &Context) -> Result<(), String> {
    use crate::expert_profile::{Outcome, Request, SOURCES, expected_digest, provision};
    let profile = ctx.profile.as_ref().map_err(String::clone)?;
    let relative = profile
        .expert_profile
        .as_ref()
        .ok_or("the profile has no expert profile")?;
    let dest = ctx.opts.dirs.assets.join(relative);
    let expected = expected_digest(profile);
    let tool = if cfg!(windows) || ctx.facts.tool("curl") {
        "curl"
    } else {
        "wget"
    };
    let log = ctx.paths.logs().join("install.log");
    let sources: &[&str] = if expected == crate::expert_profile::PINNED_SHA256 {
        &SOURCES
    } else {
        &[]
    };
    let request = Request {
        dest: &dest,
        expected,
        local: ctx.opts.expert_profile_file.as_deref(),
        embedded: crate::expert_profile::embedded_for(expected),
        sources,
    };
    let mut fetch = |url: &str, part: &Path| {
        say(&format!("downloading {url}"));
        download_small(tool, url, part, &log)
    };
    match provision(&request, &mut fetch)? {
        Outcome::AlreadyPresent => say(&format!(
            "{} already has the expected digest",
            dest.display()
        )),
        Outcome::Installed {
            origin,
            moved_aside,
        } => {
            say(&format!(
                "installed {} from {origin}; expert tier ON (sha256 {})",
                dest.display(),
                crate::expert_profile::short_digest(expected)
            ));
            if let Some(aside) = moved_aside {
                say(&format!(
                    "the file that was in the way is kept as {}",
                    aside.display()
                ));
            }
        }
    }
    Ok(())
}

pub async fn install_cublas(ctx: &Context) -> Result<(), String> {
    let paths = &ctx.paths;
    let lib_dir = paths.dirs.prefix.join("lib");
    std::fs::create_dir_all(&lib_dir).map_err(|e| e.to_string())?;
    let tar_path = lib_dir.join(format!("libcublas-{CUBLAS_VERSION}.tar.xz"));
    let part = lib_dir.join(format!("libcublas-{CUBLAS_VERSION}.tar.xz.part"));
    let log = paths.logs().join("install.log");
    let have = sha256_file(&tar_path)
        .ok()
        .is_some_and(|d| d == CUBLAS_SHA256);
    if !have {
        let downloader = if ctx.facts.tool("curl") {
            "curl"
        } else {
            "wget"
        };
        let args: Vec<String> = if downloader == "curl" {
            ["-fL", "--retry", "5", "--retry-delay", "3", "-C", "-", "-o"]
                .iter()
                .map(|s| s.to_string())
                .chain([part.display().to_string(), CUBLAS_URL.to_owned()])
                .collect()
        } else {
            ["-c", "-O"]
                .iter()
                .map(|s| s.to_string())
                .chain([part.display().to_string(), CUBLAS_URL.to_owned()])
                .collect()
        };
        run_tool("cuBLAS download", Path::new(downloader), &args, &log).await?;
        let digest = sha256_file(&part).map_err(|e| format!("cannot hash the download: {e}"))?;
        if digest != CUBLAS_SHA256 {
            let _ = std::fs::remove_file(&part);
            return Err(format!(
                "the cuBLAS download has SHA-256 {digest}, expected {CUBLAS_SHA256}; it was deleted, rerun to download again"
            ));
        }
        std::fs::rename(&part, &tar_path).map_err(|e| e.to_string())?;
    }
    let staging = lib_dir.join(".cublas-extract");
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging).map_err(|e| e.to_string())?;
    let args: Vec<String> = [
        "-xJf",
        &tar_path.display().to_string(),
        "-C",
        &staging.display().to_string(),
        "--strip-components=1",
        "--wildcards",
        "*/lib/libcublas.so.12*",
        "*/lib/libcublasLt.so.12*",
        "*/LICENSE",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    run_tool("cuBLAS unpack", Path::new("tar"), &args, &log).await?;
    let target = paths.cublas_dir();
    let _ = std::fs::remove_dir_all(&target);
    std::fs::rename(staging.join("lib"), &target)
        .map_err(|e| format!("cannot move the unpacked libraries: {e}"))?;
    if staging.join("LICENSE").is_file() {
        let _ = std::fs::rename(staging.join("LICENSE"), target.join("LICENSE-cublas.txt"));
    }
    let _ = std::fs::remove_dir_all(&staging);
    let _ = std::fs::remove_file(&tar_path);
    for soname in ["libcublas.so.12", "libcublasLt.so.12"] {
        if !target.join(soname).exists() {
            return Err(format!(
                "{soname} is missing after unpacking the cuBLAS archive"
            ));
        }
    }
    Ok(())
}

pub fn write_secrets_and_env(ctx: &Context) -> Result<(), String> {
    let path = ctx.paths.env_file();
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    let parsed = parse_env_file(&existing);
    let mut updates: Vec<(&str, String)> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for key in [RUNTIME_TOKEN_ENV, GATEWAY_TOKEN_ENV] {
        match parsed.get(key) {
            Some(value) if valid_token(value) && !seen.contains(value) => seen.push(value.clone()),
            _ => {
                // Missing or malformed: create a fresh one. A valid existing token is never rotated.
                let token = new_token()?;
                seen.push(token.clone());
                updates.push((key, token));
            }
        }
    }
    updates.push(("LD_LIBRARY_PATH", desired_ld_library_path(ctx)));
    let base = if existing.is_empty() {
        format!("{ENV_HEADER}\n")
    } else {
        existing
    };
    let text = merge_env(&base, &updates);
    if text != std::fs::read_to_string(&path).unwrap_or_default() {
        write_private(&path, &text).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    }
    Ok(())
}

pub async fn init_api_key(ctx: &Context) -> Result<(), String> {
    let args = vec![
        "api-key".to_owned(),
        "init".to_owned(),
        "--file".to_owned(),
        ctx.paths.api_key().display().to_string(),
    ];
    run_tool(
        "api-key init",
        &ctx.paths.bin("strata-next"),
        &args,
        &ctx.paths.logs().join("install.log"),
    )
    .await
}
