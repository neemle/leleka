//! Progress lines, file stamps, checksums and the current state of the binaries and configs.

use super::{
    ARCHIVE_BYTES, BINARIES, Context, Digest, FileStamp, FsState, GATEWAY_TOKEN_ENV, MTP_FILES, Mode, Path, PathBuf,
    Paths, RUNTIME_TOKEN_ENV, Read, Sha256, StampFile, SystemTime, UNIX_EPOCH, parse_env_file, probe_ready_at,
    to_file_text, unit_text, valid_token, write_private,
};

pub fn say(message: &str) {
    eprintln!("leleka: {message}");
}

pub fn file_stamp(path: &Path) -> Option<FileStamp> {
    let meta = std::fs::metadata(path).ok().filter(|m| m.is_file())?;
    let mtime = meta
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_nanos();
    Some(FileStamp {
        path: path.display().to_string(),
        size: meta.len(),
        mtime_ns: mtime,
    })
}

pub fn stamp_path(paths: &Paths, name: &str) -> PathBuf {
    paths.stamps().join(format!("{name}.json"))
}

/// True when `stamp` exists and every listed file still has the stamped size and mtime.
pub fn stamp_current(stamp: &Path, files: &[PathBuf]) -> bool {
    let Ok(text) = std::fs::read_to_string(stamp) else {
        return false;
    };
    let Ok(stored) = serde_json::from_str::<StampFile>(&text) else {
        return false;
    };
    let now: Option<Vec<FileStamp>> = files.iter().map(|p| file_stamp(p)).collect();
    now.is_some_and(|now| now == stored.files)
}

pub(super) fn write_stamp(stamp: &Path, what: &str, files: &[PathBuf]) -> Result<(), String> {
    let stamps: Option<Vec<FileStamp>> = files.iter().map(|p| file_stamp(p)).collect();
    let files = stamps.ok_or("a verified file disappeared before it could be stamped")?;
    let doc = StampFile {
        leleka_version: env!("CARGO_PKG_VERSION").to_owned(),
        what: what.to_owned(),
        files,
        verified_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
    };
    write_private(stamp, &to_file_text(&doc))
        .map_err(|e| format!("cannot write {}: {e}", stamp.display()))
}

// ---------------------------------------------------------------------------------------------------------------
// facts about the file system, for the plan

pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub(super) fn mtp_complete(paths: &Paths) -> bool {
    MTP_FILES.iter().all(|name| {
        std::fs::metadata(paths.mtp_pack().join(name)).is_ok_and(|m| m.is_file() && m.len() > 0)
    })
}

pub(super) fn binary_digest(
    manifest: Option<&crate::manifest::Manifest>,
    src: &Path,
    name: &str,
) -> Option<String> {
    manifest
        .and_then(|m| m.binaries.get(name).cloned())
        .or_else(|| sha256_file(&src.join(name)).ok())
}

pub fn binaries_state(ctx: &Context) -> (bool, bool) {
    let installed = ctx.paths.bin_dir();
    let manifest = ctx.manifest.as_ref().and_then(|m| m.as_ref().ok());
    let src_has_all = BINARIES.iter().all(|b| ctx.bin_src.join(b).is_file());
    let installed_has_all = BINARIES.iter().all(|b| installed.join(b).is_file());
    if !src_has_all && !installed_has_all {
        return (false, false);
    }
    if !src_has_all {
        return (true, true);
    }
    let current = BINARIES.iter().all(|name| {
        let (src, dst) = (ctx.bin_src.join(name), installed.join(name));
        if !dst.is_file() {
            return false;
        }
        match (
            binary_digest(manifest, &ctx.bin_src, name),
            sha256_file(&dst).ok(),
        ) {
            (Some(a), Some(b)) => a == b,
            _ => src == dst,
        }
    });
    (true, current)
}

pub fn render_configs(ctx: &Context) -> Vec<(PathBuf, String)> {
    let Some(config) = &ctx.config else {
        return Vec::new();
    };
    vec![
        (ctx.paths.run_config(), to_file_text(config)),
        (
            ctx.paths.daemon_config(),
            to_file_text(&config.daemon_json()),
        ),
        (
            ctx.paths.strata_config(),
            to_file_text(&config.strata_json()),
        ),
        (ctx.paths.profile_file(), to_file_text(&config.profile)),
    ]
}

/// The file that stands for a cuBLAS soname on this OS.
pub(super) fn cublas_file(soname: &str) -> &str {
    match (cfg!(windows), soname) {
        (true, "libcublas.so.12") => "cublas64_12.dll",
        (true, "libcublasLt.so.12") => "cublasLt64_12.dll",
        _ => soname,
    }
}

pub fn cublas_lib_dirs(ctx: &Context) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    for soname in ["libcublas.so.12", "libcublasLt.so.12"] {
        let file = cublas_file(soname);
        let candidates = [
            ctx.opts.cublas_dir.clone().map(|d| d.join(file)),
            Some(ctx.paths.cublas_dir().join(file)),
            ctx.facts.lib(soname).cloned(),
        ];
        if let Some(found) = candidates.into_iter().flatten().find(|p| p.exists())
            && let Some(parent) = found.parent()
            && !dirs.iter().any(|d| d == parent)
        {
            dirs.push(parent.to_path_buf());
        }
    }
    dirs
}

pub fn desired_ld_library_path(ctx: &Context) -> String {
    cublas_lib_dirs(ctx)
        .iter()
        .map(|d| d.display().to_string())
        .collect::<Vec<_>>()
        .join(if cfg!(windows) { ";" } else { ":" })
}

pub(super) fn secrets_ok(paths: &Paths) -> bool {
    let env = std::fs::read_to_string(paths.env_file())
        .map(|t| parse_env_file(&t))
        .unwrap_or_default();
    let good = |key: &str| env.get(key).is_some_and(|v| valid_token(v));
    good(RUNTIME_TOKEN_ENV) && good(GATEWAY_TOKEN_ENV) && paths.api_key().is_file()
}

pub async fn gather_fs(ctx: &Context) -> FsState {
    let paths = &ctx.paths;
    let (binaries_source_ok, binaries_current) = binaries_state(ctx);
    let model_files: Vec<PathBuf> = vec![paths.shard(0), paths.shard(1)];
    let kar_files: Vec<PathBuf> = vec![paths.kar(), paths.kar_provenance()];
    let kar_size_ok = std::fs::metadata(paths.kar()).is_ok_and(|m| m.len() == ARCHIVE_BYTES);
    let configs_current = configs_are_current(ctx);
    let unit_current = unit_is_current(ctx);
    let service_ready = probe_ready(ctx).await;
    FsState {
        dirs_exist: directories_exist(paths),
        binaries_current,
        binaries_source_ok,
        cublas_ready: ctx.facts.lib("libcublas.so.12").is_some()
            && ctx.facts.lib("libcublasLt.so.12").is_some(),
        secrets_present: secrets_ok(paths),
        shards_stamp_ok: stamp_current(&stamp_path(paths, "model"), &model_files),
        kar_present: kar_size_ok && paths.kar_provenance().is_file(),
        kar_stamp_ok: kar_size_ok && stamp_current(&stamp_path(paths, "kar"), &kar_files),
        mtp_present: mtp_complete(paths),
        tokenizer_present: paths.tokenizer_dir().is_dir(),
        configs_current,
        unit_current,
        service_ready,
    }
}

fn directories_exist(paths: &Paths) -> bool {
    [
        paths.dirs.state.clone(),
        paths.logs(),
        paths.stamps(),
        paths.bin_dir(),
        paths.dirs.assets.clone(),
    ]
    .iter()
    .all(|d| d.is_dir())
}

/// Every configuration file has the text that `up` would write, and the environment file the library path it would set.
fn configs_are_current(ctx: &Context) -> bool {
    let configs = render_configs(ctx);
    !configs.is_empty()
        && configs
            .iter()
            .all(|(path, text)| std::fs::read_to_string(path).is_ok_and(|t| &t == text))
        && std::fs::read_to_string(ctx.paths.env_file())
            .ok()
            .map(|t| parse_env_file(&t))
            .is_some_and(|env| {
                env.get("LD_LIBRARY_PATH").map(String::as_str).unwrap_or("")
                    == desired_ld_library_path(ctx)
            })
}

fn unit_is_current(ctx: &Context) -> bool {
    match ctx.mode {
        Mode::Systemd(scope) => unit_text(ctx, scope)
            .ok()
            .is_some_and(|(path, text)| std::fs::read_to_string(path).is_ok_and(|t| t == text)),
        _ => false,
    }
}

pub async fn probe_ready(ctx: &Context) -> bool {
    probe_ready_at(&ctx.paths, &ctx.opts.ports.api).await
}
