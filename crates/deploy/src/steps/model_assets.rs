//! The model assets: shards, KAR archive, MTP pack, tokenizer and configs.

use super::{
    ARCHIVE_BYTES, Context, MANIFEST, MTP_FILES, Path, PathBuf, mtp_complete, render_configs, run_tool, say,
    stamp_path, write_private, write_secrets_and_env, write_stamp,
};

pub async fn fetch_and_verify_model(ctx: &Context) -> Result<(), String> {
    let strata = ctx.paths.bin("strata-next");
    let log = ctx.paths.logs().join("install.log");
    let model_dir = ctx.paths.model_dir().display().to_string();
    if ctx.opts.fetch {
        run_tool(
            "model fetch",
            &strata,
            &model_args("fetch", &model_dir),
            &log,
        )
        .await?;
    }
    run_tool(
        "model verify",
        &strata,
        &model_args("verify", &model_dir),
        &log,
    )
    .await?;
    write_stamp(
        &stamp_path(&ctx.paths, "model"),
        "gguf shards verified by `model verify`",
        &[ctx.paths.shard(0), ctx.paths.shard(1)],
    )
}

/// `strata-next model VERB MANIFEST --output DIR`.
fn model_args(verb: &str, model_dir: &str) -> Vec<String> {
    vec![
        "model".into(),
        verb.into(),
        MANIFEST.into(),
        "--output".into(),
        model_dir.to_owned(),
    ]
}

pub async fn ensure_kar(ctx: &Context) -> Result<(), String> {
    let present = std::fs::metadata(ctx.paths.kar()).is_ok_and(|m| m.len() == ARCHIVE_BYTES)
        && ctx.paths.kar_provenance().is_file();
    if ctx.opts.trust_archive && present {
        say("--trust-archive: the existing archive is accepted without the strict re-derivation");
    } else {
        derive_archive(ctx).await?;
    }
    check_archive_built(ctx)?;
    make_archive_read_only(ctx)?;
    write_stamp(
        &stamp_path(&ctx.paths, "kar"),
        "level-2 KAR archive verified by `ensure-sharded-streamed`",
        &[ctx.paths.kar(), ctx.paths.kar_provenance()],
    )
}

/// Build the level-2 archive from the shards with the strict re-derivation.
async fn derive_archive(ctx: &Context) -> Result<(), String> {
    let strata = ctx.paths.bin("strata-next");
    let log = ctx.paths.logs().join("install.log");
    let args: Vec<String> = [
        "model",
        "ensure-sharded-streamed",
        MANIFEST,
        "--source-dir",
        &ctx.paths.model_dir().display().to_string(),
        "--output",
        &ctx.paths.kar().display().to_string(),
        "--levels",
        "2",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    run_tool("KAR archive", &strata, &args, &log).await?;
    // The tool fetched and verified the shards before it touched the archive.
    write_stamp(
        &stamp_path(&ctx.paths, "model"),
        "gguf shards verified by `ensure-sharded-streamed`",
        &[ctx.paths.shard(0), ctx.paths.shard(1)],
    )
}

/// The archive exists with the pinned length and its provenance file next to it.
fn check_archive_built(ctx: &Context) -> Result<(), String> {
    let size = std::fs::metadata(ctx.paths.kar())
        .map_err(|e| format!("the archive is missing after the build: {e}"))?
        .len();
    if size != ARCHIVE_BYTES {
        return Err(format!(
            "{} has {size} bytes but the engine only admits the pinned {ARCHIVE_BYTES}-byte level-2 archive; the \
            engine would refuse it (do not use another --levels or an overlay here)",
            ctx.paths.kar().display()
        ));
    }
    if !ctx.paths.kar_provenance().is_file() {
        return Err(format!(
            "{} is missing next to the archive",
            ctx.paths.kar_provenance().display()
        ));
    }
    Ok(())
}

fn make_archive_read_only(ctx: &Context) -> Result<(), String> {
    #[cfg(unix)]
    if ctx
        .config
        .as_ref()
        .is_some_and(|c| c.profile.kar_source == crate::profile::KarSource::File)
    {
        use std::os::unix::fs::PermissionsExt;
        // `--kar-archive-file` admits only a regular, single-link file without write bits that this user owns.
        std::fs::set_permissions(ctx.paths.kar(), std::fs::Permissions::from_mode(0o400))
            .map_err(|e| format!("cannot make the archive read-only: {e}"))?;
    }
    #[cfg(not(unix))]
    let _ = ctx;
    Ok(())
}

pub async fn import_mtp_pack(ctx: &Context) -> Result<(), String> {
    let source = ctx.opts.mtp_pack.clone().ok_or("no --mtp-pack given")?;
    let target = ctx.paths.mtp_pack();
    let staging = ctx.paths.dirs.assets.join("data/.mtp-import");
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging).map_err(|e| e.to_string())?;
    unpack_pack(ctx, &source, &staging).await?;
    // The pack may sit in a sub-directory (data/mtp-rt/ inside the tarball).
    let root = find_pack_root(&staging).ok_or_else(|| {
        format!(
            "none of the unpacked directories contains {}",
            MTP_FILES.join(", ")
        )
    })?;
    let _ = std::fs::remove_dir_all(&target);
    std::fs::rename(&root, &target).map_err(|e| format!("cannot move the pack into place: {e}"))?;
    let _ = std::fs::remove_dir_all(&staging);
    if !mtp_complete(&ctx.paths) {
        return Err("the imported MTP pack is incomplete".into());
    }
    Ok(())
}

/// Copy the pack directory, or unpack the tarball, into `staging`.
async fn unpack_pack(ctx: &Context, source: &Path, staging: &Path) -> Result<(), String> {
    let name = source
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_owned();
    if source.is_dir() {
        return copy_dir(source, staging);
    }
    let Some(flag) = tar_flag(&name) else {
        return Err(format!(
            "--mtp-pack {} must be a directory or a .tar/.tar.gz/.tgz/.tar.xz archive",
            source.display()
        ));
    };
    run_tool(
        "unpack the MTP pack",
        Path::new("tar"),
        &[
            flag.into(),
            source.display().to_string(),
            "-C".into(),
            staging.display().to_string(),
        ],
        &ctx.paths.logs().join("install.log"),
    )
    .await
}

/// The `tar` option that unpacks an archive of this name; `None` for a name that is not a tarball.
fn tar_flag(name: &str) -> Option<&'static str> {
    if name.ends_with(".tar") {
        Some("-xf")
    } else if name.ends_with(".tar.xz") {
        Some("-xJf")
    } else if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        Some("-xzf")
    } else {
        None
    }
}

pub(super) fn find_pack_root(dir: &Path) -> Option<PathBuf> {
    if MTP_FILES.iter().all(|f| dir.join(f).is_file()) {
        return Some(dir.to_path_buf());
    }
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        if entry.path().is_dir()
            && let Some(found) = find_pack_root(&entry.path())
        {
            return Some(found);
        }
    }
    None
}

pub(super) fn copy_dir(from: &Path, to: &Path) -> Result<(), String> {
    for entry in std::fs::read_dir(from)
        .map_err(|e| format!("cannot read {}: {e}", from.display()))?
        .flatten()
    {
        let (src, dst) = (entry.path(), to.join(entry.file_name()));
        if src.is_dir() {
            std::fs::create_dir_all(&dst).map_err(|e| e.to_string())?;
            copy_dir(&src, &dst)?;
        } else if src.is_file() {
            std::fs::copy(&src, &dst).map_err(|e| format!("cannot copy {}: {e}", src.display()))?;
        }
    }
    Ok(())
}

pub async fn extract_tokenizer(ctx: &Context) -> Result<(), String> {
    let args: Vec<String> = [
        "model",
        "extract-tokenizer",
        &ctx.paths.shard(0).display().to_string(),
        "--output",
        &ctx.paths.tokenizer_root().display().to_string(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    run_tool(
        "tokenizer extraction",
        &ctx.paths.bin("strata-next"),
        &args,
        &ctx.paths.logs().join("install.log"),
    )
    .await
}

pub fn write_configs(ctx: &Context) -> Result<usize, String> {
    let mut written = 0;
    for (path, text) in render_configs(ctx) {
        if std::fs::read_to_string(&path).ok().as_deref() != Some(text.as_str()) {
            write_private(&path, &text)
                .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
            written += 1;
        }
    }
    write_secrets_and_env(ctx)?;
    Ok(written)
}

// ---------------------------------------------------------------------------------------------------------------
// system user and ownership (system unit only)

#[cfg(unix)]
pub fn lookup_user(name: &str) -> Option<(u32, u32)> {
    let passwd = std::fs::read_to_string("/etc/passwd").ok()?;
    passwd.lines().find_map(|line| {
        let fields: Vec<&str> = line.split(':').collect();
        (fields.first() == Some(&name))
            .then(|| Some((fields.get(2)?.parse().ok()?, fields.get(3)?.parse().ok()?)))?
    })
}
