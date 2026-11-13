//! Preparing a native pack: validate the request, build every pack file in a stage directory, publish it as `output`.

use super::{
    File, Layout, Options, Path, PathBuf, Result, Shard, base_files, conversions_inexact, copy_directory, dense_files,
    expert_layout, fs, json, model, shards, tokenizer, tokenizer_assets, tokenizer_assets_preflight, write,
    write_experts_bin,
};

pub async fn prepare(
    manifest: &model::Manifest,
    source: &Path,
    output: &Path,
) -> Result<serde_json::Value> {
    prepare_with(manifest, source, output, &Options::default()).await
}

pub async fn prepare_with(
    manifest: &model::Manifest,
    source: &Path,
    output: &Path,
    options: &Options,
) -> Result<serde_json::Value> {
    check_request(options, output)?;
    model::verify(manifest, source).await?;
    let shards = shards(manifest, source)?;
    let layout = expert_layout(&shards)?;
    // Validate tokenizer before writing any pack files.
    tokenizer_assets_preflight(&shards[0].path)?;
    let (parent, stage) = create_stage(output)?;
    let paths = PackPaths {
        stage: &stage,
        output,
        parent: &parent,
    };
    let result = build_and_publish(manifest, &shards, &layout, options, paths);
    if result.is_err() {
        let _ = fs::remove_dir_all(&stage);
    }
    let lossy = result?;
    Ok(json!({
        "prepared": true, "format": "native-gguf", "source_shards": shards.len(),
        "lossy_conversions": lossy, "gpu_validated": false
    }))
}

fn check_request(options: &Options, output: &Path) -> Result<()> {
    if options.compat_bf16 && options.base.is_some() {
        return Err("--compat-bf16 cannot reuse --base dense weights".into());
    }
    if output.exists() || output.is_symlink() {
        return Err("native pack output already exists; choose a new versioned directory".into());
    }
    Ok(())
}

/// Create the private staging directory next to `output`; returns the parent and the stage.
fn create_stage(output: &Path) -> Result<(PathBuf, PathBuf)> {
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let name = output
        .file_name()
        .ok_or("native pack output has no filename")?;
    let mut stage_name = std::ffi::OsString::from(".");
    stage_name.push(name);
    stage_name.push(format!(".native-pack-{}.tmp", std::process::id()));
    let stage = parent.join(stage_name);
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(&stage)?;
    Ok((parent.to_owned(), stage))
}

/// Where a pack is built and published: the stage directory, the final `output` and the parent holding both.
#[derive(Clone, Copy)]
struct PackPaths<'a> {
    stage: &'a Path,
    output: &'a Path,
    parent: &'a Path,
}

/// Write every pack file into the stage, then publish it as `output`; returns whether a conversion was lossy.
fn build_and_publish(
    manifest: &model::Manifest,
    shards: &[Shard],
    layout: &Layout,
    options: &Options,
    paths: PackPaths<'_>,
) -> Result<bool> {
    let stage = paths.stage;
    let lossy = write_stage_files(shards, layout, options, stage)?;
    write_source_json(manifest, stage, lossy)?;
    crate::native_model::write_receipt(manifest, stage)?;
    File::open(stage)?.sync_all()?;
    publish_stage(stage, paths.output, paths.parent)?;
    Ok(lossy)
}

fn write_source_json(manifest: &model::Manifest, stage: &Path, lossy: bool) -> Result<()> {
    let sources = manifest
        .files
        .iter()
        .map(|f| json!({"name":f.name,"size":f.size,"sha256":f.sha256}))
        .collect::<Vec<_>>();
    write(
        stage.join("source.json"),
        &serde_json::to_vec_pretty(
            &json!({"schema":1,"kind":"native-gguf","source_shards":sources,"lossy_conversions":lossy}),
        )?,
    )
}

fn publish_stage(stage: &Path, output: &Path, parent: &Path) -> Result<()> {
    if output.exists() || output.is_symlink() {
        return Err("native pack destination appeared during preparation".into());
    }
    crate::immutable_directory::publish(stage, output)?;
    File::open(parent)?.sync_all()?;
    Ok(())
}

/// The weights, tokenizer, expert layout and conversion record of a pack; returns whether a conversion was lossy.
fn write_stage_files(
    shards: &[Shard],
    layout: &Layout,
    options: &Options,
    stage: &Path,
) -> Result<bool> {
    match &options.base {
        Some(base) => base_files(shards, stage, base)?,
        None => dense_files(shards, stage, options)?,
    }
    write_tokenizer(shards, options, stage)?;
    write(stage.join("native_experts.txt"), layout.text.as_bytes())?;
    if options.experts_bin {
        write_experts_bin(shards, layout, stage)?;
    }
    conversions_inexact(stage)
}

/// The tokenizer assets, copied from the base pack when it has them, else extracted from the first shard.
fn write_tokenizer(shards: &[Shard], options: &Options, stage: &Path) -> Result<()> {
    let base_tokenizer = options
        .base
        .as_ref()
        .map(|b| b.join("tokenizer"))
        .filter(|t| t.join("vocab.json").is_file() && t.join("chat_template.jinja").is_file());
    let tokenizer_dir = match base_tokenizer {
        Some(base_tokenizer) => copy_directory(&base_tokenizer, &stage.join("tokenizer"))?,
        None => tokenizer_assets::extract(&shards[0].path, stage)?,
    };
    tokenizer::Tokenizer::from_assets(&tokenizer_dir)?;
    Ok(())
}
