//! Moved out of the parent module by STRA-338: fn dense_files, fn write_index, fn write_conversions, fn write, fn prepare, fn prepare_with.

#[allow(unused_imports)]
use super::*;

/// `tools/iq_pack.py::index_standalone`: every non-expert tensor of the model. Floats the engine reads from the pack
/// go into `dense.bin` in the form it reads them; quantized ones are served natively from the GGUF.
pub(super) fn dense_files(shards: &[Shard], output: &Path, options: &Options) -> Result<()> {
    let mut dense = File::create(output.join("dense.bin"))?;
    let mut at = 0u64;
    let mut pool = 0u64;
    let mut rows = Vec::new();
    let mut records = Vec::new();
    let mut compat_entries = Vec::new();
    for shard in shards {
        let mut input = File::open(&shard.path)?;
        let shard_name = shard.path.file_name().unwrap().to_str().unwrap();
        for tensor in &shard.index.tensors {
            if expert(&tensor.name) || tensor.name == "per_layer_token_embd.weight" {
                continue;
            }
            if tensor.dimensions.len() > 2 {
                return Err("dense pack index accepts at most two dimensions".into());
            }
            let ne0 = tensor.dimensions[0];
            let ne1 = tensor.dimensions.get(1).copied().unwrap_or(0);
            let float = matches!(tensor.kind, 0 | 1 | 30);
            let required = form(&tensor.name);
            let native = !float
                && (required.is_none()
                    || (tensor.name == "blk.1.ple_key.weight" && native_ple_key(tensor.kind)));
            if native {
                rows.push(format!(
                    "{} 0 0 0 0 {pool} 0 {ne0} {ne1} 8 0 32 0 0 0 0 0 0 0\n",
                    tensor.name
                ));
                continue;
            }
            let target = required.unwrap_or(tensor.kind);
            let (index_kind, written, dst) = if target == tensor.kind {
                // Stored as the engine reads it (or an unlisted float): copied verbatim.
                let mut written = 0u64;
                gguf_f32_stream::visit(
                    &mut input,
                    shard.index.summary.data_start + tensor.offset,
                    tensor.kind,
                    tensor.bytes,
                    |raw, _| {
                        dense.write_all(raw).map_err(|e| e.to_string())?;
                        written += raw.len() as u64;
                        Ok(())
                    },
                )?;
                let kind = match tensor.kind {
                    0 => 2,
                    1 => 5,
                    _ => 4,
                };
                (kind, written, written)
            } else {
                let converted = convert_tensor(
                    &mut input,
                    shard,
                    tensor,
                    target,
                    options.compat_bf16,
                    &mut dense,
                )?;
                let (method, exact, max_abs_err) = converted.record.clone().unwrap();
                if method.contains("--compat-bf16") {
                    compat_entries.push(json!({"name":tensor.name,
                        "source_type":kind_name(tensor.kind), "bytes":converted.written}));
                }
                records.push(Record {
                    name: tensor.name.clone(),
                    shard: shard_name.to_owned(),
                    src_type: kind_name(tensor.kind),
                    dst_type: kind_name(target),
                    method,
                    exact,
                    max_abs_err,
                    source_sha256: converted.source_sha256,
                });
                (converted.index_kind, converted.written, converted.dst)
            };
            rows.push(format!(
                "{} 0 {index_kind} {at} {written} {pool} {dst} {ne0} {ne1} 0 0 1 0 0 0 0 0 0 0\n",
                tensor.name
            ));
            let padded = align(written)?;
            dense.write_all(&[0u8; 64][..(padded - written) as usize])?;
            at = at.checked_add(padded).ok_or("dense file offset overflow")?;
            pool = pool.checked_add(align(dst)?).ok_or("dense pool overflow")?;
        }
    }
    dense.sync_all()?;
    write_index(output, shards, pool, &rows)?;
    let sources = shards
        .iter()
        .map(|s| {
            json!({"name":s.path.file_name().unwrap().to_str().unwrap(),
                "size":s.index.summary.file_size})
        })
        .collect::<Vec<_>>();
    let tensors = records
        .iter()
        .map(|r| {
            json!({"name":r.name, "shard":r.shard, "src_type":r.src_type, "dst_type":r.dst_type,
                "method":r.method, "exact":r.exact, "max_abs_err":r.max_abs_err,
                "source_sha256":r.source_sha256})
        })
        .collect::<Vec<_>>();
    write_conversions(
        output,
        &json!({"schema":1,"tool":"strata-next","compat_bf16":options.compat_bf16,
            "source_shards":sources,"tensors":tensors}),
    )?;
    if options.compat_bf16 {
        write(
            output.join("compat-bf16.json"),
            &serde_json::to_vec_pretty(&json!({
                "source": shards[0].path.to_str().unwrap_or_default(),
                "rounding": "nearest-even", "tensors": compat_entries}))?,
        )?;
    }
    Ok(())
}

pub(super) fn write_index(
    output: &Path,
    shards: &[Shard],
    pool: u64,
    rows: &[String],
) -> Result<()> {
    let source = shards[0].path.file_name().unwrap().to_str().unwrap();
    let text = format!(
        "# strata pack index v3 -- generated by strata-next (native experts) from {source}\n# align 64 pool {pool} tensors {}\n{}",
        rows.len(),
        rows.concat()
    );
    write(output.join("index.txt"), text.as_bytes())
}

pub(super) fn write_conversions(output: &Path, value: &serde_json::Value) -> Result<()> {
    write(
        output.join("conversions.json"),
        &serde_json::to_vec_pretty(value)?,
    )
}

pub(super) fn write(path: PathBuf, bytes: &[u8]) -> Result<()> {
    let mut file = File::create(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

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
    if options.compat_bf16 && options.base.is_some() {
        return Err("--compat-bf16 cannot reuse --base dense weights".into());
    }
    if output.exists() || output.is_symlink() {
        return Err("native pack output already exists; choose a new versioned directory".into());
    }
    model::verify(manifest, source).await?;
    let shards = shards(manifest, source)?;
    let layout = expert_layout(&shards)?;
    // Validate tokenizer before writing any pack files.
    tokenizer_assets_preflight(&shards[0].path)?;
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
    let mut lossy = false;
    let result = (|| -> Result<()> {
        match &options.base {
            Some(base) => base_files(&shards, &stage, base)?,
            None => dense_files(&shards, &stage, options)?,
        }
        let base_tokenizer = options
            .base
            .as_ref()
            .map(|b| b.join("tokenizer"))
            .filter(|t| t.join("vocab.json").is_file() && t.join("chat_template.jinja").is_file());
        let tokenizer_dir = match base_tokenizer {
            Some(base_tokenizer) => copy_directory(&base_tokenizer, &stage.join("tokenizer"))?,
            None => tokenizer_assets::extract(&shards[0].path, &stage)?,
        };
        tokenizer::Tokenizer::from_assets(&tokenizer_dir)?;
        write(stage.join("native_experts.txt"), layout.text.as_bytes())?;
        if options.experts_bin {
            write_experts_bin(&shards, &layout, &stage)?;
        }
        lossy = conversions_inexact(&stage)?;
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
        )?;
        crate::native_model::write_receipt(manifest, &stage)?;
        File::open(&stage)?.sync_all()?;
        if output.exists() || output.is_symlink() {
            return Err("native pack destination appeared during preparation".into());
        }
        crate::immutable_directory::publish(&stage, output)?;
        File::open(parent)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&stage);
    }
    result?;
    Ok(
        json!({"prepared":true,"format":"native-gguf","source_shards":shards.len(),"lossy_conversions":lossy,"gpu_validated":false}),
    )
}
