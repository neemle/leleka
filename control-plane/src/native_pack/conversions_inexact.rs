//! Moved out of the parent module by STRA-338: fn conversions_inexact, fn primary_shard, fn tokenizer_assets_preflight, fn copy_directory, fn write_experts_bin, fn base_files.

#[allow(unused_imports)]
use super::*;

/// Whether any recorded conversion rounded a weight (`exact: false`).
pub(super) fn conversions_inexact(stage: &Path) -> Result<bool> {
    let value: serde_json::Value =
        serde_json::from_slice(&fs::read(stage.join("conversions.json"))?)?;
    Ok(value["tensors"]
        .as_array()
        .is_some_and(|t| t.iter().any(|r| r["exact"] == false)))
}

pub fn primary_shard(manifest: &model::Manifest, source: &Path) -> Result<PathBuf> {
    Ok(shards(manifest, source)?[0].path.clone())
}

pub(super) fn tokenizer_assets_preflight(source: &Path) -> Result<()> {
    gguf::tokenizer_metadata(source)?;
    // `iq_pack.py` `hadamard_spec` (Strata 0.1.50) packs `prism.hadamard.*` experts (stored in a block-Hadamard-rotated basis)
    // with a `hadamard.txt` and a v5 `native_experts.txt` so that an engine which cannot rotate refuses them. This packer writes
    // neither, and a folded weight run on unrotated activations computes plausible garbage: refuse the model.
    if let Some((key, _)) = gguf::metadata_entries(source)?
        .into_iter()
        .find(|(key, _)| key.starts_with("prism.hadamard."))
    {
        return Err(format!(
            "{key}: Hadamard-folded experts need the hadamard.txt of tools/iq_pack.py (Strata 0.1.50), which this packer does not write"
        )
        .into());
    }
    Ok(())
}

pub(super) fn copy_directory(from: &Path, to: &Path) -> Result<PathBuf> {
    fs::create_dir(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if !kind.is_file() || kind.is_symlink() {
            return Err("base pack tokenizer must contain regular files only".into());
        }
        fs::copy(entry.path(), to.join(entry.file_name()))?;
        File::open(to.join(entry.file_name()))?.sync_all()?;
    }
    File::open(to)?.sync_all()?;
    Ok(to.to_owned())
}

/// `experts.bin`: per layer, `n_expert` blobs of `[gate row | up row | down row]`, the raw GGUF slices, plus the
/// `experts.bin.src.json` sidecar naming what it was cut from (shards, size, hash of `native_experts.txt`).
pub(super) fn write_experts_bin(shards: &[Shard], layout: &Layout, output: &Path) -> Result<()> {
    let mut files = shards
        .iter()
        .map(|s| File::open(&s.path))
        .collect::<std::io::Result<Vec<_>>>()?;
    let mut out =
        std::io::BufWriter::with_capacity(8 << 20, File::create(output.join("experts.bin"))?);
    let mut buffer = Vec::new();
    for roles in &layout.layers {
        for expert in 0..layout.n_expert {
            for (shard, tensor) in roles {
                let per = tensor.bytes / layout.n_expert;
                buffer.resize(per as usize, 0);
                let at = shards[*shard].index.summary.data_start + tensor.offset + expert * per;
                files[*shard].seek(SeekFrom::Start(at))?;
                files[*shard].read_exact(&mut buffer)?;
                out.write_all(&buffer)?;
            }
        }
    }
    out.flush()?;
    out.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    let sidecar = json!({
        "schema": 1,
        "shards": shards.iter().map(|s| json!({"name": s.path.file_name().unwrap().to_str().unwrap(),
            "size": s.index.summary.file_size})).collect::<Vec<_>>(),
        "native_experts_sha256": hex::encode(Sha256::digest(layout.text.as_bytes())),
        "bytes": layout.total,
    });
    write(
        output.join("experts.bin.src.json"),
        &serde_json::to_vec_pretty(&sidecar)?,
    )
}

/// `tools/iq_pack.py::index_from_base`: the float tensors come from the base pack's `dense.bin` (byte-identical in
/// this model, checked), tensors that are float here but quantized there go to `extra.bin`, quantized ones are
/// served natively. Rows follow the base index.
pub(super) fn base_files(shards: &[Shard], output: &Path, base: &Path) -> Result<()> {
    if shards.iter().skip(1).any(|s| {
        s.index
            .tensors
            .iter()
            .any(|t| t.name != "per_layer_token_embd.weight")
    }) {
        return Err("--base needs a model whose tensors are all in shard 1".into());
    }
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(base.join("manifest.json"))?)?;
    let base_source = manifest["source"]["shard1"]
        .as_str()
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .ok_or("cannot find the base pack's shard 1 from its manifest.json")?;
    let base_index = gguf::tensor_index(&base_source)?;
    let new: BTreeMap<&str, &gguf::TensorInfo> = shards
        .iter()
        .flat_map(|s| s.index.tensors.iter())
        .map(|t| (t.name.as_str(), t))
        .collect();
    let old: BTreeMap<&str, &gguf::TensorInfo> = base_index
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut positions: BTreeMap<String, usize> = BTreeMap::new();
    for line in fs::read_to_string(base.join("index.txt"))?.lines() {
        if line.starts_with('#') {
            continue;
        }
        let fields = line
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        if fields.len() < 9 {
            return Err("base pack index row is too short".into());
        }
        match positions.get(&fields[0]) {
            Some(&at) => rows[at] = fields,
            None => {
                positions.insert(fields[0].clone(), rows.len());
                rows.push(fields);
            }
        }
    }
    let mut new_file = File::open(&shards[0].path)?;
    let mut old_file = File::open(&base_source)?;
    let mut extra: Vec<Vec<u8>> = Vec::new();
    let mut new_rows = Vec::new();
    for fields in &rows {
        let name = fields[0].as_str();
        let (Some(t), Some(bt)) = (new.get(name), old.get(name)) else {
            return Err(format!("tensor {name} missing from one of the models").into());
        };
        let new_float = matches!(t.kind, 0 | 1 | 30);
        let old_float = matches!(bt.kind, 0 | 1 | 30);
        if new_float && old_float {
            if t.kind != bt.kind
                || t.dimensions != bt.dimensions
                || !same_bytes(
                    &mut new_file,
                    shards[0].index.summary.data_start + t.offset,
                    &mut old_file,
                    base_index.summary.data_start + bt.offset,
                    t.bytes,
                    bt.bytes,
                )?
            {
                return Err(format!(
                    "float tensor {name} differs from the base model; this pack cannot reuse its dense.bin"
                )
                .into());
            }
            new_rows.push(fields.clone());
        } else if new_float {
            if t.kind != 30 {
                return Err(
                    format!("unexpected float type {} for {name}", kind_name(t.kind)).into(),
                );
            }
            let offset: usize = extra
                .iter()
                .map(|b| b.len() + (64 - b.len() % 64) % 64)
                .sum();
            let mut bytes = vec![0u8; t.bytes as usize];
            new_file.seek(SeekFrom::Start(
                shards[0].index.summary.data_start + t.offset,
            ))?;
            new_file.read_exact(&mut bytes)?;
            extra.push(bytes);
            let mut row = vec![
                name.to_owned(),
                "3".into(),
                "4".into(),
                offset.to_string(),
                t.bytes.to_string(),
                "0".into(),
                t.bytes.to_string(),
                fields[7].clone(),
                fields[8].clone(),
            ];
            row.extend(std::iter::repeat_n("0".to_owned(), 10));
            new_rows.push(row);
        } else {
            let mut row = vec![
                name.to_owned(),
                fields[1].clone(),
                "0".into(),
                "0".into(),
                "0".into(),
                "0".into(),
                "0".into(),
                fields[7].clone(),
                fields[8].clone(),
                "8".into(),
                "0".into(),
                "32".into(),
            ];
            row.extend(std::iter::repeat_n("0".to_owned(), 7));
            new_rows.push(row);
        }
    }
    let mut pool = 0u64;
    let mut lines = Vec::new();
    for row in &mut new_rows {
        row[5] = pool.to_string();
        pool += align(row[6].parse::<u64>()?)?;
        lines.push(row.join(" ") + "\n");
    }
    write_index(output, shards, pool, &lines)?;
    let mut extra_file = File::create(output.join("extra.bin"))?;
    for bytes in &extra {
        extra_file.write_all(bytes)?;
        extra_file.write_all(&vec![0u8; (64 - bytes.len() % 64) % 64])?;
    }
    extra_file.sync_all()?;
    let dense = output.join("dense.bin");
    if fs::hard_link(base.join("dense.bin"), &dense).is_err() {
        fs::copy(base.join("dense.bin"), &dense)?;
    }
    write_conversions(
        output,
        &json!({"schema":1,"tool":"strata-next","compat_bf16":false,
            "base":base.to_str().unwrap_or_default(),"tensors":[]}),
    )
}
