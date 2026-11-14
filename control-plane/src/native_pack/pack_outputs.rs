//! The pack files that are not dense tensors: `experts.bin` with its source sidecar, the index rebuilt from a `--base`
//! pack, the tokenizer asset copy and the check whether any recorded conversion rounded a weight.

use super::{
    BTreeMap, Digest, File, FileRun, Layout, Path, PathBuf, Read, Result, Seek, SeekFrom, Sha256, Shard, Write, align,
    fs, gguf, json, kind_name, model, same_bytes, shards, write, write_conversions, write_index,
};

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
    // `iq_pack.py` `hadamard_spec` (Strata 0.1.50) packs `prism.hadamard.*` experts (stored in a block-Hadamard-rotated
    // basis) with a `hadamard.txt` and a v5 `native_experts.txt` so that an engine which cannot rotate refuses them.
    // This packer writes neither, and a folded weight run on unrotated activations computes plausible garbage:
    // refuse the model.
    if let Some((key, _)) = gguf::metadata_entries(source)?
        .into_iter()
        .find(|(key, _)| key.starts_with("prism.hadamard."))
    {
        return Err(format!(
            concat!(
                "{}: Hadamard-folded experts need the hadamard.txt of tools/iq_pack.py (Strata 0.1.50), ",
                "which this packer does not write"
            ),
            key
        )
        .into());
    }
    Ok(())
}

pub(super) fn copy_directory(from: &Path, to: &Path) -> Result<PathBuf> {
    fs::create_dir(to)?;
    for entry in fs::read_dir(from)? {
        copy_regular_file(&entry?, to)?;
    }
    File::open(to)?.sync_all()?;
    Ok(to.to_owned())
}

/// Copy one regular file of the base tokenizer into `to` and flush it.
fn copy_regular_file(entry: &fs::DirEntry, to: &Path) -> Result<()> {
    let kind = entry.file_type()?;
    if !kind.is_file() || kind.is_symlink() {
        return Err("base pack tokenizer must contain regular files only".into());
    }
    fs::copy(entry.path(), to.join(entry.file_name()))?;
    File::open(to.join(entry.file_name()))?.sync_all()?;
    Ok(())
}

/// `experts.bin`: per layer, `n_expert` blobs of `[gate row | up row | down row]`, the raw GGUF slices, plus the
/// `experts.bin.src.json` sidecar naming what it was cut from (shards, size, hash of `native_experts.txt`).
pub(super) fn write_experts_bin(shards: &[Shard], layout: &Layout, output: &Path) -> Result<()> {
    copy_expert_blobs(shards, layout, output)?;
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

/// Write `experts.bin`: the raw gate, up and down slice of every expert of every layer, in layer order.
fn copy_expert_blobs(shards: &[Shard], layout: &Layout, output: &Path) -> Result<()> {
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
                read_slice(&mut files[*shard], at, &mut buffer)?;
                out.write_all(&buffer)?;
            }
        }
    }
    finish_experts_bin(out)
}

fn finish_experts_bin(mut out: std::io::BufWriter<File>) -> Result<()> {
    out.flush()?;
    out.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    Ok(())
}

fn read_slice(file: &mut File, at: u64, buffer: &mut [u8]) -> Result<()> {
    file.seek(SeekFrom::Start(at))?;
    file.read_exact(buffer)?;
    Ok(())
}

type Named<'a> = BTreeMap<&'a str, &'a gguf::TensorInfo>;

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
    let base_source = base_shard_one(base)?;
    let base_index = gguf::tensor_index(&base_source)?;
    let mut rebuild = rebuild_from_base(shards, base, &base_source, &base_index)?;
    let pool = rebuild.assign_pool_offsets()?;
    write_index(output, shards, pool, &rebuild.lines())?;
    write_base_outputs(output, base, &rebuild.extra)
}

/// The base pack's shard 1, named by its `manifest.json`.
fn base_shard_one(base: &Path) -> Result<PathBuf> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(base.join("manifest.json"))?)?;
    Ok(manifest["source"]["shard1"]
        .as_str()
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .ok_or("cannot find the base pack's shard 1 from its manifest.json")?)
}

/// Walk the base index and build the rows of the new pack and the blobs of its `extra.bin`.
fn rebuild_from_base(
    shards: &[Shard],
    base: &Path,
    base_source: &Path,
    base_index: &gguf::TensorIndex,
) -> Result<Rebuild> {
    let new: Named = shards
        .iter()
        .flat_map(|s| s.index.tensors.iter())
        .map(|t| (t.name.as_str(), t))
        .collect();
    let old: Named = base_index
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();
    let rows = base_index_rows(base)?;
    let mut rebuild = Rebuild {
        new_start: shards[0].index.summary.data_start,
        old_start: base_index.summary.data_start,
        new_file: File::open(&shards[0].path)?,
        old_file: File::open(base_source)?,
        extra: Vec::new(),
        rows: Vec::new(),
    };
    for fields in &rows {
        rebuild.add_row(fields, &new, &old)?;
    }
    Ok(rebuild)
}

/// `extra.bin`, the linked (or copied) `dense.bin` of the base and the `conversions.json` of a `--base` pack.
fn write_base_outputs(output: &Path, base: &Path, extra: &[Vec<u8>]) -> Result<()> {
    write_extra_bin(output, extra)?;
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

/// The rows of the base pack's `index.txt` (a repeated name replaces its earlier row, in place).
fn base_index_rows(base: &Path) -> Result<Vec<Vec<String>>> {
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
    Ok(rows)
}

/// The new pack's rows and `extra.bin` blobs while the base index is walked.
struct Rebuild {
    new_start: u64,
    old_start: u64,
    new_file: File,
    old_file: File,
    extra: Vec<Vec<u8>>,
    rows: Vec<Vec<String>>,
}

impl Rebuild {
    fn add_row(&mut self, fields: &[String], new: &Named, old: &Named) -> Result<()> {
        let name = fields[0].as_str();
        let (Some(t), Some(bt)) = (new.get(name), old.get(name)) else {
            return Err(format!("tensor {name} missing from one of the models").into());
        };
        let new_float = matches!(t.kind, 0 | 1 | 30);
        let old_float = matches!(bt.kind, 0 | 1 | 30);
        if new_float && old_float {
            self.reuse_float(name, fields, t, bt)
        } else if new_float {
            self.move_to_extra(name, fields, t)
        } else {
            self.rows.push(native_row(name, fields));
            Ok(())
        }
    }

    /// A float tensor in both models must be byte-identical: the row of the base pack is kept.
    fn reuse_float(
        &mut self,
        name: &str,
        fields: &[String],
        t: &gguf::TensorInfo,
        bt: &gguf::TensorInfo,
    ) -> Result<()> {
        if t.kind != bt.kind
            || t.dimensions != bt.dimensions
            || !same_bytes(
                FileRun {
                    file: &mut self.new_file,
                    offset: self.new_start + t.offset,
                    len: t.bytes,
                },
                FileRun {
                    file: &mut self.old_file,
                    offset: self.old_start + bt.offset,
                    len: bt.bytes,
                },
            )?
        {
            return Err(format!(
                "float tensor {name} differs from the base model; this pack cannot reuse its dense.bin"
            )
            .into());
        }
        self.rows.push(fields.to_vec());
        Ok(())
    }

    /// A tensor that is float here but quantized in the base goes to `extra.bin`.
    fn move_to_extra(&mut self, name: &str, fields: &[String], t: &gguf::TensorInfo) -> Result<()> {
        if t.kind != 30 {
            return Err(format!("unexpected float type {} for {name}", kind_name(t.kind)).into());
        }
        let offset: usize = self
            .extra
            .iter()
            .map(|b| b.len() + (64 - b.len() % 64) % 64)
            .sum();
        let mut bytes = vec![0u8; t.bytes as usize];
        self.new_file
            .seek(SeekFrom::Start(self.new_start + t.offset))?;
        self.new_file.read_exact(&mut bytes)?;
        self.extra.push(bytes);
        self.rows.push(extra_row(name, fields, offset, t.bytes));
        Ok(())
    }

    /// Give every row its pool offset (column 5); returns the pool size.
    fn assign_pool_offsets(&mut self) -> Result<u64> {
        let mut pool = 0u64;
        for row in &mut self.rows {
            row[5] = pool.to_string();
            pool += align(row[6].parse::<u64>()?)?;
        }
        Ok(pool)
    }

    fn lines(&self) -> Vec<String> {
        self.rows.iter().map(|r| r.join(" ") + "\n").collect()
    }
}

/// A float tensor kept in `extra.bin` at `offset`.
fn extra_row(name: &str, fields: &[String], offset: usize, bytes: u64) -> Vec<String> {
    let mut row = vec![
        name.to_owned(),
        "3".into(),
        "4".into(),
        offset.to_string(),
        bytes.to_string(),
        "0".into(),
        bytes.to_string(),
        fields[7].clone(),
        fields[8].clone(),
    ];
    row.extend(std::iter::repeat_n("0".to_owned(), 10));
    row
}

/// A quantized tensor served natively from the GGUF: no dense bytes.
fn native_row(name: &str, fields: &[String]) -> Vec<String> {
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
    row
}

fn write_extra_bin(output: &Path, extra: &[Vec<u8>]) -> Result<()> {
    let mut extra_file = File::create(output.join("extra.bin"))?;
    for bytes in extra {
        extra_file.write_all(bytes)?;
        extra_file.write_all(&vec![0u8; (64 - bytes.len() % 64) % 64])?;
    }
    extra_file.sync_all()?;
    Ok(())
}
