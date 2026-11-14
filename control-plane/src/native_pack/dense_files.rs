//! The standalone pack's `dense.bin`, `index.txt` and `conversions.json`: walks every non-expert tensor of the shards,
//! converts or copies those the engine reads from the pack and leaves quantized ones to be served from the GGUF.

use super::{
    Converted, File, Options, Path, PathBuf, Record, Result, Shard, SourceTensor, Write, align, convert_tensor, expert,
    form, gguf, gguf_f32_stream, json, kind_name, native_ple_key,
};

/// `tools/iq_pack.py::index_standalone`: every non-expert tensor of the model. Floats the engine reads from the pack
/// go into `dense.bin` in the form it reads them; quantized ones are served natively from the GGUF.
pub(super) fn dense_files(shards: &[Shard], output: &Path, options: &Options) -> Result<()> {
    let mut dense = Dense {
        options,
        file: File::create(output.join("dense.bin"))?,
        at: 0,
        pool: 0,
        rows: Vec::new(),
        records: Vec::new(),
        compat_entries: Vec::new(),
    };
    for shard in shards {
        dense.add_shard(shard)?;
    }
    dense.file.sync_all()?;
    write_index(output, shards, dense.pool, &dense.rows)?;
    write_conversions(output, &conversions_value(shards, &dense.records, options))?;
    if options.compat_bf16 {
        write(
            output.join("compat-bf16.json"),
            &serde_json::to_vec_pretty(&json!({
                "source": shards[0].path.to_str().unwrap_or_default(),
                "rounding": "nearest-even", "tensors": dense.compat_entries}))?,
        )?;
    }
    Ok(())
}

/// The `dense.bin` being written and the index rows, conversion records and compat entries that go with it.
struct Dense<'a> {
    options: &'a Options,
    file: File,
    at: u64,
    pool: u64,
    rows: Vec<String>,
    records: Vec<Record>,
    compat_entries: Vec<serde_json::Value>,
}

impl Dense<'_> {
    fn add_shard(&mut self, shard: &Shard) -> Result<()> {
        let mut input = File::open(&shard.path)?;
        let shard_name = shard.path.file_name().unwrap().to_str().unwrap();
        for tensor in &shard.index.tensors {
            if expert(&tensor.name) || tensor.name == "per_layer_token_embd.weight" {
                continue;
            }
            self.add_tensor(&mut input, shard, shard_name, tensor)?;
        }
        Ok(())
    }

    fn add_tensor(
        &mut self,
        input: &mut File,
        shard: &Shard,
        shard_name: &str,
        tensor: &gguf::TensorInfo,
    ) -> Result<()> {
        let (ne0, ne1) = matrix_dims(tensor)?;
        let required = form(&tensor.name);
        if serves_natively(tensor, required) {
            self.rows.push(format!(
                "{} 0 0 0 0 {} 0 {ne0} {ne1} 8 0 32 0 0 0 0 0 0 0\n",
                tensor.name, self.pool
            ));
            return Ok(());
        }
        let target = required.unwrap_or(tensor.kind);
        let (index_kind, written, dst) = if target == tensor.kind {
            copy_verbatim(input, shard, tensor, &mut self.file)?
        } else {
            self.convert(input, SourceTensor { shard, tensor }, shard_name, target)?
        };
        self.rows.push(format!(
            "{} 0 {index_kind} {} {written} {} {dst} {ne0} {ne1} 0 0 1 0 0 0 0 0 0 0\n",
            tensor.name, self.at, self.pool
        ));
        self.pad_and_advance(written, dst)
    }

    /// Pad the tensor to 64 bytes in `dense.bin` and move the file and pool offsets past it.
    fn pad_and_advance(&mut self, written: u64, dst: u64) -> Result<()> {
        let padded = align(written)?;
        self.file
            .write_all(&[0u8; 64][..(padded - written) as usize])?;
        self.at = self
            .at
            .checked_add(padded)
            .ok_or("dense file offset overflow")?;
        self.pool = self
            .pool
            .checked_add(align(dst)?)
            .ok_or("dense pool overflow")?;
        Ok(())
    }

    /// Convert one tensor into `dense.bin`; returns `(index kind, bytes written, destination bytes)`.
    fn convert(
        &mut self,
        input: &mut File,
        source: SourceTensor<'_>,
        shard_name: &str,
        target: u32,
    ) -> Result<(u32, u64, u64)> {
        let tensor = source.tensor;
        let converted = convert_tensor(
            input,
            source,
            target,
            self.options.compat_bf16,
            &mut self.file,
        )?;
        let shape = (converted.index_kind, converted.written, converted.dst);
        self.note_conversion(shard_name, tensor, target, converted);
        Ok(shape)
    }

    /// Record the conversion in `conversions.json` (and in `compat-bf16.json` when it used `--compat-bf16`).
    fn note_conversion(
        &mut self,
        shard_name: &str,
        tensor: &gguf::TensorInfo,
        target: u32,
        converted: Converted,
    ) {
        let (method, exact, max_abs_err) = converted.record.clone().unwrap();
        if method.contains("--compat-bf16") {
            self.compat_entries.push(json!({"name":tensor.name,
                "source_type":kind_name(tensor.kind), "bytes":converted.written}));
        }
        self.records.push(Record {
            name: tensor.name.clone(),
            shard: shard_name.to_owned(),
            src_type: kind_name(tensor.kind),
            dst_type: kind_name(target),
            method,
            exact,
            max_abs_err,
            source_sha256: converted.source_sha256,
        });
    }
}

/// The two dimensions of a dense tensor (the second is 0 for a vector).
fn matrix_dims(tensor: &gguf::TensorInfo) -> Result<(u64, u64)> {
    if tensor.dimensions.len() > 2 {
        return Err("dense pack index accepts at most two dimensions".into());
    }
    Ok((
        tensor.dimensions[0],
        tensor.dimensions.get(1).copied().unwrap_or(0),
    ))
}

/// A quantized tensor with no required form (and the native PLE key) is served from the GGUF, not packed.
fn serves_natively(tensor: &gguf::TensorInfo, required: Option<u32>) -> bool {
    let float = matches!(tensor.kind, 0 | 1 | 30);
    !float
        && (required.is_none()
            || (tensor.name == "blk.1.ple_key.weight" && native_ple_key(tensor.kind)))
}

/// Stored as the engine reads it (or an unlisted float): copied verbatim.
fn copy_verbatim(
    input: &mut File,
    shard: &Shard,
    tensor: &gguf::TensorInfo,
    dense: &mut File,
) -> Result<(u32, u64, u64)> {
    let mut written = 0u64;
    gguf_f32_stream::visit(
        input,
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
    Ok((kind, written, written))
}

/// The `conversions.json` value of a standalone pack.
fn conversions_value(shards: &[Shard], records: &[Record], options: &Options) -> serde_json::Value {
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
    json!({"schema":1,"tool":"strata-next","compat_bf16":options.compat_bf16,
        "source_shards":sources,"tensors":tensors})
}

pub(super) fn write_index(
    output: &Path,
    shards: &[Shard],
    pool: u64,
    rows: &[String],
) -> Result<()> {
    let source = shards[0].path.file_name().unwrap().to_str().unwrap();
    let text = format!(
        concat!(
            "# strata pack index v3 -- generated by strata-next (native experts) from {}\n",
            "# align 64 pool {} tensors {}\n{}"
        ),
        source,
        pool,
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
