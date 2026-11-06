//! `tools/embd_bf16_pack.py` and `tools/ple_fp8_pack.py`: one-tensor GGUFs whose payload is copied byte for byte out
//! of the checkpoint's safetensors files (nothing decoded or rounded), published atomically via a `.part` file.
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use serde_json::Value;

use crate::{
    Result,
    gguf_write::{kv_f32, kv_string, one_tensor_header},
    safetensors,
};

const GGML_TYPE_BF16: u32 = 30;
const GGML_TYPE_I8: u32 = 24;
const CHUNK: u64 = 64 << 20;

fn weight_map(model: &Path) -> Result<serde_json::Map<String, Value>> {
    let index: Value =
        serde_json::from_slice(&fs::read(model.join("model.safetensors.index.json"))?)?;
    index["weight_map"]
        .as_object()
        .cloned()
        .ok_or_else(|| "model.safetensors.index.json has no weight_map".into())
}

fn shard_file(model: &Path, map: &serde_json::Map<String, Value>, name: &str) -> Result<PathBuf> {
    let file = map[name]
        .as_str()
        .ok_or("weight_map entries must be file names")?;
    Ok(model.join(file))
}

fn part_path(out: &Path) -> PathBuf {
    let mut name = out.as_os_str().to_owned();
    name.push(".part");
    PathBuf::from(name)
}

fn copy_range(source: &Path, offset: u64, length: u64, out: &mut impl Write) -> Result<()> {
    let mut file = File::open(source)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut left = length;
    let mut buffer = vec![0u8; CHUNK.min(length.max(1)) as usize];
    while left > 0 {
        let n = left.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..n])
            .map_err(|_| format!("short read in {}", source.display()))?;
        out.write_all(&buffer[..n])?;
        left -= n as u64;
    }
    Ok(())
}

fn publish(part: &Path, out: &Path, expected: u64) -> Result<()> {
    if fs::metadata(part)?.len() != expected {
        return Err(format!(
            "size check failed: {} != {expected}",
            fs::metadata(part)?.len()
        )
        .into());
    }
    fs::rename(part, out)?;
    Ok(())
}

type WeightMap = serde_json::Map<String, Value>;

fn model_source(model: &Path) -> &str {
    model
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
}

/// Writes `head` and then the payload (`copy`) to the `.part` file and publishes it when it is `head + payload` long.
fn write_published(
    out: &Path,
    head: &[u8],
    payload: u64,
    copy: impl FnOnce(&mut File) -> Result<()>,
) -> Result<()> {
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let part = part_path(out);
    {
        let mut writer = File::create(&part)?;
        writer.write_all(head)?;
        copy(&mut writer)?;
        writer.sync_all()?;
    }
    publish(&part, out, head.len() as u64 + payload)
}

/// The name of the one text embedding tensor of the checkpoint.
fn embd_tensor_name(model: &Path, map: &WeightMap) -> Result<String> {
    let names: Vec<&String> = map
        .keys()
        .filter(|n| {
            n.ends_with("embed_tokens.weight") && !n.contains("visual") && !n.contains("mtp")
        })
        .collect();
    if names.len() != 1 {
        return Err(format!(
            "expected one text embed_tokens.weight in {}, found {names:?}",
            model.display()
        )
        .into());
    }
    Ok(names[0].clone())
}

/// `embd_bf16_pack.py`: `token_embd.weight` `[n_embd, n_vocab]` BF16 as shipped.
pub fn embd_bf16_pack(model: &Path, out: &Path) -> Result<String> {
    let map = weight_map(model)?;
    let name = &embd_tensor_name(model, &map)?;
    let shard = shard_file(model, &map, name)?;
    let (header, base) = safetensors::header(&shard)?;
    let t = safetensors::tensor(&header, name)?;
    if t.dtype != "BF16" || t.shape.len() != 2 {
        return Err(format!("{name} is {} {:?}, not a 2-D BF16 tensor", t.dtype, t.shape).into());
    }
    let (vocab, dim) = (t.shape[0], t.shape[1]);
    let n = vocab * dim * 2;
    if t.end - t.start != n {
        return Err(format!("{name}: data size does not match its shape").into());
    }
    let kvs = [
        kv_string("general.architecture", "strata-embd"),
        kv_string("general.name", "token embedding, BF16 as shipped"),
        kv_string("strata.embd.source", model_source(model)),
    ];
    let head = one_tensor_header(&kvs, "token_embd.weight", [dim, vocab], GGML_TYPE_BF16);
    write_published(out, &head, n, |writer| copy_range(&shard, base + t.start, n, writer))?;
    Ok(format!(
        "{name}: {vocab} x {dim} BF16; wrote {} (header {} B)",
        out.display(),
        head.len()
    ))
}

fn shard_number(name: &str) -> Result<u64> {
    name.rsplit(".shard_")
        .next()
        .and_then(|rest| rest.split('.').next())
        .and_then(|n| n.parse::<u64>().ok())
        .ok_or_else(|| format!("{name}: cannot read the shard number").into())
}

/// The numbered n-gram shard tensors and the name of the weight_scale tensor.
fn ple_shard_names(model: &Path, map: &WeightMap) -> Result<(std::collections::BTreeMap<u64, String>, String)> {
    let mut shards = std::collections::BTreeMap::new();
    let mut scale_name = None;
    for name in map.keys() {
        if name.contains(".ngram_embedding.shard_") && name.ends_with(".weight") {
            shards.insert(shard_number(name)?, name.clone());
        } else if name.ends_with(".ngram_embedding.weight_scale") {
            scale_name = Some(name.clone());
        }
    }
    let scale_name = scale_name.filter(|_| !shards.is_empty()).ok_or_else(|| {
        format!(
            "no ngram_embedding shards / weight_scale in {}",
            model.display()
        )
    })?;
    if !shards.keys().copied().eq(0..shards.len() as u64) {
        return Err(format!(
            "the n-gram shards are not numbered 0..{} without gaps",
            shards.len() - 1
        )
        .into());
    }
    Ok((shards, scale_name))
}

/// The BF16 scalar `weight_scale` as f32.
fn ple_scale(model: &Path, map: &WeightMap, scale_name: &str) -> Result<f32> {
    let scale_file = shard_file(model, map, scale_name)?;
    let (header, base) = safetensors::header(&scale_file)?;
    let t = safetensors::tensor(&header, scale_name)?;
    if t.dtype != "BF16" || !(t.shape == [1] || t.shape.is_empty()) {
        return Err(format!("unexpected weight_scale: {} {:?}", t.dtype, t.shape).into());
    }
    let mut bits = [0u8; 2];
    let mut f = File::open(&scale_file)?;
    f.seek(SeekFrom::Start(base + t.start))?;
    f.read_exact(&mut bits)?;
    Ok(f32::from_bits(u32::from(u16::from_le_bytes(bits)) << 16))
}

/// The shards as (file, data offset, bytes), the total rows and the common width.
type PleParts = (Vec<(PathBuf, u64, u64)>, u64, u64);

/// Every shard as (file, data offset, bytes), with the total rows and the common width.
fn ple_parts(
    model: &Path,
    map: &WeightMap,
    shards: &std::collections::BTreeMap<u64, String>,
) -> Result<PleParts> {
    let (mut parts, mut rows, mut dim) = (Vec::new(), 0u64, None);
    for name in shards.values() {
        let file = shard_file(model, map, name)?;
        let (header, base) = safetensors::header(&file)?;
        let t = safetensors::tensor(&header, name)?;
        if t.dtype != "F8_E4M3" || t.shape.len() != 2 {
            return Err(format!(
                "{name} is {} {:?}, not a 2-D F8_E4M3 tensor",
                t.dtype, t.shape
            )
            .into());
        }
        let width = *dim.get_or_insert(t.shape[1]);
        if t.shape[1] != width || t.end - t.start != t.shape[0] * width {
            return Err(format!("{name}: inconsistent shape {:?}", t.shape).into());
        }
        parts.push((file, base + t.start, t.shape[0] * width));
        rows += t.shape[0];
    }
    Ok((parts, rows, dim.unwrap_or(0)))
}

fn ple_header(model: &Path, scale: f32, shape: [u64; 2]) -> Vec<u8> {
    let kvs = [
        kv_string("general.architecture", "strata-ple"),
        kv_string("general.name", "PLE n-gram table, FP8 E4M3 as shipped"),
        kv_string("strata.ple.format", "f8_e4m3"),
        kv_f32("strata.ple.scale", scale),
        kv_string("strata.ple.source", model_source(model)),
    ];
    one_tensor_header(&kvs, "per_layer_token_embd.weight", shape, GGML_TYPE_I8)
}

/// `ple_fp8_pack.py`: `per_layer_token_embd.weight` `[dim, rows]` as I8 holding the FP8 E4M3 bytes, with
/// `strata.ple.format` and the BF16 `weight_scale` as an F32 KV.
pub fn ple_fp8_pack(model: &Path, out: &Path) -> Result<String> {
    let map = weight_map(model)?;
    let (shards, scale_name) = ple_shard_names(model, &map)?;
    let scale = ple_scale(model, &map, &scale_name)?;
    let (parts, rows, dim) = ple_parts(model, &map, &shards)?;
    let head = ple_header(model, scale, [dim, rows]);
    write_published(out, &head, rows * dim, |writer| {
        for (file, offset, n) in &parts {
            copy_range(file, *offset, *n, writer)?;
        }
        Ok(())
    })?;
    Ok(format!(
        "{} shards, {rows} rows x {dim} FP8; wrote {} (header {} B)",
        parts.len(),
        out.display(),
        head.len()
    ))
}
