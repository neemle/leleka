//! Native GGUF serving-pack preparation. Quantized tensors remain in source
//! shards; only exact float conversions are accepted. No runtime Python.
use std::{
    collections::{BTreeMap, HashSet},
    error::Error,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};

use serde_json::json;
use sha2::{Digest, Sha256};

use crate::{gguf, gguf_f32_stream, kar_codec, model, tokenizer, tokenizer_assets};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Shard {
    path: PathBuf,
    index: gguf::TensorIndex,
}

fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

fn align(bytes: u64) -> Result<u64> {
    Ok(bytes.checked_add(63).ok_or("native pack size overflow")? / 64 * 64)
}

fn form(name: &str) -> Option<u32> {
    let name = if let Some(rest) = name.strip_prefix("blk.") {
        rest.split_once('.').map_or(name, |(_, suffix)| suffix)
    } else {
        name
    };
    match name {
        "ffn_gate_inp.weight"
        | "ffn_gate_inp_shexp.weight"
        | "hc_attn_down.weight"
        | "hc_attn_up.weight"
        | "hc_attn_inject.weight"
        | "hc_ffn_down.weight"
        | "hc_ffn_up.weight"
        | "hc_ffn_inject.weight"
        | "output_hc_down.weight"
        | "output_hc_up.weight"
        | "indexer.k_proj.weight"
        | "indexer.q_proj.weight"
        | "ssm_alpha.weight"
        | "ssm_beta.weight"
        | "ple_key.weight"
        | "ple_value.weight" => Some(30),
        "ple_conv1d.weight" => Some(1),
        "attn_q_norm.weight"
        | "attn_k_norm.weight"
        | "hc_attn_norm.weight"
        | "hc_ffn_norm.weight"
        | "output_hc_norm.weight"
        | "indexer.q_norm.weight"
        | "indexer.k_norm.weight"
        | "ple_norm_conv.weight"
        | "ple_norm_key.weight"
        | "ple_norm_query.weight"
        | "ssm_a"
        | "ssm_conv1d.weight"
        | "ssm_dt.bias"
        | "ssm_norm.weight" => Some(0),
        _ => None,
    }
}

fn float_name(kind: u32) -> &'static str {
    match kind {
        0 => "F32",
        1 => "F16",
        30 => "BF16",
        _ => "unsupported",
    }
}

fn expert(name: &str) -> bool {
    name.starts_with("blk.") && name.ends_with("_exps.weight")
}

fn shards(manifest: &model::Manifest, source: &Path) -> Result<Vec<Shard>> {
    let mut shards = Vec::new();
    let mut names = HashSet::new();
    for file in &manifest.files {
        if !safe_name(&file.name) || !file.name.ends_with(".gguf") {
            return Err("native pack manifest must contain GGUF shard filenames only".into());
        }
        let path = source.join(&file.name);
        let index = gguf::tensor_index(&path)?;
        for tensor in &index.tensors {
            if !safe_name(&tensor.name) || !names.insert(tensor.name.clone()) {
                return Err("invalid or duplicate tensor name across GGUF shards".into());
            }
        }
        shards.push(Shard { path, index });
    }
    if shards.is_empty() {
        return Err("native pack has no source shards".into());
    }
    shards.sort_by_key(|s| s.index.summary.split_no.unwrap_or(0));
    let first = &shards[0].index.summary;
    if first.architecture.as_deref() != Some("qwen4exp") {
        return Err("native pack preparation currently requires qwen4exp architecture".into());
    }
    let count = shards.len() as u64;
    let total = shards
        .iter()
        .try_fold(0u64, |sum, s| sum.checked_add(s.index.summary.tensors))
        .ok_or("split tensor count overflow")?;
    if count == 1 && (first.split_count.unwrap_or(1) != 1 || first.split_no.unwrap_or(0) != 0) {
        return Err("manifest is missing GGUF shards".into());
    }
    let filename = shards[0].path.file_name().unwrap().to_str().unwrap();
    let suffix = format!("-00001-of-{count:05}.gguf");
    let prefix = if count > 1 {
        Some(
            filename
                .strip_suffix(&suffix)
                .ok_or("first shard filename does not match split count")?,
        )
    } else {
        None
    };
    for (number, shard) in shards.iter().enumerate() {
        let summary = &shard.index.summary;
        if count > 1
            && (summary.split_no != Some(number as u64)
                || summary.split_count != Some(count)
                || summary.split_tensors_count != first.split_tensors_count)
        {
            return Err("inconsistent GGUF split identity".into());
        }
        if summary.split_tensors_count.is_some_and(|n| n != total) {
            return Err("GGUF split tensor total does not match manifest shards".into());
        }
        if summary
            .architecture
            .as_ref()
            .is_some_and(|arch| arch != "qwen4exp")
        {
            return Err("GGUF shard architecture mismatch".into());
        }
        if let Some(prefix) = prefix {
            let expected = format!("{prefix}-{:05}-of-{count:05}.gguf", number + 1);
            if shard.path.file_name().unwrap() != expected.as_str() {
                return Err("GGUF shard names do not form a discoverable family".into());
            }
        }
    }
    Ok(shards)
}

fn expert_table(shards: &[Shard]) -> Result<String> {
    let mut tensors = BTreeMap::new();
    let mut layers = 0u64;
    for (shard, source) in shards.iter().enumerate() {
        for tensor in &source.index.tensors {
            tensors.insert(tensor.name.as_str(), (shard, tensor));
            if expert(&tensor.name) {
                let mut parts = tensor.name.split('.');
                parts.next();
                let layer = parts.next().ok_or("expert layer absent")?.parse::<u64>()?;
                if layer > 1023 {
                    return Err("unreasonable expert layer count".into());
                }
                layers = layers.max(layer + 1);
                if !["gate", "up", "down"]
                    .iter()
                    .any(|r| tensor.name == format!("blk.{layer}.ffn_{r}_exps.weight"))
                {
                    return Err("unsupported expert role".into());
                }
            }
        }
    }
    if layers == 0 {
        return Err("native pack requires expert tensors".into());
    }
    let (_, router) = tensors
        .get("blk.0.ffn_gate_inp.weight")
        .ok_or("missing expert router")?;
    if router.dimensions.len() != 2 {
        return Err("router must have two dimensions".into());
    }
    let experts = router.dimensions[1];
    let mut offset = 0u64;
    let mut lines = Vec::new();
    let mut split_roles = false;
    for layer in 0..layers {
        let router_name = format!("blk.{layer}.ffn_gate_inp.weight");
        let (_, router) = tensors
            .get(router_name.as_str())
            .ok_or("missing layer router")?;
        if router.dimensions.len() != 2 || router.dimensions[1] != experts {
            return Err("routers disagree on expert count".into());
        }
        let mut roles = Vec::new();
        for role in ["gate", "up", "down"] {
            let name = format!("blk.{layer}.ffn_{role}_exps.weight");
            let (shard, tensor) = *tensors.get(name.as_str()).ok_or("missing expert role")?;
            if tensor.dimensions.len() != 3
                || tensor.dimensions[2] != experts
                || !tensor.bytes.is_multiple_of(experts)
            {
                return Err("invalid expert shape".into());
            }
            roles.push((shard, tensor));
        }
        let gate = roles[0].1;
        let up = roles[1].1;
        let down = roles[2].1;
        if gate.kind != up.kind
            || gate.dimensions != up.dimensions
            || gate.dimensions[0] != down.dimensions[1]
            || gate.dimensions[1] != down.dimensions[0]
            || router.dimensions[0] != gate.dimensions[0]
        {
            return Err("expert gate/up/down geometry mismatch".into());
        }
        let blob = gate
            .bytes
            .checked_add(up.bytes)
            .and_then(|n| n.checked_add(down.bytes))
            .ok_or("expert byte count overflow")?
            / experts;
        let absolute = roles
            .iter()
            .map(|(s, t)| shards[*s].index.summary.data_start + t.offset)
            .collect::<Vec<_>>();
        let filenames = roles
            .iter()
            .map(|(s, _)| {
                if *s == 0 {
                    String::new()
                } else {
                    shards[*s]
                        .path
                        .file_name()
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .to_owned()
                }
            })
            .collect::<Vec<_>>();
        let same = filenames.iter().all(|f| f == &filenames[0]);
        split_roles |= !same;
        let column = if same {
            filenames[0].clone()
        } else {
            filenames.join(",")
        };
        let column = if column.is_empty() {
            column
        } else {
            format!(" {column}")
        };
        lines.push(format!(
            "{layer} {} {} {offset} {blob} {} {} {}{column}\n",
            gate.kind, down.kind, absolute[0], absolute[1], absolute[2]
        ));
        offset = blob
            .checked_mul(experts)
            .and_then(|n| offset.checked_add(n))
            .ok_or("expert arena overflow")?;
    }
    let name = shards[0].path.file_name().unwrap().to_str().unwrap();
    let header = if split_roles {
        format!(
            "# strata native experts v4: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard | gate,up,down] (n_expert {experts}, total {offset}; absolute offsets in {name}, or in the named shard beside it - per role where the column is gate,up,down)\n"
        )
    } else {
        format!(
            "# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] (n_expert {experts}, total {offset}; absolute offsets in {name}, or in the named shard beside it)\n"
        )
    };
    Ok(header + &lines.concat())
}

fn dense_files(shards: &[Shard], output: &Path) -> Result<()> {
    let mut dense = File::create(output.join("dense.bin"))?;
    let mut at = 0u64;
    let mut pool = 0u64;
    let mut rows = Vec::new();
    let mut conversions = Vec::new();
    for shard in shards {
        let mut input = File::open(&shard.path)?;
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
                    || (tensor.name == "blk.1.ple_key.weight" && matches!(tensor.kind, 8 | 42)));
            if native {
                rows.push(format!(
                    "{} 0 0 0 0 {pool} 0 {ne0} {ne1} 8 0 32 0 0 0 0 0 0 0\n",
                    tensor.name
                ));
                continue;
            }
            if !float {
                return Err("quantized projection requires unsupported lossy conversion".into());
            }
            let target = required.unwrap_or(tensor.kind);
            if target != tensor.kind
                && !matches!((tensor.kind, target), (0, 30) | (0, 1) | (1 | 30, 0))
            {
                return Err("unsupported native pack float conversion".into());
            }
            let mut written = 0u64;
            let mut digest = Sha256::new();
            gguf_f32_stream::visit(
                &mut input,
                shard.index.summary.data_start + tensor.offset,
                tensor.kind,
                tensor.bytes,
                |raw, values| {
                    digest.update(raw);
                    let mut converted = Vec::new();
                    let bytes = if target == tensor.kind {
                        raw
                    } else {
                        for bits in values.as_chunks::<4>().0 {
                            let value = f32::from_le_bytes(*bits);
                            if !value.is_finite() {
                                return Err("non-finite conversion refused".into());
                            }
                            match target {
                                30 => {
                                    if value.to_bits() & 0xffff != 0 {
                                        return Err("lossy F32 to BF16 conversion refused".into());
                                    }
                                    converted.extend_from_slice(
                                        &((value.to_bits() >> 16) as u16).to_le_bytes(),
                                    );
                                }
                                1 => {
                                    let half = kar_codec::f32_to_f16_bits(value);
                                    if kar_codec::f16_bits_to_f32(half).to_bits() != value.to_bits()
                                    {
                                        return Err("lossy F32 to F16 conversion refused".into());
                                    }
                                    // Index kind3 stores F32; the existing loader narrows it.
                                    converted.extend_from_slice(bits);
                                }
                                0 => converted.extend_from_slice(bits),
                                _ => unreachable!(),
                            }
                        }
                        &converted
                    };
                    dense.write_all(bytes).map_err(|e| e.to_string())?;
                    written += bytes.len() as u64;
                    Ok(())
                },
            )?;
            let kind = if target == 1 && tensor.kind == 0 {
                3
            } else {
                match target {
                    0 => 2,
                    1 => 5,
                    30 => 4,
                    _ => unreachable!(),
                }
            };
            let dst = if kind == 3 { written / 2 } else { written };
            rows.push(format!(
                "{} 0 {kind} {at} {written} {pool} {dst} {ne0} {ne1} 0 0 1 0 0 0 0 0 0 0\n",
                tensor.name
            ));
            let padded = align(written)?;
            dense.write_all(&[0u8; 64][..(padded - written) as usize])?;
            at = at.checked_add(padded).ok_or("dense file offset overflow")?;
            pool = pool.checked_add(align(dst)?).ok_or("dense pool overflow")?;
            if target != tensor.kind {
                conversions.push(json!({"name":tensor.name, "shard":shard.path.file_name().unwrap().to_str().unwrap(),
                    "src_type":float_name(tensor.kind), "dst_type":float_name(target), "exact":true,
                    "max_abs_err":0.0, "source_sha256":hex::encode(digest.finalize())}));
            }
        }
    }
    dense.sync_all()?;
    let source = shards[0].path.file_name().unwrap().to_str().unwrap();
    let text = format!(
        "# strata pack index v3 -- generated by strata-next (native experts) from {source}\n# align 64 pool {pool} tensors {}\n{}",
        rows.len(),
        rows.concat()
    );
    write(output.join("index.txt"), text.as_bytes())?;
    write(
        output.join("conversions.json"),
        &serde_json::to_vec_pretty(
            &json!({"schema":1,"tool":"strata-next","compat_bf16":false,"tensors":conversions}),
        )?,
    )?;
    Ok(())
}

fn write(path: PathBuf, bytes: &[u8]) -> Result<()> {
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
    if output.exists() || output.is_symlink() {
        return Err("native pack output already exists; choose a new versioned directory".into());
    }
    model::verify(manifest, source).await?;
    let shards = shards(manifest, source)?;
    let experts = expert_table(&shards)?;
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
    let result = (|| -> Result<()> {
        dense_files(&shards, &stage)?;
        let tokenizer_dir = tokenizer_assets::extract(&shards[0].path, &stage)?;
        tokenizer::Tokenizer::from_assets(&tokenizer_dir)?;
        write(stage.join("native_experts.txt"), experts.as_bytes())?;
        let sources = manifest
            .files
            .iter()
            .map(|f| json!({"name":f.name,"size":f.size,"sha256":f.sha256}))
            .collect::<Vec<_>>();
        write(
            stage.join("source.json"),
            &serde_json::to_vec_pretty(
                &json!({"schema":1,"kind":"native-gguf","source_shards":sources,"lossy_conversions":false}),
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
        json!({"prepared":true,"format":"native-gguf","source_shards":shards.len(),"lossy_conversions":false,"gpu_validated":false}),
    )
}

pub fn primary_shard(manifest: &model::Manifest, source: &Path) -> Result<PathBuf> {
    Ok(shards(manifest, source)?[0].path.clone())
}

fn tokenizer_assets_preflight(source: &Path) -> Result<()> {
    gguf::tokenizer_metadata(source)?;
    Ok(())
}
