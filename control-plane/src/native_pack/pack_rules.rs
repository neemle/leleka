//! The naming rules of the native pack: which file names are safe, which tensors the engine reads as BF16 or F32 and
//! which are experts, the 64-byte alignment, and the loading and checking of the shard set (one complete split family).

use super::{HashSet, Path, Result, Shard, gguf, model};

pub(super) fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

pub(super) fn align(bytes: u64) -> Result<u64> {
    Ok(bytes.checked_add(63).ok_or("native pack size overflow")? / 64 * 64)
}

/// Tensors the engine reads as BF16 (target kind 30).
const BF16_FORM: &[&str] = &[
    "ffn_gate_inp.weight",
    "ffn_gate_inp_shexp.weight",
    "hc_attn_down.weight",
    "hc_attn_up.weight",
    "hc_attn_inject.weight",
    "hc_ffn_down.weight",
    "hc_ffn_up.weight",
    "hc_ffn_inject.weight",
    "output_hc_down.weight",
    "output_hc_up.weight",
    "indexer.k_proj.weight",
    "indexer.q_proj.weight",
    "ssm_alpha.weight",
    "ssm_beta.weight",
    "ple_key.weight",
    "ple_value.weight",
];

/// Tensors the engine reads as F32 (target kind 0).
const F32_FORM: &[&str] = &[
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "hc_attn_norm.weight",
    "hc_ffn_norm.weight",
    "output_hc_norm.weight",
    "indexer.q_norm.weight",
    "indexer.k_norm.weight",
    "ple_norm_conv.weight",
    "ple_norm_key.weight",
    "ple_norm_query.weight",
    "ssm_a",
    "ssm_conv1d.weight",
    "ssm_dt.bias",
    "ssm_norm.weight",
];

pub(super) fn form(name: &str) -> Option<u32> {
    let name = if let Some(rest) = name.strip_prefix("blk.") {
        rest.split_once('.').map_or(name, |(_, suffix)| suffix)
    } else {
        name
    };
    match name {
        "ple_conv1d.weight" => Some(1),
        n if BF16_FORM.contains(&n) => Some(30),
        n if F32_FORM.contains(&n) => Some(0),
        _ => None,
    }
}

pub(super) fn expert(name: &str) -> bool {
    name.starts_with("blk.") && name.ends_with("_exps.weight")
}

pub(super) fn shards(manifest: &model::Manifest, source: &Path) -> Result<Vec<Shard>> {
    let mut shards = load_shards(manifest, source)?;
    shards.sort_by_key(|s| s.index.summary.split_no.unwrap_or(0));
    let first = &shards[0].index.summary;
    let count = shards.len() as u64;
    let total = check_first_shard(&shards)?;
    let prefix = family_prefix(&shards[0], count)?;
    for (number, shard) in shards.iter().enumerate() {
        check_split_identity(first, &shard.index.summary, number as u64, count, total)?;
        check_family_name(shard, prefix, number, count)?;
    }
    Ok(shards)
}

/// Index every shard the manifest names, refusing unsafe or duplicated names.
fn load_shards(manifest: &model::Manifest, source: &Path) -> Result<Vec<Shard>> {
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
    Ok(shards)
}

/// The first shard is a qwen4exp GGUF and the family is complete; returns the tensor count over all shards.
fn check_first_shard(shards: &[Shard]) -> Result<u64> {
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
    Ok(total)
}

/// The stem the first shard's filename shares with the other shards of a split family.
fn family_prefix(first: &Shard, count: u64) -> Result<Option<&str>> {
    let filename = first.path.file_name().unwrap().to_str().unwrap();
    let suffix = format!("-00001-of-{count:05}.gguf");
    if count > 1 {
        Ok(Some(filename.strip_suffix(&suffix).ok_or(
            "first shard filename does not match split count",
        )?))
    } else {
        Ok(None)
    }
}

fn check_split_identity(
    first: &gguf::Summary,
    summary: &gguf::Summary,
    number: u64,
    count: u64,
    total: u64,
) -> Result<()> {
    if count > 1
        && (summary.split_no != Some(number)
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
    Ok(())
}

fn check_family_name(shard: &Shard, prefix: Option<&str>, number: usize, count: u64) -> Result<()> {
    if let Some(prefix) = prefix {
        let expected = format!("{prefix}-{:05}-of-{count:05}.gguf", number + 1);
        if shard.path.file_name().unwrap() != expected.as_str() {
            return Err("GGUF shard names do not form a discoverable family".into());
        }
    }
    Ok(())
}
