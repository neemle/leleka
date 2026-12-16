//! Which shards of a repository hold routed experts, with the size and SHA-256 the repository's listing gives.

use std::collections::BTreeSet;
use std::path::Path;

use serde_json::Value;

use crate::expert_source::routed_name;

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    serde_json::from_slice(&text).map_err(|error| format!("{}: {error}", path.display()))
}

/// The shards named by `index` for a routed-expert tensor of a layer in `layers` (of any layer if it is empty).
fn expert_shards(index: &Value, layers: &[usize]) -> Result<BTreeSet<String>, String> {
    let map = index["weight_map"].as_object().ok_or("the index has no weight_map")?;
    let wanted = |name: &str| routed_name(name).is_some_and(|(l, _)| layers.is_empty() || layers.contains(&l));
    let routed = map.iter().filter(|(name, _)| wanted(name));
    Ok(routed.filter_map(|(_, shard)| shard.as_str().map(str::to_string)).collect())
}

/// `<size> <sha256> <name>` of every such shard.
pub fn lines(index: &Path, listing: &Path, layers: &[usize]) -> Result<Vec<String>, String> {
    let listing = read_json(listing)?;
    let entries = listing.as_array().ok_or("the listing is not an array")?;
    expert_shards(&read_json(index)?, layers)?
        .iter()
        .map(|shard| {
            let entry = entries.iter().find(|e| e["path"] == shard.as_str()).ok_or(format!("{shard}: not listed"))?;
            let (size, sha256) = (entry["lfs"]["size"].as_u64(), entry["lfs"]["oid"].as_str());
            match (size, sha256) {
                (Some(size), Some(sha256)) if sha256.len() == 64 && safe_name(shard) => {
                    Ok(format!("{size} {sha256} {shard}"))
                }
                _ => Err(format!("{shard}: no size and SHA-256, or an unexpected name")),
            }
        })
        .collect()
}

/// A plain file name: the line is read by a shell script.
fn safe_name(name: &str) -> bool {
    name.ends_with(".safetensors")
        && !name.starts_with(['-', '.'])
        && name.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
}
