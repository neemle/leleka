//! Stages of the sampled analysis that reuses a prior full verification: provenance checks and
//! the rebuilt source identity and part layout.

use super::{
    File, HashMap, Manifest, Path, Provenance, ProvenancePart, ProvenancePartition, ProvenanceShard, ProvenanceTensor,
    derived_mixed, gguf, kar, parse_digest, kar_shard_plan,
};
use crate::model::ModelFile;

type Groups = Vec<Vec<kar_shard_plan::PartIdentity>>;
type Partitions<'a> = HashMap<&'a str, &'a ProvenancePartition>;

/// The recorded provenance with the identity and part layout rebuilt from it and the source shards.
pub(super) struct Checked {
    pub(super) provenance: Provenance,
    pub(super) identity: derived_mixed::ShardedIdentity,
    pub(super) parts: Groups,
}

/// Checks the archive and the source shards against the recorded provenance without rehashing payloads.
pub(super) fn load(
    manifest: &Manifest,
    source_dir: &Path,
    archive_path: &Path,
    levels: u8,
) -> Result<Checked, String> {
    let (provenance, sources, derived_sha256) = read_checked(archive_path, levels)?;
    let manifest_files = sorted_manifest_files(manifest, &provenance)?;
    let identity = recorded_identity(&manifest_files, &provenance, source_dir, derived_sha256)?;
    let partitioned = partition_map(&provenance)?;
    let parts = rebuild_parts(source_dir, &identity, &partitioned)?;
    check_records(&identity, &partitioned, &parts, &sources)?;
    Ok(Checked {
        provenance,
        identity,
        parts,
    })
}

fn read_checked(
    archive_path: &Path,
    levels: u8,
) -> Result<(Provenance, Vec<kar::TensorSource>, [u8; 32]), String> {
    let provenance = read_provenance(archive_path)?;
    check_header(&provenance, levels)?;
    let (summary, sources) = kar::inspect_with_sources(archive_path)?;
    let derived_sha256 = parse_digest(&provenance.derived_f32_sha256)?;
    parse_digest(&provenance.archive_sha256)?;
    check_summary(&summary, derived_sha256, &provenance, levels)?;
    Ok((provenance, sources, derived_sha256))
}

pub(super) fn provenance_path(archive_path: &Path) -> Result<std::path::PathBuf, String> {
    Ok(archive_path.with_file_name(format!(
        "{}.provenance.json",
        archive_path
            .file_name()
            .ok_or("KAR archive has no file name")?
            .to_string_lossy()
    )))
}

pub(super) fn read_provenance(archive_path: &Path) -> Result<Provenance, String> {
    let provenance_path = provenance_path(archive_path)?;
    serde_json::from_reader(File::open(provenance_path).map_err(|error| error.to_string())?)
        .map_err(|error| error.to_string())
}

pub(super) fn check_header(provenance: &Provenance, levels: u8) -> Result<(), String> {
    if provenance.schema != "strata-next/sharded-stream-provenance-v4"
        || provenance.levels != levels
        || !(1..=8).contains(&levels)
    {
        return Err("KAR sampled analysis requires v4 provenance and matching levels".into());
    }
    Ok(())
}

pub(super) fn check_summary(
    summary: &kar::Summary,
    derived_sha256: [u8; 32],
    provenance: &Provenance,
    levels: u8,
) -> Result<(), String> {
    if summary.source_digest != derived_sha256
        || summary.source_bytes != provenance.derived_f32_bytes
        || summary.max_planes > levels
    {
        return Err("KAR metadata differs from recorded provenance".into());
    }
    Ok(())
}

pub(super) fn sorted_manifest_files<'a>(
    manifest: &'a Manifest,
    provenance: &Provenance,
) -> Result<Vec<&'a ModelFile>, String> {
    let mut manifest_files = manifest.files.iter().collect::<Vec<_>>();
    manifest_files.sort_unstable_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    if manifest.schema_version != 1 || manifest_files.len() != provenance.shards.len() {
        return Err("source manifest differs from recorded shard list".into());
    }
    Ok(manifest_files)
}

fn check_recorded_shard(
    manifest_file: &ModelFile,
    recorded: &ProvenanceShard,
) -> Result<(), String> {
    if manifest_file.name != recorded.name
        || manifest_file.size != recorded.gguf_bytes
        || manifest_file.sha256 != recorded.gguf_sha256
    {
        return Err("source manifest differs from recorded provenance".into());
    }
    Ok(())
}

fn recorded_shard(
    source_dir: &Path,
    manifest_file: &ModelFile,
    recorded: &ProvenanceShard,
) -> Result<derived_mixed::ShardIdentity, String> {
    check_recorded_shard(manifest_file, recorded)?;
    let path = source_dir.join(&recorded.name);
    if File::open(path)
        .and_then(|file| file.metadata())
        .map_err(|error| error.to_string())?
        .len()
        != recorded.gguf_bytes
    {
        return Err("source shard length changed since prior verification".into());
    }
    Ok(derived_mixed::ShardIdentity {
        name: recorded.name.clone(),
        gguf_sha256: parse_digest(&recorded.gguf_sha256)?,
        gguf_bytes: recorded.gguf_bytes,
        tensor_count: recorded.tensor_count,
    })
}

fn recorded_tensor(tensor: &ProvenanceTensor) -> Result<derived_mixed::TensorIdentity, String> {
    Ok(derived_mixed::TensorIdentity {
        name: tensor.name.clone(),
        source_kind: tensor.source_kind,
        source_sha256: parse_digest(&tensor.source_sha256)?,
        derived_offset: tensor.derived_offset,
        derived_bytes: tensor.derived_bytes,
        f32_sha256: parse_digest(&tensor.f32_sha256)?,
    })
}

pub(super) fn recorded_identity(
    manifest_files: &[&ModelFile],
    provenance: &Provenance,
    source_dir: &Path,
    derived_sha256: [u8; 32],
) -> Result<derived_mixed::ShardedIdentity, String> {
    let mut identity = derived_mixed::ShardedIdentity {
        derived_sha256,
        derived_bytes: provenance.derived_f32_bytes,
        shards: Vec::with_capacity(provenance.shards.len()),
        tensors: Vec::with_capacity(provenance.tensors.len()),
    };
    for (manifest_file, recorded) in manifest_files.iter().zip(&provenance.shards) {
        identity
            .shards
            .push(recorded_shard(source_dir, manifest_file, recorded)?);
    }
    for tensor in &provenance.tensors {
        identity.tensors.push(recorded_tensor(tensor)?);
    }
    Ok(identity)
}

pub(super) fn partition_map(provenance: &Provenance) -> Result<Partitions<'_>, String> {
    let partitioned = provenance
        .partitioned_tensors
        .iter()
        .map(|entry| (entry.parent_name.as_str(), entry))
        .collect::<HashMap<_, _>>();
    if partitioned.len() != provenance.partitioned_tensors.len() {
        return Err("duplicate KAR partition parent".into());
    }
    Ok(partitioned)
}

fn element_count(dimensions: &[u64], overflow: &'static str) -> Result<u64, String> {
    Ok(dimensions
        .iter()
        .try_fold(1u64, |n, dim| n.checked_mul(*dim))
        .ok_or(overflow)?)
}

fn check_tensor_metadata(
    recorded: &derived_mixed::TensorIdentity,
    tensor: &gguf::TensorInfo,
) -> Result<(), String> {
    let elements = element_count(&tensor.dimensions, "GGUF tensor shape overflow")?;
    if recorded.name != tensor.name
        || recorded.source_kind != tensor.kind
        || recorded.derived_bytes != elements * 4
    {
        return Err("GGUF tensor metadata differs from provenance".into());
    }
    Ok(())
}

fn recorded_part(
    tensor: &gguf::TensorInfo,
    part: &ProvenancePart,
) -> Result<kar_shard_plan::PartIdentity, String> {
    Ok(kar_shard_plan::PartIdentity {
        name: part.name.clone(),
        parent_name: tensor.name.clone(),
        parent_dimensions: tensor.dimensions.clone(),
        dimensions: part.dimensions.clone(),
        source_kind: tensor.kind,
        source_byte_offset: part.source_byte_offset,
        source_bytes: part.source_bytes,
        source_sha256: parse_digest(&part.source_sha256)?,
        derived_offset: part.derived_offset,
        derived_bytes: part.derived_bytes,
        f32_sha256: parse_digest(&part.f32_sha256)?,
    })
}

fn whole_part(
    tensor: &gguf::TensorInfo,
    recorded: &derived_mixed::TensorIdentity,
) -> kar_shard_plan::PartIdentity {
    kar_shard_plan::PartIdentity {
        name: tensor.name.clone(),
        parent_name: tensor.name.clone(),
        parent_dimensions: tensor.dimensions.clone(),
        dimensions: tensor.dimensions.clone(),
        source_kind: tensor.kind,
        source_byte_offset: 0,
        source_bytes: tensor.bytes,
        source_sha256: recorded.source_sha256,
        derived_offset: recorded.derived_offset,
        derived_bytes: recorded.derived_bytes,
        f32_sha256: recorded.f32_sha256,
    }
}

fn part_group(
    tensor: &gguf::TensorInfo,
    recorded: &derived_mixed::TensorIdentity,
    partitioned: &Partitions<'_>,
) -> Result<Vec<kar_shard_plan::PartIdentity>, String> {
    let Some(split) = partitioned.get(tensor.name.as_str()) else {
        return Ok(vec![whole_part(tensor, recorded)]);
    };
    if split.source_kind != tensor.kind || split.parts.len() < 2 {
        return Err("invalid KAR partition metadata".into());
    }
    split
        .parts
        .iter()
        .map(|part| recorded_part(tensor, part))
        .collect::<Result<Vec<_>, String>>()
}

fn check_group_cover(
    group: &[kar_shard_plan::PartIdentity],
    tensor: &gguf::TensorInfo,
    recorded: &derived_mixed::TensorIdentity,
) -> Result<(), String> {
    let mut source_cursor = 0u64;
    let mut derived_cursor = recorded.derived_offset;
    for part in group {
        let part_elements = element_count(&part.dimensions, "KAR part shape overflow")?;
        if part.source_byte_offset != source_cursor
            || part.derived_offset != derived_cursor
            || part.derived_bytes != part_elements * 4
        {
            return Err("KAR part offsets or shape differ from provenance".into());
        }
        source_cursor = source_cursor
            .checked_add(part.source_bytes)
            .ok_or("KAR part source overflow")?;
        derived_cursor = derived_cursor
            .checked_add(part.derived_bytes)
            .ok_or("KAR part derived overflow")?;
    }
    if source_cursor != tensor.bytes
        || derived_cursor != recorded.derived_offset + recorded.derived_bytes
    {
        return Err("KAR parts do not cover GGUF parent".into());
    }
    Ok(())
}

fn shard_parts(
    source_dir: &Path,
    identity: &derived_mixed::ShardedIdentity,
    shard: &derived_mixed::ShardIdentity,
    partitioned: &Partitions<'_>,
    parts: &mut Groups,
) -> Result<(), String> {
    let index =
        gguf::tensor_index(&source_dir.join(&shard.name)).map_err(|error| error.to_string())?;
    if index.tensors.len() != shard.tensor_count || index.summary.file_size != shard.gguf_bytes {
        return Err("GGUF shard metadata changed since prior verification".into());
    }
    for tensor in &index.tensors {
        let recorded = identity
            .tensors
            .get(parts.len())
            .ok_or("GGUF tensor count differs from provenance")?;
        check_tensor_metadata(recorded, tensor)?;
        let group = part_group(tensor, recorded, partitioned)?;
        check_group_cover(&group, tensor, recorded)?;
        parts.push(group);
    }
    Ok(())
}

pub(super) fn rebuild_parts(
    source_dir: &Path,
    identity: &derived_mixed::ShardedIdentity,
    partitioned: &Partitions<'_>,
) -> Result<Groups, String> {
    let mut parts = Vec::with_capacity(identity.tensors.len());
    for shard in &identity.shards {
        shard_parts(source_dir, identity, shard, partitioned, &mut parts)?;
    }
    Ok(parts)
}

pub(super) fn check_records(
    identity: &derived_mixed::ShardedIdentity,
    partitioned: &Partitions<'_>,
    parts: &Groups,
    sources: &[kar::TensorSource],
) -> Result<(), String> {
    if parts.len() != identity.tensors.len()
        || partitioned.len() != parts.iter().filter(|group| group.len() > 1).count()
        || sources.len() != parts.iter().map(Vec::len).sum::<usize>()
    {
        return Err("KAR record count differs from provenance".into());
    }
    for (record, part) in sources.iter().zip(parts.iter().flatten()) {
        if record.name != part.name
            || record.dimensions != part.dimensions
            || record.dtype != 0
            || record.digest != part.f32_sha256
            || record.offset != part.derived_offset
        {
            return Err("KAR directory differs from recorded source mapping".into());
        }
    }
    Ok(())
}
