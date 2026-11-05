//! Moved out of the parent module by STRA-338: fn analyze, fn analyze_previously_verified.

#[allow(unused_imports)]
use super::*;

pub fn analyze(
    manifest: &Manifest,
    source_dir: &Path,
    archive_path: &Path,
    levels: u8,
) -> Result<Report, String> {
    let summary =
        prepare_preview::verify_sharded_streamed(manifest, source_dir, archive_path, levels)?;
    let provenance_path = archive_path.with_file_name(format!(
        "{}.provenance.json",
        archive_path
            .file_name()
            .ok_or("KAR archive has no file name")?
            .to_string_lossy()
    ));
    let provenance: serde_json::Value =
        serde_json::from_reader(File::open(provenance_path).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
    let archive_sha256 = provenance["archive_sha256"]
        .as_str()
        .ok_or("verified provenance has no archive digest")?
        .to_owned();
    let identity = derived_mixed::fingerprint_shards(manifest, source_dir)?;
    if summary.source_digest != identity.derived_sha256 {
        return Err("KAR source digest changed after verification".into());
    }
    let parts = stream_parts::plan_shards(&identity, source_dir)?;
    sample_records(
        source_dir,
        &identity,
        &parts,
        VerifiedRangeDecoder::open(archive_path)?,
        levels,
        archive_sha256,
        "full-derived-source-and-archive-verification",
    )
}

/// Reuse a prior full verification of immutable source shards and archive.
/// Checks metadata and provenance mappings, then reads only sampled payloads.
pub fn analyze_previously_verified(
    manifest: &Manifest,
    source_dir: &Path,
    archive_path: &Path,
    levels: u8,
) -> Result<Report, String> {
    let provenance_path = archive_path.with_file_name(format!(
        "{}.provenance.json",
        archive_path
            .file_name()
            .ok_or("KAR archive has no file name")?
            .to_string_lossy()
    ));
    let provenance: Provenance =
        serde_json::from_reader(File::open(provenance_path).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
    if provenance.schema != "strata-next/sharded-stream-provenance-v4"
        || provenance.levels != levels
        || !(1..=8).contains(&levels)
    {
        return Err("KAR sampled analysis requires v4 provenance and matching levels".into());
    }
    let (summary, sources) = kar::inspect_with_sources(archive_path)?;
    let derived_sha256 = parse_digest(&provenance.derived_f32_sha256)?;
    parse_digest(&provenance.archive_sha256)?;
    if summary.source_digest != derived_sha256
        || summary.source_bytes != provenance.derived_f32_bytes
        || summary.max_planes > levels
    {
        return Err("KAR metadata differs from recorded provenance".into());
    }
    let mut manifest_files = manifest.files.iter().collect::<Vec<_>>();
    manifest_files.sort_unstable_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    if manifest.schema_version != 1 || manifest_files.len() != provenance.shards.len() {
        return Err("source manifest differs from recorded shard list".into());
    }
    let mut identity = derived_mixed::ShardedIdentity {
        derived_sha256,
        derived_bytes: provenance.derived_f32_bytes,
        shards: Vec::with_capacity(provenance.shards.len()),
        tensors: Vec::with_capacity(provenance.tensors.len()),
    };
    for (manifest_file, recorded) in manifest_files.iter().zip(&provenance.shards) {
        if manifest_file.name != recorded.name
            || manifest_file.size != recorded.gguf_bytes
            || manifest_file.sha256 != recorded.gguf_sha256
        {
            return Err("source manifest differs from recorded provenance".into());
        }
        let path = source_dir.join(&recorded.name);
        if File::open(path)
            .and_then(|file| file.metadata())
            .map_err(|error| error.to_string())?
            .len()
            != recorded.gguf_bytes
        {
            return Err("source shard length changed since prior verification".into());
        }
        identity.shards.push(derived_mixed::ShardIdentity {
            name: recorded.name.clone(),
            gguf_sha256: parse_digest(&recorded.gguf_sha256)?,
            gguf_bytes: recorded.gguf_bytes,
            tensor_count: recorded.tensor_count,
        });
    }
    for tensor in &provenance.tensors {
        identity.tensors.push(derived_mixed::TensorIdentity {
            name: tensor.name.clone(),
            source_kind: tensor.source_kind,
            source_sha256: parse_digest(&tensor.source_sha256)?,
            derived_offset: tensor.derived_offset,
            derived_bytes: tensor.derived_bytes,
            f32_sha256: parse_digest(&tensor.f32_sha256)?,
        });
    }
    let partitioned = provenance
        .partitioned_tensors
        .iter()
        .map(|entry| (entry.parent_name.as_str(), entry))
        .collect::<HashMap<_, _>>();
    if partitioned.len() != provenance.partitioned_tensors.len() {
        return Err("duplicate KAR partition parent".into());
    }
    let mut parts = Vec::with_capacity(identity.tensors.len());
    let mut number = 0usize;
    for shard in &identity.shards {
        let index =
            gguf::tensor_index(&source_dir.join(&shard.name)).map_err(|error| error.to_string())?;
        if index.tensors.len() != shard.tensor_count || index.summary.file_size != shard.gguf_bytes
        {
            return Err("GGUF shard metadata changed since prior verification".into());
        }
        for tensor in &index.tensors {
            let recorded = identity
                .tensors
                .get(number)
                .ok_or("GGUF tensor count differs from provenance")?;
            let elements = tensor
                .dimensions
                .iter()
                .try_fold(1u64, |n, dim| n.checked_mul(*dim))
                .ok_or("GGUF tensor shape overflow")?;
            if recorded.name != tensor.name
                || recorded.source_kind != tensor.kind
                || recorded.derived_bytes != elements * 4
            {
                return Err("GGUF tensor metadata differs from provenance".into());
            }
            let group = if let Some(split) = partitioned.get(tensor.name.as_str()) {
                if split.source_kind != tensor.kind || split.parts.len() < 2 {
                    return Err("invalid KAR partition metadata".into());
                }
                split
                    .parts
                    .iter()
                    .map(|part| {
                        Ok(stream_parts::PartIdentity {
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
                    })
                    .collect::<Result<Vec<_>, String>>()?
            } else {
                vec![stream_parts::PartIdentity {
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
                }]
            };
            let mut source_cursor = 0u64;
            let mut derived_cursor = recorded.derived_offset;
            for part in &group {
                let part_elements = part
                    .dimensions
                    .iter()
                    .try_fold(1u64, |n, dim| n.checked_mul(*dim))
                    .ok_or("KAR part shape overflow")?;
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
            parts.push(group);
            number += 1;
        }
    }
    if number != identity.tensors.len()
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
    sample_records(
        source_dir,
        &identity,
        &parts,
        VerifiedRangeDecoder::open_previously_verified(archive_path)?,
        levels,
        provenance.archive_sha256,
        "previous-full-verification-assumed; metadata-checked-now",
    )
}
