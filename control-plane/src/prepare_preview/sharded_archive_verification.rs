//! The stages of verifying a sharded archive: the header, the recorded sources and parts, and the stream policy.
//! Separate from `prepare_preview`, which prepares archives; this is the read-back side.

use super::{
    Path, apply_stream_policy, derived_mixed, hash_file, kar, kar_shard_plan, read_recorded_provenance,
    sharded_provenance_value,
};

type Parts = [Vec<kar_shard_plan::PartIdentity>];

/// The streamed-preparation policy a sharded archive is verified against.
#[derive(Clone, Copy)]
pub(super) struct StreamPolicy {
    pub(super) levels: Option<u8>,
    pub(super) ple_part_elements: Option<u64>,
}

/// How the tensors of a sharded source are split into parts: the general limit, and the PLE limit when one is set.
#[derive(Clone, Copy)]
pub(super) struct PartLimits {
    pub(super) max_part_elements: u64,
    pub(super) ple_part_elements: Option<u64>,
}

pub(super) fn plan_verified_parts(
    identity: &derived_mixed::ShardedIdentity,
    source_dir: &Path,
    limits: PartLimits,
) -> Result<Vec<Vec<kar_shard_plan::PartIdentity>>, String> {
    if let Some(limit) = limits.ple_part_elements {
        kar_shard_plan::plan_shards_with_ple_limit(identity, source_dir, limit)
    } else {
        kar_shard_plan::plan_shards_with_limit(identity, source_dir, limits.max_part_elements)
    }
}

pub(super) fn require_sharded_header(
    identity: &derived_mixed::ShardedIdentity,
    archive_parts: Option<&Parts>,
    summary: &kar::Summary,
    source_count: usize,
) -> Result<(), String> {
    let expected_count = archive_parts.map_or(identity.tensors.len(), |parts| {
        parts.iter().map(Vec::len).sum()
    });
    if summary.source_digest != identity.derived_sha256
        || summary.source_bytes != identity.derived_bytes
        || summary.source_total_elements.checked_mul(4) != Some(identity.derived_bytes)
        || source_count != expected_count
    {
        return Err("KAR header differs from sharded derived source".into());
    }
    Ok(())
}

fn record_source_bytes(record: &kar::TensorSource) -> Result<u64, String> {
    let bytes = record
        .dimensions
        .iter()
        .try_fold(4u64, |size, dim| size.checked_mul(*dim))
        .ok_or("KAR tensor source byte count overflow")?;
    Ok(bytes)
}

pub(super) fn require_sharded_sources(
    identity: &derived_mixed::ShardedIdentity,
    archive_parts: Option<&Parts>,
    sources: &[kar::TensorSource],
) -> Result<(), String> {
    if let Some(parts) = archive_parts {
        for (record, part) in sources.iter().zip(parts.iter().flatten()) {
            require_part_source(record, part)?;
        }
    } else {
        for (record, tensor) in sources.iter().zip(&identity.tensors) {
            require_tensor_source(record, tensor)?;
        }
    }
    Ok(())
}

fn require_part_source(
    record: &kar::TensorSource,
    part: &kar_shard_plan::PartIdentity,
) -> Result<(), String> {
    let record_bytes = record_source_bytes(record)?;
    if record.name != part.name
        || record.dimensions != part.dimensions
        || record.dtype != 0
        || record.digest != part.f32_sha256
        || record.offset != part.derived_offset
        || record_bytes != part.derived_bytes
    {
        return Err(format!("{}: sharded KAR part source mismatch", part.name));
    }
    Ok(())
}

fn require_tensor_source(
    record: &kar::TensorSource,
    tensor: &derived_mixed::TensorIdentity,
) -> Result<(), String> {
    let record_bytes = record_source_bytes(record)?;
    if record.name != tensor.name
        || record.dtype != 0
        || record.digest != tensor.f32_sha256
        || record.offset != tensor.derived_offset
        || record_bytes != tensor.derived_bytes
    {
        return Err(format!(
            "{}: sharded KAR tensor source mismatch",
            tensor.name
        ));
    }
    Ok(())
}

pub(super) fn require_sharded_provenance(
    identity: &derived_mixed::ShardedIdentity,
    archive_parts: Option<&Parts>,
    archive_path: &Path,
    summary: &kar::Summary,
    policy: StreamPolicy,
) -> Result<(), String> {
    let archive_digest = hash_file(archive_path)?;
    let recorded = read_recorded_provenance(archive_path)?;
    let mut expected = sharded_provenance_value(identity, archive_digest);
    if let Some(levels) = policy.levels {
        if summary.max_planes > levels {
            return Err("KAR stream levels exceed declared preparation level".into());
        }
        let parts = archive_parts.ok_or("missing streamed KAR part plan")?;
        apply_stream_policy(&mut expected, levels, parts, policy.ple_part_elements);
    }
    if recorded != expected {
        return Err(
            "sharded provenance differs from source, archive, or preparation policy".into(),
        );
    }
    Ok(())
}
