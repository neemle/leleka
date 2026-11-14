//! Preparation of a preview from a manifest-pinned set of GGUF shards: source limits, tensor-by-tensor encoding,
//! archive and provenance. It also holds the entry points of the experimental streamed (bounded-memory) variant.

use super::{
    MAX_SOURCE_BYTES, MAX_TENSORS, Manifest, PartLimits, Path, PreviewSummary, ShardedEncoding, derived_mixed,
    encode_shards, hash_file, kar_shard_plan, kar_writer, nested_tensors, prepare_sharded_streamed_with_policy,
    require_architecture, require_levels, sharded_provenance_value, staging_dir, write_sibling_provenance,
};

pub fn prepare_sharded(
    manifest: &Manifest,
    source_dir: &Path,
    destination: &Path,
    levels: u8,
) -> Result<PreviewSummary, String> {
    require_levels(levels, "sharded preview requires 1..=8 KAR levels")?;
    require_sharded_source_limit(manifest)?;
    let identity = derived_mixed::fingerprint_shards(manifest, source_dir)?;
    require_sharded_tensor_count(&identity)?;
    let staging = staging_dir(destination, "parts")?;
    let encoding = encode_shards(&identity, source_dir, &staging, levels)?;
    write_sharded_preview(destination, levels, &identity, &encoding)
}

fn require_sharded_source_limit(manifest: &Manifest) -> Result<(), String> {
    let total_source_bytes = manifest
        .files
        .iter()
        .try_fold(0u64, |sum, file| sum.checked_add(file.size))
        .ok_or("sharded GGUF source byte count overflow")?;
    if total_source_bytes > MAX_SOURCE_BYTES {
        return Err("sharded preview exceeds its 64 MiB source limit".into());
    }
    Ok(())
}

fn require_sharded_tensor_count(identity: &derived_mixed::ShardedIdentity) -> Result<(), String> {
    if identity.tensors.is_empty() || identity.tensors.len() > MAX_TENSORS {
        return Err("sharded preview exceeds its tensor-count limit".into());
    }
    Ok(())
}

fn sharded_builder(levels: u8) -> String {
    format!("strata-next/experimental-sharded-derived-f32-topdown-v1:g32:l{levels}:sample-all")
}

fn write_sharded_preview(
    destination: &Path,
    levels: u8,
    identity: &derived_mixed::ShardedIdentity,
    encoding: &ShardedEncoding,
) -> Result<PreviewSummary, String> {
    let tensors = nested_tensors(&encoding.prepared, levels);
    let builder = sharded_builder(levels);
    let source = kar_writer::SourceIdentity {
        name: "gguf-shards#derived-f32-le-v1",
        architecture: require_architecture(&encoding.architecture)?,
        builder: &builder,
        digest: identity.derived_sha256,
        total_elements: identity.derived_bytes / 4,
        bytes: identity.derived_bytes,
    };
    let archive = kar_writer::write_archive(destination, &source, &tensors)?;
    let archive_digest = hash_file(destination)?;
    let provenance = sharded_provenance_value(identity, archive_digest);
    let provenance_path = write_sibling_provenance(destination, &provenance)?;
    Ok(PreviewSummary {
        archive,
        archive_digest,
        maximum_relative_l2: encoding.maximum_relative_l2,
        tensor_distortions: Vec::new(),
        provenance_path: Some(provenance_path),
    })
}

/// Experimental full-size preparation. Tensor payloads are decoded, sampled,
/// and encoded in bounded chunks; each source shard is pinned by the manifest.
/// This path does not grant a model-quality or serving approval.
pub fn prepare_sharded_streamed(
    manifest: &Manifest,
    source_dir: &Path,
    destination: &Path,
    levels: u8,
) -> Result<PreviewSummary, String> {
    prepare_sharded_streamed_with_limit(
        manifest,
        source_dir,
        destination,
        levels,
        kar_shard_plan::MAX_PART_ELEMENTS,
    )
}

pub fn prepare_sharded_streamed_ple(
    manifest: &Manifest,
    source_dir: &Path,
    destination: &Path,
    levels: u8,
    ple_part_elements: u64,
) -> Result<PreviewSummary, String> {
    kar_shard_plan::validate_ple_limit(ple_part_elements)?;
    prepare_sharded_streamed_with_policy(
        manifest,
        source_dir,
        destination,
        levels,
        PartLimits {
            max_part_elements: kar_shard_plan::MAX_PART_ELEMENTS,
            ple_part_elements: Some(ple_part_elements),
        },
    )
}

pub(super) fn prepare_sharded_streamed_with_limit(
    manifest: &Manifest,
    source_dir: &Path,
    destination: &Path,
    levels: u8,
    max_part_elements: u64,
) -> Result<PreviewSummary, String> {
    prepare_sharded_streamed_with_policy(
        manifest,
        source_dir,
        destination,
        levels,
        PartLimits {
            max_part_elements,
            ple_part_elements: None,
        },
    )
}
