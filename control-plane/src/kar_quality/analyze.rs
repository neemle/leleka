//! The two ways to produce a quality report for a KAR archive: a full verification of the derived source and the
//! archive before sampling, or a reuse of an earlier full verification of the same immutable files, which checks the
//! provenance and reads only the sampled payloads.

use super::{
    File, Manifest, Path, Report, SourceShards, VerifiedRangeDecoder, derived_mixed, kar_shard_plan, prepare_preview,
    previous, sample_records,
};

pub fn analyze(
    manifest: &Manifest,
    source_dir: &Path,
    archive_path: &Path,
    levels: u8,
) -> Result<Report, String> {
    let summary =
        prepare_preview::verify_sharded_streamed(manifest, source_dir, archive_path, levels)?;
    let archive_sha256 = recorded_archive_sha256(archive_path)?;
    let identity = derived_mixed::fingerprint_shards(manifest, source_dir)?;
    if summary.source_digest != identity.derived_sha256 {
        return Err("KAR source digest changed after verification".into());
    }
    let parts = kar_shard_plan::plan_shards(&identity, source_dir)?;
    let source = SourceShards {
        dir: source_dir,
        identity: &identity,
        parts: &parts,
    };
    sample_records(
        source,
        VerifiedRangeDecoder::open(archive_path)?,
        levels,
        archive_sha256,
        "full-derived-source-and-archive-verification",
    )
}

fn recorded_archive_sha256(archive_path: &Path) -> Result<String, String> {
    let provenance_path = previous::provenance_path(archive_path)?;
    let provenance: serde_json::Value =
        serde_json::from_reader(File::open(provenance_path).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
    Ok(provenance["archive_sha256"]
        .as_str()
        .ok_or("verified provenance has no archive digest")?
        .to_owned())
}

/// Reuse a prior full verification of immutable source shards and archive.
/// Checks metadata and provenance mappings, then reads only sampled payloads.
pub fn analyze_previously_verified(
    manifest: &Manifest,
    source_dir: &Path,
    archive_path: &Path,
    levels: u8,
) -> Result<Report, String> {
    let checked = previous::load(manifest, source_dir, archive_path, levels)?;
    let source = SourceShards {
        dir: source_dir,
        identity: &checked.identity,
        parts: &checked.parts,
    };
    sample_records(
        source,
        VerifiedRangeDecoder::open_previously_verified(archive_path)?,
        levels,
        checked.provenance.archive_sha256,
        "previous-full-verification-assumed; metadata-checked-now",
    )
}
