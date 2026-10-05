//! Fail-closed acquisition and preparation paths. The full-size stream is
//! experimental until real-model quality and Linux GPU loading are verified.

use std::{
    error::Error,
    fs, io,
    path::{Component, Path},
};

use crate::{gguf, kar, model, prepare_preview, stream_parts};

pub enum PreviewOutcome {
    Created(prepare_preview::PreviewSummary),
    Reused(kar::Summary),
}

pub async fn ensure_sharded_preview(
    manifest: &model::Manifest,
    source_dir: &Path,
    archive: &Path,
    levels: u8,
) -> Result<PreviewOutcome, Box<dyn Error>> {
    if !(1..=8).contains(&levels) {
        return Err("sharded preview requires 1..=8 KAR levels".into());
    }
    let source_bytes = manifest
        .files
        .iter()
        .try_fold(0u64, |sum, file| sum.checked_add(file.size))
        .ok_or("sharded source byte count overflow")?;
    if source_bytes > 64 * 1024 * 1024 {
        return Err("sharded preview accepts at most 64 MiB of GGUF input; full-model preparation is not implemented".into());
    }

    model::fetch(manifest, source_dir).await?;
    model::verify(manifest, source_dir).await?;

    match fs::symlink_metadata(archive) {
        Ok(metadata) => {
            if !metadata.is_file() || metadata.file_type().is_symlink() {
                return Err("existing KAR path must be a regular file".into());
            }
            let summary = prepare_preview::verify_sharded(manifest, source_dir, archive)?;
            if summary.max_planes != levels {
                return Err(format!(
                    "existing KAR has {} levels, requested {levels}; choose another output path",
                    summary.max_planes
                )
                .into());
            }
            Ok(PreviewOutcome::Reused(summary))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let created = prepare_preview::prepare_sharded(manifest, source_dir, archive, levels)?;
            prepare_preview::verify_sharded(manifest, source_dir, archive)?;
            Ok(PreviewOutcome::Created(created))
        }
        Err(error) => Err(error.into()),
    }
}

pub async fn ensure_sharded_streamed(
    manifest: &model::Manifest,
    source_dir: &Path,
    archive: &Path,
    levels: u8,
) -> Result<PreviewOutcome, Box<dyn Error>> {
    ensure_sharded_streamed_with_policy(manifest, source_dir, archive, levels, None).await
}

pub async fn ensure_sharded_streamed_ple(
    manifest: &model::Manifest,
    source_dir: &Path,
    archive: &Path,
    levels: u8,
    ple_part_elements: u64,
) -> Result<PreviewOutcome, Box<dyn Error>> {
    ensure_sharded_streamed_with_policy(
        manifest,
        source_dir,
        archive,
        levels,
        Some(ple_part_elements),
    )
    .await
}

async fn ensure_sharded_streamed_with_policy(
    manifest: &model::Manifest,
    source_dir: &Path,
    archive: &Path,
    levels: u8,
    ple_part_elements: Option<u64>,
) -> Result<PreviewOutcome, Box<dyn Error>> {
    if !(1..=8).contains(&levels) {
        return Err("streamed sharded preparation requires 1..=8 KAR levels".into());
    }
    if let Some(limit) = ple_part_elements {
        stream_parts::validate_ple_limit(limit)?;
    }
    preflight_existing_shards(manifest, source_dir, archive, levels)?;
    model::fetch(manifest, source_dir).await?;
    model::verify(manifest, source_dir).await?;
    match fs::symlink_metadata(archive) {
        Ok(metadata) => {
            if !metadata.is_file() || metadata.file_type().is_symlink() {
                return Err("existing KAR path must be a regular file".into());
            }
            let summary = if let Some(limit) = ple_part_elements {
                prepare_preview::verify_sharded_streamed_ple(
                    manifest, source_dir, archive, levels, limit,
                )?
            } else {
                prepare_preview::verify_sharded_streamed(manifest, source_dir, archive, levels)?
            };
            Ok(PreviewOutcome::Reused(summary))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let created = if let Some(limit) = ple_part_elements {
                prepare_preview::prepare_sharded_streamed_ple(
                    manifest, source_dir, archive, levels, limit,
                )?
            } else {
                prepare_preview::prepare_sharded_streamed(manifest, source_dir, archive, levels)?
            };
            if let Some(limit) = ple_part_elements {
                prepare_preview::verify_sharded_streamed_ple(
                    manifest, source_dir, archive, levels, limit,
                )?;
            } else {
                prepare_preview::verify_sharded_streamed(manifest, source_dir, archive, levels)?;
            }
            Ok(PreviewOutcome::Created(created))
        }
        Err(error) => Err(error.into()),
    }
}

/// Reject an impossible new archive before hashing already-present large
/// shards. GGUF metadata is only a rejection hint; fetch/verify still pins
/// every source byte before preparation when the volume has enough space.
fn preflight_existing_shards(
    manifest: &model::Manifest,
    source_dir: &Path,
    archive: &Path,
    levels: u8,
) -> Result<(), Box<dyn Error>> {
    match fs::symlink_metadata(archive) {
        Ok(_) => return Ok(()), // Reusing an archive needs no new payload space.
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let mut minimum = 0u64;
    for shard in &manifest.files {
        let name = Path::new(&shard.name);
        if name.components().count() != 1
            || !matches!(name.components().next(), Some(Component::Normal(_)))
        {
            return Err("invalid model shard name".into());
        }
        let path = source_dir.join(name);
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error.into()),
        };
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(format!("model shard is not a regular file: {}", path.display()).into());
        }
        if metadata.len() != shard.size {
            return Ok(()); // Fetch will reject or resume this shard.
        }
        let index = gguf::tensor_index(&path).map_err(|error| error.to_string())?;
        if index.summary.file_size != shard.size {
            return Err("GGUF shard size differs from manifest".into());
        }
        for tensor in index.tensors {
            let derived_bytes = tensor
                .dimensions
                .iter()
                .try_fold(4u64, |bytes, dim| bytes.checked_mul(*dim))
                .ok_or("GGUF tensor F32 byte count overflow")?;
            minimum = minimum
                .checked_add(prepare_preview::minimum_part_payload_bytes(
                    derived_bytes,
                    levels,
                )?)
                .ok_or("KAR minimum payload size overflow")?;
        }
    }
    let parent = archive
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    model::require_space(parent, minimum)
        .map_err(|error| format!("KAR minimum payload does not fit: {error}").into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[tokio::test]
    async fn full_model_is_rejected_before_creating_a_download_directory() {
        let manifest = model::Manifest::from_spec("qwen-iq3-s").await.unwrap();
        let source_dir = std::env::temp_dir().join(format!(
            "strata-oversized-preview-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        assert!(!source_dir.exists());
        let error =
            ensure_sharded_preview(&manifest, &source_dir, &source_dir.join("model.kar"), 2)
                .await
                .err()
                .unwrap()
                .to_string();
        assert!(error.contains("at most 64 MiB"));
        assert!(!source_dir.exists());
    }
}
