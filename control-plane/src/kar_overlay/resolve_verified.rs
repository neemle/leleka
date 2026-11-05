//! Moved out of the parent module by STRA-338: fn resolve_verified.

#[allow(unused_imports)]
use super::*;

/// Verify both complete archives and bind every replacement to the same
/// virtual-F32 source record before a loader selects an archive by tensor name.
pub fn resolve_verified(base_archive: &Path, overlay_archive: &Path) -> Result<Resolution, String> {
    let sidecar = |path: &Path| -> Result<PathBuf, String> {
        let name = path.file_name().ok_or("KAR archive has no file name")?;
        Ok(path.with_file_name(format!("{}.provenance.json", name.to_string_lossy())))
    };
    let base: BaseProvenance = serde_json::from_reader(
        File::open(sidecar(base_archive)?).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    let overlay: OverlayProvenance = serde_json::from_reader(
        File::open(sidecar(overlay_archive)?).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    if !base.supported_partition_policy()
        || overlay.schema != "strata-next/kar-overlay-provenance-v1"
        || overlay.base_archive_sha256 != base.archive_sha256
        || overlay.levels < 2
        || overlay.levels > 8
        || overlay.records.is_empty()
        || hex::encode(hash_file(base_archive)?) != base.archive_sha256
        || hex::encode(hash_file(overlay_archive)?) != overlay.overlay_archive_sha256
    {
        return Err("base or overlay archive differs from its provenance".into());
    }
    let (base_summary, base_sources) = kar::verify_with_sources(base_archive)?;
    let (overlay_summary, overlay_sources) = kar::verify_with_sources(overlay_archive)?;
    if base_summary.source_digest != parse_digest(&base.derived_f32_sha256)?
        || overlay_summary.source_digest != base_summary.source_digest
        || base_summary.source_bytes != base.derived_f32_bytes
        || overlay_summary.source_bytes != base_summary.source_bytes
        || overlay_sources.len() != overlay.records.len()
    {
        return Err("KAR directory differs from virtual-F32 provenance".into());
    }
    let mut recorded_base = HashMap::new();
    for record in &base.tensors {
        if recorded_base.insert(record.name.as_str(), record).is_some() {
            return Err("duplicate base provenance tensor".into());
        }
    }
    struct ExpectedSource<'a> {
        offset: u64,
        bytes: u64,
        digest: &'a str,
        dimensions: Option<&'a [u64]>,
    }
    let mut expected = HashMap::new();
    let mut partitioned = HashSet::new();
    for parent in &base.partitioned_tensors {
        let original = recorded_base
            .get(parent.parent_name.as_str())
            .ok_or("partitioned parent absent from base provenance")?;
        if !partitioned.insert(parent.parent_name.as_str())
            || parent.parts.len() < 2
            || parent.parent_dimensions.is_empty()
            || parent
                .parent_dimensions
                .iter()
                .try_fold(1u64, |n, dim| n.checked_mul(*dim))
                .and_then(|n| n.checked_mul(4))
                != Some(original.derived_bytes)
        {
            return Err("invalid partitioned tensor provenance".into());
        }
        let mut offset = original.derived_offset;
        let mut last_dimension = 0u64;
        for part in &parent.parts {
            if part.dimensions.len() != parent.parent_dimensions.len()
                || part.dimensions[..part.dimensions.len() - 1]
                    != parent.parent_dimensions[..parent.parent_dimensions.len() - 1]
                || part
                    .dimensions
                    .iter()
                    .try_fold(1u64, |n, dim| n.checked_mul(*dim))
                    .and_then(|n| n.checked_mul(4))
                    != Some(part.derived_bytes)
                || part.derived_offset != offset
            {
                return Err(format!("{}: invalid partition geometry", part.name));
            }
            offset = offset
                .checked_add(part.derived_bytes)
                .ok_or("partitioned tensor offset overflow")?;
            last_dimension = last_dimension
                .checked_add(*part.dimensions.last().unwrap())
                .ok_or("partitioned tensor shape overflow")?;
            if expected
                .insert(
                    part.name.as_str(),
                    ExpectedSource {
                        offset: part.derived_offset,
                        bytes: part.derived_bytes,
                        digest: &part.f32_sha256,
                        dimensions: Some(&part.dimensions),
                    },
                )
                .is_some()
            {
                return Err("duplicate partitioned tensor part".into());
            }
        }
        if offset
            != original
                .derived_offset
                .checked_add(original.derived_bytes)
                .ok_or("partitioned parent offset overflow")?
            || last_dimension != *parent.parent_dimensions.last().unwrap()
        {
            return Err("partitioned parts do not cover their parent".into());
        }
    }
    for record in &base.tensors {
        if partitioned.contains(record.name.as_str()) {
            continue;
        }
        if expected
            .insert(
                record.name.as_str(),
                ExpectedSource {
                    offset: record.derived_offset,
                    bytes: record.derived_bytes,
                    digest: &record.f32_sha256,
                    dimensions: None,
                },
            )
            .is_some()
        {
            return Err("base provenance record collides with a partition".into());
        }
    }
    if expected.len() != base_sources.len() {
        return Err("base KAR record count differs from partitioned provenance".into());
    }
    for source in &base_sources {
        let record = expected
            .get(source.name.as_str())
            .ok_or("base KAR tensor absent from provenance")?;
        if source.digest != parse_digest(record.digest)?
            || source.offset != record.offset
            || source.dtype != 0
            || record
                .dimensions
                .is_some_and(|dims| source.dimensions != dims)
            || source
                .dimensions
                .iter()
                .try_fold(1u64, |n, dim| n.checked_mul(*dim))
                .and_then(|n| n.checked_mul(4))
                != Some(record.bytes)
        {
            return Err(format!("{}: base source mapping differs", source.name));
        }
    }
    let mut replacements = HashMap::new();
    for (index, source) in overlay_sources.iter().enumerate() {
        let record = overlay
            .records
            .iter()
            .find(|record| record.name == source.name)
            .ok_or("overlay KAR tensor absent from provenance")?;
        if replacements.insert(source.name.as_str(), index).is_some()
            || record.derived_offset != source.offset
            || record.f32_sha256 != hex::encode(source.digest)
            || record.section_bytes != source.section_bytes
            || !record.relative_l2.is_finite()
            || record.relative_l2 < 0.0
            || source.dtype != 0
        {
            return Err(format!("{}: overlay source mapping differs", source.name));
        }
    }
    if replacements.len() != overlay.records.len() {
        return Err("duplicate overlay provenance tensor".into());
    }
    let mut records = Vec::with_capacity(base_sources.len());
    for (index, source) in base_sources.iter().enumerate() {
        let replacement = replacements.get(source.name.as_str()).copied();
        if let Some(overlay_index) = replacement {
            let selected = &overlay_sources[overlay_index];
            if selected.digest != source.digest
                || selected.offset != source.offset
                || selected.dimensions != source.dimensions
            {
                return Err(format!(
                    "{}: overlay replaces a different source tensor",
                    source.name
                ));
            }
        }
        records.push(ResolvedRecord {
            name: source.name.clone(),
            archive: if replacement.is_some() {
                "overlay"
            } else {
                "base"
            },
            archive_index: replacement.unwrap_or(index),
            source_offset: source.offset,
            source_sha256: hex::encode(source.digest),
            dimensions: source.dimensions.clone(),
        });
    }
    Ok(Resolution {
        schema: "strata-next/verified-kar-overlay-selection-v1",
        base_archive_sha256: base.archive_sha256,
        overlay_archive_sha256: overlay.overlay_archive_sha256,
        replacement_count: replacements.len(),
        records,
    })
}
