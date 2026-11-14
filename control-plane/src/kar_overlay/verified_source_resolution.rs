//! Resolves which archive serves each tensor name once a base archive and an overlay archive are both fully
//! verified: every replacement is bound to the same virtual-F32 source record of the base, and the result is the
//! per-tensor selection a loader reads. It checks the partition policy and the record directories of both archives.

use super::{
    BaseProvenance, BaseTensor, HashMap, HashSet, OverlayProvenance, OverlayRecord, PartitionPart, PartitionedTensor,
    Path, Resolution, ResolvedRecord, hash_file, kar, parse_digest, read_json, shape_f32_bytes, sidecar_of,
};

/// Verify both complete archives and bind every replacement to the same
/// virtual-F32 source record before a loader selects an archive by tensor name.
pub fn resolve_verified(base_archive: &Path, overlay_archive: &Path) -> Result<Resolution, String> {
    let base: BaseProvenance =
        read_json(sidecar_of(base_archive, "KAR archive has no file name")?)?;
    let overlay: OverlayProvenance =
        read_json(sidecar_of(overlay_archive, "KAR archive has no file name")?)?;
    check_archives(&base, &overlay, base_archive, overlay_archive)?;
    let (base_sources, overlay_sources) =
        verify_directories(&base, &overlay, base_archive, overlay_archive)?;
    check_base_directory(&base, &base_sources)?;
    let replacements = overlay_replacements(&overlay, &overlay_sources)?;
    let records = resolve_records(&base_sources, &overlay_sources, &replacements)?;
    Ok(Resolution {
        schema: "strata-next/verified-kar-overlay-selection-v1",
        base_archive_sha256: base.archive_sha256,
        overlay_archive_sha256: overlay.overlay_archive_sha256,
        replacement_count: replacements.len(),
        records,
    })
}

fn check_archives(
    base: &BaseProvenance,
    overlay: &OverlayProvenance,
    base_archive: &Path,
    overlay_archive: &Path,
) -> Result<(), String> {
    if policy_differs(base, overlay)
        || archives_differ(base, overlay, base_archive, overlay_archive)?
    {
        return Err("base or overlay archive differs from its provenance".into());
    }
    Ok(())
}

fn check_base_directory(
    base: &BaseProvenance,
    base_sources: &[kar::TensorSource],
) -> Result<(), String> {
    let expected = expected_sources(base)?;
    if expected.len() != base_sources.len() {
        return Err("base KAR record count differs from partitioned provenance".into());
    }
    check_base_sources(base_sources, &expected)
}

fn policy_differs(base: &BaseProvenance, overlay: &OverlayProvenance) -> bool {
    !base.supported_partition_policy()
        || overlay.schema != "strata-next/kar-overlay-provenance-v1"
        || overlay.base_archive_sha256 != base.archive_sha256
        || overlay.levels < 2
        || overlay.levels > 8
        || overlay.records.is_empty()
}

fn archives_differ(
    base: &BaseProvenance,
    overlay: &OverlayProvenance,
    base_archive: &Path,
    overlay_archive: &Path,
) -> Result<bool, String> {
    Ok(hex::encode(hash_file(base_archive)?) != base.archive_sha256
        || hex::encode(hash_file(overlay_archive)?) != overlay.overlay_archive_sha256)
}

fn verify_directories(
    base: &BaseProvenance,
    overlay: &OverlayProvenance,
    base_archive: &Path,
    overlay_archive: &Path,
) -> Result<(Vec<kar::TensorSource>, Vec<kar::TensorSource>), String> {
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
    Ok((base_sources, overlay_sources))
}

/// Where one base record lives in the virtual F32 source, and what it must look like.
struct ExpectedSource<'a> {
    offset: u64,
    bytes: u64,
    digest: &'a str,
    dimensions: Option<&'a [u64]>,
}

type ExpectedSources<'a> = HashMap<&'a str, ExpectedSource<'a>>;

/// The records the base KAR directory must hold: every plain tensor and every partition part.
fn expected_sources(base: &BaseProvenance) -> Result<ExpectedSources<'_>, String> {
    let mut recorded_base = HashMap::new();
    for record in &base.tensors {
        if recorded_base.insert(record.name.as_str(), record).is_some() {
            return Err("duplicate base provenance tensor".into());
        }
    }
    let mut expected = HashMap::new();
    let mut partitioned = HashSet::new();
    for parent in &base.partitioned_tensors {
        let original = recorded_base
            .get(parent.parent_name.as_str())
            .ok_or("partitioned parent absent from base provenance")?;
        check_parent_shape(parent, original, &mut partitioned)?;
        add_parts(parent, original, &mut expected)?;
    }
    for record in &base.tensors {
        if !partitioned.contains(record.name.as_str()) {
            add_plain(record, &mut expected)?;
        }
    }
    Ok(expected)
}

fn check_parent_shape<'a>(
    parent: &'a PartitionedTensor,
    original: &BaseTensor,
    partitioned: &mut HashSet<&'a str>,
) -> Result<(), String> {
    if !partitioned.insert(parent.parent_name.as_str())
        || parent.parts.len() < 2
        || parent.parent_dimensions.is_empty()
        || shape_f32_bytes(&parent.parent_dimensions) != Some(original.derived_bytes)
    {
        return Err("invalid partitioned tensor provenance".into());
    }
    Ok(())
}

/// Walk the parts of one parent in order: each must follow the previous one and all must cover the parent.
fn add_parts<'a>(
    parent: &'a PartitionedTensor,
    original: &BaseTensor,
    expected: &mut ExpectedSources<'a>,
) -> Result<(), String> {
    let mut offset = original.derived_offset;
    let mut last_dimension = 0u64;
    for part in &parent.parts {
        check_part_geometry(part, parent, offset)?;
        offset = offset
            .checked_add(part.derived_bytes)
            .ok_or("partitioned tensor offset overflow")?;
        last_dimension = last_dimension
            .checked_add(*part.dimensions.last().unwrap())
            .ok_or("partitioned tensor shape overflow")?;
        let source = ExpectedSource {
            offset: part.derived_offset,
            bytes: part.derived_bytes,
            digest: &part.f32_sha256,
            dimensions: Some(&part.dimensions),
        };
        if expected.insert(part.name.as_str(), source).is_some() {
            return Err("duplicate partitioned tensor part".into());
        }
    }
    check_coverage(parent, original, offset, last_dimension)
}

fn check_part_geometry(
    part: &PartitionPart,
    parent: &PartitionedTensor,
    offset: u64,
) -> Result<(), String> {
    if part.dimensions.len() != parent.parent_dimensions.len()
        || part.dimensions[..part.dimensions.len() - 1]
            != parent.parent_dimensions[..parent.parent_dimensions.len() - 1]
        || shape_f32_bytes(&part.dimensions) != Some(part.derived_bytes)
        || part.derived_offset != offset
    {
        return Err(format!("{}: invalid partition geometry", part.name));
    }
    Ok(())
}

fn check_coverage(
    parent: &PartitionedTensor,
    original: &BaseTensor,
    offset: u64,
    last_dimension: u64,
) -> Result<(), String> {
    if offset
        != original
            .derived_offset
            .checked_add(original.derived_bytes)
            .ok_or("partitioned parent offset overflow")?
        || last_dimension != *parent.parent_dimensions.last().unwrap()
    {
        return Err("partitioned parts do not cover their parent".into());
    }
    Ok(())
}

fn add_plain<'a>(record: &'a BaseTensor, expected: &mut ExpectedSources<'a>) -> Result<(), String> {
    let source = ExpectedSource {
        offset: record.derived_offset,
        bytes: record.derived_bytes,
        digest: &record.f32_sha256,
        dimensions: None,
    };
    if expected.insert(record.name.as_str(), source).is_some() {
        return Err("base provenance record collides with a partition".into());
    }
    Ok(())
}

fn check_base_sources(
    base_sources: &[kar::TensorSource],
    expected: &ExpectedSources<'_>,
) -> Result<(), String> {
    for source in base_sources {
        let record = expected
            .get(source.name.as_str())
            .ok_or("base KAR tensor absent from provenance")?;
        if base_mapping_differs(source, record)? {
            return Err(format!("{}: base source mapping differs", source.name));
        }
    }
    Ok(())
}

fn base_mapping_differs(
    source: &kar::TensorSource,
    record: &ExpectedSource<'_>,
) -> Result<bool, String> {
    Ok(source.digest != parse_digest(record.digest)?
        || source.offset != record.offset
        || source.dtype != 0
        || record
            .dimensions
            .is_some_and(|dims| source.dimensions != dims)
        || shape_f32_bytes(&source.dimensions) != Some(record.bytes))
}

/// Map each overlay source name to its index; every one must match its provenance record.
fn overlay_replacements<'a>(
    overlay: &OverlayProvenance,
    overlay_sources: &'a [kar::TensorSource],
) -> Result<HashMap<&'a str, usize>, String> {
    let mut replacements = HashMap::new();
    for (index, source) in overlay_sources.iter().enumerate() {
        let record = overlay
            .records
            .iter()
            .find(|record| record.name == source.name)
            .ok_or("overlay KAR tensor absent from provenance")?;
        if replacements.insert(source.name.as_str(), index).is_some()
            || overlay_mapping_differs(record, source)
        {
            return Err(format!("{}: overlay source mapping differs", source.name));
        }
    }
    if replacements.len() != overlay.records.len() {
        return Err("duplicate overlay provenance tensor".into());
    }
    Ok(replacements)
}

fn overlay_mapping_differs(record: &OverlayRecord, source: &kar::TensorSource) -> bool {
    record.derived_offset != source.offset
        || record.f32_sha256 != hex::encode(source.digest)
        || record.section_bytes != source.section_bytes
        || !record.relative_l2.is_finite()
        || record.relative_l2 < 0.0
        || source.dtype != 0
}

/// Select, for every base record, the overlay archive when it replaces the record and the base archive otherwise.
fn resolve_records(
    base_sources: &[kar::TensorSource],
    overlay_sources: &[kar::TensorSource],
    replacements: &HashMap<&str, usize>,
) -> Result<Vec<ResolvedRecord>, String> {
    let mut records = Vec::with_capacity(base_sources.len());
    for (index, source) in base_sources.iter().enumerate() {
        let replacement = replacements.get(source.name.as_str()).copied();
        if let Some(overlay_index) = replacement {
            check_same_source(&overlay_sources[overlay_index], source)?;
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
    Ok(records)
}

fn check_same_source(
    selected: &kar::TensorSource,
    source: &kar::TensorSource,
) -> Result<(), String> {
    if selected.digest != source.digest
        || selected.offset != source.offset
        || selected.dimensions != source.dimensions
    {
        return Err(format!(
            "{}: overlay replaces a different source tensor",
            source.name
        ));
    }
    Ok(())
}
