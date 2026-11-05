//! Moved out of the parent module by STRA-338: fn encode_preview_tensor, fn verify_iq3, fn verify_mixed, fn verify_sharded, fn verify_sharded_streamed, fn verify_sharded_streamed_ple ....

#[allow(unused_imports)]
use super::*;

pub(super) fn encode_preview_tensor(
    name: &str,
    dimensions: &[u64],
    weights: &[f32],
    source_digest: [u8; 32],
    source_offset: u64,
    section_path: &Path,
    levels: u8,
) -> Result<(PreparedTensor, f64), String> {
    let normalized = kar_codec::normalize_for_calibration(weights, 32)?;
    let calibration = kar_codec::fit_topdown(&normalized.values, levels)?;
    let encoded = kar_codec::encode_with_boundaries(weights, 32, &calibration.boundaries, levels)?;
    let plane_refs = encoded.planes.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let mut decoded = vec![0.0f32; weights.len()];
    kar_codec::decode_range(
        &encoded.scales,
        &calibration.books[usize::from(levels) - 1],
        &plane_refs,
        32,
        0,
        &mut decoded,
    )?;
    let (error_sum, reference_sum) = weights.iter().zip(&decoded).fold(
        (0.0f64, 0.0f64),
        |(error_sum, reference_sum), (original, rebuilt)| {
            let delta = f64::from(*original) - f64::from(*rebuilt);
            (
                error_sum + delta * delta,
                reference_sum + f64::from(*original).powi(2),
            )
        },
    );
    let relative_l2 = if reference_sum == 0.0 {
        error_sum.sqrt()
    } else {
        (error_sum / reference_sum).sqrt()
    };
    let books = calibration
        .books
        .iter()
        .map(Vec::as_slice)
        .collect::<Vec<_>>();
    let coded_tensor = kar_writer::Tensor {
        name,
        dims: dimensions,
        source_dtype: 0,
        source_digest,
        source_offset,
        data: kar_writer::TensorData::Nested {
            group: 32,
            nesting: 0,
            planes_min: 1,
            planes_max: levels,
            scales: &encoded.scales,
            books: &books,
            planes: &plane_refs,
        },
    };
    let section = kar_writer::write_nested_section(section_path, &coded_tensor)?;
    Ok((
        PreparedTensor {
            name: name.to_owned(),
            dims: dimensions.to_vec(),
            source_digest,
            source_offset,
            section_path: section_path.to_path_buf(),
            section_bytes: section.bytes,
            section_digest: section.digest,
        },
        relative_l2,
    ))
}

pub fn verify_iq3(source_path: &Path, archive_path: &Path) -> Result<kar::Summary, String> {
    verify_derived(source_path, archive_path, PreviewKind::Iq3)
}

pub fn verify_mixed(source_path: &Path, archive_path: &Path) -> Result<kar::Summary, String> {
    verify_derived(source_path, archive_path, PreviewKind::Mixed)
}

pub fn verify_sharded(
    manifest: &Manifest,
    source_dir: &Path,
    archive_path: &Path,
) -> Result<kar::Summary, String> {
    verify_sharded_inner(
        manifest,
        source_dir,
        archive_path,
        None,
        stream_parts::MAX_PART_ELEMENTS,
        None,
    )
}

pub fn verify_sharded_streamed(
    manifest: &Manifest,
    source_dir: &Path,
    archive_path: &Path,
    levels: u8,
) -> Result<kar::Summary, String> {
    if !(1..=8).contains(&levels) {
        return Err("streamed sharded verification requires 1..=8 KAR levels".into());
    }
    verify_sharded_inner(
        manifest,
        source_dir,
        archive_path,
        Some(levels),
        stream_parts::MAX_PART_ELEMENTS,
        None,
    )
}

pub fn verify_sharded_streamed_ple(
    manifest: &Manifest,
    source_dir: &Path,
    archive_path: &Path,
    levels: u8,
    ple_part_elements: u64,
) -> Result<kar::Summary, String> {
    stream_parts::validate_ple_limit(ple_part_elements)?;
    if !(1..=8).contains(&levels) {
        return Err("streamed sharded verification requires 1..=8 KAR levels".into());
    }
    verify_sharded_inner(
        manifest,
        source_dir,
        archive_path,
        Some(levels),
        stream_parts::MAX_PART_ELEMENTS,
        Some(ple_part_elements),
    )
}

pub(super) fn verify_sharded_inner(
    manifest: &Manifest,
    source_dir: &Path,
    archive_path: &Path,
    streamed_levels: Option<u8>,
    max_part_elements: u64,
    ple_part_elements: Option<u64>,
) -> Result<kar::Summary, String> {
    let identity = derived_mixed::fingerprint_shards(manifest, source_dir)?;
    let archive_parts = if streamed_levels.is_some() {
        Some(if let Some(limit) = ple_part_elements {
            stream_parts::plan_shards_with_ple_limit(&identity, source_dir, limit)?
        } else {
            stream_parts::plan_shards_with_limit(&identity, source_dir, max_part_elements)?
        })
    } else {
        None
    };
    let (summary, sources) = kar::verify_with_sources(archive_path)?;
    let expected_count = archive_parts
        .as_ref()
        .map_or(identity.tensors.len(), |parts| {
            parts.iter().map(Vec::len).sum()
        });
    if summary.source_digest != identity.derived_sha256
        || summary.source_bytes != identity.derived_bytes
        || summary.source_total_elements.checked_mul(4) != Some(identity.derived_bytes)
        || sources.len() != expected_count
    {
        return Err("KAR header differs from sharded derived source".into());
    }
    if let Some(parts) = &archive_parts {
        for (record, part) in sources.iter().zip(parts.iter().flatten()) {
            let record_bytes = record
                .dimensions
                .iter()
                .try_fold(4u64, |size, dim| size.checked_mul(*dim))
                .ok_or("KAR tensor source byte count overflow")?;
            if record.name != part.name
                || record.dimensions != part.dimensions
                || record.dtype != 0
                || record.digest != part.f32_sha256
                || record.offset != part.derived_offset
                || record_bytes != part.derived_bytes
            {
                return Err(format!("{}: sharded KAR part source mismatch", part.name));
            }
        }
    } else {
        for (record, tensor) in sources.iter().zip(&identity.tensors) {
            let record_bytes = record
                .dimensions
                .iter()
                .try_fold(4u64, |size, dim| size.checked_mul(*dim))
                .ok_or("KAR tensor source byte count overflow")?;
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
        }
    }
    let archive_digest = hash_file(archive_path)?;
    let provenance = provenance_path(archive_path)?;
    let file = File::open(provenance).map_err(|error| error.to_string())?;
    let recorded: serde_json::Value =
        serde_json::from_reader(file).map_err(|error| error.to_string())?;
    let mut expected = sharded_provenance_value(&identity, archive_digest);
    if let Some(levels) = streamed_levels {
        if summary.max_planes > levels {
            return Err("KAR stream levels exceed declared preparation level".into());
        }
        expected["schema"] = serde_json::json!(if ple_part_elements.is_some() {
            "strata-next/sharded-stream-provenance-v5"
        } else {
            "strata-next/sharded-stream-provenance-v4"
        });
        expected["derivation"] =
            serde_json::json!("strata-next/gguf-shards-to-f32-le-v4:ggml-3cf03257");
        expected["levels"] = serde_json::json!(levels);
        expected["sampling"] = serde_json::json!("digest-seeded-65536-normalized-v1");
        expected["partitioned_tensors"] = partitioned_provenance(
            archive_parts
                .as_ref()
                .ok_or("missing streamed KAR part plan")?,
        );
        if let Some(limit) = ple_part_elements {
            expected["ple_part_elements"] = serde_json::json!(limit);
        }
    }
    if recorded != expected {
        return Err(
            "sharded provenance differs from source, archive, or preparation policy".into(),
        );
    }
    Ok(summary)
}
