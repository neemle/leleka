//! Moved out of the parent module by STRA-338: fn prepare_sharded_streamed_with_policy.

#[allow(unused_imports)]
use super::*;

pub(super) fn prepare_sharded_streamed_with_policy(
    manifest: &Manifest,
    source_dir: &Path,
    destination: &Path,
    levels: u8,
    max_part_elements: u64,
    ple_part_elements: Option<u64>,
) -> Result<PreviewSummary, String> {
    if !(1..=8).contains(&levels) {
        return Err("streamed sharded preparation requires 1..=8 KAR levels".into());
    }
    if fs::symlink_metadata(destination).is_ok()
        || fs::symlink_metadata(provenance_path(destination)?).is_ok()
    {
        return Err("KAR archive or provenance destination already exists".into());
    }
    let identity = derived_mixed::fingerprint_shards(manifest, source_dir)?;
    let archive_parts = if let Some(limit) = ple_part_elements {
        stream_parts::plan_shards_with_ple_limit(&identity, source_dir, limit)?
    } else {
        stream_parts::plan_shards_with_limit(&identity, source_dir, max_part_elements)?
    };
    let archive_tensor_count = archive_parts.iter().map(Vec::len).sum::<usize>();
    if archive_tensor_count == 0 || archive_tensor_count > 100_000 {
        return Err("streamed sharded tensor count exceeds KAR-2 limits".into());
    }
    // Every nested part stores at least `levels` four-byte plane words per
    // 32 values; a RAW fallback stores four bytes per value. The smaller of
    // these is a safe lower bound before section files are created. Passing
    // this gate does not guarantee enough space for scales and metadata.
    let minimum_payload_bytes = archive_parts
        .iter()
        .flat_map(|parts| parts.iter())
        .try_fold(0u64, |sum, part| {
            sum.checked_add(minimum_part_payload_bytes(part.derived_bytes, levels)?)
                .ok_or_else(|| "KAR minimum payload size overflow".to_string())
        })?;
    let destination_parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    model::require_space(destination_parent, minimum_payload_bytes)
        .map_err(|error| format!("KAR minimum payload does not fit: {error}"))?;
    let staging_path = destination.with_file_name(format!(
        "{}.stream-parts-{}",
        destination
            .file_name()
            .ok_or("KAR destination has no file name")?
            .to_string_lossy(),
        std::process::id()
    ));
    fs::create_dir(&staging_path).map_err(|error| error.to_string())?;
    let staging = StagingDir(staging_path);
    let mut architecture = None::<String>;
    let mut prepared = Vec::with_capacity(archive_tensor_count);
    let mut maximum_relative_l2 = 0.0f64;
    let mut tensor_distortions = Vec::with_capacity(archive_tensor_count);
    let mut number = 0usize;
    for shard in &identity.shards {
        let path = source_dir.join(&shard.name);
        let index = gguf::tensor_index(&path).map_err(|error| error.to_string())?;
        if let Some(shard_architecture) = index.summary.architecture.as_deref() {
            if architecture
                .as_deref()
                .is_some_and(|expected| expected != shard_architecture)
            {
                return Err("GGUF shard architectures differ".into());
            }
            architecture.get_or_insert_with(|| shard_architecture.to_owned());
        }
        if index.tensors.len() != shard.tensor_count || index.summary.file_size != shard.gguf_bytes
        {
            return Err("GGUF shard changed after identity derivation".into());
        }
        let mut source = File::open(&path).map_err(|error| error.to_string())?;
        for tensor in &index.tensors {
            if tensor.dimensions.len() > 4 {
                return Err(format!(
                    "{}: KAR-2 supports up to four dimensions",
                    tensor.name
                ));
            }
            let elements = tensor
                .dimensions
                .iter()
                .try_fold(1u64, |count, dim| count.checked_mul(*dim))
                .ok_or("GGUF tensor element count overflow")?;
            let derived = &identity.tensors[number];
            if derived.name != tensor.name
                || derived.source_kind != tensor.kind
                || derived.derived_bytes
                    != elements
                        .checked_mul(4)
                        .ok_or("F32 tensor byte count overflow")?
            {
                return Err(format!("{}: sharded tensor identity mismatch", tensor.name));
            }
            let absolute_base = index
                .summary
                .data_start
                .checked_add(tensor.offset)
                .ok_or("GGUF tensor offset overflow")?;
            for part in &archive_parts[number] {
                let absolute = absolute_base
                    .checked_add(part.source_byte_offset)
                    .ok_or("GGUF part offset overflow")?;
                let sample = kar_sample::sample_normalized(
                    &mut source,
                    absolute,
                    part.source_kind,
                    part.source_bytes,
                    part.derived_bytes / 4,
                    part.source_sha256,
                    kar_sample::MAX_SAMPLE_VALUES,
                )?;
                let calibration = kar_codec::fit_topdown(&sample, levels).ok();
                let section_path = staging.0.join(format!("{:06}.section", prepared.len()));
                let (section_bytes, section_digest, nested, relative_l2) =
                    if let Some(calibration) = calibration {
                        let result = kar_stream_encode::encode_section(
                            &mut source,
                            absolute,
                            part.source_kind,
                            part.source_bytes,
                            part.derived_bytes / 4,
                            &calibration,
                            &section_path,
                        )?;
                        if result.source_digest != part.source_sha256
                            || result.derived_digest != part.f32_sha256
                        {
                            return Err(format!(
                                "{}: streamed source or F32 digest mismatch",
                                part.name
                            ));
                        }
                        (result.bytes, result.digest, true, result.relative_l2)
                    } else {
                        let result = spool_raw_f32(
                            &mut source,
                            absolute,
                            part.source_kind,
                            part.source_bytes,
                            &section_path,
                        )?;
                        if result.0 != part.source_sha256
                            || result.1 != part.f32_sha256
                            || result.2 != part.derived_bytes
                        {
                            return Err(format!(
                                "{}: streamed RAW source or F32 digest mismatch",
                                part.name
                            ));
                        }
                        (result.2, result.1, false, 0.0)
                    };
                maximum_relative_l2 = maximum_relative_l2.max(relative_l2);
                tensor_distortions.push(TensorDistortion {
                    name: part.name.clone(),
                    relative_l2,
                    source_kind: part.source_kind,
                    section_bytes,
                });
                prepared.push(StreamedTensor {
                    prepared: PreparedTensor {
                        name: part.name.clone(),
                        dims: part.dimensions.clone(),
                        source_digest: part.f32_sha256,
                        source_offset: part.derived_offset,
                        section_path,
                        section_bytes,
                        section_digest,
                    },
                    nested,
                });
            }
            number += 1;
        }
        if source.metadata().map_err(|error| error.to_string())?.len() != shard.gguf_bytes
            || hash_file(&path)? != shard.gguf_sha256
        {
            return Err(format!(
                "{}: GGUF shard changed during preparation",
                shard.name
            ));
        }
    }
    let tensors = prepared
        .iter()
        .map(|entry| {
            let tensor = &entry.prepared;
            kar_writer::Tensor {
                name: &tensor.name,
                dims: &tensor.dims,
                source_dtype: 0,
                source_digest: tensor.source_digest,
                source_offset: tensor.source_offset,
                data: if entry.nested {
                    kar_writer::TensorData::NestedFile {
                        group: 32,
                        nesting: 0,
                        planes_min: 1,
                        planes_max: levels,
                        levels,
                        path: &tensor.section_path,
                        offset: 0,
                        bytes: tensor.section_bytes,
                        digest: tensor.section_digest,
                    }
                } else {
                    kar_writer::TensorData::RawFile {
                        path: &tensor.section_path,
                        offset: 0,
                        bytes: tensor.section_bytes,
                    }
                },
            }
        })
        .collect::<Vec<_>>();
    let builder = if let Some(limit) = ple_part_elements {
        format!(
            "strata-next/experimental-sharded-stream-v5:g32:l{levels}:sample65536:plepart{limit}"
        )
    } else {
        format!("strata-next/experimental-sharded-stream-v4:g32:l{levels}:sample65536")
    };
    let source_identity = kar_writer::SourceIdentity {
        name: "gguf-shards#derived-f32-le-v4",
        architecture: architecture
            .as_deref()
            .ok_or("GGUF shards have no architecture")?,
        builder: &builder,
        digest: identity.derived_sha256,
        total_elements: identity.derived_bytes / 4,
        bytes: identity.derived_bytes,
    };
    let archive =
        kar_writer::write_archive_consuming_files(destination, &source_identity, &tensors)?;
    let archive_digest = hash_file(destination)?;
    let provenance_path = provenance_path(destination)?;
    let mut provenance = sharded_provenance_value(&identity, archive_digest);
    provenance["schema"] = serde_json::json!(if ple_part_elements.is_some() {
        "strata-next/sharded-stream-provenance-v5"
    } else {
        "strata-next/sharded-stream-provenance-v4"
    });
    provenance["derivation"] =
        serde_json::json!("strata-next/gguf-shards-to-f32-le-v4:ggml-3cf03257");
    provenance["levels"] = serde_json::json!(levels);
    provenance["sampling"] = serde_json::json!("digest-seeded-65536-normalized-v1");
    provenance["partitioned_tensors"] = partitioned_provenance(&archive_parts);
    if let Some(limit) = ple_part_elements {
        provenance["ple_part_elements"] = serde_json::json!(limit);
    }
    if let Err(error) = write_provenance(&provenance_path, &provenance) {
        let _ = fs::remove_file(destination);
        return Err(error);
    }
    Ok(PreviewSummary {
        archive,
        archive_digest,
        maximum_relative_l2,
        tensor_distortions,
        provenance_path: Some(provenance_path),
    })
}
