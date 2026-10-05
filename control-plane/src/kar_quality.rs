//! Sampled reconstruction diagnostics for a verified sharded KAR archive.
//! These measurements do not substitute for a full-model quality gate.

use std::{collections::HashMap, fs::File, io::Write, path::Path};

use serde::{Deserialize, Serialize};

use crate::{
    derived_mixed, gguf, gguf_f32_stream,
    kar::{self, VerifiedRangeDecoder},
    model::Manifest,
    prepare_preview, stream_parts,
};

const SAMPLE_ELEMENTS: u64 = 4096;

#[derive(Serialize)]
pub struct Report {
    pub schema: &'static str,
    pub archive_sha256: String,
    pub derived_f32_sha256: String,
    pub levels: u8,
    pub method: &'static str,
    pub verification: &'static str,
    pub records: Vec<RecordError>,
}

#[derive(Deserialize)]
struct Provenance {
    schema: String,
    archive_sha256: String,
    derived_f32_sha256: String,
    derived_f32_bytes: u64,
    levels: u8,
    shards: Vec<ProvenanceShard>,
    tensors: Vec<ProvenanceTensor>,
    partitioned_tensors: Vec<ProvenancePartition>,
}

#[derive(Deserialize)]
struct ProvenanceShard {
    name: String,
    gguf_sha256: String,
    gguf_bytes: u64,
    tensor_count: usize,
}

#[derive(Deserialize)]
struct ProvenanceTensor {
    name: String,
    source_kind: u32,
    source_sha256: String,
    derived_offset: u64,
    derived_bytes: u64,
    f32_sha256: String,
}

#[derive(Deserialize)]
struct ProvenancePartition {
    parent_name: String,
    source_kind: u32,
    parts: Vec<ProvenancePart>,
}

#[derive(Deserialize)]
struct ProvenancePart {
    name: String,
    dimensions: Vec<u64>,
    source_byte_offset: u64,
    source_bytes: u64,
    source_sha256: String,
    derived_offset: u64,
    derived_bytes: u64,
    f32_sha256: String,
}

#[derive(Serialize)]
pub struct RecordError {
    pub name: String,
    pub parent_name: String,
    pub source_kind: u32,
    pub elements: u64,
    pub sampled_elements: u64,
    pub relative_l2: f64,
    pub windows: Vec<SampleWindow>,
}

#[derive(Serialize)]
pub struct SampleWindow {
    pub start: u64,
    pub elements: u64,
}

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

fn parse_digest(value: &str) -> Result<[u8; 32], String> {
    hex::decode(value)
        .map_err(|error| error.to_string())?
        .try_into()
        .map_err(|_| "SHA-256 digest is not 32 bytes".into())
}

fn sample_records(
    source_dir: &Path,
    identity: &derived_mixed::ShardedIdentity,
    parts: &[Vec<stream_parts::PartIdentity>],
    mut decoder: VerifiedRangeDecoder,
    levels: u8,
    archive_sha256: String,
    verification: &'static str,
) -> Result<Report, String> {
    let mut records = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    let mut number = 0usize;
    for shard in &identity.shards {
        let path = source_dir.join(&shard.name);
        let index = gguf::tensor_index(&path).map_err(|error| error.to_string())?;
        let mut source = File::open(&path).map_err(|error| error.to_string())?;
        for tensor in &index.tensors {
            let group = parts.get(number).ok_or("KAR source part count changed")?;
            for part in group {
                let (block_elements, block_bytes) =
                    gguf::block_geometry(part.source_kind).ok_or("unsupported GGUF source kind")?;
                let elements = part.derived_bytes / 4;
                let windows = sample_windows(elements, block_elements)?;
                let mut error_sum = 0.0f64;
                let mut reference_sum = 0.0f64;
                let mut sampled_elements = 0u64;
                for window in &windows {
                    let absolute = index
                        .summary
                        .data_start
                        .checked_add(tensor.offset)
                        .and_then(|offset| offset.checked_add(part.source_byte_offset))
                        .and_then(|offset| {
                            offset.checked_add(window.start / block_elements * block_bytes)
                        })
                        .ok_or("GGUF sample offset overflow")?;
                    let source_bytes = window.elements / block_elements * block_bytes;
                    let mut original = Vec::with_capacity(window.elements as usize);
                    let decoded_bytes = gguf_f32_stream::visit(
                        &mut source,
                        absolute,
                        part.source_kind,
                        source_bytes,
                        |_, f32_bytes| {
                            original.extend(
                                f32_bytes
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .map(|word| f32::from_le_bytes(*word)),
                            );
                            Ok(())
                        },
                    )?;
                    if decoded_bytes != window.elements * 4
                        || original.len() != window.elements as usize
                    {
                        return Err(format!("{}: GGUF sample shape changed", part.name));
                    }
                    let reconstructed = decoder.decode_range(
                        &part.name,
                        levels,
                        window.start as usize,
                        window.elements as usize,
                    )?;
                    if reconstructed.len() != original.len() {
                        return Err(format!("{}: KAR sample shape changed", part.name));
                    }
                    for (expected, actual) in original.iter().zip(&reconstructed) {
                        let delta = f64::from(*expected) - f64::from(*actual);
                        error_sum += delta * delta;
                        reference_sum += f64::from(*expected).powi(2);
                    }
                    sampled_elements += window.elements;
                }
                let relative_l2 = if reference_sum == 0.0 {
                    error_sum.sqrt()
                } else {
                    (error_sum / reference_sum).sqrt()
                };
                if !relative_l2.is_finite() {
                    return Err(format!("{}: non-finite KAR sample error", part.name));
                }
                records.push(RecordError {
                    name: part.name.clone(),
                    parent_name: part.parent_name.clone(),
                    source_kind: part.source_kind,
                    elements,
                    sampled_elements,
                    relative_l2,
                    windows,
                });
            }
            number += 1;
        }
    }
    if number != parts.len() || records.len() != parts.iter().map(Vec::len).sum::<usize>() {
        return Err("KAR source records changed during analysis".into());
    }
    Ok(Report {
        schema: "strata-next/kar-sampled-distortion-v1",
        archive_sha256,
        derived_f32_sha256: hex::encode(identity.derived_sha256),
        levels,
        method: "nonoverlapping-first-middle-last-aligned-4096-v2",
        verification,
        records,
    })
}

fn sample_windows(elements: u64, block_elements: u64) -> Result<Vec<SampleWindow>, String> {
    if elements == 0 || block_elements == 0 || !elements.is_multiple_of(block_elements) {
        return Err("invalid GGUF sample geometry".into());
    }
    let count = elements.min(SAMPLE_ELEMENTS);
    if !count.is_multiple_of(block_elements) {
        return Err("GGUF block is larger than quality sample".into());
    }
    let end = elements - count;
    let starts = if elements >= 3 * count {
        vec![0, end / 2 / block_elements * block_elements, end]
    } else if elements >= 2 * count {
        vec![0, end]
    } else {
        vec![0]
    };
    let mut result = Vec::new();
    for start in starts {
        if result
            .iter()
            .all(|window: &SampleWindow| window.start != start)
        {
            result.push(SampleWindow {
                start,
                elements: count,
            });
        }
    }
    Ok(result)
}

pub fn write_report(path: &Path, report: &Report) -> Result<(), String> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| error.to_string())?;
    let result = (|| -> Result<(), String> {
        serde_json::to_writer_pretty(&mut file, report).map_err(|error| error.to_string())?;
        file.write_all(b"\n").map_err(|error| error.to_string())?;
        file.sync_all().map_err(|error| error.to_string())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(path);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_windows_are_bounded_and_distinct() {
        assert_eq!(sample_windows(256, 256).unwrap().len(), 1);
        assert_eq!(sample_windows(5000, 1).unwrap().len(), 1);
        assert_eq!(sample_windows(8192, 256).unwrap().len(), 2);
        let windows = sample_windows(32_000, 256).unwrap();
        assert_eq!(windows.len(), 3);
        assert!(windows.iter().all(|window| {
            window.start.is_multiple_of(256)
                && window.elements == 4096
                && window.start + window.elements <= 32_000
        }));
    }
}
