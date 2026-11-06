//! Moved out of the parent module by STRA-338: fn parse_digest, fn sample_records, fn sample_windows, fn write_report.

#[allow(unused_imports)]
use super::*;

pub(super) fn parse_digest(value: &str) -> Result<[u8; 32], String> {
    hex::decode(value)
        .map_err(|error| error.to_string())?
        .try_into()
        .map_err(|_| "SHA-256 digest is not 32 bytes".into())
}

pub(super) fn sample_records(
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

/// Where the sample windows start: the head, plus the block-aligned middle and the tail when the tensor is long.
fn sample_starts(elements: u64, count: u64, block_elements: u64) -> Vec<u64> {
    let end = elements - count;
    if elements >= 3 * count {
        vec![0, end / 2 / block_elements * block_elements, end]
    } else if elements >= 2 * count {
        vec![0, end]
    } else {
        vec![0]
    }
}

pub(super) fn sample_windows(
    elements: u64,
    block_elements: u64,
) -> Result<Vec<SampleWindow>, String> {
    if elements == 0 || block_elements == 0 || !elements.is_multiple_of(block_elements) {
        return Err("invalid GGUF sample geometry".into());
    }
    let count = elements.min(SAMPLE_ELEMENTS);
    if !count.is_multiple_of(block_elements) {
        return Err("GGUF block is larger than quality sample".into());
    }
    let mut result = Vec::new();
    for start in sample_starts(elements, count, block_elements) {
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
