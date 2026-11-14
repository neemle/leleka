//! The sampling step of the KAR quality report: picks the sampled windows of every tensor, decodes them from the
//! archive and compares them with the source, and writes the report file. Also parses the SHA-256 digests the
//! provenance records.

use super::{
    File, Path, RecordError, Report, SAMPLE_ELEMENTS, SampleWindow, VerifiedRangeDecoder, Write, derived_mixed, gguf,
    kar_shard_plan, sample,
};

pub(super) fn parse_digest(value: &str) -> Result<[u8; 32], String> {
    hex::decode(value)
        .map_err(|error| error.to_string())?
        .try_into()
        .map_err(|_| "SHA-256 digest is not 32 bytes".into())
}

/// The verified source of an analysis: its directory, its fingerprint and the planned parts of every tensor.
#[derive(Clone, Copy)]
pub(super) struct SourceShards<'a> {
    pub(super) dir: &'a Path,
    pub(super) identity: &'a derived_mixed::ShardedIdentity,
    pub(super) parts: &'a [Vec<kar_shard_plan::PartIdentity>],
}

fn sample_all(
    source: SourceShards<'_>,
    decoder: &mut VerifiedRangeDecoder,
    levels: u8,
) -> Result<Vec<RecordError>, String> {
    let SourceShards {
        dir: source_dir,
        identity,
        parts,
    } = source;
    let mut records = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    let mut number = 0usize;
    for shard in &identity.shards {
        let path = source_dir.join(&shard.name);
        let index = gguf::tensor_index(&path).map_err(|error| error.to_string())?;
        let mut source = File::open(&path).map_err(|error| error.to_string())?;
        let mut sampler = sample::Sampler {
            source: &mut source,
            decoder: &mut *decoder,
            levels,
        };
        sampler.shard(&index, &parts[number..], &mut records)?;
        number += index.tensors.len();
    }
    if number != parts.len() || records.len() != parts.iter().map(Vec::len).sum::<usize>() {
        return Err("KAR source records changed during analysis".into());
    }
    Ok(records)
}

pub(super) fn sample_records(
    source: SourceShards<'_>,
    mut decoder: VerifiedRangeDecoder,
    levels: u8,
    archive_sha256: String,
    verification: &'static str,
) -> Result<Report, String> {
    let records = sample_all(source, &mut decoder, levels)?;
    Ok(Report {
        schema: "strata-next/kar-sampled-distortion-v1",
        archive_sha256,
        derived_f32_sha256: hex::encode(source.identity.derived_sha256),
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
