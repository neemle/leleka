//! Moved out of the parent module by STRA-338: fn compare, fn write_comparison, fn parse_digest, fn hash_file.

#[allow(unused_imports)]
use super::*;

/// Compare complete selected tensors against the verified source bytes.
/// The large base archive is assumed unchanged since its earlier full verify;
/// every selected GGUF tensor and the small overlay are checked in this run.
pub fn compare(
    manifest: &Manifest,
    source_dir: &Path,
    base_archive: &Path,
    overlay_archive: &Path,
) -> Result<Comparison, String> {
    let base_sidecar = base_archive.with_file_name(format!(
        "{}.provenance.json",
        base_archive
            .file_name()
            .ok_or("base archive has no file name")?
            .to_string_lossy()
    ));
    let overlay_sidecar = overlay_archive.with_file_name(format!(
        "{}.provenance.json",
        overlay_archive
            .file_name()
            .ok_or("overlay archive has no file name")?
            .to_string_lossy()
    ));
    let base: BaseProvenance =
        serde_json::from_reader(File::open(base_sidecar).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
    let overlay: OverlayProvenance =
        serde_json::from_reader(File::open(overlay_sidecar).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
    if !base.supported_partition_policy()
        || overlay.schema != "strata-next/kar-overlay-provenance-v1"
        || overlay.base_archive_sha256 != base.archive_sha256
        || overlay.levels < 2
        || overlay.records.is_empty()
        || hex::encode(hash_file(overlay_archive)?) != overlay.overlay_archive_sha256
    {
        return Err("overlay provenance differs from base or overlay archive".into());
    }
    let (base_summary, base_sources) = kar::inspect_with_sources(base_archive)?;
    let (overlay_summary, overlay_sources) = kar::verify_with_sources(overlay_archive)?;
    if base_summary.source_digest != parse_digest(&base.derived_f32_sha256)?
        || overlay_summary.source_digest != base_summary.source_digest
        || base_summary.source_bytes != base.derived_f32_bytes
        || overlay_sources.len() != overlay.records.len()
    {
        return Err("KAR source identity differs from overlay provenance".into());
    }
    let base_records = base_sources
        .iter()
        .map(|record| (record.name.as_str(), record))
        .collect::<HashMap<_, _>>();
    if overlay
        .records
        .iter()
        .map(|record| record.name.as_str())
        .collect::<HashSet<_>>()
        .len()
        != overlay.records.len()
    {
        return Err("duplicate overlay tensor name".into());
    }
    let mut manifest_files = manifest.files.iter().collect::<Vec<_>>();
    manifest_files.sort_unstable_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    if manifest.schema_version != 1 || manifest_files.len() != base.shards.len() {
        return Err("source manifest differs from base provenance".into());
    }
    let mut locations = HashMap::new();
    for (entry, shard) in manifest_files.iter().zip(&base.shards) {
        if entry.name != shard.name
            || entry.size != shard.gguf_bytes
            || entry.sha256 != shard.gguf_sha256
        {
            return Err("source manifest differs from base provenance".into());
        }
        let path = source_dir.join(&entry.name);
        let index = gguf::tensor_index(&path).map_err(|error| error.to_string())?;
        if index.summary.file_size != entry.size {
            return Err("GGUF shard length changed".into());
        }
        for tensor in index.tensors {
            let absolute = index
                .summary
                .data_start
                .checked_add(tensor.offset)
                .ok_or("GGUF tensor offset overflow")?;
            if locations
                .insert(
                    tensor.name,
                    Location {
                        path: path.clone(),
                        absolute,
                        kind: tensor.kind,
                        source_bytes: tensor.bytes,
                        dimensions: tensor.dimensions,
                    },
                )
                .is_some()
            {
                return Err("duplicate GGUF tensor name".into());
            }
        }
    }
    let mut base_decoder = kar::VerifiedRangeDecoder::open_previously_verified(base_archive)?;
    let mut overlay_decoder = kar::VerifiedRangeDecoder::open_previously_verified(overlay_archive)?;
    let mut compared = Vec::with_capacity(overlay.records.len());
    for (record, overlay_source) in overlay.records.iter().zip(&overlay_sources) {
        let selected = candidate_source(&base, &locations, &record.name)?;
        let base_source = base_records
            .get(record.name.as_str())
            .ok_or("selected tensor absent from base KAR directory")?;
        let location = &selected.location;
        let f32_digest = parse_digest(&record.f32_sha256)?;
        let elements = location
            .dimensions
            .iter()
            .try_fold(1u64, |n, dim| n.checked_mul(*dim))
            .ok_or("GGUF tensor shape overflow")?;
        if overlay_source.name != record.name
            || base_source.digest != f32_digest
            || overlay_source.digest != f32_digest
            || base_source.dimensions != location.dimensions
            || overlay_source.dimensions != location.dimensions
            || f32_digest != parse_digest(selected.f32_sha256)?
            || base_source.offset != selected.derived_offset
            || overlay_source.offset != selected.derived_offset
            || record.derived_offset != selected.derived_offset
            || selected.derived_bytes != elements.checked_mul(4).ok_or("F32 size overflow")?
        {
            return Err(format!("{}: selected source mapping differs", record.name));
        }
        let mut source = File::open(&location.path).map_err(|error| error.to_string())?;
        let mut raw_hash = Sha256::new();
        let mut f32_hash = Sha256::new();
        let mut position = 0usize;
        let mut reference_sum = 0.0f64;
        let mut base_error = 0.0f64;
        let mut overlay_error = 0.0f64;
        let decoded_bytes = crate::gguf_f32_stream::visit(
            &mut source,
            location.absolute,
            location.kind,
            location.source_bytes,
            |raw, f32_bytes| {
                raw_hash.update(raw);
                f32_hash.update(f32_bytes);
                let count = f32_bytes.len() / 4;
                let base_values = base_decoder.decode_range(&record.name, 2, position, count)?;
                let overlay_values =
                    overlay_decoder.decode_range(&record.name, overlay.levels, position, count)?;
                for ((word, base_value), overlay_value) in f32_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(&base_values)
                    .zip(&overlay_values)
                {
                    let original = f64::from(f32::from_le_bytes(*word));
                    reference_sum += original * original;
                    base_error += (original - f64::from(*base_value)).powi(2);
                    overlay_error += (original - f64::from(*overlay_value)).powi(2);
                }
                position += count;
                Ok(())
            },
        )?;
        if decoded_bytes != elements * 4
            || position as u64 != elements
            || raw_hash.finalize().as_slice() != parse_digest(selected.source_sha256)?
            || f32_hash.finalize().as_slice() != f32_digest
        {
            return Err(format!(
                "{}: selected GGUF source digest mismatch",
                record.name
            ));
        }
        let denominator = if reference_sum == 0.0 {
            1.0
        } else {
            reference_sum
        };
        let base_relative_l2 = (base_error / denominator).sqrt();
        let overlay_relative_l2 = (overlay_error / denominator).sqrt();
        if !base_relative_l2.is_finite()
            || !overlay_relative_l2.is_finite()
            || (overlay_relative_l2 - record.relative_l2).abs() > 1e-6
        {
            return Err(format!(
                "{}: overlay reconstruction differs from encoding",
                record.name
            ));
        }
        compared.push(ComparedRecord {
            name: record.name.clone(),
            elements,
            base_relative_l2,
            overlay_relative_l2,
        });
    }
    Ok(Comparison {
        schema: "strata-next/kar-overlay-comparison-v1",
        base_archive_sha256: base.archive_sha256,
        overlay_archive_sha256: overlay.overlay_archive_sha256,
        verification: "prior-full-base-verification-assumed; selected-source-digests-and-overlay-verified-now",
        records: compared,
    })
}

pub fn write_comparison(path: &Path, comparison: &Comparison) -> Result<(), String> {
    let value = serde_json::to_value(comparison).map_err(|error| error.to_string())?;
    write_provenance(path, &value)
}

pub(super) fn parse_digest(value: &str) -> Result<[u8; 32], String> {
    hex::decode(value)
        .map_err(|error| error.to_string())?
        .try_into()
        .map_err(|_| "SHA-256 digest is not 32 bytes".into())
}

pub(super) fn hash_file(path: &Path) -> Result<[u8; 32], String> {
    let mut file = File::open(path).map_err(|error| error.to_string())?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(|error| error.to_string())?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(hash.finalize().into())
}
