//! Compares an overlay archive with its base: checks the two provenance sidecars agree, then decodes every selected
//! tensor from both archives and measures the error of each against the verified source bytes. It reads the base
//! archive as previously verified, so only the selected tensors and the small overlay are read in a run.

use super::{
    BaseProvenance, CandidateSource, ComparedRecord, Comparison, Digest, File, HashMap, HashSet, Location, Manifest,
    OverlayProvenance, OverlayRecord, Path, Read, Sha256, add_locations, candidate_source, gguf, index_by_name, kar,
    read_json, shape_elements, sidecar_of, sorted_manifest_files, write_provenance,
};

/// Compare complete selected tensors against the verified source bytes.
/// The large base archive is assumed unchanged since its earlier full verify;
/// every selected GGUF tensor and the small overlay are checked in this run.
pub fn compare(
    manifest: &Manifest,
    source_dir: &Path,
    base_archive: &Path,
    overlay_archive: &Path,
) -> Result<Comparison, String> {
    let (base, overlay) = read_provenances(base_archive, overlay_archive)?;
    check_provenance(&base, &overlay, overlay_archive)?;
    let (base_sources, overlay_sources) =
        check_source_identity(base_archive, overlay_archive, &base, &overlay)?;
    check_unique_overlay_names(&overlay)?;
    let locations = locate_shards(manifest, source_dir, &base)?;
    let mut comparer = Comparer {
        base: &base,
        overlay: &overlay,
        locations: &locations,
        base_records: index_by_name(&base_sources),
        base_decoder: kar::VerifiedRangeDecoder::open_previously_verified(base_archive)?,
        overlay_decoder: kar::VerifiedRangeDecoder::open_previously_verified(overlay_archive)?,
    };
    let records = comparer.compare_all(&overlay_sources)?;
    Ok(Comparison {
        schema: "strata-next/kar-overlay-comparison-v1",
        base_archive_sha256: base.archive_sha256.clone(),
        overlay_archive_sha256: overlay.overlay_archive_sha256.clone(),
        verification: "prior-full-base-verification-assumed; selected-source-digests-and-overlay-verified-now",
        records,
    })
}

fn read_provenances(
    base_archive: &Path,
    overlay_archive: &Path,
) -> Result<(BaseProvenance, OverlayProvenance), String> {
    let base_sidecar = sidecar_of(base_archive, "base archive has no file name")?;
    let overlay_sidecar = sidecar_of(overlay_archive, "overlay archive has no file name")?;
    Ok((read_json(base_sidecar)?, read_json(overlay_sidecar)?))
}

fn check_provenance(
    base: &BaseProvenance,
    overlay: &OverlayProvenance,
    overlay_archive: &Path,
) -> Result<(), String> {
    if !base.supported_partition_policy()
        || overlay.schema != "strata-next/kar-overlay-provenance-v1"
        || overlay.base_archive_sha256 != base.archive_sha256
        || overlay.levels < 2
        || overlay.records.is_empty()
        || hex::encode(hash_file(overlay_archive)?) != overlay.overlay_archive_sha256
    {
        return Err("overlay provenance differs from base or overlay archive".into());
    }
    Ok(())
}

fn check_source_identity(
    base_archive: &Path,
    overlay_archive: &Path,
    base: &BaseProvenance,
    overlay: &OverlayProvenance,
) -> Result<(Vec<kar::TensorSource>, Vec<kar::TensorSource>), String> {
    let (base_summary, base_sources) = kar::inspect_with_sources(base_archive)?;
    let (overlay_summary, overlay_sources) = kar::verify_with_sources(overlay_archive)?;
    if base_summary.source_digest != parse_digest(&base.derived_f32_sha256)?
        || overlay_summary.source_digest != base_summary.source_digest
        || base_summary.source_bytes != base.derived_f32_bytes
        || overlay_sources.len() != overlay.records.len()
    {
        return Err("KAR source identity differs from overlay provenance".into());
    }
    Ok((base_sources, overlay_sources))
}

fn check_unique_overlay_names(overlay: &OverlayProvenance) -> Result<(), String> {
    let names = overlay
        .records
        .iter()
        .map(|record| record.name.as_str())
        .collect::<HashSet<_>>();
    if names.len() != overlay.records.len() {
        return Err("duplicate overlay tensor name".into());
    }
    Ok(())
}

/// Index every tensor of every source shard, after checking each shard against the base provenance.
fn locate_shards(
    manifest: &Manifest,
    source_dir: &Path,
    base: &BaseProvenance,
) -> Result<HashMap<String, Location>, String> {
    let files = sorted_manifest_files(manifest);
    if manifest.schema_version != 1 || files.len() != base.shards.len() {
        return Err("source manifest differs from base provenance".into());
    }
    let mut locations = HashMap::new();
    for (entry, shard) in files.iter().zip(&base.shards) {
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
        add_locations(&mut locations, &path, index)?;
    }
    Ok(locations)
}

/// What the per-record comparison reads: both provenances, the GGUF locations and the two archive decoders.
struct Comparer<'a> {
    base: &'a BaseProvenance,
    overlay: &'a OverlayProvenance,
    locations: &'a HashMap<String, Location>,
    base_records: HashMap<&'a str, &'a kar::TensorSource>,
    base_decoder: kar::VerifiedRangeDecoder,
    overlay_decoder: kar::VerifiedRangeDecoder,
}

impl Comparer<'_> {
    fn compare_all(
        &mut self,
        overlay_sources: &[kar::TensorSource],
    ) -> Result<Vec<ComparedRecord>, String> {
        let overlay = self.overlay;
        let mut compared = Vec::with_capacity(overlay.records.len());
        for (record, overlay_source) in overlay.records.iter().zip(overlay_sources) {
            compared.push(self.compare_record(record, overlay_source)?);
        }
        Ok(compared)
    }

    fn compare_record(
        &mut self,
        record: &OverlayRecord,
        overlay_source: &kar::TensorSource,
    ) -> Result<ComparedRecord, String> {
        let selected = candidate_source(self.base, self.locations, &record.name)?;
        let base_source = self
            .base_records
            .get(record.name.as_str())
            .ok_or("selected tensor absent from base KAR directory")?;
        let f32_digest = parse_digest(&record.f32_sha256)?;
        let elements =
            shape_elements(&selected.location.dimensions).ok_or("GGUF tensor shape overflow")?;
        let sources = SourcePair {
            base: base_source,
            overlay: overlay_source,
        };
        if sources.identity_differs(record, &selected, f32_digest)
            || sources.offsets_differ(record, &selected, f32_digest, elements)?
        {
            return Err(format!("{}: selected source mapping differs", record.name));
        }
        let errors = self.stream_errors(record, &selected, elements, f32_digest)?;
        errors.into_record(record, elements)
    }

    fn stream_errors(
        &mut self,
        record: &OverlayRecord,
        selected: &CandidateSource,
        elements: u64,
        f32_digest: [u8; 32],
    ) -> Result<ErrorSums, String> {
        let location = &selected.location;
        let mut source = File::open(&location.path).map_err(|error| error.to_string())?;
        let mut sums = ErrorSums::default();
        let decoded_bytes = crate::gguf_f32_stream::visit(
            &mut source,
            location.absolute,
            location.kind,
            location.source_bytes,
            |raw, f32_bytes| self.decode_chunk(&mut sums, &record.name, raw, f32_bytes),
        )?;
        if sums.digests_differ(decoded_bytes, elements, selected.source_sha256, f32_digest)? {
            return Err(format!(
                "{}: selected GGUF source digest mismatch",
                record.name
            ));
        }
        Ok(sums)
    }
}

impl Comparer<'_> {
    /// Hash one streamed chunk and add its squared errors against the base and overlay reconstructions.
    fn decode_chunk(
        &mut self,
        sums: &mut ErrorSums,
        name: &str,
        raw: &[u8],
        f32_bytes: &[u8],
    ) -> Result<(), String> {
        sums.raw_hash.update(raw);
        sums.f32_hash.update(f32_bytes);
        let count = f32_bytes.len() / 4;
        let base_values = self
            .base_decoder
            .decode_range(name, 2, sums.position, count)?;
        let levels = self.overlay.levels;
        let overlay_values =
            self.overlay_decoder
                .decode_range(name, levels, sums.position, count)?;
        sums.accumulate(f32_bytes, &base_values, &overlay_values);
        sums.position += count;
        Ok(())
    }
}

/// The base and overlay directory entries of one selected tensor.
struct SourcePair<'a> {
    base: &'a kar::TensorSource,
    overlay: &'a kar::TensorSource,
}

impl SourcePair<'_> {
    fn identity_differs(
        &self,
        record: &OverlayRecord,
        selected: &CandidateSource,
        f32_digest: [u8; 32],
    ) -> bool {
        let dimensions = &selected.location.dimensions;
        self.overlay.name != record.name
            || self.base.digest != f32_digest
            || self.overlay.digest != f32_digest
            || self.base.dimensions != *dimensions
            || self.overlay.dimensions != *dimensions
    }

    fn offsets_differ(
        &self,
        record: &OverlayRecord,
        selected: &CandidateSource,
        f32_digest: [u8; 32],
        elements: u64,
    ) -> Result<bool, String> {
        Ok(f32_digest != parse_digest(selected.f32_sha256)?
            || self.base.offset != selected.derived_offset
            || self.overlay.offset != selected.derived_offset
            || record.derived_offset != selected.derived_offset
            || selected.derived_bytes != elements.checked_mul(4).ok_or("F32 size overflow")?)
    }
}

/// Running hashes and squared-error sums over the chunks of one tensor.
struct ErrorSums {
    raw_hash: Sha256,
    f32_hash: Sha256,
    position: usize,
    reference_sum: f64,
    base_error: f64,
    overlay_error: f64,
}

impl Default for ErrorSums {
    fn default() -> Self {
        Self {
            raw_hash: Sha256::new(),
            f32_hash: Sha256::new(),
            position: 0,
            reference_sum: 0.0,
            base_error: 0.0,
            overlay_error: 0.0,
        }
    }
}

impl ErrorSums {
    fn accumulate(&mut self, f32_bytes: &[u8], base_values: &[f32], overlay_values: &[f32]) {
        for ((word, base_value), overlay_value) in f32_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .zip(base_values)
            .zip(overlay_values)
        {
            let original = f64::from(f32::from_le_bytes(*word));
            self.reference_sum += original * original;
            self.base_error += (original - f64::from(*base_value)).powi(2);
            self.overlay_error += (original - f64::from(*overlay_value)).powi(2);
        }
    }

    fn digests_differ(
        &self,
        decoded_bytes: u64,
        elements: u64,
        source_sha256: &str,
        f32_digest: [u8; 32],
    ) -> Result<bool, String> {
        Ok(decoded_bytes != elements * 4
            || self.position as u64 != elements
            || self.raw_hash.clone().finalize().as_slice() != parse_digest(source_sha256)?
            || self.f32_hash.clone().finalize().as_slice() != f32_digest)
    }

    fn into_record(self, record: &OverlayRecord, elements: u64) -> Result<ComparedRecord, String> {
        let denominator = if self.reference_sum == 0.0 {
            1.0
        } else {
            self.reference_sum
        };
        let base_relative_l2 = (self.base_error / denominator).sqrt();
        let overlay_relative_l2 = (self.overlay_error / denominator).sqrt();
        if !base_relative_l2.is_finite()
            || !overlay_relative_l2.is_finite()
            || (overlay_relative_l2 - record.relative_l2).abs() > 1e-6
        {
            return Err(format!(
                "{}: overlay reconstruction differs from encoding",
                record.name
            ));
        }
        Ok(ComparedRecord {
            name: record.name.clone(),
            elements,
            base_relative_l2,
            overlay_relative_l2,
        })
    }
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
