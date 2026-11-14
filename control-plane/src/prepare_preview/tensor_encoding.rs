//! Encoding of one preview tensor into a nested KAR section (calibrated planes, relative L2 error against the source
//! weights) and the public `verify_*` entry points that read an archive back against its source.

use super::{
    Manifest, PartLimits, Path, PreparedTensor, PreviewKind, StreamPolicy, derived_mixed, kar, kar_codec,
    kar_shard_plan, kar_writer, plan_verified_parts, require_sharded_header, require_sharded_provenance,
    require_sharded_sources, verify_derived,
};

/// The calibrated planes of one tensor, before they are written as a section.
struct Quantized {
    calibration: kar_codec::Calibration,
    encoded: kar_codec::EncodedPlanes,
    levels: u8,
}

impl Quantized {
    fn fit(weights: &[f32], levels: u8) -> Result<Self, String> {
        let normalized = kar_codec::normalize_for_calibration(weights, 32)?;
        let calibration = kar_codec::fit_topdown(&normalized.values, levels)?;
        let encoded =
            kar_codec::encode_with_boundaries(weights, 32, &calibration.boundaries, levels)?;
        Ok(Self {
            calibration,
            encoded,
            levels,
        })
    }

    fn plane_refs(&self) -> Vec<&[u32]> {
        self.encoded.planes.iter().map(Vec::as_slice).collect()
    }

    fn book_refs(&self) -> Vec<&[u16]> {
        self.calibration.books.iter().map(Vec::as_slice).collect()
    }

    fn relative_l2(&self, weights: &[f32], plane_refs: &[&[u32]]) -> Result<f64, String> {
        let mut decoded = vec![0.0f32; weights.len()];
        let prefix = kar_codec::KarPrefix {
            scales: &self.encoded.scales,
            book: &self.calibration.books[usize::from(self.levels) - 1],
            planes: plane_refs,
            group: 32,
        };
        kar_codec::decode_range(&prefix, 0, &mut decoded)?;
        Ok(relative_l2_error(weights, &decoded))
    }

    fn tensor<'a>(
        &'a self,
        source: SourceTensorRef<'a>,
        books: &'a [&'a [u16]],
        planes: &'a [&'a [u32]],
    ) -> kar_writer::Tensor<'a> {
        kar_writer::Tensor {
            name: source.name,
            dims: source.dimensions,
            source_dtype: 0,
            source_digest: source.digest,
            source_offset: source.offset,
            data: kar_writer::TensorData::Nested {
                group: 32,
                nesting: 0,
                planes_min: 1,
                planes_max: self.levels,
                scales: &self.encoded.scales,
                books,
                planes,
            },
        }
    }
}

/// Identity of the source tensor a section is derived from.
#[derive(Clone, Copy)]
pub(super) struct SourceTensorRef<'a> {
    pub(super) name: &'a str,
    pub(super) dimensions: &'a [u64],
    pub(super) digest: [u8; 32],
    pub(super) offset: u64,
}

fn relative_l2_error(weights: &[f32], decoded: &[f32]) -> f64 {
    let (error_sum, reference_sum) = weights.iter().zip(decoded).fold(
        (0.0f64, 0.0f64),
        |(error_sum, reference_sum), (original, rebuilt)| {
            let delta = f64::from(*original) - f64::from(*rebuilt);
            (
                error_sum + delta * delta,
                reference_sum + f64::from(*original).powi(2),
            )
        },
    );
    if reference_sum == 0.0 {
        error_sum.sqrt()
    } else {
        (error_sum / reference_sum).sqrt()
    }
}

fn prepared_tensor(
    source: SourceTensorRef<'_>,
    section_path: &Path,
    section: &kar_writer::SectionSummary,
) -> PreparedTensor {
    PreparedTensor {
        name: source.name.to_owned(),
        dims: source.dimensions.to_vec(),
        source_digest: source.digest,
        source_offset: source.offset,
        section_path: section_path.to_path_buf(),
        section_bytes: section.bytes,
        section_digest: section.digest,
    }
}

pub(super) fn encode_preview_tensor(
    source: SourceTensorRef<'_>,
    weights: &[f32],
    section_path: &Path,
    levels: u8,
) -> Result<(PreparedTensor, f64), String> {
    let quantized = Quantized::fit(weights, levels)?;
    let plane_refs = quantized.plane_refs();
    let relative_l2 = quantized.relative_l2(weights, &plane_refs)?;
    let books = quantized.book_refs();
    let coded_tensor = quantized.tensor(source, &books, &plane_refs);
    let section = kar_writer::write_nested_section(section_path, &coded_tensor)?;
    let prepared = prepared_tensor(source, section_path, &section);
    Ok((prepared, relative_l2))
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
    let limits = PartLimits {
        max_part_elements: kar_shard_plan::MAX_PART_ELEMENTS,
        ple_part_elements: None,
    };
    verify_sharded_inner(manifest, source_dir, archive_path, None, limits)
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
    let limits = PartLimits {
        max_part_elements: kar_shard_plan::MAX_PART_ELEMENTS,
        ple_part_elements: None,
    };
    verify_sharded_inner(manifest, source_dir, archive_path, Some(levels), limits)
}

pub fn verify_sharded_streamed_ple(
    manifest: &Manifest,
    source_dir: &Path,
    archive_path: &Path,
    levels: u8,
    ple_part_elements: u64,
) -> Result<kar::Summary, String> {
    kar_shard_plan::validate_ple_limit(ple_part_elements)?;
    if !(1..=8).contains(&levels) {
        return Err("streamed sharded verification requires 1..=8 KAR levels".into());
    }
    let limits = PartLimits {
        max_part_elements: kar_shard_plan::MAX_PART_ELEMENTS,
        ple_part_elements: Some(ple_part_elements),
    };
    verify_sharded_inner(manifest, source_dir, archive_path, Some(levels), limits)
}

pub(super) fn verify_sharded_inner(
    manifest: &Manifest,
    source_dir: &Path,
    archive_path: &Path,
    streamed_levels: Option<u8>,
    limits: PartLimits,
) -> Result<kar::Summary, String> {
    let identity = derived_mixed::fingerprint_shards(manifest, source_dir)?;
    let archive_parts = streamed_levels
        .map(|_| plan_verified_parts(&identity, source_dir, limits))
        .transpose()?;
    let (summary, sources) = kar::verify_with_sources(archive_path)?;
    let parts = archive_parts.as_deref();
    require_sharded_header(&identity, parts, &summary, sources.len())?;
    require_sharded_sources(&identity, parts, &sources)?;
    let policy = StreamPolicy {
        levels: streamed_levels,
        ple_part_elements: limits.ple_part_elements,
    };
    require_sharded_provenance(&identity, parts, archive_path, &summary, policy)?;
    Ok(summary)
}
