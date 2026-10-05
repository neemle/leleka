//! Experimental higher-precision KAR records for selected tensors of an
//! already verified base archive. This does not install a serving overlay.

use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{gguf, kar, kar_codec, kar_sample, kar_stream_encode, kar_writer, model::Manifest};

#[derive(Deserialize)]
struct Candidates {
    schema: String,
    source_archive_sha256: String,
    proposed_levels: u8,
    records: Vec<Candidate>,
}

#[derive(Deserialize)]
struct Candidate {
    name: String,
    elements: u64,
}

#[derive(Deserialize)]
struct BaseProvenance {
    schema: String,
    #[serde(default)]
    ple_part_elements: Option<u64>,
    archive_sha256: String,
    derived_f32_sha256: String,
    derived_f32_bytes: u64,
    shards: Vec<BaseShard>,
    tensors: Vec<BaseTensor>,
    #[serde(default)]
    partitioned_tensors: Vec<PartitionedTensor>,
}

impl BaseProvenance {
    fn supported_partition_policy(&self) -> bool {
        match (self.schema.as_str(), self.ple_part_elements) {
            ("strata-next/sharded-stream-provenance-v4", None) => true,
            ("strata-next/sharded-stream-provenance-v5", Some(limit)) => {
                (32..=crate::stream_parts::MAX_PART_ELEMENTS).contains(&limit)
                    && self
                        .partitioned_tensors
                        .iter()
                        .any(|tensor| tensor.parent_name == crate::stream_parts::PLE_TENSOR_NAME)
            }
            _ => false,
        }
    }
}

#[derive(Deserialize)]
struct PartitionedTensor {
    parent_name: String,
    parent_dimensions: Vec<u64>,
    source_kind: u32,
    parts: Vec<PartitionPart>,
}

#[derive(Deserialize)]
struct PartitionPart {
    name: String,
    dimensions: Vec<u64>,
    source_byte_offset: u64,
    source_bytes: u64,
    source_sha256: String,
    derived_offset: u64,
    derived_bytes: u64,
    f32_sha256: String,
}

#[derive(Deserialize)]
struct BaseShard {
    name: String,
    gguf_sha256: String,
    gguf_bytes: u64,
}

#[derive(Deserialize)]
struct BaseTensor {
    name: String,
    source_kind: u32,
    source_sha256: String,
    derived_offset: u64,
    derived_bytes: u64,
    f32_sha256: String,
}

#[derive(Deserialize)]
struct OverlayProvenance {
    schema: String,
    base_archive_sha256: String,
    overlay_archive_sha256: String,
    levels: u8,
    records: Vec<OverlayRecord>,
}

#[derive(Deserialize)]
struct OverlayRecord {
    name: String,
    derived_offset: u64,
    f32_sha256: String,
    section_bytes: u64,
    relative_l2: f64,
}

/// A verified mapping for a future GPU loader. It does not decode or enable
/// the experimental overlay for serving.
#[derive(Serialize)]
pub struct Resolution {
    pub schema: &'static str,
    pub base_archive_sha256: String,
    pub overlay_archive_sha256: String,
    pub records: Vec<ResolvedRecord>,
    pub replacement_count: usize,
}

#[derive(Serialize)]
pub struct ResolvedRecord {
    pub name: String,
    pub archive: &'static str,
    pub archive_index: usize,
    pub source_offset: u64,
    pub source_sha256: String,
    pub dimensions: Vec<u64>,
}

#[derive(Serialize)]
pub struct Comparison {
    pub schema: &'static str,
    pub base_archive_sha256: String,
    pub overlay_archive_sha256: String,
    pub verification: &'static str,
    pub records: Vec<ComparedRecord>,
}

#[derive(Serialize)]
pub struct ComparedRecord {
    pub name: String,
    pub elements: u64,
    pub base_relative_l2: f64,
    pub overlay_relative_l2: f64,
}

#[derive(Clone)]
struct Location {
    path: PathBuf,
    absolute: u64,
    kind: u32,
    source_bytes: u64,
    dimensions: Vec<u64>,
}

struct CandidateSource<'a> {
    location: Location,
    source_sha256: &'a str,
    f32_sha256: &'a str,
    derived_offset: u64,
    derived_bytes: u64,
}

fn candidate_source<'a>(
    base: &'a BaseProvenance,
    locations: &HashMap<String, Location>,
    name: &str,
) -> Result<CandidateSource<'a>, String> {
    if let Some(parent) = base
        .partitioned_tensors
        .iter()
        .find(|parent| parent.parts.iter().any(|part| part.name == name))
    {
        let part = parent.parts.iter().find(|part| part.name == name).unwrap();
        let original = base
            .tensors
            .iter()
            .find(|tensor| tensor.name == parent.parent_name)
            .ok_or("partition parent absent from base provenance")?;
        let location = locations
            .get(&parent.parent_name)
            .ok_or("partition parent absent from GGUF source")?;
        let (block_elements, block_bytes) =
            gguf::block_geometry(parent.source_kind).ok_or("unsupported partition source kind")?;
        let elements = part
            .dimensions
            .iter()
            .try_fold(1u64, |n, dim| n.checked_mul(*dim))
            .ok_or("partition shape overflow")?;
        let raw_end = part
            .source_byte_offset
            .checked_add(part.source_bytes)
            .ok_or("partition source offset overflow")?;
        let derived_end = part
            .derived_offset
            .checked_add(part.derived_bytes)
            .ok_or("partition derived offset overflow")?;
        let expected_offset = original
            .derived_offset
            .checked_add(
                part.source_byte_offset
                    .checked_div(block_bytes)
                    .and_then(|blocks| blocks.checked_mul(block_elements))
                    .and_then(|values| values.checked_mul(4))
                    .ok_or("partition virtual offset overflow")?,
            )
            .ok_or("partition virtual offset overflow")?;
        if part.dimensions.is_empty()
            || parent.parent_dimensions != location.dimensions
            || parent.source_kind != location.kind
            || original.source_kind != location.kind
            || part.dimensions.len() != parent.parent_dimensions.len()
            || part.dimensions[..part.dimensions.len() - 1]
                != parent.parent_dimensions[..parent.parent_dimensions.len() - 1]
            || part.source_byte_offset % block_bytes != 0
            || elements == 0
            || elements % block_elements != 0
            || part.source_bytes != elements / block_elements * block_bytes
            || part.derived_bytes != elements.checked_mul(4).ok_or("F32 size overflow")?
            || raw_end > location.source_bytes
            || part.derived_offset != expected_offset
            || derived_end
                > original
                    .derived_offset
                    .checked_add(original.derived_bytes)
                    .ok_or("parent derived offset overflow")?
        {
            return Err(format!("{name}: partition geometry differs from base"));
        }
        return Ok(CandidateSource {
            location: Location {
                path: location.path.clone(),
                absolute: location
                    .absolute
                    .checked_add(part.source_byte_offset)
                    .ok_or("partition absolute offset overflow")?,
                kind: location.kind,
                source_bytes: part.source_bytes,
                dimensions: part.dimensions.clone(),
            },
            source_sha256: &part.source_sha256,
            f32_sha256: &part.f32_sha256,
            derived_offset: part.derived_offset,
            derived_bytes: part.derived_bytes,
        });
    }
    if base
        .partitioned_tensors
        .iter()
        .any(|parent| parent.parent_name == name)
    {
        return Err(format!("{name}: partition parent is not a KAR record"));
    }
    let original = base
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or("candidate absent from base provenance")?;
    let location = locations
        .get(name)
        .ok_or("candidate absent from GGUF source")?;
    if location.kind != original.source_kind {
        return Err(format!("{name}: source kind differs from base"));
    }
    Ok(CandidateSource {
        location: location.clone(),
        source_sha256: &original.source_sha256,
        f32_sha256: &original.f32_sha256,
        derived_offset: original.derived_offset,
        derived_bytes: original.derived_bytes,
    })
}

struct Prepared {
    name: String,
    dimensions: Vec<u64>,
    source_offset: u64,
    f32_sha256: [u8; 32],
    section_path: PathBuf,
    section_bytes: u64,
    section_sha256: [u8; 32],
    relative_l2: f64,
}

struct Staging(PathBuf);

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct PendingArchive {
    path: PathBuf,
    committed: bool,
}

impl Drop for PendingArchive {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub struct Summary {
    pub archive_bytes: u64,
    pub archive_sha256: [u8; 32],
    pub record_count: usize,
    pub maximum_relative_l2: f64,
    pub provenance_path: PathBuf,
}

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

pub fn prepare(
    manifest: &Manifest,
    source_dir: &Path,
    base_archive: &Path,
    candidate_path: &Path,
    destination: &Path,
) -> Result<Summary, String> {
    let sidecar = destination.with_file_name(format!(
        "{}.provenance.json",
        destination
            .file_name()
            .ok_or("overlay destination has no file name")?
            .to_string_lossy()
    ));
    if fs::symlink_metadata(destination).is_ok() || fs::symlink_metadata(&sidecar).is_ok() {
        return Err("overlay archive or provenance destination already exists".into());
    }
    let candidates_bytes = fs::read(candidate_path).map_err(|error| error.to_string())?;
    let candidates: Candidates =
        serde_json::from_slice(&candidates_bytes).map_err(|error| error.to_string())?;
    if candidates.schema != "strata-next/proposed-kar-precision-candidates-v1"
        || !(1..=8).contains(&candidates.proposed_levels)
        || candidates.records.is_empty()
    {
        return Err("invalid KAR overlay candidate policy".into());
    }
    let base_sidecar = base_archive.with_file_name(format!(
        "{}.provenance.json",
        base_archive
            .file_name()
            .ok_or("base archive has no file name")?
            .to_string_lossy()
    ));
    let base: BaseProvenance =
        serde_json::from_reader(File::open(base_sidecar).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
    if !base.supported_partition_policy() || candidates.source_archive_sha256 != base.archive_sha256
    {
        return Err("candidate policy differs from base KAR provenance".into());
    }
    let base_digest = parse_digest(&base.archive_sha256)?;
    let source_digest = parse_digest(&base.derived_f32_sha256)?;
    let (base_summary, base_sources) = kar::inspect_with_sources(base_archive)?;
    if base_summary.source_digest != source_digest
        || base_summary.source_bytes != base.derived_f32_bytes
    {
        return Err("base KAR header differs from provenance".into());
    }
    let mut manifest_files = manifest.files.iter().collect::<Vec<_>>();
    manifest_files.sort_unstable_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    if manifest.schema_version != 1 || manifest_files.len() != base.shards.len() {
        return Err("source manifest differs from base provenance".into());
    }
    let mut locations = HashMap::new();
    let mut architecture = None::<String>;
    for (entry, recorded) in manifest_files.iter().zip(&base.shards) {
        if entry.name != recorded.name
            || entry.size != recorded.gguf_bytes
            || entry.sha256 != recorded.gguf_sha256
            || !matches!(
                Path::new(&entry.name).components().next(),
                Some(Component::Normal(_))
            )
            || Path::new(&entry.name).components().count() != 1
        {
            return Err("source manifest differs from base shard identity".into());
        }
        let path = source_dir.join(&entry.name);
        let index = gguf::tensor_index(&path).map_err(|error| error.to_string())?;
        if index.summary.file_size != entry.size {
            return Err("source shard length changed since base preparation".into());
        }
        if let Some(arch) = index.summary.architecture {
            if architecture.as_deref().is_some_and(|old| old != arch) {
                return Err("GGUF shard architectures differ".into());
            }
            architecture.get_or_insert(arch);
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
    let base_tensors = base
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect::<HashMap<_, _>>();
    if base_tensors.len() != base.tensors.len() {
        return Err("duplicate tensor in base provenance".into());
    }
    let base_records = base_sources
        .iter()
        .map(|record| (record.name.as_str(), record))
        .collect::<HashMap<_, _>>();
    let staging = Staging(destination.with_file_name(format!(
        "{}.overlay-sections-{}",
        destination.file_name().unwrap().to_string_lossy(),
        std::process::id()
    )));
    fs::create_dir(&staging.0).map_err(|error| error.to_string())?;
    let mut prepared = Vec::with_capacity(candidates.records.len());
    let mut seen = HashSet::new();
    for candidate in &candidates.records {
        if !seen.insert(candidate.name.as_str()) {
            return Err("duplicate KAR overlay candidate".into());
        }
        let selected = candidate_source(&base, &locations, &candidate.name)?;
        let location = &selected.location;
        let elements = location
            .dimensions
            .iter()
            .try_fold(1u64, |n, dim| n.checked_mul(*dim))
            .ok_or("candidate tensor shape overflow")?;
        let base_record = base_records
            .get(candidate.name.as_str())
            .ok_or("candidate is missing from base KAR directory")?;
        if elements != candidate.elements
            || selected.derived_bytes != elements.checked_mul(4).ok_or("F32 size overflow")?
            || base_record.offset != selected.derived_offset
            || base_record.digest != parse_digest(selected.f32_sha256)?
            || base_record.dimensions != location.dimensions
        {
            return Err(format!(
                "{}: candidate geometry differs from base",
                candidate.name
            ));
        }
        let source_sha256 = parse_digest(selected.source_sha256)?;
        let f32_sha256 = parse_digest(selected.f32_sha256)?;
        let mut source = File::open(&location.path).map_err(|error| error.to_string())?;
        let sample = kar_sample::sample_normalized(
            &mut source,
            location.absolute,
            location.kind,
            location.source_bytes,
            elements,
            source_sha256,
            kar_sample::MAX_SAMPLE_VALUES,
        )?;
        let calibration = kar_codec::fit_topdown(&sample, candidates.proposed_levels)
            .map_err(|error| format!("{}: {error}", candidate.name))?;
        let section_path = staging.0.join(format!("{:06}.section", prepared.len()));
        let section = kar_stream_encode::encode_section(
            &mut source,
            location.absolute,
            location.kind,
            location.source_bytes,
            elements,
            &calibration,
            &section_path,
        )?;
        if section.source_digest != source_sha256 || section.derived_digest != f32_sha256 {
            return Err(format!("{}: candidate source changed", candidate.name));
        }
        prepared.push(Prepared {
            name: candidate.name.clone(),
            dimensions: location.dimensions.clone(),
            source_offset: selected.derived_offset,
            f32_sha256,
            section_path,
            section_bytes: section.bytes,
            section_sha256: section.digest,
            relative_l2: section.relative_l2,
        });
    }
    let tensors = prepared
        .iter()
        .map(|entry| kar_writer::Tensor {
            name: &entry.name,
            dims: &entry.dimensions,
            source_dtype: 0,
            source_digest: entry.f32_sha256,
            source_offset: entry.source_offset,
            data: kar_writer::TensorData::NestedFile {
                group: 32,
                nesting: 0,
                planes_min: 1,
                planes_max: candidates.proposed_levels,
                levels: candidates.proposed_levels,
                path: &entry.section_path,
                offset: 0,
                bytes: entry.section_bytes,
                digest: entry.section_sha256,
            },
        })
        .collect::<Vec<_>>();
    let candidate_sha256: [u8; 32] = Sha256::digest(&candidates_bytes).into();
    let builder = format!(
        "strata-next/experimental-kar-overlay-v1:l{}:base{}:policy{}",
        candidates.proposed_levels,
        &base.archive_sha256[..16],
        &hex::encode(candidate_sha256)[..16]
    );
    let source = kar_writer::SourceIdentity {
        name: "gguf-shards#derived-f32-le-v4-overlay",
        architecture: architecture.as_deref().ok_or("GGUF architecture missing")?,
        builder: &builder,
        digest: source_digest,
        total_elements: base.derived_f32_bytes / 4,
        bytes: base.derived_f32_bytes,
    };
    let archive = kar_writer::write_archive(destination, &source, &tensors)?;
    let mut pending = PendingArchive {
        path: destination.to_path_buf(),
        committed: false,
    };
    let archive_sha256 = hash_file(destination)?;
    let (verified, records) = kar::verify_with_sources(destination)?;
    if verified != archive
        || records.len() != prepared.len()
        || records.iter().zip(&prepared).any(|(record, entry)| {
            record.name != entry.name
                || record.digest != entry.f32_sha256
                || record.offset != entry.source_offset
        })
    {
        return Err("overlay archive source records failed verification".into());
    }
    let provenance = serde_json::json!({
        "schema": "strata-next/kar-overlay-provenance-v1",
        "base_archive_sha256": hex::encode(base_digest),
        "candidate_policy_sha256": hex::encode(candidate_sha256),
        "overlay_archive_sha256": hex::encode(archive_sha256),
        "derived_f32_sha256": hex::encode(source_digest),
        "levels": candidates.proposed_levels,
        "records": prepared.iter().map(|entry| serde_json::json!({
            "name": entry.name,
            "derived_offset": entry.source_offset,
            "f32_sha256": hex::encode(entry.f32_sha256),
            "section_bytes": entry.section_bytes,
            "relative_l2": entry.relative_l2,
        })).collect::<Vec<_>>(),
        "serving_status": "experimental-not-approved",
    });
    write_provenance(&sidecar, &provenance)?;
    pending.committed = true;
    Ok(Summary {
        archive_bytes: archive.archive_bytes,
        archive_sha256,
        record_count: prepared.len(),
        maximum_relative_l2: prepared
            .iter()
            .map(|entry| entry.relative_l2)
            .fold(0.0f64, f64::max),
        provenance_path: sidecar,
    })
}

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

fn parse_digest(value: &str) -> Result<[u8; 32], String> {
    hex::decode(value)
        .map_err(|error| error.to_string())?
        .try_into()
        .map_err(|_| "SHA-256 digest is not 32 bytes".into())
}

fn hash_file(path: &Path) -> Result<[u8; 32], String> {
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

fn write_provenance(path: &Path, value: &serde_json::Value) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| error.to_string())?;
    let result = (|| -> Result<(), String> {
        serde_json::to_writer_pretty(&mut file, value).map_err(|error| error.to_string())?;
        file.write_all(b"\n").map_err(|error| error.to_string())?;
        file.sync_all().map_err(|error| error.to_string())
    })();
    if result.is_err() {
        let _ = fs::remove_file(path);
    }
    result
}
