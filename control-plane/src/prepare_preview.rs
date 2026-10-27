//! Small, explicitly lossy F32 GGUF-to-KAR integration path. It exercises the
//! native acquisition/index/codec/writer chain without claiming target-model
//! support or a quality-approved serving configuration.

use std::{
    fs::{self, File},
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use sha2::{Digest, Sha256};

use crate::{
    derived_iq3, derived_mixed, gguf, gguf_f32_stream, iq3_s, kar, kar_codec, kar_sample,
    kar_stream_encode, kar_writer,
    model::{self, Manifest},
    stream_parts,
};

const MAX_SOURCE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_TENSORS: usize = 1000;
const MAX_TENSOR_ELEMENTS: u64 = 1_000_000;

pub(crate) fn minimum_part_payload_bytes(derived_bytes: u64, levels: u8) -> Result<u64, String> {
    if !derived_bytes.is_multiple_of(4) || !(1..=8).contains(&levels) {
        return Err("invalid KAR part F32 byte count or level".into());
    }
    let plane_bytes = (derived_bytes / 4)
        .div_ceil(32)
        .checked_mul(4 * u64::from(levels))
        .ok_or("KAR minimum payload size overflow")?;
    Ok(plane_bytes.min(derived_bytes))
}

#[derive(Clone, Copy)]
enum PreviewKind {
    F32,
    Iq3,
    Mixed,
}

enum DerivedIdentity {
    Iq3(derived_iq3::Identity),
    Mixed(derived_mixed::Identity),
}

struct DerivedTensorRef<'a> {
    name: &'a str,
    source_kind: u32,
    source_digest: &'a [u8; 32],
    f32_digest: &'a [u8; 32],
    offset: u64,
    bytes: u64,
}

impl DerivedIdentity {
    fn gguf_digest(&self) -> [u8; 32] {
        match self {
            Self::Iq3(identity) => identity.gguf_sha256,
            Self::Mixed(identity) => identity.gguf_sha256,
        }
    }

    fn derived_digest(&self) -> [u8; 32] {
        match self {
            Self::Iq3(identity) => identity.derived_sha256,
            Self::Mixed(identity) => identity.derived_sha256,
        }
    }

    fn derived_bytes(&self) -> u64 {
        match self {
            Self::Iq3(identity) => identity.derived_bytes,
            Self::Mixed(identity) => identity.derived_bytes,
        }
    }

    fn tensor(&self, number: usize) -> DerivedTensorRef<'_> {
        match self {
            Self::Iq3(identity) => {
                let tensor = &identity.tensors[number];
                DerivedTensorRef {
                    name: &tensor.name,
                    source_kind: 21,
                    source_digest: &tensor.iq3_sha256,
                    f32_digest: &tensor.f32_sha256,
                    offset: tensor.derived_offset,
                    bytes: tensor.derived_bytes,
                }
            }
            Self::Mixed(identity) => {
                let tensor = &identity.tensors[number];
                DerivedTensorRef {
                    name: &tensor.name,
                    source_kind: tensor.source_kind,
                    source_digest: &tensor.source_sha256,
                    f32_digest: &tensor.f32_sha256,
                    offset: tensor.derived_offset,
                    bytes: tensor.derived_bytes,
                }
            }
        }
    }

    fn tensor_count(&self) -> usize {
        match self {
            Self::Iq3(identity) => identity.tensors.len(),
            Self::Mixed(identity) => identity.tensors.len(),
        }
    }
}

#[derive(Debug)]
pub struct PreviewSummary {
    pub archive: kar::Summary,
    pub archive_digest: [u8; 32],
    pub maximum_relative_l2: f64,
    pub tensor_distortions: Vec<TensorDistortion>,
    pub provenance_path: Option<PathBuf>,
}

#[derive(Debug)]
pub struct TensorDistortion {
    pub name: String,
    pub relative_l2: f64,
    pub source_kind: u32,
    pub section_bytes: u64,
}

struct PreparedTensor {
    name: String,
    dims: Vec<u64>,
    source_digest: [u8; 32],
    source_offset: u64,
    section_path: PathBuf,
    section_bytes: u64,
    section_digest: [u8; 32],
}

struct StreamedTensor {
    prepared: PreparedTensor,
    nested: bool,
}

struct StagingDir(PathBuf);

impl Drop for StagingDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn prepare_f32(
    source_path: &Path,
    destination: &Path,
    levels: u8,
) -> Result<PreviewSummary, String> {
    prepare(source_path, destination, levels, PreviewKind::F32)
}

pub fn prepare_iq3(
    source_path: &Path,
    destination: &Path,
    levels: u8,
) -> Result<PreviewSummary, String> {
    prepare(source_path, destination, levels, PreviewKind::Iq3)
}

pub fn prepare_mixed(
    source_path: &Path,
    destination: &Path,
    levels: u8,
) -> Result<PreviewSummary, String> {
    prepare(source_path, destination, levels, PreviewKind::Mixed)
}

pub fn prepare_sharded(
    manifest: &Manifest,
    source_dir: &Path,
    destination: &Path,
    levels: u8,
) -> Result<PreviewSummary, String> {
    if !(1..=8).contains(&levels) {
        return Err("sharded preview requires 1..=8 KAR levels".into());
    }
    let total_source_bytes = manifest
        .files
        .iter()
        .try_fold(0u64, |sum, file| sum.checked_add(file.size))
        .ok_or("sharded GGUF source byte count overflow")?;
    if total_source_bytes > MAX_SOURCE_BYTES {
        return Err("sharded preview exceeds its 64 MiB source limit".into());
    }
    let identity = derived_mixed::fingerprint_shards(manifest, source_dir)?;
    if identity.tensors.is_empty() || identity.tensors.len() > MAX_TENSORS {
        return Err("sharded preview exceeds its tensor-count limit".into());
    }
    let staging_path = destination.with_file_name(format!(
        "{}.parts-{}",
        destination
            .file_name()
            .ok_or("KAR destination has no file name")?
            .to_string_lossy(),
        std::process::id()
    ));
    fs::create_dir(&staging_path).map_err(|error| error.to_string())?;
    let staging = StagingDir(staging_path);
    let mut architecture = None::<String>;
    let mut maximum_relative_l2 = 0.0f64;
    let mut prepared = Vec::with_capacity(identity.tensors.len());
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
                    "{}: KAR preview supports up to four dimensions",
                    tensor.name
                ));
            }
            let elements = tensor
                .dimensions
                .iter()
                .try_fold(1u64, |count, dim| count.checked_mul(*dim))
                .ok_or("GGUF tensor element count overflow")?;
            if elements > MAX_TENSOR_ELEMENTS {
                return Err("sharded preview exceeds its per-tensor element limit".into());
            }
            let derived = &identity.tensors[number];
            let absolute = index
                .summary
                .data_start
                .checked_add(tensor.offset)
                .ok_or("GGUF tensor offset overflow")?;
            source
                .seek(SeekFrom::Start(absolute))
                .map_err(|error| error.to_string())?;
            let mut raw = vec![0u8; tensor.bytes as usize];
            source
                .read_exact(&mut raw)
                .map_err(|error| error.to_string())?;
            if derived.name != tensor.name
                || derived.source_kind != tensor.kind
                || Sha256::digest(&raw).as_slice() != derived.source_sha256
                || derived.derived_bytes != elements * 4
            {
                return Err(format!(
                    "{}: sharded source tensor identity mismatch",
                    tensor.name
                ));
            }
            let weights = decode_source_tensor(tensor.kind, &raw, elements as usize)?;
            let mut f32_digest = Sha256::new();
            for value in &weights {
                f32_digest.update(value.to_le_bytes());
            }
            if f32_digest.finalize().as_slice() != derived.f32_sha256 {
                return Err(format!(
                    "{}: sharded derived F32 tensor mismatch",
                    tensor.name
                ));
            }
            let section_path = staging.0.join(format!("{number:06}.section"));
            let (coded, relative_l2) = encode_preview_tensor(
                &tensor.name,
                &tensor.dimensions,
                &weights,
                derived.f32_sha256,
                derived.derived_offset,
                &section_path,
                levels,
            )?;
            maximum_relative_l2 = maximum_relative_l2.max(relative_l2);
            prepared.push(coded);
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
        .map(|tensor| kar_writer::Tensor {
            name: &tensor.name,
            dims: &tensor.dims,
            source_dtype: 0,
            source_digest: tensor.source_digest,
            source_offset: tensor.source_offset,
            data: kar_writer::TensorData::NestedFile {
                group: 32,
                nesting: 0,
                planes_min: 1,
                planes_max: levels,
                levels,
                path: &tensor.section_path,
                offset: 0,
                bytes: tensor.section_bytes,
                digest: tensor.section_digest,
            },
        })
        .collect::<Vec<_>>();
    let builder =
        format!("strata-next/experimental-sharded-derived-f32-topdown-v1:g32:l{levels}:sample-all");
    let source = kar_writer::SourceIdentity {
        name: "gguf-shards#derived-f32-le-v1",
        architecture: architecture
            .as_deref()
            .ok_or("GGUF shards have no architecture")?,
        builder: &builder,
        digest: identity.derived_sha256,
        total_elements: identity.derived_bytes / 4,
        bytes: identity.derived_bytes,
    };
    let archive = kar_writer::write_archive(destination, &source, &tensors)?;
    let archive_digest = hash_file(destination)?;
    let provenance_path = provenance_path(destination)?;
    if let Err(error) = write_provenance(
        &provenance_path,
        &sharded_provenance_value(&identity, archive_digest),
    ) {
        let _ = fs::remove_file(destination);
        return Err(error);
    }
    Ok(PreviewSummary {
        archive,
        archive_digest,
        maximum_relative_l2,
        tensor_distortions: Vec::new(),
        provenance_path: Some(provenance_path),
    })
}

/// Experimental full-size preparation. Tensor payloads are decoded, sampled,
/// and encoded in bounded chunks; each source shard is pinned by the manifest.
/// This path does not grant a model-quality or serving approval.
pub fn prepare_sharded_streamed(
    manifest: &Manifest,
    source_dir: &Path,
    destination: &Path,
    levels: u8,
) -> Result<PreviewSummary, String> {
    prepare_sharded_streamed_with_limit(
        manifest,
        source_dir,
        destination,
        levels,
        stream_parts::MAX_PART_ELEMENTS,
    )
}

pub fn prepare_sharded_streamed_ple(
    manifest: &Manifest,
    source_dir: &Path,
    destination: &Path,
    levels: u8,
    ple_part_elements: u64,
) -> Result<PreviewSummary, String> {
    stream_parts::validate_ple_limit(ple_part_elements)?;
    prepare_sharded_streamed_with_policy(
        manifest,
        source_dir,
        destination,
        levels,
        stream_parts::MAX_PART_ELEMENTS,
        Some(ple_part_elements),
    )
}

fn prepare_sharded_streamed_with_limit(
    manifest: &Manifest,
    source_dir: &Path,
    destination: &Path,
    levels: u8,
    max_part_elements: u64,
) -> Result<PreviewSummary, String> {
    prepare_sharded_streamed_with_policy(
        manifest,
        source_dir,
        destination,
        levels,
        max_part_elements,
        None,
    )
}

fn prepare_sharded_streamed_with_policy(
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

fn spool_raw_f32<R: Read + Seek>(
    reader: &mut R,
    absolute: u64,
    source_kind: u32,
    source_bytes: u64,
    path: &Path,
) -> Result<([u8; 32], [u8; 32], u64), String> {
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| error.to_string())?;
    let result = (|| {
        let mut writer = BufWriter::new(file);
        let mut source_hash = Sha256::new();
        let mut derived_hash = Sha256::new();
        let bytes = gguf_f32_stream::visit(
            reader,
            absolute,
            source_kind,
            source_bytes,
            |raw, f32_bytes| {
                source_hash.update(raw);
                derived_hash.update(f32_bytes);
                writer
                    .write_all(f32_bytes)
                    .map_err(|error| error.to_string())
            },
        )?;
        writer.flush().map_err(|error| error.to_string())?;
        writer
            .get_ref()
            .sync_all()
            .map_err(|error| error.to_string())?;
        Ok((
            source_hash.finalize().into(),
            derived_hash.finalize().into(),
            bytes,
        ))
    })();
    if result.is_err() {
        let _ = fs::remove_file(path);
    }
    result
}

fn prepare(
    source_path: &Path,
    destination: &Path,
    levels: u8,
    kind: PreviewKind,
) -> Result<PreviewSummary, String> {
    if !(1..=8).contains(&levels) {
        return Err("F32 preview requires 1..=8 KAR levels".into());
    }
    let index = gguf::tensor_index(source_path).map_err(|error| error.to_string())?;
    if index.summary.file_size > MAX_SOURCE_BYTES
        || index.tensors.is_empty()
        || index.tensors.len() > MAX_TENSORS
    {
        return Err("F32 preview exceeds its source or tensor-count limit".into());
    }
    let architecture = index
        .summary
        .architecture
        .as_deref()
        .ok_or("GGUF source has no architecture")?;
    let filename = source_path
        .file_name()
        .ok_or("GGUF source has no file name")?
        .to_string_lossy();
    let derived_identity = match kind {
        PreviewKind::F32 => None,
        PreviewKind::Iq3 => Some(DerivedIdentity::Iq3(derived_iq3::fingerprint(source_path)?)),
        PreviewKind::Mixed => Some(DerivedIdentity::Mixed(derived_mixed::fingerprint(
            source_path,
        )?)),
    };
    let source_name = match kind {
        PreviewKind::F32 => filename.to_string(),
        PreviewKind::Iq3 => format!("{filename}#derived-f32-le-v1"),
        PreviewKind::Mixed => format!("{filename}#mixed-derived-f32-le-v1"),
    };
    let original_digest = match &derived_identity {
        Some(identity) => identity.gguf_digest(),
        None => hash_file(source_path)?,
    };
    let staging_name = format!(
        "{}.parts-{}",
        destination
            .file_name()
            .ok_or("KAR destination has no file name")?
            .to_string_lossy(),
        std::process::id()
    );
    let staging_path = destination.with_file_name(staging_name);
    fs::create_dir(&staging_path).map_err(|error| error.to_string())?;
    let staging = StagingDir(staging_path);
    let mut source_file = File::open(source_path).map_err(|error| error.to_string())?;
    let mut total_elements = 0u64;
    let mut maximum_relative_l2 = 0.0f64;
    let mut prepared = Vec::with_capacity(index.tensors.len());
    for (number, tensor) in index.tensors.iter().enumerate() {
        let supported = match kind {
            PreviewKind::F32 => tensor.kind == 0,
            PreviewKind::Iq3 => tensor.kind == 21,
            PreviewKind::Mixed => matches!(tensor.kind, 0 | 1 | 21 | 30),
        };
        if !supported || tensor.dimensions.len() > 4 {
            return Err(format!(
                "{}: preview supports only {} tensors with up to four dimensions",
                tensor.name,
                match kind {
                    PreviewKind::F32 => "F32",
                    PreviewKind::Iq3 => "IQ3_S",
                    PreviewKind::Mixed => "F32/F16/BF16/IQ3_S",
                }
            ));
        }
        let elements = tensor
            .dimensions
            .iter()
            .try_fold(1u64, |product, dim| product.checked_mul(*dim))
            .ok_or("GGUF tensor element count overflow")?;
        total_elements = total_elements
            .checked_add(elements)
            .ok_or("GGUF model element count overflow")?;
        if elements > MAX_TENSOR_ELEMENTS {
            return Err("F32 preview exceeds its per-tensor element limit".into());
        }
        let absolute = index
            .summary
            .data_start
            .checked_add(tensor.offset)
            .ok_or("GGUF tensor offset overflow")?;
        source_file
            .seek(SeekFrom::Start(absolute))
            .map_err(|error| error.to_string())?;
        let mut raw = vec![0u8; tensor.bytes as usize];
        source_file
            .read_exact(&mut raw)
            .map_err(|error| error.to_string())?;
        let (weights, tensor_digest, source_offset) = if let Some(identity) = &derived_identity {
            let derived = identity.tensor(number);
            if derived.name != tensor.name
                || derived.source_kind != tensor.kind
                || Sha256::digest(&raw).as_slice() != derived.source_digest
            {
                return Err("GGUF tensor differs from derived source identity".into());
            }
            let weights = decode_source_tensor(tensor.kind, &raw, elements as usize)?;
            let mut digest = Sha256::new();
            for value in &weights {
                digest.update(value.to_le_bytes());
            }
            if digest.finalize().as_slice() != derived.f32_digest || derived.bytes != elements * 4 {
                return Err("decoded F32 tensor differs from derived source identity".into());
            }
            (weights, *derived.f32_digest, derived.offset)
        } else {
            let digest = Sha256::digest(&raw).into();
            let weights = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect::<Vec<_>>();
            (weights, digest, absolute)
        };
        drop(raw);
        let section_path = staging.0.join(format!("{number:06}.section"));
        let (coded, relative_l2) = encode_preview_tensor(
            &tensor.name,
            &tensor.dimensions,
            &weights,
            tensor_digest,
            source_offset,
            &section_path,
            levels,
        )?;
        maximum_relative_l2 = maximum_relative_l2.max(relative_l2);
        prepared.push(coded);
    }
    if source_file
        .metadata()
        .map_err(|error| error.to_string())?
        .len()
        != index.summary.file_size
        || hash_file(source_path)? != original_digest
    {
        return Err("GGUF source changed during F32 preparation".into());
    }
    let tensors = prepared
        .iter()
        .map(|tensor| kar_writer::Tensor {
            name: &tensor.name,
            dims: &tensor.dims,
            source_dtype: 0,
            source_digest: tensor.source_digest,
            source_offset: tensor.source_offset,
            data: kar_writer::TensorData::NestedFile {
                group: 32,
                nesting: 0,
                planes_min: 1,
                planes_max: levels,
                levels,
                path: &tensor.section_path,
                offset: 0,
                bytes: tensor.section_bytes,
                digest: tensor.section_digest,
            },
        })
        .collect::<Vec<_>>();
    let builder = format!(
        "strata-next/experimental-{}-topdown-v1:g32:l{levels}:sample-all",
        match kind {
            PreviewKind::F32 => "f32",
            PreviewKind::Iq3 => "iq3-derived-f32",
            PreviewKind::Mixed => "mixed-derived-f32",
        }
    );
    let (source_digest, source_bytes) = derived_identity
        .as_ref()
        .map(|identity| (identity.derived_digest(), identity.derived_bytes()))
        .unwrap_or((original_digest, index.summary.file_size));
    let source = kar_writer::SourceIdentity {
        name: &source_name,
        architecture,
        builder: &builder,
        digest: source_digest,
        total_elements,
        bytes: source_bytes,
    };
    let archive = kar_writer::write_archive(destination, &source, &tensors)?;
    let archive_digest = hash_file(destination)?;
    let provenance_path = if let Some(identity) = derived_identity {
        let path = provenance_path(destination)?;
        let manifest = provenance_value(&identity, archive_digest);
        if let Err(error) = write_provenance(&path, &manifest) {
            let _ = fs::remove_file(destination);
            return Err(error);
        }
        Some(path)
    } else {
        None
    };
    Ok(PreviewSummary {
        archive,
        archive_digest,
        maximum_relative_l2,
        tensor_distortions: Vec::new(),
        provenance_path,
    })
}

fn encode_preview_tensor(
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

fn verify_sharded_inner(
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

fn verify_derived(
    source_path: &Path,
    archive_path: &Path,
    kind: PreviewKind,
) -> Result<kar::Summary, String> {
    let identity = match kind {
        PreviewKind::F32 => return Err("F32 preview does not use derived provenance".into()),
        PreviewKind::Iq3 => DerivedIdentity::Iq3(derived_iq3::fingerprint(source_path)?),
        PreviewKind::Mixed => DerivedIdentity::Mixed(derived_mixed::fingerprint(source_path)?),
    };
    let (summary, sources) = kar::verify_with_sources(archive_path)?;
    if summary.source_digest != identity.derived_digest()
        || summary.source_bytes != identity.derived_bytes()
        || summary.source_total_elements.checked_mul(4) != Some(identity.derived_bytes())
        || sources.len() != identity.tensor_count()
    {
        return Err("KAR header differs from derived F32 source identity".into());
    }
    for (number, record) in sources.iter().enumerate() {
        let tensor = identity.tensor(number);
        let record_bytes = record
            .dimensions
            .iter()
            .try_fold(4u64, |size, dim| size.checked_mul(*dim))
            .ok_or("KAR tensor source byte count overflow")?;
        if record.name != tensor.name
            || record.dtype != 0
            || &record.digest != tensor.f32_digest
            || record.offset != tensor.offset
            || record_bytes != tensor.bytes
        {
            return Err(format!(
                "{}: KAR tensor source identity mismatch",
                tensor.name
            ));
        }
    }
    let archive_digest = hash_file(archive_path)?;
    let provenance = provenance_path(archive_path)?;
    let file = File::open(provenance).map_err(|error| error.to_string())?;
    let recorded: serde_json::Value =
        serde_json::from_reader(file).map_err(|error| error.to_string())?;
    if recorded != provenance_value(&identity, archive_digest) {
        return Err("derived preview provenance differs from source or archive".into());
    }
    Ok(summary)
}

fn decode_source_tensor(kind: u32, raw: &[u8], elements: usize) -> Result<Vec<f32>, String> {
    let weights = match kind {
        0 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect(),
        1 | 30 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let bits = u16::from_le_bytes(*pair);
                if kind == 1 {
                    kar_codec::f16_bits_to_f32(bits)
                } else {
                    f32::from_bits(u32::from(bits) << 16)
                }
            })
            .collect(),
        21 => {
            let mut values = vec![0.0f32; elements];
            iq3_s::decode_into(raw, &mut values)?;
            values
        }
        _ => return Err("unsupported GGUF tensor source kind".into()),
    };
    if weights.len() != elements {
        return Err("decoded GGUF tensor size differs from shape".into());
    }
    Ok(weights)
}

fn provenance_path(destination: &Path) -> Result<PathBuf, String> {
    Ok(destination.with_file_name(format!(
        "{}.provenance.json",
        destination
            .file_name()
            .ok_or("KAR destination has no file name")?
            .to_string_lossy()
    )))
}

fn provenance_value(identity: &DerivedIdentity, archive_digest: [u8; 32]) -> serde_json::Value {
    match identity {
        DerivedIdentity::Iq3(identity) => serde_json::json!({
        "schema": "strata-next/iq3-preview-provenance-v1",
        "derivation": "strata-next/iq3_s-to-f32-le-v1",
        "original_gguf_sha256": hex::encode(identity.gguf_sha256),
        "derived_f32_sha256": hex::encode(identity.derived_sha256),
        "derived_f32_bytes": identity.derived_bytes,
        "archive_sha256": hex::encode(archive_digest),
        "tensors": identity.tensors.iter().map(|tensor| serde_json::json!({
            "name": tensor.name,
            "derived_offset": tensor.derived_offset,
            "derived_bytes": tensor.derived_bytes,
            "iq3_sha256": hex::encode(tensor.iq3_sha256),
            "f32_sha256": hex::encode(tensor.f32_sha256),
        })).collect::<Vec<_>>(),
        }),
        DerivedIdentity::Mixed(identity) => serde_json::json!({
            "schema": "strata-next/mixed-preview-provenance-v1",
            "derivation": "strata-next/gguf-mixed-to-f32-le-v1",
            "original_gguf_sha256": hex::encode(identity.gguf_sha256),
            "derived_f32_sha256": hex::encode(identity.derived_sha256),
            "derived_f32_bytes": identity.derived_bytes,
            "archive_sha256": hex::encode(archive_digest),
            "tensors": identity.tensors.iter().map(|tensor| serde_json::json!({
                "name": tensor.name,
                "source_kind": tensor.source_kind,
                "source_sha256": hex::encode(tensor.source_sha256),
                "derived_offset": tensor.derived_offset,
                "derived_bytes": tensor.derived_bytes,
                "f32_sha256": hex::encode(tensor.f32_sha256),
            })).collect::<Vec<_>>(),
        }),
    }
}

fn sharded_provenance_value(
    identity: &derived_mixed::ShardedIdentity,
    archive_digest: [u8; 32],
) -> serde_json::Value {
    serde_json::json!({
        "schema": "strata-next/sharded-preview-provenance-v1",
        "derivation": "strata-next/gguf-shards-to-f32-le-v1",
        "derived_f32_sha256": hex::encode(identity.derived_sha256),
        "derived_f32_bytes": identity.derived_bytes,
        "archive_sha256": hex::encode(archive_digest),
        "shards": identity.shards.iter().map(|shard| serde_json::json!({
            "name": shard.name,
            "gguf_sha256": hex::encode(shard.gguf_sha256),
            "gguf_bytes": shard.gguf_bytes,
            "tensor_count": shard.tensor_count,
        })).collect::<Vec<_>>(),
        "tensors": identity.tensors.iter().map(|tensor| serde_json::json!({
            "name": tensor.name,
            "source_kind": tensor.source_kind,
            "source_sha256": hex::encode(tensor.source_sha256),
            "derived_offset": tensor.derived_offset,
            "derived_bytes": tensor.derived_bytes,
            "f32_sha256": hex::encode(tensor.f32_sha256),
        })).collect::<Vec<_>>(),
    })
}

fn partitioned_provenance(parts: &[Vec<stream_parts::PartIdentity>]) -> serde_json::Value {
    serde_json::json!(
        parts
            .iter()
            .filter(|group| group.len() > 1)
            .map(|group| {
                serde_json::json!({
                    "parent_name": group[0].parent_name,
                    "parent_dimensions": group[0].parent_dimensions,
                    "source_kind": group[0].source_kind,
                    "parts": group.iter().map(|part| serde_json::json!({
                        "name": part.name,
                        "dimensions": part.dimensions,
                        "source_byte_offset": part.source_byte_offset,
                        "source_bytes": part.source_bytes,
                        "source_sha256": hex::encode(part.source_sha256),
                        "derived_offset": part.derived_offset,
                        "derived_bytes": part.derived_bytes,
                        "f32_sha256": hex::encode(part.f32_sha256),
                    })).collect::<Vec<_>>(),
                })
            })
            .collect::<Vec<_>>()
    )
}

fn write_provenance(path: &Path, value: &serde_json::Value) -> Result<(), String> {
    if fs::symlink_metadata(path).is_ok() {
        return Err("provenance destination already exists".into());
    }
    let temporary = path.with_file_name(format!(
        "{}.part",
        path.file_name()
            .ok_or("provenance path has no file name")?
            .to_string_lossy()
    ));
    let result = (|| {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|error| error.to_string())?;
        serde_json::to_writer_pretty(&mut file, value).map_err(|error| error.to_string())?;
        use std::io::Write;
        file.write_all(b"\n").map_err(|error| error.to_string())?;
        file.sync_all().map_err(|error| error.to_string())?;
        fs::hard_link(&temporary, path).map_err(|error| error.to_string())?;
        Ok(())
    })();
    let _ = fs::remove_file(&temporary);
    result
}

fn hash_file(path: &Path) -> Result<[u8; 32], String> {
    let mut source = File::open(path).map_err(|error| error.to_string())?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = source
            .read(&mut buffer)
            .map_err(|error| error.to_string())?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(digest.finalize().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kar_payload_preflight_rejects_too_small_volumes_conservatively() {
        assert_eq!(
            minimum_part_payload_bytes(707_775_598_080, 2).unwrap(),
            44_235_974_880
        );
        assert!(minimum_part_payload_bytes(707_775_598_080, 2).unwrap() > 23 * (1 << 30));
        assert_eq!(minimum_part_payload_bytes(4, 8).unwrap(), 4);
        assert!(minimum_part_payload_bytes(u64::MAX, 8).is_err());
    }
    use crate::model::ModelFile;

    fn string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }

    fn one_shard(name: &str, kind: u32, elements: u64, payload: &[u8]) -> Vec<u8> {
        one_shard_with_arch(name, kind, elements, payload, true)
    }

    fn one_shard_with_arch(
        name: &str,
        kind: u32,
        elements: u64,
        payload: &[u8],
        include_architecture: bool,
    ) -> Vec<u8> {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        gguf.extend_from_slice(&u64::from(include_architecture).to_le_bytes());
        if include_architecture {
            string(&mut gguf, "general.architecture");
            gguf.extend_from_slice(&8u32.to_le_bytes());
            string(&mut gguf, "qwen35");
        }
        string(&mut gguf, name);
        gguf.extend_from_slice(&1u32.to_le_bytes());
        gguf.extend_from_slice(&elements.to_le_bytes());
        gguf.extend_from_slice(&kind.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        gguf.resize(gguf.len().div_ceil(32) * 32, 0);
        gguf.extend_from_slice(payload);
        gguf
    }

    fn ple_shard(payload: &[u8]) -> Vec<u8> {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        string(&mut gguf, "general.architecture");
        gguf.extend_from_slice(&8u32.to_le_bytes());
        string(&mut gguf, "qwen35");
        string(&mut gguf, stream_parts::PLE_TENSOR_NAME);
        gguf.extend_from_slice(&2u32.to_le_bytes());
        gguf.extend_from_slice(&32u64.to_le_bytes());
        gguf.extend_from_slice(&16u64.to_le_bytes());
        gguf.extend_from_slice(&0u32.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        gguf.resize(gguf.len().div_ceil(32) * 32, 0);
        gguf.extend_from_slice(payload);
        gguf
    }

    #[test]
    fn converts_two_small_f32_gguf_tensors_and_rejects_duplicate_output() {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&2u64.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        string(&mut gguf, "general.architecture");
        gguf.extend_from_slice(&8u32.to_le_bytes());
        string(&mut gguf, "qwen35");
        for (name, offset) in [("first", 0u64), ("second", 128)] {
            string(&mut gguf, name);
            gguf.extend_from_slice(&1u32.to_le_bytes());
            gguf.extend_from_slice(&32u64.to_le_bytes());
            gguf.extend_from_slice(&0u32.to_le_bytes());
            gguf.extend_from_slice(&offset.to_le_bytes());
        }
        let data_start = gguf.len().div_ceil(32) * 32;
        gguf.resize(data_start, 0);
        for index in 0..64 {
            let value = [-1.0f32, -0.25, 0.25, 1.0][index % 4];
            gguf.extend_from_slice(&value.to_le_bytes());
        }
        let source_path =
            std::env::temp_dir().join(format!("strata-preview-{}.gguf", std::process::id()));
        let output =
            std::env::temp_dir().join(format!("strata-preview-{}.kar", std::process::id()));
        let _ = fs::remove_file(&output);
        fs::write(&source_path, &gguf).unwrap();
        let summary = prepare_f32(&source_path, &output, 2).unwrap();
        assert_eq!(summary.archive.tensor_count, 2);
        assert_eq!(summary.archive.total_elements, 64);
        assert!(summary.maximum_relative_l2.is_finite());
        assert_eq!(
            summary.archive.source_digest,
            hash_file(&source_path).unwrap()
        );
        assert_eq!(summary.archive_digest, hash_file(&output).unwrap());
        let staging = output.with_file_name(format!(
            "{}.parts-{}",
            output.file_name().unwrap().to_string_lossy(),
            std::process::id()
        ));
        assert!(!staging.exists());
        assert!(prepare_f32(&source_path, &output, 2).is_err());
        assert!(!staging.exists());
        let failed_source =
            std::env::temp_dir().join(format!("strata-preview-bad-{}.gguf", std::process::id()));
        let failed_output =
            std::env::temp_dir().join(format!("strata-preview-bad-{}.kar", std::process::id()));
        let _ = fs::remove_file(&failed_output);
        let mut broken = gguf.clone();
        let last = broken.len() - 4;
        broken[last..].copy_from_slice(&f32::NAN.to_le_bytes());
        fs::write(&failed_source, broken).unwrap();
        assert!(
            prepare_f32(&failed_source, &failed_output, 2)
                .unwrap_err()
                .contains("invalid KAR normalization input")
        );
        assert!(!failed_output.exists());
        let failed_staging = failed_output.with_file_name(format!(
            "{}.parts-{}",
            failed_output.file_name().unwrap().to_string_lossy(),
            std::process::id()
        ));
        assert!(!failed_staging.exists());
        fs::remove_file(failed_source).unwrap();
        fs::remove_file(&output).unwrap();
        fs::remove_file(&source_path).unwrap();
    }

    #[test]
    fn refuses_quantized_gguf_until_source_decoder_is_available() {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        string(&mut gguf, "general.architecture");
        gguf.extend_from_slice(&8u32.to_le_bytes());
        string(&mut gguf, "qwen35");
        string(&mut gguf, "expert");
        gguf.extend_from_slice(&1u32.to_le_bytes());
        gguf.extend_from_slice(&256u64.to_le_bytes());
        gguf.extend_from_slice(&21u32.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        gguf.resize(gguf.len().div_ceil(32) * 32, 0);
        gguf.extend_from_slice(&[0u8; 110]);
        let source_path =
            std::env::temp_dir().join(format!("strata-preview-iq3-{}.gguf", std::process::id()));
        let output =
            std::env::temp_dir().join(format!("strata-preview-iq3-{}.kar", std::process::id()));
        let _ = fs::remove_file(&output);
        fs::write(&source_path, gguf).unwrap();
        assert!(
            prepare_f32(&source_path, &output, 2)
                .unwrap_err()
                .contains("supports only F32")
        );
        assert!(!output.exists());
        fs::remove_file(source_path).unwrap();
    }

    #[test]
    fn prepares_iq3_preview_with_virtual_f32_source_and_provenance() {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        string(&mut gguf, "general.architecture");
        gguf.extend_from_slice(&8u32.to_le_bytes());
        string(&mut gguf, "qwen35");
        string(&mut gguf, "expert");
        gguf.extend_from_slice(&1u32.to_le_bytes());
        gguf.extend_from_slice(&256u64.to_le_bytes());
        gguf.extend_from_slice(&21u32.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        gguf.resize(gguf.len().div_ceil(32) * 32, 0);
        let mut block = [0u8; iq3_s::BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for (index, byte) in block[2..66].iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(3);
        }
        block[74] = 0x55;
        gguf.extend_from_slice(&block);
        let base =
            std::env::temp_dir().join(format!("strata-preview-iq3-good-{}", std::process::id()));
        let source_path = base.with_extension("gguf");
        let output = base.with_extension("kar");
        let provenance = output.with_file_name(format!(
            "{}.provenance.json",
            output.file_name().unwrap().to_string_lossy()
        ));
        let _ = fs::remove_file(&output);
        let _ = fs::remove_file(&provenance);
        fs::write(&source_path, gguf).unwrap();
        let identity = derived_iq3::fingerprint(&source_path).unwrap();
        let result = prepare_iq3(&source_path, &output, 2).unwrap();
        assert_eq!(result.archive.source_digest, identity.derived_sha256);
        assert_eq!(result.archive.source_bytes, identity.derived_bytes);
        assert_eq!(
            result.provenance_path.as_deref(),
            Some(provenance.as_path())
        );
        assert_eq!(kar::verify(&output).unwrap(), result.archive);
        let record: serde_json::Value =
            serde_json::from_slice(&fs::read(&provenance).unwrap()).unwrap();
        assert_eq!(
            record["original_gguf_sha256"],
            hex::encode(identity.gguf_sha256)
        );
        assert_eq!(
            record["derived_f32_sha256"],
            hex::encode(identity.derived_sha256)
        );
        assert_eq!(record["archive_sha256"], hex::encode(result.archive_digest));
        assert!(result.maximum_relative_l2.is_finite());
        assert_eq!(verify_iq3(&source_path, &output).unwrap(), result.archive);
        let saved_provenance = fs::read(&provenance).unwrap();
        let mut changed = record.clone();
        changed["archive_sha256"] = serde_json::Value::String("00".repeat(32));
        fs::write(&provenance, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert!(
            verify_iq3(&source_path, &output)
                .unwrap_err()
                .contains("provenance differs")
        );
        fs::write(&provenance, saved_provenance).unwrap();
        assert!(verify_iq3(&source_path, &output).is_ok());
        let blocked_output = base.with_file_name(format!(
            "strata-preview-iq3-blocked-{}.kar",
            std::process::id()
        ));
        let blocked_provenance = blocked_output.with_file_name(format!(
            "{}.provenance.json",
            blocked_output.file_name().unwrap().to_string_lossy()
        ));
        let _ = fs::remove_file(&blocked_output);
        fs::write(&blocked_provenance, b"reserved").unwrap();
        assert!(
            prepare_iq3(&source_path, &blocked_output, 2)
                .unwrap_err()
                .contains("provenance destination already exists")
        );
        assert!(!blocked_output.exists());
        fs::remove_file(blocked_provenance).unwrap();
        fs::remove_file(provenance).unwrap();
        fs::remove_file(output).unwrap();
        fs::remove_file(source_path).unwrap();
    }

    #[test]
    fn prepares_and_verifies_mixed_preview_with_each_source_kind() {
        let tensors = [
            ("bf16", 30u32, 320u64, 32u64),
            ("iq3", 21, 0, 256),
            ("f16", 1, 256, 32),
            ("f32", 0, 128, 32),
        ];
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        string(&mut gguf, "general.architecture");
        gguf.extend_from_slice(&8u32.to_le_bytes());
        string(&mut gguf, "qwen35");
        for (name, kind, offset, elements) in tensors {
            string(&mut gguf, name);
            gguf.extend_from_slice(&1u32.to_le_bytes());
            gguf.extend_from_slice(&elements.to_le_bytes());
            gguf.extend_from_slice(&kind.to_le_bytes());
            gguf.extend_from_slice(&offset.to_le_bytes());
        }
        gguf.resize(gguf.len().div_ceil(32) * 32, 0);
        let mut payload = vec![0u8; 384];
        payload[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for (index, byte) in payload[2..66].iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(3);
        }
        payload[74] = 0x55;
        let values = [-1.0f32, -0.25, 0.25, 1.0];
        for index in 0..32 {
            let value = values[index % values.len()];
            payload[128 + 4 * index..132 + 4 * index].copy_from_slice(&value.to_le_bytes());
            let f16 = kar_codec::f32_to_f16_bits(value).to_le_bytes();
            payload[256 + 2 * index..258 + 2 * index].copy_from_slice(&f16);
            let bf16 = (value.to_bits() >> 16) as u16;
            payload[320 + 2 * index..322 + 2 * index].copy_from_slice(&bf16.to_le_bytes());
        }
        gguf.extend_from_slice(&payload);
        let base =
            std::env::temp_dir().join(format!("strata-preview-mixed-{}", std::process::id()));
        let source_path = base.with_extension("gguf");
        let output = base.with_extension("kar");
        let provenance = provenance_path(&output).unwrap();
        let _ = fs::remove_file(&output);
        let _ = fs::remove_file(&provenance);
        fs::write(&source_path, gguf).unwrap();
        let identity = derived_mixed::fingerprint(&source_path).unwrap();
        let result = prepare_mixed(&source_path, &output, 2).unwrap();
        assert_eq!(result.archive.source_digest, identity.derived_sha256);
        assert_eq!(result.archive.source_bytes, identity.derived_bytes);
        assert_eq!(result.archive.tensor_count, 4);
        assert_eq!(verify_mixed(&source_path, &output).unwrap(), result.archive);
        assert!(verify_iq3(&source_path, &output).is_err());
        let record: serde_json::Value =
            serde_json::from_slice(&fs::read(&provenance).unwrap()).unwrap();
        assert_eq!(record["schema"], "strata-next/mixed-preview-provenance-v1");
        assert_eq!(record["tensors"][0]["source_kind"], 30);
        assert!(result.maximum_relative_l2.is_finite());
        fs::remove_file(provenance).unwrap();
        fs::remove_file(output).unwrap();
        fs::remove_file(source_path).unwrap();
    }

    #[cfg(unix)] // archive preparation is an offline Unix tool

    #[tokio::test]
    async fn prepares_and_verifies_manifest_pinned_sharded_preview() {
        let directory =
            std::env::temp_dir().join(format!("strata-preview-shards-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir(&directory).unwrap();
        let mut dense = Vec::new();
        for index in 0..32 {
            dense.extend_from_slice(&[-1.0f32, -0.25, 0.25, 1.0][index % 4].to_le_bytes());
        }
        let f32 = one_shard("dense", 0, 32, &dense);
        let mut block = [0u8; iq3_s::BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for (index, byte) in block[2..66].iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(3);
        }
        block[74] = 0x55;
        let iq3 = one_shard_with_arch("expert", 21, 256, &block, false);
        fs::write(directory.join("a-f32.gguf"), &f32).unwrap();
        fs::write(directory.join("z-iq3.gguf"), &iq3).unwrap();
        let mut manifest = Manifest {
            schema_version: 1,
            files: vec![
                ModelFile {
                    name: "z-iq3.gguf".into(),
                    url: "https://example.invalid/z".into(),
                    size: iq3.len() as u64,
                    sha256: hex::encode(Sha256::digest(&iq3)),
                },
                ModelFile {
                    name: "a-f32.gguf".into(),
                    url: "https://example.invalid/a".into(),
                    size: f32.len() as u64,
                    sha256: hex::encode(Sha256::digest(&f32)),
                },
            ],
        };
        let output = directory.join("sharded.kar");
        let identity = derived_mixed::fingerprint_shards(&manifest, &directory).unwrap();
        let result = prepare_sharded(&manifest, &directory, &output, 2).unwrap();
        assert_eq!(result.archive.tensor_count, 2);
        assert_eq!(result.archive.source_digest, identity.derived_sha256);
        assert_eq!(result.archive.source_bytes, identity.derived_bytes);
        assert_eq!(
            verify_sharded(&manifest, &directory, &output).unwrap(),
            result.archive
        );
        assert!(matches!(
            crate::model_pipeline::ensure_sharded_preview(&manifest, &directory, &output, 2)
                .await
                .unwrap(),
            crate::model_pipeline::PreviewOutcome::Reused(_)
        ));
        assert!(
            crate::model_pipeline::ensure_sharded_preview(&manifest, &directory, &output, 3)
                .await
                .is_err()
        );
        let record: serde_json::Value =
            serde_json::from_slice(&fs::read(result.provenance_path.unwrap()).unwrap()).unwrap();
        assert_eq!(
            record["schema"],
            "strata-next/sharded-preview-provenance-v1"
        );
        assert_eq!(record["shards"][0]["name"], "a-f32.gguf");
        assert_eq!(record["tensors"][1]["derived_offset"], 128);
        let streamed_output = directory.join("streamed.kar");
        let streamed =
            prepare_sharded_streamed(&manifest, &directory, &streamed_output, 2).unwrap();
        assert_eq!(streamed.archive.source_digest, identity.derived_sha256);
        assert_eq!(streamed.archive.tensor_count, 2);
        let decoded = kar::decode_preview_tensor(&streamed_output, "dense", 2).unwrap();
        let reference = dense
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect::<Vec<_>>();
        assert_eq!(decoded.len(), reference.len());
        assert!(
            decoded
                .iter()
                .zip(&reference)
                .all(|(actual, expected)| (actual - expected).abs() < 0.1)
        );
        assert_eq!(
            verify_sharded_streamed(&manifest, &directory, &streamed_output, 2).unwrap(),
            streamed.archive
        );
        let sampled =
            crate::kar_quality::analyze(&manifest, &directory, &streamed_output, 2).unwrap();
        assert_eq!(
            sampled.records.len(),
            streamed.archive.tensor_count as usize
        );
        assert!(
            sampled
                .records
                .iter()
                .all(|record| { record.sampled_elements > 0 && record.relative_l2.is_finite() })
        );
        let reused = crate::kar_quality::analyze_previously_verified(
            &manifest,
            &directory,
            &streamed_output,
            2,
        )
        .unwrap();
        assert!(
            reused
                .records
                .iter()
                .zip(&sampled.records)
                .all(|(a, b)| { a.name == b.name && a.relative_l2 == b.relative_l2 })
        );
        assert!(verify_sharded_streamed(&manifest, &directory, &streamed_output, 3).is_err());
        assert!(verify_sharded(&manifest, &directory, &streamed_output).is_err());
        let streamed_record: serde_json::Value =
            serde_json::from_slice(&fs::read(streamed.provenance_path.unwrap()).unwrap()).unwrap();
        assert_eq!(
            streamed_record["schema"],
            "strata-next/sharded-stream-provenance-v4"
        );
        assert_eq!(
            streamed_record["partitioned_tensors"],
            serde_json::json!([])
        );
        assert_eq!(streamed_record["levels"], 2);
        assert!(prepare_sharded_streamed(&manifest, &directory, &streamed_output, 2).is_err());
        manifest.files[0].sha256 = "00".repeat(32);
        assert!(verify_sharded(&manifest, &directory, &output).is_err());
        assert!(verify_sharded_streamed(&manifest, &directory, &streamed_output, 2).is_err());
        manifest.files[0].sha256 = hex::encode(Sha256::digest(&iq3));
        let mut corrupted = fs::read(&output).unwrap();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 1;
        fs::write(&output, corrupted).unwrap();
        assert!(
            crate::model_pipeline::ensure_sharded_preview(&manifest, &directory, &output, 2)
                .await
                .is_err()
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(unix)] // archive preparation is an offline Unix tool

    #[test]
    fn streamed_preparation_keeps_unsplittable_tensors_exact() {
        let directory =
            std::env::temp_dir().join(format!("strata-stream-raw-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir(&directory).unwrap();
        let mut files = Vec::new();
        for (name, kind, elements, payload) in [
            ("a", 21, 256, vec![0u8; iq3_s::BLOCK_BYTES]),
            ("b", 20, 32, vec![0u8; 18]),
        ] {
            let bytes = one_shard_with_arch(name, kind, elements, &payload, name == "a");
            let filename = format!("{name}.gguf");
            fs::write(directory.join(&filename), &bytes).unwrap();
            files.push(ModelFile {
                name: filename,
                url: "https://example.invalid/source".into(),
                size: bytes.len() as u64,
                sha256: hex::encode(Sha256::digest(&bytes)),
            });
        }
        let manifest = Manifest {
            schema_version: 1,
            files,
        };
        let archive = directory.join("raw.kar");
        let result = prepare_sharded_streamed(&manifest, &directory, &archive, 2).unwrap();
        assert_eq!(result.archive.max_planes, 0);
        assert_eq!(result.maximum_relative_l2, 0.0);
        let sampled = crate::kar_quality::analyze(&manifest, &directory, &archive, 2).unwrap();
        assert_eq!(sampled.records.len(), 2);
        assert!(
            sampled
                .records
                .iter()
                .all(|record| record.relative_l2 == 0.0)
        );
        let reused =
            crate::kar_quality::analyze_previously_verified(&manifest, &directory, &archive, 2)
                .unwrap();
        assert!(
            reused
                .records
                .iter()
                .all(|record| record.relative_l2 == 0.0)
        );
        assert_eq!(
            verify_sharded_streamed(&manifest, &directory, &archive, 2).unwrap(),
            result.archive
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(unix)] // archive preparation is an offline Unix tool

    #[test]
    fn selected_overlay_reconstructs_source_and_cleans_staging() {
        let directory = std::env::temp_dir().join(format!("strata-overlay-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir(&directory).unwrap();
        let values = (0..256)
            .map(|index| (index as f32 - 127.5) / 128.0)
            .collect::<Vec<_>>();
        let dense = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let files = [
            ("a.gguf", one_shard("dense", 0, 256, &dense)),
            (
                "b.gguf",
                one_shard_with_arch("extra", 21, 256, &[0u8; iq3_s::BLOCK_BYTES], false),
            ),
        ]
        .into_iter()
        .map(|(name, bytes)| {
            fs::write(directory.join(name), &bytes).unwrap();
            ModelFile {
                name: name.into(),
                url: "https://example.invalid/source".into(),
                size: bytes.len() as u64,
                sha256: hex::encode(Sha256::digest(&bytes)),
            }
        })
        .collect();
        let manifest = Manifest {
            schema_version: 1,
            files,
        };
        let base = directory.join("base.kar");
        let prepared = prepare_sharded_streamed(&manifest, &directory, &base, 2).unwrap();
        let policy = directory.join("candidates.json");
        fs::write(
            &policy,
            serde_json::to_vec(&serde_json::json!({
                "schema": "strata-next/proposed-kar-precision-candidates-v1",
                "source_archive_sha256": hex::encode(prepared.archive_digest),
                "proposed_levels": 3,
                "records": [{"name": "dense", "elements": 256}],
            }))
            .unwrap(),
        )
        .unwrap();
        let overlay = directory.join("overlay.kar");
        let result =
            crate::kar_overlay::prepare(&manifest, &directory, &base, &policy, &overlay).unwrap();
        assert_eq!(result.record_count, 1);
        assert_eq!(kar::verify(&overlay).unwrap().max_planes, 3);
        assert!(result.maximum_relative_l2.is_finite());
        let decoded = kar::decode_preview_tensor(&overlay, "dense", 3).unwrap();
        let error_sum = decoded
            .iter()
            .zip(&values)
            .map(|(actual, expected)| f64::from(actual - expected).powi(2))
            .sum::<f64>();
        let reference_sum = values
            .iter()
            .map(|value| f64::from(*value).powi(2))
            .sum::<f64>();
        assert!(((error_sum / reference_sum).sqrt() - result.maximum_relative_l2).abs() < 1e-7);
        assert!(result.provenance_path.exists());
        let comparison =
            crate::kar_overlay::compare(&manifest, &directory, &base, &overlay).unwrap();
        assert_eq!(comparison.records.len(), 1);
        assert_eq!(comparison.records[0].name, "dense");
        let selection = crate::kar_overlay::resolve_verified(&base, &overlay).unwrap();
        assert_eq!(selection.replacement_count, 1);
        assert_eq!(selection.records.len(), 2);
        assert_eq!(selection.records[0].name, "dense");
        assert_eq!(selection.records[0].archive, "overlay");
        assert_eq!(selection.records[1].archive, "base");
        let mut provenance: serde_json::Value =
            serde_json::from_slice(&fs::read(&result.provenance_path).unwrap()).unwrap();
        provenance["records"][0]["f32_sha256"] = serde_json::json!("00".repeat(32));
        fs::write(
            &result.provenance_path,
            serde_json::to_vec(&provenance).unwrap(),
        )
        .unwrap();
        assert!(crate::kar_overlay::resolve_verified(&base, &overlay).is_err());
        assert!(
            (comparison.records[0].overlay_relative_l2 - result.maximum_relative_l2).abs() < 1e-7
        );
        assert!(
            !directory
                .join(format!(
                    "overlay.kar.overlay-sections-{}",
                    std::process::id()
                ))
                .exists()
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(unix)] // archive preparation is an offline Unix tool

    #[test]
    fn streamed_sharded_archive_roundtrips_partitioned_tensor_records() {
        let directory =
            std::env::temp_dir().join(format!("strata-stream-split-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir(&directory).unwrap();
        let dense = (0..512)
            .flat_map(|index| [-1.0f32, -0.25, 0.25, 1.0][index % 4].to_le_bytes())
            .collect::<Vec<_>>();
        let dense_shard = one_shard("dense", 0, 512, &dense);
        let mut block = [0u8; iq3_s::BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let iq3_shard = one_shard_with_arch("expert", 21, 256, &block, false);
        let files = [("a-dense.gguf", dense_shard), ("z-iq3.gguf", iq3_shard)]
            .into_iter()
            .map(|(name, bytes)| {
                fs::write(directory.join(name), &bytes).unwrap();
                ModelFile {
                    name: name.into(),
                    url: "https://example.invalid/source".into(),
                    size: bytes.len() as u64,
                    sha256: hex::encode(Sha256::digest(&bytes)),
                }
            })
            .collect();
        let manifest = Manifest {
            schema_version: 1,
            files,
        };
        let archive = directory.join("split.kar");
        let result =
            prepare_sharded_streamed_with_limit(&manifest, &directory, &archive, 2, 256).unwrap();
        assert_eq!(result.archive.tensor_count, 3);
        assert_eq!(result.tensor_distortions.len(), 3);
        assert_eq!(
            result.maximum_relative_l2,
            result
                .tensor_distortions
                .iter()
                .map(|entry| entry.relative_l2)
                .fold(0.0f64, f64::max)
        );
        assert!(
            result
                .tensor_distortions
                .iter()
                .all(|entry| entry.section_bytes > 0 && entry.relative_l2.is_finite())
        );
        assert_eq!(
            verify_sharded_inner(&manifest, &directory, &archive, Some(2), 256, None).unwrap(),
            result.archive
        );
        assert!(verify_sharded_streamed(&manifest, &directory, &archive, 2).is_err());
        let provenance: serde_json::Value =
            serde_json::from_slice(&fs::read(result.provenance_path.unwrap()).unwrap()).unwrap();
        let parts = provenance["partitioned_tensors"][0]["parts"]
            .as_array()
            .unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["dimensions"], serde_json::json!([256]));
        assert_eq!(parts[1]["derived_offset"], 1024);
        for (number, part) in parts.iter().enumerate() {
            let name = part["name"].as_str().unwrap();
            let decoded = kar::decode_preview_tensor(&archive, name, 2).unwrap();
            assert_eq!(decoded.len(), 256);
            for (actual, original) in decoded.iter().zip(
                dense[number * 1024..(number + 1) * 1024]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word)),
            ) {
                assert!((actual - original).abs() < 0.1);
            }
        }
        fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(unix)] // archive preparation is an offline Unix tool

    #[test]
    fn ple_partition_policy_is_versioned_and_verified() {
        let directory = std::env::temp_dir().join(format!(
            "strata-ple-parts-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&directory).unwrap();
        let ple_values = (0..512)
            .flat_map(|index| ((index as f32 - 255.5) / 256.0).to_le_bytes())
            .collect::<Vec<_>>();
        let mut block = [0u8; iq3_s::BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let dense_values = (0..256)
            .map(|index| (index as f32 - 127.5) / 128.0)
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let files = [
            ("a-ple.gguf", ple_shard(&ple_values)),
            (
                "m-dense.gguf",
                one_shard_with_arch("dense", 0, 256, &dense_values, false),
            ),
            (
                "z-expert.gguf",
                one_shard_with_arch("expert", 21, 256, &block, false),
            ),
        ]
        .into_iter()
        .map(|(name, bytes)| {
            fs::write(directory.join(name), &bytes).unwrap();
            ModelFile {
                name: name.into(),
                url: "https://example.invalid/source".into(),
                size: bytes.len() as u64,
                sha256: hex::encode(Sha256::digest(&bytes)),
            }
        })
        .collect();
        let manifest = Manifest {
            schema_version: 1,
            files,
        };
        let archive = directory.join("ple.kar");
        let prepared =
            prepare_sharded_streamed_ple(&manifest, &directory, &archive, 2, 128).unwrap();
        assert_eq!(prepared.archive.tensor_count, 6);
        assert_eq!(
            verify_sharded_streamed_ple(&manifest, &directory, &archive, 2, 128).unwrap(),
            prepared.archive
        );
        assert!(verify_sharded_streamed(&manifest, &directory, &archive, 2).is_err());
        assert!(verify_sharded_streamed_ple(&manifest, &directory, &archive, 2, 256).is_err());
        let provenance: serde_json::Value =
            serde_json::from_slice(&fs::read(prepared.provenance_path.unwrap()).unwrap()).unwrap();
        assert_eq!(
            provenance["schema"],
            "strata-next/sharded-stream-provenance-v5"
        );
        assert_eq!(provenance["ple_part_elements"], 128);
        assert_eq!(
            provenance["partitioned_tensors"][0]["parts"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        let policy = directory.join("candidates.json");
        fs::write(
            &policy,
            serde_json::to_vec(&serde_json::json!({
                "schema": "strata-next/proposed-kar-precision-candidates-v1",
                "source_archive_sha256": hex::encode(prepared.archive_digest),
                "proposed_levels": 3,
                "records": [
                    {"name": "dense", "elements": 256},
                    {"name": "per_layer_token_embd.weight#strata-part-001-of-004", "elements": 128}
                ],
            }))
            .unwrap(),
        )
        .unwrap();
        let overlay = directory.join("overlay.kar");
        crate::kar_overlay::prepare(&manifest, &directory, &archive, &policy, &overlay).unwrap();
        let selection = crate::kar_overlay::resolve_verified(&archive, &overlay).unwrap();
        assert_eq!(selection.replacement_count, 2);
        assert_eq!(selection.records.len(), 6);
        let memory = crate::kar_memory::plan_selected(&archive, &overlay, 2, 3, 1 << 20).unwrap();
        assert_eq!(memory.record_count, 6);
        assert_eq!(memory.replacement_count, 2);
        assert!(memory.selected_overlay_compressed_bytes > 0);
        assert_eq!(
            memory
                .largest_records
                .iter()
                .filter(|record| record.archive == "overlay")
                .count(),
            2
        );
        assert_eq!(
            memory.selected_compressed_bytes,
            memory.selected_base_compressed_bytes + memory.selected_overlay_compressed_bytes
        );
        let comparison =
            crate::kar_overlay::compare(&manifest, &directory, &archive, &overlay).unwrap();
        assert_eq!(comparison.records.len(), 2);
        assert_eq!(comparison.records[1].elements, 128);
        let sidecar = archive.with_file_name("ple.kar.provenance.json");
        let mut corrupted: serde_json::Value =
            serde_json::from_slice(&fs::read(&sidecar).unwrap()).unwrap();
        corrupted["partitioned_tensors"][0]["parts"][0]["source_byte_offset"] = 4.into();
        fs::write(&sidecar, serde_json::to_vec(&corrupted).unwrap()).unwrap();
        assert!(crate::kar_overlay::compare(&manifest, &directory, &archive, &overlay).is_err());
        fs::remove_dir_all(directory).unwrap();
    }
}
