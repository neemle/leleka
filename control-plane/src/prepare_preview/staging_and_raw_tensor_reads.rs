//! What the preview preparation and verification share: the staging directory, the checked sizes and offsets, raw
//! tensor reads and their digests. Separate from `prepare_preview` so both directions use one set of checks.

use super::{
    Digest, File, Path, PathBuf, PreparedTensor, Read, Seek, SeekFrom, Sha256, StagingDir, derived_mixed, fs, gguf,
    hash_file, kar_shard_plan, kar_writer, partitioned_provenance, provenance_path, write_provenance,
};

pub(super) fn require_levels(levels: u8, message: &str) -> Result<(), String> {
    if !(1..=8).contains(&levels) {
        return Err(message.into());
    }
    Ok(())
}

pub(super) fn staging_dir(destination: &Path, infix: &str) -> Result<StagingDir, String> {
    let staging_path = destination.with_file_name(format!(
        "{}.{infix}-{}",
        destination
            .file_name()
            .ok_or("KAR destination has no file name")?
            .to_string_lossy(),
        std::process::id()
    ));
    fs::create_dir(&staging_path).map_err(|error| error.to_string())?;
    Ok(StagingDir(staging_path))
}

pub(super) fn tensor_elements(dimensions: &[u64]) -> Result<u64, String> {
    let count = dimensions
        .iter()
        .try_fold(1u64, |count, dim| count.checked_mul(*dim))
        .ok_or("GGUF tensor element count overflow")?;
    Ok(count)
}

pub(super) fn checked_offset(base: u64, add: u64, message: &str) -> Result<u64, String> {
    base.checked_add(add).ok_or_else(|| message.to_string())
}

pub(super) fn read_raw_tensor(
    source: &mut File,
    absolute: u64,
    bytes: u64,
) -> Result<Vec<u8>, String> {
    source
        .seek(SeekFrom::Start(absolute))
        .map_err(|error| error.to_string())?;
    let mut raw = vec![0u8; bytes as usize];
    source
        .read_exact(&mut raw)
        .map_err(|error| error.to_string())?;
    Ok(raw)
}

pub(super) fn f32_digest(weights: &[f32]) -> [u8; 32] {
    let mut digest = Sha256::new();
    for value in weights {
        digest.update(value.to_le_bytes());
    }
    digest.finalize().into()
}

pub(super) fn f32_from_le(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

pub(super) fn nested_file_data(tensor: &PreparedTensor, levels: u8) -> kar_writer::TensorData<'_> {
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
}

pub(super) fn nested_tensors(
    prepared: &[PreparedTensor],
    levels: u8,
) -> Vec<kar_writer::Tensor<'_>> {
    prepared
        .iter()
        .map(|tensor| kar_writer::Tensor {
            name: &tensor.name,
            dims: &tensor.dims,
            source_dtype: 0,
            source_digest: tensor.source_digest,
            source_offset: tensor.source_offset,
            data: nested_file_data(tensor, levels),
        })
        .collect()
}

/// A source shard opened for tensor-by-tensor preparation.
pub(super) struct OpenShard {
    pub(super) path: PathBuf,
    pub(super) index: gguf::TensorIndex,
    pub(super) source: File,
}

fn require_same_architecture(
    architecture: &mut Option<String>,
    index: &gguf::TensorIndex,
) -> Result<(), String> {
    let Some(shard_architecture) = index.summary.architecture.as_deref() else {
        return Ok(());
    };
    if architecture
        .as_deref()
        .is_some_and(|expected| expected != shard_architecture)
    {
        return Err("GGUF shard architectures differ".into());
    }
    architecture.get_or_insert_with(|| shard_architecture.to_owned());
    Ok(())
}

pub(super) fn open_shard(
    source_dir: &Path,
    shard: &derived_mixed::ShardIdentity,
    architecture: &mut Option<String>,
) -> Result<OpenShard, String> {
    let path = source_dir.join(&shard.name);
    let index = gguf::tensor_index(&path).map_err(|error| error.to_string())?;
    require_same_architecture(architecture, &index)?;
    if index.tensors.len() != shard.tensor_count || index.summary.file_size != shard.gguf_bytes {
        return Err("GGUF shard changed after identity derivation".into());
    }
    let source = File::open(&path).map_err(|error| error.to_string())?;
    Ok(OpenShard {
        path,
        index,
        source,
    })
}

pub(super) fn require_shard_unchanged(
    open: &OpenShard,
    shard: &derived_mixed::ShardIdentity,
) -> Result<(), String> {
    let size = open
        .source
        .metadata()
        .map_err(|error| error.to_string())?
        .len();
    if size != shard.gguf_bytes || hash_file(&open.path)? != shard.gguf_sha256 {
        return Err(format!(
            "{}: GGUF shard changed during preparation",
            shard.name
        ));
    }
    Ok(())
}

/// Adds the streamed-preparation fields shared by the writer and the verifier.
pub(super) fn apply_stream_policy(
    value: &mut serde_json::Value,
    levels: u8,
    parts: &[Vec<kar_shard_plan::PartIdentity>],
    ple_part_elements: Option<u64>,
) {
    value["schema"] = serde_json::json!(if ple_part_elements.is_some() {
        "strata-next/sharded-stream-provenance-v5"
    } else {
        "strata-next/sharded-stream-provenance-v4"
    });
    value["derivation"] = serde_json::json!("strata-next/gguf-shards-to-f32-le-v4:ggml-3cf03257");
    value["levels"] = serde_json::json!(levels);
    value["sampling"] = serde_json::json!("digest-seeded-65536-normalized-v1");
    value["partitioned_tensors"] = partitioned_provenance(parts);
    if let Some(limit) = ple_part_elements {
        value["ple_part_elements"] = serde_json::json!(limit);
    }
}

pub(super) fn read_recorded_provenance(archive_path: &Path) -> Result<serde_json::Value, String> {
    let provenance = provenance_path(archive_path)?;
    let file = File::open(provenance).map_err(|error| error.to_string())?;
    serde_json::from_reader(file).map_err(|error| error.to_string())
}

/// Writes the provenance next to the archive and removes the archive when that fails.
pub(super) fn write_sibling_provenance(
    destination: &Path,
    provenance: &serde_json::Value,
) -> Result<PathBuf, String> {
    let path = provenance_path(destination)?;
    if let Err(error) = write_provenance(&path, provenance) {
        let _ = fs::remove_file(destination);
        return Err(error);
    }
    Ok(path)
}

pub(super) fn require_architecture(architecture: &Option<String>) -> Result<&str, String> {
    let name = architecture
        .as_deref()
        .ok_or("GGUF shards have no architecture")?;
    Ok(name)
}
