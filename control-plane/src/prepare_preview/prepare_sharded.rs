//! Moved out of the parent module by STRA-338: fn prepare_sharded, fn prepare_sharded_streamed, fn prepare_sharded_streamed_ple, fn prepare_sharded_streamed_with_limit.

#[allow(unused_imports)]
use super::*;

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

pub(super) fn prepare_sharded_streamed_with_limit(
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
