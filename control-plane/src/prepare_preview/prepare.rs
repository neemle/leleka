//! Moved out of the parent module by STRA-338: fn prepare.

#[allow(unused_imports)]
use super::*;

pub(super) fn prepare(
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
