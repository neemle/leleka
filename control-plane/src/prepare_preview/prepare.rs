//! Methods of `PreviewPlan`: `load`, `require_supported`, `encode_tensors`, `count_tensor` and 7 more.
//! Functions: `prepare`, `require_source_limits`, `derive_identity`, `preview_source_name` and 3 more.

use super::{
    DerivedIdentity, Digest, File, MAX_SOURCE_BYTES, MAX_TENSOR_ELEMENTS, MAX_TENSORS, Path, PathBuf, PreparedTensor,
    PreviewKind, PreviewSummary, Sha256, SourceTensorRef, StagingDir, checked_offset, decode_source_tensor,
    derived_iq3, derived_mixed, encode_preview_tensor, f32_digest, f32_from_le, gguf, hash_file, kar_writer,
    nested_tensors, provenance_value, read_raw_tensor, require_levels, staging_dir, tensor_elements,
    write_sibling_provenance,
};

pub(super) fn prepare(
    source_path: &Path,
    destination: &Path,
    levels: u8,
    kind: PreviewKind,
) -> Result<PreviewSummary, String> {
    let plan = PreviewPlan::load(source_path, levels, kind)?;
    let staged = plan.encode_tensors(source_path, destination)?;
    plan.write_archive(destination, &staged)
}

/// What the source file says about the preview before any tensor is read.
struct PreviewPlan {
    index: gguf::TensorIndex,
    architecture: String,
    source_name: String,
    derived_identity: Option<DerivedIdentity>,
    original_digest: [u8; 32],
    levels: u8,
    kind: PreviewKind,
}

/// The encoded sections; the staging directory lives until the archive is written.
struct StagedTensors {
    staging: StagingDir,
    prepared: Vec<PreparedTensor>,
    total_elements: u64,
    maximum_relative_l2: f64,
}

/// A tensor's raw source bytes, its element count and the absolute offset they were read from.
struct RawTensor {
    bytes: Vec<u8>,
    elements: u64,
    absolute: u64,
}

fn require_source_limits(index: &gguf::TensorIndex) -> Result<(), String> {
    if index.summary.file_size > MAX_SOURCE_BYTES
        || index.tensors.is_empty()
        || index.tensors.len() > MAX_TENSORS
    {
        return Err("F32 preview exceeds its source or tensor-count limit".into());
    }
    Ok(())
}

fn derive_identity(
    kind: PreviewKind,
    source_path: &Path,
) -> Result<Option<DerivedIdentity>, String> {
    Ok(match kind {
        PreviewKind::F32 => None,
        PreviewKind::Iq3 => Some(DerivedIdentity::Iq3(derived_iq3::fingerprint(source_path)?)),
        PreviewKind::Mixed => Some(DerivedIdentity::Mixed(derived_mixed::fingerprint(
            source_path,
        )?)),
    })
}

fn preview_source_name(kind: PreviewKind, filename: &str) -> String {
    match kind {
        PreviewKind::F32 => filename.to_string(),
        PreviewKind::Iq3 => format!("{filename}#derived-f32-le-v1"),
        PreviewKind::Mixed => format!("{filename}#mixed-derived-f32-le-v1"),
    }
}

fn supports_tensor_kind(kind: PreviewKind, tensor_kind: u32) -> bool {
    match kind {
        PreviewKind::F32 => tensor_kind == 0,
        PreviewKind::Iq3 => tensor_kind == 21,
        PreviewKind::Mixed => matches!(tensor_kind, 0 | 1 | 21 | 30),
    }
}

fn supported_kinds_label(kind: PreviewKind) -> &'static str {
    match kind {
        PreviewKind::F32 => "F32",
        PreviewKind::Iq3 => "IQ3_S",
        PreviewKind::Mixed => "F32/F16/BF16/IQ3_S",
    }
}

fn builder_label(kind: PreviewKind) -> &'static str {
    match kind {
        PreviewKind::F32 => "f32",
        PreviewKind::Iq3 => "iq3-derived-f32",
        PreviewKind::Mixed => "mixed-derived-f32",
    }
}

impl PreviewPlan {
    fn load(source_path: &Path, levels: u8, kind: PreviewKind) -> Result<Self, String> {
        require_levels(levels, "F32 preview requires 1..=8 KAR levels")?;
        let index = gguf::tensor_index(source_path).map_err(|error| error.to_string())?;
        require_source_limits(&index)?;
        let architecture = index
            .summary
            .architecture
            .as_deref()
            .ok_or("GGUF source has no architecture")?
            .to_owned();
        let filename = source_path
            .file_name()
            .ok_or("GGUF source has no file name")?
            .to_string_lossy();
        let derived_identity = derive_identity(kind, source_path)?;
        let source_name = preview_source_name(kind, &filename);
        let original_digest = match &derived_identity {
            Some(identity) => identity.gguf_digest(),
            None => hash_file(source_path)?,
        };
        Ok(Self {
            index,
            architecture,
            source_name,
            derived_identity,
            original_digest,
            levels,
            kind,
        })
    }

    fn require_supported(&self, tensor: &gguf::TensorInfo) -> Result<(), String> {
        if !supports_tensor_kind(self.kind, tensor.kind) || tensor.dimensions.len() > 4 {
            return Err(format!(
                "{}: preview supports only {} tensors with up to four dimensions",
                tensor.name,
                supported_kinds_label(self.kind)
            ));
        }
        Ok(())
    }

    fn encode_tensors(
        &self,
        source_path: &Path,
        destination: &Path,
    ) -> Result<StagedTensors, String> {
        let staging = staging_dir(destination, "parts")?;
        let mut source_file = File::open(source_path).map_err(|error| error.to_string())?;
        let mut staged = StagedTensors {
            staging,
            prepared: Vec::with_capacity(self.index.tensors.len()),
            total_elements: 0,
            maximum_relative_l2: 0.0,
        };
        for (number, tensor) in self.index.tensors.iter().enumerate() {
            self.encode_tensor(&mut source_file, number, tensor, &mut staged)?;
        }
        self.require_source_unchanged(&source_file, source_path)?;
        Ok(staged)
    }

    /// Checks one tensor against the preview limits and counts its elements.
    fn count_tensor(
        &self,
        tensor: &gguf::TensorInfo,
        staged: &mut StagedTensors,
    ) -> Result<u64, String> {
        self.require_supported(tensor)?;
        let elements = tensor_elements(&tensor.dimensions)?;
        staged.total_elements = staged
            .total_elements
            .checked_add(elements)
            .ok_or("GGUF model element count overflow")?;
        if elements > MAX_TENSOR_ELEMENTS {
            return Err("F32 preview exceeds its per-tensor element limit".into());
        }
        Ok(elements)
    }

    fn encode_tensor(
        &self,
        source_file: &mut File,
        number: usize,
        tensor: &gguf::TensorInfo,
        staged: &mut StagedTensors,
    ) -> Result<(), String> {
        let elements = self.count_tensor(tensor, staged)?;
        let data_start = self.index.summary.data_start;
        let absolute = checked_offset(data_start, tensor.offset, "GGUF tensor offset overflow")?;
        let raw = read_raw_tensor(source_file, absolute, tensor.bytes)?;
        let raw = RawTensor {
            bytes: raw,
            elements,
            absolute,
        };
        let (weights, tensor_digest, source_offset) = self.source_weights(number, tensor, raw)?;
        let section_path = staged.staging.0.join(format!("{number:06}.section"));
        let source_tensor = SourceTensorRef {
            name: &tensor.name,
            dimensions: &tensor.dimensions,
            digest: tensor_digest,
            offset: source_offset,
        };
        let (coded, relative_l2) =
            encode_preview_tensor(source_tensor, &weights, &section_path, self.levels)?;
        staged.maximum_relative_l2 = staged.maximum_relative_l2.max(relative_l2);
        staged.prepared.push(coded);
        Ok(())
    }

    /// Decodes one tensor and returns its weights, F32 digest and source offset.
    fn source_weights(
        &self,
        number: usize,
        tensor: &gguf::TensorInfo,
        raw: RawTensor,
    ) -> Result<(Vec<f32>, [u8; 32], u64), String> {
        let RawTensor {
            bytes: raw,
            elements,
            absolute,
        } = raw;
        let Some(identity) = &self.derived_identity else {
            let digest = Sha256::digest(&raw).into();
            return Ok((f32_from_le(&raw), digest, absolute));
        };
        let derived = identity.tensor(number);
        if derived.name != tensor.name
            || derived.source_kind != tensor.kind
            || Sha256::digest(&raw).as_slice() != derived.source_digest
        {
            return Err("GGUF tensor differs from derived source identity".into());
        }
        let weights = decode_source_tensor(tensor.kind, &raw, elements as usize)?;
        if f32_digest(&weights) != *derived.f32_digest || derived.bytes != elements * 4 {
            return Err("decoded F32 tensor differs from derived source identity".into());
        }
        Ok((weights, *derived.f32_digest, derived.offset))
    }

    fn require_source_unchanged(
        &self,
        source_file: &File,
        source_path: &Path,
    ) -> Result<(), String> {
        let size = source_file
            .metadata()
            .map_err(|error| error.to_string())?
            .len();
        if size != self.index.summary.file_size || hash_file(source_path)? != self.original_digest {
            return Err("GGUF source changed during F32 preparation".into());
        }
        Ok(())
    }

    /// The digest and byte count the archive records for its source.
    fn source_digest_and_bytes(&self) -> ([u8; 32], u64) {
        self.derived_identity
            .as_ref()
            .map(|identity| (identity.derived_digest(), identity.derived_bytes()))
            .unwrap_or((self.original_digest, self.index.summary.file_size))
    }

    fn builder(&self) -> String {
        format!(
            "strata-next/experimental-{}-topdown-v1:g32:l{}:sample-all",
            builder_label(self.kind),
            self.levels
        )
    }

    fn write_archive(
        &self,
        destination: &Path,
        staged: &StagedTensors,
    ) -> Result<PreviewSummary, String> {
        let tensors = nested_tensors(&staged.prepared, self.levels);
        let builder = self.builder();
        let (source_digest, source_bytes) = self.source_digest_and_bytes();
        let source = kar_writer::SourceIdentity {
            name: &self.source_name,
            architecture: &self.architecture,
            builder: &builder,
            digest: source_digest,
            total_elements: staged.total_elements,
            bytes: source_bytes,
        };
        let archive = kar_writer::write_archive(destination, &source, &tensors)?;
        let archive_digest = hash_file(destination)?;
        let provenance_path = self.write_provenance(destination, archive_digest)?;
        Ok(PreviewSummary {
            archive,
            archive_digest,
            maximum_relative_l2: staged.maximum_relative_l2,
            tensor_distortions: Vec::new(),
            provenance_path,
        })
    }

    fn write_provenance(
        &self,
        destination: &Path,
        archive_digest: [u8; 32],
    ) -> Result<Option<PathBuf>, String> {
        let Some(identity) = &self.derived_identity else {
            return Ok(None);
        };
        let manifest = provenance_value(identity, archive_digest);
        write_sibling_provenance(destination, &manifest).map(Some)
    }
}
