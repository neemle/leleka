//! The `ModelBinding` over a verified Qwen4Exp artifact: its constructors (plain, with KAR PLE, KAR expert source or
//! MTP pack), layer and expert counts, the embedding and PLE row reads, and expert-count validation.

use super::{
    BindingError, BindingIdentity, BoundLayer, GlobalRole, InputBindingError, InputConstants, InputResult,
    ModelBinding, MtpWeights, Qwen4ExpArtifact, RefCell, ServedArtifact, ServingContext, TensorRole, VOCABULARY,
    bind_layers, decode, mtp, validate_ple_descriptor,
};
use leleka_model_format::verify_stamp::VerifyPolicy;

/// The kind of the token embedding and the bytes of one of its rows; the embedding must be the 2560 x 248320 tensor of
/// shard 0.
fn embedding_row_layout(artifact: &Qwen4ExpArtifact, dims: leleka_cuda_driver::Dims) -> InputResult<(u32, usize)> {
    let embedding =
        artifact.tensor(TensorRole::Global(GlobalRole::TokenEmbedding)).map_err(|_| InputBindingError::Geometry)?;
    if embedding.shard() != 0 || embedding.dimensions() != [dims.n as u64, dims.vocabulary as u64] {
        return Err(InputBindingError::Geometry);
    }
    Ok((embedding.kind(), decode::row_bytes(embedding.kind(), dims.n)?))
}

impl ModelBinding {
    pub(crate) fn bind() -> Result<Self, BindingError> {
        Err(BindingError::Unsupported)
    }
    pub(crate) fn from_artifact(served: impl Into<ServedArtifact>) -> InputResult<Self> {
        let ServedArtifact { artifact, serving, settings } = served.into();
        let geometry = serving.kernel_set.geometry;
        let dims = geometry.dims();
        let ple_rows = validate_ple_descriptor(&artifact, dims.ple_width)?;
        let constants = InputConstants::from_artifact(&artifact, &serving, ple_rows)?;
        let (embedding_kind, embedding_bytes) = embedding_row_layout(&artifact, dims)?;
        let layers = bind_layers(&artifact, geometry.trunk_layers, geometry.file_blocks())?;
        let (expert_count, expert_used_count) = bind_expert_counts(&artifact)?;
        let identity = BindingIdentity::new(constants.bound_cells(), dims);
        Ok(Self {
            artifact: RefCell::new(artifact),
            constants,
            embedding_kind,
            embedding_bytes,
            identity,
            serving,
            settings,
            layers,
            expert_count,
            expert_used_count,
            kar_ple: None,
            kar_experts: None,
            mtp: None,
            ple_reader: std::cell::OnceCell::new(),
        })
    }
    /// Select the experimental provider before publishing the binding. There
    /// is deliberately no setter or fallback after a loaded identity exists.
    pub(crate) fn from_artifact_with_kar_ple(
        artifact: impl Into<ServedArtifact>,
        kar: leleka_model_format::kar::VerifiedKarPleArtifact,
    ) -> InputResult<Self> {
        let mut binding = Self::from_artifact(artifact)?;
        binding.kar_ple =
            Some(super::super::kar_ple_source::KarPleBinding::new(&binding.identity, kar, binding.settings_shared())?);
        Ok(binding)
    }
    /// Select the KAR routed-expert weight source before publishing the
    /// binding (consuming builder; there is no setter on a loaded identity).
    /// The map is already validated against 48 layers x 512 experts; this
    /// additionally pins it to the artifact's own topology.
    pub(crate) fn with_kar_expert_source(
        mut self,
        source: super::super::kar_expert_source::KarExpertSource,
    ) -> InputResult<Self> {
        if self.kar_experts.is_some()
            || source.layer_count() != self.layer_count()
            || source.expert_count() != self.expert_count()
        {
            return Err(InputBindingError::Geometry);
        }
        self.kar_experts = Some(source);
        Ok(self)
    }
    pub(crate) fn kar_expert_source(&self) -> Option<&super::super::kar_expert_source::KarExpertSource> {
        self.kar_experts.as_ref()
    }
    pub(crate) fn kar_ple_binding(&self) -> Option<&super::super::kar_ple_source::KarPleBinding> {
        self.kar_ple.as_ref()
    }
    /// Operator paths are consumed inside model binding, never from a request.
    /// The private loader retains an exclusively owned unnamed read-only inode.
    pub(crate) fn from_artifact_with_pinned_kar_ple(
        artifact: impl Into<ServedArtifact>,
        (source, owner_root): (&std::path::Path, &std::path::Path),
        verify: &VerifyPolicy,
    ) -> InputResult<Self> {
        let kar = super::super::kar_ple_source::load_pinned_archive(source, owner_root, verify)?;
        Self::from_artifact_with_kar_ple(artifact, kar)
    }
    pub(crate) fn expert_count(&self) -> u32 {
        self.expert_count
    }

    pub(crate) fn from_artifact_with_inherited_kar_ple(
        artifact: impl Into<ServedArtifact>,
        source: &super::super::kar_ple_source::InheritedKarArchive,
        verify: &VerifyPolicy,
    ) -> InputResult<Self> {
        let kar = super::super::kar_ple_source::load_pinned_inherited_archive(source, verify)?;
        Self::from_artifact_with_kar_ple(artifact, kar)
    }

    /// Construct a fresh unpublished binding; no existing session can retain it.
    /// A retained pack is metadata/weight admission only, never draft readiness.
    pub(crate) fn from_artifact_with_pinned_mtp(
        artifact: impl Into<ServedArtifact>,
        source: &std::path::Path,
        owner_root: &std::path::Path,
    ) -> InputResult<Self> {
        let mut binding = Self::from_artifact(artifact)?;
        let weights = MtpWeights::load_pinned(&binding, source, owner_root)?;
        weights.validate_binding(&binding)?;
        binding.mtp = Some(weights);
        Ok(binding)
    }

    pub(crate) fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub(crate) fn mtp_weights(&self) -> InputResult<&MtpWeights> {
        let weights = self.mtp.as_ref().ok_or(InputBindingError::Metadata)?;
        weights.validate_binding(self)?;
        Ok(weights)
    }

    /// Both providers are admitted before this fresh binding is published.
    pub(crate) fn from_artifact_with_pinned_kar_mtp(
        artifact: impl Into<ServedArtifact>,
        kar: (&std::path::Path, &std::path::Path),
        (mtp_source, mtp_root): (&std::path::Path, &std::path::Path),
        verify: &VerifyPolicy,
    ) -> InputResult<Self> {
        let mut binding = Self::from_artifact_with_pinned_kar_ple(artifact, kar, verify)?;
        let weights = MtpWeights::load_pinned(&binding, mtp_source, mtp_root)?;
        weights.validate_binding(&binding)?;
        binding.mtp = Some(weights);
        Ok(binding)
    }

    pub(crate) fn mtp_pack_identity(&self) -> InputResult<[&'static str; 3]> {
        self.mtp_weights()?;
        Ok(mtp::pack_identity())
    }

    /// Both providers are fully admitted before publishing this fresh binding.
    pub(crate) fn from_artifact_with_inherited_kar_mtp(
        artifact: impl Into<ServedArtifact>,
        source: &super::super::kar_ple_source::InheritedKarArchive,
        mtp_source: &std::path::Path,
        mtp_root: &std::path::Path,
        verify: &VerifyPolicy,
    ) -> InputResult<Self> {
        let mut binding = Self::from_artifact_with_inherited_kar_ple(artifact, source, verify)?;
        crate::load_clock::lap("kar_inspect_verify_and_bind");
        let weights = MtpWeights::load_pinned(&binding, mtp_source, mtp_root)?;
        weights.validate_binding(&binding)?;
        binding.mtp = Some(weights);
        crate::load_clock::lap("mtp_pack_verify_and_bind");
        Ok(binding)
    }
    /// As `from_artifact_with_inherited_kar_mtp`, for an archive that was verified earlier (on another thread,
    /// at the same time as the shards): the archive is still fully verified, only not here.
    pub(crate) fn from_artifact_with_verified_kar_mtp(
        artifact: impl Into<ServedArtifact>,
        kar: leleka_model_format::kar::VerifiedKarPleArtifact,
        mtp_source: &std::path::Path,
        mtp_root: &std::path::Path,
    ) -> InputResult<Self> {
        let mut binding = Self::from_artifact_with_kar_ple(artifact, kar)?;
        crate::load_clock::lap("kar_bind");
        let weights = MtpWeights::load_pinned(&binding, mtp_source, mtp_root)?;
        weights.validate_binding(&binding)?;
        binding.mtp = Some(weights);
        crate::load_clock::lap("mtp_pack_verify_and_bind");
        Ok(binding)
    }
    pub(crate) fn expert_used_count(&self) -> u32 {
        self.expert_used_count
    }
    pub(crate) fn ordered_layers(&self) -> &[BoundLayer] {
        &self.layers
    }
    pub(crate) fn layer_count(&self) -> u32 {
        self.layers.len() as u32
    }
    pub(crate) fn identity(&self) -> BindingIdentity {
        self.identity.clone()
    }
    /// The widths of the kernel set this model was bound under.
    pub(crate) fn dims(&self) -> leleka_cuda_driver::Dims {
        self.serving.kernel_set.geometry.dims()
    }
    /// The serving context (cells, RoPE) this model was bound under.
    pub(crate) fn serving(&self) -> &ServingContext {
        &self.serving
    }
    /// The operator settings of the engine this model was bound under.
    pub(crate) fn settings(&self) -> &crate::settings::Settings {
        &self.settings
    }
    /// The same settings, shared with an owner that outlives a borrow of the binding.
    pub(crate) fn settings_shared(&self) -> std::sync::Arc<crate::settings::Settings> {
        std::sync::Arc::clone(&self.settings)
    }
    /// The `Position` dimension of the serving context this model was bound under.
    pub(crate) fn position_dimension(&self) -> crate::qwen_forward::contract::Dimension {
        self.identity.position_dimension()
    }
    pub(crate) fn input_constants(&self) -> &InputConstants {
        &self.constants
    }
    pub(crate) fn embedding_row(&self, token: u32) -> InputResult<Box<[f32]>> {
        if token >= VOCABULARY {
            return Err(InputBindingError::Range);
        }
        let bytes = self.read_row(GlobalRole::TokenEmbedding, u64::from(token), self.embedding_bytes)?;
        decode::row(self.embedding_kind, &bytes, self.dims().n)
    }
    pub(crate) fn native_embedding_layout(&self) -> InputResult<(u32, usize, usize, usize)> {
        let artifact = self.artifact.try_borrow().map_err(|_| InputBindingError::Busy)?;
        let tensor =
            artifact.tensor(TensorRole::Global(GlobalRole::TokenEmbedding)).map_err(|_| InputBindingError::Geometry)?;
        let total = self.embedding_bytes.checked_mul(VOCABULARY as usize).ok_or(InputBindingError::Geometry)?;
        if tensor.shard() != 0
            || tensor.kind() != self.embedding_kind
            || tensor.dimensions() != [self.dims().n as u64, u64::from(VOCABULARY)]
            || tensor.byte_length() != total as u64
        {
            return Err(InputBindingError::Geometry);
        }
        Ok((self.embedding_kind, self.embedding_bytes, VOCABULARY as usize, total))
    }
    pub(crate) fn stream_native_embedding(&self, consume: impl FnMut(&[u8]) -> std::io::Result<()>) -> InputResult<()> {
        self.native_embedding_layout()?;
        self.artifact
            .try_borrow_mut()
            .map_err(|_| InputBindingError::Busy)?
            .stream_token_embedding(consume)
            .map_err(|_| InputBindingError::Read)
    }
    pub(crate) fn ple_row(&self, row: u64) -> InputResult<Box<[f32]>> {
        if row >= self.constants.ple_rows() {
            return Err(InputBindingError::Range);
        }
        let width = self.dims().ple_width;
        let bytes = self.read_row(GlobalRole::PerLayerTokenEmbedding, row, super::ple_reader::row_bytes(width))?;
        decode::row(20, &bytes, width)
    }
    pub(super) fn read_row(&self, role: GlobalRole, row: u64, byte_count: usize) -> InputResult<Vec<u8>> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(byte_count).map_err(|_| InputBindingError::Allocation)?;
        self.artifact
            .try_borrow_mut()
            .map_err(|_| InputBindingError::Busy)?
            .stream_row(TensorRole::Global(role), row, |chunk| {
                if bytes.len().checked_add(chunk.len()).is_none_or(|end| end > byte_count) {
                    return Err(std::io::Error::from(std::io::ErrorKind::InvalidData));
                }
                bytes.extend_from_slice(chunk);
                Ok(())
            })
            .map_err(|_| InputBindingError::Read)?;
        if bytes.len() != byte_count {
            return Err(InputBindingError::Read);
        }
        Ok(bytes)
    }
}
pub(super) fn bind_expert_counts(artifact: &Qwen4ExpArtifact) -> InputResult<(u32, u32)> {
    let count = artifact.topology().expert_count();
    let used = artifact.topology().expert_used_count();
    if count == 0 || used == 0 || used > count {
        return Err(InputBindingError::Metadata);
    }
    Ok((count, used))
}
