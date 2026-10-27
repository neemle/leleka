#![allow(dead_code)]

use leleka_model_format::qwen4exp::{GlobalRole, LayerRole, Qwen4ExpArtifact, TensorRole};
use std::{cell::RefCell, fmt, rc::Rc};

#[path = "qwen4exp_input_decode.rs"]
mod decode;

#[path = "qwen4exp_gr.rs"]
mod gr;
pub(crate) use gr::{GrRole, GrWeights};

#[path = "qwen4exp_output.rs"]
mod output;
pub(crate) use output::{OutputBindingError, OutputWeights};

#[path = "qwen4exp_gdn.rs"]
mod gdn;
pub(crate) use gdn::{GdnMatrixKind, GdnMatrixRole, GdnWeights};

#[path = "qwen4exp_ple.rs"]
mod ple;
pub(crate) use ple::{PleMatrixRole, PleWeights};

#[path = "qwen4exp_mtp.rs"]
mod mtp;
pub(crate) use mtp::{MtpKind, MtpRole, MtpWeights, pinned_dense_bytes, rt_dense_name, rt_dense_roles, rt_dense_shape};

#[path = "qwen4exp_ple_reader.rs"]
mod ple_reader;
pub(crate) use ple_reader::PlePending;

#[path = "qwen4exp_moe_route.rs"]
mod moe_route;
pub(crate) use moe_route::MoeRouteWeights;

#[path = "qwen4exp_moe_expert.rs"]
mod moe_expert;
#[path = "qwen4exp_qsa.rs"]
mod qsa;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) use moe_expert::MoeRoutedSourceScope;
pub(crate) use moe_expert::{
    MoeExpertBlock, MoeExpertSelection, MoeExpertWeights, MoeMatrixKind, MoeMatrixRole,
    MoeWeightDescriptor,
};
pub(crate) use qsa::{QsaMatrixKind, QsaMatrixRole, QsaWeights};

pub(crate) const EMBEDDING_VALUES: usize = 2560;
pub(crate) const PLE_ROW_VALUES: usize = 160;
pub(crate) const VOCABULARY: u32 = 248_320;
pub(crate) const PLE_ROWS: u64 = 320_001_536;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BindingError {
    Unsupported,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum InputBindingError {
    Geometry,
    UnsupportedKind,
    Range,
    Metadata,
    Read,
    Busy,
    Allocation,
    NonFinite,
}

impl fmt::Display for InputBindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Qwen input binding rejected: {self:?}")
    }
}
impl std::error::Error for InputBindingError {}
pub(crate) type InputResult<T> = Result<T, InputBindingError>;

#[derive(Clone)]
pub(crate) struct BindingIdentity(Rc<()>);
impl BindingIdentity {
    pub(crate) fn matches(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BoundLayerKind {
    Gdn,
    Qsa,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct BoundLayer {
    index: u32,
    kind: BoundLayerKind,
}
impl BoundLayer {
    pub(crate) fn index(&self) -> u32 {
        self.index
    }
    pub(crate) fn kind(&self) -> BoundLayerKind {
        self.kind
    }
}

pub(crate) struct InputConstants {
    offsets: [u64; 16],
    vocabularies: [u64; 16],
    multipliers: [u64; 3],
    eos: u32,
    context_length: u32,
}
impl InputConstants {
    fn from_artifact(artifact: &Qwen4ExpArtifact) -> InputResult<Self> {
        let t = artifact.topology();
        if t.embedding_length() != 2560 || t.hc_count() != 4 || t.ple_layers() != [1] {
            return Err(InputBindingError::Metadata);
        }
        let constants = Self {
            offsets: t
                .ple_head_offsets()
                .try_into()
                .map_err(|_| InputBindingError::Metadata)?,
            vocabularies: t
                .ple_head_vocab_sizes()
                .try_into()
                .map_err(|_| InputBindingError::Metadata)?,
            multipliers: t
                .ple_layer_multipliers()
                .try_into()
                .map_err(|_| InputBindingError::Metadata)?,
            eos: t.ple_eos_token_id(),
            context_length: t.context_length(),
        };
        constants.validate()?;
        Ok(constants)
    }
    fn validate(&self) -> InputResult<()> {
        if self.eos != 248_044 || self.context_length != 262_144 {
            return Err(InputBindingError::Metadata);
        }
        for (&offset, &vocabulary) in self.offsets.iter().zip(&self.vocabularies) {
            if vocabulary == 0
                || offset
                    .checked_add(vocabulary)
                    .is_none_or(|end| end > PLE_ROWS)
            {
                return Err(InputBindingError::Metadata);
            }
        }
        Ok(())
    }
    pub(crate) fn offsets(&self) -> &[u64; 16] {
        &self.offsets
    }
    pub(crate) fn vocabularies(&self) -> &[u64; 16] {
        &self.vocabularies
    }
    pub(crate) fn multipliers(&self) -> &[u64; 3] {
        &self.multipliers
    }
    pub(crate) fn eos(&self) -> u32 {
        self.eos
    }
    /// The serving context in cells (the bound of every `Position`): 262144 unless the process configured a
    /// larger one. NOT the artifact's metadata value; that is [`Self::trained_context`].
    pub(crate) fn context_length(&self) -> u32 {
        crate::qwen_forward::contract::serving_cells() as u32
    }
    /// The context the artifact was trained over (`context_length` metadata), validated to be 262144.
    #[allow(dead_code)]
    pub(crate) fn trained_context(&self) -> u32 {
        self.context_length
    }
}

pub(crate) struct ModelBinding {
    artifact: RefCell<Qwen4ExpArtifact>,
    constants: InputConstants,
    embedding_kind: u32,
    embedding_bytes: usize,
    identity: BindingIdentity,
    layers: Box<[BoundLayer]>,
    expert_count: u32,
    expert_used_count: u32,
    kar_ple: Option<super::qwen4exp_kar_ple::KarPleBinding>,
    kar_experts: Option<super::kar_expert_source::KarExpertSource>,
    mtp: Option<MtpWeights>,
    /// Lazily opened batched PLE reader; `None` inside means synchronous reads.
    ple_reader: std::cell::OnceCell<Option<leleka_model_format::ple_reader::PleReader>>,
}
impl ModelBinding {
    pub(crate) fn bind() -> Result<Self, BindingError> {
        Err(BindingError::Unsupported)
    }
    pub(crate) fn from_artifact(artifact: Qwen4ExpArtifact) -> InputResult<Self> {
        let constants = InputConstants::from_artifact(&artifact)?;
        let embedding = artifact
            .tensor(TensorRole::Global(GlobalRole::TokenEmbedding))
            .map_err(|_| InputBindingError::Geometry)?;
        if embedding.shard() != 0 || embedding.dimensions() != [2560, 248_320] {
            return Err(InputBindingError::Geometry);
        }
        let embedding_kind = embedding.kind();
        let embedding_bytes = decode::row_bytes(embedding_kind, EMBEDDING_VALUES)?;
        validate_ple_descriptor(&artifact)?;
        let layers = bind_layers(&artifact)?;
        let (expert_count, expert_used_count) = bind_expert_counts(&artifact)?;
        Ok(Self {
            artifact: RefCell::new(artifact),
            constants,
            embedding_kind,
            embedding_bytes,
            identity: BindingIdentity(Rc::new(())),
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
        artifact: Qwen4ExpArtifact,
        kar: leleka_model_format::kar::VerifiedKarPleArtifact,
    ) -> InputResult<Self> {
        let mut binding = Self::from_artifact(artifact)?;
        binding.kar_ple = Some(super::qwen4exp_kar_ple::KarPleBinding::new(
            &binding.identity,
            kar,
        )?);
        Ok(binding)
    }
    /// Select the KAR routed-expert weight source before publishing the
    /// binding (consuming builder; there is no setter on a loaded identity).
    /// The map is already validated against 48 layers x 512 experts; this
    /// additionally pins it to the artifact's own topology.
    pub(crate) fn with_kar_expert_source(
        mut self,
        source: super::kar_expert_source::KarExpertSource,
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
    pub(crate) fn kar_expert_source(&self) -> Option<&super::kar_expert_source::KarExpertSource> {
        self.kar_experts.as_ref()
    }
    pub(crate) fn kar_ple_binding(&self) -> Option<&super::qwen4exp_kar_ple::KarPleBinding> {
        self.kar_ple.as_ref()
    }
    /// Operator paths are consumed inside model binding, never from a request.
    /// The private loader retains an exclusively owned unnamed read-only inode.
    pub(crate) fn from_artifact_with_pinned_kar_ple(
        artifact: Qwen4ExpArtifact,
        source: &std::path::Path,
        owner_root: &std::path::Path,
    ) -> InputResult<Self> {
        let kar = super::qwen4exp_kar_ple::load_pinned_archive(source, owner_root)?;
        Self::from_artifact_with_kar_ple(artifact, kar)
    }
    pub(crate) fn expert_count(&self) -> u32 {
        self.expert_count
    }

    pub(crate) fn from_artifact_with_inherited_kar_ple(
        artifact: Qwen4ExpArtifact,
        source: &super::qwen4exp_kar_ple::InheritedKarArchive,
    ) -> InputResult<Self> {
        let kar = super::qwen4exp_kar_ple::load_pinned_inherited_archive(source)?;
        Self::from_artifact_with_kar_ple(artifact, kar)
    }

    /// Construct a fresh unpublished binding; no existing session can retain it.
    /// A retained pack is metadata/weight admission only, never draft readiness.
    pub(crate) fn from_artifact_with_pinned_mtp(
        artifact: Qwen4ExpArtifact,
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
        artifact: Qwen4ExpArtifact,
        kar_source: &std::path::Path,
        kar_root: &std::path::Path,
        mtp_source: &std::path::Path,
        mtp_root: &std::path::Path,
    ) -> InputResult<Self> {
        let mut binding = Self::from_artifact_with_pinned_kar_ple(artifact, kar_source, kar_root)?;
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
        artifact: Qwen4ExpArtifact,
        source: &super::qwen4exp_kar_ple::InheritedKarArchive,
        mtp_source: &std::path::Path,
        mtp_root: &std::path::Path,
    ) -> InputResult<Self> {
        let mut binding = Self::from_artifact_with_inherited_kar_ple(artifact, source)?;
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
        artifact: Qwen4ExpArtifact,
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
    pub(crate) fn input_constants(&self) -> &InputConstants {
        &self.constants
    }
    pub(crate) fn embedding_row(&self, token: u32) -> InputResult<Box<[f32]>> {
        if token >= VOCABULARY {
            return Err(InputBindingError::Range);
        }
        let bytes = self.read_row(
            GlobalRole::TokenEmbedding,
            u64::from(token),
            self.embedding_bytes,
        )?;
        decode::row(self.embedding_kind, &bytes, EMBEDDING_VALUES)
    }
    pub(crate) fn native_embedding_layout(&self)->InputResult<(u32,usize,usize,usize)>{
        let artifact=self.artifact.try_borrow().map_err(|_|InputBindingError::Busy)?;
        let tensor=artifact.tensor(TensorRole::Global(GlobalRole::TokenEmbedding)).map_err(|_|InputBindingError::Geometry)?;
        let total=self.embedding_bytes.checked_mul(VOCABULARY as usize).ok_or(InputBindingError::Geometry)?;
        if tensor.shard()!=0||tensor.kind()!=self.embedding_kind||tensor.dimensions()!=[2560,248320]
            ||tensor.byte_length()!=total as u64{return Err(InputBindingError::Geometry);}
        Ok((self.embedding_kind,self.embedding_bytes,VOCABULARY as usize,total))
    }
    pub(crate) fn stream_native_embedding(&self,consume:impl FnMut(&[u8])->std::io::Result<()>)->InputResult<()> {
        self.native_embedding_layout()?;
        self.artifact.try_borrow_mut().map_err(|_|InputBindingError::Busy)?
            .stream_token_embedding(consume).map_err(|_|InputBindingError::Read)
    }
    pub(crate) fn ple_row(&self, row: u64) -> InputResult<Box<[f32]>> {
        if row >= PLE_ROWS {
            return Err(InputBindingError::Range);
        }
        let bytes = self.read_row(GlobalRole::PerLayerTokenEmbedding, row, 90)?;
        decode::row(20, &bytes, PLE_ROW_VALUES)
    }
    fn read_row(&self, role: GlobalRole, row: u64, byte_count: usize) -> InputResult<Vec<u8>> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(byte_count)
            .map_err(|_| InputBindingError::Allocation)?;
        self.artifact
            .try_borrow_mut()
            .map_err(|_| InputBindingError::Busy)?
            .stream_row(TensorRole::Global(role), row, |chunk| {
                if bytes
                    .len()
                    .checked_add(chunk.len())
                    .is_none_or(|end| end > byte_count)
                {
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
fn bind_expert_counts(artifact: &Qwen4ExpArtifact) -> InputResult<(u32, u32)> {
    let count = artifact.topology().expert_count();
    let used = artifact.topology().expert_used_count();
    if count == 0 || used == 0 || used > count {
        return Err(InputBindingError::Metadata);
    }
    Ok((count, used))
}

fn validate_ple_descriptor(artifact: &Qwen4ExpArtifact) -> InputResult<()> {
    let ple = artifact
        .tensor(TensorRole::Global(GlobalRole::PerLayerTokenEmbedding))
        .map_err(|_| InputBindingError::Geometry)?;
    if ple.shard() != 1 || ple.kind() != 20 || ple.dimensions() != [160, PLE_ROWS] {
        return Err(InputBindingError::Geometry);
    }
    if ple.byte_length()
        != PLE_ROWS
            .checked_mul(90)
            .ok_or(InputBindingError::Geometry)?
    {
        return Err(InputBindingError::Geometry);
    }
    Ok(())
}

#[cfg(test)]
impl InputConstants {
    pub(crate) fn test_fixture() -> Self {
        Self {
            offsets: [
                0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114,
                300001275,
            ],
            vocabularies: [
                20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
            ],
            multipliers: [23703573157769, 20109073645365, 8052911324071],
            eos: 248044,
            context_length: 262144,
        }
    }
}

fn bind_layers(artifact: &Qwen4ExpArtifact) -> InputResult<Box<[BoundLayer]>> {
    let count = artifact.topology().block_count();
    let interval = artifact.topology().full_attention_interval();
    if count != 48 || interval != 4 {
        return Err(InputBindingError::Metadata);
    }
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(count as usize)
        .map_err(|_| InputBindingError::Allocation)?;
    for index in 0..count {
        layers.push(bind_layer(artifact, index, interval)?);
    }
    Ok(layers.into_boxed_slice())
}
fn bind_layer(artifact: &Qwen4ExpArtifact, index: u32, interval: u32) -> InputResult<BoundLayer> {
    let qsa = (index + 1).is_multiple_of(interval);
    let (required, forbidden) = if qsa {
        (LayerRole::AttnQ, LayerRole::AttnQkv)
    } else {
        (LayerRole::AttnQkv, LayerRole::AttnQ)
    };
    let role = |role| TensorRole::Layer {
        layer: index as u8,
        role,
    };
    artifact
        .tensor(role(required))
        .map_err(|_| InputBindingError::Geometry)?;
    if artifact.tensor(role(forbidden)).is_ok() {
        return Err(InputBindingError::Geometry);
    }
    Ok(BoundLayer {
        index,
        kind: if qsa {
            BoundLayerKind::Qsa
        } else {
            BoundLayerKind::Gdn
        },
    })
}

#[cfg(test)]
impl BindingIdentity {
    pub(crate) fn test_identity() -> Self {
        Self(Rc::new(()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constants_reject_invalid_ranges_and_wrapped_extents() {
        let mut constants = InputConstants::test_fixture();
        assert_eq!(constants.validate(), Ok(()));
        constants.offsets[15] = u64::MAX;
        assert_eq!(constants.validate(), Err(InputBindingError::Metadata));
        constants = InputConstants::test_fixture();
        constants.vocabularies[0] = 0;
        assert_eq!(constants.validate(), Err(InputBindingError::Metadata));
        constants = InputConstants::test_fixture();
        constants.eos = 248046;
        assert_eq!(constants.validate(), Err(InputBindingError::Metadata));
    }
    #[test]
    fn exact_model_identity_is_retained_and_not_reconstructible_from_value() {
        let first = BindingIdentity(Rc::new(()));
        let second = BindingIdentity(Rc::new(()));
        assert!(first.matches(&first.clone()));
        assert!(!first.matches(&second));
    }
}

#[path = "qwen4exp_resident_expert_source.rs"]
mod resident_expert_source;

#[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
#[path="qwen4exp_original_file_source.rs"]
mod original_file_expert_source;

#[cfg(all(any(target_os="linux",target_os="windows"),target_pointer_width="64"))]
#[path="qwen4exp_native_head.rs"]
mod native_output;
#[cfg(all(any(target_os="linux",target_os="windows"),target_pointer_width="64"))]
pub(crate) use native_output::NativeOutputRole;
