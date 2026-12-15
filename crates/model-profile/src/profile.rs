//! One external model profile: its strict schema and the bounds every value must satisfy.

use crate::decode::DecodeSwitches;
use crate::geometry::Geometry;
use crate::kernel_set::{GpuGeneration, KernelSet, KernelSetRefusal};
use crate::placement::Placement;
use crate::while_working::WhileWorking;
use serde::Deserialize;
use std::fmt;

const SCHEMA: u32 = 1;
const MAX_FILE_BYTES: u64 = 1 << 40;
const MAX_VRAM_MIB: u32 = 1 << 20;
const MAX_RAM_GIB: u32 = 4096;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shard {
    pub bytes: u64,
    /// 64 lowercase hex digits.
    pub sha256: String,
    pub tensors: u32,
}

/// The n-gram hash constants the model file was trained with.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NgramHash {
    pub head_vocab_sizes: Vec<u64>,
    pub layer_multipliers: Vec<u64>,
    /// Rows of the n-gram table in the file, padding included.
    pub table_rows: u64,
}

impl NgramHash {
    /// Where each head's rows start: the running sum of the sizes before it.
    pub fn head_offsets(&self) -> Vec<u64> {
        let next = |at: &mut u64, size: &u64| Some(std::mem::replace(at, *at + size));
        self.head_vocab_sizes.iter().scan(0u64, next).collect()
    }
    /// Rows the hash can address.
    pub fn hashed_rows(&self) -> u64 {
        self.head_vocab_sizes.iter().sum()
    }
}

/// A form in which the n-gram table of this model may be read. The row width and the row count do not depend on the
/// form: they are the shape's and the hash's.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields, tag = "form", rename_all = "lowercase")]
pub enum NgramTableForm {
    /// The tensor of the model's own GGUF file.
    Gguf,
    /// A KAR archive of one level, identified by its length and digest.
    Kar { level: u32, bytes: u64, sha256: String },
}

/// The form of the routed experts; compressed forms are further variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields, tag = "form", rename_all = "lowercase")]
pub enum ExpertForm {
    Gguf,
}

/// How the files pack the per-layer tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TensorLayout {
    /// Every projection is its own tensor.
    Split,
    /// Q/K/V with the gate, beta with alpha, and each hyper-connection down with its inject share one tensor.
    Merged,
}

/// The pinned facts of the files of one tested model.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelFiles {
    pub shards: Vec<Shard>,
    pub ngram: NgramHash,
    pub ngram_table: Vec<NgramTableForm>,
    pub experts: ExpertForm,
    pub tensor_layout: TensorLayout,
}

/// The measured host a profile is for. A card name never takes part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostSelector {
    pub gpu_generation: GpuGeneration,
    pub vram_mib_min: u32,
    pub vram_mib_max: u32,
    pub ram_gib_min: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelProfile {
    pub schema: u32,
    pub id: String,
    pub kernel_set: String,
    pub geometry: Geometry,
    /// Absent until the model's files are measured: such a profile loads nothing.
    #[serde(default)]
    pub model: Option<ModelFiles>,
    pub host: HostSelector,
    /// Where the routed experts live and how fast the resident set is read at load. Absent: the kernel set's values.
    #[serde(default)]
    pub placement: Option<Placement>,
    /// How a decode window is recorded. Absent: the kernel set's values.
    #[serde(default)]
    pub decode: Option<DecodeSwitches>,
    /// What the host is asked to keep up while model work runs; absent: nothing beyond staying out of sleep.
    #[serde(default)]
    pub while_working: WhileWorking,
    /// Built-in id of the host profile that places and tunes the engine on such a host.
    #[serde(default)]
    pub host_profile: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ProfileError {
    Syntax(String),
    Value(&'static str),
    UnknownKernelSet(String),
    KernelSet(KernelSetRefusal),
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax(why) => write!(f, "profile: {why}"),
            Self::Value(key) => write!(f, "profile: {key} is out of bounds"),
            Self::UnknownKernelSet(id) => write!(f, "profile: no built-in kernel set `{id}`"),
            Self::KernelSet(refusal) => write!(f, "profile: {refusal}"),
        }
    }
}

impl std::error::Error for ProfileError {}

impl ModelProfile {
    pub fn parse(text: &str) -> Result<Self, ProfileError> {
        let tree = crate::yaml::parse(text).map_err(ProfileError::Syntax)?;
        let profile: Self = serde_json::from_value(tree).map_err(|e| ProfileError::Syntax(e.to_string()))?;
        profile.validate()?;
        Ok(profile)
    }

    /// The compiled kernel set this profile names, after its shape was checked against it.
    pub fn compiled_kernel_set(&self) -> Result<&'static KernelSet, ProfileError> {
        let set = KernelSet::by_id(&self.kernel_set)
            .ok_or_else(|| ProfileError::UnknownKernelSet(self.kernel_set.clone()))?;
        match self.geometry.mismatch(&set.geometry) {
            Some(mismatch) => Err(ProfileError::KernelSet(KernelSetRefusal::Shape { nearest: set.id, mismatch })),
            None => Ok(set),
        }
    }

    /// The placement this profile asks for: its own section, else the kernel set's compiled values.
    pub fn placement(&self) -> Result<Placement, ProfileError> {
        Ok(self.placement.unwrap_or(self.compiled_kernel_set()?.placement))
    }

    /// The decode switches this profile asks for: its own section, else the kernel set's compiled values.
    pub fn decode(&self) -> Result<DecodeSwitches, ProfileError> {
        Ok(self.decode.unwrap_or(self.compiled_kernel_set()?.decode))
    }

    fn validate(&self) -> Result<(), ProfileError> {
        let model = self.model.as_ref();
        let checks = [
            ("schema", self.schema == SCHEMA),
            ("id", is_id(&self.id)),
            ("host.vram_mib_min", self.host.vram_mib_min <= self.host.vram_mib_max),
            ("host.vram_mib_max", (1..=MAX_VRAM_MIB).contains(&self.host.vram_mib_max)),
            ("host.ram_gib_min", self.host.ram_gib_min <= MAX_RAM_GIB),
            ("host_profile", self.host_profile.as_deref().is_none_or(is_id)),
            ("placement", self.placement.is_none_or(|placement| placement.in_bounds())),
            ("model.shards", model.is_none_or(|model| shards_in_bounds(&model.shards))),
            ("model.ngram", model.is_none_or(|model| ngram_in_bounds(&model.ngram))),
            ("model.ngram_table", model.is_none_or(|model| forms_in_bounds(&model.ngram_table))),
        ];
        if let Some((key, _)) = checks.into_iter().find(|check| !check.1) {
            return Err(ProfileError::Value(key));
        }
        self.compiled_kernel_set().map(|_| ())
    }
}

fn is_id(text: &str) -> bool {
    let plain = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-';
    (1..=64).contains(&text.len()) && text.bytes().all(plain)
}

fn is_sha256(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn shards_in_bounds(shards: &[Shard]) -> bool {
    (1..=8).contains(&shards.len())
        && shards.iter().all(|shard| {
            (1..=MAX_FILE_BYTES).contains(&shard.bytes)
                && (1..=65_536).contains(&shard.tensors)
                && is_sha256(&shard.sha256)
        })
}

fn ngram_in_bounds(ngram: &NgramHash) -> bool {
    (1..=64).contains(&ngram.head_vocab_sizes.len())
        && ngram.head_vocab_sizes.iter().all(|size| (1..=i32::MAX as u64).contains(size))
        && (1..=8).contains(&ngram.layer_multipliers.len())
        && ngram.layer_multipliers.iter().all(|value| (1..=i64::MAX as u64).contains(value))
        && (ngram.hashed_rows()..=MAX_FILE_BYTES).contains(&ngram.table_rows)
}

fn forms_in_bounds(forms: &[NgramTableForm]) -> bool {
    let bounded = |form: &NgramTableForm| match form {
        NgramTableForm::Gguf => true,
        NgramTableForm::Kar { level, bytes, sha256 } => {
            (1..=8).contains(level) && (1..=MAX_FILE_BYTES).contains(bytes) && is_sha256(sha256)
        }
    };
    (1..=4).contains(&forms.len()) && forms.iter().all(bounded)
}
