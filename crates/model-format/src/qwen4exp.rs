//! Closed Qwen4Exp artifact admission over two already-verified GGUF owners.
//!
//! This module validates metadata and tensor layout only. It does not decode
//! quantized values, allocate device memory, or execute model operations.

use crate::gguf::{
    self, MetadataSnapshot, MetadataValue, TensorIndex, TokenizerMetadata, VerifiedGgufFile,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt, io,
};

const PINNED_IDENTITIES: [(u64, [u8; 32]); 2] = [
    (
        54_817_524_224,
        [
            0x4c, 0x1e, 0xb2, 0xce, 0xb4, 0x91, 0x5e, 0x11, 0x92, 0xf4, 0xf3, 0x86, 0x02, 0x18,
            0x97, 0xbd, 0xe5, 0x6a, 0x97, 0xf4, 0x0a, 0x0b, 0xb7, 0x8b, 0xb8, 0x64, 0x65, 0xe0,
            0xf7, 0xd2, 0xac, 0xa3,
        ],
    ),
    (
        28_800_138_432,
        [
            0x31, 0x6b, 0x46, 0xf3, 0xa2, 0xdb, 0xd6, 0x8c, 0x90, 0x0f, 0x43, 0x13, 0x6a, 0xb9,
            0x44, 0x9f, 0x9d, 0xcc, 0x37, 0x25, 0xdf, 0xd8, 0xc7, 0x94, 0x84, 0x7c, 0x20, 0x4b,
            0xc1, 0x61, 0xe1, 0x13,
        ],
    ),
];

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum GlobalRole {
    TokenEmbedding,
    Output,
    OutputHcDown,
    OutputHcNorm,
    OutputHcUp,
    PerLayerTokenEmbedding,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum LayerRole {
    HcAttnDown,
    HcAttnUp,
    HcAttnInject,
    HcAttnNorm,
    HcFfnDown,
    HcFfnUp,
    HcFfnInject,
    HcFfnNorm,
    FfnGateInp,
    FfnGateInpShared,
    FfnGateShared,
    FfnUpShared,
    FfnDownShared,
    FfnGateExperts,
    FfnUpExperts,
    FfnDownExperts,
    AttnQkv,
    AttnGate,
    SsmOut,
    SsmConv1d,
    SsmAlpha,
    SsmBeta,
    SsmA,
    SsmDtBias,
    SsmNorm,
    AttnQ,
    AttnK,
    AttnV,
    AttnOutput,
    AttnQNorm,
    AttnKNorm,
    IndexerQProj,
    IndexerKProj,
    IndexerQNorm,
    IndexerKNorm,
    PleConv1d,
    PleKey,
    PleNormConv,
    PleNormKey,
    PleNormQuery,
    PleValue,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TensorRole {
    Global(GlobalRole),
    Layer { layer: u8, role: LayerRole },
}

/// Stable, path-free admission failures. The display text intentionally names
/// only a category and a fixed metadata/role identifier.
#[derive(Debug)]
pub enum BindingError {
    Identity(u8),
    Split(&'static str),
    Metadata(&'static str),
    Tokenizer(&'static str),
    Role(&'static str),
    Geometry(&'static str),
    Range(&'static str),
    Io(Box<dyn Error>),
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Identity(shard) => write!(f, "artifact identity rejected for shard {shard}"),
            Self::Split(field) => write!(f, "split metadata rejected: {field}"),
            Self::Metadata(field) => write!(f, "model metadata rejected: {field}"),
            Self::Tokenizer(field) => write!(f, "tokenizer metadata rejected: {field}"),
            Self::Role(role) => write!(f, "tensor role rejected: {role}"),
            Self::Geometry(role) => write!(f, "tensor geometry rejected: {role}"),
            Self::Range(role) => write!(f, "tensor range rejected: {role}"),
            Self::Io(_) => f.write_str("GGUF stream I/O failed"),
        }
    }
}

impl Error for BindingError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4ExpTopology {
    architecture: String,
    block_count: u32,
    embedding_length: u32,
    context_length: u32,
    compression_ratios: Vec<u64>,
    full_attention_interval: u32,
    expert_count: u32,
    expert_used_count: u32,
    expert_feed_forward_length: u32,
    expert_shared_feed_forward_length: u32,
    attention_head_count: u32,
    attention_head_count_kv: u32,
    attention_key_length: u32,
    attention_value_length: u32,
    rms_epsilon: f64,
    hc_count: u32,
    hc_low_rank: u32,
    rope_dimension_count: u32,
    rope_dimension_sections: Vec<u64>,
    rope_frequency_base: f64,
    indexer_head_count: u32,
    indexer_key_length: u32,
    indexer_top_k: u32,
    ssm_conv_kernel: u32,
    ssm_state_size: u32,
    ssm_group_count: u32,
    ssm_time_step_rank: u32,
    ssm_inner_size: u32,
    per_layer_embedding_length: u32,
    ple_layers: Vec<u64>,
    ple_ngram_size: u32,
    ple_heads_per_ngram: u32,
    ple_conv_kernel: u32,
    ple_eos_token_id: u32,
    ple_image_token_id: u32,
    ple_head_offsets: Vec<u64>,
    ple_head_vocab_sizes: Vec<u64>,
    ple_layer_multipliers: Vec<u64>,
}

macro_rules! topology_u32_accessors {
    ($($method:ident => $field:ident),+ $(,)?) => {$(
        pub fn $method(&self) -> u32 { self.$field }
    )+};
}

impl Qwen4ExpTopology {
    pub fn architecture(&self) -> &str {
        &self.architecture
    }
    pub fn rms_epsilon(&self) -> f64 {
        self.rms_epsilon
    }
    pub fn rope_frequency_base(&self) -> f64 {
        self.rope_frequency_base
    }
    pub fn compression_ratios(&self) -> &[u64] {
        &self.compression_ratios
    }
    pub fn rope_dimension_sections(&self) -> &[u64] {
        &self.rope_dimension_sections
    }
    pub fn ple_layers(&self) -> &[u64] {
        &self.ple_layers
    }
    pub fn ple_head_offsets(&self) -> &[u64] {
        &self.ple_head_offsets
    }
    pub fn ple_head_vocab_sizes(&self) -> &[u64] {
        &self.ple_head_vocab_sizes
    }
    pub fn ple_layer_multipliers(&self) -> &[u64] {
        &self.ple_layer_multipliers
    }
    topology_u32_accessors!(
        block_count => block_count,
        embedding_length => embedding_length,
        context_length => context_length,
        full_attention_interval => full_attention_interval,
        expert_count => expert_count,
        expert_used_count => expert_used_count,
        expert_feed_forward_length => expert_feed_forward_length,
        expert_shared_feed_forward_length => expert_shared_feed_forward_length,
        attention_head_count => attention_head_count,
        attention_head_count_kv => attention_head_count_kv,
        attention_key_length => attention_key_length,
        attention_value_length => attention_value_length,
        hc_count => hc_count,
        hc_low_rank => hc_low_rank,
        rope_dimension_count => rope_dimension_count,
        indexer_head_count => indexer_head_count,
        indexer_key_length => indexer_key_length,
        indexer_top_k => indexer_top_k,
        ssm_conv_kernel => ssm_conv_kernel,
        ssm_state_size => ssm_state_size,
        ssm_group_count => ssm_group_count,
        ssm_time_step_rank => ssm_time_step_rank,
        ssm_inner_size => ssm_inner_size,
        per_layer_embedding_length => per_layer_embedding_length,
        ple_ngram_size => ple_ngram_size,
        ple_heads_per_ngram => ple_heads_per_ngram,
        ple_conv_kernel => ple_conv_kernel,
        ple_eos_token_id => ple_eos_token_id,
        ple_image_token_id => ple_image_token_id,
    );
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedTensor {
    shard: u8,
    tensor_number: usize,
    name: String,
    kind: u32,
    dimensions: Vec<u64>,
    absolute_start: u64,
    byte_length: u64,
    file_size: u64,
}

impl ResolvedTensor {
    pub fn shard(&self) -> u8 {
        self.shard
    }
    pub fn tensor_number(&self) -> usize {
        self.tensor_number
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn kind(&self) -> u32 {
        self.kind
    }
    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }
    pub fn absolute_start(&self) -> u64 {
        self.absolute_start
    }
    pub fn byte_length(&self) -> u64 {
        self.byte_length
    }
}

/// A row table inside a verified shard, readable by position.
#[derive(Debug)]
pub struct RowTableSource {
    pub file: std::fs::File,
    /// Absolute byte offset of row 0.
    pub table_offset: u64,
    pub n_rows: u64,
    pub row_bytes: u64,
    /// The size the shard was verified at.
    pub file_size: u64,
}

/// Fully admitted model-specific view. File owners are retained for the entire
/// lifetime of locations and row streams.
pub struct Qwen4ExpArtifact {
    shards: [VerifiedGgufFile; 2],
    topology: Qwen4ExpTopology,
    tokenizer: TokenizerMetadata,
    roles: BTreeMap<TensorRole, ResolvedTensor>,
    resident_experts: Option<expert_source_bank::ResidentExpertBank>,
}

impl Qwen4ExpArtifact {
    pub fn bind(shard0: VerifiedGgufFile, shard1: VerifiedGgufFile) -> Result<Self, BindingError> {
        let owners = [shard0, shard1];
        for (index, owner) in owners.iter().enumerate() {
            let (size, digest) = PINNED_IDENTITIES[index];
            if owner.index().summary.file_size != size || owner.artifact_sha256() != digest {
                return Err(BindingError::Identity(index as u8));
            }
        }
        Self::bind_after_identity(owners)
    }

    fn bind_after_identity(owners: [VerifiedGgufFile; 2]) -> Result<Self, BindingError> {
        let mut owners = owners;
        validate_owner_index_split(&owners)?;
        let split_metadata = [
            owners[0].split_snapshot().map_err(BindingError::Io)?,
            owners[1].split_snapshot().map_err(BindingError::Io)?,
        ];
        validate_owner_metadata_split(&split_metadata)?;
        let mut snapshots = [
            owners[0].profile_snapshot().map_err(BindingError::Io)?,
            owners[1].profile_snapshot().map_err(BindingError::Io)?,
        ];
        // Profile/topology admission precedes tokenizer parsing and validation.
        if snapshots[0].architecture.as_deref() != Some("qwen4exp") {
            return Err(BindingError::Metadata("general.architecture"));
        }
        if snapshots[1]
            .architecture
            .as_deref()
            .is_some_and(|value| value != "qwen4exp")
        {
            return Err(BindingError::Metadata("general.architecture"));
        }
        topology(&snapshots[0])?;
        snapshots[0].tokenizer = owners[0].tokenizer_snapshot().map_err(BindingError::Io)?;
        let [metadata0, metadata1] = snapshots;
        let views = [
            LogicalShardView {
                index: owners[0].index(),
                metadata: metadata0,
            },
            LogicalShardView {
                index: owners[1].index(),
                metadata: metadata1,
            },
        ];
        let validated = validate_logical_views(views)?;
        Ok(Self {
            shards: owners,
            topology: validated.topology,
            tokenizer: validated.tokenizer,
            roles: validated.roles,
            resident_experts: None,
        })
    }

    pub fn topology(&self) -> &Qwen4ExpTopology {
        &self.topology
    }
    pub fn tokenizer(&self) -> &TokenizerMetadata {
        &self.tokenizer
    }

    pub fn tensor(&self, role: TensorRole) -> Result<&ResolvedTensor, BindingError> {
        self.roles
            .get(&role)
            .ok_or(BindingError::Role("not_present"))
    }

    /// Recheck the retained verified source without rereading immutable weights.
    pub fn validate_tensor_source(&mut self, role: TensorRole) -> Result<(), BindingError> {
        let tensor = self
            .roles
            .get(&role)
            .ok_or(BindingError::Role("not_present"))?;
        self.shards[tensor.shard as usize]
            .stream_tensor(tensor.tensor_number, 0, 0, |_| Ok(()))
            .map_err(BindingError::Io)
    }

    /// Geometry and a duplicated descriptor of a 2-D row table, for positional
    /// batched reads that must return exactly the bytes `stream_row` would.
    /// Row 0 and the last row pass the single-row planner's admission.
    pub fn row_table_source(&self, role: TensorRole) -> Result<RowTableSource, BindingError> {
        let tensor = self
            .roles
            .get(&role)
            .ok_or(BindingError::Role("not_present"))?;
        if tensor.dimensions.len() != 2 {
            return Err(BindingError::Role("rank_mismatch"));
        }
        let n_rows = tensor.dimensions[1];
        let (first, row_bytes) = plan_row(tensor, 0, None)?;
        let (last, _) = plan_row(
            tensor,
            n_rows
                .checked_sub(1)
                .ok_or(BindingError::Range("row_index"))?,
            None,
        )?;
        if first != 0 || last != (n_rows - 1) * row_bytes {
            return Err(BindingError::Geometry("row_stride"));
        }
        let file = self.shards[tensor.shard as usize]
            .duplicate_descriptor()
            .map_err(BindingError::Io)?;
        Ok(RowTableSource {
            file,
            table_offset: tensor.absolute_start,
            n_rows,
            row_bytes,
            file_size: tensor.file_size,
        })
    }

    pub fn stream_row(
        &mut self,
        role: TensorRole,
        row: u64,
        mut consume: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), BindingError> {
        let tensor = self
            .roles
            .get(&role)
            .ok_or(BindingError::Role("not_present"))?;
        let range = plan_row(tensor, row, None)?;
        self.shards[tensor.shard as usize]
            .stream_tensor(tensor.tensor_number, range.0, range.1, |chunk| {
                consume(chunk)
            })
            .map_err(BindingError::Io)
    }

    /// Whole native token table from the same retained verified GGUF owner.
    /// This closed global source does not widen the expert/row planners.
    pub fn stream_token_embedding(
        &mut self,
        consume: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), BindingError> {
        let tensor = self
            .roles
            .get(&TensorRole::Global(GlobalRole::TokenEmbedding))
            .ok_or(BindingError::Role("not_present"))?;
        if tensor.shard != 0 || tensor.dimensions != [2560, 248320] || tensor.byte_length == 0 {
            return Err(BindingError::Range("token_embedding_extent"));
        }
        self.shards[tensor.shard as usize]
            .stream_tensor(tensor.tensor_number, 0, tensor.byte_length, consume)
            .map_err(BindingError::Io)
    }

    pub fn stream_expert_row(
        &mut self,
        role: TensorRole,
        expert: u64,
        row: u64,
        mut consume: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), BindingError> {
        let tensor = self
            .roles
            .get(&role)
            .ok_or(BindingError::Role("not_present"))?;
        let range = plan_row(tensor, row, Some(expert))?;
        self.shards[tensor.shard as usize]
            .stream_tensor(tensor.tensor_number, range.0, range.1, |chunk| {
                consume(chunk)
            })
            .map_err(BindingError::Io)
    }

    /// Exact existing expert-row planner with a caller-owned initialized final
    /// span. No geometry/range widening or source reopen; errors drop the owner.
    pub fn read_expert_rows_owned(
        &mut self,
        role: TensorRole,
        expert: u64,
        first: u64,
        count: u64,
        bytes: Box<[u8]>,
    ) -> Result<Box<[u8]>, BindingError> {
        let tensor = self
            .roles
            .get(&role)
            .ok_or(BindingError::Role("not_present"))?;
        let range = plan_stream_rows(tensor, role, first, count, Some(expert))?;
        if range.1 != bytes.len() as u64 {
            return Err(BindingError::Range("owned_expert_extent"));
        }
        if let Some(bank) = &self.resident_experts {
            let resident = bank.tensor(role, tensor)?;
            let bytes = self.shards[tensor.shard as usize]
                .copy_resident_tensor(resident, range.0, bytes)
                .map_err(BindingError::Io)?;
            bank.note_copy(bytes.len());
            Ok(bytes)
        } else {
            self.shards[tensor.shard as usize]
                .read_tensor_owned(tensor.tensor_number, range.0, bytes)
                .map_err(BindingError::Io)
        }
    }

    /// Stream 1..64 ordered rows, or one complete closed MoE matrix.
    /// The retained verified file is never reopened. All geometry and complete
    /// span checks precede the first callback; chunks may cross row boundaries
    /// and remain bounded by the 16 MiB file-stream buffer.
    pub fn stream_rows(
        &mut self,
        role: TensorRole,
        first: u64,
        count: u64,
        consume: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), BindingError> {
        let tensor = self
            .roles
            .get(&role)
            .ok_or(BindingError::Role("not_present"))?;
        let range = plan_stream_rows(tensor, role, first, count, None)?;
        self.shards[tensor.shard as usize]
            .stream_tensor(tensor.tensor_number, range.0, range.1, consume)
            .map_err(BindingError::Io)
    }

    /// Stream 1..64 rows or one complete closed MoE matrix of one expert.
    /// Callback chunk boundaries are independent of encoded row boundaries.
    /// File-size checks and consumer-error propagation are the same as for
    /// `stream_expert_row`; no decoding or numeric operation is performed.
    pub fn stream_expert_rows(
        &mut self,
        role: TensorRole,
        expert: u64,
        first: u64,
        count: u64,
        consume: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), BindingError> {
        let tensor = self
            .roles
            .get(&role)
            .ok_or(BindingError::Role("not_present"))?;
        let range = plan_stream_rows(tensor, role, first, count, Some(expert))?;
        self.shards[tensor.shard as usize]
            .stream_tensor(tensor.tensor_number, range.0, range.1, consume)
            .map_err(BindingError::Io)
    }
}

fn validate_owner_index_split(owners: &[VerifiedGgufFile; 2]) -> Result<(), BindingError> {
    for (number, owner) in owners.iter().enumerate() {
        let summary = &owner.index().summary;
        if summary.split_no != Some(number as u64) {
            return Err(BindingError::Split("split.no"));
        }
        if summary.split_count != Some(2) {
            return Err(BindingError::Split("split.count"));
        }
        if summary.split_tensors_count != Some(1224) {
            return Err(BindingError::Split("split.tensors.count"));
        }
    }
    for (number, owner) in owners.iter().enumerate() {
        let expected = if number == 0 { 1223 } else { 1 };
        if owner.index().tensors.len() != expected {
            return Err(BindingError::Split("indexed_tensor_count"));
        }
    }
    Ok(())
}

fn validate_owner_metadata_split(metadata: &[MetadataSnapshot; 2]) -> Result<(), BindingError> {
    for (number, snapshot) in metadata.iter().enumerate() {
        if snapshot.split_no != Some(number as u64) {
            return Err(BindingError::Split("split.no"));
        }
        if snapshot.split_count != Some(2) {
            return Err(BindingError::Split("split.count"));
        }
        if snapshot.split_tensors_count != Some(1224) {
            return Err(BindingError::Split("split.tensors.count"));
        }
    }
    Ok(())
}

struct LogicalShardView<'a> {
    index: &'a TensorIndex,
    metadata: MetadataSnapshot,
}

struct ValidatedBindingView {
    topology: Qwen4ExpTopology,
    tokenizer: TokenizerMetadata,
    roles: BTreeMap<TensorRole, ResolvedTensor>,
}

fn required_uint(metadata: &MetadataSnapshot, key: &'static str) -> Result<u64, BindingError> {
    match metadata.values.get(key) {
        Some(MetadataValue::Unsigned(value)) => Ok(*value),
        Some(MetadataValue::Signed(value)) if *value >= 0 => Ok(*value as u64),
        _ => Err(BindingError::Metadata(key)),
    }
}

fn required_u32(
    metadata: &MetadataSnapshot,
    key: &'static str,
    expected: u32,
) -> Result<u32, BindingError> {
    let value = required_uint(metadata, key)?;
    if value != u64::from(expected) {
        return Err(BindingError::Metadata(key));
    }
    Ok(expected)
}

fn required_float(metadata: &MetadataSnapshot, key: &'static str) -> Result<f64, BindingError> {
    match metadata.values.get(key) {
        Some(MetadataValue::Float(value)) if value.is_finite() && *value > 0.0 => Ok(*value),
        Some(MetadataValue::Unsigned(value)) if *value > 0 => Ok(*value as f64),
        Some(MetadataValue::Signed(value)) if *value > 0 => Ok(*value as f64),
        _ => Err(BindingError::Metadata(key)),
    }
}

fn required_array(
    metadata: &MetadataSnapshot,
    key: &'static str,
    expected: &[u64],
) -> Result<Vec<u64>, BindingError> {
    let values = match metadata.values.get(key) {
        Some(MetadataValue::UnsignedArray(values)) => values.clone(),
        Some(MetadataValue::SignedArray(values)) => values
            .iter()
            .map(|value| u64::try_from(*value).map_err(|_| BindingError::Metadata(key)))
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err(BindingError::Metadata(key)),
    };
    if values != expected {
        return Err(BindingError::Metadata(key));
    }
    Ok(values)
}

fn topology(metadata: &MetadataSnapshot) -> Result<Qwen4ExpTopology, BindingError> {
    if metadata.architecture.as_deref() != Some("qwen4exp") {
        return Err(BindingError::Metadata("general.architecture"));
    }
    let block_count = required_u32(metadata, "qwen4exp.block_count", 48)?;
    let embedding_length = required_u32(metadata, "qwen4exp.embedding_length", 2560)?;
    let compression_ratios = required_array(
        metadata,
        "qwen4exp.attention.compress_ratios",
        &(0..48)
            .map(|layer| if layer % 4 == 3 { 4 } else { 0 })
            .collect::<Vec<_>>(),
    )?;
    let full_attention_interval = required_u32(metadata, "qwen4exp.full_attention_interval", 4)?;
    let expert_count = required_u32(metadata, "qwen4exp.expert_count", 512)?;
    let expert_used_count = required_u32(metadata, "qwen4exp.expert_used_count", 10)?;
    let expert_feed_forward_length =
        required_u32(metadata, "qwen4exp.expert_feed_forward_length", 640)?;
    let expert_shared_feed_forward_length =
        required_u32(metadata, "qwen4exp.expert_shared_feed_forward_length", 640)?;
    let attention_head_count = required_u32(metadata, "qwen4exp.attention.head_count", 24)?;
    let attention_head_count_kv = required_u32(metadata, "qwen4exp.attention.head_count_kv", 2)?;
    let attention_key_length = required_u32(metadata, "qwen4exp.attention.key_length", 256)?;
    let attention_value_length = required_u32(metadata, "qwen4exp.attention.value_length", 256)?;
    let rms_epsilon = required_float(metadata, "qwen4exp.attention.layer_norm_rms_epsilon")?;
    if (rms_epsilon - 1.0e-6).abs() > 1.0e-12 {
        return Err(BindingError::Metadata(
            "qwen4exp.attention.layer_norm_rms_epsilon",
        ));
    }
    let hc_count = required_u32(metadata, "qwen4exp.hyper_connection.count", 4)?;
    let hc_low_rank = required_u32(metadata, "qwen4exp.hyper_connection.low_rank", 320)?;
    let rope_dimension_count = required_u32(metadata, "qwen4exp.rope.dimension_count", 64)?;
    let rope_dimension_sections = required_array(
        metadata,
        "qwen4exp.rope.dimension_sections",
        &[11, 11, 10, 0],
    )?;
    let rope_frequency_base = required_float(metadata, "qwen4exp.rope.freq_base")?;
    if rope_frequency_base != 10_000_000.0 {
        return Err(BindingError::Metadata("qwen4exp.rope.freq_base"));
    }
    let indexer_head_count = required_u32(metadata, "qwen4exp.attention.indexer.head_count", 4)?;
    let indexer_key_length = required_u32(metadata, "qwen4exp.attention.indexer.key_length", 128)?;
    let indexer_top_k = required_u32(metadata, "qwen4exp.attention.indexer.top_k", 2048)?;
    let ssm_conv_kernel = required_u32(metadata, "qwen4exp.ssm.conv_kernel", 4)?;
    let ssm_state_size = required_u32(metadata, "qwen4exp.ssm.state_size", 128)?;
    let ssm_group_count = required_u32(metadata, "qwen4exp.ssm.group_count", 16)?;
    let ssm_time_step_rank = required_u32(metadata, "qwen4exp.ssm.time_step_rank", 48)?;
    let ssm_inner_size = required_u32(metadata, "qwen4exp.ssm.inner_size", 6144)?;
    let per_layer_embedding_length =
        required_u32(metadata, "qwen4exp.embedding_length_per_layer_input", 160)?;
    let ple_layers = required_array(metadata, "qwen4exp.ple.layers", &[1])?;
    let ple_ngram_size = required_u32(metadata, "qwen4exp.ple.ngram_size", 3)?;
    let ple_heads_per_ngram = required_u32(metadata, "qwen4exp.ple.heads_per_ngram", 8)?;
    let ple_conv_kernel = required_u32(metadata, "qwen4exp.ple.conv_kernel", 4)?;
    let ple_eos_token_id = required_u32(metadata, "qwen4exp.ple.eos_token_id", 248_044)?;
    let ple_image_token_id = required_u32(metadata, "qwen4exp.ple.image_token_id", 248_056)?;
    let ple_head_offsets = required_array(
        metadata,
        "qwen4exp.ple.head_offsets",
        &[
            0,
            20_000_003,
            40_000_026,
            60_000_059,
            80_000_106,
            100_000_165,
            120_000_228,
            140_000_297,
            160_000_374,
            180_000_455,
            200_000_548,
            220_000_655,
            240_000_802,
            260_000_955,
            280_001_114,
            300_001_275,
        ],
    )?;
    let ple_head_vocab_sizes = required_array(
        metadata,
        "qwen4exp.ple.head_vocab_sizes",
        &[
            20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
            20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
            20_000_161, 20_000_171,
        ],
    )?;
    let ple_layer_multipliers = required_array(
        metadata,
        "qwen4exp.ple.layer_multipliers",
        &[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
    )?;
    let context_length = required_u32(metadata, "qwen4exp.context_length", 262_144)?;
    Ok(Qwen4ExpTopology {
        architecture: "qwen4exp".to_owned(),
        block_count,
        embedding_length,
        context_length,
        compression_ratios,
        full_attention_interval,
        expert_count,
        expert_used_count,
        expert_feed_forward_length,
        expert_shared_feed_forward_length,
        attention_head_count,
        attention_head_count_kv,
        attention_key_length,
        attention_value_length,
        rms_epsilon,
        hc_count,
        hc_low_rank,
        rope_dimension_count,
        rope_dimension_sections,
        rope_frequency_base,
        indexer_head_count,
        indexer_key_length,
        indexer_top_k,
        ssm_conv_kernel,
        ssm_state_size,
        ssm_group_count,
        ssm_time_step_rank,
        ssm_inner_size,
        per_layer_embedding_length,
        ple_layers,
        ple_ngram_size,
        ple_heads_per_ngram,
        ple_conv_kernel,
        ple_eos_token_id,
        ple_image_token_id,
        ple_head_offsets,
        ple_head_vocab_sizes,
        ple_layer_multipliers,
    })
}

fn validate_tokenizer(tokenizer: &TokenizerMetadata) -> Result<(), BindingError> {
    let id = |name: &str| tokenizer.special_ids.get(name).copied();
    if id("tokenizer.ggml.bos_token_id") != Some(248_044) {
        return Err(BindingError::Tokenizer("tokenizer.ggml.bos_token_id"));
    }
    if id("tokenizer.ggml.padding_token_id") != Some(248_044) {
        return Err(BindingError::Tokenizer("tokenizer.ggml.padding_token_id"));
    }
    if id("tokenizer.ggml.eos_token_id") != Some(248_046) {
        return Err(BindingError::Tokenizer("tokenizer.ggml.eos_token_id"));
    }
    Ok(())
}

fn validate_logical_views(
    mut shards: [LogicalShardView<'_>; 2],
) -> Result<ValidatedBindingView, BindingError> {
    for (number, shard) in shards.iter().enumerate() {
        let (expected_no, expected_count) = (number as u64, 2);
        if shard.index.summary.split_no != Some(expected_no)
            || shard.metadata.split_no != Some(expected_no)
        {
            return Err(BindingError::Split("split.no"));
        }
        if shard.index.summary.split_count != Some(expected_count)
            || shard.metadata.split_count != Some(expected_count)
        {
            return Err(BindingError::Split("split.count"));
        }
        if shard.index.summary.split_tensors_count != Some(1224)
            || shard.metadata.split_tensors_count != Some(1224)
        {
            return Err(BindingError::Split("split.tensors.count"));
        }
    }
    for (number, shard) in shards.iter().enumerate() {
        let expected_tensors = if number == 0 { 1223 } else { 1 };
        if shard.index.tensors.len() != expected_tensors {
            return Err(BindingError::Split("indexed_tensor_count"));
        }
    }
    if shards[0].metadata.architecture.as_deref() != Some("qwen4exp") {
        return Err(BindingError::Metadata("general.architecture"));
    }
    if shards[1]
        .metadata
        .architecture
        .as_deref()
        .is_some_and(|value| value != "qwen4exp")
    {
        return Err(BindingError::Metadata("general.architecture"));
    }
    let topology = topology(&shards[0].metadata)?;
    let tokenizer = gguf::validate_tokenizer_metadata(
        shards[0]
            .metadata
            .tokenizer
            .take()
            .ok_or(BindingError::Tokenizer("required_fields"))?,
    )
    .map_err(|_| BindingError::Tokenizer("invalid_metadata"))?;
    validate_tokenizer(&tokenizer)?;
    let roles = validate_role_inventory(&shards)?;
    Ok(ValidatedBindingView {
        topology,
        tokenizer,
        roles,
    })
}

struct ExpectedTensor {
    role: TensorRole,
    name: String,
    dimensions: Vec<u64>,
    shard: u8,
    kind: Option<u32>,
}

fn expected_inventory() -> Vec<ExpectedTensor> {
    let mut expected = Vec::with_capacity(1224);
    let mut add = |role, name: String, dimensions: &[u64], shard, kind| {
        expected.push(ExpectedTensor {
            role,
            name,
            dimensions: dimensions.to_vec(),
            shard,
            kind,
        });
    };
    for (role, name, dimensions, kind) in [
        (
            GlobalRole::TokenEmbedding,
            "token_embd.weight",
            &[2560, 248320][..],
            None,
        ),
        (
            GlobalRole::Output,
            "output.weight",
            &[2560, 248320][..],
            None,
        ),
        (
            GlobalRole::OutputHcDown,
            "output_hc_down.weight",
            &[10240, 320][..],
            None,
        ),
        (
            GlobalRole::OutputHcNorm,
            "output_hc_norm.weight",
            &[10240][..],
            Some(0),
        ),
        (
            GlobalRole::OutputHcUp,
            "output_hc_up.weight",
            &[320, 10240][..],
            None,
        ),
    ] {
        add(
            TensorRole::Global(role),
            name.to_owned(),
            dimensions,
            0,
            kind,
        );
    }
    add(
        TensorRole::Global(GlobalRole::PerLayerTokenEmbedding),
        "per_layer_token_embd.weight".to_owned(),
        &[160, 320_001_536],
        1,
        Some(20),
    );

    for layer in 0..48u8 {
        let prefix = format!("blk.{layer}.");
        let common = [
            (
                LayerRole::HcAttnDown,
                "hc_attn_down.weight",
                &[10240, 320][..],
                None,
            ),
            (
                LayerRole::HcAttnUp,
                "hc_attn_up.weight",
                &[320, 10240][..],
                None,
            ),
            (
                LayerRole::HcAttnInject,
                "hc_attn_inject.weight",
                &[10240, 4][..],
                None,
            ),
            (
                LayerRole::HcAttnNorm,
                "hc_attn_norm.weight",
                &[10240][..],
                Some(0),
            ),
            (
                LayerRole::HcFfnDown,
                "hc_ffn_down.weight",
                &[10240, 320][..],
                None,
            ),
            (
                LayerRole::HcFfnUp,
                "hc_ffn_up.weight",
                &[320, 10240][..],
                None,
            ),
            (
                LayerRole::HcFfnInject,
                "hc_ffn_inject.weight",
                &[10240, 4][..],
                None,
            ),
            (
                LayerRole::HcFfnNorm,
                "hc_ffn_norm.weight",
                &[10240][..],
                Some(0),
            ),
            (
                LayerRole::FfnGateInp,
                "ffn_gate_inp.weight",
                &[2560, 512][..],
                Some(30),
            ),
            (
                LayerRole::FfnGateInpShared,
                "ffn_gate_inp_shexp.weight",
                &[2560][..],
                Some(30),
            ),
            (
                LayerRole::FfnGateShared,
                "ffn_gate_shexp.weight",
                &[2560, 640][..],
                None,
            ),
            (
                LayerRole::FfnUpShared,
                "ffn_up_shexp.weight",
                &[2560, 640][..],
                None,
            ),
            (
                LayerRole::FfnDownShared,
                "ffn_down_shexp.weight",
                &[640, 2560][..],
                None,
            ),
            (
                LayerRole::FfnGateExperts,
                "ffn_gate_exps.weight",
                &[2560, 640, 512][..],
                None,
            ),
            (
                LayerRole::FfnUpExperts,
                "ffn_up_exps.weight",
                &[2560, 640, 512][..],
                None,
            ),
            (
                LayerRole::FfnDownExperts,
                "ffn_down_exps.weight",
                &[640, 2560, 512][..],
                None,
            ),
        ];
        for (role, name, dimensions, kind) in common {
            add(
                TensorRole::Layer { layer, role },
                format!("{prefix}{name}"),
                dimensions,
                0,
                kind,
            );
        }
        let family = if layer % 4 == 3 {
            [
                (LayerRole::AttnQ, "attn_q.weight", &[2560, 12288][..], None),
                (LayerRole::AttnK, "attn_k.weight", &[2560, 512][..], None),
                (LayerRole::AttnV, "attn_v.weight", &[2560, 512][..], None),
                (
                    LayerRole::AttnOutput,
                    "attn_output.weight",
                    &[6144, 2560][..],
                    None,
                ),
                (
                    LayerRole::AttnQNorm,
                    "attn_q_norm.weight",
                    &[256][..],
                    Some(0),
                ),
                (
                    LayerRole::AttnKNorm,
                    "attn_k_norm.weight",
                    &[256][..],
                    Some(0),
                ),
                (
                    LayerRole::IndexerQProj,
                    "indexer.q_proj.weight",
                    &[2560, 512][..],
                    None,
                ),
                (
                    LayerRole::IndexerKProj,
                    "indexer.k_proj.weight",
                    &[2560, 128][..],
                    None,
                ),
                (
                    LayerRole::IndexerQNorm,
                    "indexer.q_norm.weight",
                    &[128][..],
                    Some(0),
                ),
                (
                    LayerRole::IndexerKNorm,
                    "indexer.k_norm.weight",
                    &[128][..],
                    Some(0),
                ),
            ]
            .to_vec()
        } else {
            [
                (
                    LayerRole::AttnQkv,
                    "attn_qkv.weight",
                    &[2560, 10240][..],
                    None,
                ),
                (
                    LayerRole::AttnGate,
                    "attn_gate.weight",
                    &[2560, 6144][..],
                    None,
                ),
                (LayerRole::SsmOut, "ssm_out.weight", &[6144, 2560][..], None),
                (
                    LayerRole::SsmConv1d,
                    "ssm_conv1d.weight",
                    &[4, 10240][..],
                    None,
                ),
                (
                    LayerRole::SsmAlpha,
                    "ssm_alpha.weight",
                    &[2560, 48][..],
                    None,
                ),
                (LayerRole::SsmBeta, "ssm_beta.weight", &[2560, 48][..], None),
                (LayerRole::SsmA, "ssm_a", &[48][..], Some(0)),
                (LayerRole::SsmDtBias, "ssm_dt.bias", &[48][..], Some(0)),
                (LayerRole::SsmNorm, "ssm_norm.weight", &[128][..], Some(0)),
            ]
            .to_vec()
        };
        for (role, name, dimensions, kind) in family {
            add(
                TensorRole::Layer { layer, role },
                format!("{prefix}{name}"),
                dimensions,
                0,
                kind,
            );
        }
        if layer == 1 {
            for (role, name, dimensions, kind) in [
                (
                    LayerRole::PleConv1d,
                    "ple_conv1d.weight",
                    &[4, 10240][..],
                    Some(1),
                ),
                (
                    LayerRole::PleKey,
                    "ple_key.weight",
                    &[2560, 10240][..],
                    Some(30),
                ),
                (
                    LayerRole::PleNormConv,
                    "ple_norm_conv.weight",
                    &[10240][..],
                    Some(0),
                ),
                (
                    LayerRole::PleNormKey,
                    "ple_norm_key.weight",
                    &[10240][..],
                    Some(0),
                ),
                (
                    LayerRole::PleNormQuery,
                    "ple_norm_query.weight",
                    &[10240][..],
                    Some(0),
                ),
                (
                    LayerRole::PleValue,
                    "ple_value.weight",
                    &[2560, 2560][..],
                    Some(30),
                ),
            ] {
                add(
                    TensorRole::Layer { layer, role },
                    format!("{prefix}{name}"),
                    dimensions,
                    0,
                    kind,
                );
            }
        }
    }
    expected
}

fn validate_role_inventory(
    shards: &[LogicalShardView<'_>; 2],
) -> Result<BTreeMap<TensorRole, ResolvedTensor>, BindingError> {
    let expected = expected_inventory();
    if expected.len() != 1224 {
        return Err(BindingError::Role("registry_count"));
    }
    let by_name = expected
        .iter()
        .map(|item| (item.name.as_str(), item))
        .collect::<BTreeMap<_, _>>();
    let allowed_kinds: BTreeSet<u32> = [0, 1, 8, 12, 13, 14, 18, 20, 21, 22, 23, 30, 42]
        .into_iter()
        .collect();
    let mut actual = BTreeMap::new();
    let mut roles = BTreeMap::new();
    let mut spans: [Vec<(u64, u64)>; 2] = [Vec::new(), Vec::new()];
    for (shard_number, shard) in shards.iter().enumerate() {
        for (tensor_number, tensor) in shard.index.tensors.iter().enumerate() {
            if actual
                .insert(
                    tensor.name.as_str(),
                    (shard_number as u8, tensor_number, tensor),
                )
                .is_some()
            {
                return Err(BindingError::Role("duplicate_name"));
            }
        }
    }
    for spec in &expected {
        let (shard_number, tensor_number, tensor) = actual
            .get(spec.name.as_str())
            .ok_or(BindingError::Role("missing_name"))?;
        if spec.shard != *shard_number {
            return Err(BindingError::Role("wrong_shard"));
        }
        if tensor.dimensions != spec.dimensions {
            return Err(BindingError::Geometry("dimensions"));
        }
        if !allowed_kinds.contains(&tensor.kind)
            || spec.kind.is_some_and(|kind| kind != tensor.kind)
        {
            return Err(BindingError::Geometry("kind"));
        }
        let (block_elements, block_bytes) =
            gguf::block_geometry(tensor.kind).ok_or(BindingError::Geometry("kind"))?;
        if tensor.dimensions.first().copied().unwrap_or(0) == 0
            || tensor.dimensions[0] % block_elements != 0
        {
            return Err(BindingError::Geometry("block_alignment"));
        }
        let elements = tensor
            .dimensions
            .iter()
            .try_fold(1u64, |value, dim| value.checked_mul(*dim))
            .ok_or(BindingError::Geometry("element_count"))?;
        let bytes = elements
            .checked_div(block_elements)
            .and_then(|blocks| blocks.checked_mul(block_bytes))
            .ok_or(BindingError::Geometry("byte_count"))?;
        if tensor.bytes == 0 || tensor.bytes != bytes {
            return Err(BindingError::Geometry("indexed_byte_count"));
        }
        let shard = &shards[*shard_number as usize];
        let absolute_start = shard
            .index
            .summary
            .data_start
            .checked_add(tensor.offset)
            .ok_or(BindingError::Range("absolute_start"))?;
        if absolute_start < shard.index.summary.data_start {
            return Err(BindingError::Range("data_bounds"));
        }
        let absolute_end = absolute_start
            .checked_add(tensor.bytes)
            .ok_or(BindingError::Range("absolute_end"))?;
        if absolute_end > shard.index.summary.file_size {
            return Err(BindingError::Range("file_bounds"));
        }
        spans[*shard_number as usize].push((absolute_start, absolute_end));
        let resolved = ResolvedTensor {
            shard: *shard_number,
            tensor_number: *tensor_number,
            name: tensor.name.clone(),
            kind: tensor.kind,
            dimensions: tensor.dimensions.clone(),
            absolute_start,
            byte_length: tensor.bytes,
            file_size: shard.index.summary.file_size,
        };
        if roles.insert(spec.role, resolved).is_some() {
            return Err(BindingError::Role("duplicate_role"));
        }
    }
    if actual.keys().any(|name| !by_name.contains_key(name)) || roles.len() != expected.len() {
        return Err(BindingError::Role("missing_name"));
    }
    for span_set in &mut spans {
        span_set.sort_unstable();
        if span_set.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(BindingError::Range("overlapping_tensors"));
        }
    }
    Ok(roles)
}

fn plan_row(
    tensor: &ResolvedTensor,
    row: u64,
    expert: Option<u64>,
) -> Result<(u64, u64), BindingError> {
    let dimensions = &tensor.dimensions;
    match (dimensions.len(), expert) {
        (1, None) if matches!(tensor.kind, 0 | 1 | 30) => {}
        (1, None) => return Err(BindingError::Geometry("kind")),
        (2, None) | (3, Some(_)) => {}
        (1 | 2, Some(_)) | (3, None) => return Err(BindingError::Role("rank_mismatch")),
        _ => return Err(BindingError::Role("rank")),
    }
    let (block_elements, block_bytes) =
        gguf::block_geometry(tensor.kind).ok_or(BindingError::Geometry("kind"))?;
    let dim0 = *dimensions.first().ok_or(BindingError::Geometry("rank"))?;
    if dim0 == 0 || dim0 % block_elements != 0 {
        return Err(BindingError::Geometry("block_alignment"));
    }
    let elements = dimensions
        .iter()
        .try_fold(1u64, |value, dim| value.checked_mul(*dim))
        .ok_or(BindingError::Geometry("element_count"))?;
    let indexed_bytes = elements
        .checked_div(block_elements)
        .and_then(|blocks| blocks.checked_mul(block_bytes))
        .ok_or(BindingError::Geometry("byte_count"))?;
    if tensor.byte_length == 0 || indexed_bytes != tensor.byte_length {
        return Err(BindingError::Geometry("indexed_byte_count"));
    }
    let row_bytes = (dim0 / block_elements)
        .checked_mul(block_bytes)
        .ok_or(BindingError::Range("row_bytes"))?;
    let relative = match (dimensions.len(), expert) {
        (1, None) if row == 0 => Some(0),
        (2, None) if row < dimensions[1] => row.checked_mul(row_bytes),
        (3, Some(expert)) if expert < dimensions[2] && row < dimensions[1] => expert
            .checked_mul(dimensions[1])
            .and_then(|base| base.checked_add(row))
            .and_then(|index| index.checked_mul(row_bytes)),
        (1..=3, _) => return Err(BindingError::Range("row_index")),
        _ => unreachable!("rank checked above"),
    }
    .ok_or(BindingError::Range("row_offset"))?;
    if row_bytes == 0
        || relative
            .checked_add(row_bytes)
            .is_none_or(|end| end > tensor.byte_length)
    {
        return Err(BindingError::Range("tensor_bounds"));
    }
    if tensor
        .absolute_start
        .checked_add(relative)
        .and_then(|start| start.checked_add(row_bytes))
        .is_none_or(|end| end > tensor.file_size)
    {
        return Err(BindingError::Range("file_bounds"));
    }
    Ok((relative, row_bytes))
}

/// Plan an exact finite row tile using the existing single-row geometry
/// admission at both endpoints. The same expert is supplied for both endpoints.
fn plan_rows(
    tensor: &ResolvedTensor,
    first: u64,
    count: u64,
    expert: Option<u64>,
) -> Result<(u64, u64), BindingError> {
    if !(1..=64).contains(&count) {
        return Err(BindingError::Range("row_count"));
    }
    plan_row_span(tensor, first, count, expert)
}

/// Larger spans are restricted to one complete, source-defined matrix.
/// Other roles and partial ranges retain the existing 64-row admission.
fn plan_stream_rows(
    tensor: &ResolvedTensor,
    role: TensorRole,
    first: u64,
    count: u64,
    expert: Option<u64>,
) -> Result<(u64, u64), BindingError> {
    if count <= 64 {
        return plan_rows(tensor, first, count, expert);
    }
    use LayerRole as L;
    let (columns, rows, routed) = match role {
        TensorRole::Layer {
            role: L::FfnGateExperts | L::FfnUpExperts,
            ..
        } => (2560, 640, true),
        TensorRole::Layer {
            role: L::FfnDownExperts,
            ..
        } => (640, 2560, true),
        TensorRole::Layer {
            role: L::FfnGateShared | L::FfnUpShared,
            ..
        } => (2560, 640, false),
        TensorRole::Layer {
            role: L::FfnDownShared,
            ..
        } => (640, 2560, false),
        TensorRole::Layer {
            role: L::AttnQkv, ..
        } => (2560, 10240, false),
        TensorRole::Layer {
            role: L::AttnGate, ..
        } => (2560, 6144, false),
        TensorRole::Layer {
            role: L::SsmConv1d, ..
        } => (4, 10240, false),
        TensorRole::Layer {
            layer: 1,
            role: L::PleKey,
        } if tensor.kind == 30 => (2560, 10240, false),
        TensorRole::Layer {
            layer: 1,
            role: L::PleValue,
        } if tensor.kind == 30 => (2560, 2560, false),
        TensorRole::Layer {
            layer: 1,
            role: L::PleConv1d,
        } if tensor.kind == 1 => (4, 10240, false),
        TensorRole::Layer {
            role: L::SsmOut | L::AttnOutput,
            ..
        } => (6144, 2560, false),
        TensorRole::Layer { role: L::AttnQ, .. } => (2560, 12288, false),
        TensorRole::Layer {
            role: L::AttnK | L::AttnV | L::IndexerQProj | L::FfnGateInp,
            ..
        } => (2560, 512, false),
        TensorRole::Layer {
            role: L::IndexerKProj,
            ..
        } => (2560, 128, false),
        TensorRole::Layer {
            role: L::HcAttnDown | L::HcFfnDown,
            ..
        }
        | TensorRole::Global(GlobalRole::OutputHcDown) => (10240, 320, false),
        TensorRole::Layer {
            role: L::HcAttnUp | L::HcFfnUp,
            ..
        }
        | TensorRole::Global(GlobalRole::OutputHcUp) => (320, 10240, false),
        // The complete vocabulary-major head / embedding table: the native head and embedding owners
        // (`generate.cpp` NativeHead / embedding upload) read each as ONE whole-tensor stream.
        TensorRole::Global(GlobalRole::Output | GlobalRole::TokenEmbedding) => (2560, 248320, false),
        _ => return Err(BindingError::Range("row_count")),
    };
    let expected = [columns, rows, 512];
    if first != 0
        || count != rows
        || expert.is_some() != routed
        || tensor.dimensions != expected[..if routed { 3 } else { 2 }]
    {
        return Err(BindingError::Range("row_count"));
    }
    plan_row_span(tensor, first, count, expert)
}

fn plan_row_span(
    tensor: &ResolvedTensor,
    first: u64,
    count: u64,
    expert: Option<u64>,
) -> Result<(u64, u64), BindingError> {
    let end_row = first
        .checked_add(count)
        .ok_or(BindingError::Range("row_index"))?;
    let (offset, row_bytes) = plan_row(tensor, first, expert)?;
    let (last_offset, last_bytes) = plan_row(tensor, end_row - 1, expert)?;
    let bytes = row_bytes
        .checked_mul(count)
        .ok_or(BindingError::Range("byte_count"))?;
    let end = offset
        .checked_add(bytes)
        .ok_or(BindingError::Range("row_offset"))?;
    if last_bytes != row_bytes
        || last_offset.checked_add(last_bytes) != Some(end)
        || end > tensor.byte_length
    {
        return Err(BindingError::Range("tensor_bounds"));
    }
    if tensor
        .absolute_start
        .checked_add(end)
        .is_none_or(|absolute_end| absolute_end > tensor.file_size)
    {
        return Err(BindingError::Range("file_bounds"));
    }
    Ok((offset, bytes))
}

#[cfg(test)]
#[path = "../tests/qwen_artifact_binding/mod.rs"]
mod qwen_artifact_binding_tests;

#[cfg(test)]
mod whole_moe_matrix_sdet {
    use super::*;

    #[test]
    fn complete_moe_spans_match_literal_legacy_tiles_and_refuse_boundary_crossing() {
        // Independent layout literals from upstream gguf_reader.hpp:
        // GU has ten 256-element blocks; Down has twenty 32-element
        // blocks or ten 64-element blocks. These are logical planner
        // descriptors, never admitted artifact identities or file fixtures.
        // kind, routed, Down, encoded row bytes, 64-row bytes, matrix bytes.
        let layouts = [
            (18, true, false, 980, 62_720, 627_200),
            (21, true, false, 1100, 70_400, 704_000),
            (22, true, false, 820, 52_480, 524_800),
            (23, true, false, 1360, 87_040, 870_400),
            (20, true, true, 360, 23_040, 921_600),
            (42, true, true, 180, 11_520, 460_800),
            (12, false, false, 1440, 92_160, 921_600),
            (13, false, false, 1760, 112_640, 1_126_400),
            (14, false, false, 2100, 134_400, 1_344_000),
            (23, false, false, 1360, 87_040, 870_400),
            (20, false, true, 360, 23_040, 921_600),
            (8, false, true, 680, 43_520, 1_740_800),
        ];
        for (kind, routed, down, stride, tile_bytes, matrix_bytes) in layouts {
            let (columns, rows) = if down { (640, 2560) } else { (2560, 640) };
            let dimensions = if routed {
                vec![columns, rows, 512]
            } else {
                vec![columns, rows]
            };
            let byte_length = matrix_bytes * if routed { 512 } else { 1 };
            let tensor = ResolvedTensor {
                shard: 0,
                tensor_number: 0,
                name: "independent.logical.moe.span".to_owned(),
                kind,
                dimensions,
                absolute_start: 4096,
                byte_length,
                file_size: 4096 + byte_length,
            };
            let roles: &[LayerRole] = match (routed, down) {
                (true, false) => &[LayerRole::FfnGateExperts, LayerRole::FfnUpExperts],
                (true, true) => &[LayerRole::FfnDownExperts],
                (false, false) => &[LayerRole::FfnGateShared, LayerRole::FfnUpShared],
                (false, true) => &[LayerRole::FfnDownShared],
            };
            let experts: &[Option<u64>] = if routed {
                &[Some(0), Some(1), Some(511)]
            } else {
                &[None]
            };
            for &layer_role in roles {
                let role = TensorRole::Layer {
                    layer: 47,
                    role: layer_role,
                };
                for &expert in experts {
                    let base = expert.unwrap_or(0) * matrix_bytes;
                    assert_eq!(
                        plan_stream_rows(&tensor, role, 0, rows, expert).unwrap(),
                        (base, matrix_bytes)
                    );
                    // The literal legacy offsets cover every byte once, in order,
                    // with no expert transition, tail, padding or hidden gap.
                    for tile in 0..rows / 64 {
                        let expected = (base + tile * tile_bytes, tile_bytes);
                        assert_eq!(plan_rows(&tensor, tile * 64, 64, expert).unwrap(), expected);
                        assert_eq!(
                            plan_stream_rows(&tensor, role, tile * 64, 64, expert).unwrap(),
                            expected
                        );
                    }
                    assert_eq!(
                        plan_row(&tensor, rows - 1, expert).unwrap(),
                        (base + matrix_bytes - stride, stride)
                    );
                    for (first, count) in [
                        (0, 0),
                        (0, 65),
                        (0, rows - 1),
                        (0, rows + 1),
                        (1, rows),
                        (rows - 63, 64),
                        (rows, 1),
                        (u64::MAX, 64),
                        (1, u64::MAX),
                    ] {
                        assert!(plan_stream_rows(&tensor, role, first, count, expert).is_err());
                    }
                    let other_role = TensorRole::Layer {
                        layer: 47,
                        role: LayerRole::HcFfnNorm,
                    };
                    assert!(plan_stream_rows(&tensor, other_role, 0, rows, expert).is_err());
                    assert!(plan_rows(&tensor, 0, rows, expert).is_err());

                    let mut malformed = tensor.clone();
                    malformed.dimensions[0] += 1;
                    assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                    malformed = tensor.clone();
                    malformed.dimensions[1] -= 1;
                    assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                    malformed = tensor.clone();
                    malformed.byte_length -= 1;
                    assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                    malformed = tensor.clone();
                    malformed.file_size = 4096 + base + matrix_bytes - 1;
                    assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                    malformed = tensor.clone();
                    malformed.absolute_start = u64::MAX - matrix_bytes + 1;
                    malformed.file_size = u64::MAX;
                    assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                }
                let wrong_selector = if routed { None } else { Some(0) };
                assert!(plan_stream_rows(&tensor, role, 0, rows, wrong_selector).is_err());
                if routed {
                    assert!(plan_stream_rows(&tensor, role, 0, rows, Some(512)).is_err());
                    let mut malformed = tensor.clone();
                    malformed.dimensions[2] = 511;
                    assert!(plan_stream_rows(&malformed, role, 0, rows, Some(0)).is_err());
                }
            }
        }
    }
}

#[cfg(test)]
mod whole_dense_matrix_transport_tests {
    use super::*;

    #[test]
    fn closed_ple_spans_keep_exact_tile_offsets_and_original_formats() {
        for (role, kind, columns, rows) in [
            (LayerRole::PleKey, 30, 2560_u64, 10240_u64),
            (LayerRole::PleValue, 30, 2560, 2560),
            (LayerRole::PleConv1d, 1, 4, 10240),
        ] {
            let bytes = columns * rows * 2;
            let tensor = ResolvedTensor {
                shard: 0,
                tensor_number: 0,
                name: "closed.ple.test".into(),
                kind,
                dimensions: vec![columns, rows],
                absolute_start: 4096,
                byte_length: bytes,
                file_size: 4096 + bytes,
            };
            let closed = TensorRole::Layer { layer: 1, role };
            assert_eq!(
                plan_stream_rows(&tensor, closed, 0, rows, None).unwrap(),
                (0, bytes)
            );
            for first in (0..rows).step_by(64) {
                assert_eq!(
                    plan_rows(&tensor, first, 64, None).unwrap(),
                    (first * columns * 2, 64 * columns * 2)
                );
            }
            for (first, count, expert) in [
                (1, rows, None),
                (0, rows - 1, None),
                (0, rows + 1, None),
                (0, rows, Some(0)),
                (u64::MAX, rows, None),
            ] {
                assert!(plan_stream_rows(&tensor, closed, first, count, expert).is_err());
            }
            assert!(
                plan_stream_rows(&tensor, TensorRole::Layer { layer: 0, role }, 0, rows, None)
                    .is_err()
            );
            let mut wrong = tensor.clone();
            wrong.kind = if kind == 30 { 1 } else { 30 };
            assert!(plan_stream_rows(&wrong, closed, 0, rows, None).is_err());
            wrong = tensor.clone();
            wrong.dimensions[0] += 1;
            assert!(plan_stream_rows(&wrong, closed, 0, rows, None).is_err());
            wrong = tensor.clone();
            wrong.byte_length -= 1;
            assert!(plan_stream_rows(&wrong, closed, 0, rows, None).is_err());
            wrong = tensor.clone();
            wrong.file_size -= 1;
            assert!(plan_stream_rows(&wrong, closed, 0, rows, None).is_err());
        }
    }

    #[test]
    fn closed_dense_spans_preserve_legacy_offsets_and_refuse_partial_matrices() {
        use LayerRole as L;
        // Fixed native topology, BF16 row stride; compare every legacy tile,
        // including tails, rather than calculating expected via the new planner.
        let shapes = [
            (
                TensorRole::Layer {
                    layer: 0,
                    role: L::AttnQkv,
                },
                2560,
                10240,
            ),
            (
                TensorRole::Layer {
                    layer: 0,
                    role: L::AttnGate,
                },
                2560,
                6144,
            ),
            (
                TensorRole::Layer {
                    layer: 0,
                    role: L::SsmOut,
                },
                6144,
                2560,
            ),
            (
                TensorRole::Layer {
                    layer: 3,
                    role: L::AttnQ,
                },
                2560,
                12288,
            ),
            (
                TensorRole::Layer {
                    layer: 3,
                    role: L::AttnK,
                },
                2560,
                512,
            ),
            (
                TensorRole::Layer {
                    layer: 3,
                    role: L::AttnV,
                },
                2560,
                512,
            ),
            (
                TensorRole::Layer {
                    layer: 3,
                    role: L::IndexerQProj,
                },
                2560,
                512,
            ),
            (
                TensorRole::Layer {
                    layer: 3,
                    role: L::IndexerKProj,
                },
                2560,
                128,
            ),
            (
                TensorRole::Layer {
                    layer: 3,
                    role: L::AttnOutput,
                },
                6144,
                2560,
            ),
            (
                TensorRole::Layer {
                    layer: 0,
                    role: L::FfnGateInp,
                },
                2560,
                512,
            ),
            (
                TensorRole::Layer {
                    layer: 0,
                    role: L::HcAttnDown,
                },
                10240,
                320,
            ),
            (
                TensorRole::Layer {
                    layer: 0,
                    role: L::HcFfnDown,
                },
                10240,
                320,
            ),
            (
                TensorRole::Layer {
                    layer: 0,
                    role: L::HcAttnUp,
                },
                320,
                10240,
            ),
            (
                TensorRole::Layer {
                    layer: 0,
                    role: L::HcFfnUp,
                },
                320,
                10240,
            ),
            (TensorRole::Global(GlobalRole::OutputHcDown), 10240, 320),
            (TensorRole::Global(GlobalRole::OutputHcUp), 320, 10240),
        ];
        for (role, columns, rows) in shapes {
            let bytes = columns * rows * 2;
            let tensor = ResolvedTensor {
                shard: 0,
                tensor_number: 0,
                name: "closed.dense.test".into(),
                kind: 30,
                dimensions: vec![columns, rows],
                absolute_start: 4096,
                byte_length: bytes,
                file_size: 4096 + bytes,
            };
            assert_eq!(
                plan_stream_rows(&tensor, role, 0, rows, None).unwrap(),
                (0, bytes)
            );
            let mut concatenated = 0;
            for first in (0..rows).step_by(64) {
                let count = (rows - first).min(64);
                let legacy = plan_rows(&tensor, first, count, None).unwrap();
                assert_eq!(legacy, (first * columns * 2, count * columns * 2));
                assert_eq!(legacy.0, concatenated);
                concatenated += legacy.1;
            }
            assert_eq!(concatenated, bytes);
            for (first, count, expert) in [
                (1, rows, None),
                (0, rows - 1, None),
                (0, rows + 1, None),
                (0, rows, Some(0)),
                (u64::MAX, rows, None),
            ] {
                assert!(plan_stream_rows(&tensor, role, first, count, expert).is_err());
            }
            let mut changed = tensor.clone();
            changed.dimensions[0] += 1;
            assert!(plan_stream_rows(&changed, role, 0, rows, None).is_err());
            changed = tensor.clone();
            changed.file_size -= 1;
            assert!(plan_stream_rows(&changed, role, 0, rows, None).is_err());
            let scalar_role = TensorRole::Layer {
                layer: 0,
                role: L::HcFfnNorm,
            };
            assert!(plan_stream_rows(&tensor, scalar_role, 0, rows, None).is_err());
        }
    }
}

/// Noncloneable, fixed routed Gate/Up/Down source loan. No arbitrary tensor,
/// source FD, span, buffer or success certificate is exposed. It validates
/// source/binding metadata only, never a runtime row, Context or session epoch.
pub struct RoutedMoeSourceScope<'source> {
    source: gguf::GgufSourceFence<'source>,
    roles: &'source BTreeMap<TensorRole, ResolvedTensor>,
    layer: u8,
    expert: u32,
    expert_count: u32,
    resident_experts: Option<&'source expert_source_bank::ResidentExpertBank>,
}
impl RoutedMoeSourceScope<'_> {
    /// Point the same loan at another expert of its layer: a group fence (one source observation at
    /// begin and one at finish) covering every expert of a layer group. Every request after this still
    /// rechecks its exact indexed tensor, as before.
    pub fn retarget(&mut self, expert: u32) -> Result<(), BindingError> {
        if expert >= self.expert_count {
            return Err(BindingError::Range("routed_moe_source"));
        }
        self.expert = expert;
        Ok(())
    }
    fn role(&self, role: LayerRole) -> Result<TensorRole, BindingError> {
        if !matches!(
            role,
            LayerRole::FfnGateExperts | LayerRole::FfnUpExperts | LayerRole::FfnDownExperts
        ) {
            return Err(BindingError::Role("routed_moe_source"));
        }
        Ok(TensorRole::Layer {
            layer: self.layer,
            role,
        })
    }
    /// Every request rechecks its exact immutable indexed tensor and empty-span
    /// extent. Source length observations belong to begin/explicit finish.
    pub fn tensor(&self, role: LayerRole) -> Result<&ResolvedTensor, BindingError> {
        let tensor = self
            .roles
            .get(&self.role(role)?)
            .ok_or(BindingError::Role("not_present"))?;
        if tensor.shard != 0 {
            return Err(BindingError::Geometry("routed_moe_source_shard"));
        }
        Ok(tensor)
    }
    pub fn validate_descriptor(&self, role: LayerRole) -> Result<(), BindingError> {
        let tensor = self.tensor(role)?;
        self.source
            .validate_tensor(tensor.tensor_number)
            .map_err(BindingError::Io)
    }
    /// One complete actual matrix of this source's fixed expert only.
    pub fn stream_matrix(
        &mut self,
        role: LayerRole,
        consume: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<(), BindingError> {
        let tensor_role = self.role(role)?;
        let tensor = self
            .roles
            .get(&tensor_role)
            .ok_or(BindingError::Role("not_present"))?;
        if tensor.shard != 0 {
            return Err(BindingError::Geometry("routed_moe_source_shard"));
        }
        let rows = if role == LayerRole::FfnDownExperts {
            2560
        } else {
            640
        };
        let range = plan_stream_rows(tensor, tensor_role, 0, rows, Some(u64::from(self.expert)))?;
        self.source
            .stream_tensor(tensor.tensor_number, range.0, range.1, consume)
            .map_err(BindingError::Io)
    }
    /// Whole fixed-expert span into its initialized final owner, retaining the
    /// same real source loan and full original stream bounds/size observations.
    pub fn read_matrix_owned(
        &mut self,
        role: LayerRole,
        bytes: Box<[u8]>,
    ) -> Result<Box<[u8]>, BindingError> {
        let tensor_role = self.role(role)?;
        let tensor = self
            .roles
            .get(&tensor_role)
            .ok_or(BindingError::Role("not_present"))?;
        if tensor.shard != 0 {
            return Err(BindingError::Geometry("routed_moe_source_shard"));
        }
        let rows = if role == LayerRole::FfnDownExperts {
            2560
        } else {
            640
        };
        let range = plan_stream_rows(tensor, tensor_role, 0, rows, Some(u64::from(self.expert)))?;
        if range.1 != bytes.len() as u64 {
            return Err(BindingError::Range("owned_expert_extent"));
        }
        if let Some(bank) = self.resident_experts {
            let resident = bank.tensor(tensor_role, tensor)?;
            let bytes = self
                .source
                .copy_resident_tensor(resident, range.0, bytes)
                .map_err(BindingError::Io)?;
            bank.note_copy(bytes.len());
            Ok(bytes)
        } else {
            self.source
                .read_tensor_owned(tensor.tensor_number, range.0, bytes)
                .map_err(BindingError::Io)
        }
    }

    /// No-copy, fixed expert span of the actual retained catalog. The source
    /// fence stays held; completion still requires explicit finish.
    pub fn resident_matrix_span(
        &self,
        role: LayerRole,
    ) -> Result<ResidentExpertBankSpan, BindingError> {
        let tensor_role = self.role(role)?;
        let tensor = self.tensor(role)?;
        self.validate_descriptor(role)?;
        let bank = self
            .resident_experts
            .ok_or(BindingError::Role("resident_expert_source_absent"))?;
        bank.span(tensor_role, tensor, self.expert)
    }

    /// Consumes the actual source loan. A failed finish is not publication.
    pub fn finish(self) -> Result<(), BindingError> {
        self.source.finish().map_err(BindingError::Io)
    }
}
impl Qwen4ExpArtifact {
    pub fn begin_routed_moe_source(
        &mut self,
        layer: u32,
        expert: u32,
    ) -> Result<RoutedMoeSourceScope<'_>, BindingError> {
        if layer >= self.topology.block_count || expert >= self.topology.expert_count {
            return Err(BindingError::Range("routed_moe_source"));
        }
        let layer = u8::try_from(layer).map_err(|_| BindingError::Range("layer"))?;
        let gate = self
            .roles
            .get(&TensorRole::Layer {
                layer,
                role: LayerRole::FfnGateExperts,
            })
            .ok_or(BindingError::Role("not_present"))?;
        if gate.shard != 0 {
            return Err(BindingError::Geometry("routed_moe_source_shard"));
        }
        let source = self.shards[0]
            .begin_source_fence(gate.tensor_number)
            .map_err(BindingError::Io)?;
        Ok(RoutedMoeSourceScope {
            source,
            roles: &self.roles,
            layer,
            expert,
            expert_count: self.topology.expert_count,
            resident_experts: self.resident_experts.as_ref(),
        })
    }
}

#[path = "qwen4exp_expert_source_bank.rs"]
mod expert_source_bank;
pub use expert_source_bank::{
    ResidentExpertBankLease, ResidentExpertBankMember, ResidentExpertBankSpan,
    ResidentExpertSourceError, ResidentExpertSourceReport,
};

#[cfg(test)]
pub(crate) use expert_source_bank::test_resident_source_memory_admission;

pub use expert_source_bank::ProvisionalExpertSource;

#[path = "qwen4exp_file_expert_source.rs"]
mod file_expert_source;
pub use file_expert_source::{FileExpertExtent, FileExpertSourceLease};
