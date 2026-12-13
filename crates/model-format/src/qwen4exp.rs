//! Closed Qwen4Exp artifact admission over two already-verified GGUF owners.
//!
//! This module validates metadata and tensor layout only. It does not decode
//! quantized values, allocate device memory, or execute model operations.

use crate::gguf::{self, MetadataSnapshot, MetadataValue, TensorIndex, TokenizerMetadata, VerifiedGgufFile};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt, io,
};

const PINNED_IDENTITIES: [(u64, [u8; 32]); 2] = [
    (
        54_817_524_224,
        [
            0x4c, 0x1e, 0xb2, 0xce, 0xb4, 0x91, 0x5e, 0x11, 0x92, 0xf4, 0xf3, 0x86, 0x02, 0x18, 0x97, 0xbd, 0xe5, 0x6a,
            0x97, 0xf4, 0x0a, 0x0b, 0xb7, 0x8b, 0xb8, 0x64, 0x65, 0xe0, 0xf7, 0xd2, 0xac, 0xa3,
        ],
    ),
    (
        28_800_138_432,
        [
            0x31, 0x6b, 0x46, 0xf3, 0xa2, 0xdb, 0xd6, 0x8c, 0x90, 0x0f, 0x43, 0x13, 0x6a, 0xb9, 0x44, 0x9f, 0x9d, 0xcc,
            0x37, 0x25, 0xdf, 0xd8, 0xc7, 0x94, 0x84, 0x7c, 0x20, 0x4b, 0xc1, 0x61, 0xe1, 0x13,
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
    AttnQkvGate,
    SsmBetaAlpha,
    HcAttnDownInject,
    HcFfnDownInject,
    NextnEhProj,
    NextnEnorm,
    NextnHcHeadDown,
    NextnHcHeadNorm,
    NextnHcHeadUp,
    NextnHnorm,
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

/// `count` rows of an expert matrix from row `first`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowRange {
    pub first: u64,
    pub count: u64,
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
    /// The bank built from expert weight files; while present it is what every routed expert is read from.
    expert_override: Option<VerifiedGgufFile>,
    /// The form that bank serves the routed experts in; `None` while they come from shard 0.
    expert_form: Option<ServedExpertForm>,
}

mod expert_weights;
pub use expert_weights::{
    ExpertStageCodec, ExpertStageFile, ExpertTensorFiles, ExpertWeightsReport, ServedExpertForm, TRELLIS_BLOCK_BYTES,
    TRELLIS_EXPERT_KIND, decode_trellis_block, trellis_levels, trellis_rows,
};

struct LogicalShardView<'a> {
    index: &'a TensorIndex,
    metadata: MetadataSnapshot,
}

struct ValidatedBindingView {
    topology: Qwen4ExpTopology,
    tokenizer: TokenizerMetadata,
    roles: BTreeMap<TensorRole, ResolvedTensor>,
}

struct ExpectedTensor {
    role: TensorRole,
    name: String,
    dimensions: Vec<u64>,
    shard: u8,
    kind: Option<u32>,
}

#[cfg(test)]
#[path = "../tests/qwen_artifact_binding/mod.rs"]
mod qwen_artifact_binding_tests;

#[cfg(test)]
mod whole_moe_matrix_sdet;

#[cfg(test)]
mod whole_dense_matrix_transport_tests;

#[cfg(test)]
mod qwen4_inventory_tests;

#[cfg(all(test, any(target_os = "linux", windows)))]
mod qwen4_real_shards_tests;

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

mod expert_source_bank;
pub use expert_source_bank::{
    ResidentExpertBankLease, ResidentExpertBankMember, ResidentExpertBankSpan, ResidentExpertSourceError,
    ResidentExpertSourceReport,
};

#[cfg(test)]
pub(crate) use expert_source_bank::test_resident_source_memory_admission;

pub use expert_source_bank::ProvisionalExpertSource;

mod file_expert_source;
pub use file_expert_source::{FileExpertExtent, FileExpertSourceLease};
mod routed_expert_bytes;
pub use routed_expert_bytes::routed_expert_bytes;

mod binding_topology;
mod pinned_model;
use pinned_model::PinnedModel;
mod qwen4_exp_artifact;
mod validate_owner_index_split;
pub use validate_owner_index_split::*;
mod validate_logical_views;
pub use validate_logical_views::*;
mod expected_inventory;
pub use expected_inventory::*;
mod validate_role_inventory;
pub use validate_role_inventory::*;
mod compiled_shapes;
mod plan_stream_rows;
pub use plan_stream_rows::*;
mod routed_moe_source_opening;
