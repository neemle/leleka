//! Bounded GGUF v3 header inspection; tensor payloads are never loaded into memory.

use std::{
    collections::{BTreeMap, HashSet},
    error::Error,
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::Path,
};

use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Debug)]
pub struct Summary {
    pub tensors: u64,
    pub metadata: u64,
    pub architecture: Option<String>,
    pub split_no: Option<u64>,
    pub split_count: Option<u64>,
    pub split_tensors_count: Option<u64>,
    pub data_start: u64,
    pub file_size: u64,
    pub types: BTreeMap<u32, u64>,
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: dimension zero varies fastest.
    pub dimensions: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub struct TensorIndex {
    pub summary: Summary,
    pub tensors: Vec<TensorInfo>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TokenizerMetadata {
    pub model: String,
    pub pre: String,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
    pub token_types: Option<Vec<u32>>,
    pub special_ids: BTreeMap<String, u32>,
    pub chat_template: String,
}

/// Bounded, owned values for the model metadata keys consumed by model-format
/// admission. Unknown keys continue to be skipped by the GGUF reader.
#[derive(Clone, Debug, PartialEq)]
pub enum MetadataValue {
    Unsigned(u64),
    Signed(i64),
    Boolean(bool),
    Float(f64),
    Text(String),
    BooleanArray(Vec<bool>),
    UnsignedArray(Vec<u64>),
    SignedArray(Vec<i64>),
    FloatArray(Vec<f64>),
    TextArray(Vec<String>),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MetadataSnapshot {
    pub architecture: Option<String>,
    pub split_no: Option<u64>,
    pub split_count: Option<u64>,
    pub split_tensors_count: Option<u64>,
    pub values: BTreeMap<String, MetadataValue>,
    pub tokenizer: Option<TokenizerMetadata>,
}

/// An owned GGUF file whose complete bytes matched the declared digest at open.
///
/// The private file and index stay paired across pathname replacements. This is
/// not an immutable snapshot: callers must prevent in-place writes for the whole
/// verification, indexing and reading lifetime. Size checks cannot prove that.
#[derive(Debug)]
pub struct VerifiedGgufFile {
    file: File,
    index: TensorIndex,
    artifact_sha256: [u8; 32],
    resident_source_id: Option<u64>,
    /// Views of this file are mapped writable: a driver that cannot page-lock a read-only mapping can then lock
    /// them. Only for a file this process generated and owns; nothing writes through a view.
    writable_views: bool,
    /// Tensors read from files of their own, by tensor number (`external_tensors`).
    external: BTreeMap<usize, File>,
}

const STREAM_BUFFER_BYTES: usize = 16 * 1024 * 1024;

#[cfg(test)]
thread_local! {
    static STREAM_BUFFER_TEST_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}
const FLASH_NEXT_PROFILE_KEYS: &[&str] = &[
    "qwen4exp.block_count",
    "qwen4exp.embedding_length",
    "qwen4exp.attention.head_count",
    "qwen4exp.attention.head_count_kv",
    "qwen4exp.expert_count",
    "qwen4exp.expert_used_count",
];
const QWEN4EXP_BINDING_KEYS: &[&str] = &[
    "qwen4exp.context_length",
    "qwen4exp.block_count",
    "qwen4exp.embedding_length",
    "qwen4exp.embedding_length_per_layer_input",
    "qwen4exp.attention.compress_ratios",
    "qwen4exp.full_attention_interval",
    "qwen4exp.expert_count",
    "qwen4exp.expert_used_count",
    "qwen4exp.expert_feed_forward_length",
    "qwen4exp.expert_shared_feed_forward_length",
    "qwen4exp.attention.head_count",
    "qwen4exp.attention.head_count_kv",
    "qwen4exp.attention.key_length",
    "qwen4exp.attention.value_length",
    "qwen4exp.attention.layer_norm_rms_epsilon",
    "qwen4exp.hyper_connection.count",
    "qwen4exp.hyper_connection.low_rank",
    "qwen4exp.rope.dimension_count",
    "qwen4exp.rope.dimension_sections",
    "qwen4exp.rope.freq_base",
    "qwen4exp.attention.indexer.head_count",
    "qwen4exp.attention.indexer.key_length",
    "qwen4exp.attention.indexer.top_k",
    "qwen4exp.ssm.conv_kernel",
    "qwen4exp.ssm.state_size",
    "qwen4exp.ssm.group_count",
    "qwen4exp.ssm.time_step_rank",
    "qwen4exp.ssm.inner_size",
    "qwen4exp.ple.layers",
    "qwen4exp.ple.ngram_size",
    "qwen4exp.ple.heads_per_ngram",
    "qwen4exp.ple.conv_kernel",
    "qwen4exp.ple.eos_token_id",
    "qwen4exp.ple.image_token_id",
    "qwen4exp.ple.head_offsets",
    "qwen4exp.ple.head_vocab_sizes",
    "qwen4exp.ple.layer_multipliers",
];

struct Cursor<R> {
    file: BufReader<R>,
    size: u64,
    position: u64,
}

#[cfg(test)]
mod tests;

/// Same opened source, scoped observation of its indexed length. This private
/// loan is not an immutable-file certificate; the original stable-content
/// lifetime contract still applies. Only the closed MoE adapter constructs it.
pub(crate) struct GgufSourceFence<'source> {
    source: &'source mut VerifiedGgufFile,
}

#[cfg(test)]
mod owned_read_test;

mod resident;
pub(crate) use resident::{ResidentLoadError, ResidentTensor};

mod digest_capture;
pub(crate) use digest_capture::open_expert_capture;

pub(crate) use digest_capture::open_incremental_expert_capture;

mod expert_file_source;
pub use expert_file_source::ExpertFileOwner;

mod external_tensors;
pub(crate) use external_tensors::ExternalTensor;

mod native_head_model;
pub use native_head_model::{NativeHeadGgufModel, NativeHeadTensor};

mod stream_buffer_bytes;
#[cfg(test)]
pub(crate) use stream_buffer_bytes::with_test_stream_buffer;
use stream_buffer_bytes::*;
mod parse_artifact_digest;
mod verified_gguf_file;
pub use parse_artifact_digest::*;
mod read_metadata_snapshot_with_architecture;
pub use read_metadata_snapshot_with_architecture::*;
mod open_regular;
use open_regular::*;
mod index_parse;
use index_parse::*;
mod read_index_file;
pub use read_index_file::*;
mod cursor;
mod value_width;
use value_width::*;
