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

#[derive(Debug)]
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

#[derive(Debug)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: dimension zero varies fastest.
    pub dimensions: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug)]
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
}

const STREAM_BUFFER_BYTES: usize = 16 * 1024 * 1024;

#[cfg(test)]
thread_local! {
    static STREAM_BUFFER_TEST_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

// Production always uses `STREAM_BUFFER_BYTES`. Tests may shrink the span
// stream buffer on their own thread to exercise multi-chunk behaviour with
// small fixtures (see `with_test_stream_buffer`).
#[cfg(test)]
fn stream_buffer_bytes() -> usize {
    STREAM_BUFFER_TEST_OVERRIDE.with(|cell| cell.get().unwrap_or(STREAM_BUFFER_BYTES))
}

#[cfg(not(test))]
const fn stream_buffer_bytes() -> usize {
    STREAM_BUFFER_BYTES
}

/// Test seam: run `body` with `stream_tensor` buffering spans in `bytes`-sized
/// chunks (1..=16 MiB) on this thread only; restored even on panic.
#[cfg(test)]
pub(crate) fn with_test_stream_buffer<T>(bytes: usize, body: impl FnOnce() -> T) -> T {
    assert!(bytes > 0 && bytes <= STREAM_BUFFER_BYTES);
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            STREAM_BUFFER_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(STREAM_BUFFER_TEST_OVERRIDE.with(|cell| cell.replace(Some(bytes))));
    body()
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

impl VerifiedGgufFile {
    /// Verify `sha256:<64 hex digits>` and strictly index the same opened file.
    /// The opened file's contents must remain stable until this handle is dropped.
    pub fn open(path: &Path, expected_digest: &str) -> Result<Self> {
        let expected = parse_artifact_digest(expected_digest)?;
        // Refuse an ordinary nonregular path before opening it (notably FIFOs).
        // The opened-file check below is authoritative for the accepted source.
        if !std::fs::metadata(path)?.is_file() {
            return Err("GGUF source must be a regular file".into());
        }
        let mut file = File::open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err("GGUF source must be a regular file".into());
        }
        let size = metadata.len();
        let identity = crate::verify_stamp::FileIdentity::of(&metadata);
        let stamps = crate::verify_stamp::global();
        // A stamp skips the hash only for this very file in this very state, keyed by the pinned digest.
        let trusted = matches!((stamps, identity.as_ref()), (Some(s), Some(id)) if s.trusts("gguf", &expected, id));
        let actual: [u8; 32] = if trusted {
            expected
        } else {
            sha256_pipelined(&file, size)?
        };
        if actual != expected {
            return Err("GGUF artifact SHA256 mismatch".into());
        }
        if file.metadata()?.len() != size {
            return Err("GGUF source size changed during verification".into());
        }
        if !trusted
            && let (Some(stamps), Some(before)) = (stamps, identity)
            && crate::verify_stamp::FileIdentity::of(&file.metadata()?) == Some(before)
        {
            // Only a file that did not change while it was hashed can vouch for itself next time.
            let _ = stamps.record("gguf", &expected, &before);
        }
        let index = read_index_file(&mut file, size, true)?;
        if file.metadata()?.len() != size {
            return Err("GGUF source size changed during indexing".into());
        }
        Ok(Self {
            file,
            index,
            artifact_sha256: actual,
            resident_source_id: None,
        })
    }

    pub fn index(&self) -> &TensorIndex {
        &self.index
    }

    /// A duplicate of the retained descriptor (same open file, not a path
    /// reopen) for positional reads. `pread` neither uses nor moves the shared
    /// cursor. The indexed size is observed first, as for every stream.
    pub fn duplicate_descriptor(&self) -> Result<File> {
        self.check_size()?;
        Ok(self.file.try_clone()?)
    }

    /// Digest verified when opening, not a promise of later source immutability.
    pub fn artifact_sha256(&self) -> [u8; 32] {
        self.artifact_sha256
    }

    /// Parse the bounded model/tokenizer metadata through the already verified
    /// descriptor. The path is never reopened and the indexed file size is
    /// checked on both sides of the snapshot.
    #[cfg(test)]
    pub(crate) fn metadata_snapshot(&mut self) -> Result<MetadataSnapshot> {
        self.check_size()?;
        let snapshot = read_metadata_snapshot(
            &mut self.file,
            self.index.summary.file_size,
            Some(QWEN4EXP_BINDING_KEYS),
            true,
        )?;
        self.check_size()?;
        Ok(snapshot)
    }

    /// Parse only split metadata for the model binder's early admission phase.
    /// Profile and tokenizer fields are skipped so their errors cannot precede
    /// rejection of an invalid shard split.
    pub(crate) fn split_snapshot(&mut self) -> Result<MetadataSnapshot> {
        self.check_size()?;
        let snapshot = read_split_metadata_snapshot(&mut self.file, self.index.summary.file_size)?;
        self.check_size()?;
        Ok(snapshot)
    }

    /// Parse only Qwen profile fields, deferring tokenizer work so the model
    /// binder can preserve profile-before-tokenizer error precedence.
    pub(crate) fn profile_snapshot(&mut self) -> Result<MetadataSnapshot> {
        self.check_size()?;
        let snapshot = read_metadata_snapshot(
            &mut self.file,
            self.index.summary.file_size,
            Some(QWEN4EXP_BINDING_KEYS),
            false,
        )?;
        self.check_size()?;
        Ok(snapshot)
    }

    pub(crate) fn tokenizer_snapshot(&mut self) -> Result<Option<TokenizerMetadata>> {
        self.check_size()?;
        let snapshot =
            read_metadata_snapshot(&mut self.file, self.index.summary.file_size, None, true)?;
        self.check_size()?;
        Ok(snapshot.tokenizer)
    }

    /// Stream an exact byte range within an indexed tensor through a buffer of
    /// at most 16 MiB. The consumer may return an I/O error to abort the stream.
    /// No pathname is reopened; all range checks precede the first callback.
    pub fn stream_tensor(
        &mut self,
        tensor_number: usize,
        offset: u64,
        bytes: u64,
        consume: impl FnMut(&[u8]) -> std::io::Result<()>,
    ) -> Result<()> {
        let tensor = self
            .index
            .tensors
            .get(tensor_number)
            .ok_or("GGUF tensor index is out of bounds")?;
        if tensor.bytes == 0
            || offset
                .checked_add(bytes)
                .is_none_or(|end| end > tensor.bytes)
        {
            return Err("GGUF tensor byte range is out of bounds".into());
        }
        let absolute = self
            .index
            .summary
            .data_start
            .checked_add(tensor.offset)
            .and_then(|start| start.checked_add(offset))
            .ok_or("GGUF tensor offset overflow")?;
        if absolute
            .checked_add(bytes)
            .is_none_or(|end| end > self.index.summary.file_size)
        {
            return Err("GGUF tensor exceeds indexed file".into());
        }
        self.check_size()?;
        // Cached descriptor validation admits an empty span. Preserve both
        // same-FD size checks without moving the retained reader's cursor.
        if bytes != 0 {
            stream_file_span(&mut self.file, absolute, bytes, consume)?;
        }
        self.check_size()
    }

    /// Closed owned-span transport. The caller has fallibly allocated and
    /// initialized this exact final owner; no stream scratch or append copy.
    /// Same opened FD, indexed bounds and original pre/post size observations.
    pub(crate) fn read_tensor_owned(
        &mut self,
        tensor_number: usize,
        offset: u64,
        mut bytes: Box<[u8]>,
    ) -> Result<Box<[u8]>> {
        self.read_tensor_into(tensor_number, offset, &mut bytes)?;
        Ok(bytes)
    }
    /// `read_tensor_owned` into caller-owned storage (the huge-page bank buffers of `huge_pages`): the same
    /// FD, indexed bounds and pre/post size observations; every byte of `bytes` is written on success.
    pub(crate) fn read_tensor_into(
        &mut self,
        tensor_number: usize,
        offset: u64,
        bytes: &mut [u8],
    ) -> Result<()> {
        let length = u64::try_from(bytes.len())?;
        let tensor = self
            .index
            .tensors
            .get(tensor_number)
            .ok_or("GGUF tensor index is out of bounds")?;
        if tensor.bytes == 0
            || offset
                .checked_add(length)
                .is_none_or(|end| end > tensor.bytes)
        {
            return Err("GGUF tensor byte range is out of bounds".into());
        }
        let absolute = self
            .index
            .summary
            .data_start
            .checked_add(tensor.offset)
            .and_then(|start| start.checked_add(offset))
            .ok_or("GGUF tensor offset overflow")?;
        if absolute
            .checked_add(length)
            .is_none_or(|end| end > self.index.summary.file_size)
        {
            return Err("GGUF tensor exceeds indexed file".into());
        }
        self.check_size()?;
        // Original empty stream does not seek or invoke a consumer.
        if length != 0 {
            read_file_span_into(&mut self.file, absolute, bytes)?;
        }
        self.check_size()?;
        Ok(())
    }

    /// Hash the complete indexed tensor without allocating its full payload.
    pub fn tensor_sha256(&mut self, tensor_number: usize) -> Result<[u8; 32]> {
        let bytes = self
            .index
            .tensors
            .get(tensor_number)
            .ok_or("GGUF tensor index is out of bounds")?
            .bytes;
        let mut digest = Sha256::new();
        self.stream_tensor(tensor_number, 0, bytes, |chunk| {
            digest.update(chunk);
            Ok(())
        })?;
        Ok(digest.finalize().into())
    }

    fn check_size(&self) -> Result<()> {
        if self.file.metadata()?.len() != self.index.summary.file_size {
            return Err("GGUF source size changed after verification".into());
        }
        Ok(())
    }
}

fn parse_artifact_digest(value: &str) -> Result<[u8; 32]> {
    let hex = value
        .strip_prefix("sha256:")
        .ok_or("invalid GGUF artifact digest")?;
    if hex.len() != 64 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("invalid GGUF artifact digest".into());
    }
    let mut digest = [0u8; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[index * 2..index * 2 + 2], 16)?;
    }
    Ok(digest)
}

/// SHA-256 of the first `size` bytes, hashing while a reader thread keeps the next chunks coming.
fn sha256_pipelined(file: &File, size: u64) -> Result<[u8; 32]> {
    crate::readahead::with_read_ahead(file, 0, size, 1, |mut receivers| -> Result<[u8; 32]> {
        let receiver = receivers.remove(0);
        let mut digest = Sha256::new();
        let mut total = 0u64;
        for item in receiver {
            let chunk = item?;
            digest.update(&chunk[..]);
            total += chunk.len() as u64;
        }
        if total != size {
            return Err("GGUF source ended early during verification".into());
        }
        Ok(digest.finalize().into())
    })
}

fn stream_file_span(
    file: &mut File,
    absolute: u64,
    bytes: u64,
    mut consume: impl FnMut(&[u8]) -> std::io::Result<()>,
) -> Result<()> {
    file.seek(SeekFrom::Start(absolute))?;
    let length = bytes.min(stream_buffer_bytes() as u64) as usize;
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(length)?;
    buffer.resize(length, 0);
    let mut remaining = bytes;
    while remaining > 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..count])?;
        consume(&buffer[..count])?;
        remaining -= count as u64;
    }
    Ok(())
}

// The owner is already initialized and exclusively held. Reads preserve the
// original seek followed by <=16MiB read_exact request order, including tails.
#[cfg_attr(not(test), allow(dead_code))]
fn read_file_span_owned(file: &mut File, absolute: u64, mut bytes: Box<[u8]>) -> Result<Box<[u8]>> {
    read_file_span_into(file, absolute, &mut bytes)?;
    Ok(bytes)
}
fn read_file_span_into(file: &mut File, absolute: u64, bytes: &mut [u8]) -> Result<()> {
    // A large span (a routed-expert tensor of hundreds of MB) is read in big blocks on several threads, so the
    // device sees a deep queue; the bytes and the failure modes are the same (`bulk_read`). Positional reads leave the
    // cursor alone, and every caller seeks before it reads. `LELEKA_LOAD_READ=legacy` keeps the sequential loop below.
    #[cfg(target_os = "linux")]
    if bytes.len() as u64 >= crate::bulk_read::MIN_PARALLEL_BYTES
        && std::env::var("LELEKA_LOAD_READ").as_deref() != Ok("legacy")
    {
        crate::bulk_read::read_into(file, absolute, bytes, crate::bulk_read::Plan::from_env())?;
        return Ok(());
    }
    file.seek(SeekFrom::Start(absolute))?;
    for chunk in bytes.chunks_mut(STREAM_BUFFER_BYTES) {
        file.read_exact(chunk)?;
    }
    Ok(())
}

/// Metadata admission for the specialised engine, before expensive preparation.
/// Mirrors artifact/gguf_reader.hpp::Qwen4ExpGuard; this does not inspect tensor values.
pub fn check_flash_next_profile(path: &Path) -> Result<()> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    read_index_file(&mut file, size, false)?;
    let snapshot = read_metadata_snapshot(&mut file, size, Some(FLASH_NEXT_PROFILE_KEYS), false)?;
    validate_flash_next_profile(&snapshot)
}

fn validate_flash_next_profile(snapshot: &MetadataSnapshot) -> Result<()> {
    if snapshot.architecture.as_deref() != Some("qwen4exp") {
        return Err("runtime_profile requires general.architecture=qwen4exp".into());
    }
    let required = [
        ("qwen4exp.block_count", Some(48)),
        ("qwen4exp.embedding_length", Some(2560)),
        ("qwen4exp.attention.head_count", Some(24)),
        ("qwen4exp.attention.head_count_kv", Some(2)),
        ("qwen4exp.expert_count", None),
        ("qwen4exp.expert_used_count", None),
    ];
    let mut values = BTreeMap::new();
    for (key, expected) in required {
        let value = match snapshot.values.get(key) {
            Some(MetadataValue::Unsigned(value)) => u32::try_from(*value).map_err(|_| {
                format!("runtime_profile: {key} must be a nonnegative 32-bit integer")
            })?,
            Some(MetadataValue::Signed(value)) => u32::try_from(*value).map_err(|_| {
                format!("runtime_profile: {key} must be a nonnegative 32-bit integer")
            })?,
            None => return Err(format!("runtime_profile: missing {key}").into()),
            _ => return Err(format!("runtime_profile: {key} must be an integer").into()),
        };
        values.insert(key, value);
        if value == 0 || value > i32::MAX as u32 {
            return Err(format!("runtime_profile: {key} must be in 1..2147483647").into());
        }
        if let Some(expected) = expected
            && value != expected
        {
            return Err(format!("runtime_profile: {key}={value}, expected {expected}").into());
        }
    }
    if values["qwen4exp.expert_used_count"] > values["qwen4exp.expert_count"] {
        return Err(
            "runtime_profile: qwen4exp.expert_used_count exceeds qwen4exp.expert_count".into(),
        );
    }
    Ok(())
}

/// Every metadata key/value of a GGUF file, in file order, bounded like the other readers (1M entries, 1 MiB
/// strings, 1M-element arrays, 512 MiB of array text). Duplicate keys and nested arrays are refused, and so is a
/// string that is not valid UTF-8 (`tools/gguf_reader.py` replaces bad bytes instead). Tensor payloads are never read.
pub fn metadata_entries(path: &Path) -> Result<Vec<(String, MetadataValue)>> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    read_index_file(&mut file, size, false)?;
    file.seek(SeekFrom::Start(0))?;
    let mut cursor = Cursor::new(&mut file, size);
    cursor.skip(16)?; // magic, version, tensor count
    let count = cursor.u64()?;
    if count > 1_000_000 {
        return Err("unreasonable GGUF header count".into());
    }
    let mut seen = HashSet::new();
    let mut entries = Vec::new();
    for _ in 0..count {
        let key = cursor.string()?;
        if !seen.insert(key.clone()) {
            return Err(format!("duplicate GGUF metadata key: {key}").into());
        }
        let kind = cursor.u32()?;
        entries.push((key, cursor.metadata_value(kind)?));
    }
    Ok(entries)
}

/// Read only tokenizer fields after the complete GGUF header has passed inspection.
pub fn tokenizer_metadata(path: &Path) -> Result<TokenizerMetadata> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    read_index_file(&mut file, size, false)?;
    validate_tokenizer_metadata(
        read_metadata_snapshot(&mut file, size, None, true)?
            .tokenizer
            .ok_or("GGUF is missing required tokenizer metadata")?,
    )
}

fn read_metadata_snapshot(
    file: &mut File,
    size: u64,
    qwen_keys: Option<&[&str]>,
    parse_tokenizer: bool,
) -> Result<MetadataSnapshot> {
    read_metadata_snapshot_with_architecture(file, size, qwen_keys, parse_tokenizer, true)
}

fn read_split_metadata_snapshot(file: &mut File, size: u64) -> Result<MetadataSnapshot> {
    read_metadata_snapshot_with_architecture(file, size, None, false, false)
}

fn read_metadata_snapshot_with_architecture(
    file: &mut File,
    size: u64,
    qwen_keys: Option<&[&str]>,
    parse_tokenizer: bool,
    parse_architecture: bool,
) -> Result<MetadataSnapshot> {
    file.seek(SeekFrom::Start(0))?;
    let mut cursor = Cursor::new(file, size);
    cursor.skip(16)?; // magic, version, tensor count
    let count = cursor.u64()?;
    if count > 1_000_000 {
        return Err("unreasonable GGUF header count".into());
    }
    let mut architecture = None;
    let mut split_no = None;
    let mut split_count = None;
    let mut split_tensors_count = None;
    let mut model = None;
    let mut pre = None;
    let mut tokens = None;
    let mut merges = None;
    let mut token_types = None;
    let mut special_ids = BTreeMap::new();
    let mut chat_template = None;
    let mut values = BTreeMap::new();
    let mut seen = HashSet::new();
    for _ in 0..count {
        let key = cursor.string()?;
        if !seen.insert(key.clone()) {
            return Err(format!("duplicate GGUF metadata key: {key}").into());
        }
        let kind = cursor.u32()?;
        match key.as_str() {
            "general.architecture" if parse_architecture && kind == 8 => {
                architecture = Some(cursor.string()?)
            }
            "split.no" if kind == 2 => split_no = Some(u64::from(cursor.u16()?)),
            "split.count" if kind == 2 => split_count = Some(u64::from(cursor.u16()?)),
            "split.tensors.count" if kind == 5 => {
                split_tensors_count = Some(u64::from(cursor.u32()?))
            }
            "split.no" | "split.count" | "split.tensors.count" => {
                return Err("GGUF split metadata has an invalid integer type".into());
            }
            "tokenizer.ggml.model" if parse_tokenizer && kind == 8 => {
                model = Some(cursor.string()?)
            }
            "tokenizer.ggml.pre" if parse_tokenizer && kind == 8 => pre = Some(cursor.string()?),
            "tokenizer.ggml.tokens" if parse_tokenizer => tokens = Some(cursor.string_array(kind)?),
            "tokenizer.ggml.merges" if parse_tokenizer => merges = Some(cursor.string_array(kind)?),
            "tokenizer.ggml.token_type" if parse_tokenizer => {
                token_types = Some(cursor.integer_array(kind)?)
            }
            "tokenizer.chat_template" if parse_tokenizer && kind == 8 => {
                chat_template = Some(cursor.string()?)
            }
            _ if parse_tokenizer
                && key.starts_with("tokenizer.ggml.")
                && key.ends_with("_token_id") =>
            {
                special_ids.insert(key, cursor.integer(kind)?);
            }
            _ if qwen_keys.is_some_and(|keys| keys.contains(&key.as_str())) => {
                values.insert(key, cursor.metadata_value(kind)?);
            }
            _ => cursor.skip_value(kind)?,
        }
    }
    let tokenizer = match (model, tokens, merges, chat_template) {
        (Some(model), Some(tokens), Some(merges), Some(chat_template)) => Some(TokenizerMetadata {
            model,
            pre: pre.unwrap_or_else(|| "qwen35".to_owned()),
            tokens,
            merges,
            token_types,
            special_ids,
            chat_template,
        }),
        _ => None,
    };
    Ok(MetadataSnapshot {
        architecture,
        split_no,
        split_count,
        split_tensors_count,
        values,
        tokenizer,
    })
}

pub(crate) fn validate_tokenizer_metadata(
    tokenizer: TokenizerMetadata,
) -> Result<TokenizerMetadata> {
    let TokenizerMetadata {
        model,
        pre,
        tokens,
        merges,
        token_types,
        special_ids,
        chat_template,
    } = tokenizer;
    if model != "gpt2" || pre != "qwen35" {
        return Err("only the qwen35 byte-level BPE tokenizer is supported".into());
    }
    if tokens.is_empty() || chat_template.is_empty() {
        return Err("GGUF tokenizer has an empty vocabulary or chat template".into());
    }
    if token_types
        .as_ref()
        .is_some_and(|types| types.len() != tokens.len())
    {
        return Err("token_type length differs from vocabulary length".into());
    }
    let vocab: HashSet<&str> = tokens.iter().map(String::as_str).collect();
    if vocab.len() != tokens.len() {
        return Err("GGUF tokenizer has duplicate vocabulary entries".into());
    }
    let mut seen_merges = HashSet::new();
    for merge in &merges {
        let Some((left, right)) = merge.split_once(' ') else {
            return Err("GGUF BPE merge is not a pair".into());
        };
        if left.is_empty()
            || right.is_empty()
            || right.contains(' ')
            || !vocab.contains(left)
            || !vocab.contains(right)
            || !seen_merges.insert(merge)
        {
            return Err("GGUF BPE merge is invalid or duplicated".into());
        }
    }
    for &id in special_ids.values() {
        if id as usize >= tokens.len() {
            return Err("special token ID exceeds vocabulary".into());
        }
    }
    Ok(TokenizerMetadata {
        model,
        pre,
        tokens,
        merges,
        token_types,
        special_ids,
        chat_template,
    })
}

pub fn inspect(path: &Path) -> Result<Summary> {
    Ok(read_index(path, false)?.summary)
}

/// Locate each supported tensor payload without reading the tensor into RAM.
/// Types and byte lengths follow the pinned Strata GGUF reader geometry.
pub fn tensor_index(path: &Path) -> Result<TensorIndex> {
    read_index(path, true)
}

/// Hash one indexed tensor with a fixed-size buffer. The caller must keep the
/// verified source file stable between indexing and reading.
pub fn tensor_sha256(path: &Path, index: &TensorIndex, tensor_number: usize) -> Result<[u8; 32]> {
    let tensor = index
        .tensors
        .get(tensor_number)
        .ok_or("GGUF tensor index is out of bounds")?;
    if tensor.bytes == 0 {
        return Err("GGUF tensor index lacks verified byte geometry".into());
    }
    let absolute = index
        .summary
        .data_start
        .checked_add(tensor.offset)
        .ok_or("GGUF tensor offset overflow")?;
    if absolute
        .checked_add(tensor.bytes)
        .is_none_or(|end| end > index.summary.file_size)
    {
        return Err("GGUF tensor exceeds indexed file".into());
    }
    let mut file = File::open(path)?;
    if file.metadata()?.len() != index.summary.file_size {
        return Err("GGUF source size changed after indexing".into());
    }
    file.seek(SeekFrom::Start(absolute))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    let mut remaining = tensor.bytes;
    while remaining > 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..count])?;
        digest.update(&buffer[..count]);
        remaining -= count as u64;
    }
    Ok(digest.finalize().into())
}

fn read_index(path: &Path, strict: bool) -> Result<TensorIndex> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    read_index_file(&mut file, size, strict)
}

fn read_index_file(file: &mut File, size: u64, strict: bool) -> Result<TensorIndex> {
    file.seek(SeekFrom::Start(0))?;
    let mut cursor = Cursor::new(file, size);
    if cursor.take(4)? != b"GGUF" {
        return Err("not a GGUF file".into());
    }
    if cursor.u32()? != 3 {
        return Err("only GGUF v3 is supported".into());
    }
    let tensors = cursor.u64()?;
    let metadata = cursor.u64()?;
    if tensors > 1_000_000 || metadata > 1_000_000 {
        return Err("unreasonable GGUF header count".into());
    }
    let mut architecture = None;
    let mut split_no = None;
    let mut split_count = None;
    let mut split_tensors_count = None;
    let mut alignment = 32u64;
    let mut keys = HashSet::new();
    for _ in 0..metadata {
        let key = cursor.string()?;
        if !keys.insert(key.clone()) {
            return Err(format!("duplicate GGUF metadata key: {key}").into());
        }
        let kind = cursor.u32()?;
        match (key.as_str(), kind) {
            ("general.architecture", 8) => architecture = Some(cursor.string()?),
            ("general.alignment", 4) => alignment = u64::from(cursor.u32()?),
            ("general.alignment", _) => {
                // tools/gguf_reader.py accepts any integer width; llama.cpp and the C++ engine read a uint32.
                // Silently keeping the default would place the data section at the wrong byte.
                return Err("general.alignment must be a uint32".into());
            }
            ("split.no", 2) => split_no = Some(u64::from(cursor.u16()?)),
            ("split.count", 2) => split_count = Some(u64::from(cursor.u16()?)),
            ("split.tensors.count", 5) => {
                let count = cursor.u32()?;
                if count > i32::MAX as u32 {
                    return Err("negative GGUF split tensor count".into());
                }
                split_tensors_count = Some(u64::from(count));
            }
            ("split.no" | "split.count" | "split.tensors.count", _) => {
                return Err("GGUF split metadata has an invalid integer type".into());
            }
            _ => cursor.skip_value(kind)?,
        }
    }
    if !alignment.is_power_of_two() || alignment > 4096 {
        return Err("invalid GGUF alignment".into());
    }
    let mut types = BTreeMap::new();
    let mut names = HashSet::new();
    let mut tensor_index = Vec::with_capacity(tensors as usize);
    for _ in 0..tensors {
        let name = cursor.string()?;
        if !names.insert(name.clone()) {
            return Err("duplicate GGUF tensor name".into());
        }
        let dimensions = cursor.u32()?;
        if !(1..=8).contains(&dimensions) {
            return Err("invalid GGUF tensor dimensions".into());
        }
        let mut shape = Vec::with_capacity(dimensions as usize);
        for _ in 0..dimensions {
            let dim = cursor.u64()?;
            if dim == 0 {
                return Err("zero GGUF tensor dimension".into());
            }
            shape.push(dim);
        }
        let kind = cursor.u32()?;
        let offset = cursor.u64()?;
        *types.entry(kind).or_insert(0) += 1;
        tensor_index.push(TensorInfo {
            name,
            dimensions: shape,
            kind,
            offset,
            bytes: 0,
        });
    }
    let header_end = cursor.position()?;
    let data_start = header_end
        .checked_add(alignment - 1)
        .ok_or("GGUF header offset overflow")?
        / alignment
        * alignment;
    if data_start > size {
        return Err("GGUF data section is truncated".into());
    }
    for tensor in &tensor_index {
        if tensor.offset % alignment != 0
            || data_start
                .checked_add(tensor.offset)
                .is_none_or(|start| start >= size)
        {
            return Err("GGUF tensor offset is out of bounds or unaligned".into());
        }
    }
    if strict {
        let mut positions = (0..tensor_index.len()).collect::<Vec<_>>();
        if positions.is_empty() {
            return Err("GGUF has no tensors to index".into());
        }
        positions.sort_unstable_by_key(|&index| tensor_index[index].offset);
        if tensor_index[positions[0]].offset != 0 {
            return Err("GGUF first tensor does not start at data offset zero".into());
        }
        for (at, &index) in positions.iter().enumerate() {
            let tensor = &tensor_index[index];
            let (block_elements, block_bytes) = block_geometry(tensor.kind)
                .ok_or_else(|| format!("unsupported GGUF tensor type {}", tensor.kind))?;
            let elements = tensor
                .dimensions
                .iter()
                .try_fold(1u64, |product, dim| product.checked_mul(*dim))
                .ok_or("GGUF tensor element count overflow")?;
            if tensor.dimensions[0] % block_elements != 0 {
                return Err(format!("{}: tensor row is not block aligned", tensor.name).into());
            }
            let bytes = elements
                .checked_div(block_elements)
                .and_then(|blocks| blocks.checked_mul(block_bytes))
                .ok_or("GGUF tensor byte count overflow")?;
            let end = tensor
                .offset
                .checked_add(bytes)
                .ok_or("GGUF tensor end overflow")?;
            let next = positions
                .get(at + 1)
                .map(|&next| tensor_index[next].offset)
                .unwrap_or(size - data_start);
            if end > next || next - end >= alignment {
                return Err(format!(
                    "{}: tensor bytes overlap or have an invalid gap",
                    tensor.name
                )
                .into());
            }
            tensor_index[index].bytes = bytes;
        }
    }
    if let (Some(no), Some(count)) = (split_no, split_count)
        && (count == 0 || no >= count)
    {
        return Err("invalid GGUF split metadata".into());
    }
    let summary = Summary {
        tensors,
        metadata,
        architecture,
        split_no,
        split_count,
        split_tensors_count,
        data_start,
        file_size: size,
        types,
    };
    Ok(TensorIndex {
        summary,
        tensors: tensor_index,
    })
}

pub fn block_geometry(kind: u32) -> Option<(u64, u64)> {
    // Mirrors engine/strata/include/strata/artifact/gguf_reader.hpp at the
    // upstream commit recorded in docs/upstream.md, plus the kinds
    // engine/strata/tools/gguf_reader.py BLOCK_GEOMETRY knows beyond it (Q8_K 15,
    // IQ1_S 19, F64 28, MXFP4 39, NVFP4 40). Geometry is only a byte count: a
    // consumer that cannot decode a kind still refuses it at use. Differential:
    // control-plane/tests/gguf_header_differential.rs.
    Some(match kind {
        0 => (1, 4),
        1 | 30 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 | 21 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        20 => (32, 18),
        22 => (256, 82),
        23 => (256, 136),
        24 => (1, 1),
        28 => (1, 8),
        29 => (256, 56),
        39 => (32, 17),
        40 => (64, 36),
        42 => (64, 18),
        // APR trellis types (gguf_reader.hpp 143 to 146, gguf_reader.py BLOCK_GEOMETRY): 128 values per block,
        // PTQ1_0 28 bytes, TQ2_T 34, TQK6 26, TQK7 30
        143 => (128, 28),
        144 => (128, 34),
        145 => (128, 26),
        146 => (128, 30),
        _ => return None,
    })
}

struct Cursor<R> {
    file: BufReader<R>,
    size: u64,
    position: u64,
}

impl<R: Read + Seek> Cursor<R> {
    // Both parser entrypoints have already sought the same descriptor to zero.
    fn new(file: R, size: u64) -> Self {
        Self {
            file: BufReader::with_capacity(STREAM_BUFFER_BYTES, file),
            size,
            position: 0,
        }
    }

    #[cfg(test)]
    fn with_test_capacity(file: R, size: u64, capacity: usize) -> Self {
        assert!(capacity > 0 && capacity <= STREAM_BUFFER_BYTES);
        Self {
            file: BufReader::with_capacity(capacity, file),
            size,
            position: 0,
        }
    }

    fn position(&mut self) -> Result<u64> {
        Ok(self.position)
    }

    fn skip(&mut self, bytes: u64) -> Result<()> {
        let end = self
            .position()?
            .checked_add(bytes)
            .ok_or("GGUF offset overflow")?;
        if end > self.size {
            return Err("truncated GGUF header".into());
        }
        if bytes <= self.file.buffer().len() as u64 {
            self.file.consume(bytes as usize);
        } else {
            self.file.seek(SeekFrom::Start(end))?;
        }
        self.position = end;
        Ok(())
    }

    fn take(&mut self, size: usize) -> Result<Vec<u8>> {
        let end = self
            .position()?
            .checked_add(size as u64)
            .filter(|end| *end <= self.size)
            .ok_or("truncated GGUF header")?;
        let mut data = Vec::new();
        data.try_reserve_exact(size)?;
        data.resize(size, 0);
        self.file.read_exact(&mut data)?;
        self.position = end;
        Ok(data)
    }

    fn u16(&mut self) -> Result<u16> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn string(&mut self) -> Result<String> {
        let size = self.u64()?;
        if size > 1_048_576 {
            return Err("GGUF header string is too large".into());
        }
        Ok(String::from_utf8(self.take(size as usize)?)?)
    }

    fn string_array(&mut self, kind: u32) -> Result<Vec<String>> {
        if kind != 9 || self.u32()? != 8 {
            return Err("expected a GGUF string array".into());
        }
        let count = self.u64()?;
        if count > 1_000_000 {
            return Err("unreasonable GGUF tokenizer array count".into());
        }
        let mut total = 0u64;
        let mut values = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let value = self.string()?;
            total = total
                .checked_add(value.len() as u64)
                .ok_or("GGUF tokenizer array size overflow")?;
            if total > 512 * 1024 * 1024 {
                return Err("GGUF tokenizer array exceeds 512 MiB".into());
            }
            values.push(value);
        }
        Ok(values)
    }

    fn integer_array(&mut self, kind: u32) -> Result<Vec<u32>> {
        if kind != 9 {
            return Err("expected a GGUF integer array".into());
        }
        let element = self.u32()?;
        let count = self.u64()?;
        if count > 1_000_000 {
            return Err("unreasonable GGUF tokenizer array count".into());
        }
        let mut values = Vec::with_capacity(count as usize);
        for _ in 0..count {
            values.push(self.integer(element)?);
        }
        Ok(values)
    }

    fn integer(&mut self, kind: u32) -> Result<u32> {
        match kind {
            0 | 7 => Ok(u32::from(self.u8()?)),
            1 => u32::try_from(self.u8()? as i8).map_err(Into::into),
            2 => Ok(u32::from(self.u16()?)),
            3 => u32::try_from(self.u16()? as i16).map_err(Into::into),
            4 => self.u32(),
            5 => u32::try_from(self.u32()? as i32).map_err(Into::into),
            10 => u32::try_from(self.u64()?).map_err(Into::into),
            11 => u32::try_from(self.u64()? as i64).map_err(Into::into),
            _ => Err(format!("GGUF metadata type {kind} is not an integer").into()),
        }
    }

    fn metadata_value(&mut self, kind: u32) -> Result<MetadataValue> {
        Ok(match kind {
            0 => MetadataValue::Unsigned(u64::from(self.u8()?)),
            7 => MetadataValue::Boolean(self.u8()? != 0),
            1 => MetadataValue::Signed(i64::from(self.u8()? as i8)),
            2 => MetadataValue::Unsigned(u64::from(self.u16()?)),
            3 => MetadataValue::Signed(i64::from(self.u16()? as i16)),
            4 => MetadataValue::Unsigned(u64::from(self.u32()?)),
            5 => MetadataValue::Signed(i64::from(self.u32()? as i32)),
            6 => MetadataValue::Float(f64::from(f32::from_bits(self.u32()?))),
            8 => MetadataValue::Text(self.string()?),
            9 => self.metadata_array()?,
            10 => MetadataValue::Unsigned(self.u64()?),
            11 => MetadataValue::Signed(self.u64()? as i64),
            12 => MetadataValue::Float(f64::from_bits(self.u64()?)),
            _ => return Err(format!("unknown GGUF metadata type {kind}").into()),
        })
    }

    fn metadata_array(&mut self) -> Result<MetadataValue> {
        let element = self.u32()?;
        let count = self.u64()?;
        if count > 1_000_000 {
            return Err("unreasonable GGUF metadata array count".into());
        }
        let capacity = count as usize;
        match element {
            7 => {
                let mut values = Vec::with_capacity(capacity);
                for _ in 0..count {
                    values.push(self.u8()? != 0);
                }
                Ok(MetadataValue::BooleanArray(values))
            }
            0 | 2 | 4 | 10 => {
                let mut values = Vec::with_capacity(capacity);
                for _ in 0..count {
                    values.push(match element {
                        0 => u64::from(self.u8()?),
                        2 => u64::from(self.u16()?),
                        4 => u64::from(self.u32()?),
                        10 => self.u64()?,
                        _ => unreachable!(),
                    });
                }
                Ok(MetadataValue::UnsignedArray(values))
            }
            1 | 3 | 5 | 11 => {
                let mut values = Vec::with_capacity(capacity);
                for _ in 0..count {
                    values.push(match element {
                        1 => i64::from(self.u8()? as i8),
                        3 => i64::from(self.u16()? as i16),
                        5 => i64::from(self.u32()? as i32),
                        11 => self.u64()? as i64,
                        _ => unreachable!(),
                    });
                }
                Ok(MetadataValue::SignedArray(values))
            }
            6 | 12 => {
                let mut values = Vec::with_capacity(capacity);
                for _ in 0..count {
                    values.push(if element == 6 {
                        f64::from(f32::from_bits(self.u32()?))
                    } else {
                        f64::from_bits(self.u64()?)
                    });
                }
                Ok(MetadataValue::FloatArray(values))
            }
            8 => {
                let mut total = 0u64;
                let mut values = Vec::with_capacity(capacity);
                for _ in 0..count {
                    let value = self.string()?;
                    total = total
                        .checked_add(value.len() as u64)
                        .ok_or("GGUF metadata array size overflow")?;
                    if total > 512 * 1024 * 1024 {
                        return Err("GGUF metadata string array exceeds 512 MiB".into());
                    }
                    values.push(value);
                }
                Ok(MetadataValue::TextArray(values))
            }
            9 => Err("nested GGUF arrays are unsupported".into()),
            _ => Err(format!("invalid GGUF metadata array element type {element}").into()),
        }
    }

    fn skip_value(&mut self, kind: u32) -> Result<()> {
        match kind {
            0 | 1 | 7 => self.skip(1),
            2 | 3 => self.skip(2),
            4..=6 => self.skip(4),
            8 => {
                let size = self.u64()?;
                self.skip(size)
            }
            9 => {
                let element = self.u32()?;
                let count = self.u64()?;
                match element {
                    8 => {
                        if count > 10_000_000 {
                            return Err("unreasonable GGUF string array count".into());
                        }
                        for _ in 0..count {
                            let size = self.u64()?;
                            self.skip(size)?;
                        }
                        Ok(())
                    }
                    9 => Err("nested GGUF arrays are unsupported".into()),
                    _ => self.skip(
                        count
                            .checked_mul(value_width(element)?)
                            .ok_or("GGUF array size overflow")?,
                    ),
                }
            }
            10..=12 => self.skip(8),
            _ => Err(format!("unknown GGUF metadata type {kind}").into()),
        }
    }
}

fn value_width(kind: u32) -> Result<u64> {
    match kind {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => Err(format!("invalid GGUF array element type {kind}").into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffered_cursor_preserves_offsets_parsing_and_refusals_with_bounded_reads() {
        struct Counted {
            bytes: std::io::Cursor<Vec<u8>>,
            reads: usize,
            seeks: usize,
            requests: Vec<usize>,
        }
        impl Read for Counted {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                self.reads += 1;
                self.requests.push(out.len());
                self.bytes.read(out)
            }
        }
        impl Seek for Counted {
            fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
                self.seeks += 1;
                self.bytes.seek(from)
            }
        }
        let mut bytes = Vec::new();
        for _ in 0..512 {
            bytes.extend(0x10203040u32.to_le_bytes());
        }
        const SMALL_CAPACITY: usize = 64 * 1024;
        bytes.resize(SMALL_CAPACITY - 4, 0);
        string(&mut bytes, "edge-é"); // Eight-byte length crosses the buffer edge.
        bytes.extend(0xa1b2c3d4u32.to_le_bytes());
        let skipped = SMALL_CAPACITY * 2 + 17;
        bytes.resize(bytes.len() + skipped, 0);
        bytes.extend(0x5678u16.to_le_bytes());
        let length = bytes.len() as u64;
        let counted = Counted {
            bytes: std::io::Cursor::new(bytes),
            reads: 0,
            seeks: 0,
            requests: Vec::new(),
        };
        let mut cursor = Cursor::with_test_capacity(counted, length, SMALL_CAPACITY);
        for _ in 0..512 {
            assert_eq!(cursor.u32().unwrap(), 0x10203040);
        }
        assert_eq!(cursor.position().unwrap(), 2048);
        assert_eq!(cursor.file.get_ref().reads, 1);
        assert_eq!(cursor.file.get_ref().seeks, 0);
        assert_eq!(cursor.file.get_ref().bytes.position(), 65536);
        cursor.skip(7).unwrap(); // Consume already read bytes, without a seek.
        cursor.skip((65532 - 2055) as u64).unwrap();
        assert_eq!(cursor.file.get_ref().seeks, 0);
        assert_eq!(cursor.string().unwrap(), "edge-é");
        assert_eq!(cursor.u32().unwrap(), 0xa1b2c3d4);
        assert_eq!(cursor.position().unwrap(), 65551);
        assert_eq!(cursor.file.get_ref().reads, 2);
        cursor.skip(skipped as u64).unwrap(); // One absolute seek outside cache.
        assert_eq!(cursor.file.get_ref().seeks, 1);
        assert_eq!(cursor.u16().unwrap(), 0x5678);
        assert_eq!(cursor.position().unwrap(), length);
        assert_eq!(cursor.file.get_ref().reads, 3);
        assert!(cursor.file.get_ref().requests.iter().all(|n| *n == 65536));
        assert_eq!(
            cursor.skip(1).unwrap_err().to_string(),
            "truncated GGUF header"
        );
        assert_eq!(
            cursor.u8().unwrap_err().to_string(),
            "truncated GGUF header"
        );
        assert_eq!(
            cursor.skip(u64::MAX).unwrap_err().to_string(),
            "GGUF offset overflow"
        );

        let mut production = Cursor::new(
            Counted {
                bytes: std::io::Cursor::new(vec![0x78, 0x56, 0x34, 0x12]),
                reads: 0,
                seeks: 0,
                requests: Vec::new(),
            },
            4,
        );
        assert_eq!(production.file.capacity(), 16 * 1024 * 1024);
        assert_eq!(production.u32().unwrap(), 0x12345678);
        assert_eq!(production.position().unwrap(), 4);
        assert_eq!(production.file.get_ref().requests, [16 * 1024 * 1024]);
        assert_eq!(production.file.get_ref().seeks, 0);

        let mut short = Cursor::new(std::io::Cursor::new(vec![0u8; 3]), 4);
        assert_eq!(
            short
                .u32()
                .unwrap_err()
                .downcast_ref::<std::io::Error>()
                .unwrap()
                .kind(),
            std::io::ErrorKind::UnexpectedEof
        );
        let mut oversized = Cursor::new(std::io::Cursor::new(1_048_577u64.to_le_bytes()), 8);
        assert_eq!(
            oversized.string().unwrap_err().to_string(),
            "GGUF header string is too large"
        );
        let mut bad = Cursor::new(std::io::Cursor::new(9u32.to_le_bytes()), 4);
        assert_eq!(
            bad.skip_value(9).unwrap_err().to_string(),
            "truncated GGUF header"
        );
        let mut bad = Cursor::new(std::io::Cursor::new(Vec::new()), 0);
        assert_eq!(
            bad.skip_value(99).unwrap_err().to_string(),
            "unknown GGUF metadata type 99"
        );

        // Actual parser entrypoints: literal metadata, a skipped long string,
        // logical header alignment, and a subsequent read of the original FD.
        let mut fixture = OwnedFixture::new();
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes());
        data.extend(1u64.to_le_bytes());
        data.extend(3u64.to_le_bytes());
        string(&mut data, "general.architecture");
        data.extend(8u32.to_le_bytes());
        string(&mut data, "qwen4exp");
        string(&mut data, "ignored");
        data.extend(8u32.to_le_bytes());
        string(&mut data, &"z".repeat(SMALL_CAPACITY + 11));
        string(&mut data, "qwen4exp.block_count");
        data.extend(4u32.to_le_bytes());
        data.extend(48u32.to_le_bytes());
        string(&mut data, "weight");
        data.extend(1u32.to_le_bytes());
        data.extend(4u64.to_le_bytes());
        data.extend(0u32.to_le_bytes());
        data.extend(0u64.to_le_bytes());
        let header_end = data.len();
        let data_start = header_end.div_ceil(32) * 32;
        data.resize(data_start, 0);
        data.extend([0x11u8, 0x22, 0x33, 0x44].repeat(4));
        fixture.bytes = data;
        std::fs::write(&fixture.path, &fixture.bytes).unwrap();
        let mut verified = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
        assert_eq!(verified.index().summary.data_start, data_start as u64);
        assert_eq!(
            verified.index().summary.architecture.as_deref(),
            Some("qwen4exp")
        );
        assert_eq!(verified.index().tensors[0].name, "weight");
        assert_eq!(verified.index().tensors[0].bytes, 16);
        let snapshot = verified.profile_snapshot().unwrap();
        assert_eq!(snapshot.architecture.as_deref(), Some("qwen4exp"));
        assert!(matches!(
            snapshot.values.get("qwen4exp.block_count"),
            Some(MetadataValue::Unsigned(48))
        ));
        let mut payload = Vec::new();
        verified
            .stream_tensor(0, 0, 16, |chunk| {
                payload.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(payload, [0x11u8, 0x22, 0x33, 0x44].repeat(4));
        assert_eq!(
            verified.artifact_sha256(),
            <[u8; 32]>::from(Sha256::digest(&fixture.bytes))
        );

        let mut duplicate = b"GGUF".to_vec();
        duplicate.extend(3u32.to_le_bytes());
        duplicate.extend(0u64.to_le_bytes());
        duplicate.extend(2u64.to_le_bytes());
        for _ in 0..2 {
            string(&mut duplicate, "general.architecture");
            duplicate.extend(8u32.to_le_bytes());
            string(&mut duplicate, "qwen4exp");
        }
        std::fs::write(&fixture.path, &duplicate).unwrap();
        let mut file = File::open(&fixture.path).unwrap();
        for result in [
            read_index_file(&mut file, duplicate.len() as u64, false).map(|_| ()),
            read_metadata_snapshot(&mut file, duplicate.len() as u64, None, false).map(|_| ()),
        ] {
            assert_eq!(
                result.unwrap_err().to_string(),
                "duplicate GGUF metadata key: general.architecture"
            );
        }

        // The production span bound is exercised independently of header strings
        // (whose existing one-MiB limit remains intact).
        let span = (0..STREAM_BUFFER_BYTES + 19)
            .map(|at| (at % 251) as u8)
            .collect::<Vec<_>>();
        std::fs::write(&fixture.path, &span).unwrap();
        let mut file = File::open(&fixture.path).unwrap();
        let mut seen = 0;
        let mut chunks = Vec::new();
        stream_file_span(&mut file, 7, (span.len() - 7) as u64, |chunk| {
            assert_eq!(chunk, &span[7 + seen..7 + seen + chunk.len()]);
            seen += chunk.len();
            chunks.push(chunk.len());
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, span.len() - 7);
        assert_eq!(chunks, [16 * 1024 * 1024, 12]);
        let mut small = Vec::new();
        stream_file_span(&mut file, 13, 17, |chunk| {
            assert_eq!(chunk.len(), 17); // Small spans do not allocate/read 16MiB.
            small.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
        assert_eq!(small, (13u8..30).collect::<Vec<_>>());
        stream_file_span(&mut file, 0, 0, |_| panic!("empty span callback")).unwrap();
        assert_eq!(
            stream_file_span(&mut file, 0, span.len() as u64 + 1, |_| Ok(()))
                .unwrap_err()
                .downcast_ref::<std::io::Error>()
                .unwrap()
                .kind(),
            std::io::ErrorKind::UnexpectedEof
        );
        assert_eq!(
            stream_file_span(&mut file, 0, 17, |_| {
                Err(std::io::Error::other("consumer sentinel"))
            })
            .unwrap_err()
            .to_string(),
            "consumer sentinel"
        );
    }

    fn string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }

    #[test]
    fn admits_flash_metadata_and_rejects_incompatible_profiles() {
        let path = std::env::temp_dir().join(format!("strata-gguf-profile-{}", std::process::id()));
        let fields = [
            ("qwen4exp.block_count", 48u32),
            ("qwen4exp.embedding_length", 2560),
            ("qwen4exp.attention.head_count", 24),
            ("qwen4exp.attention.head_count_kv", 2),
            ("qwen4exp.expert_count", 512),
            ("qwen4exp.expert_used_count", 10),
        ];
        let write = |entries: Vec<(&str, u32, Vec<u8>)>| {
            let mut data = b"GGUF".to_vec();
            data.extend(3u32.to_le_bytes());
            data.extend(0u64.to_le_bytes());
            data.extend((entries.len() as u64 + 1).to_le_bytes());
            string(&mut data, "general.architecture");
            data.extend(8u32.to_le_bytes());
            string(&mut data, "qwen4exp");
            for (key, kind, bytes) in entries {
                string(&mut data, key);
                data.extend(kind.to_le_bytes());
                data.extend(bytes);
            }
            data.resize(data.len().div_ceil(32) * 32, 0);
            std::fs::write(&path, data).unwrap();
        };
        let good = || {
            fields
                .iter()
                .map(|(k, v)| (*k, 4, v.to_le_bytes().to_vec()))
                .collect::<Vec<_>>()
        };
        write(good());
        check_flash_next_profile(&path).unwrap();
        for index in 0..fields.len() {
            let mut entries = good();
            entries.remove(index);
            write(entries);
            assert!(
                check_flash_next_profile(&path)
                    .unwrap_err()
                    .to_string()
                    .contains(fields[index].0)
            );
            let mut entries = good();
            entries[index].2 = 0u32.to_le_bytes().to_vec();
            write(entries);
            assert!(check_flash_next_profile(&path).is_err());
        }
        for index in 0..4 {
            let mut entries = good();
            entries[index].2 = (fields[index].1 + 1).to_le_bytes().to_vec();
            write(entries);
            assert!(
                check_flash_next_profile(&path)
                    .unwrap_err()
                    .to_string()
                    .contains("expected")
            );
        }
        for (kind, bytes) in [
            (7, vec![1]),
            (6, 48f32.to_le_bytes().to_vec()),
            (5, (-1i32).to_le_bytes().to_vec()),
            (10, (1u64 << 32).to_le_bytes().to_vec()),
        ] {
            let mut entries = good();
            entries[0] = (fields[0].0, kind, bytes);
            write(entries);
            assert!(
                check_flash_next_profile(&path)
                    .unwrap_err()
                    .to_string()
                    .contains(fields[0].0)
            );
        }
        let mut entries = good();
        entries[4].2 = 256u32.to_le_bytes().to_vec();
        write(entries);
        check_flash_next_profile(&path).unwrap();
        let mut entries = good();
        entries[5].2 = 513u32.to_le_bytes().to_vec();
        write(entries);
        assert!(
            check_flash_next_profile(&path)
                .unwrap_err()
                .to_string()
                .contains("exceeds")
        );
        for kind in [0, 1, 2, 3, 4, 5, 10, 11] {
            let mut entries = good();
            let bytes = 48u64.to_le_bytes();
            let n = match kind {
                0 | 1 => 1,
                2 | 3 => 2,
                4 | 5 => 4,
                _ => 8,
            };
            entries[0] = (fields[0].0, kind, bytes[..n].to_vec());
            write(entries);
            check_flash_next_profile(&path).unwrap();
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn inspects_header_and_rejects_truncated_payload() {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        string(&mut gguf, "general.architecture");
        gguf.extend_from_slice(&8u32.to_le_bytes());
        string(&mut gguf, "qwen4exp");
        string(&mut gguf, "test.weight");
        gguf.extend_from_slice(&1u32.to_le_bytes());
        gguf.extend_from_slice(&4u64.to_le_bytes());
        gguf.extend_from_slice(&0u32.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        gguf.resize(128, 0);
        gguf.extend_from_slice(&[0; 16]);
        let path = std::env::temp_dir().join(format!("strata-gguf-test-{}", std::process::id()));
        std::fs::write(&path, &gguf).unwrap();
        let summary = inspect(&path).unwrap();
        assert_eq!(summary.tensors, 1);
        assert_eq!(summary.architecture.as_deref(), Some("qwen4exp"));
        assert_eq!(summary.types.get(&0), Some(&1));
        std::fs::write(&path, &gguf[..80]).unwrap();
        assert!(inspect(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn indexes_exact_mixed_tensor_spans_and_rejects_bad_layouts() {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&2u64.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        string(&mut gguf, "norm");
        gguf.extend_from_slice(&1u32.to_le_bytes());
        gguf.extend_from_slice(&4u64.to_le_bytes());
        gguf.extend_from_slice(&0u32.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        string(&mut gguf, "expert");
        gguf.extend_from_slice(&1u32.to_le_bytes());
        let shape_at = gguf.len();
        gguf.extend_from_slice(&256u64.to_le_bytes());
        let kind_at = gguf.len();
        gguf.extend_from_slice(&21u32.to_le_bytes());
        let offset_at = gguf.len();
        gguf.extend_from_slice(&32u64.to_le_bytes());
        let data_start = gguf.len().div_ceil(32) * 32;
        gguf.resize(data_start, 0);
        gguf.extend_from_slice(&[0u8; 16]);
        gguf.extend_from_slice(&[0u8; 16]);
        gguf.extend_from_slice(&[0u8; 110]);
        let path = std::env::temp_dir().join(format!("strata-gguf-index-{}", std::process::id()));
        std::fs::write(&path, &gguf).unwrap();
        let index = tensor_index(&path).unwrap();
        assert_eq!(index.summary.data_start, data_start as u64);
        assert_eq!(index.tensors[0].bytes, 16);
        assert_eq!(index.tensors[1].offset, 32);
        assert_eq!(index.tensors[1].bytes, 110);
        let expected: [u8; 32] = Sha256::digest([0u8; 110]).into();
        assert_eq!(tensor_sha256(&path, &index, 1).unwrap(), expected);

        gguf[offset_at..offset_at + 8].copy_from_slice(&0u64.to_le_bytes());
        std::fs::write(&path, &gguf).unwrap();
        assert!(tensor_index(&path).is_err());
        gguf[offset_at..offset_at + 8].copy_from_slice(&32u64.to_le_bytes());
        gguf[shape_at..shape_at + 8].copy_from_slice(&255u64.to_le_bytes());
        std::fs::write(&path, &gguf).unwrap();
        assert!(tensor_index(&path).is_err());
        gguf[shape_at..shape_at + 8].copy_from_slice(&256u64.to_le_bytes());
        gguf[kind_at..kind_at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&path, &gguf).unwrap();
        assert!(tensor_index(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }

    struct OwnedFixture {
        directory: std::path::PathBuf,
        path: std::path::PathBuf,
        bytes: Vec<u8>,
        small: Vec<u8>,
        large: Vec<u8>,
        kind_at: usize,
        offset_at: usize,
    }

    impl OwnedFixture {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let directory = std::env::temp_dir().join(format!(
                "leleka-owned-gguf-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&directory).unwrap();
            let path = directory.join("fixture.gguf");
            let small = (0..16).collect::<Vec<u8>>();
            let large = (0..STREAM_BUFFER_BYTES * 3 + 11)
                .map(|at| (at % 251) as u8)
                .collect::<Vec<_>>();
            let mut bytes = b"GGUF".to_vec();
            bytes.extend(3u32.to_le_bytes());
            bytes.extend(2u64.to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
            string(&mut bytes, "fixture.small");
            bytes.extend(1u32.to_le_bytes());
            bytes.extend(4u64.to_le_bytes());
            bytes.extend(0u32.to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
            string(&mut bytes, "fixture.large");
            bytes.extend(1u32.to_le_bytes());
            bytes.extend((large.len() as u64).to_le_bytes());
            let kind_at = bytes.len();
            bytes.extend(24u32.to_le_bytes());
            let offset_at = bytes.len();
            bytes.extend(32u64.to_le_bytes());
            bytes.resize(bytes.len().div_ceil(32) * 32, 0);
            bytes.extend(&small);
            bytes.extend([0u8; 16]);
            bytes.extend(&large);
            std::fs::write(&path, &bytes).unwrap();
            Self {
                directory,
                path,
                bytes,
                small,
                large,
                kind_at,
                offset_at,
            }
        }

        fn digest(&self) -> String {
            let hex = Sha256::digest(&self.bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            format!("sha256:{hex}")
        }
    }

    impl Drop for OwnedFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.directory);
        }
    }

    #[test]
    fn owned_handle_verifies_artifact_and_streams_exact_tensor_bytes_with_bounded_chunks() {
        let fixture = OwnedFixture::new();
        let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
        assert_eq!(
            source.artifact_sha256(),
            <[u8; 32]>::from(Sha256::digest(&fixture.bytes))
        );
        assert_eq!(source.index().tensors.len(), 2);
        assert_eq!(source.index().tensors[1].bytes, fixture.large.len() as u64);
        for (number, expected) in [(0, &fixture.small), (1, &fixture.large)] {
            assert_eq!(
                source.tensor_sha256(number).unwrap(),
                <[u8; 32]>::from(Sha256::digest(expected))
            );
        }
        let mut seen = 0;
        let mut callbacks = 0;
        source
            .stream_tensor(1, 0, fixture.large.len() as u64, |chunk| {
                assert!(!chunk.is_empty() && chunk.len() <= STREAM_BUFFER_BYTES);
                assert_eq!(chunk, &fixture.large[seen..seen + chunk.len()]);
                seen += chunk.len();
                callbacks += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, fixture.large.len());
        assert_eq!(callbacks, 4);
        let mut partial = Vec::new();
        source
            .stream_tensor(1, 7, 13, |chunk| {
                partial.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(partial, fixture.large[7..20]);
    }

    #[test]
    fn owned_handle_rejects_bad_digest_nonregular_sources_and_tampering() {
        let fixture = OwnedFixture::new();
        for digest in [
            "",
            "abc",
            "sha256:abc",
            &format!("sha256:{}", "g".repeat(64)),
            &format!("SHA256:{}", "a".repeat(64)),
        ] {
            assert!(
                VerifiedGgufFile::open(&fixture.path, digest)
                    .unwrap_err()
                    .to_string()
                    .contains("invalid GGUF artifact digest")
            );
        }
        assert!(
            VerifiedGgufFile::open(&fixture.directory, &fixture.digest())
                .unwrap_err()
                .to_string()
                .contains("regular file")
        );
        let mut tampered = fixture.bytes.clone();
        *tampered.last_mut().unwrap() ^= 1;
        std::fs::write(&fixture.path, tampered).unwrap();
        assert!(
            VerifiedGgufFile::open(&fixture.path, &fixture.digest())
                .unwrap_err()
                .to_string()
                .contains("SHA256 mismatch")
        );
    }

    #[test]
    fn owned_handle_rejects_truncated_unsupported_and_bad_geometry_even_with_matching_digest() {
        let mut fixture = OwnedFixture::new();
        let original = fixture.bytes.clone();
        for fault in 0..4 {
            fixture.bytes = original.clone();
            match fault {
                0 => {
                    fixture.bytes.pop();
                }
                1 => fixture.bytes[fixture.kind_at..fixture.kind_at + 4]
                    .copy_from_slice(&u32::MAX.to_le_bytes()),
                2 => fixture.bytes[fixture.offset_at..fixture.offset_at + 8]
                    .copy_from_slice(&0u64.to_le_bytes()),
                3 => fixture.bytes[4..8].copy_from_slice(&2u32.to_le_bytes()),
                _ => unreachable!(),
            }
            std::fs::write(&fixture.path, &fixture.bytes).unwrap();
            assert!(
                VerifiedGgufFile::open(&fixture.path, &fixture.digest()).is_err(),
                "fault {fault}"
            );
        }
    }

    #[test]
    fn empty_owned_tensor_validation_preserves_cursor_bounds_and_size_checks() {
        let fixture = OwnedFixture::new();
        let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
        source.file.seek(SeekFrom::Start(3)).unwrap();
        source
            .stream_tensor(0, 16, 0, |_| panic!("empty span invoked consumer"))
            .unwrap();
        assert_eq!(source.file.stream_position().unwrap(), 3);
        for (number, offset) in [(2, 0), (0, 17), (0, u64::MAX)] {
            assert!(
                source
                    .stream_tensor(number, offset, 0, |_| {
                        panic!("invalid empty span invoked consumer")
                    })
                    .is_err()
            );
            assert_eq!(source.file.stream_position().unwrap(), 3);
        }
        std::fs::OpenOptions::new()
            .write(true)
            .open(&fixture.path)
            .unwrap()
            .set_len(fixture.bytes.len() as u64 - 1)
            .unwrap();
        assert!(
            source
                .stream_tensor(0, 16, 0, |_| {
                    panic!("changed-size empty span invoked consumer")
                })
                .unwrap_err()
                .to_string()
                .contains("size changed")
        );
        assert_eq!(source.file.stream_position().unwrap(), 3);
    }

    #[test]
    fn owned_tensor_bounds_are_checked_before_any_callback_and_stream_can_recover() {
        let fixture = OwnedFixture::new();
        let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
        for (number, offset, bytes) in [
            (2, 0, 1),
            (0, 0, 17),
            (0, 17, 0),
            (0, u64::MAX, 1),
            (0, 1, u64::MAX),
        ] {
            let mut called = false;
            assert!(
                source
                    .stream_tensor(number, offset, bytes, |_| {
                        called = true;
                        Ok(())
                    })
                    .is_err()
            );
            assert!(!called);
        }
        source
            .stream_tensor(0, 16, 0, |_| panic!("empty range invoked consumer"))
            .unwrap();
        assert!(
            source
                .stream_tensor(1, 0, 10, |_| Err(std::io::Error::other(
                    "synthetic consumer failure"
                )))
                .unwrap_err()
                .to_string()
                .contains("synthetic consumer failure")
        );
        assert_eq!(
            source.tensor_sha256(0).unwrap(),
            <[u8; 32]>::from(Sha256::digest(&fixture.small))
        );
    }

    #[cfg(unix)]
    #[test]
    fn pathname_replacement_keeps_original_verified_file_and_index() {
        let fixture = OwnedFixture::new();
        let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
        std::fs::rename(&fixture.path, fixture.directory.join("original.gguf")).unwrap();
        std::fs::write(&fixture.path, b"replacement is not a GGUF file").unwrap();
        assert!(tensor_index(&fixture.path).is_err());
        assert_eq!(
            source.tensor_sha256(1).unwrap(),
            <[u8; 32]>::from(Sha256::digest(&fixture.large))
        );
        let mut small = Vec::new();
        source
            .stream_tensor(0, 0, 16, |chunk| {
                small.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(small, fixture.small);
        assert_eq!(
            source.artifact_sha256(),
            <[u8; 32]>::from(Sha256::digest(&fixture.bytes))
        );
    }

    #[test]
    fn opened_file_size_changes_are_refused_and_same_size_mutation_is_not_immutability() {
        let fixture = OwnedFixture::new();
        let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
        let mut mutated = fixture.bytes.clone();
        *mutated.last_mut().unwrap() ^= 1;
        std::fs::write(&fixture.path, &mutated).unwrap();
        // Explicit counterexample: retaining the descriptor does not freeze bytes.
        assert_ne!(
            source.tensor_sha256(1).unwrap(),
            <[u8; 32]>::from(Sha256::digest(&fixture.large))
        );
        assert_eq!(
            source.artifact_sha256(),
            <[u8; 32]>::from(Sha256::digest(&fixture.bytes))
        );
        std::fs::OpenOptions::new()
            .write(true)
            .open(&fixture.path)
            .unwrap()
            .set_len(0)
            .unwrap();
        let mut called = false;
        assert!(
            source
                .stream_tensor(0, 0, 16, |_| {
                    called = true;
                    Ok(())
                })
                .is_err()
        );
        assert!(!called);
    }
    #[test]
    fn original_first_source_fence_retains_opened_fd_cursor_and_refuses_length_changes() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_FENCE: AtomicU64 = AtomicU64::new(0);
        let directory = std::env::temp_dir().join(format!(
            "leleka-source-fence-{}-{}",
            std::process::id(),
            NEXT_FENCE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&directory).unwrap();
        struct Remove(std::path::PathBuf);
        impl Drop for Remove {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Remove(directory.clone());
        let path = directory.join("source.gguf");
        // Real bounded verified source, not a synthetic model/Binding/row.
        let expected: Vec<u8> = [0x80000000u32, 0, 0x3f800000, 0xbf800000]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        string(&mut bytes, "public.source");
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(4u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        bytes.extend(&expected);
        assert!(bytes.len() <= 128);
        std::fs::write(&path, &bytes).unwrap();
        let digest = format!(
            "sha256:{}",
            Sha256::digest(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
        // ORIGINAL empty descriptor + actual stream FIRST, before new scope.
        source
            .stream_tensor(0, 0, 0, |_| panic!("emptyspan callback"))
            .unwrap();
        let mut original = Vec::new();
        source
            .stream_tensor(0, 0, 16, |chunk| {
                original.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(original, expected);
        let cursor = source.file.stream_position().unwrap();
        {
            let mut fence = source.begin_source_fence(0).unwrap();
            fence.validate_tensor(0).unwrap();
            assert!(fence.validate_tensor(usize::MAX).is_err());
            let mut called = false;
            assert!(
                fence
                    .stream_tensor(0, 16, 1, |_| {
                        called = true;
                        Ok(())
                    })
                    .is_err()
            );
            assert!(!called);
            fence.finish().unwrap();
        }
        assert_eq!(source.file.stream_position().unwrap(), cursor);
        let mut actual = Vec::new();
        {
            let mut fence = source.begin_source_fence(0).unwrap();
            fence
                .stream_tensor(0, 0, 16, |chunk| {
                    actual.extend_from_slice(chunk);
                    Ok(())
                })
                .unwrap();
            fence.finish().unwrap();
        }
        assert_eq!(actual, original);
        let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        writer.set_len(bytes.len() as u64 - 1).unwrap();
        // Original first refusal, then initial scoped refusal, same opened FD.
        assert!(source.stream_tensor(0, 0, 0, |_| Ok(())).is_err());
        assert!(source.begin_source_fence(0).is_err());
        drop(writer);
        drop(source);
        std::fs::write(&path, &bytes).unwrap();
        let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
        let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        let mut pending = Vec::new();
        let mut fence = source.begin_source_fence(0).unwrap();
        fence
            .stream_tensor(0, 0, 16, |chunk| {
                pending.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        writer.set_len(bytes.len() as u64 - 1).unwrap();
        let accepted = fence.finish().map(|()| pending);
        assert!(accepted.is_err()); // no successful return of pending payload
        drop(writer);
        drop(source);
        std::fs::write(&path, &bytes).unwrap();
        let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
        let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        let mut fence = source.begin_source_fence(0).unwrap();
        let read = fence.stream_tensor(0, 0, 16, |_| {
            writer.set_len(bytes.len() as u64 - 1)?;
            Ok(())
        });
        assert!(read.is_err()); // unchanged cold stream AFTER-read check
        assert!(fence.finish().is_err());
        drop(writer);
        drop(source);
        std::fs::write(&path, &bytes).unwrap();
        let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
        let mut fence = source.begin_source_fence(0).unwrap();
        let error = fence
            .stream_tensor(0, 0, 16, |_| {
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "public source consumer refusal",
                ))
            })
            .unwrap_err();
        assert!(error.to_string().contains("public source consumer refusal"));
        fence.finish().unwrap();
        drop(source);
        let mut source = VerifiedGgufFile::open(&path, &digest).unwrap();
        std::fs::rename(&path, directory.join("retained.gguf")).unwrap();
        std::fs::write(&path, b"different path occupant").unwrap();
        // Path replacement is not an in-place change to our opened source.
        let mut original = Vec::new();
        source
            .stream_tensor(0, 0, 16, |chunk| {
                original.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        let mut actual = Vec::new();
        let mut fence = source.begin_source_fence(0).unwrap();
        fence
            .stream_tensor(0, 0, 16, |chunk| {
                actual.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        fence.finish().unwrap();
        assert_eq!(actual, original);
        assert_eq!(actual, expected);
        assert_eq!(
            source.artifact_sha256(),
            <[u8; 32]>::from(Sha256::digest(&bytes))
        );
        drop(source);
    }
}

/// Same opened source, scoped observation of its indexed length. This private
/// loan is not an immutable-file certificate; the original stable-content
/// lifetime contract still applies. Only the closed MoE adapter constructs it.
pub(crate) struct GgufSourceFence<'source> {
    source: &'source mut VerifiedGgufFile,
}
impl GgufSourceFence<'_> {
    pub(crate) fn validate_tensor(&self, tensor_number: usize) -> Result<()> {
        self.source.validate_empty_tensor_span(tensor_number)
    }
    pub(crate) fn stream_tensor(
        &mut self,
        tensor_number: usize,
        offset: u64,
        bytes: u64,
        consume: impl FnMut(&[u8]) -> std::io::Result<()>,
    ) -> Result<()> {
        // Real misses preserve the original full range and before/after source
        // checks, cursor behavior, read errors and bounded stream buffer.
        self.source
            .stream_tensor(tensor_number, offset, bytes, consume)
    }
    pub(crate) fn read_tensor_owned(
        &mut self,
        tensor_number: usize,
        offset: u64,
        bytes: Box<[u8]>,
    ) -> Result<Box<[u8]>> {
        self.source.read_tensor_owned(tensor_number, offset, bytes)
    }
    pub(crate) fn finish(self) -> Result<()> {
        self.source.check_size()
    }
}
impl VerifiedGgufFile {
    /// Recheck the same descriptor admission performed by an empty stream
    /// without borrowing the retained reader mutably.  This preserves the
    /// geometry and both same-FD size observations while leaving its cursor
    /// untouched for an immutable source lease.
    pub(crate) fn validate_empty_tensor_source(&self, tensor_number: usize) -> Result<()> {
        self.validate_empty_tensor_span(tensor_number)?;
        self.check_size()?;
        self.check_size()
    }

    fn validate_empty_tensor_span(&self, tensor_number: usize) -> Result<()> {
        let tensor = self
            .index
            .tensors
            .get(tensor_number)
            .ok_or("GGUF tensor index is out of bounds")?;
        if tensor.bytes == 0 {
            return Err("GGUF tensor byte range is out of bounds".into());
        }
        let absolute = self
            .index
            .summary
            .data_start
            .checked_add(tensor.offset)
            .ok_or("GGUF tensor offset overflow")?;
        if absolute > self.index.summary.file_size {
            return Err("GGUF tensor exceeds indexed file".into());
        }
        Ok(())
    }
    pub(crate) fn begin_source_fence(
        &mut self,
        tensor_number: usize,
    ) -> Result<GgufSourceFence<'_>> {
        // Exactly the original first empty-span geometry precedes the first
        // size observation. No seek, read, allocation or cursor mutation.
        self.validate_empty_tensor_span(tensor_number)?;
        self.check_size()?;
        Ok(GgufSourceFence { source: self })
    }
}

#[cfg(test)]
#[path = "gguf_owned_read_test.rs"]
mod owned_read_test;

#[path = "gguf_resident.rs"]
mod resident;
pub(crate) use resident::{ResidentLoadError, ResidentTensor};

#[path = "gguf_digest_capture.rs"]
mod digest_capture;
pub(crate) use digest_capture::open_expert_capture;

pub(crate) use digest_capture::open_incremental_expert_capture;

#[path = "gguf_expert_file_source.rs"]
mod expert_file_source;
pub use expert_file_source::ExpertFileOwner;

#[path = "gguf_native_head.rs"]
mod native_head_model;
pub use native_head_model::{NativeHeadGgufModel, NativeHeadTensor};
