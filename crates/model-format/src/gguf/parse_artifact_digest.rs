//! GGUF file-level reads: parsing the sha256 artifact digest, pipelined whole-file hashing, span streaming into a
//! sink or owned buffer, the flash-next profile admission, and metadata_entries / tokenizer_metadata / snapshots.

use super::{
    BTreeMap, Cursor, Digest, FLASH_NEXT_PROFILE_KEYS, File, HashSet, MetadataSnapshot, MetadataValue, Path, Read,
    Result, STREAM_BUFFER_BYTES, Seek, SeekFrom, Sha256, TokenizerMetadata, read_index_file,
    read_metadata_snapshot_with_architecture, stream_buffer_bytes, validate_tokenizer_metadata,
};
use leleka_model_profile::{KernelSet, KernelSetRefusal};

pub(super) fn parse_artifact_digest(value: &str) -> Result<[u8; 32]> {
    let hex = value.strip_prefix("sha256:").ok_or("invalid GGUF artifact digest")?;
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
pub(super) fn sha256_pipelined(file: &File, size: u64) -> Result<[u8; 32]> {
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

pub(super) fn stream_file_span(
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
pub(super) fn read_file_span_owned(file: &mut File, absolute: u64, mut bytes: Box<[u8]>) -> Result<Box<[u8]>> {
    read_file_span_into(file, absolute, &mut bytes)?;
    Ok(bytes)
}
pub(super) fn read_file_span_into(file: &mut File, absolute: u64, bytes: &mut [u8]) -> Result<()> {
    // A large span (a routed-expert tensor of hundreds of MB) is read in big blocks on several threads, so the
    // device sees a deep queue; the bytes and the failure modes are the same (`bulk_read`). Positional reads leave the
    // cursor alone, and every caller seeks before it reads. `LELEKA_LOAD_READ=legacy` keeps the sequential loop below.
    #[cfg(target_os = "linux")]
    if bytes.len() as u64 >= crate::bulk_read::MIN_PARALLEL_BYTES && !crate::settings::legacy_sequential_read() {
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

/// The kernel set nearest to the shape the header of the GGUF file at `path` declares; `None` for a header that cannot
/// be read, which the digest verification refuses on its own.
pub fn header_kernel_set(path: &Path) -> Option<&'static KernelSet> {
    let mut file = File::open(path).ok()?;
    let size = file.metadata().ok()?.len();
    read_index_file(&mut file, size, false).ok()?;
    let snapshot = read_metadata_snapshot(&mut file, size, Some(FLASH_NEXT_PROFILE_KEYS), false).ok()?;
    Some(KernelSet::nearest(|key| match snapshot.values.get(format!("qwen4exp.{key}").as_str())? {
        MetadataValue::Unsigned(value) => Some(*value),
        _ => None,
    }))
}

/// Why the GGUF file at `path` cannot run, when its header declares a shape whose kernel set is not ready.
pub fn kernel_set_refusal(path: &Path) -> Option<String> {
    refusal_of_declared_set(path, KernelSet::refusal)
}

/// `kernel_set_refusal` with the readiness question as a parameter: every shipped set is ready, so the tests ask about
/// one that is not.
pub(super) fn refusal_of_declared_set(
    path: &Path,
    readiness: impl Fn(&KernelSet) -> Option<KernelSetRefusal>,
) -> Option<String> {
    readiness(header_kernel_set(path)?).map(|refusal| refusal.to_string())
}

pub(super) fn validate_flash_next_profile(snapshot: &MetadataSnapshot) -> Result<()> {
    if snapshot.architecture.as_deref() != Some("qwen4exp") {
        return Err("runtime_profile requires general.architecture=qwen4exp".into());
    }
    let mut values = BTreeMap::new();
    for (key, expected) in FLASH_NEXT_REQUIRED {
        values.insert(key, profile_value(snapshot, key, expected)?);
    }
    if values["qwen4exp.expert_used_count"] > values["qwen4exp.expert_count"] {
        return Err("runtime_profile: qwen4exp.expert_used_count exceeds qwen4exp.expert_count".into());
    }
    Ok(())
}

/// The integer keys of the runtime profile and the value each must have (`None`: any value in range).
const FLASH_NEXT_REQUIRED: [(&str, Option<u32>); 6] = [
    ("qwen4exp.block_count", Some(48)),
    ("qwen4exp.embedding_length", Some(2560)),
    ("qwen4exp.attention.head_count", Some(24)),
    ("qwen4exp.attention.head_count_kv", Some(2)),
    ("qwen4exp.expert_count", None),
    ("qwen4exp.expert_used_count", None),
];

fn profile_value(snapshot: &MetadataSnapshot, key: &str, expected: Option<u32>) -> Result<u32> {
    let not_u32 = |_| format!("runtime_profile: {key} must be a nonnegative 32-bit integer");
    let value = match snapshot.values.get(key) {
        Some(MetadataValue::Unsigned(value)) => u32::try_from(*value).map_err(not_u32)?,
        Some(MetadataValue::Signed(value)) => u32::try_from(*value).map_err(not_u32)?,
        None => return Err(format!("runtime_profile: missing {key}").into()),
        _ => return Err(format!("runtime_profile: {key} must be an integer").into()),
    };
    if value == 0 || value > i32::MAX as u32 {
        return Err(format!("runtime_profile: {key} must be in 1..2147483647").into());
    }
    if let Some(expected) = expected
        && value != expected
    {
        return Err(format!("runtime_profile: {key}={value}, expected {expected}").into());
    }
    Ok(value)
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
    let count = cursor.metadata_count()?;
    let mut seen = HashSet::new();
    let mut entries = Vec::new();
    for _ in 0..count {
        let (key, kind) = cursor.entry_header(&mut seen)?;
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

pub(super) fn read_metadata_snapshot(
    file: &mut File,
    size: u64,
    qwen_keys: Option<&[&str]>,
    parse_tokenizer: bool,
) -> Result<MetadataSnapshot> {
    read_metadata_snapshot_with_architecture(file, size, qwen_keys, parse_tokenizer, true)
}

pub(super) fn read_split_metadata_snapshot(file: &mut File, size: u64) -> Result<MetadataSnapshot> {
    read_metadata_snapshot_with_architecture(file, size, None, false, false)
}
