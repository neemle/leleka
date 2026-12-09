//! Metadata snapshot reader: walks the GGUF key/value entries and keeps only the wanted groups (architecture, split,
//! profile, tokenizer), validates tokenizer shape and merges; also inspect, tensor_index and tensor_sha256.

use super::{
    BTreeMap, Cursor, Digest, File, HashSet, MetadataSnapshot, MetadataValue, Path, Read, Result, Seek, SeekFrom,
    Sha256, Summary, TensorIndex, TokenizerMetadata, ensure_size, read_index_file,
};

/// Which optional groups of keys a snapshot read keeps.
struct Wanted<'a> {
    qwen_keys: Option<&'a [&'a str]>,
    parse_tokenizer: bool,
    parse_architecture: bool,
}

/// The fields a snapshot read collects while it walks the metadata.
#[derive(Default)]
struct SnapshotBuilder {
    architecture: Option<String>,
    split_no: Option<u64>,
    split_count: Option<u64>,
    split_tensors_count: Option<u64>,
    model: Option<String>,
    pre: Option<String>,
    tokens: Option<Vec<String>>,
    merges: Option<Vec<String>>,
    token_types: Option<Vec<u32>>,
    special_ids: BTreeMap<String, u32>,
    chat_template: Option<String>,
    values: BTreeMap<String, MetadataValue>,
}

impl SnapshotBuilder {
    fn read_entry<R: Read + Seek>(
        &mut self,
        cursor: &mut Cursor<R>,
        key: String,
        kind: u32,
        want: &Wanted,
    ) -> Result<()> {
        if self.try_architecture(cursor, &key, kind, want)? || self.try_split(cursor, &key, kind)? {
            return Ok(());
        }
        if want.parse_tokenizer && self.try_tokenizer(cursor, &key, kind)? {
            return Ok(());
        }
        if want.qwen_keys.is_some_and(|keys| keys.contains(&key.as_str())) {
            self.values.insert(key, cursor.metadata_value(kind)?);
            return Ok(());
        }
        cursor.skip_value(kind)
    }

    fn try_architecture<R: Read + Seek>(
        &mut self,
        cursor: &mut Cursor<R>,
        key: &str,
        kind: u32,
        want: &Wanted,
    ) -> Result<bool> {
        if key != "general.architecture" || !want.parse_architecture || kind != 8 {
            return Ok(false);
        }
        self.architecture = Some(cursor.string()?);
        Ok(true)
    }

    fn try_split<R: Read + Seek>(&mut self, cursor: &mut Cursor<R>, key: &str, kind: u32) -> Result<bool> {
        match (key, kind) {
            ("split.no", 2) => self.split_no = Some(u64::from(cursor.u16()?)),
            ("split.count", 2) => self.split_count = Some(u64::from(cursor.u16()?)),
            ("split.tensors.count", 5) => self.split_tensors_count = Some(u64::from(cursor.u32()?)),
            ("split.no" | "split.count" | "split.tensors.count", _) => {
                return Err("GGUF split metadata has an invalid integer type".into());
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn try_tokenizer<R: Read + Seek>(&mut self, cursor: &mut Cursor<R>, key: &str, kind: u32) -> Result<bool> {
        Ok(self.try_text(cursor, key, kind)?
            || self.try_arrays(cursor, key, kind)?
            || self.try_special_id(cursor, key, kind)?)
    }

    fn try_text<R: Read + Seek>(&mut self, cursor: &mut Cursor<R>, key: &str, kind: u32) -> Result<bool> {
        let slot = match key {
            "tokenizer.ggml.model" => &mut self.model,
            "tokenizer.ggml.pre" => &mut self.pre,
            "tokenizer.chat_template" => &mut self.chat_template,
            _ => return Ok(false),
        };
        if kind != 8 {
            return Ok(false);
        }
        *slot = Some(cursor.string()?);
        Ok(true)
    }

    fn try_arrays<R: Read + Seek>(&mut self, cursor: &mut Cursor<R>, key: &str, kind: u32) -> Result<bool> {
        match key {
            "tokenizer.ggml.tokens" => self.tokens = Some(cursor.string_array(kind)?),
            "tokenizer.ggml.merges" => self.merges = Some(cursor.string_array(kind)?),
            "tokenizer.ggml.token_type" => self.token_types = Some(cursor.integer_array(kind)?),
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn try_special_id<R: Read + Seek>(&mut self, cursor: &mut Cursor<R>, key: &str, kind: u32) -> Result<bool> {
        if !key.starts_with("tokenizer.ggml.") || !key.ends_with("_token_id") {
            return Ok(false);
        }
        self.special_ids.insert(key.to_owned(), cursor.integer(kind)?);
        Ok(true)
    }

    fn finish(self) -> MetadataSnapshot {
        let tokenizer = match (self.model, self.tokens, self.merges, self.chat_template) {
            (Some(model), Some(tokens), Some(merges), Some(chat_template)) => Some(TokenizerMetadata {
                model,
                pre: self.pre.unwrap_or_else(|| "qwen35".to_owned()),
                tokens,
                merges,
                token_types: self.token_types,
                special_ids: self.special_ids,
                chat_template,
            }),
            _ => None,
        };
        MetadataSnapshot {
            architecture: self.architecture,
            split_no: self.split_no,
            split_count: self.split_count,
            split_tensors_count: self.split_tensors_count,
            values: self.values,
            tokenizer,
        }
    }
}

pub(super) fn read_metadata_snapshot_with_architecture(
    file: &mut File,
    size: u64,
    qwen_keys: Option<&[&str]>,
    parse_tokenizer: bool,
    parse_architecture: bool,
) -> Result<MetadataSnapshot> {
    file.seek(SeekFrom::Start(0))?;
    let mut cursor = Cursor::new(file, size);
    let count = cursor.metadata_count()?;
    let want = Wanted { qwen_keys, parse_tokenizer, parse_architecture };
    let mut builder = SnapshotBuilder::default();
    let mut seen = HashSet::new();
    for _ in 0..count {
        let (key, kind) = cursor.entry_header(&mut seen)?;
        builder.read_entry(&mut cursor, key, kind, &want)?;
    }
    Ok(builder.finish())
}

pub(crate) fn validate_tokenizer_metadata(tokenizer: TokenizerMetadata) -> Result<TokenizerMetadata> {
    check_tokenizer_shape(&tokenizer)?;
    let vocab: HashSet<&str> = tokenizer.tokens.iter().map(String::as_str).collect();
    if vocab.len() != tokenizer.tokens.len() {
        return Err("GGUF tokenizer has duplicate vocabulary entries".into());
    }
    check_merges(&tokenizer.merges, &vocab)?;
    if tokenizer.special_ids.values().any(|&id| id as usize >= tokenizer.tokens.len()) {
        return Err("special token ID exceeds vocabulary".into());
    }
    Ok(tokenizer)
}

fn check_tokenizer_shape(tokenizer: &TokenizerMetadata) -> Result<()> {
    if tokenizer.model != "gpt2" || !matches!(tokenizer.pre.as_str(), "qwen35" | "qwen4") {
        return Err("only the qwen35 and qwen4 byte-level BPE tokenizers are supported".into());
    }
    if tokenizer.tokens.is_empty() || tokenizer.chat_template.is_empty() {
        return Err("GGUF tokenizer has an empty vocabulary or chat template".into());
    }
    if tokenizer.token_types.as_ref().is_some_and(|types| types.len() != tokenizer.tokens.len()) {
        return Err("token_type length differs from vocabulary length".into());
    }
    Ok(())
}

fn check_merges(merges: &[String], vocab: &HashSet<&str>) -> Result<()> {
    let mut seen_merges = HashSet::new();
    for merge in merges {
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
    Ok(())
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
    let tensor = index.tensors.get(tensor_number).ok_or("GGUF tensor index is out of bounds")?;
    if tensor.bytes == 0 {
        return Err("GGUF tensor index lacks verified byte geometry".into());
    }
    let absolute = index.summary.data_start.checked_add(tensor.offset).ok_or("GGUF tensor offset overflow")?;
    if absolute.checked_add(tensor.bytes).is_none_or(|end| end > index.summary.file_size) {
        return Err("GGUF tensor exceeds indexed file".into());
    }
    let mut file = File::open(path)?;
    ensure_size(&file, index.summary.file_size, "GGUF source size changed after indexing")?;
    hash_span(&mut file, absolute, tensor.bytes)
}

/// SHA-256 of `bytes` bytes at `absolute`, read through a 1 MiB buffer.
fn hash_span(file: &mut File, absolute: u64, bytes: u64) -> Result<[u8; 32]> {
    file.seek(SeekFrom::Start(absolute))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    let mut remaining = bytes;
    while remaining > 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..count])?;
        digest.update(&buffer[..count]);
        remaining -= count as u64;
    }
    Ok(digest.finalize().into())
}

pub(super) fn read_index(path: &Path, strict: bool) -> Result<TensorIndex> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    read_index_file(&mut file, size, strict)
}

#[cfg(test)]
mod pre_type_tests {
    use super::*;

    fn tokenizer(model: &str, pre: &str) -> TokenizerMetadata {
        TokenizerMetadata {
            model: model.to_owned(),
            pre: pre.to_owned(),
            tokens: vec!["a".to_owned()],
            merges: Vec::new(),
            token_types: None,
            special_ids: Default::default(),
            chat_template: "{}".to_owned(),
        }
    }

    #[test]
    fn both_qwen_pre_types_are_admitted_and_no_other() {
        for pre in ["qwen35", "qwen4"] {
            assert!(validate_tokenizer_metadata(tokenizer("gpt2", pre)).is_ok(), "{pre}");
        }
        assert!(validate_tokenizer_metadata(tokenizer("gpt2", "qwen2")).is_err());
        assert!(validate_tokenizer_metadata(tokenizer("llama", "qwen4")).is_err());
    }
}
