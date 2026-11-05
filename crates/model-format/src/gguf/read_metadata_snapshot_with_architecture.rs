//! Moved out of the parent module by STRA-338: fn read_metadata_snapshot_with_architecture, fn validate_tokenizer_metadata, fn inspect, fn tensor_index, fn tensor_sha256, fn read_index.

#[allow(unused_imports)]
use super::*;


pub(super) fn read_metadata_snapshot_with_architecture(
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

pub(super) fn read_index(path: &Path, strict: bool) -> Result<TensorIndex> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    read_index_file(&mut file, size, strict)
}
