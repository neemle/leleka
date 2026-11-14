//! The stages of `GgufBpe::from_parts`, each checking one part of the vocabulary.

use super::{
    AhoCorasickBuilder, GPT4O_PATTERN, Gguf, HashMap, MatchKind, Matcher, Regex, TYPE_CONTROL, TYPE_USER_DEFINED,
    TokenizerError, Value, byte_chars,
};

/// Token text to id; a repeated token is an error.
pub(super) fn token_ids(tokens: &[&str]) -> Result<HashMap<String, u32>, TokenizerError> {
    let mut ids = HashMap::with_capacity(tokens.len());
    for (id, token) in tokens.iter().enumerate() {
        if ids.insert((*token).to_owned(), id as u32).is_some() {
            return Err(TokenizerError::Invalid(format!("duplicate token {token:?}")));
        }
    }
    Ok(ids)
}

/// The id of the token of every byte's character.
pub(super) fn byte_ids(ids: &HashMap<String, u32>, byte_char: &[char; 256]) -> Result<[u32; 256], TokenizerError> {
    let mut byte_id = [u32::MAX; 256];
    for (b, c) in byte_char.iter().enumerate() {
        let mut buf = [0u8; 4];
        byte_id[b] = *ids.get(c.encode_utf8(&mut buf) as &str).ok_or_else(|| {
            TokenizerError::Invalid(format!("vocabulary lacks the token for byte {b}"))
        })?;
    }
    Ok(byte_id)
}

/// `(left id, right id)` to `(rank, merged id)`.
pub(super) type MergeMap = HashMap<(u32, u32), (u32, u32)>;

pub(super) fn merge_ranks(merges: &[&str], ids: &HashMap<String, u32>) -> Result<MergeMap, TokenizerError> {
    let mut merge_map = HashMap::with_capacity(merges.len());
    for (rank, merge) in merges.iter().enumerate() {
        let (left, right) = merge
            .split_once(' ')
            .ok_or_else(|| TokenizerError::Invalid(format!("merge {merge:?}")))?;
        let (Some(l), Some(r)) = (ids.get(left), ids.get(right)) else {
            return Err(TokenizerError::Invalid(format!("merge {merge:?} names an unknown token")));
        };
        let Some(merged) = ids.get(&format!("{left}{right}")) else {
            continue; // a merge whose result is not a token can never apply
        };
        merge_map.entry((*l, *r)).or_insert((rank as u32, *merged));
    }
    Ok(merge_map)
}

/// The literal matcher over the control and user-defined tokens.
pub(super) fn special_matcher(tokens: &[&str], types: &[i64]) -> Result<Matcher, TokenizerError> {
    let ids: Vec<u32> = (0..tokens.len() as u32)
        .filter(|i| {
            let t = types[*i as usize];
            (t == TYPE_CONTROL || t == TYPE_USER_DEFINED) && !tokens[*i as usize].is_empty()
        })
        .collect();
    if ids.is_empty() {
        return Ok(None);
    }
    let literals: Vec<&str> = ids.iter().map(|i| tokens[*i as usize]).collect();
    let search = AhoCorasickBuilder::new()
        .match_kind(MatchKind::LeftmostLongest)
        .build(&literals)
        .map_err(|e| TokenizerError::Invalid(format!("special tokens: {e}")))?;
    Ok(Some((search, ids)))
}

/// The bos, eos and pad ids must name tokens.
pub(super) fn check_special_ids(n_tokens: usize, specials: [Option<u32>; 3]) -> Result<(), TokenizerError> {
    for id in specials.into_iter().flatten() {
        if id as usize >= n_tokens {
            return Err(TokenizerError::Invalid(format!("special id {id}")));
        }
    }
    Ok(())
}

/// The tokenizer must be the GPT-2 model with the GPT-4o pre-tokenizer.
pub(super) fn check_model(g: &Gguf) -> Result<(), TokenizerError> {
    match g.get_str("tokenizer.ggml.model") {
        Some("gpt2") => {}
        other => return Err(TokenizerError::Unsupported(format!("model {other:?}"))),
    }
    match g.get_str("tokenizer.ggml.pre") {
        Some("gpt-4o") => {}
        other => {
            return Err(TokenizerError::Unsupported(format!("pre-tokenizer {other:?}")));
        }
    }
    Ok(())
}

/// The strings of the array under `key`.
pub(super) fn string_list<'a>(g: &'a Gguf, key: &str) -> Result<Vec<&'a str>, TokenizerError> {
    g.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| TokenizerError::Missing(key.into()))?
        .iter()
        .map(|v| {
            v.as_str()
                .ok_or_else(|| TokenizerError::Invalid(format!("{key}: not a string")))
        })
        .collect()
}

/// The token types; every token is normal when the file has none.
pub(super) fn token_types(g: &Gguf, n_tokens: usize) -> Result<Vec<i64>, TokenizerError> {
    match g.get("tokenizer.ggml.token_type") {
        Some(Value::Array(a)) => a
            .iter()
            .map(|v| match v {
                Value::I32(t) => Ok(i64::from(*t)),
                Value::U32(t) => Ok(i64::from(*t)),
                _ => Err(TokenizerError::Invalid("token_type: not an integer".into())),
            })
            .collect::<Result<_, _>>(),
        _ => Ok(vec![1; n_tokens]),
    }
}

/// What `from_parts` derives from the pieces before the special tokens and the pre-tokenizer.
pub(super) struct Vocabulary {
    pub(super) ids: HashMap<String, u32>,
    pub(super) byte_char: [char; 256],
    pub(super) char_byte: HashMap<char, u8>,
    pub(super) byte_id: [u32; 256],
    pub(super) merges: MergeMap,
}

pub(super) fn vocabulary(tokens: &[&str], types: &[i64], merges: &[&str]) -> Result<Vocabulary, TokenizerError> {
    if tokens.is_empty() || types.len() != tokens.len() {
        return Err(TokenizerError::Invalid("token and type counts differ or are zero".into()));
    }
    let ids = token_ids(tokens)?;
    let byte_char = byte_chars();
    let char_byte: HashMap<char, u8> = byte_char.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
    let byte_id = byte_ids(&ids, &byte_char)?;
    let merges = merge_ranks(merges, &ids)?;
    Ok(Vocabulary {
        ids,
        byte_char,
        char_byte,
        byte_id,
        merges,
    })
}

/// Whether each token is a control or user-defined (special) token.
pub(super) fn special_flags(types: &[i64]) -> Vec<bool> {
    types.iter().map(|t| *t == TYPE_CONTROL || *t == TYPE_USER_DEFINED).collect()
}

pub(super) fn pre_tokenizer() -> Result<Regex, TokenizerError> {
    Regex::new(GPT4O_PATTERN).map_err(|e| TokenizerError::Invalid(format!("pre-tokenizer expression: {e}")))
}
