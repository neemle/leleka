//! The stages of `GgufBpe::from_parts`, each checking one part of the vocabulary.

use super::*;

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
type MergeMap = HashMap<(u32, u32), (u32, u32)>;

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
