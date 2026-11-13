//! The vocabulary file layout, the literal matcher of special tokens and the byte alphabet.

use super::{AhoCorasick, AhoCorasickBuilder, Deserialize, HashMap, MatchKind, Result};

#[derive(Deserialize)]
pub(super) struct Config {
    pub(super) model: String,
    pub(super) pre: String,
    pub(super) vocab_size: usize,
    pub(super) n_merges: usize,
    pub(super) pre_pattern: String,
    pub(super) special_ids: HashMap<String, u32>,
}

pub(super) struct LiteralMatcher {
    pub(super) search: AhoCorasick,
    pub(super) ids: Vec<u32>,
}

pub(super) fn literal_matcher(
    tokens: &[String],
    types: &[u32],
    include_control: bool,
) -> Result<Option<LiteralMatcher>> {
    let selected: Vec<(u32, &str)> = types
        .iter()
        .enumerate()
        .filter(|(_, kind)| **kind == 4 || (include_control && **kind == 3))
        .map(|(id, _)| (id as u32, tokens[id].as_str()))
        .collect();
    if selected.iter().any(|(_, token)| token.is_empty()) {
        return Err("empty special token literal".into());
    }
    if selected.is_empty() {
        return Ok(None);
    }
    let ids = selected.iter().map(|(id, _)| *id).collect();
    let search = AhoCorasickBuilder::new()
        .match_kind(MatchKind::LeftmostLongest)
        .build(selected.iter().map(|(_, token)| *token))?;
    Ok(Some(LiteralMatcher { search, ids }))
}

#[doc(hidden)]
pub fn byte_alphabet() -> ([char; 256], HashMap<char, u8>) {
    let mut chars = ['\0'; 256];
    for byte in (0x21..=0x7e).chain(0xa1..=0xac).chain(0xae..=0xff) {
        chars[byte] = char::from_u32(byte as u32).expect("byte code point");
    }
    let mut next = 0;
    for mapped in &mut chars {
        if *mapped == '\0' {
            *mapped = char::from_u32(256 + next).expect("shifted byte code point");
            next += 1;
        }
    }
    let reverse = chars.iter().enumerate().map(|(byte, &ch)| (ch, byte as u8)).collect();
    (chars, reverse)
}
