//! Byte-level BPE tokenizer built from the vocabulary stored in a GGUF file (`tokenizer.ggml.model` =
//! `gpt2`, pre-tokenizer `gpt-4o`), as gpt-oss uses.
//!
//! The vocabulary holds tokens in the GPT-2 "bytes as printable characters" form, a merge list (earlier
//! entries merge first) and token types (control and user-defined tokens are the special tokens). Text is
//! split into pieces by the pre-tokenizer expression, each piece is mapped to those characters and merged
//! by rank, as llama.cpp's BPE tokenizer does (MIT, commit 3cf03257f219afbe7334045ff7c6a06ac68c627d). The
//! implementation is written for Leleka; correctness is checked against llama.cpp's own token ids.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use fancy_regex::Regex;
use leleka_gguf::{Gguf, Value};

/// The o200k pre-tokenizer expression (llama.cpp's `gpt-4o` pre-tokenizer type).
pub const GPT4O_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// A literal matcher over some special tokens and the ids its patterns stand for.
type Matcher = Option<(AhoCorasick, Vec<u32>)>;

/// GGUF token type codes (`llama_token_type`).
const TYPE_CONTROL: i64 = 3;
const TYPE_USER_DEFINED: i64 = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerError {
    Missing(String),
    Invalid(String),
    Unsupported(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(what) => write!(f, "tokenizer data missing: {what}"),
            Self::Invalid(what) => write!(f, "invalid tokenizer data: {what}"),
            Self::Unsupported(what) => write!(f, "unsupported tokenizer: {what}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

/// The GPT-2 byte-to-character alphabet, indexed by byte (tests and tools).
pub fn byte_alphabet() -> [char; 256] {
    byte_chars()
}

/// The GPT-2 byte-to-character map: printable bytes map to themselves, the others to 256 and up.
fn byte_chars() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for (b, slot) in table.iter_mut().enumerate() {
        let printable = matches!(b, 33..=126 | 161..=172 | 174..=255);
        *slot = if printable {
            char::from_u32(b as u32).expect("latin-1 scalar")
        } else {
            let c = char::from_u32(next).expect("scalar below the surrogates");
            next += 1;
            c
        };
    }
    table
}

pub struct GgufBpe {
    /// Token text in the byte-as-character form, indexed by id.
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    /// `(left id, right id)` to `(rank, merged id)`.
    merges: HashMap<(u32, u32), (u32, u32)>,
    pattern: Regex,
    specials: Matcher,
    is_special: Vec<bool>,
    byte_char: [char; 256],
    char_byte: HashMap<char, u8>,
    byte_id: [u32; 256],
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub pad: Option<u32>,
}

impl GgufBpe {
    /// Read the tokenizer from the metadata of a GGUF file.
    pub fn from_gguf(g: &Gguf) -> Result<Self, TokenizerError> {
        match g.get_str("tokenizer.ggml.model") {
            Some("gpt2") => {}
            other => return Err(TokenizerError::Unsupported(format!("model {other:?}"))),
        }
        match g.get_str("tokenizer.ggml.pre") {
            Some("gpt-4o") => {}
            other => {
                return Err(TokenizerError::Unsupported(format!(
                    "pre-tokenizer {other:?}"
                )));
            }
        }
        let strings = |key: &str| -> Result<Vec<&str>, TokenizerError> {
            g.get(key)
                .and_then(Value::as_array)
                .ok_or_else(|| TokenizerError::Missing(key.into()))?
                .iter()
                .map(|v| {
                    v.as_str()
                        .ok_or_else(|| TokenizerError::Invalid(format!("{key}: not a string")))
                })
                .collect()
        };
        let tokens = strings("tokenizer.ggml.tokens")?;
        let merges = strings("tokenizer.ggml.merges")?;
        let types: Vec<i64> = match g.get("tokenizer.ggml.token_type") {
            Some(Value::Array(a)) => a
                .iter()
                .map(|v| match v {
                    Value::I32(t) => Ok(i64::from(*t)),
                    Value::U32(t) => Ok(i64::from(*t)),
                    _ => Err(TokenizerError::Invalid("token_type: not an integer".into())),
                })
                .collect::<Result<_, _>>()?,
            _ => vec![1; tokens.len()],
        };
        let special_id = |key: &str| g.get_u64(key).and_then(|v| u32::try_from(v).ok());
        Self::from_parts(
            &tokens,
            &types,
            &merges,
            special_id("tokenizer.ggml.bos_token_id"),
            special_id("tokenizer.ggml.eos_token_id"),
            special_id("tokenizer.ggml.padding_token_id"),
        )
    }

    /// Build from the vocabulary pieces (`merges` are `"left right"` strings).
    pub fn from_parts(
        tokens: &[&str],
        types: &[i64],
        merges: &[&str],
        bos: Option<u32>,
        eos: Option<u32>,
        pad: Option<u32>,
    ) -> Result<Self, TokenizerError> {
        if tokens.is_empty() || types.len() != tokens.len() {
            return Err(TokenizerError::Invalid(
                "token and type counts differ or are zero".into(),
            ));
        }
        let mut ids = HashMap::with_capacity(tokens.len());
        for (id, token) in tokens.iter().enumerate() {
            if ids.insert((*token).to_owned(), id as u32).is_some() {
                return Err(TokenizerError::Invalid(format!(
                    "duplicate token {token:?}"
                )));
            }
        }
        let byte_char = byte_chars();
        let char_byte: HashMap<char, u8> = byte_char
            .iter()
            .enumerate()
            .map(|(b, c)| (*c, b as u8))
            .collect();
        let mut byte_id = [u32::MAX; 256];
        for (b, c) in byte_char.iter().enumerate() {
            let mut buf = [0u8; 4];
            byte_id[b] = *ids.get(c.encode_utf8(&mut buf) as &str).ok_or_else(|| {
                TokenizerError::Invalid(format!("vocabulary lacks the token for byte {b}"))
            })?;
        }
        let mut merge_map = HashMap::with_capacity(merges.len());
        for (rank, merge) in merges.iter().enumerate() {
            let (left, right) = merge
                .split_once(' ')
                .ok_or_else(|| TokenizerError::Invalid(format!("merge {merge:?}")))?;
            let (Some(l), Some(r)) = (ids.get(left), ids.get(right)) else {
                return Err(TokenizerError::Invalid(format!(
                    "merge {merge:?} names an unknown token"
                )));
            };
            let Some(merged) = ids.get(&format!("{left}{right}")) else {
                continue; // a merge whose result is not a token can never apply
            };
            merge_map.entry((*l, *r)).or_insert((rank as u32, *merged));
        }
        let is_special: Vec<bool> = types
            .iter()
            .map(|t| *t == TYPE_CONTROL || *t == TYPE_USER_DEFINED)
            .collect();
        let matcher = |wanted: &dyn Fn(i64) -> bool| -> Result<Matcher, TokenizerError> {
            let ids: Vec<u32> = (0..tokens.len() as u32)
                .filter(|i| wanted(types[*i as usize]) && !tokens[*i as usize].is_empty())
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
        };
        let specials = matcher(&|t| t == TYPE_CONTROL || t == TYPE_USER_DEFINED)?;
        let pattern = Regex::new(GPT4O_PATTERN)
            .map_err(|e| TokenizerError::Invalid(format!("pre-tokenizer expression: {e}")))?;
        for id in [bos, eos, pad].into_iter().flatten() {
            if id as usize >= tokens.len() {
                return Err(TokenizerError::Invalid(format!("special id {id}")));
            }
        }
        Ok(Self {
            tokens: tokens.iter().map(|t| (*t).to_owned()).collect(),
            ids,
            merges: merge_map,
            pattern,
            specials,
            is_special,
            byte_char,
            char_byte,
            byte_id,
            bos,
            eos,
            pad,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Id of the token with exactly this text (special tokens included), if any.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.ids.get(text).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }

    /// Token ids of `text`. With `parse_special`, occurrences of special-token text (such as
    /// `<|endoftext|>` or `<|start|>`) become those tokens. Without it NO special token is ever produced,
    /// so text that came from a user cannot forge role or channel markers. (llama.cpp's server still
    /// turns some Harmony markers into tokens in that mode; Leleka deliberately does not.)
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        let matcher = if parse_special { &self.specials } else { &None };
        match matcher {
            Some((search, ids)) => {
                let mut last = 0;
                for m in search.find_iter(text) {
                    self.encode_plain(&text[last..m.start()], &mut out);
                    out.push(ids[m.pattern().as_usize()]);
                    last = m.end();
                }
                self.encode_plain(&text[last..], &mut out);
            }
            None => self.encode_plain(text, &mut out),
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut position = 0;
        for piece in self.pattern.find_iter(text) {
            // an expression error cannot happen for these inputs; treat the rest as one piece if it does
            let Ok(m) = piece else {
                self.merge_piece(&text[position..], out);
                return;
            };
            if m.start() > position {
                self.merge_piece(&text[position..m.start()], out); // not matched by any alternative
            }
            self.merge_piece(m.as_str(), out);
            position = m.end();
        }
        if position < text.len() {
            self.merge_piece(&text[position..], out);
        }
    }

    /// Byte-pair merge of one pre-tokenized piece.
    fn merge_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut ids: Vec<u32> = piece
            .bytes()
            .map(|b| self.byte_id[usize::from(b)])
            .collect();
        let n = ids.len();
        if n <= 1 {
            out.extend(ids);
            return;
        }
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<usize> = (1..=n).collect(); // n marks the end
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<Reverse<(u32, usize, u32, u32)>>,
                    left: usize,
                    right: usize,
                    ids: &[u32]| {
            if let Some((rank, _)) = self.merges.get(&(ids[left], ids[right])) {
                heap.push(Reverse((*rank, left, ids[left], ids[right])));
            }
        };
        for i in 0..n - 1 {
            push(&mut heap, i, i + 1, &ids);
        }
        while let Some(Reverse((_, left, left_id, right_id))) = heap.pop() {
            let right = next[left];
            // stale entries: a symbol changed or died since the pair was queued
            if !alive[left] || right >= n || !alive[right] {
                continue;
            }
            if ids[left] != left_id || ids[right] != right_id {
                continue;
            }
            let (_, merged) = self.merges[&(left_id, right_id)];
            ids[left] = merged;
            alive[right] = false;
            next[left] = next[right];
            if next[right] < n {
                prev[next[right]] = left;
            }
            if prev[left] != usize::MAX {
                push(&mut heap, prev[left], left, &ids);
            }
            if next[left] < n {
                push(&mut heap, left, next[left], &ids);
            }
        }
        let mut i = 0;
        while i < n {
            out.push(ids[i]);
            i = next[i];
        }
    }

    /// The bytes the tokens stand for. Special tokens contribute their literal text.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for id in ids {
            let Some(token) = self.tokens.get(*id as usize) else {
                continue;
            };
            if self.is_special[*id as usize] {
                out.extend_from_slice(token.as_bytes());
            } else {
                out.extend(
                    token
                        .chars()
                        .map(|c| self.char_byte.get(&c).copied().unwrap_or(b'?')),
                );
            }
        }
        out
    }

    /// The text of `ids`, with invalid UTF-8 (a token run that splits a character) replaced.
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// The byte-as-character form of a token, for diagnostics.
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// The character the GPT-2 map gives a byte.
    pub fn byte_char(&self, byte: u8) -> char {
        self.byte_char[usize::from(byte)]
    }
}

/// Turns a stream of token bytes into text deltas that never split a UTF-8 character.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// Add bytes; returns the longest valid prefix of everything pending (invalid sequences become
    /// U+FFFD) and keeps an incomplete trailing character for the next call.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut rest = &self.pending[..];
        loop {
            match std::str::from_utf8(rest) {
                Ok(s) => {
                    out.push_str(s);
                    rest = &[];
                    break;
                }
                Err(e) => {
                    let (good, bad) = rest.split_at(e.valid_up_to());
                    out.push_str(std::str::from_utf8(good).expect("validated prefix"));
                    match e.error_len() {
                        Some(len) => {
                            out.push('\u{FFFD}');
                            rest = &bad[len..];
                        }
                        None => {
                            rest = bad; // incomplete at the end: wait for more bytes
                            break;
                        }
                    }
                }
            }
        }
        self.pending = rest.to_vec();
        out
    }

    /// Flush an incomplete trailing character as U+FFFD.
    pub fn finish(&mut self) -> String {
        let out = if self.pending.is_empty() {
            String::new()
        } else {
            String::from_utf8_lossy(&self.pending).into_owned()
        };
        self.pending.clear();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny vocabulary: all 256 byte tokens, a few merges, and two special tokens.
    fn tiny() -> GgufBpe {
        let chars = byte_chars();
        let mut tokens: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
        let sp = chars[usize::from(b' ')].to_string(); // 'Ġ'
        let extra = [
            format!("{sp}t"),   // 256
            "he".to_string(),   // 257
            format!("{sp}th"),  // 258
            "the".to_string(),  // 259
            format!("{sp}the"), // 260
            "<|a|>".to_string(),
            "<|b|>".to_string(),
        ];
        tokens.extend(extra.iter().cloned());
        let mut types = vec![1i64; tokens.len()];
        types[261] = TYPE_CONTROL;
        types[262] = TYPE_USER_DEFINED;
        let merges = [
            format!("{sp} t"),
            format!("{sp}t h"),
            format!("{sp}th e"),
            "h e".to_string(),
            "t he".to_string(),
        ];
        let t: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let m: Vec<&str> = merges.iter().map(String::as_str).collect();
        GgufBpe::from_parts(&t, &types, &m, None, None, None).unwrap()
    }

    #[test]
    fn the_byte_map_matches_gpt2() {
        let c = byte_chars();
        assert_eq!(c[usize::from(b'A')], 'A');
        assert_eq!(c[usize::from(b' ')], 'Ġ'); // U+0120
        assert_eq!(c[usize::from(b'\n')], 'Ċ'); // U+010A
        assert_eq!(c[0], 'Ā'); // U+0100
        assert_eq!(c[0xAD], 'Ń'); // the soft hyphen is not printable, so it gets a code point above 255
        let mut seen: Vec<char> = c.to_vec();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 256);
    }

    #[test]
    fn merges_apply_in_rank_order() {
        let t = tiny();
        // " the" -> " t" + "h" + "e" -> " th" "e" -> " the"
        assert_eq!(t.encode(" the", false), vec![260]);
        // "the" -> "t" + "he" (rank 3 needs "t he") -> "the"
        assert_eq!(t.encode("the", false), vec![259]);
        assert_eq!(t.encode("he", false), vec![257]);
        // a lone merge that cannot continue
        assert_eq!(t.encode(" th", false), vec![258]);
        assert_eq!(t.decode(&t.encode("the cat the", false)), "the cat the");
    }

    #[test]
    fn special_tokens_are_parsed_only_on_request() {
        let t = tiny();
        assert_eq!(t.encode("<|a|>the<|b|>", true), vec![261, 259, 262]);
        let plain = t.encode("<|a|>", false);
        assert!(plain.len() > 1 && !plain.contains(&261));
        assert_eq!(t.decode(&[261, 259, 262]), "<|a|>the<|b|>");
        assert!(t.is_special(261) && !t.is_special(259));
    }

    #[test]
    fn every_byte_sequence_round_trips() {
        let t = tiny();
        let samples = [
            "",
            "plain ascii, with punctuation!?",
            "line1\nline2\r\n\r\n  indented\ttab",
            "héllo wörld — ünïcödé",
            "日本語のテキスト",
            "emoji 😀🎉 and 𝔘𝔫𝔦𝔠𝔬𝔡𝔢",
            "1234567890 12 123 1234",
            "    ",
            "a\u{0}b",
        ];
        for s in samples {
            assert_eq!(t.decode(&t.encode(s, false)), s, "round trip of {s:?}");
        }
        // arbitrary bytes that are not UTF-8 survive at the byte level
        let ids: Vec<u32> = (0..=255u8).map(|b| t.byte_id[usize::from(b)]).collect();
        assert_eq!(t.decode_bytes(&ids), (0..=255u8).collect::<Vec<u8>>());
    }

    #[test]
    fn the_pre_tokenizer_splits_like_o200k() {
        let re = Regex::new(GPT4O_PATTERN).unwrap();
        let pieces = |s: &str| -> Vec<String> {
            re.find_iter(s)
                .map(|m| m.unwrap().as_str().to_owned())
                .collect()
        };
        assert_eq!(pieces("Hello world"), ["Hello", " world"]);
        assert_eq!(pieces("don't STOP"), ["don't", " STOP"]);
        assert_eq!(pieces("x=12345"), ["x", "=", "123", "45"]);
        assert_eq!(pieces("a  b"), ["a", " ", " b"]);
        assert_eq!(pieces("a\n\nb"), ["a", "\n\n", "b"]);
        assert_eq!(pieces("CamelCaseWord"), ["Camel", "Case", "Word"]);
        assert_eq!(pieces("end.\n"), ["end", ".\n"]);
    }

    #[test]
    fn long_pieces_do_not_blow_up() {
        let t = tiny();
        let long = "the".repeat(20_000);
        let ids = t.encode(&long, false);
        assert_eq!(t.decode(&ids), long);
        let spaces = " ".repeat(50_000);
        assert_eq!(t.decode(&t.encode(&spaces, false)), spaces);
    }

    #[test]
    fn utf8_stream_never_splits_a_character() {
        let bytes = "a😀é".as_bytes();
        for split in 0..=bytes.len() {
            let mut s = Utf8Stream::default();
            let mut text = s.push(&bytes[..split]);
            text.push_str(&s.push(&bytes[split..]));
            text.push_str(&s.finish());
            assert_eq!(text, "a😀é", "split at {split}");
        }
        let mut s = Utf8Stream::default();
        assert_eq!(s.push(&[0xF0, 0x9F]), "");
        assert_eq!(s.finish(), "\u{FFFD}");
        assert_eq!(s.push(&[0xFF, b'x']), "\u{FFFD}x");
    }

    #[test]
    fn bad_vocabularies_are_refused() {
        let chars = byte_chars();
        let all: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
        let t: Vec<&str> = all.iter().map(String::as_str).collect();
        let ok_types = vec![1i64; t.len()];
        assert!(GgufBpe::from_parts(&t, &ok_types, &[], None, None, None).is_ok());
        assert!(GgufBpe::from_parts(&t[1..], &ok_types[1..], &[], None, None, None).is_err());
        assert!(GgufBpe::from_parts(&t, &ok_types[1..], &[], None, None, None).is_err());
        assert!(GgufBpe::from_parts(&t, &ok_types, &["nospace"], None, None, None).is_err());
        assert!(GgufBpe::from_parts(&t, &ok_types, &["zz yy"], None, None, None).is_err());
        assert!(GgufBpe::from_parts(&t, &ok_types, &[], Some(9999), None, None).is_err());
    }
}
