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

/// The ids of the special tokens the model declares (`None`: the file declares none).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecialIds {
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub pad: Option<u32>,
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

/// Turns a stream of token bytes into text deltas that never split a UTF-8 character.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

#[cfg(test)]
mod tests;

mod build;
mod tokenizer_error_display_error;
#[allow(unused_imports)]
pub use tokenizer_error_display_error::*;
mod gguf_bpe_methods;
#[allow(unused_imports)]
pub use gguf_bpe_methods::*;
mod symbols;
mod utf8_stream;
#[allow(unused_imports)]
pub use utf8_stream::*;
