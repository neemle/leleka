//! The tokenizer's hot path: a hand-written scanner for the pinned `qwen35` pre-tokenizer pattern and a table-driven
//! byte-level BPE over token ids.
//!
//! Neither changes what the tokenizer returns. The scanner is the pattern's seven alternatives written out with the
//! backtracking they imply (see [`Classes::piece_end`]); its Unicode classes (`\p{L}`, `\p{M}`, `\p{N}`, `\s`) are read
//! out of `regex-syntax`, the crate the regex engine resolves them with, so both agree by construction on every scalar
//! value (`tests/fast_path.rs` checks all of them in many contexts, plus fuzzed text, against the regex). The BPE keeps
//! the reference algorithm (repeatedly merge the lowest-ranked adjacent pair, leftmost on ties) but keeps symbols as
//! vocabulary ids and ranks in an open-addressing table instead of re-building strings and hashing them for every
//! comparison. A vocabulary for which the id-based merge could differ from the string-based one (a merge whose result
//! is not a vocabulary token, a byte with no token) disables the fast path: [`Fast::build`] returns `None` and the
//! string BPE stays in charge.

use std::collections::HashMap;

use regex_syntax::{
    ParserBuilder,
    hir::{Class, HirKind},
};

const LETTER: u8 = 1;
const MARK: u8 = 2;
const NUMBER: u8 = 4;
const SPACE: u8 = 8;
const LETTER_OR_MARK: u8 = LETTER | MARK;

/// Unicode classes of the pre-tokenizer pattern, as flag bits per scalar value.
pub struct Classes {
    ascii: [u8; 128],
    starts: Vec<u32>,
    flags: Vec<u8>,
}

const EMPTY: u64 = u64::MAX;

/// `(left id, right id) -> (rank, merged id)`, open addressing with a multiplicative hash.
struct PairTable {
    keys: Vec<u64>,
    values: Vec<(u32, u32)>,
    shift: u32,
}

const NO_RANK: u32 = u32::MAX;

pub struct Fast {
    pub classes: Classes,
    pairs: PairTable,
    byte_ids: [u32; 256],
}

/// Reusable buffers of one encoding call.
#[derive(Default)]
pub struct Scratch {
    parts: Vec<u32>,
    ranks: Vec<u32>,
}

mod unicode_ranges;
#[allow(unused_imports)]
pub use unicode_ranges::*;
mod piece_merging;
#[allow(unused_imports)]
pub use piece_merging::*;
