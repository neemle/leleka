//! The tokenizer's hot path: a hand-written scanner for the pinned `qwen35` pre-tokenizer pattern and a table-driven byte-level
//! BPE over token ids.
//!
//! Neither changes what the tokenizer returns. The scanner is the pattern's seven alternatives written out with the
//! backtracking they imply (see [`Classes::piece_end`]); its Unicode classes (`\p{L}`, `\p{M}`, `\p{N}`, `\s`) are read out
//! of `regex-syntax`, the crate the regex engine resolves them with, so both agree by construction on every scalar value
//! (`tests/fast_path.rs` checks all of them in many contexts, plus fuzzed text, against the regex). The BPE keeps the
//! reference algorithm (repeatedly merge the lowest-ranked adjacent pair, leftmost on ties) but keeps symbols as vocabulary
//! ids and ranks in an open-addressing table instead of re-building strings and hashing them for every comparison.
//! A vocabulary for which the id-based merge could differ from the string-based one (a merge whose result is not a vocabulary
//! token, a byte with no token) disables the fast path: [`Fast::build`] returns `None` and the string BPE stays in charge.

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

fn unicode_ranges(pattern: &str) -> Result<Vec<(u32, u32)>, String> {
    let hir = ParserBuilder::new()
        .build()
        .parse(pattern)
        .map_err(|e| e.to_string())?;
    match hir.kind() {
        HirKind::Class(Class::Unicode(class)) => Ok(class
            .iter()
            .map(|range| (range.start() as u32, range.end() as u32))
            .collect()),
        _ => Err(format!("{pattern} is not a Unicode class")),
    }
}

fn contains(ranges: &[(u32, u32)], code: u32) -> bool {
    let at = ranges.partition_point(|&(start, _)| start <= code);
    at > 0 && ranges[at - 1].1 >= code
}

/// Unicode classes of the pre-tokenizer pattern, as flag bits per scalar value.
pub struct Classes {
    ascii: [u8; 128],
    starts: Vec<u32>,
    flags: Vec<u8>,
}

impl Classes {
    pub fn new() -> Result<Self, String> {
        let sets = [
            (LETTER, unicode_ranges(r"\p{L}")?),
            (MARK, unicode_ranges(r"\p{M}")?),
            (NUMBER, unicode_ranges(r"\p{N}")?),
            (SPACE, unicode_ranges(r"\s")?),
        ];
        let flags_of = |code: u32| {
            sets.iter()
                .filter(|(_, ranges)| contains(ranges, code))
                .fold(0u8, |bits, (flag, _)| bits | flag)
        };
        let mut ascii = [0u8; 128];
        for (code, slot) in ascii.iter_mut().enumerate() {
            *slot = flags_of(code as u32);
        }
        let mut bounds = vec![0u32];
        for (_, ranges) in &sets {
            for &(start, end) in ranges {
                bounds.push(start);
                bounds.push(end + 1);
            }
        }
        bounds.sort_unstable();
        bounds.dedup();
        bounds.retain(|&b| b <= 0x10FFFF);
        let flags = bounds.iter().map(|&start| flags_of(start)).collect();
        Ok(Self {
            ascii,
            starts: bounds,
            flags,
        })
    }

    #[inline]
    fn flags_of(&self, c: char) -> u8 {
        let code = c as u32;
        if code < 128 {
            self.ascii[code as usize]
        } else {
            let at = self.starts.partition_point(|&start| start <= code);
            self.flags[at - 1]
        }
    }

    /// The character at byte offset `i`: (class flags, char, byte length).
    #[inline]
    fn at(&self, text: &str, i: usize) -> Option<(u8, char, usize)> {
        let byte = *text.as_bytes().get(i)?;
        if byte < 128 {
            Some((self.ascii[byte as usize], byte as char, 1))
        } else {
            let c = text[i..].chars().next()?;
            Some((self.flags_of(c), c, c.len_utf8()))
        }
    }

    #[inline]
    fn letters_end(&self, text: &str, mut i: usize) -> usize {
        while let Some((flags, _, len)) = self.at(text, i) {
            if flags & LETTER_OR_MARK == 0 {
                break;
            }
            i += len;
        }
        i
    }

    /// End of the pre-token that starts at byte `i` (`i < text.len()`), for the pattern
    ///
    /// ```text
    /// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
    /// |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    /// |\p{N}
    /// | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    /// |\s*[\r\n]+
    /// |\s+(?!\S)
    /// |\s+
    /// ```
    ///
    /// with leftmost-first alternation and backtracking quantifiers. Every scalar value falls in exactly one of letter/mark,
    /// number, symbol (none of the three and not white space) or white space, so some alternative always matches.
    pub fn piece_end(&self, text: &str, i: usize) -> usize {
        let bytes = text.as_bytes();
        let (flags, c, len) = self.at(text, i).expect("piece_end past the end");
        // 1: contractions
        if c == '\'' {
            let at = |k: usize| bytes.get(i + k).copied();
            match at(1) {
                Some(b's' | b'S' | b't' | b'T' | b'm' | b'M' | b'd' | b'D') => return i + 2,
                Some(b'r' | b'R' | b'v' | b'V') if matches!(at(2), Some(b'e' | b'E')) => {
                    return i + 3;
                }
                Some(b'l' | b'L') if matches!(at(2), Some(b'l' | b'L')) => return i + 3,
                _ => {}
            }
        }
        // 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ (a mark is both a possible prefix and a letter; either reading ends in the same place)
        if flags & LETTER_OR_MARK != 0 {
            return self.letters_end(text, i + len);
        }
        if c != '\r'
            && c != '\n'
            && flags & (LETTER | NUMBER) == 0
            && let Some((next, _, _)) = self.at(text, i + len)
            && next & LETTER_OR_MARK != 0
        {
            return self.letters_end(text, i + len);
        }
        // 3: \p{N}
        if flags & NUMBER != 0 {
            return i + len;
        }
        // 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let start = if c == ' ' { i + 1 } else { i };
        if let Some((first, _, _)) = self.at(text, start)
            && first & (SPACE | LETTER | MARK | NUMBER) == 0
        {
            let mut end = start;
            while let Some((f, _, l)) = self.at(text, end) {
                if f & (SPACE | LETTER | MARK | NUMBER) != 0 {
                    break;
                }
                end += l;
            }
            while matches!(bytes.get(end), Some(b'\r' | b'\n')) {
                end += 1;
            }
            return end;
        }
        // 5-7: white space. \s*[\r\n]+ ends at the last line break of the run; \s+(?!\S) gives the run back one character
        // unless the text ends; \s+ takes a lone character.
        debug_assert!(flags & SPACE != 0);
        let mut end = i;
        let mut last_break = 0;
        let mut last_len = 0;
        let mut count = 0;
        while let Some((f, ch, l)) = self.at(text, end) {
            if f & SPACE == 0 {
                break;
            }
            end += l;
            last_len = l;
            count += 1;
            if ch == '\r' || ch == '\n' {
                last_break = end;
            }
        }
        if last_break > 0 {
            return last_break;
        }
        if end == text.len() || count < 2 {
            return end;
        }
        end - last_len
    }
}

const EMPTY: u64 = u64::MAX;

/// `(left id, right id) -> (rank, merged id)`, open addressing with a multiplicative hash.
struct PairTable {
    keys: Vec<u64>,
    values: Vec<(u32, u32)>,
    shift: u32,
}

impl PairTable {
    fn with_capacity(entries: usize) -> Self {
        let slots = (entries * 2).max(16).next_power_of_two();
        Self {
            keys: vec![EMPTY; slots],
            values: vec![(0, 0); slots],
            shift: 64 - slots.trailing_zeros(),
        }
    }

    #[inline]
    fn slot(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    fn insert(&mut self, left: u32, right: u32, rank: u32, merged: u32) {
        let key = (u64::from(left) << 32) | u64::from(right);
        let mask = self.keys.len() - 1;
        let mut at = self.slot(key);
        while self.keys[at] != EMPTY {
            at = (at + 1) & mask;
        }
        self.keys[at] = key;
        self.values[at] = (rank, merged);
    }

    #[inline]
    fn get(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let key = (u64::from(left) << 32) | u64::from(right);
        let mask = self.keys.len() - 1;
        let mut at = self.slot(key);
        loop {
            let stored = self.keys[at];
            if stored == key {
                return Some(self.values[at]);
            }
            if stored == EMPTY {
                return None;
            }
            at = (at + 1) & mask;
        }
    }
}

const NO_RANK: u32 = u32::MAX;

pub struct Fast {
    pub classes: Classes,
    pairs: PairTable,
    byte_ids: [u32; 256],
}

impl Fast {
    /// `None` when the vocabulary is not one the id-based merge reproduces exactly (see the module notes).
    pub fn build(
        vocab: &HashMap<String, u32>,
        merges: &[(String, String)],
        byte_chars: &[char; 256],
    ) -> Option<Self> {
        let mut byte_ids = [0u32; 256];
        for (byte, ch) in byte_chars.iter().enumerate() {
            byte_ids[byte] = *vocab.get(ch.to_string().as_str())?;
        }
        let mut pairs = PairTable::with_capacity(merges.len());
        let mut joined = String::new();
        for (rank, (left, right)) in merges.iter().enumerate() {
            joined.clear();
            joined.push_str(left);
            joined.push_str(right);
            let merged = *vocab.get(joined.as_str())?;
            pairs.insert(
                *vocab.get(left.as_str())?,
                *vocab.get(right.as_str())?,
                u32::try_from(rank).ok()?,
                merged,
            );
        }
        let classes = Classes::new().ok()?;
        Some(Self {
            classes,
            pairs,
            byte_ids,
        })
    }

    /// Byte-level BPE of one pre-token.
    pub fn encode_piece(&self, piece: &[u8], out: &mut Vec<u32>, scratch: &mut Scratch) {
        if piece.len() == 1 {
            out.push(self.byte_ids[piece[0] as usize]);
            return;
        }
        let parts = &mut scratch.parts;
        let ranks = &mut scratch.ranks;
        parts.clear();
        parts.extend(piece.iter().map(|&byte| self.byte_ids[byte as usize]));
        if parts.len() > 48 {
            self.merge_long(parts);
            out.extend_from_slice(parts);
            return;
        }
        ranks.clear();
        for pair in parts.windows(2) {
            ranks.push(
                self.pairs
                    .get(pair[0], pair[1])
                    .map_or(NO_RANK, |(rank, _)| rank),
            );
        }
        loop {
            let mut best = NO_RANK;
            let mut at = 0;
            for (index, &rank) in ranks.iter().enumerate() {
                if rank < best {
                    best = rank;
                    at = index;
                }
            }
            if best == NO_RANK {
                break;
            }
            let (_, merged) = self
                .pairs
                .get(parts[at], parts[at + 1])
                .expect("ranked pair is in the table");
            parts[at] = merged;
            parts.remove(at + 1);
            ranks.remove(at);
            if at > 0 {
                ranks[at - 1] = self
                    .pairs
                    .get(parts[at - 1], parts[at])
                    .map_or(NO_RANK, |(rank, _)| rank);
            }
            if at + 1 < parts.len() {
                ranks[at] = self
                    .pairs
                    .get(parts[at], parts[at + 1])
                    .map_or(NO_RANK, |(rank, _)| rank);
            }
        }
        out.extend_from_slice(parts);
    }

    /// The linked-list and heap form for long pieces (the same merge order: lowest rank first, leftmost on ties).
    fn merge_long(&self, parts: &mut Vec<u32>) {
        use std::{cmp::Reverse, collections::BinaryHeap};
        type MergeQueue = BinaryHeap<Reverse<(u32, u32, u32, u32, u32)>>;
        let n = parts.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<isize> = (0..n as isize).map(|i| i - 1).collect();
        let mut alive = vec![true; n];
        let mut version = vec![0u32; n];
        let mut queue: MergeQueue = BinaryHeap::new();
        let push = |queue: &mut MergeQueue,
                    parts: &[u32],
                    next: &[usize],
                    version: &[u32],
                    left: usize| {
            let right = next[left];
            if right < n
                && let Some((rank, _)) = self.pairs.get(parts[left], parts[right])
            {
                queue.push(Reverse((
                    rank,
                    left as u32,
                    right as u32,
                    version[left],
                    version[right],
                )));
            }
        };
        for left in 0..n.saturating_sub(1) {
            push(&mut queue, parts, &next, &version, left);
        }
        while let Some(Reverse((_, left, right, left_version, right_version))) = queue.pop() {
            let (left, right) = (left as usize, right as usize);
            if !alive[left]
                || !alive[right]
                || next[left] != right
                || version[left] != left_version
                || version[right] != right_version
            {
                continue;
            }
            let (_, merged) = self
                .pairs
                .get(parts[left], parts[right])
                .expect("queued pair is in the table");
            parts[left] = merged;
            alive[right] = false;
            next[left] = next[right];
            version[left] += 1;
            if next[left] < n {
                prev[next[left]] = left as isize;
            }
            push(&mut queue, parts, &next, &version, left);
            if prev[left] >= 0 {
                push(&mut queue, parts, &next, &version, prev[left] as usize);
            }
        }
        let mut result = Vec::with_capacity(n);
        let mut current = 0usize;
        while current < n {
            result.push(parts[current]);
            current = next[current];
        }
        *parts = result;
    }
}

/// Reusable buffers of one encoding call.
#[derive(Default)]
pub struct Scratch {
    parts: Vec<u32>,
    ranks: Vec<u32>,
}
