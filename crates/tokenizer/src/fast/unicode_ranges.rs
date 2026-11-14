//! Character classes of the fast pre-tokenizer: Unicode letter, mark, number and space ranges flattened into an ASCII
//! table plus sorted boundaries, the pre-token splitting rules built on them, and the open-addressing merge-pair table.

use super::{Class, Classes, EMPTY, HirKind, LETTER, LETTER_OR_MARK, MARK, NUMBER, PairTable, ParserBuilder, SPACE};

pub(super) fn unicode_ranges(pattern: &str) -> Result<Vec<(u32, u32)>, String> {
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

pub(super) fn contains(ranges: &[(u32, u32)], code: u32) -> bool {
    let at = ranges.partition_point(|&(start, _)| start <= code);
    at > 0 && ranges[at - 1].1 >= code
}

type ClassSets = [(u8, Vec<(u32, u32)>); 4];

fn class_flags(sets: &ClassSets, code: u32) -> u8 {
    sets.iter()
        .filter(|(_, ranges)| contains(ranges, code))
        .fold(0u8, |bits, (flag, _)| bits | flag)
}

/// Every code point where the class flags may change, sorted and without duplicates.
fn class_bounds(sets: &ClassSets) -> Vec<u32> {
    let mut bounds = vec![0u32];
    for (_, ranges) in sets {
        for &(start, end) in ranges {
            bounds.push(start);
            bounds.push(end + 1);
        }
    }
    bounds.sort_unstable();
    bounds.dedup();
    bounds.retain(|&b| b <= 0x10FFFF);
    bounds
}

impl Classes {
    pub fn new() -> Result<Self, String> {
        let sets: ClassSets = [
            (LETTER, unicode_ranges(r"\p{L}")?),
            (MARK, unicode_ranges(r"\p{M}")?),
            (NUMBER, unicode_ranges(r"\p{N}")?),
            (SPACE, unicode_ranges(r"\s")?),
        ];
        let mut ascii = [0u8; 128];
        for (code, slot) in ascii.iter_mut().enumerate() {
            *slot = class_flags(&sets, code as u32);
        }
        let bounds = class_bounds(&sets);
        let flags = bounds.iter().map(|&start| class_flags(&sets, start)).collect();
        Ok(Self {
            ascii,
            starts: bounds,
            flags,
        })
    }

    #[inline]
    pub(super) fn flags_of(&self, c: char) -> u8 {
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
    pub(super) fn at(&self, text: &str, i: usize) -> Option<(u8, char, usize)> {
        let byte = *text.as_bytes().get(i)?;
        if byte < 128 {
            Some((self.ascii[byte as usize], byte as char, 1))
        } else {
            let c = text[i..].chars().next()?;
            Some((self.flags_of(c), c, c.len_utf8()))
        }
    }

    #[inline]
    pub(super) fn letters_end(&self, text: &str, mut i: usize) -> usize {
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
    /// with leftmost-first alternation and backtracking quantifiers. Every scalar value falls in exactly one of
    /// letter/mark, number, symbol (none of the three and not white space) or white space, so some alternative always
    /// matches.
    pub fn piece_end(&self, text: &str, i: usize) -> usize {
        let (flags, c, len) = self.at(text, i).expect("piece_end past the end");
        if c == '\''
            && let Some(end) = contraction_end(text.as_bytes(), i)
        {
            return end;
        }
        if let Some(end) = self.prefixed_letters_end(text, i, (flags, c, len)) {
            return end;
        }
        if flags & NUMBER != 0 {
            return i + len;
        }
        if let Some(end) = self.symbols_end(text, i, c) {
            return end;
        }
        debug_assert!(flags & SPACE != 0);
        self.white_space_end(text, i)
    }

    /// 2: `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` (a mark is both a possible prefix and a letter; either reading ends in the
    /// same place).
    #[inline]
    fn prefixed_letters_end(&self, text: &str, i: usize, (flags, c, len): (u8, char, usize)) -> Option<usize> {
        if flags & LETTER_OR_MARK != 0 {
            return Some(self.letters_end(text, i + len));
        }
        if c != '\r'
            && c != '\n'
            && flags & (LETTER | NUMBER) == 0
            && let Some((next, _, _)) = self.at(text, i + len)
            && next & LETTER_OR_MARK != 0
        {
            return Some(self.letters_end(text, i + len));
        }
        None
    }

    /// 4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
    #[inline]
    fn symbols_end(&self, text: &str, i: usize, c: char) -> Option<usize> {
        let start = if c == ' ' { i + 1 } else { i };
        let (first, _, _) = self.at(text, start)?;
        if first & (SPACE | LETTER | MARK | NUMBER) != 0 {
            return None;
        }
        let mut end = start;
        while let Some((f, _, l)) = self.at(text, end) {
            if f & (SPACE | LETTER | MARK | NUMBER) != 0 {
                break;
            }
            end += l;
        }
        while matches!(text.as_bytes().get(end), Some(b'\r' | b'\n')) {
            end += 1;
        }
        Some(end)
    }

    /// 5-7: white space. `\s*[\r\n]+` ends at the last line break of the run; `\s+(?!\S)` gives the run back one
    /// character unless the text ends; `\s+` takes a lone character.
    #[inline]
    fn white_space_end(&self, text: &str, i: usize) -> usize {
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

/// 1: contractions
#[inline]
fn contraction_end(bytes: &[u8], i: usize) -> Option<usize> {
    let at = |k: usize| bytes.get(i + k).copied();
    match at(1) {
        Some(b's' | b'S' | b't' | b'T' | b'm' | b'M' | b'd' | b'D') => Some(i + 2),
        Some(b'r' | b'R' | b'v' | b'V') if matches!(at(2), Some(b'e' | b'E')) => Some(i + 3),
        Some(b'l' | b'L') if matches!(at(2), Some(b'l' | b'L')) => Some(i + 3),
        _ => None,
    }
}

impl PairTable {
    pub(super) fn with_capacity(entries: usize) -> Self {
        let slots = (entries * 2).max(16).next_power_of_two();
        Self {
            keys: vec![EMPTY; slots],
            values: vec![(0, 0); slots],
            shift: 64 - slots.trailing_zeros(),
        }
    }

    #[inline]
    pub(super) fn slot(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    pub(super) fn insert(&mut self, left: u32, right: u32, rank: u32, merged: u32) {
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
    pub(super) fn get(&self, left: u32, right: u32) -> Option<(u32, u32)> {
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
