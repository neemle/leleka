//! Decoding ids to bytes and text through the per-id byte table.

use super::{HashMap, Result, Tokenizer};

/// The bytes of every token, flat, for decoding without a hash lookup per character.
pub(super) struct DecodeTable {
    pub(super) bytes: Vec<u8>,
    pub(super) starts: Vec<u32>,
    /// Tokens with a character outside the byte alphabet (decoding them is an error, as it always was).
    pub(super) outside: Vec<bool>,
}

impl DecodeTable {
    pub(super) fn new(tokens: &[String], char_bytes: &HashMap<char, u8>) -> Self {
        let mut bytes = Vec::new();
        let mut starts = Vec::with_capacity(tokens.len() + 1);
        let mut outside = Vec::with_capacity(tokens.len());
        for token in tokens {
            starts.push(bytes.len() as u32);
            let mark = bytes.len();
            let mut bad = false;
            for ch in token.chars() {
                match char_bytes.get(&ch) {
                    Some(&byte) => bytes.push(byte),
                    None => {
                        bad = true;
                        break;
                    }
                }
            }
            if bad {
                bytes.truncate(mark);
            }
            outside.push(bad);
        }
        starts.push(bytes.len() as u32);
        Self { bytes, starts, outside }
    }

    #[cfg(test)]
    pub(super) fn empty() -> Self {
        Self {
            bytes: Vec::new(),
            starts: vec![0],
            outside: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn token(&self, id: u32) -> Result<&[u8]> {
        let index = id as usize;
        if index >= self.outside.len() {
            return Err("token ID exceeds vocabulary".into());
        }
        if self.outside[index] {
            return Err("token is outside byte alphabet".into());
        }
        Ok(&self.bytes[self.starts[index] as usize..self.starts[index + 1] as usize])
    }
}

impl Tokenizer {
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(ids)?).into_owned())
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(self.decode_table.token(id)?);
        }
        Ok(bytes)
    }

    /// Whether `ids` decode to exactly `text`, without building the decoded bytes. An id that cannot be decoded is
    /// `false`.
    pub fn decodes_to(&self, ids: &[u32], text: &[u8]) -> bool {
        let mut at = 0;
        for &id in ids {
            let Ok(token) = self.decode_table.token(id) else {
                return false;
            };
            if text.len() - at < token.len() || &text[at..at + token.len()] != token {
                return false;
            }
            at += token.len();
        }
        at == text.len()
    }
}
