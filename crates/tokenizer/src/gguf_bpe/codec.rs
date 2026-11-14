//! `GgufBpe` as a codec: build it from a GGUF vocabulary or from parts, encode text to token ids, decode ids and bytes
//! back to text, and look tokens up.
//! Apart from `symbols` and `build`, which hold the vocabulary tables; this file is the public use of them.

#[allow(unused_imports)]
use super::{build, symbols::Symbols, *};

impl GgufBpe {
    /// Read the tokenizer from the metadata of a GGUF file.
    pub fn from_gguf(g: &Gguf) -> Result<Self, TokenizerError> {
        build::check_model(g)?;
        let tokens = build::string_list(g, "tokenizer.ggml.tokens")?;
        let merges = build::string_list(g, "tokenizer.ggml.merges")?;
        let types = build::token_types(g, tokens.len())?;
        let special_id = |key: &str| g.get_u64(key).and_then(|v| u32::try_from(v).ok());
        let specials = SpecialIds {
            bos: special_id("tokenizer.ggml.bos_token_id"),
            eos: special_id("tokenizer.ggml.eos_token_id"),
            pad: special_id("tokenizer.ggml.padding_token_id"),
        };
        Self::from_parts(&tokens, &types, &merges, specials)
    }

    /// Build from the vocabulary pieces (`merges` are `"left right"` strings).
    pub fn from_parts(
        tokens: &[&str],
        types: &[i64],
        merges: &[&str],
        special_ids: SpecialIds,
    ) -> Result<Self, TokenizerError> {
        let SpecialIds { bos, eos, pad } = special_ids;
        let vocabulary = build::vocabulary(tokens, types, merges)?;
        let is_special = build::special_flags(types);
        let specials = build::special_matcher(tokens, types)?;
        let pattern = build::pre_tokenizer()?;
        build::check_special_ids(tokens.len(), [bos, eos, pad])?;
        Ok(Self {
            tokens: tokens.iter().map(|t| (*t).to_owned()).collect(),
            ids: vocabulary.ids,
            merges: vocabulary.merges,
            pattern,
            specials,
            is_special,
            byte_char: vocabulary.byte_char,
            char_byte: vocabulary.char_byte,
            byte_id: vocabulary.byte_id,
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

    pub(super) fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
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
    pub(super) fn merge_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut ids: Vec<u32> = piece
            .bytes()
            .map(|b| self.byte_id[usize::from(b)])
            .collect();
        let n = ids.len();
        if n <= 1 {
            out.extend(ids);
            return;
        }
        let mut symbols = Symbols::new(n);
        self.merge_by_rank(&mut ids, &mut symbols);
        symbols.collect_into(&ids, out);
    }

    /// Join the lowest-ranked pair until none is left.
    fn merge_by_rank(&self, ids: &mut [u32], symbols: &mut Symbols) {
        let n = ids.len();
        let mut heap = BinaryHeap::new();
        for i in 0..n - 1 {
            self.queue_merge(&mut heap, i, i + 1, ids);
        }
        while let Some(Reverse((_, left, left_id, right_id))) = heap.pop() {
            let right = symbols.next[left];
            // stale entries: a symbol changed or died since the pair was queued
            if symbols.is_stale(left, right) || ids[left] != left_id || ids[right] != right_id {
                continue;
            }
            let (_, merged) = self.merges[&(left_id, right_id)];
            ids[left] = merged;
            symbols.absorb(left, right);
            if symbols.prev[left] != usize::MAX {
                self.queue_merge(&mut heap, symbols.prev[left], left, ids);
            }
            if symbols.next[left] < n {
                self.queue_merge(&mut heap, left, symbols.next[left], ids);
            }
        }
    }

    fn queue_merge(
        &self,
        heap: &mut BinaryHeap<Reverse<(u32, usize, u32, u32)>>,
        left: usize,
        right: usize,
        ids: &[u32],
    ) {
        if let Some((rank, _)) = self.merges.get(&(ids[left], ids[right])) {
            heap.push(Reverse((*rank, left, ids[left], ids[right])));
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
