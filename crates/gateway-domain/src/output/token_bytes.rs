//! The bytes a family's generated tokens stand for, shared by both readings.

use super::event::{GENERATION_ENDED, OutputError};
use super::harmony::HarmonyDecoder;
use std::sync::Arc;

pub(super) enum TokenBytes {
    /// Qwen3.5: the tokenizer decodes one id at a time, with no state.
    Qwen(Arc<leleka_tokenizer::Tokenizer>),
    /// gpt-oss: the Harmony decoder keeps state and writes the Qwen-style markup.
    Harmony(HarmonyDecoder),
    /// A fixed byte string per id, for the tests of the readers.
    #[cfg(test)]
    Script(Vec<Vec<u8>>),
}

impl TokenBytes {
    /// A script whose id `n` is byte `n` of `text`.
    #[cfg(test)]
    pub(super) fn script(text: &str) -> Self {
        Self::Script(text.bytes().map(|byte| vec![byte]).collect())
    }

    pub(super) fn push(&mut self, id: u32) -> Result<Vec<u8>, OutputError> {
        match self {
            Self::Qwen(tokenizer) => tokenizer
                .decode_bytes(&[id])
                .map_err(|error| OutputError::Decode(error.to_string())),
            Self::Harmony(decoder) => decoder.push(id).map_err(OutputError::Decode),
            #[cfg(test)]
            Self::Script(tokens) => tokens
                .get(id as usize)
                .cloned()
                .ok_or_else(|| OutputError::Decode(format!("no token {id}"))),
        }
    }

    /// The bytes the decoder held back when the generation ended.
    pub(super) fn drain_tail(&mut self) -> Vec<u8> {
        match self {
            Self::Qwen(_) => Vec::new(),
            Self::Harmony(decoder) => decoder.finish(),
            #[cfg(test)]
            Self::Script(_) => Vec::new(),
        }
    }
}

/// A generation ends once: nothing may be pushed or finished after that.
pub(super) fn ensure_open(ended: bool) -> Result<(), OutputError> {
    if ended {
        return Err(OutputError::Decode(GENERATION_ENDED.into()));
    }
    Ok(())
}
