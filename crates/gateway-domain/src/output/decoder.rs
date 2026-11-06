//! The decoder a family hands out for one generation: token ids in, [`OutputEvent`]s out.

use super::at_end::AtEndReader;
use super::event::{OutputError, OutputEvent};
use super::harmony::HarmonyDecoder;
use super::live::LiveReader;
use crate::codec::TokenDecoder;
use leleka_gateway_text::tool_output::Notes;
use leleka_worker_protocol::Finish;
use std::sync::Arc;

pub use super::at_end::AtEndPlan;
pub use super::live::LivePlan;

/// How the events of a generation are read.
pub enum ReadPlan<'a> {
    Live(LivePlan<'a>),
    AtEnd(AtEndPlan),
}

/// The bytes a family's tokens stand for.
enum Bytes {
    /// Qwen3.5: the tokenizer decodes one id at a time, with no state.
    Qwen(Arc<leleka_tokenizer::Tokenizer>),
    /// gpt-oss: the Harmony decoder keeps state and writes the Qwen-style markup.
    Harmony(HarmonyDecoder),
    /// A fixed byte per id, for the tests of the readers.
    #[cfg(test)]
    Script(Vec<u8>),
}

impl Bytes {
    fn push(&mut self, id: u32) -> Result<Vec<u8>, OutputError> {
        match self {
            Self::Qwen(tokenizer) => tokenizer
                .decode_bytes(&[id])
                .map_err(|error| OutputError::Decode(error.to_string())),
            Self::Harmony(decoder) => decoder.push(id).map_err(OutputError::Decode),
            #[cfg(test)]
            Self::Script(bytes) => bytes
                .get(id as usize)
                .map(|byte| vec![*byte])
                .ok_or_else(|| OutputError::Decode(format!("no token {id}"))),
        }
    }

    fn finish(&mut self) -> Vec<u8> {
        match self {
            Self::Qwen(_) => Vec::new(),
            Self::Harmony(decoder) => decoder.finish(),
            #[cfg(test)]
            Self::Script(_) => Vec::new(),
        }
    }
}

enum Reader<'a> {
    Live(LiveReader<'a>),
    AtEnd(AtEndReader),
}

/// The decoder of one generation.
pub struct OutputDecoder<'a> {
    bytes: Bytes,
    reader: Reader<'a>,
}

impl<'a> OutputDecoder<'a> {
    /// The decoder of a Qwen3.5 generation.
    pub fn qwen(tokenizer: Arc<leleka_tokenizer::Tokenizer>, plan: ReadPlan<'a>) -> Self {
        Self::with_bytes(Bytes::Qwen(tokenizer), plan)
    }

    /// The decoder of a gpt-oss generation.
    pub fn harmony(decoder: HarmonyDecoder, plan: ReadPlan<'a>) -> Self {
        Self::with_bytes(Bytes::Harmony(decoder), plan)
    }

    /// A decoder whose id `n` is byte `n` of `script`.
    #[cfg(test)]
    pub(super) fn scripted(script: &str, plan: ReadPlan<'a>) -> Self {
        Self::with_bytes(Bytes::Script(script.as_bytes().to_vec()), plan)
    }

    fn with_bytes(bytes: Bytes, plan: ReadPlan<'a>) -> Self {
        let reader = match plan {
            ReadPlan::Live(plan) => Reader::Live(LiveReader::new(plan)),
            ReadPlan::AtEnd(plan) => Reader::AtEnd(AtEndReader::new(plan)),
        };
        Self { bytes, reader }
    }

    /// The events one more generated token completes.
    pub fn push(&mut self, id: u32) -> Result<Vec<OutputEvent>, OutputError> {
        let bytes = self.bytes.push(id)?;
        match &mut self.reader {
            Reader::Live(reader) => reader.push(&bytes),
            Reader::AtEnd(reader) => Ok(reader.push(&bytes)),
        }
    }

    /// The generation ended with `finish`: the events that are left.
    pub fn finish(&mut self, finish: Finish) -> Result<Vec<OutputEvent>, OutputError> {
        match &mut self.reader {
            Reader::Live(reader) => reader.finish(finish),
            Reader::AtEnd(reader) => {
                let tail = self.bytes.finish();
                reader.finish(&tail, finish)
            }
        }
    }

    /// What was accepted although the template form of a tool call was not followed.
    pub fn notes(&self) -> &Notes {
        match &self.reader {
            Reader::Live(reader) => reader.notes(),
            Reader::AtEnd(reader) => reader.notes(),
        }
    }

    /// The text of a live reading so far, when the plan kept it.
    pub fn raw_text(&self) -> Option<&str> {
        match &self.reader {
            Reader::Live(reader) => reader.raw(),
            Reader::AtEnd(_) => None,
        }
    }

    /// Calls were accepted although the reasoning never closed (the reading at the end only).
    pub fn accepted_call_in_reasoning(&self) -> bool {
        match &self.reader {
            Reader::Live(_) => false,
            Reader::AtEnd(reader) => reader.call_in_reasoning(),
        }
    }

    /// The reasoning and the answer text as split at the end, when the plan kept them.
    pub fn split_text(&self) -> Option<(Option<&str>, &str)> {
        match &self.reader {
            Reader::Live(_) => None,
            Reader::AtEnd(reader) => reader.copy(),
        }
    }
}
