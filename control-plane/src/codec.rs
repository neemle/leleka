//! The text side of a model family: how prompts become token ids and generated ids become text.
//!
//! The Responses code was written for Qwen3.5 (ChatML prompt, `<think>` reasoning, `<tool_call>` XML).
//! A family supplies its tokenizer and a stateful decoder that turns the generated token stream into
//! that same markup, so the existing reasoning and tool-call parsing, validation, history and streaming
//! events work unchanged. For gpt-oss the decoder translates Harmony channels and tool calls
//! (see `harmony_family`).

use std::sync::Arc;

/// Which prompt format and output grammar a served model uses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Family {
    /// Qwen3.5: ChatML prompt, `<think>` reasoning that the prompt opens, XML tool calls.
    Qwen35,
    /// gpt-oss: Harmony prompt, reasoning in the analysis channel, tool calls in the commentary channel.
    GptOss,
}

/// Turns generated token ids into text bytes, keeping whatever state the family's grammar needs.
pub trait TokenDecoder: Send {
    /// The bytes for one more generated token.
    fn push(&mut self, id: u32) -> Result<Vec<u8>, String>;
    /// The generation ended: any bytes the decoder was holding back.
    fn finish(&mut self) -> Vec<u8>;
}

/// Tokenizer and output decoding of one model family.
pub trait TextCodec: Send + Sync {
    fn family(&self) -> Family;
    /// Token ids of `text`; `parse_special` turns special-token text (the template markers) into tokens.
    fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>, String>;
    /// A fresh decoder for one generation.
    fn decoder(&self) -> Box<dyn TokenDecoder>;
    /// Tokens that end the visible output of a generation (they are not part of the text).
    fn terminal_ids(&self) -> Vec<u32>;
}

/// Decode a whole id sequence at once.
pub fn decode_all(codec: &dyn TextCodec, ids: &[u32]) -> Result<Vec<u8>, String> {
    let mut decoder = codec.decoder();
    let mut bytes = Vec::new();
    for id in ids {
        bytes.extend(decoder.push(*id)?);
    }
    bytes.extend(decoder.finish());
    Ok(bytes)
}

/// Qwen3.5 decodes token by token with no state.
struct QwenDecoder(Arc<crate::tokenizer::Tokenizer>);

impl TokenDecoder for QwenDecoder {
    fn push(&mut self, id: u32) -> Result<Vec<u8>, String> {
        self.0.decode_bytes(&[id]).map_err(|e| e.to_string())
    }

    fn finish(&mut self) -> Vec<u8> {
        Vec::new()
    }
}

/// The Qwen tokenizer as a codec; hold it in an `Arc` and call [`qwen_codec`].
pub struct QwenCodec(Arc<crate::tokenizer::Tokenizer>);

pub fn qwen_codec(tokenizer: crate::tokenizer::Tokenizer) -> QwenCodec {
    QwenCodec(Arc::new(tokenizer))
}

impl QwenCodec {
    /// The text of `ids` (tests and tools; the Responses code decodes through [`TextCodec::decoder`]).
    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        self.0.decode(ids).map_err(|e| e.to_string())
    }
}

impl TextCodec for QwenCodec {
    fn family(&self) -> Family {
        Family::Qwen35
    }

    fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>, String> {
        self.0
            .encode(text, parse_special)
            .map_err(|e| e.to_string())
    }

    fn decoder(&self) -> Box<dyn TokenDecoder> {
        Box::new(QwenDecoder(self.0.clone()))
    }

    fn terminal_ids(&self) -> Vec<u32> {
        ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|marker| self.0.special_id(marker))
            .collect()
    }
}
