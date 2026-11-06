//! The text side of a model family: how prompts become token ids and generated ids become text.
//!
//! The Responses code was written for Qwen3.5 (ChatML prompt, `<think>` reasoning, `<tool_call>` XML).
//! A family supplies its tokenizer and a stateful decoder that turns the generated token stream into
//! that same markup, so the existing reasoning and tool-call parsing, validation, history and streaming
//! events work unchanged. For gpt-oss the decoder translates Harmony channels and tool calls
//! (see `harmony_family`).

use crate::output::{OutputDecoder, ReadPlan};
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
    /// The decoder of one generation that turns the generated ids into output events (see `crate::output`).
    fn output_decoder<'a>(&self, plan: ReadPlan<'a>) -> OutputDecoder<'a>;
    /// The model reasons whatever the request's effort says (gpt-oss always opens with its analysis channel).
    fn always_reasons(&self) -> bool {
        false
    }
    /// What the model's worker cannot sample, in the words of the error a client gets for asking for it; `None`: the
    /// model takes every sampler of the request.
    fn sampling_limit(&self) -> Option<&'static str> {
        None
    }
    /// Tokens that end the visible output of a generation (they are not part of the text).
    fn terminal_ids(&self) -> Vec<u32>;
    /// Token ids of a rendered prompt, the one tokenization used for generation and for counting. The template's own
    /// markers are special tokens; the default reads every special-token text as a token (Harmony).
    fn encode_prompt(&self, prompt: &str) -> Result<Vec<u32>, String> {
        self.encode(prompt, true)
    }
    /// The Qwen tokenizer behind this codec, for what only that family has (control-token marks, pictures, the
    /// reasoning budget, the runtime backend); `None` for the other families.
    fn qwen(&self) -> Option<&Arc<leleka_tokenizer::Tokenizer>> {
        None
    }
}

/// Decode a whole id sequence at once.
pub fn decode_all<C: TextCodec + ?Sized>(codec: &C, ids: &[u32]) -> Result<Vec<u8>, String> {
    let mut decoder = codec.decoder();
    let mut bytes = Vec::new();
    for id in ids {
        bytes.extend(decoder.push(*id)?);
    }
    bytes.extend(decoder.finish());
    Ok(bytes)
}

/// Qwen3.5 decodes token by token with no state.
struct QwenDecoder(Arc<leleka_tokenizer::Tokenizer>);

impl TokenDecoder for QwenDecoder {
    fn push(&mut self, id: u32) -> Result<Vec<u8>, String> {
        self.0.decode_bytes(&[id]).map_err(|e| e.to_string())
    }

    fn finish(&mut self) -> Vec<u8> {
        Vec::new()
    }
}

/// The Qwen tokenizer as a codec; hold it in an `Arc` and call [`qwen_codec`].
pub struct QwenCodec(Arc<leleka_tokenizer::Tokenizer>);

pub fn qwen_codec(tokenizer: leleka_tokenizer::Tokenizer) -> QwenCodec {
    QwenCodec(Arc::new(tokenizer))
}

/// The codec is the tokenizer plus the family's grammar; the Qwen-only code (control-token marks, pictures) reaches the
/// tokenizer through it.
impl std::ops::Deref for QwenCodec {
    type Target = leleka_tokenizer::Tokenizer;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// The codec over a tokenizer that is shared with other code (the runtime backend counts with the same one).
pub fn qwen_codec_shared(tokenizer: Arc<leleka_tokenizer::Tokenizer>) -> QwenCodec {
    QwenCodec(tokenizer)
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

    fn output_decoder<'a>(&self, plan: ReadPlan<'a>) -> OutputDecoder<'a> {
        OutputDecoder::qwen(self.0.clone(), plan)
    }

    /// Control-token text inside the messages is marked by the renderer and encoded as ordinary text
    /// ([`leleka_tokenizer::Tokenizer::encode_marked`]).
    fn encode_prompt(&self, prompt: &str) -> Result<Vec<u32>, String> {
        self.0.encode_marked(prompt).map_err(|e| e.to_string())
    }

    fn qwen(&self) -> Option<&Arc<leleka_tokenizer::Tokenizer>> {
        Some(&self.0)
    }

    fn terminal_ids(&self) -> Vec<u32> {
        ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|marker| self.0.special_id(marker))
            .collect()
    }
}
