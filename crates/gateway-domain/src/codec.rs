//! The text side of a model family: how prompts become token ids and how generated ids become output events.
//!
//! A family supplies its tokenizer and the decoders (`crate::output`) that turn the generated token stream into
//! `OutputEvent`s: reasoning, answer text and whole tool calls. Everything after the decoder is the same for every
//! family. For gpt-oss the decoder reads Harmony channels and tool calls (see `harmony_family`).

use crate::output::{AtEndDecoder, AtEndPlan, LiveDecoder, LivePlan};
use std::sync::Arc;

/// Which prompt format and output grammar a served model uses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Family {
    /// Qwen3.5: ChatML prompt, `<think>` reasoning that the prompt opens, XML tool calls.
    Qwen35,
    /// gpt-oss: Harmony prompt, reasoning in the analysis channel, tool calls in the commentary channel.
    GptOss,
}

/// A sampler of a request that the worker of some models cannot carry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Sampler {
    TopK,
    MinP,
    RepetitionPenalty,
    FrequencyPenalty,
    PresencePenalty,
}

impl Sampler {
    /// The name of the request field, as an error names it.
    pub fn param(self) -> &'static str {
        match self {
            Self::TopK => "top_k",
            Self::MinP => "min_p",
            Self::RepetitionPenalty => "repetition_penalty",
            Self::FrequencyPenalty => "frequency_penalty",
            Self::PresencePenalty => "presence_penalty",
        }
    }
}

/// What a model's worker cannot sample: the samplers, in the order they are checked, and the words of the error a
/// client gets for asking for one of them.
#[derive(Clone, Copy, Debug)]
pub struct SamplingLimit {
    pub unsupported: &'static [Sampler],
    pub message: &'static str,
}

/// Tokenizer and output decoding of one model family.
pub trait TextCodec: Send + Sync {
    fn family(&self) -> Family;
    /// Token ids of `text`; `parse_special` turns special-token text (the template markers) into tokens.
    fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>, String>;
    /// The decoder of one generation whose text and calls are published as they complete.
    fn live_decoder<'a>(&self, plan: LivePlan<'a>) -> LiveDecoder<'a>;
    /// The decoder of one generation that is read once it has ended.
    fn at_end_decoder(&self, plan: AtEndPlan) -> AtEndDecoder;
    /// The model reasons whatever the request's effort says (gpt-oss always opens with its analysis channel).
    fn always_reasons(&self) -> bool {
        false
    }
    /// The samplers the model's worker cannot carry; `None`: it takes every sampler of the request.
    fn sampling_limit(&self) -> Option<SamplingLimit> {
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
    /// The text of `ids` (tests and tools; the Responses code reads output through the decoders of the codec).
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

    fn live_decoder<'a>(&self, plan: LivePlan<'a>) -> LiveDecoder<'a> {
        LiveDecoder::qwen(self.0.clone(), plan)
    }

    fn at_end_decoder(&self, plan: AtEndPlan) -> AtEndDecoder {
        AtEndDecoder::qwen(self.0.clone(), plan)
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
