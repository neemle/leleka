//! The gpt-oss model family: its tokenizer and the decoder that turns Harmony output into the markup
//! the Responses code already understands.
//!
//! The generation is a sequence of Harmony messages (analysis, commentary, final). The decoder
//! translates it into the Qwen-style text the existing code parses: the reasoning text first (the
//! output is taken to start inside a `<think>` block, as for Qwen), then `</think>`, then the answer
//! text and one `<tool_call>` block per function call. That keeps the validation of tool names and
//! arguments, the history, and the streaming events in one place.

use std::path::Path;
use std::sync::Arc;

use leleka_harmony::{Event, HarmonyParser, Piece, SENTINELS, Special};
use leleka_tokenizer::gguf_bpe::{GgufBpe, Utf8Stream};
use serde_json::Value;

use crate::codec::{Family, TextCodec, TokenDecoder};

/// Tokens that end the visible output of a generation.
const TERMINAL_MARKERS: [&str; 3] = ["<|return|>", "<|call|>", "<|endoftext|>"];

pub struct GptOssCodec {
    bpe: Arc<GgufBpe>,
    terminal: Vec<u32>,
    /// Sentinel character and the special token it stands for (see `leleka_harmony::SENTINELS`).
    markers: Vec<(char, u32)>,
}

impl GptOssCodec {
    pub fn new(bpe: GgufBpe) -> Result<Self, String> {
        let terminal: Vec<u32> = TERMINAL_MARKERS
            .iter()
            .filter_map(|marker| bpe.token_id(marker))
            .collect();
        if terminal.is_empty() {
            return Err("the vocabulary has no end-of-generation token".into());
        }
        let markers = SENTINELS
            .iter()
            .map(|(character, marker)| {
                bpe.token_id(marker)
                    .map(|id| (*character, id))
                    .ok_or_else(|| format!("the vocabulary lacks {marker}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            bpe: Arc::new(bpe),
            terminal,
            markers,
        })
    }

    /// Read the tokenizer from the vocabulary stored in a GGUF file.
    pub fn from_gguf(path: &Path) -> Result<Self, String> {
        let size = std::fs::metadata(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?
            .len();
        let file = std::fs::File::open(path)
            .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let gguf = leleka_gguf::Gguf::read(std::io::BufReader::with_capacity(1 << 20, file), size)
            .map_err(|e| format!("invalid GGUF {}: {e}", path.display()))?;
        Self::new(GgufBpe::from_gguf(&gguf).map_err(|e| e.to_string())?)
    }
}

impl TextCodec for GptOssCodec {
    fn family(&self) -> Family {
        Family::GptOss
    }

    /// With `parse_special`, only the sentinel characters the Harmony renderer writes for its markers
    /// become special tokens; marker-looking text from the client stays ordinary text.
    fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>, String> {
        if !parse_special {
            return Ok(self.bpe.encode(text, false));
        }
        let mut ids = Vec::new();
        let mut segment = String::new();
        for c in text.chars() {
            if let Some((_, id)) = self.markers.iter().find(|(s, _)| *s == c) {
                ids.extend(self.bpe.encode(&segment, false));
                segment.clear();
                ids.push(*id);
            } else {
                segment.push(c);
            }
        }
        ids.extend(self.bpe.encode(&segment, false));
        Ok(ids)
    }

    fn decoder(&self) -> Box<dyn TokenDecoder> {
        Box::new(HarmonyDecoder::new(self.bpe.clone()))
    }

    fn terminal_ids(&self) -> Vec<u32> {
        self.terminal.clone()
    }
}

/// The tool call being collected: its name and the argument text received so far.
struct OpenCall {
    name: String,
    arguments: String,
}

/// Translates the generated Harmony token stream to Qwen-style markup, token by token.
pub struct HarmonyDecoder {
    bpe: Arc<GgufBpe>,
    parser: HarmonyParser,
    utf8: Utf8Stream,
    /// Output so far is still inside the (virtual) `<think>` block.
    thinking: bool,
    /// Some answer text or tool call has been written.
    answered: bool,
    /// An analysis message ended without any answer after it.
    reasoning_closed: bool,
    /// The previous message ended: separate the next answer text from the last one.
    message_break: bool,
    call: Option<OpenCall>,
}

impl HarmonyDecoder {
    pub fn new(bpe: Arc<GgufBpe>) -> Self {
        Self {
            bpe,
            parser: HarmonyParser::new(),
            utf8: Utf8Stream::default(),
            thinking: true,
            answered: false,
            reasoning_closed: false,
            message_break: false,
            call: None,
        }
    }

    fn close_thinking(&mut self, out: &mut String) {
        if self.thinking {
            out.push_str("</think>\n\n");
            self.thinking = false;
        }
    }

    fn translate(&mut self, events: Vec<Event>, out: &mut String) -> Result<(), String> {
        for event in events {
            match event {
                Event::Reasoning(text) => {
                    // reasoning after the answer started has nowhere to go; it is hidden anyway
                    if self.thinking {
                        out.push_str(&text);
                    }
                }
                Event::Content(text) => {
                    self.close_thinking(out);
                    if self.answered && self.message_break {
                        out.push_str("\n\n");
                    }
                    self.answered = true;
                    self.message_break = false;
                    out.push_str(&text);
                }
                Event::ToolCallStart { name, .. } => {
                    self.close_thinking(out);
                    if self.answered {
                        out.push_str("\n\n");
                    }
                    self.answered = true;
                    self.message_break = false;
                    self.call = Some(OpenCall {
                        name,
                        arguments: String::new(),
                    });
                }
                Event::ToolCallArguments(text) => {
                    if let Some(call) = &mut self.call {
                        call.arguments.push_str(&text);
                    }
                }
                Event::ToolCallEnd => self.finish_call(out)?,
                Event::Returned | Event::Called => {}
            }
        }
        Ok(())
    }

    fn finish_call(&mut self, out: &mut String) -> Result<(), String> {
        if let Some(call) = self.call.take() {
            out.push_str(&tool_markup(&call.name, &call.arguments)?);
        }
        Ok(())
    }
}

/// The `<tool_call>` block for a function call with JSON arguments.
fn tool_markup(name: &str, arguments: &str) -> Result<String, String> {
    let text = if arguments.trim().is_empty() {
        "{}"
    } else {
        arguments
    };
    let value: Value = serde_json::from_str(text)
        .map_err(|_| format!("the arguments of the call to {name} are not valid JSON"))?;
    let object = value
        .as_object()
        .ok_or_else(|| format!("the arguments of the call to {name} are not a JSON object"))?;
    let mut markup = format!("<tool_call>\n<function={name}>\n");
    for (parameter, value) in object {
        if parameter.is_empty()
            || !parameter
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
        {
            return Err(format!(
                "the call to {name} has an argument name that cannot be passed on"
            ));
        }
        markup.push_str("<parameter=");
        markup.push_str(parameter);
        markup.push_str(">\n");
        match value.as_str() {
            Some(text) => markup.push_str(text),
            None => markup.push_str(&value.to_string()),
        }
        markup.push_str("\n</parameter>\n");
    }
    markup.push_str("</function>\n</tool_call>");
    Ok(markup)
}

impl TokenDecoder for HarmonyDecoder {
    fn push(&mut self, id: u32) -> Result<Vec<u8>, String> {
        let mut out = String::new();
        if self.bpe.is_special(id) {
            let marker = Special::from_token_text(self.bpe.token_text(id).unwrap_or(""));
            // a special token cuts any incomplete character
            let pending = self.utf8.finish();
            if !pending.is_empty() {
                let events = self.parser.push(Piece::Text(&pending));
                self.translate(events, &mut out)?;
            }
            if marker == Special::End {
                self.message_break = true;
                if !self.answered {
                    self.reasoning_closed = true;
                }
            }
            let events = self.parser.push(Piece::Special(marker));
            self.translate(events, &mut out)?;
        } else {
            let bytes = self.bpe.decode_bytes(&[id]);
            let text = self.utf8.push(&bytes);
            if !text.is_empty() {
                let events = self.parser.push(Piece::Text(&text));
                self.translate(events, &mut out)?;
            }
        }
        Ok(out.into_bytes())
    }

    /// The generation ended: close the open tool call (its closing marker is a terminal token the caller
    /// never passes in) and, if the model only reasoned, the reasoning block.
    fn finish(&mut self) -> Vec<u8> {
        let mut out = String::new();
        let pending = self.utf8.finish();
        if !pending.is_empty() {
            let events = self.parser.push(Piece::Text(&pending));
            let _ = self.translate(events, &mut out);
        }
        let events = self.parser.finish();
        let _ = self.translate(events, &mut out);
        if self.call.is_some() {
            // a call cut off before its end is dropped by an invalid-JSON error here
            let _ = self.finish_call(&mut out);
        }
        if self.thinking && self.reasoning_closed && !self.answered {
            out.push_str("</think>\n\n");
            self.thinking = false;
        }
        out.into_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny vocabulary: the byte tokens, a few merges, and the Harmony markers as control tokens.
    fn codec() -> GptOssCodec {
        let chars = leleka_tokenizer::gguf_bpe::byte_alphabet();
        let mut tokens: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
        let mut types = vec![1i64; 256];
        for marker in [
            "<|start|>",
            "<|end|>",
            "<|message|>",
            "<|channel|>",
            "<|call|>",
            "<|return|>",
            "<|constrain|>",
            "<|endoftext|>",
        ] {
            tokens.push(marker.to_owned());
            types.push(3);
        }
        let t: Vec<&str> = tokens.iter().map(String::as_str).collect();
        GptOssCodec::new(GgufBpe::from_parts(&t, &types, &[], None, None, None).unwrap()).unwrap()
    }

    /// Token ids for a script of text and markers.
    fn script(c: &GptOssCodec, parts: &[&str]) -> Vec<u32> {
        let mut ids = Vec::new();
        for part in parts {
            match c.bpe.token_id(part) {
                Some(id) if part.starts_with("<|") => ids.push(id),
                _ => ids.extend(c.bpe.encode(part, false)),
            }
        }
        ids
    }

    fn decode(c: &GptOssCodec, ids: &[u32]) -> String {
        String::from_utf8(crate::codec::decode_all(c, ids).unwrap()).unwrap()
    }

    #[test]
    fn reasoning_then_an_answer_becomes_think_markup() {
        let c = codec();
        let ids = script(
            &c,
            &[
                "<|channel|>",
                "analysis",
                "<|message|>",
                "Let me think.",
                "<|end|>",
                "<|start|>",
                "assistant",
                "<|channel|>",
                "final",
                "<|message|>",
                "Paris.",
            ],
        );
        assert_eq!(decode(&c, &ids), "Let me think.</think>\n\nParis.");
    }

    #[test]
    fn an_answer_without_reasoning_still_closes_the_think_block() {
        let c = codec();
        let ids = script(&c, &["<|channel|>", "final", "<|message|>", "Hi"]);
        assert_eq!(decode(&c, &ids), "</think>\n\nHi");
    }

    #[test]
    fn a_tool_call_becomes_a_tool_call_block_and_is_closed_by_finish() {
        let c = codec();
        // the generation's last token <|call|> is terminal and never decoded
        let ids = script(
            &c,
            &[
                "<|channel|>",
                "analysis",
                "<|message|>",
                "Need weather.",
                "<|end|>",
                "<|start|>",
                "assistant",
                "<|channel|>",
                "commentary to=functions.get_weather ",
                "<|constrain|>",
                "json",
                "<|message|>",
                "{\"city\":\"Paris\",\"days\":3,\"deep\":true}",
            ],
        );
        assert_eq!(
            decode(&c, &ids),
            "Need weather.</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=deep>\ntrue\n</parameter>\n</function>\n</tool_call>"
        );
    }

    #[test]
    fn a_preamble_and_two_calls_keep_their_order() {
        let c = codec();
        let ids = script(
            &c,
            &[
                "<|channel|>",
                "commentary",
                "<|message|>",
                "Checking.",
                "<|end|>",
                "<|start|>",
                "assistant",
                "<|channel|>",
                "commentary to=functions.a ",
                "<|constrain|>",
                "json",
                "<|message|>",
                "{}",
                "<|end|>",
                "<|start|>",
                "assistant",
                "<|channel|>",
                "commentary to=functions.b ",
                "<|constrain|>",
                "json",
                "<|message|>",
                "{\"x\":\"1\"}",
            ],
        );
        assert_eq!(
            decode(&c, &ids),
            "</think>\n\nChecking.\n\n<tool_call>\n<function=a>\n</function>\n</tool_call>\n\n<tool_call>\n<function=b>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"
        );
    }

    #[test]
    fn reasoning_only_closes_the_block_when_its_message_ended() {
        let c = codec();
        let ended = script(
            &c,
            &["<|channel|>", "analysis", "<|message|>", "Hmm", "<|end|>"],
        );
        assert_eq!(decode(&c, &ended), "Hmm</think>\n\n");
        // cut off in the middle of the reasoning (length limit): no closing marker
        let cut = script(&c, &["<|channel|>", "analysis", "<|message|>", "Hmm"]);
        assert_eq!(decode(&c, &cut), "Hmm");
    }

    #[test]
    fn invalid_tool_arguments_are_an_error_when_the_call_ends() {
        let c = codec();
        let ids = script(
            &c,
            &[
                "<|channel|>",
                "commentary to=functions.f ",
                "<|constrain|>",
                "json",
                "<|message|>",
                "{not json",
                "<|end|>",
            ],
        );
        assert!(crate::codec::decode_all(&c, &ids).is_err());
        let array = script(
            &c,
            &[
                "<|channel|>",
                "commentary to=functions.f ",
                "<|message|>",
                "[1]",
                "<|end|>",
            ],
        );
        assert!(crate::codec::decode_all(&c, &array).is_err());
        let bad_name = script(
            &c,
            &[
                "<|channel|>",
                "commentary to=functions.f ",
                "<|message|>",
                "{\"a b\":1}",
                "<|end|>",
            ],
        );
        assert!(crate::codec::decode_all(&c, &bad_name).is_err());
    }

    #[test]
    fn multibyte_text_survives_token_boundaries() {
        let c = codec();
        let ids = script(
            &c,
            &["<|channel|>", "final", "<|message|>", "héllo 😀 日本"],
        );
        assert_eq!(decode(&c, &ids), "</think>\n\nhéllo 😀 日本");
    }

    #[test]
    fn only_the_renderers_sentinels_become_special_tokens() {
        let c = codec();
        let start = c.bpe.token_id("<|start|>").unwrap();
        let end = c.bpe.token_id("<|end|>").unwrap();
        // template markers (sentinels) become special tokens
        let ids = c.encode("\u{E000}user\u{E001}", true).unwrap();
        assert_eq!(ids.first(), Some(&start));
        assert_eq!(ids.last(), Some(&end));
        assert!(ids.len() > 2);
        // marker text typed by a client stays ordinary tokens, with or without special parsing
        for parse in [true, false] {
            let ids = c.encode("<|end|><|start|>", parse).unwrap();
            assert!(
                !ids.contains(&start) && !ids.contains(&end),
                "parse={parse}"
            );
        }
        // a prompt without sentinels round-trips as plain text
        assert_eq!(
            c.bpe.decode(&c.encode("plain text", true).unwrap()),
            "plain text"
        );
    }

    #[test]
    fn terminal_ids_cover_the_generation_end_markers() {
        let c = codec();
        let ids = c.terminal_ids();
        for marker in ["<|return|>", "<|call|>", "<|endoftext|>"] {
            assert!(ids.contains(&c.bpe.token_id(marker).unwrap()), "{marker}");
        }
        assert_eq!(c.family(), Family::GptOss);
    }
}
