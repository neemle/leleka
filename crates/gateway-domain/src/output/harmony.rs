//! The gpt-oss adapter: Harmony channels read as the Qwen-style markup the answer reader understands.
//!
//! The generation is a sequence of Harmony messages (analysis, commentary, final). The decoder translates it
//! into the Qwen-style text the reader parses: the reasoning text first (the output is taken to start inside a
//! `<think>` block, as for Qwen), then `</think>`, then the answer text and one `<tool_call>` block per function
//! call. That keeps the validation of tool names and arguments, the history and the streaming events in one place.

use leleka_harmony::{Event, HarmonyParser, Piece, Special};
use leleka_tokenizer::gguf_bpe::{GgufBpe, Utf8Stream};
use serde_json::Value;
use std::sync::Arc;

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

    /// Answer text: after a message break the next answer is separated by a blank line.
    fn content(&mut self, text: &str, out: &mut String) {
        self.close_thinking(out);
        if self.answered && self.message_break {
            out.push_str("\n\n");
        }
        self.answered = true;
        self.message_break = false;
        out.push_str(text);
    }

    /// A tool call opens: separated from earlier answer text by a blank line.
    fn start_call(&mut self, name: String, out: &mut String) {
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

    fn translate(&mut self, events: Vec<Event>, out: &mut String) -> Result<(), String> {
        for event in events {
            match event {
                Event::Reasoning(text) => {
                    // reasoning after the answer started has nowhere to go; it is hidden anyway
                    if self.thinking {
                        out.push_str(&text);
                    }
                }
                Event::Content(text) => self.content(&text, out),
                Event::ToolCallStart { name, .. } => self.start_call(name, out),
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

/// A parameter name is passed on only when it is a nonempty run of ASCII letters, digits, `_` and `-`.
fn passable_parameter_name(parameter: &str) -> bool {
    !parameter.is_empty()
        && parameter
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

/// One `<parameter=NAME>` block; a string value is written as it is, any other value as JSON.
fn push_parameter(markup: &mut String, parameter: &str, value: &Value) {
    markup.push_str("<parameter=");
    markup.push_str(parameter);
    markup.push_str(">\n");
    match value.as_str() {
        Some(text) => markup.push_str(text),
        None => markup.push_str(&value.to_string()),
    }
    markup.push_str("\n</parameter>\n");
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
        if !passable_parameter_name(parameter) {
            return Err(format!(
                "the call to {name} has an argument name that cannot be passed on"
            ));
        }
        push_parameter(&mut markup, parameter, value);
    }
    markup.push_str("</function>\n</tool_call>");
    Ok(markup)
}

impl HarmonyDecoder {
    /// The markup bytes for one more generated token.
    pub fn push(&mut self, id: u32) -> Result<Vec<u8>, String> {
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
    pub fn finish(&mut self) -> Vec<u8> {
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
