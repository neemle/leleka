//! The streaming parser of tool calls: `Incremental` takes the generated text delta by delta, emits text and whole
//! calls as soon as they are publishable and holds back a partial opener, and `finish` closes the generation.
//! `parse_complete` and `parse_with` parse a finished text in one go.

use super::{
    Bare, CodeState, Incremental, Notes, Options, Parsed, Segment, Value, Wrapping, find_bare, parse_call, parse_text,
    read_wrapped,
};

impl<'a> Incremental<'a> {
    pub fn new(tools: &'a [Value]) -> Self {
        Self::with_options(tools, Options::default())
    }

    pub fn with_options(tools: &'a [Value], options: Options) -> Self {
        Self {
            tools,
            options,
            notes: Notes::default(),
            buffer: String::new(),
            in_call: false,
            bare: false,
            after_call: false,
            tried: 0,
            code: CodeState::default(),
        }
    }

    /// What was accepted although the template form was not followed, so far.
    pub fn notes(&self) -> &Notes {
        &self.notes
    }

    pub(super) fn track(&mut self, text: &str) {
        if self.options.recovery {
            self.code.feed(text);
        }
    }

    /// Start the call whose opener (`marker` bytes long) is at `at`: the text before it is emitted.
    pub(super) fn begin(&mut self, out: &mut Vec<Segment>, at: usize, marker: usize, bare: bool) {
        let raw = self.buffer[..at].to_owned();
        let prefix = raw.trim_end_matches('\n');
        if !prefix.is_empty() {
            out.push(Segment::Text(prefix.to_owned()));
        }
        self.track(&raw);
        self.buffer.drain(..at + marker);
        self.tried = 0;
        self.in_call = true;
        self.bare = bare;
    }

    /// A wrapped call that is whole in the buffer: its calls, how much of the buffer they used, what was accepted
    /// beyond the form.
    pub(super) fn complete_wrapped(&mut self) -> Option<(Vec<Segment>, usize, Notes)> {
        let mut search = self.tried;
        while let Some(relative) = self.buffer[search..].find("</tool_call>") {
            let end = search + relative + "</tool_call>".len();
            let mut found = Notes::default();
            // A `</function>` left out is not accepted while streaming: the `</tool_call>` found may be text inside a
            // value, and only the end of the generation can tell (see `finish_after`).
            if let Ok((calls, used)) = read_wrapped(
                &self.buffer[..end],
                self.tools,
                self.options,
                false,
                &mut found,
            ) {
                return Some((calls, used, found));
            }
            search = end;
        }
        self.tried = search;
        None
    }

    /// The same for a call with no `<tool_call>`: it ends at its `</function>`, and a `</tool_call>` after it is
    /// dropped.
    pub(super) fn complete_bare(&mut self) -> Option<(Vec<Segment>, usize, Notes)> {
        let mut search = self.tried;
        while let Some(relative) = self.buffer[search..].find("</function>") {
            let end = search + relative + "</function>".len();
            let mut found = Notes::default();
            if let Ok((call, _, _)) = parse_call(
                &self.buffer[..end],
                self.tools,
                self.options,
                Wrapping::bare(false),
                &mut found,
            ) {
                let after = &self.buffer[end..];
                let rest = after.trim_start();
                let used = if rest.starts_with("</tool_call>") {
                    end + (after.len() - rest.len()) + "</tool_call>".len()
                } else if rest.is_empty() || "</tool_call>".starts_with(rest) {
                    return None; // the stray closer may still be arriving
                } else {
                    end
                };
                return Some((vec![call], used, found));
            }
            search = end;
        }
        self.tried = search;
        None
    }

    pub fn feed(&mut self, delta: &str) -> Result<Vec<Segment>, String> {
        self.buffer.push_str(delta);
        let mut out = Vec::new();
        loop {
            if self.after_call && !self.in_call {
                self.drop_leading_newlines();
            }
            let more = if self.in_call {
                self.feed_call(&mut out)?
            } else {
                self.feed_text(&mut out)
            };
            if !more {
                break;
            }
        }
        Ok(out)
    }

    /// The newlines that follow a finished call are not text.
    fn drop_leading_newlines(&mut self) {
        let kept = self.buffer.trim_start_matches('\n').len();
        let dropped = self.buffer.len() - kept;
        if dropped > 0 {
            let text = self.buffer[..dropped].to_owned();
            self.track(&text);
            self.buffer.drain(..dropped);
        }
        if !self.buffer.is_empty() {
            self.after_call = false;
        }
    }

    /// Looks for the end of the call being read; `Ok(false)` when more input is needed.
    fn feed_call(&mut self, out: &mut Vec<Segment>) -> Result<bool, String> {
        if self.buffer.len() > 16 * 1024 * 1024 {
            return Err("tool call exceeds the 16 MiB streaming buffer".into());
        }
        let found = if self.bare {
            self.complete_bare()
        } else {
            self.complete_wrapped()
        };
        let Some((calls, used, found)) = found else {
            return Ok(false);
        };
        out.extend(calls);
        self.notes.absorb(&found);
        self.buffer.drain(..used);
        self.tried = 0;
        self.in_call = false;
        self.bare = false;
        self.after_call = true;
        Ok(true)
    }

    /// Looks for the next call opener in the text; `false` when the rest of the buffer is plain text (or held back).
    fn feed_text(&mut self, out: &mut Vec<Segment>) -> bool {
        let wrapped = self.buffer.find("<tool_call>");
        let bare = if self.options.recovery {
            find_bare(&self.buffer, &self.code, self.tools)
        } else {
            Bare::None
        };
        match (wrapped, bare) {
            (wrapped, Bare::Found(at)) if wrapped.is_none_or(|w| at < w) => {
                self.begin(out, at, 0, true);
                true
            }
            (Some(at), _) => {
                self.begin(out, at, "<tool_call>".len(), false);
                true
            }
            (None, bare) => {
                self.emit_safe_text(out, bare);
                false
            }
        }
    }

    fn emit_safe_text(&mut self, out: &mut Vec<Segment>, bare: Bare) {
        let mut safe = match bare {
            Bare::Pending(at) => at,
            _ => self.buffer.len() - held_tag_prefix(&self.buffer, "<tool_call>"),
        };
        while safe > 0 && self.buffer.as_bytes()[safe - 1] == b'\n' {
            safe -= 1;
        }
        if safe > 0 {
            let text = self.buffer[..safe].to_owned();
            self.track(&text);
            out.push(Segment::Text(text));
            self.buffer.drain(..safe);
        }
    }

    /// End of the generation, which stopped at the token limit or was otherwise not a natural stop.
    pub fn finish(&mut self) -> Result<Vec<Segment>, String> {
        self.finish_after(false)
    }

    /// End of the generation. With `natural_stop` a call whose text ends on `</function>` is whole.
    pub fn finish_after(&mut self, natural_stop: bool) -> Result<Vec<Segment>, String> {
        if self.in_call {
            let text = if self.bare {
                self.buffer.clone()
            } else {
                format!("<tool_call>{}", self.buffer)
            };
            let options = Options {
                natural_stop,
                ..self.options
            };
            return match parse_text(&text, self.tools, options, self.code.clone()) {
                Ok(parsed) => {
                    self.in_call = false;
                    self.bare = false;
                    self.buffer.clear();
                    self.notes.absorb(&parsed.notes);
                    Ok(parsed.segments)
                }
                Err(_) => Err("generation ended inside a tool call".into()),
            };
        }
        if self.after_call || self.buffer.is_empty() {
            Ok(Vec::new())
        } else {
            Ok(vec![Segment::Text(std::mem::take(&mut self.buffer))])
        }
    }
}

pub(super) fn held_tag_prefix(text: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|&len| text.ends_with(&tag[..len]))
        .unwrap_or(0)
}

pub fn parse_complete(text: &str, tools: &[Value]) -> Result<Vec<Segment>, String> {
    Ok(parse_with(text, tools, Options::default())?.segments)
}

/// The whole text of a generation as text and calls, with what was accepted beyond the strict template form.
pub fn parse_with(text: &str, tools: &[Value], options: Options) -> Result<Parsed, String> {
    parse_text(text, tools, options, CodeState::default())
}
