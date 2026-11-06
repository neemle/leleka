//! The live reading: text and whole tool calls as the bytes arrive.

use super::event::{OutputError, OutputEvent};
use super::utf8::drain_utf8;
use leleka_gateway_text::tool_output::{Incremental, Notes, Options, Segment};
use leleka_worker_protocol::Finish;
use serde_json::Value;

/// What a live reading needs: the declarations of the request's tools (`None`: no tools, everything is text).
pub struct LivePlan<'a> {
    pub tools: Option<&'a [Value]>,
    /// The experimental recovery of drifted tool-call forms.
    pub recovery: bool,
    /// Keep the text read so far, for the debug copy of a failed output.
    pub keep_raw: bool,
}

pub(super) struct LiveReader<'a> {
    pending: Vec<u8>,
    parser: Option<Incremental<'a>>,
    raw: Option<String>,
    no_notes: Notes,
}

fn events(segments: Vec<Segment>) -> Vec<OutputEvent> {
    segments.into_iter().map(OutputEvent::from).collect()
}

impl<'a> LiveReader<'a> {
    pub(super) fn new(plan: LivePlan<'a>) -> Self {
        let options = Options {
            natural_stop: false,
            recovery: plan.recovery,
        };
        Self {
            pending: Vec::new(),
            parser: plan
                .tools
                .map(|tools| Incremental::with_options(tools, options)),
            raw: plan.keep_raw.then(String::new),
            no_notes: Notes::default(),
        }
    }

    /// The events the bytes of one more token complete.
    pub(super) fn push(&mut self, bytes: &[u8]) -> Result<Vec<OutputEvent>, OutputError> {
        self.pending.extend_from_slice(bytes);
        let delta = drain_utf8(&mut self.pending, false);
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(raw) = self.raw.as_mut() {
            raw.push_str(&delta);
        }
        let Some(parser) = self.parser.as_mut() else {
            return Ok(vec![OutputEvent::Text(delta)]);
        };
        parser.feed(&delta).map(events).map_err(OutputError::Parse)
    }

    /// The generation ended: the text and calls that are left.
    pub(super) fn finish(&mut self, finish: Finish) -> Result<Vec<OutputEvent>, OutputError> {
        let rest = drain_utf8(&mut self.pending, true);
        let Some(parser) = self.parser.as_mut() else {
            return Ok(if rest.is_empty() {
                Vec::new()
            } else {
                vec![OutputEvent::Text(rest)]
            });
        };
        let mut segments = parser.feed(&rest).map_err(OutputError::Parse)?;
        let closing = parser.finish_after(finish != Finish::Length);
        segments.extend(closing.map_err(OutputError::Parse)?);
        Ok(events(segments))
    }

    pub(super) fn notes(&self) -> &Notes {
        self.parser
            .as_ref()
            .map_or(&self.no_notes, Incremental::notes)
    }

    pub(super) fn raw(&self) -> Option<&str> {
        self.raw.as_deref()
    }
}
