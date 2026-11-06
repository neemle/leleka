//! The events a family decoder produces and the errors it reports.

use leleka_gateway_text::tool_output::Segment;
use serde_json::Value;

/// One piece of what the model produced, in the order it produced it.
#[derive(Clone, Debug, PartialEq)]
pub enum OutputEvent {
    /// A piece of reasoning text to show while the generation runs. It is not part of the response items.
    ReasoningDelta(String),
    /// The reasoning of the response: its whole text, whether the model closed it, and the tokens it took.
    Reasoned {
        text: String,
        complete: bool,
        tokens: u64,
    },
    /// Answer text.
    Text(String),
    /// One whole tool call of a declared tool.
    Call { name: String, arguments: Value },
}

impl From<Segment> for OutputEvent {
    fn from(segment: Segment) -> Self {
        match segment {
            Segment::Text(text) => Self::Text(text),
            Segment::Call { name, arguments } => Self::Call { name, arguments },
        }
    }
}

/// What a decode error says when a generation is pushed to or finished after it ended.
pub const GENERATION_ENDED: &str = "the generation has already ended";

/// Why the output could not be read. The class decides the error the client gets.
#[derive(Clone, Debug, PartialEq)]
pub enum OutputError {
    /// The ids could not be turned into the family's text, or the reasoning did not end.
    Decode(String),
    /// The text was read but a tool call in it is not acceptable.
    Parse(String),
}

impl OutputError {
    pub fn message(&self) -> &str {
        match self {
            Self::Decode(message) | Self::Parse(message) => message,
        }
    }
}

impl std::fmt::Display for OutputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}
