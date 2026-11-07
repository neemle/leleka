//! Complete Qwen tool-call parsing for the pinned Strata chat-template format. A call is publishable only after its
//! function and outer call delimiters close. Three delimiters may be missing where something else shows that the call
//! is whole: the `</tool_call>` after a `</function>` that ends the generation or is followed by the next call's
//! opener, and the `</function>` before a `</tool_call>` that follows the last `</parameter>` (see
//! `docs/api-contract.md`, "Tool-call parsing"). A call for a tool the request did not declare is an error: it is
//! neither run nor shown as text.
//!
//! `Options::recovery` (the experimental `tool_call_recovery` setting, off by default) also reads the forms a model
//! drifts into: see [`Options`].

use serde_json::{Map, Value, json};

#[derive(Debug, PartialEq)]
pub enum Segment {
    Text(String),
    Call { name: String, arguments: Value },
}

/// How a text is read. `Options::default()` is the strict reading of the template form.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// The generation ended on its own and not at the token limit: a call whose text ends on `</function>` is whole.
    pub natural_stop: bool,
    /// EXPERIMENTAL, off by default (`tool_call_recovery`): a declared tool's call written next to the template form is
    /// the call. These forms: `<parameter=NAME>` where `<function=NAME>` belongs; `<=NAME>`, `<function:NAME>`,
    /// `<function =NAME>` or `<NAME>` after `<tool_call>`; a JSON object `{"name": ..., "arguments": {...}}` inside
    /// `<tool_call>` (also in a Markdown fence); a bare `<function=NAME>...</function>` at the start of a line outside
    /// code, with no `<tool_call>`; a second call in the same `<tool_call>`. Also damaged JSON arguments that need a
    /// guess: brackets left open at the end and a bare string where an object member belongs (dropped). Only for
    /// declared tools; anything else is read as without the option.
    pub recovery: bool,
}

/// What was accepted although the template form was not followed. The caller logs it; nothing is silent.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Notes {
    /// Calls whose `</function>` or `</tool_call>` was left out and which the next token or the end of the generation
    /// confirmed.
    pub closers_supplied: usize,
    /// Array or object arguments that were damaged JSON (or JSON written inside a JSON string) and were read as
    /// written.
    pub repaired_arguments: usize,
    /// Calls read in a drifted form (`Options::recovery` only).
    pub recovered_forms: usize,
}

pub struct Parsed {
    pub segments: Vec<Segment>,
    pub notes: Notes,
}

/// The reading of Markdown code in the text so far: the open fence, the backticks of the current paragraph and the
/// current line. A bare `<function=` counts as a call only at the start of a line outside a fence and outside inline
/// code.
#[derive(Clone, Default)]
struct CodeState {
    fence: Option<char>,
    ticks: usize,
    line: String,
}

pub struct Incremental<'a> {
    tools: &'a [Value],
    options: Options,
    notes: Notes,
    buffer: String,
    in_call: bool,
    /// The call being read has no `<tool_call>` around it (`Options::recovery`); it ends at its `</function>`.
    bare: bool,
    after_call: bool,
    /// Candidate call ends before this offset of the buffer were tried and are not the end of the call; the text before
    /// a candidate does not change when more arrives, so they are not tried again.
    tried: usize,
    /// The Markdown code state of the text that has left the buffer (`Options::recovery` only).
    code: CodeState,
}

/// A call without `<tool_call>` (`Options::recovery`): where `<function=NAME>` of a declared tool starts a line outside
/// code.
enum Bare {
    None,
    /// A call starts here.
    Found(usize),
    /// A call may start here: its name is still arriving.
    Pending(usize),
}

/// How to run a shell command through the shell tool the agent declared.
struct PatchShell {
    tool: String,
    /// The argument that carries the command, and whether it is an argv array (`["bash","-lc",script]`) or the script
    /// text.
    argument: &'static str,
    argv: bool,
}

/// Which JSON types a parameter's declared `type` allows.
#[derive(Clone, Copy)]
struct Kinds {
    string: bool,
    array: bool,
    object: bool,
}

struct Lenient {
    chars: Vec<char>,
    at: usize,
    lossy: bool,
}

/// Counts, for increasing positions, the calls a value quotes: openers `<function=NAME>` that are followed by
/// `<parameter=` or `</function>` (a bare `<function=` in prose or code is not one), and the `</function>` closers.
/// Both cursors only move forward, so walking every `</parameter>` candidate of a value costs one pass over it.
struct QuoteBalance<'a> {
    text: &'a str,
    opener_at: usize,
    openers: usize,
    closer_at: usize,
    closers: usize,
}

#[cfg(test)]
mod tests;

mod impl_notes;
#[allow(unused_imports)]
pub use impl_notes::*;
mod impl_incremental;
#[allow(unused_imports)]
pub use impl_incremental::*;
mod parse_text;
#[allow(unused_imports)]
pub use parse_text::*;
mod starts_batched_call;
#[allow(unused_imports)]
pub use starts_batched_call::*;
mod parameter_value;
#[allow(unused_imports)]
pub use parameter_value::*;
mod find_parameter_end;
#[allow(unused_imports)]
pub use find_parameter_end::*;
