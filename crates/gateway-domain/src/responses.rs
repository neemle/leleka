//! The Responses protocol without its transport: the request type and its validation, the prompt a request renders
//! to, the output items read back from the model's text, and the response object with its event stream.
//! Moved from `strata-control` (STRA-338 S21); the HTTP handlers, the history and the streaming loops stay there.

pub mod effort;
pub mod harmony_conversation;
pub mod harmony_render;
pub mod message;
pub mod output;
pub mod prompt_date;
pub mod render;
pub mod request;
pub mod schema;
pub mod tool_calls;
pub mod trace;
mod trace_items;
pub mod validate;

pub use effort::{is_structured, reasoning_effort, reasoning_enabled, unsupported_gptoss_sampling};
pub use harmony_render::{render_at, render_dated};
pub use output::{OutputItem, Usage};
pub use prompt_date::{PromptDate, civil_date};
pub use render::render_request_with;
pub use request::{CreateRequest, TextFormat, TextOptions};
pub use schema::{reject_remote_refs, tool_schema_accepted};
pub use tool_calls::{
    DecodedGeneration, decode_generation_noted, flat_tools, parse_output_items_with,
};
pub use trace::{ResponseTrace, text_part};
pub use validate::{validate_live_subset, validate_text_format};
