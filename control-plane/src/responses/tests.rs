//! Unit tests of the Responses API handlers (moved out of responses.rs, STRA-338 S6).

mod control_tokens;
mod custom_tools;
mod fixtures;
mod history;
mod input_items;
mod live;
mod live_endpoint;
mod live_tools;
mod reasoning;
mod reasoning_live;
mod sampling;
mod stateless_replay;
mod stream_termination;
mod structured_output;
mod text_preview;
mod tool_policy;
mod tool_replay;
mod validation;
pub(super) use fixtures::{answer_items, make_request, test_marks, test_tokenizer};
