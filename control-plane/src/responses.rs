use axum::{
    Json,
    extract::{Path, Query, RawQuery, State, rejection::JsonRejection},
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event as SseEvent, Sse},
    },
};
use futures_core::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    convert::Infallible,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context, Poll},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::{RwLock, mpsc, oneshot};

use crate::{
    app::AppState,
    codec::{Family, TextCodec, decode_all},
    prompt::{self, Effort, Message, Part, Role},
    response_tools::Catalog,
    tokenizer::{LiteralMarks, Tokenizer},
    tool_output::{self, Incremental, Segment},
    wire::{Event, Finish, Generate},
    worker::{GenerationCommand, GenerationResult, WorkerState},
};

static NEXT_RESPONSE_ID: AtomicU64 = AtomicU64::new(0);
/// EXPERIMENTAL `tool_call_recovery` (config key or `STRATA_TOOL_CALL_RECOVERY`): off unless `main` turns it on at start.
static TOOL_CALL_RECOVERY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

mod harmony_prompt;
pub use harmony_prompt::{PromptDate, set_prompt_date};
const MAX_STORED_RESPONSES: usize = 64;
const MAX_HISTORY_BYTES: usize = 128 * 1024 * 1024;

#[derive(Clone, Default)]
pub struct ResponseHistory {
    entries: HashMap<String, Arc<StoredResponse>>,
    order: VecDeque<String>,
    bytes: usize,
    store: Option<Arc<crate::history_store::Store>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredResponse {
    model: String,
    transcript: Vec<Value>,
    input_len: usize,
    response: Value,
    bytes: usize,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct InputItemsQuery {
    after: Option<String>,
    limit: Option<usize>,
    order: Option<String>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateRequest {
    pub model: String,
    pub input: Value,
    #[serde(default)]
    pub stream: bool,
    pub instructions: Option<String>,
    pub max_output_tokens: Option<u32>,
    pub previous_response_id: Option<String>,
    pub parallel_tool_calls: Option<bool>,
    pub reasoning: Option<Value>,
    pub text: Option<TextOptions>,
    #[serde(default)]
    pub tools: Vec<Value>,
    pub tool_choice: Option<Value>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    /// Original-server sampling extensions (top level, like `serve/server.py`): see `sampling`.
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub penalty_last_n: Option<i64>,
    pub seed: Option<u64>,
    pub strata_tune: Option<crate::sampling::Tune>,
    pub experimental_speed_projection: Option<bool>,
    pub reasoning_budget_tokens: Option<Value>,
    pub truncation: Option<String>,
    pub metadata: Option<Map<String, Value>>,
    pub store: Option<bool>,
    #[serde(default)]
    pub include: Vec<String>,
    pub prompt_cache_key: Option<String>,
    pub client_metadata: Option<HashMap<String, String>>,
    /// Hosted-service routing hints Codex may send. They select nothing on a local single-model
    /// server: validated, accepted, and not forwarded to the model.
    pub service_tier: Option<String>,
    pub user: Option<String>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TextOptions {
    /// Absent means plain text (Codex sends `text: {"verbosity": ...}` with no format).
    #[serde(default)]
    pub format: TextFormat,
    /// A GPT-5 style hint (`low`, `medium`, `high`); the Qwen template has no such control, so it is
    /// accepted and has no effect.
    #[serde(default, skip_serializing)]
    pub verbosity: Option<String>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TextFormat {
    #[default]
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        schema: Value,
        strict: Option<bool>,
    },
}

/// `Json<Value>` with the body read and parse timed as the stage `http_body_json`; same rejections.
pub struct TracedJson(pub Json<Value>);

/// A request's prompt as the engine reads it: token ids (every image already expanded to its rows) and, with
/// pictures, the embeddings file `GENI` takes.
struct Prepared {
    token_ids: Vec<u32>,
    /// What `token_ids` is the encoding of (absent once pictures were expanded into the ids). Control-token text inside the
    /// messages is still marked (`LiteralMarks`); a consumer that tokenizes it again must use `Tokenizer::encode_marked`.
    prompt_text: Option<Arc<str>>,
    embeddings: Option<String>,
    keep: crate::vision::Keep,
}

const IMAGE_PAD: &str = "<|image_pad|>";
const VISION_START: &str = "<|vision_start|>";

/// The engines refuse a request unless `prompt + max_new + 8 <= context`.
const CONTEXT_MARGIN_TOKENS: usize = 8;

struct DecodedGeneration {
    answer: String,
    reasoning: Option<(String, bool)>,
    reasoning_tokens: u64,
}

#[derive(Default)]
struct ReasoningStream {
    pending: Vec<u8>,
    ended: bool,
}

/// One message of the request while the prompt is assembled.
struct Owned {
    role: Role,
    content: String,
    reasoning: Option<String>,
    /// Set for a user message that carries pictures.
    parts: Option<Vec<Part>>,
}

mod stream;
use stream::*;

#[derive(Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutputItem {
    Reasoning {
        deltas: Vec<String>,
        complete: bool,
    },
    Text {
        deltas: Vec<String>,
    },
    FunctionCall {
        name: String,
        call_id: String,
        argument_deltas: Vec<String>,
    },
}

#[derive(Clone, Copy, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cached_tokens: u64,
}

#[derive(Debug)]
pub struct ResponseTrace {
    pub response: Value,
    pub events: Vec<Value>,
}

#[derive(Default)]
struct Emitter {
    events: Vec<Value>,
}

#[cfg(test)]
mod tests;

mod set_tool_call_recovery_fn;
#[allow(unused_imports)]
use set_tool_call_recovery_fn::resource_not_found;
#[allow(unused_imports)]
pub use set_tool_call_recovery_fn::set_tool_call_recovery;
#[allow(unused_imports)]
use set_tool_call_recovery_fn::store_response;
#[allow(unused_imports)]
use set_tool_call_recovery_fn::tool_options;
mod resource_query_error_fn;
#[allow(unused_imports)]
use resource_query_error_fn::append_input;
#[allow(unused_imports)]
pub use resource_query_error_fn::delete;
#[allow(unused_imports)]
pub use resource_query_error_fn::input_items;
#[allow(unused_imports)]
use resource_query_error_fn::resource_query_error;
#[allow(unused_imports)]
pub use resource_query_error_fn::retrieve;
mod impl_createrequest;
mod impl_createrequest_2;
#[allow(unused_imports)]
use impl_createrequest_2::parse_request;
mod vision_error_fn;
#[allow(unused_imports)]
pub use vision_error_fn::count_input_tokens;
#[allow(unused_imports)]
use vision_error_fn::debug_failed_output;
#[allow(unused_imports)]
use vision_error_fn::expand_images;
#[allow(unused_imports)]
use vision_error_fn::log_generation_failure;
#[allow(unused_imports)]
use vision_error_fn::prepare_input_tokens;
#[allow(unused_imports)]
use vision_error_fn::vision_error;
mod queue_error_fn;
#[allow(unused_imports)]
pub use queue_error_fn::create_route;
#[allow(unused_imports)]
use queue_error_fn::queue_error;
mod create_fn;
#[allow(unused_imports)]
pub use create_fn::create;
mod parse_output_items_fn;
#[cfg(test)]
#[allow(unused_imports)]
use parse_output_items_fn::decode_generation;
#[allow(unused_imports)]
use parse_output_items_fn::decode_generation_with;
#[allow(unused_imports)]
use parse_output_items_fn::decoded_items;
#[allow(unused_imports)]
use parse_output_items_fn::flat_tools;
#[allow(unused_imports)]
use parse_output_items_fn::log_tool_notes;
#[cfg(test)]
#[allow(unused_imports)]
use parse_output_items_fn::parse_output_items;
#[allow(unused_imports)]
use parse_output_items_fn::parse_output_items_after;
#[allow(unused_imports)]
use parse_output_items_fn::reasoning_effort;
#[allow(unused_imports)]
use parse_output_items_fn::reasoning_enabled;
mod impl_reasoningstream;
#[allow(unused_imports)]
use impl_reasoningstream::is_structured;
#[allow(unused_imports)]
use impl_reasoningstream::mark_json;
#[allow(unused_imports)]
use impl_reasoningstream::reasoning_plan;
#[cfg(test)]
#[allow(unused_imports)]
use impl_reasoningstream::render_request_prompt;
#[allow(unused_imports)]
use impl_reasoningstream::unsupported_gptoss_sampling;
mod render_request_fn;
#[allow(unused_imports)]
use render_request_fn::render_request;
mod validate_live_subset_fn;
#[allow(unused_imports)]
use validate_live_subset_fn::api_error;
#[allow(unused_imports)]
use validate_live_subset_fn::validate_live_subset;
mod impl_responsetrace_2;
mod impl_responsetrace_3;
#[allow(unused_imports)]
use impl_responsetrace_3::reject_remote_refs;
#[allow(unused_imports)]
use impl_responsetrace_3::text_part;
#[allow(unused_imports)]
use impl_responsetrace_3::tool_schema_accepted;
#[allow(unused_imports)]
use impl_responsetrace_3::validate_text_format;
