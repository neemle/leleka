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
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    convert::Infallible,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context, Poll},
};
use tokio::sync::{RwLock, mpsc, oneshot};

use crate::{
    app::AppState,
    codec::{Family, TextCodec},
    ports::{SharedClock, SharedResponseStore, response_store::InputItemsQuery},
    prompt::Effort,
    response_tools::Catalog,
    tokenizer::{LiteralMarks, Tokenizer},
    tool_output::{self, Incremental, Segment},
    wire::{Event, Finish, Generate},
    worker::{GenerationCommand, GenerationResult, WorkerState},
};

#[cfg(test)]
use crate::prompt::{self, Message, Role};
#[cfg(test)]
use serde_json::Map;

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

#[derive(Default)]
struct ReasoningStream {
    pending: Vec<u8>,
    ended: bool,
}

mod history_adapter;
pub use history_adapter::HistoryResponseStore;
mod stream;
pub(crate) use stream::StreamEnv;
use stream::*;

// The pure part of the protocol lives in `leleka-gateway-domain`; the old paths stay.
pub use leleka_gateway_domain::responses::{
    CreateRequest, OutputItem, ResponseTrace, TextFormat, TextOptions, Usage,
};
#[allow(unused_imports)]
use leleka_gateway_domain::responses::{
    DecodedGeneration, decode_generation_noted, flat_tools, is_structured, parse_output_items_with,
    reasoning_effort, reasoning_enabled, reject_remote_refs, render_request_with, text_part,
    tool_schema_accepted, unsupported_gptoss_sampling, validate_live_subset, validate_text_format,
};

#[cfg(test)]
mod golden;
#[cfg(test)]
mod tests;

mod set_tool_call_recovery_fn;
#[allow(unused_imports)]
use set_tool_call_recovery_fn::resource_not_found;
#[allow(unused_imports)]
pub use set_tool_call_recovery_fn::set_tool_call_recovery;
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
use parse_output_items_fn::log_tool_notes;
#[cfg(test)]
#[allow(unused_imports)]
use parse_output_items_fn::parse_output_items;
#[allow(unused_imports)]
use parse_output_items_fn::parse_output_items_after;
mod impl_reasoningstream;
#[allow(unused_imports)]
use impl_reasoningstream::reasoning_plan;
#[cfg(test)]
#[allow(unused_imports)]
use impl_reasoningstream::render_request_prompt;
mod render_request_fn;
#[allow(unused_imports)]
use render_request_fn::render_request;
mod validate_live_subset_fn;
#[allow(unused_imports)]
use validate_live_subset_fn::api_error;
