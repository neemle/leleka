//! `/v1/responses`: the HTTP handlers of the Responses API. The pure protocol is `leleka-gateway-domain`; the children
//! here are split by responsibility:
//!
//! * `route`, `create`: the create handler and its route layers;
//! * `intake`: the body, its decode and validation, and the prompt prepared for the engine;
//! * `render`, `reasoning`, `tool_recovery`: the prompt, the reasoning split and the tool-call reading, as wrappers over
//!   the domain functions with the process-wide switches and the log lines;
//! * `stream`: the server-sent-event loops (plain text, buffered, tool calls);
//! * `history`, `history_adapter`, `resources`: the stored responses, the `ResponseStore` adapter and the retrieve,
//!   input-items and delete routes;
//! * `errors`: the error answers;
//! * `harmony_prompt`: the gpt-oss system message and its date.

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
    response_tools::Catalog,
    tokenizer::{LiteralMarks, Tokenizer},
    tool_output,
    wire::{Event, Finish, Generate},
    worker::{GenerationCommand, GenerationResult, WorkerState},
};

#[cfg(test)]
use crate::prompt::{self, Effort, Message, Role};
#[cfg(test)]
use serde_json::Map;

/// The tokenizer the request stages share.
type SharedCodec = Arc<dyn TextCodec>;
static NEXT_RESPONSE_ID: AtomicU64 = AtomicU64::new(0);
mod harmony_prompt;
pub use harmony_prompt::{PromptDate, set_prompt_date};
mod create;
pub use create::create;
mod errors;
#[allow(unused_imports)]
use errors::{
    api_error, debug_failed_output, log_generation_failure, queue_error, resource_not_found,
    vision_error,
};
mod history;
pub use history::ResponseHistory;
#[allow(unused_imports)]
use history::{MAX_HISTORY_BYTES, MAX_STORED_RESPONSES, StoredResponse, append_input};
mod history_adapter;
pub use history_adapter::HistoryResponseStore;
mod intake;
#[allow(unused_imports)]
use intake::{
    CONTEXT_MARGIN_TOKENS, IMAGE_PAD, Prepared, VISION_START, expand_images, parse_request,
    prepare_input_tokens,
};
pub use intake::{TracedJson, count_input_tokens};
mod reasoning;
#[cfg(test)]
use reasoning::render_request_prompt;
#[allow(unused_imports)]
use reasoning::{ReasoningStream, reasoning_plan};
mod render;
use render::render_request;
mod resources;
#[allow(unused_imports)]
use resources::resource_query_error;
pub use resources::{delete, input_items, retrieve};
mod route;
pub use route::create_route;
mod stream;
pub(crate) use stream::StreamEnv;
use stream::*;
mod tool_recovery;
pub use tool_recovery::set_tool_call_recovery;
#[allow(unused_imports)]
use tool_recovery::{
    at_end_plan, decode_generation_with, decoded_items, finish_output, log_tool_notes,
    parse_output_items_after, tool_call_recovery, tool_options,
};
#[cfg(test)]
use tool_recovery::{decode_generation, parse_output_items};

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
