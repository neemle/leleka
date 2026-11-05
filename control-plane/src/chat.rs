//! Stateless, one-choice Chat Completions adapter over native Responses.
use crate::{app::AppState, responses};
use axum::{
    Json,
    body::{Body, to_bytes},
    extract::{State, rejection::JsonRejection},
    http::StatusCode,
    response::{IntoResponse, Response, Sse, sse::Event},
};
use futures_core::Stream;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    pin::Pin,
    task::{Context, Poll},
};
use tokio::sync::mpsc;

use crate::native_events::{MAX_EVENT, NativeEvents};
use leleka_gateway_domain::chat_completions::{Request, call, finish, identity, usage};

struct Events(mpsc::Receiver<Event>);

mod completion;
#[allow(unused_imports)]
pub use completion::*;
mod stream_response;
#[allow(unused_imports)]
pub use stream_response::*;
