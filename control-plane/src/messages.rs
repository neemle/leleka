//! Stateless Anthropic Messages text/client-tool adapter. No remote model service.
use crate::{
    app::AppState,
    native_events::{MAX_EVENT, NativeEvents},
    responses,
};
use axum::{
    Json,
    body::{Body, to_bytes},
    extract::{Request as HttpRequest, State, rejection::JsonRejection},
    http::{StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response, Sse, sse::Event},
};
use futures_core::Stream;
#[cfg(test)]
use leleka_gateway_domain::messages::Block;
use leleka_gateway_domain::messages::{CountRequest, Request, message, stop, tool, usage};
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    pin::Pin,
    task::{Context, Poll},
};
use tokio::sync::mpsc;

struct Events(mpsc::Receiver<Event>);

#[cfg(test)]
mod tests;

mod count_tokens;
#[allow(unused_imports)]
pub use count_tokens::*;
mod error_type;
#[allow(unused_imports)]
pub use error_type::*;
mod messages_stream;
#[allow(unused_imports)]
pub use messages_stream::*;
