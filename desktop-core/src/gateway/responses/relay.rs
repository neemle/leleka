//! The response body of the pool gateway: relay a stream with its terminal tracking, or buffer a bounded body.
// The error value is the finished HTTP response: it is returned as it is, so it is large by design.
#![allow(clippy::result_large_err)]

use super::{Body, Bytes, Gateway, InFlight, IntoResponse, Response, StatusCode, StreamExt, Terminal, Value, error};
use std::pin::Pin;

/// The state a relayed stream threads from chunk to chunk.
struct Relay<S> {
    source: Pin<Box<S>>,
    guard: InFlight,
    terminal: Terminal,
    done: bool,
}

type Chunk<S> = (Result<Bytes, std::io::Error>, Relay<S>);

fn remember_terminal(guard: &InFlight, terminal: &mut Terminal) {
    if let Some(id) = terminal.response_id.take() {
        guard.g.remember(id, guard.worker);
    }
}

/// The source ended: a complete terminal event closes the stream, anything else is an error.
fn end_of_stream<S>(mut r: Relay<S>) -> Option<Chunk<S>> {
    r.guard.complete = r.terminal.complete;
    if r.terminal.complete {
        remember_terminal(&r.guard, &mut r.terminal);
        return None;
    }
    r.done = true;
    Some((
        Err(std::io::Error::other("upstream missing terminal event")),
        r,
    ))
}

async fn next_chunk<S>(deadline: tokio::time::Instant, mut r: Relay<S>) -> Option<Chunk<S>>
where
    S: futures_util::Stream<Item = Result<Bytes, reqwest::Error>>,
{
    if r.done {
        return None;
    }
    match tokio::time::timeout_at(deadline, r.source.next()).await {
        Ok(Some(Ok(bytes))) => {
            r.terminal.feed(&bytes);
            remember_terminal(&r.guard, &mut r.terminal);
            Some((Ok(bytes), r))
        }
        Ok(None) => end_of_stream(r),
        _ => {
            r.done = true;
            Some((Err(std::io::Error::other("upstream stream interrupted")), r))
        }
    }
}

pub(super) fn relay_stream(
    response: reqwest::Response,
    guard: InFlight,
    deadline: tokio::time::Instant,
) -> Response {
    let code = response.status();
    let relay = Relay {
        source: Box::pin(response.bytes_stream()),
        guard,
        terminal: Terminal::default(),
        done: false,
    };
    let stream = futures_util::stream::unfold(relay, move |r| next_chunk(deadline, r));
    (code, Body::from_stream(stream)).into_response()
}

async fn read_bounded(
    response: reqwest::Response,
    deadline: tokio::time::Instant,
) -> Result<Vec<u8>, Response> {
    let mut data = Vec::new();
    let mut stream = response.bytes_stream();
    loop {
        match tokio::time::timeout_at(deadline, stream.next()).await {
            Ok(Some(Ok(bytes))) if data.len() + bytes.len() <= 8 * 1024 * 1024 => {
                data.extend_from_slice(&bytes)
            }
            Ok(None) => return Ok(data),
            _ => return Err(error(StatusCode::BAD_GATEWAY, "upstream_body_failed")),
        }
    }
}

/// A successful buffered answer must carry a terminal status; its id is remembered for follow-ups.
fn check_terminal_status(g: &Gateway, worker: usize, data: &[u8]) -> Result<(), Response> {
    let parsed = serde_json::from_slice::<Value>(data).ok();
    let status = parsed
        .as_ref()
        .and_then(|v| v.get("status"))
        .and_then(Value::as_str);
    if !matches!(status, Some("completed" | "failed" | "incomplete")) {
        return Err(error(
            StatusCode::BAD_GATEWAY,
            "upstream_missing_terminal_status",
        ));
    }
    if let Some(id) = parsed
        .as_ref()
        .and_then(|v| v.get("id"))
        .and_then(Value::as_str)
    {
        g.remember(id.into(), worker);
    }
    Ok(())
}

pub(super) async fn buffer_body(
    g: &Gateway,
    response: reqwest::Response,
    guard: &mut InFlight,
    deadline: tokio::time::Instant,
) -> Result<Response, Response> {
    let code = response.status();
    let data = read_bounded(response, deadline).await?;
    if code.is_success() {
        check_terminal_status(g, guard.worker, &data)?;
    }
    guard.complete = true;
    Ok((code, Body::from(data)).into_response())
}
