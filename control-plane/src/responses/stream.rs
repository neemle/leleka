//! Server-sent-event streaming of a Responses API generation: plain text, buffered and tool calls.
//! Moved out of responses.rs (STRA-338 S6); everything here is private to the `responses` module tree.

use super::*;

/// A token decoder borrowed for one stream.
type DecoderRef<'a> = &'a mut dyn crate::codec::TokenDecoder;

mod buffered;
mod text;
mod tool_run;
mod tools;

pub(super) use buffered::stream_live_buffered;
pub(super) use text::stream_live_text;
pub(super) use tool_run::stream_live_tools;

/// What a stream needs from outside once per response: where to store the finished response (`None`: nowhere) and
/// the clock its timestamps and id come from. Both are called at the start and the end of a stream, never per event.
#[derive(Clone)]
pub(crate) struct StreamEnv {
    pub store: Option<SharedResponseStore>,
    pub clock: SharedClock,
}

impl StreamEnv {
    /// No store, system clock.
    #[cfg(test)]
    pub(crate) fn none() -> Self {
        Self {
            store: None,
            clock: crate::adapters::SystemClock::shared(),
        }
    }

    /// Seconds since the epoch and the same moment with nanoseconds, the form response ids use.
    fn now(&self) -> std::time::Duration {
        self.clock.unix_time()
    }
}

pub(super) struct ResponseEventStream {
    receiver: mpsc::Receiver<Value>,
}

impl Stream for ResponseEventStream {
    type Item = Result<SseEvent, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.receiver).poll_recv(context).map(|item| {
            item.map(|value| {
                let kind = value["type"].as_str().unwrap_or("error").to_owned();
                Ok(SseEvent::default().event(kind).data(value.to_string()))
            })
        })
    }
}

pub(super) fn drain_utf8(pending: &mut Vec<u8>, finish: bool) -> String {
    let mut output = String::new();
    while !pending.is_empty() {
        match std::str::from_utf8(pending) {
            Ok(text) => {
                output.push_str(text);
                pending.clear();
            }
            Err(error) => {
                let valid = error.valid_up_to();
                if valid > 0 {
                    output.push_str(std::str::from_utf8(&pending[..valid]).expect("UTF-8 prefix"));
                    pending.drain(..valid);
                }
                if let Some(invalid) = error.error_len() {
                    output.push('\u{fffd}');
                    pending.drain(..invalid);
                } else if finish {
                    output.push('\u{fffd}');
                    pending.clear();
                } else {
                    break;
                }
            }
        }
    }
    output
}

pub(super) async fn send_stream_event(
    sender: &mpsc::Sender<Value>,
    sequence: &mut usize,
    kind: &'static str,
    fields: Value,
) -> bool {
    let mut value = fields
        .as_object()
        .cloned()
        .expect("event fields are an object");
    value.insert("type".to_owned(), json!(kind));
    value.insert("sequence_number".to_owned(), json!(*sequence));
    *sequence += 1;
    sender.send(Value::Object(value)).await.is_ok()
}

/// `resp_<nanoseconds>_<counter>`: the id a response gets when its stream starts.
pub(super) fn response_id(now: std::time::Duration) -> String {
    format!(
        "resp_{:x}_{:x}",
        now.as_nanos(),
        NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed)
    )
}

/// The usage of the in-progress envelope: nothing counted yet.
pub(super) fn zero_usage() -> Usage {
    Usage {
        input_tokens: 0,
        output_tokens: 0,
        reasoning_tokens: 0,
        cached_tokens: 0,
    }
}

/// The usage a finished generation reports, without reasoning tokens.
pub(super) fn done_usage(done: &crate::wire::Done) -> Usage {
    Usage {
        input_tokens: done.prompt_tokens,
        output_tokens: done.generated,
        reasoning_tokens: 0,
        cached_tokens: done.reused.unwrap_or(0),
    }
}

/// The server-sent-event answer that streams `receiver` with the keep-alive comment.
pub(super) fn sse_response(receiver: mpsc::Receiver<Value>) -> Response {
    Sse::new(ResponseEventStream { receiver })
        .keep_alive(crate::native_events::keep_alive())
        .into_response()
}

/// Send the first `count` events of the initial trace as they are; the number sent, or `None` when the client is gone.
pub(super) async fn send_prelude(
    sender: &mpsc::Sender<Value>,
    events: Vec<Value>,
    count: usize,
) -> Option<usize> {
    let mut sequence = 0;
    for event in events.into_iter().take(count) {
        if sender.send(event).await.is_err() {
            return None;
        }
        sequence += 1;
    }
    Some(sequence)
}

/// Send the events of the finished trace after the first `skip`, numbered from `sequence`. `false`: the client is gone.
pub(super) async fn send_trace_tail(
    sender: &mpsc::Sender<Value>,
    sequence: &mut usize,
    events: Vec<Value>,
    skip: usize,
    without_reasoning_deltas: bool,
) -> bool {
    for mut event in events.into_iter().skip(skip) {
        if without_reasoning_deltas && event["type"] == "response.reasoning_text.delta" {
            continue;
        }
        event["sequence_number"] = json!(*sequence);
        if sender.send(event).await.is_err() {
            return false;
        }
        *sequence += 1;
    }
    true
}

/// Store the finished response unless the request opted out; the store's refusal, if any.
pub(super) async fn store_response(
    request: &CreateRequest,
    env: &StreamEnv,
    id: &str,
    response: &Value,
) -> Option<String> {
    if request.store != Some(false)
        && let Some(history) = &env.store
        && let Err(error) = history
            .insert(id, &request.model, &request.input, response)
            .await
    {
        return Some(error.to_owned());
    }
    None
}

/// The text of a failure when the worker gave none.
pub(super) fn failure_message(failure: Option<String>) -> String {
    failure.unwrap_or_else(|| "the worker stopped without a supported DONE event".to_owned())
}

/// The in-progress envelope turned into the `failed` one carrying `error`.
pub(super) fn failed_response(mut pending: Value, error: Value) -> Value {
    pending["status"] = json!("failed");
    pending["error"] = error;
    pending
}

/// How the worker's events ended: its DONE, or the failure that cut them short.
#[derive(Default)]
pub(super) struct Collected {
    pub done: Option<crate::wire::Done>,
    pub failure: Option<String>,
}

impl Collected {
    pub(super) fn failed(message: String) -> Self {
        Self {
            done: None,
            failure: Some(message),
        }
    }
}

/// What one event of the worker means to a stream that reads tokens.
pub(super) enum Next {
    Token(u32),
    Ended(Collected),
    Skip,
}

/// Sort a worker event: a token to read (until the text ended), the end of the events, or nothing to do.
pub(super) fn classify(result: Result<Event, String>, text_ended: bool) -> Next {
    match result {
        Ok(Event::Token(token)) if !text_ended => Next::Token(token),
        Ok(Event::Done(done)) => Next::Ended(Collected {
            done: Some(done),
            failure: None,
        }),
        Ok(Event::Error(message)) | Err(message) => Next::Ended(Collected::failed(message)),
        _ => Next::Skip,
    }
}

/// How completing a response ended: it is over (published, or the client left), or it failed with a message.
pub(super) enum Flow {
    Finished,
    Failed(String),
}
