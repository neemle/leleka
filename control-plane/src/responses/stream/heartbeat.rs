//! The client side of a Responses stream: the events of the generation as they come and, while it says nothing
//! (prefill, buffered output, a tool call being written), `response.in_progress` again. A client such as Codex counts
//! an event as activity and ignores this one; the keep-alive comment it does not count.

use super::{Context, Infallible, Pin, Poll, SseEvent, Stream, Value, json, mpsc};
use std::{future::Future, time::Duration};
use tokio::time::{Sleep, sleep};

/// How long a stream may be silent before it says again that the response is in progress. The same interval as the
/// comment keep-alive, which stays for intermediaries and may still be sent beside an event.
const HEARTBEAT_AFTER: Duration = Duration::from_secs(15);

/// The event to repeat and the numbering, which the repeats shift.
#[derive(Default)]
struct Heartbeat {
    in_progress: Option<Value>,
    next: u64,
    added: u64,
}

impl Heartbeat {
    /// An event of the generation on its way to the client, numbered after the repeats sent before it.
    fn pass(&mut self, mut event: Value) -> Value {
        match event["type"].as_str() {
            Some("response.in_progress") => self.in_progress = Some(event.clone()),
            Some("response.completed" | "response.incomplete" | "response.failed") => self.in_progress = None,
            _ => {}
        }
        if let Some(number) = event["sequence_number"].as_u64() {
            event["sequence_number"] = json!(number + self.added);
            self.next = number + self.added + 1;
        }
        event
    }

    /// The repeat due after a silent interval; none before the response is in progress and none after its end.
    fn repeat(&mut self) -> Option<Value> {
        let mut event = self.in_progress.clone()?;
        event["sequence_number"] = json!(self.next);
        self.next += 1;
        self.added += 1;
        Some(event)
    }
}

pub(super) struct ResponseEventStream {
    receiver: mpsc::Receiver<Value>,
    silence: Pin<Box<Sleep>>,
    heartbeat: Heartbeat,
}

impl ResponseEventStream {
    pub(super) fn new(receiver: mpsc::Receiver<Value>) -> Self {
        Self { receiver, silence: Box::pin(sleep(HEARTBEAT_AFTER)), heartbeat: Heartbeat::default() }
    }
}

fn sse_event(value: Value) -> Result<SseEvent, Infallible> {
    let kind = value["type"].as_str().unwrap_or("error").to_owned();
    Ok(SseEvent::default().event(kind).data(value.to_string()))
}

impl Stream for ResponseEventStream {
    type Item = Result<SseEvent, Infallible>;

    fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if let Poll::Ready(item) = this.receiver.poll_recv(context) {
            this.silence.as_mut().set(sleep(HEARTBEAT_AFTER));
            return Poll::Ready(item.map(|value| sse_event(this.heartbeat.pass(value))));
        }
        while this.silence.as_mut().poll(context).is_ready() {
            this.silence.as_mut().set(sleep(HEARTBEAT_AFTER));
            if let Some(value) = this.heartbeat.repeat() {
                return Poll::Ready(Some(sse_event(value)));
            }
        }
        Poll::Pending
    }
}
