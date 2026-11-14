//! The streaming reply of Chat Completions: runs the adapter on its own task and hands its chunks to the client as
//! server-sent events, ending with an error chunk and `[DONE]` if the adapter fails.

use super::{Body, Event, Events, IntoResponse, Response, Sse, adapt, json, mpsc, send};

pub(super) fn stream_response(mut body: Body, include_usage: bool) -> Response {
    let (sender, received) = mpsc::channel(8);
    tokio::spawn(async move {
        let outcome = adapt(&mut body, &sender, include_usage).await;
        drop(body); // Release the native receiver before reporting an adapter failure.
        if let Err(message) = outcome {
            let error = json!({"error": {"type": "server_error", "code": "chat_stream_failed", "message": message}});
            let _ = send(&sender, error).await;
            let _ = sender.send(Event::default().data("[DONE]")).await;
        }
    });
    Sse::new(Events(received))
        .keep_alive(crate::native_events::keep_alive())
        .into_response()
}
