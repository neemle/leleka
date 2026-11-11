//! Moved out of the parent module by STRA-338: fn stream_response.

#[allow(unused_imports)]
use super::*;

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
