//! Admission of a request before it reaches the engine: abandoned, refused, or sent.

use super::{GenerationCommand, send_failure};

/// What becomes of a request before it reaches the engine.
enum Admission {
    /// The request line to send.
    Send(String),
    /// The caller has already gone: nothing to send and nobody to answer.
    Abandoned,
    /// The request is refused with this message.
    Refuse(String),
}

fn judge_request(command: &GenerationCommand, max_context: usize) -> Admission {
    if command.result.is_closed() {
        return Admission::Abandoned;
    }
    let fits_context = usize::try_from(command.request.max_new)
        .ok()
        .and_then(|new| command.request.token_ids.len().checked_add(new))
        .and_then(|total| total.checked_add(8))
        .is_some_and(|total| total <= max_context);
    if !fits_context {
        let message = "prompt, output budget, and 8-token margin exceed context".to_owned();
        return Admission::Refuse(message);
    }
    match command.request.line() {
        Ok(line) => Admission::Send(line),
        Err(error) => Admission::Refuse(error.to_owned()),
    }
}

/// The request line for the engine, or `None` when the request was already answered (closed, over the context, bad).
pub(super) async fn admit_request(
    command: &mut GenerationCommand,
    max_context: usize,
) -> Option<String> {
    match judge_request(command, max_context) {
        Admission::Send(line) => Some(line),
        Admission::Abandoned => None,
        Admission::Refuse(message) => {
            send_failure(command.result.take(), message).await;
            None
        }
    }
}
