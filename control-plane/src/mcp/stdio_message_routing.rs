//! Routing of the messages an MCP server sends on stdout: an answer goes to the call waiting for it, a request from
//! the server gets a fixed reply. Also the helpers the stdio and HTTP transports share: waiting for a cancel
//! signal and formatting a timeout in seconds as the Original does.

use super::{Arc, AsyncMutex, AsyncWriteExt, Cancel, ChildStdin, HashMap, Mutex, Slot, Value, json};

/// A message from the server: answers go to the waiting call; its own requests get `ping` answered
/// and anything else "method not supported" (this client offers no client features); notifications
/// (log messages, list changes) are not used.
pub(super) async fn dispatch(
    message: &Value,
    pending: &Arc<Mutex<HashMap<u64, Slot>>>,
    writer: &Arc<AsyncMutex<Option<ChildStdin>>>,
) {
    if let Some(method) = message.get("method") {
        if let Some(id) = message.get("id") {
            answer_request(method, id, writer);
        }
        return;
    }
    let slot = message
        .get("id")
        .and_then(Value::as_u64)
        .and_then(|id| pending.lock().expect("mcp pending").remove(&id));
    if let Some(slot) = slot {
        let _ = slot.send(Ok(message.clone()));
    } // an answer to a call that timed out is simply dropped
}

/// Reply to a request of the server: `ping` is answered, anything else is "method not supported".
fn answer_request(method: &Value, id: &Value, writer: &Arc<AsyncMutex<Option<ChildStdin>>>) {
    let reply = if method == "ping" {
        json!({"jsonrpc": "2.0", "id": id, "result": {}})
    } else {
        json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601,
            "message": format!("method not supported: {}", method.as_str().unwrap_or(""))}})
    };
    // Written from its own task: the reader must never wait on a full pipe.
    let writer = writer.clone();
    tokio::spawn(async move {
        let mut data = serde_json::to_vec(&reply).expect("json");
        data.push(b'\n');
        if let Some(pipe) = writer.lock().await.as_mut() {
            let _ = pipe.write_all(&data).await;
            let _ = pipe.flush().await;
        }
    });
}

pub(super) async fn cancelled(cancel: &mut Option<Cancel>) {
    match cancel {
        Some(receiver) => {
            if *receiver.borrow() {
                return;
            }
            while receiver.changed().await.is_ok() {
                if *receiver.borrow() {
                    return;
                }
            }
            std::future::pending::<()>().await;
        }
        None => std::future::pending::<()>().await,
    }
}

/// Python's `f"{x:g}"` for the timeouts in messages.
pub(super) fn fmt_g(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 {
        format!("{x:.0}")
    } else {
        let text = format!("{x:.6}");
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}
