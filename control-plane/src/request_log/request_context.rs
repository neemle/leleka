//! The life of one request's record (`ReqCtx`: engine start, first token, outcome, written once when it is dropped) and
//! the classifiers that keep free text out of the line: endpoint index, session tag by digest, error class.

use super::{
    Arc, Digest, Done, DoneInfo, Finish, HeaderMap, Live, Mutex, ObsHandle, Record, ReqCtx, SESSION_HEADERS, Sha256,
};

pub fn endpoint_index(path: &str) -> usize {
    match path {
        "/v1/responses" => 0,
        "/v1/chat/completions" => 1,
        "/v1/messages" => 2,
        _ => 3,
    }
}

/// The session id of the log: a short digest of what the client sent, so lines of one conversation correlate and the
/// client's own identifier (which could be a user id) is not written down.
pub fn session_tag(headers: &HeaderMap) -> Option<String> {
    let raw = SESSION_HEADERS
        .iter()
        .find_map(|name| headers.get(*name))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|v| !v.is_empty())?;
    let digest = Sha256::digest(raw.as_bytes());
    Some(format!("s-{}", hex::encode(&digest[..5])))
}

/// The classes of our own error wording, in match order: (class, message prefixes, message fragments).
const ERROR_RULES: [(&str, &[&str], &[&str]); 7] = [
    ("stall", &["engine made no progress"], &[]),
    ("deadline", &[], &["exceeded configured execution deadline"]),
    ("memory_pressure", &[], &["memory_pressure"]),
    ("engine_refused", &["engine refused the generation"], &[]),
    (
        "stream_ended",
        &["engine stream ended"],
        &["without a terminal event"],
    ),
    (
        "cancel_timeout",
        &["engine did not terminate the generation"],
        &[],
    ),
    (
        "engine_lost",
        &[],
        &[
            "worker is restarting",
            "not attached to the engine",
            "runtime restarted",
            "stopped before completing",
        ],
    ),
];

/// A short error class and whether the message is our own wording (safe to log) rather than something that might
/// echo input.
pub fn classify_error(message: &str) -> (&'static str, bool) {
    for (class, prefixes, fragments) in ERROR_RULES {
        if prefixes.iter().any(|p| message.starts_with(p))
            || fragments.iter().any(|f| message.contains(f))
        {
            return (class, true);
        }
    }
    ("other", false)
}

/// The class of a rejection by HTTP status (a request that never reached the engine).
pub fn class_of_status(status: u16) -> &'static str {
    match status {
        400 | 404 | 405 | 413 | 415 | 422 => "bad_request",
        429 => "overloaded",
        503 => "unavailable",
        _ => "other",
    }
}

/// The serving profile named by `LELEKA_PROFILE`, when it is set and not empty.
fn profile_from_env() -> Option<String> {
    std::env::var("LELEKA_PROFILE")
        .ok()
        .filter(|p| !p.is_empty())
}

/// Who a request is: its id, the endpoint it asked for, its session tag and the model it was sent to.
pub struct ReqIdentity {
    pub id: String,
    pub endpoint: usize,
    pub sid: Option<String>,
    pub model: Option<String>,
}

impl ReqCtx {
    pub fn new(
        identity: ReqIdentity,
        memory: Option<Arc<crate::memory_view::MemoryView>>,
        clock: crate::ports::SharedClock,
    ) -> Self {
        Self {
            state: Mutex::new(Live {
                id: identity.id,
                sid: identity.sid,
                endpoint: identity.endpoint,
                stream: None,
                model: identity.model,
                profile: profile_from_env(),
                admitted: clock.now(),
                engine_start: None,
                first_token: None,
                done: None,
                error: None,
                http_status: None,
                restart: false,
                emitted: false,
                memory,
            }),
            clock,
        }
    }

    pub(super) fn with<T>(&self, f: impl FnOnce(&mut Live) -> T) -> Option<T> {
        self.state.lock().ok().map(|mut s| f(&mut s))
    }

    pub fn id(&self) -> String {
        self.with(|s| s.id.clone()).unwrap_or_default()
    }

    pub fn set_stream(&self, stream: bool) {
        self.with(|s| s.stream = Some(stream));
    }

    pub fn set_http_status(&self, status: u16) {
        self.with(|s| s.http_status = Some(status));
    }

    /// The worker handed the request to the engine: the queue wait ends.
    pub fn engine_start(&self) {
        self.with(|s| {
            s.engine_start.get_or_insert_with(|| self.clock.now());
        });
    }

    pub fn first_token(&self) {
        self.with(|s| {
            s.first_token.get_or_insert_with(|| self.clock.now());
        });
    }

    pub fn done(&self, done: &Done, disconnected: bool) {
        self.with(|s| {
            s.done = Some(DoneInfo {
                prompt_tokens: done.prompt_tokens,
                cached_tokens: done.reused.unwrap_or(0),
                output_tokens: done.generated,
                decode_ms: done.decode_ms,
                finish: match done.finish {
                    Finish::Stop => "stop",
                    Finish::Length => "length",
                    Finish::Cancel => "cancel",
                },
                disconnected,
            });
        });
    }

    pub fn error(&self, message: &str) {
        let (class, ours) = classify_error(message);
        let shown = if ours {
            leleka_obs::redact::clip(message, 160).to_owned()
        } else {
            format!("{} bytes", message.len())
        };
        self.with(|s| {
            if s.error.is_none() {
                s.error = Some((class, shown));
            }
        });
    }

    /// The engine was lost while this request was in flight.
    pub fn engine_restarted(&self) {
        self.with(|s| s.restart = true);
    }

    /// Write the record now (once).
    pub fn finalize(&self) {
        let record = self.with(|s| {
            if s.emitted {
                return None;
            }
            s.emitted = true;
            Some(Record::from_state(s, self.clock.now()))
        });
        if let Some(Some(record)) = record {
            record.publish();
        }
    }
}

impl Drop for ReqCtx {
    fn drop(&mut self) {
        let record = match self.state.get_mut() {
            Ok(state) if !state.emitted => {
                state.emitted = true;
                Some(Record::from_state(state, self.clock.now()))
            }
            _ => None,
        };
        if let Some(record) = record {
            record.publish();
        }
    }
}

impl std::fmt::Debug for ObsHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ObsHandle")
    }
}

impl PartialEq for ObsHandle {
    /// Never part of a request's identity.
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
