//! The two routes of the page: the HTML and the socket. Both answer without a key (auth.rs names them), and
//! neither takes anything from the client beyond the handshake.
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};

use super::{handshake, page, snapshot, socket};
use crate::app::AppState;

/// The page is one file: its own style and script, and nothing else. No other origin may be contacted and
/// no other resource loaded, which is what the acceptance criterion "nothing leaves the machine" means.
const CONTENT_SECURITY_POLICY: &str = concat!(
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; ",
    "connect-src 'self'; img-src 'none'; font-src 'none'; base-uri 'none'; form-action 'none'",
);

/// The name of the policy header. It is not one of the ones the `http` crate names.
const POLICY_HEADER: HeaderName = HeaderName::from_static("content-security-policy");

/// `GET /ui-stats`: the page.
pub async fn page_route() -> Response {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8")),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
            (header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff")),
            (POLICY_HEADER, HeaderValue::from_static(CONTENT_SECURITY_POLICY)),
        ],
        page::HTML,
    )
        .into_response()
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|value| value.to_str().ok())
}

/// The two headers that say "upgrade this to a WebSocket".
fn wants_upgrade(headers: &HeaderMap) -> bool {
    let connection = header(headers, "connection").unwrap_or_default().to_ascii_lowercase();
    connection.contains("upgrade") && header(headers, "upgrade").unwrap_or_default().eq_ignore_ascii_case("websocket")
}

/// Only version 13 is spoken: the one every browser uses and the only one whose framing is implemented.
fn speaks_version(headers: &HeaderMap) -> bool {
    header(headers, "sec-websocket-version") == Some("13")
}

/// A refusal that says why, in the words of the protocol.
fn refused(why: &'static str) -> Response {
    (StatusCode::BAD_REQUEST, [(header::UPGRADE, HeaderValue::from_static("websocket"))], why).into_response()
}

/// The handshake the page's script performs: the answer its key asks for, or the refusal that says what was
/// missing. Nothing else about the request is looked at.
fn accept_of(headers: &HeaderMap) -> Result<String, Response> {
    if !wants_upgrade(headers) {
        return Err(refused("send an Upgrade: websocket request"));
    }
    if !speaks_version(headers) {
        return Err(refused("this server speaks WebSocket version 13 only"));
    }
    let Some(key) = header(headers, "sec-websocket-key") else {
        return Err(refused("Sec-WebSocket-Key is missing"));
    };
    handshake::accept(key).ok_or_else(|| refused("Sec-WebSocket-Key is not the base64 of 16 bytes"))
}

/// The socket limit is reached: the page will try again, and the browser is told when to come back.
fn at_capacity() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        [(header::RETRY_AFTER, HeaderValue::from_static("2"))],
        "this server already serves as many sockets as it allows",
    )
        .into_response()
}

/// The frames a socket is promised before anything else: which service this is, and the 30 minutes behind it.
async fn opening_for(state: &AppState) -> Vec<String> {
    let rows = state.services.stats.recent_rows(state.services.request_metrics.rows());
    state.services.stats.opening(&snapshot::header(state).await, &rows)
}

/// The answer that hands the connection over, with the token that proves both ends spoke the same upgrade.
fn switching(accept: String) -> Response {
    Response::builder()
        .status(StatusCode::SWITCHING_PROTOCOLS)
        .header(header::CONNECTION, "upgrade")
        .header(header::UPGRADE, "websocket")
        .header("sec-websocket-accept", accept)
        .body(axum::body::Body::empty())
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// `GET /ui-stats/stream`: the socket the page opens. It is read-only: nothing a client sends can change
/// anything, and a message that is not a ping closes the socket (`socket.rs`).
pub async fn socket_route(State(state): State<AppState>, request: Request) -> Response {
    let (mut parts, _) = request.into_parts();
    let accept = match accept_of(&parts.headers) {
        Ok(accept) => accept,
        Err(refused) => return refused,
    };
    let Some(on_upgrade) = parts.extensions.remove::<hyper::upgrade::OnUpgrade>() else {
        return refused("this server does not allow the connection to be upgraded");
    };
    let Some((guard, rx)) = state.services.stats.attach() else {
        return at_capacity();
    };
    let opening = opening_for(&state).await;
    tokio::spawn(async move {
        if let Ok(upgraded) = on_upgrade.await {
            socket::run(guard, rx, upgraded, opening).await;
        }
    });
    switching(accept)
}
