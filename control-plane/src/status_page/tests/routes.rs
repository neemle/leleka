//! Which routes answer without a key, and what the page is allowed to contain.
//!
//! This is the route table as a test: every path the router serves appears here exactly once, on one side of
//! the line or the other. `/ui-stats` and `/ui-stats/stream` are the only two that answer without a key, and
//! the paths under `/ui-stats/` that are not those two are checked too, because the keyless pair has to be
//! named exactly for a prefix not to open something else.
use std::sync::Arc;

use crate::{
    app::{AppState, HttpPolicy},
    auth::ApiKey,
    status_page::{PAGE_PATH, SOCKET_PATH, page},
};

use super::{Raw, WS_ACCEPT, serve};

/// A key that exists only in this test.
const KEY: &str = "fixture-only-not-a-real-secret-0001";

/// Every route that keeps needing the key: the method it answers and the path it answers on.
const PROTECTED: [(&str, &str); 33] = [
    ("GET", "/ready"),
    ("GET", "/status"),
    ("GET", "/metrics"),
    ("GET", "/props"),
    ("GET", "/slots"),
    ("GET", "/v1/status"),
    ("POST", "/v1/prefix_match"),
    ("POST", "/v1/reconfigure"),
    ("GET", "/mcp"),
    ("GET", "/settings"),
    ("POST", "/settings"),
    ("POST", "/load"),
    ("POST", "/unload"),
    ("POST", "/v1/load"),
    ("POST", "/v1/unload"),
    ("GET", "/models"),
    ("GET", "/v1/models"),
    ("GET", "/v1/models/some-model"),
    ("POST", "/v1/responses"),
    ("POST", "/v1/responses/input_tokens"),
    ("GET", "/v1/responses/some-id"),
    ("DELETE", "/v1/responses/some-id"),
    ("GET", "/v1/responses/some-id/input_items"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/messages"),
    ("POST", "/v1/messages/count_tokens"),
    ("GET", "/api/requests"),
    ("GET", "/admin/lifecycle"),
    ("POST", "/admin/drain"),
    ("POST", "/admin/resume"),
    ("GET", "/nothing-here"),
    ("GET", "/ui-stats/anything-else"),
    ("GET", "/ui-stats/stream/behind-it"),
];

/// A method other than `GET` on the two keyless paths is refused by the route table, not served: the keyless
/// allowance is a path, exactly two of them, and the router only answers `GET` there.
const METHOD_REFUSED: [(&str, &str); 4] =
    [("POST", PAGE_PATH), ("DELETE", PAGE_PATH), ("POST", SOCKET_PATH), ("PUT", PAGE_PATH)];

/// A state whose API key lives in a file, as it does in a running service.
fn state_with_key() -> AppState {
    let dir = std::env::temp_dir().join(format!("leleka-ui-stats-key-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("api-key");
    std::fs::write(&path, KEY).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    AppState {
        http: HttpPolicy { api_key: Some(Arc::new(ApiKey::from_file(&path).unwrap())), ..Default::default() },
        ..Default::default()
    }
}

/// The policy the page is served under, as one line the test can name.
const POLICY: &str = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; \
    connect-src 'self'; img-src 'none'; font-src 'none'; base-uri 'none'; form-action 'none'";

async fn status_of(client: &reqwest::Client, method: &str, url: &str) -> reqwest::StatusCode {
    let method = reqwest::Method::from_bytes(method.as_bytes()).unwrap();
    client.request(method, url).send().await.unwrap().status()
}

#[tokio::test]
async fn every_route_but_the_pages_two_still_needs_the_key() {
    let (base, server) = serve(state_with_key()).await;
    let client = reqwest::Client::new();
    for (method, path) in PROTECTED {
        assert_eq!(status_of(&client, method, &format!("{base}{path}")).await, 401, "{method} {path}");
    }
    for (method, path) in METHOD_REFUSED {
        assert_eq!(status_of(&client, method, &format!("{base}{path}")).await, 405, "{method} {path}");
    }
    server.abort();
}

#[tokio::test]
async fn the_page_and_its_socket_answer_with_no_key_at_all() {
    let (base, server) = serve(state_with_key()).await;
    let client = reqwest::Client::new();
    let page = client.get(format!("{base}{PAGE_PATH}")).send().await.unwrap();
    assert_eq!(page.status(), 200);
    assert_eq!(page.headers()["content-type"], "text/html; charset=utf-8");
    assert_eq!(page.headers()["content-security-policy"], POLICY);
    let (mut socket, head) = Raw::upgrade(&base, SOCKET_PATH).await;
    assert!(head.starts_with("HTTP/1.1 101"), "the socket was not upgraded: {head}");
    assert!(head.contains(WS_ACCEPT), "the accept token is not the RFC one: {head}");
    let hello = socket.text().await;
    assert_eq!(hello["t"], "hello");
    assert_eq!(hello["h"]["service"], "leleka-control-plane");
    server.abort();
}

/// A plain `GET` on the socket path is refused as a handshake, not served as a page.
#[tokio::test]
async fn the_socket_path_only_answers_to_an_upgrade() {
    let (base, server) = serve(AppState::default()).await;
    let (mut socket, head) = Raw::upgrade(&base, "/ui-stats/not-the-socket").await;
    assert!(head.contains("404"), "a path under /ui-stats/ was served: {head}");
    let plain = format!("GET {SOCKET_PATH} HTTP/1.1\r\nHost: {}\r\n\r\n", super::authority(&base));
    socket.write(plain.as_bytes()).await;
    assert!(socket.head().await.contains("400"), "a plain GET was not refused as a handshake");
    server.abort();
}

/// Nothing in the page can ask another machine for anything: no URL, no external script, font or image, and
/// no call that would fetch one.
#[test]
fn the_page_carries_nothing_that_could_leave_the_machine() {
    for forbidden in [
        "http://",
        "https://",
        "<link",
        "<img",
        "<iframe",
        "<embed",
        "<object",
        "<base",
        "src=",
        "srcset",
        "@import",
        "url(",
        "data:",
        "fetch(",
        "XMLHttpRequest",
        "EventSource",
        "sendBeacon",
        "import(",
    ] {
        assert!(!page::HTML.to_lowercase().contains(forbidden), "the page mentions {forbidden}");
    }
}

/// The page is one file that themes itself and knows where its socket is.
#[test]
fn the_page_is_one_file_that_themes_itself() {
    for needed in
        ["prefers-color-scheme", "localStorage", "data-theme", "WebSocket", SOCKET_PATH, "<svg", "service down"]
    {
        assert!(page::HTML.contains(needed), "the page does not mention {needed}");
    }
    assert_eq!(page::HTML.matches("<script").count(), 1, "the page has more than its own script");
    assert!(page::HTML.matches("<style").count() == 1, "the page has more than its own style");
}
