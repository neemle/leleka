//! Streamable HTTP servers, the configuration spellings and the hub report.

use crate::harness::{fake_path, hub, names, python, stdio};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use leleka_control_plane::mcp::{Hub, Settings, servers_from, settings_from};

struct HttpFake(Child);

impl HttpFake {
    fn start(port: u16) -> Self {
        let mut child = Command::new("python3")
            .arg(fake_path())
            .args(["--http", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert!(line.contains("listening"), "{line}");
        Self(child)
    }
}

impl Drop for HttpFake {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn free_port() -> u16 {
    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    probe.local_addr().unwrap().port()
}

/// One server over HTTP (with a header) and one nobody listens on.
fn http_hub(port: u16) -> Hub {
    let web = json!({"url": format!("http://127.0.0.1:{port}/mcp"), "headers": {"X-Test": "1"}});
    let down = json!({"url": "http://127.0.0.1:9/mcp"});
    hub(
        vec![
            ("web", web.as_object().unwrap().clone()),
            ("down", down.as_object().unwrap().clone()),
        ],
        Settings {
            timeout_s: 1.5,
            ..Settings::default()
        },
    )
}

fn server_of(name: &str, status: &Value) -> Value {
    status["servers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == name)
        .unwrap()
        .clone()
}

/// tools/call answers as an event stream with a progress notification first
async fn assert_web_calls(hub: &Hub) {
    assert_eq!(
        hub.call("web__echo", json!({"text": "over http"}), None)
            .await
            .unwrap()
            .text,
        "over http"
    );
    assert_eq!(
        hub.call("web__fail", json!({}), None).await.unwrap().text,
        "error: it failed on purpose"
    );
    let r = hub
        .call("web__sleep", json!({"seconds": 4}), None)
        .await
        .unwrap();
    assert!(r.text.contains("timed out"), "{}", r.text);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streamable_http_servers_answer_as_json_or_as_an_event_stream() {
    if python().is_none() {
        eprintln!("python3 not found: skipped");
        return;
    }
    let port = free_port();
    let _server = HttpFake::start(port);
    let hub = http_hub(port);
    hub.start().await;
    let status = hub.status().await;
    assert_eq!(server_of("web", &status)["transport"], "http");
    assert_eq!(server_of("web", &status)["status"], "ready", "{status}");
    assert_eq!(names(&status, "web").len(), 6); // paged, with the session id on every request
    assert_web_calls(&hub).await;
    let down = server_of("down", &hub.status().await);
    assert_eq!(down["status"], "failed");
    assert!(down["error"].as_str().unwrap().contains("could not reach"));
    hub.close().await;
}

fn bad_configs() -> [(Value, &'static str); 4] {
    [
        (json!({"a": {}}), "needs \"command\""),
        (
            json!({"a": {"command": "x", "args": "y"}}),
            "\"args\" must be a list",
        ),
        (
            json!({"a": {"url": "http://h", "type": "sse"}}),
            "old SSE transport",
        ),
        (
            json!({"a": {"url": "http://h", "headers": ["x"]}}),
            "\"headers\" must be an object",
        ),
    ]
}

#[test]
fn config_accepts_both_spellings_and_checks_every_entry() {
    let both = servers_from(
        &json!({"a": {"command": "x"}, "off": {"url": "http://h/mcp", "disabled": true}}),
        "config mcp_servers",
    )
    .unwrap();
    assert_eq!(both.keys().collect::<Vec<_>>(), ["a"]);
    for (bad, why) in bad_configs() {
        let error = servers_from(&bad, "config mcpServers").unwrap_err();
        assert!(error.contains(why), "{error}");
        assert!(
            error.starts_with("[strata] config mcpServers: MCP server 'a'"),
            "{error}"
        );
    }
    assert!(
        settings_from(&json!({"max_rounds": 0}))
            .unwrap_err()
            .contains("positive integer")
    );
}

async fn get_mcp(state: leleka_control_plane::app::AppState) -> Value {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    let app = leleka_control_plane::app::router(state);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let text = reqwest::get(url).await.unwrap().text().await.unwrap();
    let answer: Value = serde_json::from_str(&text).unwrap();
    server.abort();
    answer
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn get_mcp_reports_the_hub_or_an_empty_list() {
    use std::sync::Arc;
    use leleka_control_plane::app::{AppState, Services};

    assert_eq!(
        get_mcp(AppState::default()).await,
        json!({"servers": [], "tools": 0})
    );
    let hub = Arc::new(hub(
        vec![("broken", stdio(&["--crash-at-start"], None))],
        Settings::default(),
    ));
    hub.start().await;
    let state = AppState {
        services: Services {
            mcp: Some(hub.clone()),
            ..Default::default()
        },
        ..Default::default()
    };
    let answer = get_mcp(state).await;
    assert_eq!(answer["servers"][0]["status"], "failed");
    assert_eq!(answer["tools"], 0);
    assert_eq!(answer["settings"]["max_rounds"], 8);
    hub.close().await;
}
