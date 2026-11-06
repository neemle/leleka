//! Streamable HTTP servers, the configuration spellings and the hub report.

use crate::harness::{fake_path, hub, names, python, stdio};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use strata_control::mcp::{Settings, servers_from, settings_from};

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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streamable_http_servers_answer_as_json_or_as_an_event_stream() {
    if python().is_none() {
        eprintln!("python3 not found: skipped");
        return;
    }
    let port = {
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        probe.local_addr().unwrap().port()
    };
    let _server = HttpFake::start(port);
    let hub =
        hub(
            vec![
            (
                "web",
                json!({"url": format!("http://127.0.0.1:{port}/mcp"), "headers": {"X-Test": "1"}})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
            (
                "down",
                json!({"url": "http://127.0.0.1:9/mcp"}).as_object().unwrap().clone(),
            ),
        ],
            Settings {
                timeout_s: 1.5,
                ..Settings::default()
            },
        );
    hub.start().await;
    let status = hub.status().await;
    let server = |n: &str, status: &Value| -> Value {
        status["servers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["name"] == n)
            .unwrap()
            .clone()
    };
    assert_eq!(server("web", &status)["transport"], "http");
    assert_eq!(server("web", &status)["status"], "ready", "{status}");
    assert_eq!(names(&status, "web").len(), 6); // paged, with the session id on every request
    // tools/call answers as an event stream with a progress notification first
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
    let down = server("down", &hub.status().await);
    assert_eq!(down["status"], "failed");
    assert!(down["error"].as_str().unwrap().contains("could not reach"));
    hub.close().await;
}

#[test]
fn config_accepts_both_spellings_and_checks_every_entry() {
    let both = servers_from(
        &json!({"a": {"command": "x"}, "off": {"url": "http://h/mcp", "disabled": true}}),
        "config mcp_servers",
    )
    .unwrap();
    assert_eq!(both.keys().collect::<Vec<_>>(), ["a"]);
    for (bad, why) in [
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
    ] {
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn get_mcp_reports_the_hub_or_an_empty_list() {
    use std::sync::Arc;
    use strata_control::app::{AppState, Services, router};

    async fn get(state: AppState) -> Value {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let app = router(state);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let text = reqwest::get(url).await.unwrap().text().await.unwrap();
        let answer: Value = serde_json::from_str(&text).unwrap();
        server.abort();
        answer
    }
    assert_eq!(
        get(AppState::default()).await,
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
    let answer = get(state).await;
    assert_eq!(answer["servers"][0]["status"], "failed");
    assert_eq!(answer["tools"], 0);
    assert_eq!(answer["settings"]["max_rounds"], 8);
    hub.close().await;
}
