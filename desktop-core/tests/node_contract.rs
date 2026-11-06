use axum::{Router, body::Body, routing::post};
use std::{collections::BTreeMap, time::Duration};
use strata_desktop_core::{
    gateway,
    node::{self, proto::*},
};
use tokio::net::TcpListener;
use tonic::Code;
const TOKEN: &str = "synthetic-test-credential-32-bytes-only";
struct Server {
    address: std::net::SocketAddr,
    task: tokio::task::JoinHandle<()>,
}
impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}
async fn server(gateway: Option<gateway::Gateway>) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let agent = node::Agent::new(TOKEN.into(), gateway).unwrap();
    let task =
        tokio::spawn(async move { agent.serve(listener, std::future::pending()).await.unwrap() });
    Server { address, task }
}
fn req<T>(message: T) -> tonic::Request<T> {
    node::authorized(message, TOKEN).unwrap()
}
async fn fake(body: &'static str, delay: bool) -> (Server, gateway::Gateway) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router=Router::new().route("/v1/responses",post(move ||async move {
        let stream=async_stream::stream! {
            if delay {tokio::time::sleep(Duration::from_millis(150)).await;}
            for bytes in body.as_bytes().chunks(3) { yield Ok::<_,std::io::Error>(bytes.to_vec()); }
        };
        axum::response::Response::builder().header("content-type","text/event-stream").body(Body::from_stream(stream)).unwrap()
    }));
    let task = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let g = gateway::Gateway::with_token(
        gateway::Config {
            schema_version: 1,
            listen: "127.0.0.1:0".parse().unwrap(),
            token_env: "UNUSED".into(),
            queue_limit: 4,
            queue_timeout_ms: 1000,
            request_timeout_ms: 3000,
            groups: vec![gateway::Group {
                id: "local".into(),
                slots: 1,
                available_bytes: 100,
            }],
            deployments: vec![gateway::Deployment {
                id: "test".into(),
                model: "test".into(),
                endpoint: format!("http://{address}"),
                token_env: None,
                group: "local".into(),
                slots: 1,
                request_bytes: 1,
                capabilities: vec!["responses".into(), "tools".into()],
            }],
            aliases: BTreeMap::new(),
        },
        TOKEN.into(),
    )
    .unwrap();
    (Server { address, task }, g)
}
#[tokio::test]
async fn auth_version_capabilities_bounds_and_loopback() {
    let server = server(None).await;
    let mut client = node::connect(server.address).await.unwrap();
    assert_eq!(
        client
            .handshake(Hello {
                protocol_version: 1
            })
            .await
            .unwrap_err()
            .code(),
        Code::Unauthenticated
    );
    assert_eq!(
        client
            .handshake(req(Hello {
                protocol_version: 2
            }))
            .await
            .unwrap_err()
            .code(),
        Code::FailedPrecondition
    );
    let snapshot = client
        .handshake(req(Hello {
            protocol_version: 1,
        }))
        .await
        .unwrap()
        .into_inner();
    assert!(
        !snapshot
            .capabilities
            .iter()
            .any(|s| s.contains("responses"))
    );
    assert_eq!(
        client.hardware(Empty {}).await.unwrap_err().code(),
        Code::Unauthenticated
    );
    assert_eq!(
        client
            .plan(JsonDocument { json: vec![] })
            .await
            .unwrap_err()
            .code(),
        Code::Unauthenticated
    );
    assert_eq!(
        client.models(Empty {}).await.unwrap_err().code(),
        Code::Unauthenticated
    );
    assert_eq!(
        client
            .respond(ResponseRequest { json: vec![] })
            .await
            .unwrap_err()
            .code(),
        Code::Unauthenticated
    );
    assert_eq!(
        client.watch(Cursor::default()).await.unwrap_err().code(),
        Code::Unauthenticated
    );
    assert_eq!(
        client
            .plan(req(JsonDocument {
                json: vec![b' '; 1024 * 1024 + 1]
            }))
            .await
            .unwrap_err()
            .code(),
        Code::ResourceExhausted
    );
    assert!(
        node::connect("192.0.2.1:1234".parse().unwrap())
            .await
            .is_err()
    );
    let listener = TcpListener::bind("0.0.0.0:0").await.unwrap();
    assert!(
        node::Agent::new(TOKEN.into(), None)
            .unwrap()
            .serve(listener, async {})
            .await
            .is_err()
    );
}
#[tokio::test]
async fn watch_reconnect_limits_and_new_epoch_snapshot() {
    let a = server(None).await;
    let mut client = node::connect(a.address).await.unwrap();
    let mut subscriptions = vec![];
    for _ in 0..16 {
        let mut stream = client
            .watch(req(Cursor {
                agent_epoch: "old".into(),
                sequence: u64::MAX,
            }))
            .await
            .unwrap()
            .into_inner();
        let state = stream.message().await.unwrap().unwrap();
        assert!(state.full_snapshot);
        assert_ne!(state.agent_epoch, "old");
        assert_eq!(state.sequence, 1);
        subscriptions.push(stream);
    }
    assert_eq!(
        client
            .watch(req(Cursor::default()))
            .await
            .unwrap_err()
            .code(),
        Code::ResourceExhausted
    );
    let epoch = client
        .handshake(req(Hello {
            protocol_version: 1,
        }))
        .await
        .unwrap()
        .into_inner()
        .agent_epoch;
    drop(subscriptions);
    let b = server(None).await;
    let mut other = node::connect(b.address).await.unwrap();
    let mut stream = other
        .watch(req(Cursor {
            agent_epoch: epoch.clone(),
            sequence: 1,
        }))
        .await
        .unwrap()
        .into_inner();
    assert_ne!(stream.message().await.unwrap().unwrap().agent_epoch, epoch);
}
const SSE: &str = "data: {\"type\":\"response.function_call_arguments.delta\",\"delta\":\"{\\\"x\\\":1}\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_test\"}}\n\n";
#[tokio::test]
async fn responses_preserve_bytes_terminal_and_control_during_generation() {
    let (_fake, g) = fake(SSE, true).await;
    let server = server(Some(g)).await;
    let mut client = node::connect(server.address).await.unwrap();
    let mut watch = client
        .watch(req(Cursor::default()))
        .await
        .unwrap()
        .into_inner();
    let first = watch.message().await.unwrap().unwrap();
    let mut stream = client
        .respond(req(ResponseRequest {
            json: br#"{"model":"test","stream":true,"input":"synthetic"}"#.to_vec(),
        }))
        .await
        .unwrap()
        .into_inner();
    let active = watch.message().await.unwrap().unwrap();
    assert_eq!(active.active_responses, 1);
    assert!(active.sequence > first.sequence);
    let snapshot = tokio::time::timeout(
        Duration::from_secs(1),
        client.handshake(req(Hello {
            protocol_version: 1,
        })),
    )
    .await
    .unwrap()
    .unwrap()
    .into_inner();
    assert_eq!(snapshot.active_responses, 1);
    let mut bytes = vec![];
    let mut end = false;
    let mut headers = false;
    while let Some(frame) = stream.message().await.unwrap() {
        match frame.payload.unwrap() {
            response_frame::Payload::Headers(h) => {
                assert!(!headers);
                assert_eq!(h.status, 200);
                headers = true
            }
            response_frame::Payload::Data(b) => {
                assert!(headers && !end);
                bytes.extend(b)
            }
            response_frame::Payload::End(_) => {
                assert!(!end);
                end = true
            }
        }
    }
    assert!(end);
    assert_eq!(bytes, SSE.as_bytes());
    let complete = watch.message().await.unwrap().unwrap();
    assert_eq!(complete.active_responses, 0);
    let reconnect = client
        .watch(req(Cursor {
            agent_epoch: complete.agent_epoch.clone(),
            sequence: 1,
        }))
        .await
        .unwrap()
        .into_inner()
        .message()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(reconnect.sequence, complete.sequence);
    assert!(reconnect.full_snapshot);
}
#[tokio::test]
async fn interrupted_upstream_is_error_not_end_and_quarantines() {
    let (_fake, g) = fake("data: {\"type\":\"response.created\"}\n\n", false).await;
    let server = server(Some(g)).await;
    let mut client = node::connect(server.address).await.unwrap();
    let input = || {
        req(ResponseRequest {
            json: br#"{"model":"test","stream":true}"#.to_vec(),
        })
    };
    let mut s = client.respond(input()).await.unwrap().into_inner();
    loop {
        match s.message().await {
            Err(e) => {
                assert_eq!(e.code(), Code::Aborted);
                break;
            }
            Ok(Some(f)) => assert!(!matches!(f.payload, Some(response_frame::Payload::End(_)))),
            Ok(None) => panic!("missing interruption error"),
        }
    }
    let mut second = client.respond(input()).await.unwrap().into_inner();
    let header = second.message().await.unwrap().unwrap();
    assert!(matches!(header.payload,Some(response_frame::Payload::Headers(h)) if h.status==504));
}

#[tokio::test]
async fn harness_http_to_grpc_to_worker_preserves_stream_and_auth() {
    let (_fake, g) = fake(SSE, false).await;
    let node = server(Some(g)).await;
    let proxy = serve_proxy(&node).await;
    let address = proxy.address;
    let client = reqwest::Client::new();
    let url = format!("http://{address}/v1/responses");
    assert_eq!(
        client.post(&url).body("{}").send().await.unwrap().status(),
        401
    );
    let response = client
        .post(&url)
        .bearer_auth(TOKEN)
        .body(r#"{"model":"test","stream":true}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.text().await.unwrap(), SSE);
    let models = client
        .get(format!("http://{address}/v1/models"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(models.status(), 200);
    assert!(models.text().await.unwrap().contains("test"));
}

#[tokio::test]
async fn disconnect_releases_transport_count_but_does_not_reuse_unconfirmed_worker() {
    let (_fake, g) = fake(SSE, true).await;
    let node = server(Some(g)).await;
    let mut client = node::connect(node.address).await.unwrap();
    let input = || {
        req(ResponseRequest {
            json: br#"{"model":"test","stream":true}"#.to_vec(),
        })
    };
    let mut stream = client.respond(input()).await.unwrap().into_inner();
    assert!(matches!(
        stream.message().await.unwrap().unwrap().payload,
        Some(response_frame::Payload::Headers(_))
    ));
    drop(stream);
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if client
                .handshake(req(Hello {
                    protocol_version: 1,
                }))
                .await
                .unwrap()
                .into_inner()
                .active_responses
                == 0
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let mut second = client.respond(input()).await.unwrap().into_inner();
    assert!(
        matches!(second.message().await.unwrap().unwrap().payload,Some(response_frame::Payload::Headers(h)) if h.status==504)
    );
}

/// An HTTP proxy in front of `node`, speaking gRPC to it with the test credential.
async fn serve_proxy(node: &Server) -> Server {
    let proxy = strata_desktop_core::node_proxy::Proxy::connect(node.address, TOKEN.into())
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let task = tokio::spawn(async move { axum::serve(listener, proxy.router()).await.unwrap() });
    Server { address, task }
}
