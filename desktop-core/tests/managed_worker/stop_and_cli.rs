//! Stop timeout with an active request and the CLI profile.

use crate::harness::{OUTPUT, TOKEN, command, profile, remote_finish, req, serve};
use std::time::Duration;
use strata_desktop_core::node::proto::*;
use strata_desktop_core::node::{self};
use tokio::net::TcpListener;

type Client = strata_desktop_core::node::proto::node_client::NodeClient<tonic::transport::Channel>;

fn spawn_slow_request(mut response_client: Client) -> tokio::task::JoinHandle<Vec<u8>> {
    tokio::spawn(async move {
        let mut stream = response_client
            .respond(req(ResponseRequest {
                json: br#"{"model":"fixture","input":"synthetic","stream":false}"#.to_vec(),
            }))
            .await
            .unwrap()
            .into_inner();
        let mut data = vec![];
        while let Some(f) = stream.message().await.unwrap() {
            if let Some(response_frame::Payload::Data(b)) = f.payload {
                data.extend(b)
            }
        }
        data
    })
}

async fn wait_for_one_active_response(c: &mut Client) {
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if c.handshake(req(Hello {
                protocol_version: 1,
            }))
            .await
            .unwrap()
            .into_inner()
            .active_responses
                == 1
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn stop_timeout_does_not_kill_active_request() {
    let server = serve(profile("slow").await).await;
    let mut c = node::connect(server.address).await.unwrap();
    assert_eq!(
        remote_finish(&mut c, command(1, 0)).await.status,
        "succeeded"
    );
    let request = spawn_slow_request(c.clone());
    wait_for_one_active_response(&mut c).await;
    // Give the request time to acquire its lease before draining.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        remote_finish(&mut c, command(2, 0)).await.reason,
        "drain_timeout"
    );
    assert_ne!(
        c.worker_status(req(Empty {}))
            .await
            .unwrap()
            .into_inner()
            .pid,
        0
    );
    assert_eq!(request.await.unwrap(), OUTPUT.as_bytes());
    assert_eq!(
        remote_finish(&mut c, command(2, 1000)).await.status,
        "succeeded"
    );
}

struct FileGuard(std::path::PathBuf);

impl Drop for FileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn write_profile_file(
    p: &strata_desktop_core::managed_worker::Profile,
) -> (std::path::PathBuf, FileGuard) {
    let path = std::env::temp_dir().join(format!("strata-profile-{}.json", uuid::Uuid::new_v4()));
    let guard = FileGuard(path.clone());
    std::fs::write(
        &path,
        serde_json::to_vec(&serde_json::json!({
            "schema_version":1,"id":p.id,"model":p.model,"executable":p.executable,"args":p.args,
            "endpoint":p.endpoint,"startup_timeout_ms":p.startup_timeout_ms
        }))
        .unwrap(),
    )
    .unwrap();
    (path, guard)
}

async fn spawn_node(path: &std::path::Path) -> (tokio::process::Child, String) {
    let mut node = tokio::process::Command::new(env!("CARGO_BIN_EXE_strata-desktop"))
        .args([
            "node",
            "--listen",
            "127.0.0.1:0",
            "--token-env",
            "STRATA_NODE_TOKEN",
            "--worker-profile",
        ])
        .arg(path)
        .env("STRATA_NODE_TOKEN", TOKEN)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let address = read_listen_address(&mut node).await;
    (node, address)
}

/// The address the node prints on its first stdout line.
async fn read_listen_address(node: &mut tokio::process::Child) -> String {
    use tokio::io::{AsyncBufReadExt, BufReader};
    let mut lines = BufReader::new(node.stdout.take().unwrap()).lines();
    let line = tokio::time::timeout(Duration::from_secs(5), lines.next_line())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    serde_json::from_str::<serde_json::Value>(&line).unwrap()["endpoint"]
        .as_str()
        .unwrap()
        .trim_start_matches("http://")
        .to_string()
}

async fn cli(address: &str, action: &[&str]) -> serde_json::Value {
    let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_strata-desktop"));
    command
        .args([
            "worker",
            "--node",
            address,
            "--token-env",
            "STRATA_NODE_TOKEN",
        ])
        .args(action)
        .env("STRATA_NODE_TOKEN", TOKEN)
        .kill_on_drop(true);
    let output = tokio::time::timeout(Duration::from_secs(5), command.output())
        .await
        .unwrap()
        .unwrap();
    assert!(output.status.success(), "CLI action failed");
    serde_json::from_slice(&output.stdout).unwrap()
}

fn epoch_command(
    operation_id: String,
    action: i32,
    drain_timeout_ms: u32,
    expected_epoch: &str,
) -> WorkerCommand {
    WorkerCommand {
        operation_id,
        action,
        drain_timeout_ms,
        expected_epoch: expected_epoch.to_string(),
    }
}

async fn node_epoch(c: &mut Client) -> String {
    let hello = Hello {
        protocol_version: 1,
    };
    c.handshake(req(hello))
        .await
        .unwrap()
        .into_inner()
        .agent_epoch
}

#[tokio::test]
async fn cli_profile_start_status_stop_and_node_drop_cleanup() {
    let p = profile("test").await;
    let (path, _file) = write_profile_file(&p);
    let (mut node, address) = spawn_node(&path).await;
    assert_eq!(cli(&address, &["status"]).await["phase"], "stopped");
    let id = uuid::Uuid::new_v4().to_string();
    assert_eq!(cli(&address, &["start", &id]).await["operation_id"], id);
    let mut c = node::connect(address.parse().unwrap()).await.unwrap();
    let epoch = node_epoch(&mut c).await;
    let start = epoch_command(id.clone(), 1, 0, &epoch);
    assert_eq!(remote_finish(&mut c, start).await.status, "succeeded");
    assert_eq!(
        cli(&address, &["operation", &id]).await["status"],
        "succeeded"
    );
    assert_eq!(cli(&address, &["status"]).await["phase"], "ready");
    let id = uuid::Uuid::new_v4().to_string();
    cli(&address, &["stop", &id]).await;
    let stop = epoch_command(id, 2, 30000, &epoch);
    assert_eq!(remote_finish(&mut c, stop).await.status, "succeeded");
    node.kill().await.unwrap();
    node.wait().await.unwrap();
    assert!(TcpListener::bind(p.endpoint).await.is_ok());
}
