//! The fixture child process, profile builders and the fake server of the managed worker tests.

use std::net::SocketAddr;
use std::time::Duration;
use strata_desktop_core::managed_worker::Profile;
use strata_desktop_core::node::proto::*;
use strata_desktop_core::node::{self};
use tokio::net::TcpListener;

pub(super) const TOKEN: &str = "synthetic-lifecycle-test-token-32bytes";

pub(super) const OUTPUT: &str =
    r#"{"id":"resp_fixture","object":"response","status":"completed","output":[]}"#;

pub(super) async fn profile(model: &str) -> Profile {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = l.local_addr().unwrap();
    drop(l);
    Profile {
        schema_version: 1,
        id: "fixture".into(),
        model: model.into(),
        executable: std::env::current_exe().unwrap(),
        args: vec![
            "--exact".into(),
            "fixture".into(),
            "--ignored".into(),
            "--nocapture".into(),
        ],
        endpoint,
        startup_timeout_ms: 1500,
        capabilities: vec!["responses".into()],
    }
}

pub(super) fn command(action: i32, grace: u32) -> WorkerCommand {
    WorkerCommand {
        operation_id: uuid::Uuid::new_v4().to_string(),
        action,
        drain_timeout_ms: grace,
        expected_epoch: String::new(),
    }
}

pub(super) struct Server {
    pub(super) address: SocketAddr,
    pub(super) task: tokio::task::JoinHandle<()>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

pub(super) async fn serve(p: Profile) -> Server {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = l.local_addr().unwrap();
    let agent = node::Agent::managed(TOKEN.into(), p).unwrap();
    Server {
        address,
        task: tokio::spawn(async move {
            agent.serve(l, std::future::pending()).await.unwrap();
        }),
    }
}

pub(super) fn req<T>(v: T) -> tonic::Request<T> {
    node::authorized(v, TOKEN).unwrap()
}

pub(super) async fn remote_finish(
    c: &mut node_client::NodeClient<tonic::transport::Channel>,
    op: WorkerCommand,
) -> WorkerOperation {
    let id = op.operation_id.clone();
    c.control_worker(req(op)).await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let op = c
                .operation_status(req(OperationQuery {
                    operation_id: id.clone(),
                }))
                .await
                .unwrap()
                .into_inner();
            if op.status == "succeeded" || op.status == "failed" {
                break op;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap()
}
