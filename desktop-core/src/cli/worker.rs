//! `worker`: one status, start, stop or operation query against a node.
use strata_desktop_core::node::{self, proto::*};

type Failure = Box<dyn std::error::Error>;
type Client = node_client::NodeClient<tonic::transport::Channel>;

const USAGE: &str =
    "worker --node LOOPBACK:PORT --token-env ENV status|start UUID|stop UUID|operation UUID";

pub(crate) async fn run(args: &[String]) -> Result<(), Failure> {
    let (address, env, action, rest) = split_options(args)?;
    let token = std::env::var(env).map_err(|_| "missing node credential")?;
    let mut client = node::connect(address.parse()?).await?;
    let value = run_worker_action(&mut client, &token, action, rest).await?;
    println!("{}", serde_json::to_string(&value)?);
    Ok(())
}

/// `--node ADDRESS --token-env ENV ACTION [ARGS]` as (address, credential variable, action, arguments).
fn split_options(args: &[String]) -> Result<(&String, &String, &String, &[String]), Failure> {
    let [n, address, t, env, action, rest @ ..] = args else {
        return Err(USAGE.into());
    };
    if n != "--node" || t != "--token-env" {
        return Err("invalid worker options".into());
    }
    Ok((address, env, action, rest))
}

async fn run_worker_action(
    client: &mut Client,
    token: &str,
    action: &str,
    rest: &[String],
) -> Result<serde_json::Value, Failure> {
    match (action, rest) {
        ("status", []) => status(client, token).await,
        ("start" | "stop", [id]) => control(client, token, action, id).await,
        ("operation", [id]) => operation(client, token, id).await,
        _ => Err("invalid worker action; supply a stable operation UUID for commands".into()),
    }
}

fn worker_request<T>(message: T, token: &str) -> Result<tonic::Request<T>, tonic::Status> {
    let mut request = node::authorized(message, token)?;
    request.set_timeout(std::time::Duration::from_secs(5));
    Ok(request)
}

async fn status(client: &mut Client, token: &str) -> Result<serde_json::Value, Failure> {
    let s = client
        .worker_status(worker_request(Empty {}, token)?)
        .await?
        .into_inner();
    Ok(
        serde_json::json!({"profile_id":s.profile_id,"model":s.model,"phase":s.phase,"pid":s.pid,"reason":s.reason}),
    )
}

async fn control(
    client: &mut Client,
    token: &str,
    action: &str,
    id: &str,
) -> Result<serde_json::Value, Failure> {
    let hello = Hello {
        protocol_version: 1,
    };
    let epoch = client
        .handshake(worker_request(hello, token)?)
        .await?
        .into_inner()
        .agent_epoch;
    let command = WorkerCommand {
        operation_id: id.to_string(),
        expected_epoch: epoch,
        action: if action == "start" { 1 } else { 2 },
        drain_timeout_ms: if action == "stop" { 30000 } else { 0 },
    };
    let s = client
        .control_worker(worker_request(command, token)?)
        .await?
        .into_inner();
    Ok(serde_json::json!({"operation_id":s.operation_id,"status":s.status,"reason":s.reason}))
}

async fn operation(
    client: &mut Client,
    token: &str,
    id: &str,
) -> Result<serde_json::Value, Failure> {
    let query = OperationQuery {
        operation_id: id.to_string(),
    };
    let s = client
        .operation_status(worker_request(query, token)?)
        .await?
        .into_inner();
    Ok(serde_json::json!({"operation_id":s.operation_id,"status":s.status,"reason":s.reason}))
}
