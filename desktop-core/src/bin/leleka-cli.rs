//! Configuration and typed lifecycle control through the local daemon.
use serde_json::{Value, json};
use std::{path::Path, time::Duration};
use strata_desktop_core::runtime_gateway::Config;

type Failure = Box<dyn std::error::Error>;
/// The daemon route of a command and the JSON body it posts (none: a GET).
type Route = (&'static str, Option<Value>);

const HELP: &str = concat!(
    "leleka-cli --config PATH validate|models|status|load MODEL native|load MODEL kar-ple PROFILE|",
    "load-mtp MODEL PROFILE|unload MODEL|operation MODEL UUID EPOCH\n",
    "MTP profiles: qwen4exp-native-mtp-v1 or qwen4exp-kar-ple-mtp-v1 (experimental). ",
    "Load and unload print an operation UUID before sending. ",
    "They never retry uncertain commands; query that UUID with operation."
);

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.as_slice() == ["--help"] {
        println!("{HELP}");
        return Ok(());
    }
    run(&args).await
}

async fn run(args: &[String]) -> Result<(), Failure> {
    let config = read_config(args)?;
    let command: Vec<&str> = args[2..].iter().map(String::as_str).collect();
    if command.as_slice() == ["validate"] {
        println!("configuration_valid");
        return Ok(());
    }
    check_mtp_profile(&command)?;
    let link = DaemonLink::new(&config)?;
    let (route, body) = command_route(&link, &config, &command).await?;
    let result = link.request(route, body).await?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn read_config(args: &[String]) -> Result<Config, Failure> {
    if args.len() < 3 || args[0] != "--config" {
        return Err("invalid_cli_arguments".into());
    }
    Ok(Config::read(Path::new(&args[1]))?)
}

fn check_mtp_profile(command: &[&str]) -> Result<(), Failure> {
    let known = matches!(
        command,
        [
            "load-mtp",
            _,
            "qwen4exp-native-mtp-v1" | "qwen4exp-kar-ple-mtp-v1"
        ]
    );
    if command.first() == Some(&"load-mtp") && !known {
        return Err("invalid_mtp_profile".into());
    }
    Ok(())
}

/// The route and body a command maps to.
async fn command_route(
    link: &DaemonLink,
    config: &Config,
    command: &[&str],
) -> Result<Route, Failure> {
    match command {
        ["models"] => Ok(("/v1/models", None)),
        ["status"] => Ok(("/runtime/status", None)),
        ["operation", model, id, epoch] => operation_route(model, id, epoch),
        ["load", model, "native"]
        | ["load", model, "kar-ple", _]
        | ["load-mtp", model, _]
        | ["unload", model] => runtime_command(link, config, command, model).await,
        _ => Err("invalid_cli_arguments".into()),
    }
}

fn operation_route(model: &str, id: &str, epoch: &str) -> Result<Route, Failure> {
    uuid::Uuid::parse_str(id).map_err(|_| "invalid_operation_id")?;
    uuid::Uuid::parse_str(epoch).map_err(|_| "invalid_epoch")?;
    Ok((
        "/runtime/operation",
        Some(json!({"model":model,"operation_id":id,"epoch":epoch})),
    ))
}

/// A load or unload: names an operation id first, so the operator can reconcile a lost response.
async fn runtime_command(
    link: &DaemonLink,
    config: &Config,
    command: &[&str],
    model: &str,
) -> Result<Route, Failure> {
    if !config.runtimes.iter().any(|m| m.id == model) {
        return Err("unknown_model".into());
    }
    let state = link.request("/runtime/status", None).await?;
    let epoch = runtime_field(&state, model, "epoch", "runtime_not_connected")?;
    let id = uuid::Uuid::new_v4().to_string();
    // Operator can reconcile this exact command even if the response is lost.
    println!("{}", json!({"operation_id":id,"epoch":epoch,"model":model}));
    let mut body = json!({"model":model,"operation_id":id,"epoch":epoch});
    if matches!(command[0], "load" | "load-mtp") {
        add_load_fields(&mut body, command);
        return Ok(("/runtime/load", Some(body)));
    }
    let handle = runtime_field(&state, model, "loaded_handle", "model_not_loaded")?;
    body["handle"] = json!(handle);
    Ok(("/runtime/unload", Some(body)))
}

/// A string field of the status entry of runtime `model`.
fn runtime_field<'a>(
    state: &'a Value,
    model: &str,
    field: &str,
    fault: &'static str,
) -> Result<&'a str, &'static str> {
    state["runtimes"]
        .as_array()
        .and_then(|states| states.iter().find(|s| s["id"] == model))
        .and_then(|s| s[field].as_str())
        .ok_or(fault)
}

fn add_load_fields(body: &mut Value, command: &[&str]) {
    if command[0] == "load-mtp" {
        body["mode"] = json!("mtp");
        body["profile_id"] = json!(command[2]);
    } else {
        body["mode"] = json!(command[2]);
        if command[2] == "kar-ple" {
            body["profile_id"] = json!(command[3]);
        }
    }
}

/// The HTTP client, base URL and credential of the local daemon.
struct DaemonLink {
    client: reqwest::Client,
    base: String,
    token: String,
}

impl DaemonLink {
    fn new(config: &Config) -> Result<Self, Failure> {
        let token = config.credential()?;
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(10))
            .build()?;
        let base = format!("http://{}", config.listen);
        Ok(Self {
            client,
            base,
            token,
        })
    }

    async fn request(&self, route: &str, body: Option<Value>) -> Result<Value, Failure> {
        let response = self.send(route, body).await?;
        let status = response.status();
        let bytes = read_limited(response).await?;
        let value: Value = serde_json::from_slice(&bytes).map_err(|_| "invalid_daemon_response")?;
        if !status.is_success() {
            report_failure(status, &value);
            return Err("daemon_command_failed".into());
        }
        Ok(value)
    }

    async fn send(&self, route: &str, body: Option<Value>) -> Result<reqwest::Response, Failure> {
        let url = format!("{}{route}", self.base);
        let request = match body {
            Some(body) => self
                .client
                .post(url)
                .header("content-type", "application/json")
                .body(serde_json::to_vec(&body)?),
            None => self.client.get(url),
        };
        Ok(request
            .bearer_auth(&self.token)
            .send()
            .await
            .map_err(|_| "daemon_request_outcome_unknown")?)
    }
}

/// The response body, at most 1 MiB.
async fn read_limited(response: reqwest::Response) -> Result<Vec<u8>, Failure> {
    use futures_util::StreamExt;
    let mut stream = response.bytes_stream();
    let mut bytes = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|_| "daemon_response_interrupted")?;
        if bytes.len() + chunk.len() > 1024 * 1024 {
            return Err("daemon_response_limit".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

/// Only fixed error fields from our authenticated daemon, no server diagnostics.
fn report_failure(status: reqwest::StatusCode, value: &Value) {
    println!(
        "{}",
        json!({
            "http_status": status.as_u16(),
            "operation_id": value.get("operation_id"),
            "epoch": value.get("epoch"),
            "state": value.get("state"),
        })
    );
}
