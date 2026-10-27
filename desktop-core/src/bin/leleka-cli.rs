//! Configuration and typed lifecycle control through the local daemon.
use serde_json::{Value, json};
use std::{path::Path, time::Duration};
use strata_desktop_core::runtime_gateway::Config;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.as_slice() == ["--help"] {
        println!(
            "leleka-cli --config PATH validate|models|status|load MODEL native|load MODEL kar-ple PROFILE|load-mtp MODEL PROFILE|unload MODEL|operation MODEL UUID EPOCH\nMTP profiles: qwen4exp-native-mtp-v1 or qwen4exp-kar-ple-mtp-v1 (experimental). Load and unload print an operation UUID before sending. They never retry uncertain commands; query that UUID with operation."
        );
        return Ok(());
    }
    if args.len() < 3 || args[0] != "--config" {
        return Err("invalid_cli_arguments".into());
    }
    let config = Config::read(Path::new(&args[1]))?;
    let command: Vec<&str> = args[2..].iter().map(String::as_str).collect();
    if command.as_slice() == ["validate"] {
        println!("configuration_valid");
        return Ok(());
    }
    if command.first() == Some(&"load-mtp")
        && !matches!(
            command.as_slice(),
            [
                "load-mtp",
                _,
                "qwen4exp-native-mtp-v1" | "qwen4exp-kar-ple-mtp-v1"
            ]
        )
    {
        return Err("invalid_mtp_profile".into());
    }
    let token = config.credential()?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()?;
    let base = format!("http://{}", config.listen);
    let (route, body) = match command.as_slice() {
        ["models"] => ("/v1/models", None),
        ["status"] => ("/runtime/status", None),
        ["operation", model, id, epoch] => {
            uuid::Uuid::parse_str(id).map_err(|_| "invalid_operation_id")?;
            uuid::Uuid::parse_str(epoch).map_err(|_| "invalid_epoch")?;
            (
                "/runtime/operation",
                Some(json!({"model":model,"operation_id":id,"epoch":epoch})),
            )
        }
        ["load", model, "native"]
        | ["load", model, "kar-ple", _]
        | ["load-mtp", model, _]
        | ["unload", model] => {
            if !config.runtimes.iter().any(|m| m.id == *model) {
                return Err("unknown_model".into());
            }
            let state = request(&client, &base, &token, "/runtime/status", None).await?;
            let epoch = state["runtimes"]
                .as_array()
                .and_then(|states| states.iter().find(|s| s["id"] == *model))
                .and_then(|s| s["epoch"].as_str())
                .ok_or("runtime_not_connected")?;
            let id = uuid::Uuid::new_v4().to_string();
            // Operator can reconcile this exact command even if the response is lost.
            println!("{}", json!({"operation_id":id,"epoch":epoch,"model":model}));
            let mut body = json!({"model":model,"operation_id":id,"epoch":epoch});
            let route = if matches!(command[0], "load" | "load-mtp") {
                if command[0] == "load-mtp" {
                    body["mode"] = json!("mtp");
                    body["profile_id"] = json!(command[2]);
                } else {
                    body["mode"] = json!(command[2]);
                    if command[2] == "kar-ple" {
                        body["profile_id"] = json!(command[3]);
                    }
                }
                "/runtime/load"
            } else {
                let handle = state["runtimes"]
                    .as_array()
                    .and_then(|states| states.iter().find(|s| s["id"] == *model))
                    .and_then(|s| s["loaded_handle"].as_str())
                    .ok_or("model_not_loaded")?;
                body["handle"] = json!(handle);
                "/runtime/unload"
            };
            (route, Some(body))
        }
        _ => return Err("invalid_cli_arguments".into()),
    };
    let result = request(&client, &base, &token, route, body).await?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
async fn request(
    client: &reqwest::Client,
    base: &str,
    token: &str,
    route: &str,
    body: Option<Value>,
) -> Result<Value, Box<dyn std::error::Error>> {
    let mut request = match body {
        Some(body) => client
            .post(format!("{base}{route}"))
            .header("content-type", "application/json")
            .body(serde_json::to_vec(&body)?),
        None => client.get(format!("{base}{route}")),
    };
    request = request.bearer_auth(token);
    let response = request
        .send()
        .await
        .map_err(|_| "daemon_request_outcome_unknown")?;
    let status = response.status();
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
    let value: Value = serde_json::from_slice(&bytes).map_err(|_| "invalid_daemon_response")?;
    if !status.is_success() {
        // Only fixed error fields from our authenticated daemon, no server diagnostics.
        println!(
            "{}",
            json!({"http_status":status.as_u16(),"operation_id":value.get("operation_id"),"epoch":value.get("epoch"),"state":value.get("state")})
        );
        return Err("daemon_command_failed".into());
    }
    Ok(value)
}
