//! The `leleka-cli` double: typed load, verify and shard fetch answers.

#[allow(unused_imports)]
use super::*;

pub(super) fn cli(fake: &Path, args: &[String]) {
    let config: serde_json::Value = flag(args, "--config")
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let engine_address = config["runtimes"][0]["address"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    let id = config["runtimes"][0]["id"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    let rest: Vec<&str> = args.iter().skip(2).map(String::as_str).collect();
    match rest.as_slice() {
        ["status"] => {
            let connected = alive(&engine_address);
            let ready = connected && fake.join("loaded").exists();
            println!(
                "{}",
                serde_json::json!({"schema_version":1,"runtimes":[{"id":id,"connected":connected,"epoch":"e","loaded_handle":null,"model_ready":ready,"configuration_action_required":false}]})
            );
        }
        ["load-mtp", model, profile] => {
            if *model != id || *profile != "qwen4exp-kar-ple-mtp-v1" || !alive(&engine_address) {
                eprintln!("Error: \"runtime_not_connected\"");
                std::process::exit(1);
            }
            // Like the real CLI: the operation id and epoch are printed before the command is sent.
            println!("{{\"operation_id\":\"op-1\",\"epoch\":\"e\",\"model\":\"{id}\"}}");
            // Loading takes a moment in the real engine.
            std::thread::sleep(Duration::from_millis(700));
            if !fake.join("fail-load").exists() {
                let _ = fs::write(fake.join("loaded"), "1");
            }
            println!("{{\"state\":1}}");
        }
        ["operation", model, "op-1", "e"] if *model == id => {
            let state = if fake.join("fail-load").exists() {
                3
            } else if fake.join("loaded").exists() {
                2
            } else {
                1
            };
            println!(
                "{{
  \"state\": {state}
}}"
            );
        }
        _ => {
            eprintln!("fake cli: unsupported {rest:?}");
            std::process::exit(2);
        }
    }
}

pub(super) fn fetch_shards(dir: &str) {
    fs::create_dir_all(dir).expect("model dir");
    for (name, size) in [
        (
            "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
            54_817_524_224u64,
        ),
        (
            "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf",
            28_800_138_432u64,
        ),
    ] {
        let path = Path::new(dir).join(name);
        if !path.exists() {
            fs::File::create(&path)
                .and_then(|f| f.set_len(size))
                .expect("sparse shard");
        }
    }
}
