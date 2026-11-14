//! Unit tests of configuration loading: serving settings are read and checked at start, tool-call recovery and the
//! request monitor switch on only as documented, the `runtime` block refuses every way of starting an engine itself,
//! a control vector becomes engine arguments after a preflight, and the `vision` section needs an engine.

use super::*;
use serde_json::json;

fn temp(name: &str) -> PathBuf {
    let dir = env::temp_dir().join(format!("strata-config-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn load(dir: &Path, value: serde_json::Value) -> Result<Config, String> {
    let path = dir.join("config.json");
    fs::write(&path, value.to_string()).unwrap();
    Config::load_with_path(Some(&path)).map_err(|e| e.to_string())
}

/// A GGUF string: its length as a little-endian u64, then its bytes.
fn push_string(bytes: &mut Vec<u8>, text: &[u8]) {
    bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
    bytes.extend_from_slice(text);
}

fn control_vector_file(
    dir: &Path,
    name: &str,
    architecture: &str,
    kind: u32,
    elements: u64,
) -> PathBuf {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    push_string(&mut bytes, b"general.architecture");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_string(&mut bytes, architecture.as_bytes());
    push_string(&mut bytes, b"direction.1");
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&elements.to_le_bytes());
    bytes.extend_from_slice(&kind.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    while !bytes.len().is_multiple_of(32) {
        bytes.push(0);
    }
    bytes.extend(std::iter::repeat_n(0u8, elements as usize * 4));
    let path = dir.join(name);
    fs::write(&path, bytes).unwrap();
    path
}

fn serving_settings_json() -> serde_json::Value {
    json!({
        "model": "strata-test",
        "aliases": ["gpt-local", " strata-test ", "gpt-local"],
        "cors_origins": ["https://chat.example.com/", "*"],
        "trusted_origins": "https://strata.example.com",
        "sampling": {"temperature": 0.6, "top_k": 30, "nonsense": 1},
        "reasoning_budget_tokens": 128,
        "engine": {"executable": "/bin/engine", "lazy_load": true, "idle_unload_s": 90,
                   "min_free_vram_mib": 20000, "before_load": "echo hook",
                   "stall_timeout_s": 120}
    })
}

fn assert_serving_worker(worker: WorkerConfig) {
    assert!(worker.lazy);
    assert_eq!(worker.min_free_vram_mib, 20000);
    assert_eq!(worker.stall_timeout, Some(Duration::from_secs(120)));
    assert_eq!(
        worker.before_load,
        Some(crate::worker::BeforeLoad::Shell("echo hook".into()))
    );
}

#[test]
fn serving_settings_are_read_and_checked_at_start() {
    let dir = temp("serving");
    let config = load(&dir, serving_settings_json()).unwrap();
    assert_eq!(config.aliases, vec!["gpt-local"]);
    assert_eq!(config.cors_origins, vec!["https://chat.example.com", "*"]);
    assert_eq!(config.trusted_origins, vec!["https://strata.example.com"]);
    assert!(!config.api_monitor, "the request monitor is opt-in");
    assert_eq!(config.sampling.sampling.top_k, Some(30));
    assert_eq!(config.sampling.ignored, vec!["nonsense"]);
    assert_eq!(config.idle_unload, Some(Duration::from_secs(90)));
    assert_eq!(
        config.shared_settings_file,
        Some(dir.join("config.shared-settings.json"))
    );
    assert_serving_worker(config.worker.unwrap());
    let _ = fs::remove_dir_all(dir);
}
#[test]
fn tool_call_recovery_is_off_unless_the_config_or_the_environment_turns_it_on() {
    let dir = temp("tool-call-recovery");
    assert!(
        !load(&dir, json!({"model": "m"}))
            .unwrap()
            .tool_call_recovery,
        "experimental: opt-in"
    );
    assert!(
        load(&dir, json!({"model": "m", "tool_call_recovery": true}))
            .unwrap()
            .tool_call_recovery
    );
    assert!(
        !load(&dir, json!({"model": "m", "tool_call_recovery": false}))
            .unwrap()
            .tool_call_recovery
    );
    assert!(load(&dir, json!({"model": "m", "tool_call_recovery": "yes"})).is_err());
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn the_request_monitor_is_enabled_only_by_a_true_boolean() {
    let dir = temp("api-monitor");
    assert!(
        load(&dir, json!({"model": "m", "api_monitor": true}))
            .unwrap()
            .api_monitor
    );
    assert!(
        !load(&dir, json!({"model": "m", "api_monitor": false}))
            .unwrap()
            .api_monitor
    );
    assert!(load(&dir, json!({"model": "m", "api_monitor": "yes"})).is_err());
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn bad_serving_settings_stop_the_start() {
    let dir = temp("serving-bad");
    for (name, value) in [
        ("sampling", json!({"sampling": {"top_k": 100}})),
        ("cors", json!({"cors_origins": ["https://a.example/path"]})),
        ("trusted", json!({"trusted_origins": ["*"]})),
        ("aliases", json!({"aliases": [1]})),
        ("alias charset", json!({"aliases": ["has space"]})),
        ("budget", json!({"reasoning_budget_tokens": "many"})),
        (
            "stall",
            json!({"engine": {"executable": "/bin/e", "stall_timeout_s": 0}}),
        ),
        (
            "idle",
            json!({"engine": {"executable": "/bin/e", "idle_unload_s": -1}}),
        ),
    ] {
        assert!(load(&dir, value).is_err(), "{name}");
    }
    let _ = fs::remove_dir_all(dir);
}

fn runtime_block() -> serde_json::Value {
    json!({
        "address": "127.0.0.1:18766", "token_env": "LELEKA_RUNTIME_TOKEN_UNSET_IN_TESTS",
        "tokenizer_dir": "/models/tokenizer",
        "model": {"family": "f", "architecture": "a", "weight_format": "w",
                  "artifact_digest": format!("sha256:{}", "a".repeat(64))},
        "mode": {"type": "native"}, "max_context": 4096
    })
}

fn assert_runtime_refuses_engine_starters(dir: &Path, runtime: &serde_json::Value) {
    for (name, extra) in [
        ("engine", json!({"engine": {"executable": "/bin/e"}})),
        ("native_model", json!({"native_model": {}})),
        ("mtp_pack", json!({"mtp_pack": "/m"})),
        ("engine_probe", json!({"engine_probe": true})),
    ] {
        let mut value = json!({"runtime": runtime});
        for (key, item) in extra.as_object().unwrap() {
            value[key] = item.clone();
        }
        let error = load(dir, value).err().unwrap_or_default();
        assert!(!error.is_empty(), "{name} must be refused");
    }
}

#[test]
fn a_runtime_block_excludes_every_way_of_starting_an_engine_itself() {
    let dir = temp("runtime-exclusive");
    let runtime = runtime_block();
    assert_runtime_refuses_engine_starters(&dir, &runtime);
    // Alone it is accepted up to the credential, which comes from the environment.
    let error = load(&dir, json!({"runtime": runtime})).err().unwrap();
    assert!(
        error.contains("LELEKA_RUNTIME_TOKEN_UNSET_IN_TESTS"),
        "{error}"
    );
    let engine_error = load(
        &dir,
        json!({"runtime": runtime, "engine": {"executable": "/bin/e"}}),
    )
    .err()
    .unwrap();
    assert!(
        engine_error.contains("mutually exclusive"),
        "{engine_error}"
    );
    let _ = fs::remove_dir_all(dir);
}
/// The documented example stays a valid block: it parses completely and stops only at the
/// credential, which comes from the environment.
#[test]
fn the_runtime_example_config_is_valid_up_to_the_credential() {
    let dir = temp("runtime-example");
    let example: serde_json::Value =
        serde_json::from_str(include_str!("../../config.runtime.example.json")).unwrap();
    let mut value = example.clone();
    value.as_object_mut().unwrap().remove("api_key_file");
    let error = load(&dir, value).err().unwrap();
    assert!(error.contains("LELEKA_RUNTIME_TOKEN is not set"), "{error}");
    let _ = fs::remove_dir_all(dir);
}

fn assert_control_vector_arguments(args: &[String], good: &Path) {
    assert_eq!(args[..2], ["--max-context", "4096"]);
    assert_eq!(args[2], "--control-vector-scaled");
    assert_eq!(args[3], format!("{}:0.5", good.display()));
    assert_eq!(
        args[4..],
        [
            "--cvec-mode",
            "project",
            "--cvec-dir",
            "single:3",
            "--control-vector-layer-range",
            "2",
            "40"
        ]
    );
}

fn assert_unusable_vector_files_refused(dir: &Path) {
    for (name, value) in [
        (
            "wrong arch",
            control_vector_file(dir, "arch.gguf", "llama", 0, 8),
        ),
        (
            "f16",
            control_vector_file(dir, "f16.gguf", "controlvector", 1, 8),
        ),
    ] {
        let vector = json!({"files": [{"path": value, "scale": 1.0}]});
        let result = load(
            dir,
            json!({"engine": {"executable": "/bin/e", "control_vector": vector}}),
        );
        assert!(result.is_err(), "{name}");
    }
}
fn assert_bad_control_vectors_refused(dir: &Path, good: &Path) {
    for bad in [
        json!({"files": []}),
        json!({"files": [{"path": "relative.gguf", "scale": 1.0}]}),
        json!({"files": [{"path": dir.join("missing.gguf"), "scale": 1.0}]}),
        json!({"files": [{"path": good, "scale": 1.0}], "dir": "single:2"}),
        json!({"files": [{"path": good, "scale": 1.0}], "mode": "mix"}),
        json!({"files": [{"path": good, "scale": 1.0}], "dir": "everywhere"}),
    ] {
        let value = json!({"engine": {"executable": "/bin/e", "control_vector": bad}});
        assert!(load(dir, value).is_err(), "{bad}");
    }
}

#[test]
fn a_control_vector_becomes_engine_arguments_after_a_preflight() {
    let dir = temp("cvec");
    let good = control_vector_file(&dir, "good.gguf", "controlvector", 0, 8);
    let config = load(
        &dir,
        json!({"engine": {"executable": "/bin/engine", "args": ["--max-context", "4096"],
            "control_vector": {"files": [{"path": good, "scale": 0.5}], "mode": "project",
                               "dir": "single:3", "layer_range": [2, 40]}}}),
    )
    .unwrap();
    assert_control_vector_arguments(&config.worker.unwrap().args, &good);
    assert_unusable_vector_files_refused(&dir);
    assert_bad_control_vectors_refused(&dir, &good);
    assert!(
        load(
            &dir,
            json!({"engine": {"executable": "/bin/e", "args": ["--cvec-mode", "add"],
                "control_vector": {"files": [{"path": good, "scale": 1.0}]}}})
        )
        .is_err(),
        "owned arguments"
    );
    let _ = fs::remove_dir_all(dir);
}
fn vision_json() -> serde_json::Value {
    json!({"exe": "/v/strata-vision", "mmproj": "/v/mmproj.gguf", "model": "/v/model.gguf",
           "gpu": true, "threads": 4, "max_tokens": 1024, "cuda_device": 1})
}

fn assert_vision_refused(dir: &Path, vision: &serde_json::Value) {
    assert!(
        load(dir, json!({"vision": vision}))
            .err()
            .unwrap()
            .contains("requires an engine")
    );
    assert!(
        load(
            dir,
            json!({"engine": {"executable": "/bin/true", "lazy_load": true}, "vision": vision})
        )
        .err()
        .unwrap()
        .contains("text-only")
    );
    assert!(
        load(
            dir,
            json!({"engine": {"executable": "/bin/true"}, "vision": {"exe": "x"}})
        )
        .is_err()
    );
}

#[test]
fn vision_section_needs_an_engine_and_is_text_only_when_lazy() {
    let dir = temp("vision");
    let vision = vision_json();
    let config = load(
        &dir,
        json!({"engine": {"executable": "/bin/true"}, "vision": vision}),
    )
    .unwrap();
    let loaded = config.vision.unwrap();
    assert!(loaded.gpu);
    assert_eq!(loaded.cuda_device, Some(1));
    assert_eq!(loaded.max_tokens, Some(1024));
    assert!(
        config.worker.unwrap().vision.is_none(),
        "serve hands the started encoder to the worker"
    );
    assert_vision_refused(&dir, &vision);
    let _ = fs::remove_dir_all(dir);
}
