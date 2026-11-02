use std::{
    env,
    ffi::OsString,
    fs,
    net::SocketAddr,
    path::{Path, PathBuf},
    time::Duration,
};

use serde::Deserialize;

use crate::worker::WorkerConfig;

pub struct Config {
    pub queue_timeout: Option<Duration>,
    pub response_history_dir: Option<PathBuf>,
    pub mtp_pack: Option<PathBuf>,
    pub assets: Vec<crate::asset_bundle::AssetBundle>,
    pub native_model: Option<crate::native_model::NativeModel>,
    pub gpu_requirement: Option<crate::doctor::GpuRequirement>,
    pub cuda_memory: Option<crate::cuda_memory::Policy>,
    host_checked: bool,
    pub engine_probe: bool,
    pub shutdown_grace: Duration,
    pub max_in_flight_requests: usize,
    pub api_key: Option<std::sync::Arc<crate::auth::ApiKey>>,
    pub bind: SocketAddr,
    pub model: Option<String>,
    pub worker: Option<WorkerConfig>,
    /// Serve in front of a running `leleka-inference` instead of a stdio engine (`runtime` block).
    pub runtime: Option<crate::runtime_config::RuntimeBackend>,
    /// Further workers with the same timeouts, served together with `worker` through [`crate::pool`] (experimental).
    pub extra_workers: Vec<WorkerConfig>,
    /// What the gpt-oss system message says about the date (see [`crate::responses::PromptDate`]).
    pub prompt_date: crate::responses::PromptDate,
    pub tokenizer_dir: Option<PathBuf>,
    /// A gpt-oss GGUF file: serve the gpt-oss family, taking the tokenizer from its vocabulary.
    pub gptoss_gguf: Option<PathBuf>,
    /// Other names the model answers to (`aliases`).
    pub aliases: Vec<String>,
    /// Browser pages of these origins may call `/v1/*` (`cors_origins`; `"*"` allowed).
    pub cors_origins: Vec<String>,
    /// Origins that count as this server's own page (`trusted_origins`; no wildcard).
    pub trusted_origins: Vec<String>,
    /// `api_monitor`: keep the last requests' prompts and answers in memory for `GET /api/requests` (off by default).
    pub api_monitor: bool,
    /// EXPERIMENTAL `tool_call_recovery` (off by default): read a declared tool's call written in a drifted form as the call.
    /// See `docs/api-contract.md`, "Tool-call recovery (experimental)".
    pub tool_call_recovery: bool,
    /// The `sampling` block: defaults for what a request leaves out.
    pub sampling: leleka_serving_policy::shared::ConfigSampling,
    /// `reasoning_budget_tokens`: the default thinking budget (0: none).
    pub reasoning_budget_tokens: Option<serde_json::Value>,
    /// Where the Chat settings shared with every client are kept between starts.
    pub shared_settings_file: Option<PathBuf>,
    /// Unload the engine after this long without requests (`engine.idle_unload_s`).
    pub idle_unload: Option<Duration>,
    /// MCP servers (`mcp_servers`, `mcpServers`, `mcp_config_file`); empty when there are none.
    pub mcp_servers: std::collections::BTreeMap<String, serde_json::Map<String, serde_json::Value>>,
    /// The `mcp` block: timeouts and caps.
    pub mcp_settings: crate::mcp::Settings,
    /// The image encoder's configuration (started by `serve` before the engine).
    pub vision: Option<crate::vision::VisionConfig>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    queue_timeout_s: Option<u64>,
    /// `utc` (default), `none` (experimental: no date line, give the date as a tool) or `YYYY-MM-DD`.
    prompt_date: Option<String>,
    mtp_pack: Option<PathBuf>,
    response_history_dir: Option<PathBuf>,
    #[serde(default)]
    assets: Vec<crate::asset_bundle::AssetBundle>,
    native_model: Option<crate::native_model::NativeModel>,
    gpu_requirement: Option<crate::doctor::GpuRequirement>,
    cuda_memory: Option<crate::cuda_memory::Policy>,
    #[serde(default)]
    engine_probe: bool,
    shutdown_grace_s: Option<u64>,
    max_in_flight_requests: Option<usize>,
    api_key_file: Option<PathBuf>,
    bind: Option<String>,
    model: Option<String>,
    engine: Option<FileEngine>,
    runtime: Option<crate::runtime_config::FileRuntime>,
    aliases: Option<serde_json::Value>,
    cors_origins: Option<serde_json::Value>,
    trusted_origins: Option<serde_json::Value>,
    api_monitor: Option<bool>,
    tool_call_recovery: Option<bool>,
    sampling: Option<serde_json::Value>,
    reasoning_budget_tokens: Option<serde_json::Value>,
    shared_settings_file: Option<PathBuf>,
    mcp_servers: Option<serde_json::Value>,
    #[serde(rename = "mcpServers")]
    mcp_servers_desktop: Option<serde_json::Value>,
    mcp_config_file: Option<PathBuf>,
    mcp: Option<serde_json::Value>,
    /// The image encoder (`strata-vision`): without it the server cannot read pictures.
    vision: Option<crate::vision::VisionConfig>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileEngine {
    executable: String,
    #[serde(default)]
    args: Vec<String>,
    startup_timeout_s: Option<u64>,
    generation_timeout_s: Option<u64>,
    max_restarts: Option<u32>,
    tokenizer_dir: Option<PathBuf>,
    gptoss_gguf: Option<PathBuf>,
    /// Further workers (executable and arguments) served together with this one, one request each at a time.
    #[serde(default)]
    extra_workers: Vec<FileExtraWorker>,
    /// Start unloaded; the first request loads the engine.
    #[serde(default)]
    lazy_load: bool,
    /// Unload after this many idle seconds so other programs can use the GPU.
    idle_unload_s: Option<f64>,
    /// Reload only when this much VRAM is free (MiB).
    min_free_vram_mib: Option<u64>,
    /// Command run before every reload and restart (a shell line or an argv list).
    before_load: Option<crate::worker::BeforeLoad>,
    /// No engine line for this long during a request ends it (the stall watchdog).
    stall_timeout_s: Option<u64>,
    /// A control vector on the residual stream (steering); requests switch it per request.
    control_vector: Option<ControlVector>,
}

/// `--control-vector-scaled`, `--cvec-mode`, `--cvec-dir`, `--control-vector-layer-range`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ControlVector {
    files: Vec<ControlVectorFile>,
    /// `add` (default) or `project`.
    mode: Option<String>,
    /// `per-layer` (default) or `single:L` (project mode).
    dir: Option<String>,
    /// First and last steered layer, inclusive.
    layer_range: Option<[i32; 2]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileExtraWorker {
    executable: String,
    #[serde(default)]
    args: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ControlVectorFile {
    path: PathBuf,
    scale: f32,
}

impl ControlVector {
    /// The engine arguments for this vector after checking the files (GGUF control vectors with
    /// F32 `direction.<layer>` tensors of one width), so a typo stops the start, not the load.
    fn engine_args(&self) -> Result<Vec<String>, String> {
        if self.files.is_empty() || self.files.len() > 16 {
            return Err("control_vector.files needs 1 to 16 files".into());
        }
        let mode = match self.mode.as_deref() {
            None => leleka_serving_policy::cvec::Mode::Add,
            Some(text) => leleka_serving_policy::cvec::parse_mode(text)?,
        };
        let single = match self.dir.as_deref() {
            None => -1,
            Some(text) => leleka_serving_policy::cvec::parse_dir(text)?,
        };
        if single >= 0 && mode != leleka_serving_policy::cvec::Mode::Project {
            return Err("control_vector.dir single:L needs mode project".into());
        }
        let mut width: Option<u64> = None;
        let mut list = Vec::new();
        for file in &self.files {
            if !file.path.is_absolute()
                || file.path.to_str().is_none_or(|p| p.contains([',', '\n']))
            {
                return Err("control_vector file paths must be absolute, without commas".into());
            }
            if !file.scale.is_finite() {
                return Err("control_vector scale must be finite".into());
            }
            let metadata = fs::metadata(&file.path)
                .map_err(|error| format!("control_vector {}: {error}", file.path.display()))?;
            if !metadata.is_file() || metadata.len() > 256 * 1024 * 1024 {
                return Err(format!(
                    "control_vector {} must be a regular file of at most 256 MiB",
                    file.path.display()
                ));
            }
            let parsed = leleka_serving_policy::cvec::parse_gguf(
                &fs::read(&file.path)
                    .map_err(|error| format!("control_vector {}: {error}", file.path.display()))?,
            )
            .map_err(|error| format!("control_vector {}: {error}", file.path.display()))?;
            if parsed.architecture.as_deref() != Some("controlvector") {
                return Err(format!(
                    "control_vector {}: not a control vector GGUF (general.architecture is not 'controlvector')",
                    file.path.display()
                ));
            }
            let mut found = false;
            for tensor in parsed
                .tensors
                .iter()
                .filter(|t| t.name.starts_with("direction."))
            {
                if tensor.kind != 0 {
                    return Err(format!(
                        "control_vector {}: {} must be f32",
                        file.path.display(),
                        tensor.name
                    ));
                }
                if *width.get_or_insert(tensor.elements) != tensor.elements {
                    return Err(format!(
                        "control_vector {}: direction tensors differ in width",
                        file.path.display()
                    ));
                }
                found = true;
            }
            if !found {
                return Err(format!(
                    "control_vector {}: no direction.<layer> tensors",
                    file.path.display()
                ));
            }
            list.push(format!("{}:{}", file.path.display(), file.scale));
        }
        let mut args = vec!["--control-vector-scaled".to_owned(), list.join(",")];
        args.extend([
            "--cvec-mode".to_owned(),
            if mode == leleka_serving_policy::cvec::Mode::Project {
                "project"
            } else {
                "add"
            }
            .to_owned(),
        ]);
        if let Some(dir) = &self.dir {
            args.extend(["--cvec-dir".to_owned(), dir.clone()]);
        }
        if let Some([first, last]) = self.layer_range {
            args.extend([
                "--control-vector-layer-range".to_owned(),
                first.to_string(),
                last.to_string(),
            ]);
        }
        Ok(args)
    }
}

impl Config {
    pub fn load() -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_with_path(None)
    }

    /// An explicit CLI config path takes precedence over STRATA_CONFIG.
    pub fn load_with_path(path: Option<&Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let config_path = path
            .map(|p| p.as_os_str().to_owned())
            .or_else(|| env::var_os("STRATA_CONFIG"))
            .map(PathBuf::from);
        let file = match &config_path {
            Some(path) => serde_json::from_str::<FileConfig>(&fs::read_to_string(path)?)?,
            None => FileConfig::default(),
        };

        crate::asset_bundle::validate(&file.assets)?;
        if let Some(native) = &file.native_model {
            native.validate(&file.assets)?;
        }
        let bind: SocketAddr = optional_env("STRATA_BIND")?
            .or(file.bind)
            .unwrap_or_else(|| "127.0.0.1:8081".to_owned())
            .parse()?;

        let max_in_flight_requests = optional_env("STRATA_MAX_IN_FLIGHT_REQUESTS")?
            .map(|value| value.parse::<usize>())
            .transpose()?
            .or(file.max_in_flight_requests)
            .unwrap_or(crate::lifecycle::DEFAULT_MAX_IN_FLIGHT_REQUESTS);
        crate::lifecycle::validate_capacity(max_in_flight_requests)?;

        let prompt_date = optional_env("STRATA_PROMPT_DATE")?
            .or(file.prompt_date)
            .map(|text| crate::responses::PromptDate::parse(&text))
            .transpose()?
            .unwrap_or(crate::responses::PromptDate::Utc);

        let queue_timeout_s = optional_env("STRATA_QUEUE_TIMEOUT_S")?
            .map(|value| value.parse::<u64>())
            .transpose()?
            .or(file.queue_timeout_s);
        if queue_timeout_s.is_some_and(|seconds| !(1..=86400).contains(&seconds)) {
            return Err("queue_timeout_s must be between 1 and 86400 when configured".into());
        }

        let shutdown_grace_s = optional_env("STRATA_SHUTDOWN_GRACE_S")?
            .map(|value| value.parse::<u64>())
            .transpose()?
            .or(file.shutdown_grace_s)
            .unwrap_or(0);
        if shutdown_grace_s > 20 {
            return Err("shutdown_grace_s must be between 0 and 20".into());
        }

        let executable = env::var_os("STRATA_ENGINE_EXE").or_else(|| {
            file.engine
                .as_ref()
                .map(|engine| OsString::from(&engine.executable))
        });
        let args_override = optional_env("STRATA_ENGINE_ARGS_JSON")?
            .map(|value| serde_json::from_str::<Vec<String>>(&value))
            .transpose()?;
        let timeout_override = optional_env("STRATA_STARTUP_TIMEOUT_S")?
            .map(|value| value.parse::<u64>())
            .transpose()?;
        let configured_args = file.engine.as_ref().map(|engine| engine.args.clone());
        let args = args_override.or(configured_args).unwrap_or_default();
        let startup_timeout_s = timeout_override
            .or_else(|| {
                file.engine
                    .as_ref()
                    .and_then(|engine| engine.startup_timeout_s)
            })
            .unwrap_or(600);

        if !(1..=3600).contains(&startup_timeout_s) {
            return Err("startup_timeout_s must be between 1 and 3600".into());
        }
        let max_restarts = optional_env("STRATA_MAX_WORKER_RESTARTS")?
            .map(|value| value.parse::<u32>())
            .transpose()?
            .or_else(|| file.engine.as_ref().and_then(|engine| engine.max_restarts))
            .unwrap_or(3);
        if max_restarts > 3 {
            return Err("max_restarts must be between 0 and 3".into());
        }
        let generation_timeout_s = optional_env("STRATA_GENERATION_TIMEOUT_S")?
            .map(|value| value.parse::<u64>())
            .transpose()?
            .or_else(|| {
                file.engine
                    .as_ref()
                    .and_then(|engine| engine.generation_timeout_s)
            });
        if generation_timeout_s.is_some_and(|seconds| !(1..=86400).contains(&seconds)) {
            return Err("generation_timeout_s must be between 1 and 86400".into());
        }
        let engine_file = file.engine.as_ref();
        let mut args = args;
        if let Some(vector) = engine_file.and_then(|engine| engine.control_vector.as_ref()) {
            if args
                .iter()
                .any(|arg| arg.starts_with("--control-vector") || arg.starts_with("--cvec-"))
            {
                return Err("control_vector owns the --control-vector*/--cvec-* arguments; remove them from engine args".into());
            }
            args.extend(vector.engine_args()?);
        }
        let stall_timeout_s = engine_file.and_then(|engine| engine.stall_timeout_s);
        if stall_timeout_s.is_some_and(|seconds| !(1..=86400).contains(&seconds)) {
            return Err("stall_timeout_s must be between 1 and 86400".into());
        }
        let idle_unload_s = engine_file.and_then(|engine| engine.idle_unload_s);
        if idle_unload_s.is_some_and(|seconds| !seconds.is_finite() || seconds < 0.0) {
            return Err("idle_unload_s must be a non-negative number".into());
        }
        let worker = match executable {
            Some(executable) if !executable.is_empty() => Some(WorkerConfig {
                executable,
                cuda_memory: None,
                args,
                startup_timeout: Duration::from_secs(startup_timeout_s),
                generation_timeout: generation_timeout_s.map(Duration::from_secs),
                max_restarts,
                lazy: engine_file.is_some_and(|engine| engine.lazy_load),
                stall_timeout: stall_timeout_s.map(Duration::from_secs),
                before_load: engine_file.and_then(|engine| engine.before_load.clone()),
                min_free_vram_mib: engine_file
                    .and_then(|engine| engine.min_free_vram_mib)
                    .unwrap_or(0),
                vision: None,
            }),
            Some(_) => return Err("engine executable cannot be empty".into()),
            None if !args.is_empty() => return Err("engine args require an executable".into()),
            None => None,
        };
        let extra = file
            .engine
            .as_ref()
            .map(|engine| engine.extra_workers.as_slice())
            .unwrap_or_default();
        if !extra.is_empty() {
            if file.runtime.is_some() {
                return Err("extra_workers and runtime are mutually exclusive: the pool feeds stdio engine children, a runtime block serves in front of one leleka-inference".into());
            }
            if engine_file.is_some_and(|engine| {
                engine.lazy_load || engine.idle_unload_s.is_some_and(|seconds| seconds > 0.0)
            }) {
                return Err("extra_workers cannot be combined with lazy_load or idle_unload_s: the pool dispatcher does not load or unload workers on demand".into());
            }
            if file.vision.is_some() {
                return Err("extra_workers cannot be combined with vision: images are read by the single supervised worker".into());
            }
        }
        if extra.len() > 7 {
            return Err("at most 7 extra_workers".into());
        }
        let mut extra_workers = Vec::with_capacity(extra.len());
        for entry in extra {
            let Some(main) = worker.as_ref() else {
                return Err("extra_workers require an engine executable".into());
            };
            if entry.executable.is_empty() {
                return Err("an extra worker executable cannot be empty".into());
            }
            extra_workers.push(WorkerConfig {
                executable: OsString::from(&entry.executable),
                cuda_memory: None,
                args: entry.args.clone(),
                startup_timeout: main.startup_timeout,
                generation_timeout: main.generation_timeout,
                max_restarts: main.max_restarts,
                lazy: false,
                stall_timeout: main.stall_timeout,
                before_load: None,
                min_free_vram_mib: 0,
                vision: None,
            });
        }
        let mut tokenizer_dir = env::var_os("STRATA_TOKENIZER_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                file.engine
                    .as_ref()
                    .and_then(|engine| engine.tokenizer_dir.clone())
            });
        if let Some(native) = &file.native_model {
            let worker = worker
                .as_ref()
                .ok_or("native_model requires an engine executable")?;
            if tokenizer_dir.is_some()
                || worker.args.iter().any(|arg| {
                    ["--pack", "--native", "--gguf"]
                        .iter()
                        .any(|key| arg == key || arg.starts_with(&format!("{key}=")))
                })
            {
                return Err("native_model owns pack/source/tokenizer settings; remove conflicting overrides".into());
            }
            tokenizer_dir = Some(native.output.join("tokenizer"));
        }
        if file.runtime.is_some() {
            if worker.is_some() {
                return Err("runtime and engine are mutually exclusive: the API serves in front of either a stdio engine child or a running leleka-inference".into());
            }
            if file.native_model.is_some()
                || file.mtp_pack.is_some()
                || file.vision.is_some()
                || file.gpu_requirement.is_some()
                || file.cuda_memory.is_some()
                || file.engine_probe
            {
                return Err("runtime cannot be combined with native_model, mtp_pack, vision, gpu_requirement, cuda_memory or engine_probe: the runtime process owns the model and the GPU".into());
            }
        }
        let runtime = file
            .runtime
            .map(crate::runtime_config::FileRuntime::resolve)
            .transpose()?;
        if let Some(runtime) = &runtime {
            tokenizer_dir.get_or_insert_with(|| runtime.tokenizer_dir.clone());
        }
        if worker.is_none() && runtime.is_none() && tokenizer_dir.is_some() {
            return Err("tokenizer_dir requires an engine executable".into());
        }
        let gptoss_gguf = env::var_os("STRATA_GPTOSS_GGUF")
            .map(PathBuf::from)
            .or_else(|| {
                file.engine
                    .as_ref()
                    .and_then(|engine| engine.gptoss_gguf.clone())
            });
        if gptoss_gguf.is_some() && file.vision.is_some() {
            return Err("vision is not available for the gpt-oss family (gptoss_gguf)".into());
        }
        if gptoss_gguf.is_some() && (worker.is_none() || tokenizer_dir.is_some()) {
            return Err(
                "gptoss_gguf requires an engine executable and excludes tokenizer_dir".into(),
            );
        }
        if worker.is_none() && file.gpu_requirement.is_some() {
            return Err("gpu_requirement requires an engine executable".into());
        }
        if let Some(policy) = file.cuda_memory {
            policy.validate()?;
            if file.gpu_requirement.is_none() {
                return Err("cuda_memory requires an explicit gpu_requirement".into());
            }
        }
        if worker.is_none() && file.engine_probe {
            return Err("engine_probe requires an engine executable".into());
        }
        if let Some(mtp) = &file.mtp_pack {
            let worker = worker
                .as_ref()
                .ok_or("mtp_pack requires an engine executable")?;
            if !file.assets.iter().any(|asset| &asset.directory == mtp) {
                return Err("mtp_pack must exactly match a pinned assets bundle directory".into());
            }
            if mtp.to_str().is_none()
                || worker
                    .args
                    .iter()
                    .any(|arg| arg == "--mtp" || arg.starts_with("--mtp="))
            {
                return Err(
                    "mtp_pack requires UTF-8 path and owns --mtp; remove conflicting engine args"
                        .into(),
                );
            }
        }
        let model = optional_env("STRATA_MODEL_ID")?.or(file.model);
        if model.as_ref().is_some_and(|id| {
            id.is_empty()
                || id.len() > 180
                || !id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        }) {
            return Err(
                "model ID requires 1..180 ASCII letters, digits, dots, hyphens or underscores"
                    .into(),
            );
        }
        let api_key = env::var_os("STRATA_API_KEY_FILE")
            .map(PathBuf::from)
            .or(file.api_key_file)
            .map(|path| crate::auth::ApiKey::from_file(&path).map(std::sync::Arc::new))
            .transpose()?;
        let response_history_dir = env::var_os("STRATA_RESPONSE_HISTORY_DIR")
            .map(PathBuf::from)
            .or(file.response_history_dir);
        if response_history_dir.as_ref().is_some_and(|p| {
            !p.is_absolute()
                || p.file_name().is_none()
                || p.components()
                    .any(|c| matches!(c, std::path::Component::ParentDir))
        }) {
            return Err(
                "response_history_dir must be an absolute non-root path without '..'".into(),
            );
        }
        let aliases = match &file.aliases {
            None => Vec::new(),
            Some(value) => leleka_serving_policy::shared::normalize_aliases(
                value,
                model.as_deref().unwrap_or(""),
            )
            .map_err(|message| format!("config {message}"))?,
        };
        if aliases.iter().any(|alias| {
            alias.len() > 180
                || !alias
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        }) {
            return Err(
                "aliases require 1..180 ASCII letters, digits, dots, hyphens or underscores".into(),
            );
        }
        let cors_origins = leleka_serving_policy::cors::origins_of(
            file.cors_origins
                .as_ref()
                .unwrap_or(&serde_json::Value::Null),
            "cors_origins",
            true,
        )?;
        let trusted_origins = leleka_serving_policy::cors::origins_of(
            file.trusted_origins
                .as_ref()
                .unwrap_or(&serde_json::Value::Null),
            "trusted_origins",
            false,
        )?;
        let sampling = leleka_serving_policy::shared::sampling_defaults_from_config(
            file.sampling.as_ref().unwrap_or(&serde_json::Value::Null),
        )?;
        for ignored in &sampling.ignored {
            crate::elog!("config sampling.{ignored}: unknown key, ignored");
        }
        if let Some(value) = &file.reasoning_budget_tokens {
            leleka_serving_policy::reasoning::parse_budget(None, Some(value))
                .map_err(|message| format!("config {message}"))?;
        }
        let shared_settings_file = file.shared_settings_file.clone().or_else(|| {
            config_path
                .as_deref()
                .map(crate::settings::default_shared_path)
        });
        let mut mcp_servers = std::collections::BTreeMap::new();
        let null = serde_json::Value::Null;
        mcp_servers.extend(crate::mcp::servers_from(
            file.mcp_servers.as_ref().unwrap_or(&null),
            "config mcp_servers",
        )?);
        mcp_servers.extend(crate::mcp::servers_from(
            file.mcp_servers_desktop.as_ref().unwrap_or(&null),
            "config mcpServers",
        )?);
        if let Some(path) = &file.mcp_config_file {
            // Claude Desktop's format; a name in both takes this file's entry.
            let location = format!("mcp_config_file {}", path.display());
            let text = std::fs::read_to_string(path)
                .map_err(|error| format!("[strata] {location}: {error}"))?;
            let data: serde_json::Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
                .map_err(|error| format!("[strata] {location}: {error}"))?;
            let block = data
                .get("mcpServers")
                .or_else(|| data.get("mcp_servers"))
                .ok_or_else(|| {
                    format!("[strata] {location}: expected {{\"mcpServers\": {{...}}}}")
                })?;
            mcp_servers.extend(crate::mcp::servers_from(block, &location)?);
        }
        let mcp_settings = crate::mcp::settings_from(file.mcp.as_ref().unwrap_or(&null))?;
        if let Some(vision) = &file.vision {
            vision.validate()?;
            if worker.is_none() {
                return Err("vision requires an engine executable".into());
            }
            if worker.as_ref().is_some_and(|worker| worker.lazy) {
                return Err("lazy loading is text-only; disable vision in the config".into());
            }
        }
        Ok(Self {
            vision: file.vision,
            mcp_servers,
            mcp_settings,
            aliases,
            cors_origins,
            trusted_origins,
            api_monitor: file.api_monitor == Some(true),
            tool_call_recovery: match optional_env("STRATA_TOOL_CALL_RECOVERY")?.as_deref() {
                Some("1" | "true") => true,
                Some("0" | "false") => false,
                Some(other) => {
                    return Err(format!(
                        "STRATA_TOOL_CALL_RECOVERY must be 1, true, 0 or false, not {other:?}"
                    )
                    .into());
                }
                None => file.tool_call_recovery == Some(true),
            },
            sampling,
            reasoning_budget_tokens: file.reasoning_budget_tokens,
            shared_settings_file,
            idle_unload: idle_unload_s
                .filter(|seconds| *seconds > 0.0)
                .map(Duration::from_secs_f64),
            mtp_pack: file.mtp_pack,
            response_history_dir,
            assets: file.assets,
            native_model: file.native_model,
            gpu_requirement: file.gpu_requirement,
            cuda_memory: file.cuda_memory,
            host_checked: false,
            engine_probe: file.engine_probe,
            shutdown_grace: Duration::from_secs(shutdown_grace_s),
            queue_timeout: queue_timeout_s.map(Duration::from_secs),
            max_in_flight_requests,
            api_key,
            bind,
            model,
            worker,
            runtime,
            extra_workers,
            prompt_date,
            tokenizer_dir,
            gptoss_gguf,
        })
    }

    /// Complete acquisition/preparation before the listener or worker starts.
    pub async fn provision(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        self.check_host().await?;
        self.prepare_assets().await
    }

    /// Prepare a switch target while the previous runtime still owns GPU memory.
    /// Serving must subsequently perform full host admission; never mark it checked here.
    pub async fn prepare_for_switch(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(requirement) = self.gpu_requirement {
            crate::doctor::check(requirement).await?;
        }
        self.prepare_assets().await
    }

    async fn prepare_assets(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if self.engine_probe {
            let worker = self
                .worker
                .as_ref()
                .ok_or("engine_probe requires an engine executable")?;
            crate::engine_probe::check(&worker.executable).await?;
        }
        // Parse all manifests before any acquisition, including the source model.
        if let Some(native) = &self.native_model {
            crate::model::Manifest::load(&native.manifest).await?;
        }
        crate::asset_bundle::provision(&self.assets).await?;
        if let Some(mtp) = self.mtp_pack.clone() {
            let checked = mtp.clone();
            tokio::task::spawn_blocking(move || crate::mtp_pack::check(&checked)).await??;
            self.worker
                .as_mut()
                .ok_or("mtp_pack requires worker")?
                .args
                .extend([
                    "--mtp".to_owned(),
                    mtp.to_str().ok_or("MTP path must be UTF-8")?.to_owned(),
                ]);
        }
        if let Some(native) = &self.native_model {
            let primary = native.ensure().await?;
            let output = native.output.to_str().ok_or("pack path must be UTF-8")?;
            let source = primary.to_str().ok_or("source path must be UTF-8")?;
            self.worker
                .as_mut()
                .ok_or("native_model requires worker")?
                .args
                .extend([
                    "--pack".to_owned(),
                    output.to_owned(),
                    "--native".to_owned(),
                    source.to_owned(),
                ]);
        }
        Ok(())
    }

    /// Point-in-time driver policy check; never creates a CUDA context.
    pub async fn check_host(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(requirement) = self.gpu_requirement
            && !self.host_checked
        {
            crate::doctor::check(requirement).await?;
            if let Some(policy) = self.cuda_memory {
                let selected = policy.select().await?;
                crate::elog!(
                    "cuda_memory: selected {} for declared {} + {} MiB; allocation is not reserved",
                    selected.uuid,
                    policy.required_mib,
                    policy.reserve_mib
                );
                self.worker
                    .as_mut()
                    .ok_or("cuda_memory requires worker")?
                    .cuda_memory = Some(selected);
            }
            self.host_checked = true;
        }
        Ok(())
    }
}

fn optional_env(name: &str) -> Result<Option<String>, env::VarError> {
    match env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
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
        let key = b"general.architecture";
        bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
        bytes.extend_from_slice(key);
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&(architecture.len() as u64).to_le_bytes());
        bytes.extend_from_slice(architecture.as_bytes());
        let tensor = b"direction.1";
        bytes.extend_from_slice(&(tensor.len() as u64).to_le_bytes());
        bytes.extend_from_slice(tensor);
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

    #[test]
    fn serving_settings_are_read_and_checked_at_start() {
        let dir = temp("serving");
        let config = load(
            &dir,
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
            }),
        )
        .unwrap();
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
        let worker = config.worker.unwrap();
        assert!(worker.lazy);
        assert_eq!(worker.min_free_vram_mib, 20000);
        assert_eq!(worker.stall_timeout, Some(Duration::from_secs(120)));
        assert_eq!(
            worker.before_load,
            Some(crate::worker::BeforeLoad::Shell("echo hook".into()))
        );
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

    #[test]
    fn a_runtime_block_excludes_every_way_of_starting_an_engine_itself() {
        let dir = temp("runtime-exclusive");
        let runtime = json!({
            "address": "127.0.0.1:18766", "token_env": "LELEKA_RUNTIME_TOKEN_UNSET_IN_TESTS",
            "tokenizer_dir": "/models/tokenizer",
            "model": {"family": "f", "architecture": "a", "weight_format": "w",
                      "artifact_digest": format!("sha256:{}", "a".repeat(64))},
            "mode": {"type": "native"}, "max_context": 4096
        });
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
            let error = load(&dir, value).err().unwrap_or_default();
            assert!(!error.is_empty(), "{name} must be refused");
        }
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
            serde_json::from_str(include_str!("../config.runtime.example.json")).unwrap();
        let mut value = example.clone();
        value.as_object_mut().unwrap().remove("api_key_file");
        let error = load(&dir, value).err().unwrap();
        assert!(error.contains("LELEKA_RUNTIME_TOKEN is not set"), "{error}");
        let _ = fs::remove_dir_all(dir);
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
        let args = config.worker.unwrap().args;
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
        for (name, value) in [
            (
                "wrong arch",
                control_vector_file(&dir, "arch.gguf", "llama", 0, 8),
            ),
            (
                "f16",
                control_vector_file(&dir, "f16.gguf", "controlvector", 1, 8),
            ),
        ] {
            let result = load(
                &dir,
                json!({"engine": {"executable": "/bin/e", "control_vector": {"files": [{"path": value, "scale": 1.0}]}}}),
            );
            assert!(result.is_err(), "{name}");
        }
        for bad in [
            json!({"files": []}),
            json!({"files": [{"path": "relative.gguf", "scale": 1.0}]}),
            json!({"files": [{"path": dir.join("missing.gguf"), "scale": 1.0}]}),
            json!({"files": [{"path": good, "scale": 1.0}], "dir": "single:2"}),
            json!({"files": [{"path": good, "scale": 1.0}], "mode": "mix"}),
            json!({"files": [{"path": good, "scale": 1.0}], "dir": "everywhere"}),
        ] {
            assert!(
                load(
                    &dir,
                    json!({"engine": {"executable": "/bin/e", "control_vector": bad}})
                )
                .is_err(),
                "{bad}"
            );
        }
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

    #[test]
    fn vision_section_needs_an_engine_and_is_text_only_when_lazy() {
        let dir = temp("vision");
        let vision = json!({"exe": "/v/strata-vision", "mmproj": "/v/mmproj.gguf", "model": "/v/model.gguf",
                            "gpu": true, "threads": 4, "max_tokens": 1024, "cuda_device": 1});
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
        assert!(
            load(&dir, json!({"vision": vision}))
                .err()
                .unwrap()
                .contains("requires an engine")
        );
        assert!(
            load(
                &dir,
                json!({"engine": {"executable": "/bin/true", "lazy_load": true}, "vision": vision})
            )
            .err()
            .unwrap()
            .contains("text-only")
        );
        assert!(
            load(
                &dir,
                json!({"engine": {"executable": "/bin/true"}, "vision": {"exe": "x"}})
            )
            .is_err()
        );
        let _ = fs::remove_dir_all(dir);
    }
}
