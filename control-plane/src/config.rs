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
    /// Further workers with the same timeouts, served together with `worker` through [`crate::pool`] (experimental).
    pub extra_workers: Vec<WorkerConfig>,
    /// What the gpt-oss system message says about the date (see [`crate::responses::PromptDate`]).
    pub prompt_date: crate::responses::PromptDate,
    pub tokenizer_dir: Option<PathBuf>,
    /// A gpt-oss GGUF file: serve the gpt-oss family, taking the tokenizer from its vocabulary.
    pub gptoss_gguf: Option<PathBuf>,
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
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileExtraWorker {
    executable: String,
    #[serde(default)]
    args: Vec<String>,
}

impl Config {
    pub fn load() -> Result<Self, Box<dyn std::error::Error>> {
        Self::load_with_path(None)
    }

    /// An explicit CLI config path takes precedence over STRATA_CONFIG.
    pub fn load_with_path(path: Option<&Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let file = match path
            .map(|p| p.as_os_str().to_owned())
            .or_else(|| env::var_os("STRATA_CONFIG"))
        {
            Some(path) => {
                let path = PathBuf::from(path);
                serde_json::from_str::<FileConfig>(&fs::read_to_string(path)?)?
            }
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
        let worker = match executable {
            Some(executable) if !executable.is_empty() => Some(WorkerConfig {
                executable,
                cuda_memory: None,
                args,
                startup_timeout: Duration::from_secs(startup_timeout_s),
                generation_timeout: generation_timeout_s.map(Duration::from_secs),
                max_restarts,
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
        if worker.is_none() && tokenizer_dir.is_some() {
            return Err("tokenizer_dir requires an engine executable".into());
        }
        let gptoss_gguf = env::var_os("STRATA_GPTOSS_GGUF")
            .map(PathBuf::from)
            .or_else(|| {
                file.engine
                    .as_ref()
                    .and_then(|engine| engine.gptoss_gguf.clone())
            });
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
        Ok(Self {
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
                eprintln!(
                    "cuda_memory: selected {} for declared {} + {} MiB; allocation is not reserved",
                    selected.uuid, policy.required_mib, policy.reserve_mib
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
