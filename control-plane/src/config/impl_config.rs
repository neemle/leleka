//! Moved out of the parent module by STRA-338: impl Config.

#[allow(unused_imports)]
use super::*;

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

    pub(super) async fn prepare_assets(&mut self) -> Result<(), Box<dyn std::error::Error>> {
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
