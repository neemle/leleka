//! The sections of `Config::load_with_path` that stand alone: limits, the engine worker pool, the MCP servers.
//! Each reads the parsed file and the environment, checks its own ranges, and fails with the same messages and in the
//! same order as when it was one function.

#[allow(unused_imports)]
use super::*;

pub(super) struct Limits {
    pub(super) bind: SocketAddr,
    pub(super) max_in_flight_requests: usize,
    pub(super) prompt_date: crate::responses::PromptDate,
    pub(super) queue_timeout_s: Option<u64>,
    pub(super) shutdown_grace_s: u64,
}

pub(super) struct EngineSection {
    pub(super) worker: Option<WorkerConfig>,
    pub(super) extra_workers: Vec<WorkerConfig>,
    pub(super) idle_unload_s: Option<f64>,
}

pub(super) type Mcp = (
    std::collections::BTreeMap<String, serde_json::Map<String, serde_json::Value>>,
    crate::mcp::Settings,
);

impl Config {
    pub(super) fn read_limits(file: &FileConfig) -> Result<Limits, crate::BoxError> {
        let bind: SocketAddr = optional_env("STRATA_BIND")?
            .or(file.bind.clone())
            .unwrap_or_else(|| "127.0.0.1:8081".to_owned())
            .parse()?;

        let max_in_flight_requests = optional_env("STRATA_MAX_IN_FLIGHT_REQUESTS")?
            .map(|value| value.parse::<usize>())
            .transpose()?
            .or(file.max_in_flight_requests)
            .unwrap_or(crate::lifecycle::DEFAULT_MAX_IN_FLIGHT_REQUESTS);
        crate::lifecycle::validate_capacity(max_in_flight_requests)?;

        let prompt_date = optional_env("STRATA_PROMPT_DATE")?
            .or(file.prompt_date.clone())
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

        Ok(Limits {
            bind,
            max_in_flight_requests,
            prompt_date,
            queue_timeout_s,
            shutdown_grace_s,
        })
    }

    pub(super) fn read_engine(file: &FileConfig) -> Result<EngineSection, crate::BoxError> {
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

        Ok(EngineSection {
            worker,
            extra_workers,
            idle_unload_s,
        })
    }

    /// The four MCP entries of the file: `mcp_servers`, `mcpServers`, `mcp_config_file` and the `mcp` settings block.
    pub(super) fn read_mcp(
        servers: Option<&serde_json::Value>,
        desktop: Option<&serde_json::Value>,
        config_file: Option<&Path>,
        settings: Option<&serde_json::Value>,
    ) -> Result<Mcp, crate::BoxError> {
        let mut mcp_servers = std::collections::BTreeMap::new();
        let null = serde_json::Value::Null;
        mcp_servers.extend(crate::mcp::servers_from(
            servers.unwrap_or(&null),
            "config mcp_servers",
        )?);
        mcp_servers.extend(crate::mcp::servers_from(
            desktop.unwrap_or(&null),
            "config mcpServers",
        )?);
        if let Some(path) = config_file {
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
        let mcp_settings = crate::mcp::settings_from(settings.unwrap_or(&null))?;

        Ok((mcp_servers, mcp_settings))
    }
}
