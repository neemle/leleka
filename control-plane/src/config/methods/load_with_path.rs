//! `Config::load_with_path`: the file, the environment, and the cross-checks between the sections.

use super::load_sections::{EngineSection, Limits};
#[allow(unused_imports)]
use super::*;

impl Config {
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
        let Limits {
            bind,
            max_in_flight_requests,
            prompt_date,
            queue_timeout_s,
            shutdown_grace_s,
        } = Self::read_limits(&file)?;
        let EngineSection {
            worker,
            extra_workers,
            idle_unload_s,
        } = Self::read_engine(&file)?;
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
        let (mcp_servers, mcp_settings) = Self::read_mcp(
            file.mcp_servers.as_ref(),
            file.mcp_servers_desktop.as_ref(),
            file.mcp_config_file.as_deref(),
            file.mcp.as_ref(),
        )?;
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
}
