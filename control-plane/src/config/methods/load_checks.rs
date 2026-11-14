//! The stages of `Config::load_with_path` that check one part of the file against the engine section, in the order
//! the single function used to run them. Each fails with the same message as before.

use super::config_assembly::{EngineSide, Identity, Surface};
use super::{Config, FileConfig, Path, PathBuf, WorkerConfig, fs};

/// The file named by the CLI path or the environment, parsed, with its asset bundles and native model validated.
pub(super) fn read_checked_file(
    path: Option<&Path>,
) -> Result<(Option<PathBuf>, FileConfig), crate::BoxError> {
    let (config_path, file) = read_file(path)?;
    crate::asset_bundle::validate(&file.assets)?;
    if let Some(native) = &file.native_model {
        native.validate(&file.assets)?;
    }
    Ok((config_path, file))
}

/// The file named by the CLI path or `STRATA_CONFIG`, parsed; an absent path is an empty file.
fn read_file(path: Option<&Path>) -> Result<(Option<PathBuf>, FileConfig), crate::BoxError> {
    let config_path = path
        .map(|p| p.as_os_str().to_owned())
        .or_else(|| crate::env_settings::os_string("STRATA_CONFIG"))
        .map(PathBuf::from);
    let file = match &config_path {
        Some(path) => serde_json::from_str::<FileConfig>(&fs::read_to_string(path)?)?,
        None => FileConfig::default(),
    };
    Ok((config_path, file))
}
fn owns_native_flag(arg: &str) -> bool {
    ["--pack", "--native", "--gguf"]
        .iter()
        .any(|key| arg == *key || arg.starts_with(&format!("{key}=")))
}

/// `STRATA_TOKENIZER_DIR` or the engine's `tokenizer_dir`, replaced by the native model's when there is one.
fn tokenizer_setting(
    file: &FileConfig,
    worker: Option<&WorkerConfig>,
) -> Result<Option<PathBuf>, crate::BoxError> {
    let mut tokenizer_dir = crate::env_settings::os_string("STRATA_TOKENIZER_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            file.engine
                .as_ref()
                .and_then(|engine| engine.tokenizer_dir.clone())
        });
    if let Some(native) = &file.native_model {
        let worker = worker.ok_or("native_model requires an engine executable")?;
        if tokenizer_dir.is_some() || worker.args.iter().any(|arg| owns_native_flag(arg)) {
            return Err(
                "native_model owns pack/source/tokenizer settings; remove conflicting overrides"
                    .into(),
            );
        }
        tokenizer_dir = Some(native.output.join("tokenizer"));
    }
    Ok(tokenizer_dir)
}

/// A `runtime` block replaces the engine child: it excludes an engine and the settings the runtime process owns.
fn check_runtime_exclusive(
    file: &FileConfig,
    worker: Option<&WorkerConfig>,
) -> Result<(), crate::BoxError> {
    if file.runtime.is_none() {
        return Ok(());
    }
    if worker.is_some() {
        return Err(concat!(
            "runtime and engine are mutually exclusive: the API serves in front of either a stdio engine child ",
            "or a running leleka-inference"
        )
        .into());
    }
    if file.native_model.is_some()
        || file.mtp_pack.is_some()
        || file.vision.is_some()
        || file.gpu_requirement.is_some()
        || file.cuda_memory.is_some()
        || file.engine_probe
    {
        return Err(concat!(
            "runtime cannot be combined with native_model, mtp_pack, vision, gpu_requirement, cuda_memory or ",
            "engine_probe: the runtime process owns the model and the GPU"
        )
        .into());
    }
    Ok(())
}

/// The gpt-oss GGUF (`STRATA_GPTOSS_GGUF` or the engine's), checked against vision, the engine and the tokenizer.
fn gptoss_setting(
    file: &FileConfig,
    worker: Option<&WorkerConfig>,
    tokenizer_dir: Option<&PathBuf>,
) -> Result<Option<PathBuf>, crate::BoxError> {
    let gptoss_gguf = crate::env_settings::os_string("STRATA_GPTOSS_GGUF")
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
        return Err("gptoss_gguf requires an engine executable and excludes tokenizer_dir".into());
    }
    Ok(gptoss_gguf)
}

/// `gpu_requirement`, `cuda_memory` and `engine_probe` all need an engine child.
fn check_host_settings(
    file: &FileConfig,
    worker: Option<&WorkerConfig>,
) -> Result<(), crate::BoxError> {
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
    Ok(())
}

/// `mtp_pack` is one of the pinned bundles, UTF-8, and the only source of `--mtp`.
fn check_mtp_pack(file: &FileConfig, worker: Option<&WorkerConfig>) -> Result<(), crate::BoxError> {
    let Some(mtp) = &file.mtp_pack else {
        return Ok(());
    };
    let worker = worker.ok_or("mtp_pack requires an engine executable")?;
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
            "mtp_pack requires UTF-8 path and owns --mtp; remove conflicting engine args".into(),
        );
    }
    Ok(())
}

fn is_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
}

/// `STRATA_MODEL_ID` or the file's `model`: 1..180 ASCII letters, digits, dots, hyphens or underscores.
fn model_id(from_file: Option<String>) -> Result<Option<String>, crate::BoxError> {
    let model = crate::env_settings::text("STRATA_MODEL_ID")?.or(from_file);
    if model
        .as_ref()
        .is_some_and(|id| id.is_empty() || id.len() > 180 || !id.bytes().all(is_name_byte))
    {
        return Err(
            "model ID requires 1..180 ASCII letters, digits, dots, hyphens or underscores".into(),
        );
    }
    Ok(model)
}

/// The API key read from `STRATA_API_KEY_FILE` or the file's `api_key_file`.
fn api_key_setting(
    from_file: Option<PathBuf>,
) -> Result<Option<std::sync::Arc<crate::auth::ApiKey>>, crate::BoxError> {
    let key = crate::env_settings::os_string("STRATA_API_KEY_FILE")
        .map(PathBuf::from)
        .or(from_file)
        .map(|path| crate::auth::ApiKey::from_file(&path).map(std::sync::Arc::new))
        .transpose()?;
    Ok(key)
}

/// `STRATA_RESPONSE_HISTORY_DIR` or the file's: absolute, not the root, no `..`.
fn history_dir_setting(from_file: Option<PathBuf>) -> Result<Option<PathBuf>, crate::BoxError> {
    let dir = crate::env_settings::os_string("STRATA_RESPONSE_HISTORY_DIR")
        .map(PathBuf::from)
        .or(from_file);
    if dir.as_ref().is_some_and(|p| {
        !p.is_absolute()
            || p.file_name().is_none()
            || p.components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
    }) {
        return Err("response_history_dir must be an absolute non-root path without '..'".into());
    }
    Ok(dir)
}

/// The other names of the model, normalized and limited like the model ID.
fn aliases_of(file: &FileConfig, model: Option<&str>) -> Result<Vec<String>, crate::BoxError> {
    let aliases = match &file.aliases {
        None => Vec::new(),
        Some(value) => leleka_serving_policy::shared::normalize_aliases(value, model.unwrap_or(""))
            .map_err(|message| format!("config {message}"))?,
    };
    if aliases
        .iter()
        .any(|alias| alias.len() > 180 || !alias.bytes().all(is_name_byte))
    {
        return Err(
            "aliases require 1..180 ASCII letters, digits, dots, hyphens or underscores".into(),
        );
    }
    Ok(aliases)
}

/// The browser origins that may call the API, and the trusted ones.
fn read_origins(file: &FileConfig) -> Result<(Vec<String>, Vec<String>), crate::BoxError> {
    let null = serde_json::Value::Null;
    let cors_origins = leleka_serving_policy::cors::origins_of(
        file.cors_origins.as_ref().unwrap_or(&null),
        "cors_origins",
        true,
    )?;
    let trusted_origins = leleka_serving_policy::cors::origins_of(
        file.trusted_origins.as_ref().unwrap_or(&null),
        "trusted_origins",
        false,
    )?;
    Ok((cors_origins, trusted_origins))
}

/// The sampling defaults; keys the engine does not know are logged and ignored.
fn read_sampling(
    file: &FileConfig,
) -> Result<leleka_serving_policy::shared::ConfigSampling, crate::BoxError> {
    let null = serde_json::Value::Null;
    let sampling = leleka_serving_policy::shared::sampling_defaults_from_config(
        file.sampling.as_ref().unwrap_or(&null),
    )?;
    for ignored in &sampling.ignored {
        crate::elog!("config sampling.{ignored}: unknown key, ignored");
    }
    Ok(sampling)
}

/// The vision section needs a non-lazy engine child.
pub(super) fn check_vision(
    file: &FileConfig,
    worker: Option<&WorkerConfig>,
) -> Result<(), crate::BoxError> {
    let Some(vision) = &file.vision else {
        return Ok(());
    };
    vision.validate()?;
    if worker.is_none() {
        return Err("vision requires an engine executable".into());
    }
    if worker.is_some_and(|worker| worker.lazy) {
        return Err("lazy loading is text-only; disable vision in the config".into());
    }
    Ok(())
}

/// `STRATA_TOOL_CALL_RECOVERY` (1, true, 0, false) or the file's `tool_call_recovery`.
pub(super) fn tool_call_recovery(from_file: Option<bool>) -> Result<bool, crate::BoxError> {
    match crate::env_settings::text("STRATA_TOOL_CALL_RECOVERY")?.as_deref() {
        Some("1" | "true") => Ok(true),
        Some("0" | "false") => Ok(false),
        Some(other) => Err(format!(
            "STRATA_TOOL_CALL_RECOVERY must be 1, true, 0 or false, not {other:?}"
        )
        .into()),
        None => Ok(from_file == Some(true)),
    }
}

/// The `runtime` block resolved, with the tokenizer directory it supplies and the engine it excludes or replaces.
fn resolve_runtime(
    file: &mut FileConfig,
    tokenizer_dir: &mut Option<PathBuf>,
    worker: Option<&WorkerConfig>,
) -> Result<Option<crate::runtime_config::RuntimeBackend>, crate::BoxError> {
    check_runtime_exclusive(file, worker)?;
    let runtime = file
        .runtime
        .take()
        .map(crate::runtime_config::FileRuntime::resolve)
        .transpose()?;
    if let Some(runtime) = &runtime {
        tokenizer_dir.get_or_insert_with(|| runtime.tokenizer_dir.clone());
    }
    if worker.is_none() && runtime.is_none() && tokenizer_dir.is_some() {
        return Err("tokenizer_dir requires an engine executable".into());
    }
    Ok(runtime)
}

/// The runtime, tokenizer and gpt-oss settings, checked against the engine section.
pub(super) fn resolve_engine_side(
    file: &mut FileConfig,
    worker: Option<&WorkerConfig>,
) -> Result<EngineSide, crate::BoxError> {
    let mut tokenizer_dir = tokenizer_setting(file, worker)?;
    let runtime = resolve_runtime(file, &mut tokenizer_dir, worker)?;
    let gptoss_gguf = gptoss_setting(file, worker, tokenizer_dir.as_ref())?;
    check_host_settings(file, worker)?;
    check_mtp_pack(file, worker)?;
    Ok(EngineSide {
        runtime,
        tokenizer_dir,
        gptoss_gguf,
    })
}

/// The model ID, API key, response history directory and aliases.
pub(super) fn resolve_identity(file: &mut FileConfig) -> Result<Identity, crate::BoxError> {
    let model = model_id(file.model.take())?;
    let api_key = api_key_setting(file.api_key_file.take())?;
    let response_history_dir = history_dir_setting(file.response_history_dir.take())?;
    let aliases = aliases_of(file, model.as_deref())?;
    Ok(Identity {
        model,
        api_key,
        response_history_dir,
        aliases,
    })
}

/// What clients see: origins, sampling defaults, the thinking budget, shared settings and the MCP servers.
pub(super) fn resolve_surface(
    file: &FileConfig,
    config_path: Option<&Path>,
) -> Result<Surface, crate::BoxError> {
    let (cors_origins, trusted_origins) = read_origins(file)?;
    let sampling = read_sampling(file)?;
    if let Some(value) = &file.reasoning_budget_tokens {
        leleka_serving_policy::reasoning::parse_budget(None, Some(value))
            .map_err(|message| format!("config {message}"))?;
    }
    let shared_settings_file = file
        .shared_settings_file
        .clone()
        .or_else(|| config_path.map(crate::settings::default_shared_path));
    let (mcp_servers, mcp_settings) = Config::read_mcp(
        file.mcp_servers.as_ref(),
        file.mcp_servers_desktop.as_ref(),
        file.mcp_config_file.as_deref(),
        file.mcp.as_ref(),
    )?;
    Ok(Surface {
        cors_origins,
        trusted_origins,
        sampling,
        shared_settings_file,
        mcp_servers,
        mcp_settings,
    })
}
