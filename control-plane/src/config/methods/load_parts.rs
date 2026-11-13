//! The values `Config::load_with_path` computes between reading the file and building the `Config`.

use super::load_sections::{EngineSection, Limits};
use super::{Config, Duration, FileConfig, PathBuf};

/// The runtime block and the tokenizer and gpt-oss settings that depend on the engine section.
pub(super) struct EngineSide {
    pub(super) runtime: Option<crate::runtime_config::RuntimeBackend>,
    pub(super) tokenizer_dir: Option<PathBuf>,
    pub(super) gptoss_gguf: Option<PathBuf>,
}

/// The names and credentials of the served model.
pub(super) struct Identity {
    pub(super) model: Option<String>,
    pub(super) api_key: Option<std::sync::Arc<crate::auth::ApiKey>>,
    pub(super) response_history_dir: Option<PathBuf>,
    pub(super) aliases: Vec<String>,
}

/// What clients of the API see.
pub(super) struct Surface {
    pub(super) cors_origins: Vec<String>,
    pub(super) trusted_origins: Vec<String>,
    pub(super) sampling: leleka_serving_policy::shared::ConfigSampling,
    pub(super) shared_settings_file: Option<PathBuf>,
    pub(super) mcp_servers:
        std::collections::BTreeMap<String, serde_json::Map<String, serde_json::Value>>,
    pub(super) mcp_settings: crate::mcp::Settings,
}

/// The checked sections of the file, each read once before the `Config` is built.
pub(super) struct CheckedSections {
    pub(super) limits: Limits,
    pub(super) engine: EngineSection,
    pub(super) side: EngineSide,
    pub(super) identity: Identity,
    pub(super) surface: Surface,
}

impl Config {
    /// The `Config` of a checked file; every field is named once, in the order of the struct.
    #[rustfmt::skip]
    pub(super) fn assemble(file: FileConfig, sections: CheckedSections, tool_call_recovery: bool) -> Self {
        let CheckedSections { limits, engine, side, identity, surface } = sections;
        Self {
            queue_timeout: limits.queue_timeout_s.map(Duration::from_secs),
            response_history_dir: identity.response_history_dir,
            mtp_pack: file.mtp_pack, assets: file.assets, native_model: file.native_model,
            gpu_requirement: file.gpu_requirement, cuda_memory: file.cuda_memory, host_checked: false,
            engine_probe: file.engine_probe, shutdown_grace: Duration::from_secs(limits.shutdown_grace_s),
            max_in_flight_requests: limits.max_in_flight_requests, api_key: identity.api_key, bind: limits.bind,
            model: identity.model, worker: engine.worker, runtime: side.runtime, extra_workers: engine.extra_workers,
            prompt_date: limits.prompt_date, tokenizer_dir: side.tokenizer_dir, gptoss_gguf: side.gptoss_gguf,
            aliases: identity.aliases, cors_origins: surface.cors_origins, trusted_origins: surface.trusted_origins,
            api_monitor: file.api_monitor == Some(true), tool_call_recovery, sampling: surface.sampling,
            reasoning_budget_tokens: file.reasoning_budget_tokens, shared_settings_file: surface.shared_settings_file,
            idle_unload: engine.idle_unload_s.filter(|seconds| *seconds > 0.0).map(Duration::from_secs_f64),
            mcp_servers: surface.mcp_servers, mcp_settings: surface.mcp_settings, vision: file.vision,
        }
    }
}
