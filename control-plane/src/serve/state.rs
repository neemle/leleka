//! The gateway state of `serve`: the settings, the HTTP policy and the services behind the ports, the MCP hub, the
//! model codec, the image encoder and the prompt switches.

use std::sync::Arc;

use leleka_control_plane::{
    BoxError, app,
    config::Config,
    responses::{HistoryResponseStore, ResponseHistory},
    settings::Settings,
    tokenizer,
};

use super::Vision;

pub(super) fn build_settings(config: &Config) -> Settings {
    let mut settings = Settings::new(config.sampling.clone())
        .with_reasoning_budget(config.reasoning_budget_tokens.clone());
    if let Some(path) = config.shared_settings_file.clone() {
        settings = settings.with_shared_file(path);
    }
    settings
}

pub(super) fn http_policy(config: &Config) -> app::HttpPolicy {
    app::HttpPolicy {
        api_key: config.api_key.clone(),
        cors: Arc::new(leleka_serving_policy::cors::Cors::new(
            config.cors_origins.clone(),
        )),
        trusted_origins: Arc::new(config.trusted_origins.clone()),
    }
}

pub(super) fn services(config: &Config, history: ResponseHistory) -> app::Services {
    app::Services {
        responses: HistoryResponseStore::shared(history),
        settings: Arc::new(build_settings(config)),
        monitor: Arc::new(leleka_control_plane::request_monitor::RequestMonitor::new(
            config.api_monitor,
        )),
        ..Default::default()
    }
}

/// The gateway state with the real adapters; the engine and the codec are attached by later phases.
pub(super) fn build_state(
    config: &Config,
    history: ResponseHistory,
) -> Result<app::AppState, BoxError> {
    Ok(app::AppState {
        lifecycle: leleka_control_plane::lifecycle::Lifecycle::new(config.max_in_flight_requests)?,
        engine: app::EngineLink {
            queue_timeout: config.queue_timeout,
            ..Default::default()
        },
        http: http_policy(config),
        model: app::ModelView {
            name: config.model.clone(),
            aliases: Arc::new(config.aliases.clone()),
            ..Default::default()
        },
        services: services(config, history),
    })
}

pub(super) fn start_mcp(state: &mut app::AppState, config: &mut Config) {
    if config.mcp_servers.is_empty() {
        return;
    }
    let hub = Arc::new(leleka_control_plane::mcp::Hub::new(
        std::mem::take(&mut config.mcp_servers),
        config.mcp_settings.clone(),
    ));
    state.services.mcp = Some(hub.clone());
    // Servers start in the background (npx may download a package first); GET /mcp shows progress.
    tokio::spawn(async move { hub.start().await });
}

pub(super) fn warn_open_cors(config: &Config) {
    if config.cors_origins.iter().any(|o| o == "*") && config.api_key.is_none() {
        leleka_control_plane::elog!(
            "CORS on /v1/*: WARNING: any web page may use the model (no API key)"
        );
    }
}

/// The model family: the Qwen tokenizer assets (with the chat template), or the gpt-oss GGUF.
pub(super) fn attach_codec(state: &mut app::AppState, config: &Config) -> Result<(), BoxError> {
    if let Some(path) = config.tokenizer_dir.as_deref() {
        state.model.tokenizer = Some(Arc::new(leleka_control_plane::codec::qwen_codec(
            tokenizer::Tokenizer::from_assets(path)?,
        )));
        state.model.chat_template = std::fs::read_to_string(path.join("chat_template.jinja"))
            .ok()
            .map(Arc::from);
    }
    if let Some(path) = config.gptoss_gguf.as_deref() {
        state.model.tokenizer = Some(Arc::new(
            leleka_control_plane::harmony_family::GptOssCodec::from_gguf(path)?,
        ));
    }
    Ok(())
}

/// The image encoder starts before the engine: a GPU encoder takes its VRAM first, and the engine sizes its
/// cache from what is left.
pub(super) async fn start_vision(
    state: &mut app::AppState,
    config: &mut Config,
) -> Result<Option<Arc<Vision>>, BoxError> {
    let Some(vision) = config.vision.take() else {
        return Ok(None);
    };
    leleka_control_plane::elog!("loading the vision encoder ...");
    let process = Vision::start(vision).await?;
    state.model.vision = Some(process.clone());
    Ok(Some(process))
}

pub(super) fn apply_prompt_settings(config: &Config) {
    if config.prompt_date != leleka_control_plane::responses::PromptDate::Utc {
        leleka_control_plane::elog!(
            "prompt date {:?} (the system message's Current date line; experimental unless a fixed date)",
            config.prompt_date
        );
    }
    leleka_control_plane::responses::set_prompt_date(config.prompt_date.clone());
    if config.tool_call_recovery {
        leleka_control_plane::elog!(
            "tool_call_recovery is ON (experimental): a declared tool's call written in a drifted form is run as \
             that call; see docs/api-contract.md"
        );
    }
    leleka_control_plane::responses::set_tool_call_recovery(config.tool_call_recovery);
}
