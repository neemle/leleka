//! The owner-side Load: bind the sources, open CUDA, build the caches, then serve generations until Unload.
//! The phases live in `load_*.rs`; this file fixes the order they run in.
use super::{
    Announcement, BackendError, Bound, Closed, Command, EvaluationExecution, EvaluationObserver, Identity, LoadedModel,
    ModelDescriptor, NativeBackendConfig, OptimizedBackendConfig, Ordering, QwenSession, Rc, Receiver, Reply,
    RuntimeConfig, Serving, Shared, SystemClock, admit_load, bind_model, build_loaded, check_not_cancelled,
    close_context, close_weights, experimental_modes, launch_original, load_weights, new_conversations,
    open_checked_context, open_driver, original_serve, probe_experimental_plan, serve_commands, start_governor,
};
use crate::host_profile::{OPERATOR_PROFILE_VARIABLE, keeps_display_on};
use crate::settings::EnvSource;
use leleka_cuda_driver::Context;
use leleka_model_format::gguf::header_kernel_set;
use std::path::PathBuf;

/// Everything one Load needs from its owner thread.
#[derive(Clone, Copy)]
pub(super) struct LoadEnv<'a> {
    pub(super) config: &'a NativeBackendConfig,
    /// The serving context of the backend: the bound of the model binding and the geometry of the CUDA context.
    pub(super) serving: leleka_cuda_driver::ServingContext,
    pub(super) rx: &'a Receiver<Command>,
    pub(super) shared: &'a Shared,
    pub(super) reply: &'a Reply<LoadedModel>,
    pub(super) instance: u64,
    pub(super) serial: u64,
    pub(super) observer: Option<&'a EvaluationObserver>,
    pub(super) execution: EvaluationExecution,
    pub(super) optimized: Option<&'a OptimizedBackendConfig>,
    pub(super) original: Option<&'a original_serve::OriginalServeOptions>,
    pub(super) settings: &'a std::sync::Arc<crate::settings::Settings>,
    /// The engine's memory services: the governor the first Load installs, and what every owner asks it.
    pub(super) memory: &'a leleka_memory::MemoryServices,
    /// The time of this load and of every request it serves; the composition root picks the type.
    pub(super) clock: SystemClock,
}

/// The serving context follows the shape the model file declares, from the binding to every CUDA module load.
fn serving_of_model(env: &LoadEnv<'_>) -> leleka_cuda_driver::ServingContext {
    header_kernel_set(&env.config.shard0).map_or(env.serving, |set| env.serving.with_kernel_set(set))
}

pub(super) fn serve_load(
    env: &LoadEnv<'_>,
    model: ModelDescriptor,
    requested: RuntimeConfig,
) -> Result<(), BackendError> {
    crate::load_clock::begin();
    let env = &LoadEnv { serving: serving_of_model(env), ..*env };
    let experimental_plan = admit_load(env, &model, &requested)?;
    let governed = start_governor(env)?;
    let (bound, identity) = bind_model(env, &requested, model)?;
    let driver = open_driver()?;
    let context = open_checked_context(env, &driver, governed, &bound.binding)?;
    apply_while_working(env, &bound, &context);
    if let Some(options) = env.original {
        return launch_original(env, options, Announcement { identity, requested: &requested }, bound, context);
    }
    serve_preview(env, Announcement { identity, requested: &requested }, &bound, context, experimental_plan.as_ref())
}

/// The profile of this host may ask to keep the screen on while work runs; that covers the rest of this Load too.
fn apply_while_working(env: &LoadEnv<'_>, bound: &Bound, context: &Context<'_>) {
    let operator_file = env.settings.env().get_os(OPERATOR_PROFILE_VARIABLE).map(PathBuf::from);
    let wanted = keeps_display_on(bound.binding.serving().kernel_set, operator_file.as_deref(), context);
    env.shared.activity.keep_display_on_while_working(wanted);
}

/// The preview (Rust-native) serve path of a Load that is not the Original serve: the experimental probe, then the
/// native serve until Unload (`preview-path`).
#[cfg(feature = "preview-path")]
fn serve_preview<'d>(
    env: &LoadEnv<'_>,
    announcement: Announcement<'_>,
    bound: &Bound,
    context: Rc<Context<'d>>,
    experimental_plan: Option<&experimental_modes::Plan>,
) -> Result<(), BackendError> {
    let Announcement { identity, requested } = announcement;
    probe_experimental_plan(env, &context, experimental_plan)?;
    match serve_native(env, requested, identity, bound, &context)? {
        Some(closed) => close_context(env.shared, context, closed),
        None => Ok(()),
    }
}

/// Without the `preview-path` feature only the Original serve path exists; no backend of this build starts without it.
#[cfg(not(feature = "preview-path"))]
fn serve_preview(
    _: &LoadEnv<'_>,
    _: Announcement<'_>,
    _: &Bound,
    _: Rc<Context<'_>>,
    _: Option<&experimental_modes::Plan>,
) -> Result<(), BackendError> {
    Err(load_failure(
        LoadPhase::Selection,
        unsupported("the preview serve path is not built into this binary (cargo feature `preview-path` is off)"),
    ))
}

/// The native serve path: weights, the published handle, the command loop, the weights closed again.
/// `None` when the caller that asked for the Load had already gone away.
#[cfg(feature = "preview-path")]
fn serve_native<'d>(
    env: &LoadEnv<'_>,
    requested: &RuntimeConfig,
    identity: Identity,
    bound: &Bound,
    context: &Rc<Context<'d>>,
) -> Result<Option<Closed>, BackendError> {
    let mut weights = load_weights(env, bound, context.as_ref())?;
    // Exercise only structural session initialization; no synthetic inference
    // or repeated model/GPU qualification is performed during load.
    let initial_session = QwenSession::for_binding_on_shared_device(&bound.binding, Rc::clone(context));
    drop(initial_session);
    let loaded = build_loaded(env, identity, requested)?;
    check_not_cancelled(env.shared)?;
    if !announce_ready(env, &loaded) {
        return Ok(None);
    }
    let mut unload_reply = None;
    let mut conversations = new_conversations(env.settings);
    let mut serving = Serving::new(env, bound, context, &loaded, &mut weights);
    serve_commands(&mut serving, &mut conversations, &mut unload_reply)?;
    Ok(Some(close_weights(env.shared, conversations, weights, unload_reply)))
}

/// Publish the handle; `false` (and not ready again) when the requester is gone.
#[cfg(feature = "preview-path")]
fn announce_ready(env: &LoadEnv<'_>, loaded: &LoadedModel) -> bool {
    env.shared.ready.store(true, Ordering::Release);
    if env.reply.send(Ok(loaded.clone())).is_err() {
        env.shared.ready.store(false, Ordering::Release);
        return false;
    }
    true
}
