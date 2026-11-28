//! The CUDA half of a Load: driver, device context, load-time probes and the hand-over to the Original serve stack.
use super::{
    Announcement, BackendError, Bound, Driver, Governed, LoadEnv, LoadPhase, ModelBinding, Rc, build_loaded, exhausted,
    experimental_modes, load_failure, original_serve, probe_experimental, probe_kar_level_decode, unavailable,
};
use leleka_cuda_driver::Context;

pub(super) fn open_driver() -> Result<Driver, BackendError> {
    Driver::load().map_err(|_| load_failure(LoadPhase::Driver, unavailable("CUDA driver unavailable")))
}

pub(super) fn open_context<'d>(env: &LoadEnv<'_>, driver: &'d Driver) -> Result<Rc<Context<'d>>, BackendError> {
    let config = env.config;
    let device = driver
        .device(config.gpu_device_ordinal as i32)
        .map_err(|_| load_failure(LoadPhase::Device, unavailable("CUDA device unavailable")))?;
    let context = Rc::new(
        device
            .create_context_serving(config.gpu_budget_bytes as usize, env.serving)
            .map_err(|_| load_failure(LoadPhase::Context, exhausted("native CUDA context unavailable")))?,
    );
    crate::load_clock::lap("cuda_driver_and_context");
    Ok(context)
}

/// The context, checked against the memory governor's VRAM facts, with the KAR level-decode PTX probed
/// when a KAR expert source is bound.
pub(super) fn open_checked_context<'d>(
    env: &LoadEnv<'_>,
    driver: &'d Driver,
    governed: Governed,
    binding: &ModelBinding,
) -> Result<Rc<Context<'d>>, BackendError> {
    let context = open_context(env, driver)?;
    check_vram(governed, &context, env.config.gpu_budget_bytes)?;
    if binding.kar_expert_source().is_some() {
        // Fail at Load, not at the first token, if the KAR level-decode PTX is
        // unpinned or does not load on this device.
        probe_kar_level_decode(context.as_ref()).map_err(|e| load_failure(LoadPhase::Context, e))?;
    }
    Ok(context)
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn check_vram(governed: Governed, context: &Context<'_>, budget: u64) -> Result<(), BackendError> {
    match governed {
        Some(g) => {
            crate::memory_governor::check_vram(&g, context, budget).map_err(|e| load_failure(LoadPhase::Context, e))
        }
        None => Ok(()),
    }
}
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
fn check_vram(_: Governed, _: &Context<'_>, _: u64) -> Result<(), BackendError> {
    Ok(())
}

/// Fail at Load, not at the first token, if an experimental PTX is unpinned or does not load.
#[cfg(feature = "preview-path")]
pub(super) fn probe_experimental_plan(
    env: &LoadEnv<'_>,
    context: &Context<'_>,
    plan: Option<&experimental_modes::Plan>,
) -> Result<(), BackendError> {
    match plan {
        Some(plan) => {
            probe_experimental(context, &env.config.experimental, plan).map_err(|e| load_failure(LoadPhase::Context, e))
        }
        None => Ok(()),
    }
}

/// Hand the bound model and the context to the Original serve stack, which serves until Unload.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn launch_original<'d>(
    env: &LoadEnv<'_>,
    options: &original_serve::OriginalServeOptions,
    announcement: Announcement<'_>,
    bound: Bound,
    context: Rc<Context<'d>>,
) -> Result<(), BackendError> {
    let Announcement { identity, requested } = announcement;
    let loaded = build_loaded(env, identity, requested)?;
    original_serve::run(original_serve::Run {
        context_tokens: env.config.context_tokens,
        rx: env.rx,
        shared: env.shared,
        binding: bound.binding,
        context,
        tokenizer: bound.tokenizer,
        eos: bound.eos,
        loaded,
        reply: env.reply,
        options,
        model_files: vec![env.config.shard0.clone(), env.config.shard1.clone()],
        memory: env.memory,
        clock: env.clock,
        gpu_ordinal: env.config.gpu_device_ordinal,
        last_tier: Default::default(),
    })
}
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
pub(super) fn launch_original(
    _: &LoadEnv<'_>,
    _: &original_serve::OriginalServeOptions,
    _: Announcement<'_>,
    _: Bound,
    _: Rc<Context<'_>>,
) -> Result<(), BackendError> {
    Err(load_failure(LoadPhase::Selection, unsupported("Original serve CUDA owners require Linux x86_64")))
}
