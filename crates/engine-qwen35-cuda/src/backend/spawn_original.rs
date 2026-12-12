//! Choice of the Original-literal mode17 serve path and its factories.
use super::{
    Backend, BackendError, EvaluationExecution, NativeBackendConfig, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, OwnerExecution, RANKED_EXPERT_PROFILE_SHA, RankedExpertProfileSource, invalid,
    invalid_dynamic, original_serve, spawn_backend_configured, unsupported,
};
use crate::ple_source::gguf_ple_admitted;
use leleka_cuda_driver::{FLASH_NEXT, KernelSet};
use leleka_model_format::gguf::header_kernel_set;
use std::path::Path;

/// The path an operator configuration resolves to for `mode` (see `OriginalServeMode`): decided from the
/// configuration, the model the header of shard 0 declares and the build's asset probe. `Auto` picks the Original path
/// only when it can start; `Original` returns a precise refusal instead of falling back; `Preview` never starts it. The
/// caller spawns the matching backend (`spawn_backend_original_serve`, or its own preview chain).
pub fn original_serve_choice(
    mode: OriginalServeMode,
    config: &NativeBackendConfig,
) -> Result<OriginalServeChoice, BackendError> {
    let facts = original_serve::ConfigFacts {
        kar_inherited: config.kar_ple_inherited.is_some(),
        kar_staged: config.kar_ple_source.is_some(),
        mtp: config.mtp_source.is_some(),
        kar_expert: config.kar_expert_source.is_some(),
        gguf_ple: gguf_ple_admitted(&crate::settings::Settings::from_environment(), kernel_set_of(&config.shard0)),
        experimental: !config.experimental.is_off(),
        context_tokens: config.context_tokens,
    };
    // The probe is only consulted when the mode could select the Original path.
    let unsealed = if mode == OriginalServeMode::Preview { Vec::new() } else { original_serve::current_unsealed() };
    refuse_without_preview(original_serve::choose(mode, &facts, &unsealed)?)
}
/// The kernels of the model at `shard0`; a header that cannot be read keeps Flash-Next, and the digest verification
/// refuses that file on its own.
fn kernel_set_of(shard0: &Path) -> &'static KernelSet {
    header_kernel_set(shard0).unwrap_or(&FLASH_NEXT)
}
/// With the `preview-path` feature every choice stands.
#[cfg(feature = "preview-path")]
fn refuse_without_preview(choice: OriginalServeChoice) -> Result<OriginalServeChoice, BackendError> {
    Ok(choice)
}
/// Without it a choice of the preview path (`--backend-mode preview`, or the fallback of `auto`) cannot be served:
/// it is refused here, with the reason that led to it, instead of starting a different engine.
#[cfg(not(feature = "preview-path"))]
fn refuse_without_preview(choice: OriginalServeChoice) -> Result<OriginalServeChoice, BackendError> {
    match choice {
        OriginalServeChoice::Original => Ok(choice),
        OriginalServeChoice::Preview { reason } => Err(no_preview_path(&reason)),
    }
}
#[cfg(not(feature = "preview-path"))]
fn no_preview_path(reason: &str) -> BackendError {
    unsupported_dynamic(format!(
        "the preview path is not built into this binary (cargo feature `preview-path` is off) and the Original serve \
         path is not the selected one: {reason}; use --backend-mode original or a build with the default features"
    ))
}
/// The Original-literal mode17 serve backend: the generate.cpp serve loop (`OriginalSpecController` over
/// `OriginalServeEngine` and the native Verifier) with the Original batched prompt read and MTP drafting,
/// instead of the Rust-native preview decoder. `options.mode` is resolved with `original_serve_choice`;
/// a mode that resolves to the preview path is refused here (spawn that backend instead). The expert tier
/// is the all-CPU pool over the pinned model's mapped routed weights; selection certifies neither
/// quality nor speed.
pub fn spawn_backend_original_serve(
    config: NativeBackendConfig,
    options: OriginalServeOptions,
) -> Result<Box<dyn Backend>, BackendError> {
    if !cfg!(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")) {
        return Err(unsupported("Original serve CUDA owners require Linux x86_64"));
    }
    options.validate()?;
    match original_serve_choice(options.mode, &config)? {
        OriginalServeChoice::Original => {}
        OriginalServeChoice::Preview { reason } => {
            return Err(invalid_dynamic(format!(
                "the selected backend mode resolves to the preview path ({reason}); spawn the preview backend"
            )));
        }
    }
    spawn_backend_configured(
        config,
        None,
        OwnerExecution {
            original: Some(options),
            kind: EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
            optimized: None,
        },
    )
}
/// Explicit Original-literal mode17 serve (the earlier factory name, kept for its callers): the pinned
/// ranked profile is still validated as before but is not consumed (the Original expert tier here has no
/// GPU residency to rank). Equivalent to `spawn_backend_original_serve` with `OriginalServeMode::Original`.
pub fn spawn_backend_experimental_original_serve(
    config: NativeBackendConfig,
    ranked_profile: RankedExpertProfileSource,
) -> Result<Box<dyn Backend>, BackendError> {
    if ranked_profile.path.as_os_str().is_empty() || ranked_profile.sha256 != RANKED_EXPERT_PROFILE_SHA {
        return Err(invalid("Original serve requires the pinned ranked profile selection"));
    }
    spawn_backend_original_serve(
        config,
        OriginalServeOptions { mode: OriginalServeMode::Original, ..OriginalServeOptions::default() },
    )
}
