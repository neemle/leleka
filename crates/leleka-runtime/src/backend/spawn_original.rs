//! Choice of the Original-literal mode17 serve path and its factories.
use super::*;

/// The path an operator configuration resolves to for `mode` (see `OriginalServeMode`): pure over the
/// configuration and the build's asset probe. `Auto` picks the Original path only when it can start;
/// `Original` returns a precise refusal instead of falling back; `Preview` never starts it. The caller
/// spawns the matching backend (`spawn_backend_original_serve`, or its own preview chain).
pub fn original_serve_choice(
    mode: OriginalServeMode,
    config: &NativeBackendConfig,
) -> Result<OriginalServeChoice, BackendError> {
    let facts = original_serve::ConfigFacts {
        kar_inherited: config.kar_ple_inherited.is_some(),
        kar_staged: config.kar_ple_source.is_some(),
        mtp: config.mtp_source.is_some(),
        kar_expert: config.kar_expert_source.is_some(),
        gguf_ple: std::env::var("LELEKA_ORIGINAL_SERVE_GGUF_PLE").is_ok_and(|v| v == "1"),
        experimental: !config.experimental.is_off(),
        context_tokens: config.context_tokens,
    };
    // The probe is only consulted when the mode could select the Original path.
    let unsealed = if mode == OriginalServeMode::Preview {
        Vec::new()
    } else {
        original_serve::current_unsealed()
    };
    original_serve::choose(mode, &facts, &unsealed)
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
    if !cfg!(all(
        any(target_os = "linux", target_os = "windows"),
        target_arch = "x86_64"
    )) {
        return Err(unsupported(
            "Original serve CUDA owners require Linux x86_64",
        ));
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
    if ranked_profile.path.as_os_str().is_empty()
        || ranked_profile.sha256 != RANKED_EXPERT_PROFILE_SHA
    {
        return Err(invalid(
            "Original serve requires the pinned ranked profile selection",
        ));
    }
    spawn_backend_original_serve(
        config,
        OriginalServeOptions {
            mode: OriginalServeMode::Original,
            ..OriginalServeOptions::default()
        },
    )
}
