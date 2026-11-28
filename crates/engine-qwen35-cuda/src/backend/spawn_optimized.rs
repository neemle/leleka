//! Factories of the optimized windowed256 experiments (queued owners .. adaptive slots).
use super::{
    Backend, BackendError, EvaluationExecution, EvaluationObserver, NativeBackendConfig, OptimizedBackendConfig,
    OptimizedOwnerPolicy, OwnerExecution, RANKED_EXPERT_PROFILE_SHA, RankedExpertProfileSource, invalid,
    spawn_backend_configured, unsupported,
};

/// Separately selected optimized experiment. Default and earlier experiment
/// factories remain unchanged; this selection certifies neither speed nor quality.
pub fn spawn_backend_experimental_optimized_windowed256(
    config: NativeBackendConfig,
    ranked_profile: Option<RankedExpertProfileSource>,
) -> Result<Box<dyn Backend>, BackendError> {
    if !cfg!(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")) {
        return Err(unsupported("optimized CUDA execution requires Linux x86_64"));
    }
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none())
        || config.mtp_source.is_none()
        || ranked_profile
            .as_ref()
            .is_some_and(|source| source.path.as_os_str().is_empty() || source.sha256 != RANKED_EXPERT_PROFILE_SHA)
    {
        return Err(invalid("invalid optimized KAR PLE MTP profile selection"));
    }
    spawn_backend_configured(
        config,
        None,
        OwnerExecution {
            original: None,
            kind: EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
            optimized: Some(OptimizedBackendConfig { ranked_profile, policy: OptimizedOwnerPolicy::Original }),
        },
    )
}
/// Separately opt-in pinned-profile owner. This prepares the configured candidate
/// factories for serving; selection does not certify quality or performance.
/// The earlier optimized route and Native defaults remain unchanged.
pub fn spawn_backend_experimental_optimized_windowed256_queued_owners(
    config: NativeBackendConfig,
    ranked_profile: RankedExpertProfileSource,
) -> Result<Box<dyn Backend>, BackendError> {
    if !cfg!(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")) {
        return Err(unsupported("queued CUDA owners require Linux x86_64"));
    }
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none())
        || config.mtp_source.is_none()
        || ranked_profile.path.as_os_str().is_empty()
        || ranked_profile.sha256 != RANKED_EXPERT_PROFILE_SHA
    {
        return Err(invalid("invalid queued-owner KAR PLE MTP profile selection"));
    }
    spawn_backend_configured(
        config,
        None,
        OwnerExecution {
            original: None,
            kind: EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
            optimized: Some(OptimizedBackendConfig {
                ranked_profile: Some(ranked_profile),
                policy: OptimizedOwnerPolicy::QueuedOwners,
            }),
        },
    )
}
/// Explicit inherited-KAR operator experiment. Original and queued-owner
/// factories preserve their previous meanings. Qualification is separate.
pub fn spawn_backend_experimental_optimized_windowed256_streamed_spill(
    config: NativeBackendConfig,
    ranked_profile: RankedExpertProfileSource,
) -> Result<Box<dyn Backend>, BackendError> {
    if !cfg!(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")) {
        return Err(unsupported("streamed spill CUDA owners require Linux x86_64"));
    }
    if config.kar_ple_inherited.is_none()
        || config.kar_ple_source.is_some()
        || config.mtp_source.is_none()
        || ranked_profile.path.as_os_str().is_empty()
        || ranked_profile.sha256 != RANKED_EXPERT_PROFILE_SHA
    {
        return Err(invalid("streamed spill requires inherited sealed KAR, MTP and pinned profile"));
    }
    spawn_backend_configured(
        config,
        None,
        OwnerExecution {
            original: None,
            kind: EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
            optimized: Some(OptimizedBackendConfig {
                ranked_profile: Some(ranked_profile),
                policy: OptimizedOwnerPolicy::StreamedSpill,
            }),
        },
    )
}
/// Additional retained whole-buffer owners; distinct unadopted operator mode.
pub fn spawn_backend_experimental_optimized_windowed256_retained_scratch(
    config: NativeBackendConfig,
    ranked_profile: RankedExpertProfileSource,
) -> Result<Box<dyn Backend>, BackendError> {
    if !cfg!(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")) {
        return Err(unsupported("streamed spill CUDA owners require Linux x86_64"));
    }
    if config.kar_ple_inherited.is_none()
        || config.kar_ple_source.is_some()
        || config.mtp_source.is_none()
        || ranked_profile.path.as_os_str().is_empty()
        || ranked_profile.sha256 != RANKED_EXPERT_PROFILE_SHA
    {
        return Err(invalid("streamed spill requires inherited sealed KAR, MTP and pinned profile"));
    }
    spawn_backend_configured(
        config,
        None,
        OwnerExecution {
            original: None,
            kind: EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
            optimized: Some(OptimizedBackendConfig {
                ranked_profile: Some(ranked_profile),
                policy: OptimizedOwnerPolicy::RetainedScratch,
            }),
        },
    )
}
/// Separate experimental owner policy; actual model qualification required.
pub fn spawn_backend_experimental_optimized_windowed256_resident_owners(
    config: NativeBackendConfig,
    ranked_profile: RankedExpertProfileSource,
) -> Result<Box<dyn Backend>, BackendError> {
    if !cfg!(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")) {
        return Err(unsupported("streamed spill CUDA owners require Linux x86_64"));
    }
    if config.kar_ple_inherited.is_none()
        || config.kar_ple_source.is_some()
        || config.mtp_source.is_none()
        || ranked_profile.path.as_os_str().is_empty()
        || ranked_profile.sha256 != RANKED_EXPERT_PROFILE_SHA
    {
        return Err(invalid("streamed spill requires inherited sealed KAR, MTP and pinned profile"));
    }
    spawn_backend_configured(
        config,
        None,
        OwnerExecution {
            original: None,
            kind: EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
            optimized: Some(OptimizedBackendConfig {
                ranked_profile: Some(ranked_profile),
                policy: OptimizedOwnerPolicy::ResidentOwners,
            }),
        },
    )
}
/// Authentic adaptive slot policy; experimental until paired quality/time gates.
pub fn spawn_backend_experimental_optimized_windowed256_adaptive_slots(
    config: NativeBackendConfig,
    ranked_profile: RankedExpertProfileSource,
) -> Result<Box<dyn Backend>, BackendError> {
    if !cfg!(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")) {
        return Err(unsupported("streamed spill CUDA owners require Linux x86_64"));
    }
    if config.kar_ple_inherited.is_none()
        || config.kar_ple_source.is_some()
        || config.mtp_source.is_none()
        || ranked_profile.path.as_os_str().is_empty()
        || ranked_profile.sha256 != RANKED_EXPERT_PROFILE_SHA
    {
        return Err(invalid("streamed spill requires inherited sealed KAR, MTP and pinned profile"));
    }
    spawn_backend_configured(
        config,
        None,
        OwnerExecution {
            original: None,
            kind: EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
            optimized: Some(OptimizedBackendConfig {
                ranked_profile: Some(ranked_profile),
                policy: OptimizedOwnerPolicy::AdaptiveSlots,
            }),
        },
    )
}
/// Explicit PUBLIC-FIXTURE attachment to the identical adaptive policy.
/// No token IDs enter the public RPC schema; only the operator observer sees them.
pub fn spawn_backend_observed_experimental_optimized_windowed256_adaptive_slots(
    config: NativeBackendConfig,
    ranked_profile: RankedExpertProfileSource,
    observer: EvaluationObserver,
) -> Result<Box<dyn Backend>, BackendError> {
    if !crate::settings::Settings::from_environment().serve.public_evaluation {
        return Err(invalid("explicit public evaluation required"));
    }
    check_streamed_spill_inputs(&config, &ranked_profile)?;
    spawn_backend_configured(
        config,
        Some(observer),
        OwnerExecution {
            original: None,
            kind: EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
            optimized: Some(OptimizedBackendConfig {
                ranked_profile: Some(ranked_profile),
                policy: OptimizedOwnerPolicy::AdaptiveSlots,
            }),
        },
    )
}
/// The platform and inputs every streamed-spill owner policy requires.
fn check_streamed_spill_inputs(
    config: &NativeBackendConfig,
    ranked_profile: &RankedExpertProfileSource,
) -> Result<(), BackendError> {
    if !cfg!(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")) {
        return Err(unsupported("streamed spill CUDA owners require Linux x86_64"));
    }
    if config.kar_ple_inherited.is_none()
        || config.kar_ple_source.is_some()
        || config.mtp_source.is_none()
        || ranked_profile.path.as_os_str().is_empty()
        || ranked_profile.sha256 != RANKED_EXPERT_PROFILE_SHA
    {
        return Err(invalid("streamed spill requires inherited sealed KAR, MTP and pinned profile"));
    }
    Ok(())
}
