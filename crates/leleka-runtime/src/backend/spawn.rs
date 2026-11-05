//! Factories of the Native and the evaluation-only backends, and the common owner-thread spawn.
use super::*;

pub fn spawn_backend(config: NativeBackendConfig) -> Result<Box<dyn Backend>, BackendError> {
    spawn_backend_inner(config, None, EvaluationExecution::Native)
}
/// Explicit operator-selected experiment. Selection is fixed for this owner
/// lifetime and does not certify quality, speed or long-context completion.
/// The existing typed KAR PLE MTP Load remains mandatory; no observer is needed.
pub fn spawn_backend_experimental_native_integer_iq3_windowed256_retained_gr(
    config: NativeBackendConfig,
) -> Result<Box<dyn Backend>, BackendError> {
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none())
        || config.mtp_source.is_none()
    {
        return Err(invalid(
            "IQ3 windowed256 retained GR experiment requires KAR PLE and MTP sources",
        ));
    }
    spawn_backend_inner(
        config,
        None,
        EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
    )
}
/// Explicit public evaluation only. Normal serving has no observer and never
/// exposes token IDs; this does not change the RPC or backend protocol.
pub fn spawn_backend_observed(
    config: NativeBackendConfig,
    observer: EvaluationObserver,
) -> Result<Box<dyn Backend>, BackendError> {
    spawn_backend_inner(config, Some(observer), EvaluationExecution::Native)
}
/// Private evaluation candidate only: fixed operator selection for subsequent
/// typed model Load. Neither RPCs nor normal spawns can choose this policy.
/// Still experimental; selection is not a quality/performance certificate.
pub fn spawn_backend_observed_resident_mmq(
    config: NativeBackendConfig,
    observer: EvaluationObserver,
) -> Result<Box<dyn Backend>, BackendError> {
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none())
        || config.mtp_source.is_none()
    {
        return Err(invalid(
            "resident MMQ evaluation requires KAR PLE and MTP sources",
        ));
    }
    spawn_backend_inner(
        config,
        Some(observer),
        EvaluationExecution::ExperimentalResidentMmq,
    )
}
/// Explicit evaluation-only native-certified activation policy. This retains
/// original MMQ tensor kernels and does not certify model quality or speed.
pub fn spawn_backend_observed_native_resident_mmq(
    config: NativeBackendConfig,
    observer: EvaluationObserver,
) -> Result<Box<dyn Backend>, BackendError> {
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none())
        || config.mtp_source.is_none()
    {
        return Err(invalid(
            "native-certified resident MMQ evaluation requires KAR PLE and MTP sources",
        ));
    }
    spawn_backend_inner(
        config,
        Some(observer),
        EvaluationExecution::ExperimentalNativeResidentMmq,
    )
}
/// Explicit operator evaluation candidate only: IQ3 GU integer MMA with native
/// integer truncation/order. Ineligible GU layers use actual native execution.
/// Down retains existing candidate arithmetic; no quality/performance admission.
/// Normal spawns, RPCs, configuration and production defaults cannot select it.
pub fn spawn_backend_observed_native_integer_iq3_mmq(
    config: NativeBackendConfig,
    observer: EvaluationObserver,
) -> Result<Box<dyn Backend>, BackendError> {
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none())
        || config.mtp_source.is_none()
    {
        return Err(invalid(
            "IQ3 integer MMA evaluation requires KAR PLE and MTP sources",
        ));
    }
    spawn_backend_inner(
        config,
        Some(observer),
        EvaluationExecution::ExperimentalNativeIntegerIq3Mmq,
    )
}
/// Explicit private evaluation: real outer256 with bounded64 kernels and
/// retained GR transport. Native MoE arithmetic and normal serving are kept.
/// This selection is experimental, not a quality or performance certificate.
pub fn spawn_backend_observed_windowed256_retained_gr(
    config: NativeBackendConfig,
    observer: EvaluationObserver,
) -> Result<Box<dyn Backend>, BackendError> {
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none())
        || config.mtp_source.is_none()
    {
        return Err(invalid(
            "windowed256 retained GR evaluation requires KAR PLE and MTP sources",
        ));
    }
    spawn_backend_inner(
        config,
        Some(observer),
        EvaluationExecution::ExperimentalWindowed256RetainedGr,
    )
}
/// Explicit private evaluation composition: outer256 retained GR transport,
/// IQ3-only native-order integer GU, and native whole-layer fallback for other GU.
/// Down keeps existing candidate arithmetic. No quality/performance admission;
/// normal spawns, RPCs and production configuration cannot select this policy.
pub fn spawn_backend_observed_native_integer_iq3_windowed256_retained_gr(
    config: NativeBackendConfig,
    observer: EvaluationObserver,
) -> Result<Box<dyn Backend>, BackendError> {
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none())
        || config.mtp_source.is_none()
    {
        return Err(invalid(
            "IQ3 windowed256 retained GR evaluation requires KAR PLE and MTP sources",
        ));
    }
    spawn_backend_inner(
        config,
        Some(observer),
        EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr,
    )
}
pub(super) fn spawn_backend_inner(
    config: NativeBackendConfig,
    observer: Option<EvaluationObserver>,
    execution: EvaluationExecution,
) -> Result<Box<dyn Backend>, BackendError> {
    spawn_backend_configured(
        config,
        observer,
        OwnerExecution {
            original: None,
            kind: execution,
            optimized: None,
        },
    )
}
pub(super) fn spawn_backend_configured(
    config: NativeBackendConfig,
    observer: Option<EvaluationObserver>,
    selection: OwnerExecution,
) -> Result<Box<dyn Backend>, BackendError> {
    let execution = selection.kind;
    let optimized_execution = selection.optimized.is_some();
    let queued_owners = selection
        .optimized
        .as_ref()
        .is_some_and(|options| options.policy != OptimizedOwnerPolicy::Original);
    let streamed_spill = selection.optimized.as_ref().is_some_and(|options| {
        matches!(
            options.policy,
            OptimizedOwnerPolicy::StreamedSpill
                | OptimizedOwnerPolicy::RetainedScratch
                | OptimizedOwnerPolicy::ResidentOwners
                | OptimizedOwnerPolicy::AdaptiveSlots
        )
    });
    let retained_scratch = selection.optimized.as_ref().is_some_and(|options| {
        matches!(
            options.policy,
            OptimizedOwnerPolicy::RetainedScratch
                | OptimizedOwnerPolicy::ResidentOwners
                | OptimizedOwnerPolicy::AdaptiveSlots
        )
    });
    let adaptive_slots = selection
        .optimized
        .as_ref()
        .is_some_and(|options| options.policy == OptimizedOwnerPolicy::AdaptiveSlots);
    let resident_owners = selection.optimized.as_ref().is_some_and(|options| {
        matches!(
            options.policy,
            OptimizedOwnerPolicy::ResidentOwners | OptimizedOwnerPolicy::AdaptiveSlots
        )
    });
    let original_serve = selection.original.is_some();
    if config.context_tokens == 0
        || u64::from(config.context_tokens) > leleka_context::rope_scaling::MAX_CHARTER_CONTEXT
        || config.gpu_budget_bytes == 0
        || usize::try_from(config.gpu_budget_bytes).is_err()
        || i32::try_from(config.gpu_device_ordinal).is_err()
        || (config.kar_ple_source.is_some() && config.kar_ple_inherited.is_some())
    {
        return Err(invalid("invalid native resource configuration"));
    }
    // The serving context (cells, RoPE scaling) is fixed once per process before any CUDA owner exists.
    crate::serving::admit_context_tokens(config.context_tokens, config.gpu_budget_bytes).map_err(
        |e| BackendError {
            code: ErrorCode::InvalidRequest,
            message: format!("native context not servable: {e}"),
            retryable: false,
        },
    )?;
    let (tx, rx) = mpsc::sync_channel(QUEUE);
    let shared = Arc::new(Shared {
        ready: AtomicBool::new(false),
        shutdown: AtomicBool::new(false),
        active: Mutex::new(None),
    });
    let kar_configured = config.kar_ple_source.is_some() || config.kar_ple_inherited.is_some();
    let mtp_configured = config.mtp_source.is_some();
    let kar_experts_configured = config.kar_expert_source.is_some();
    // The Native handle a KAR-expert Load will publish: the base Native digest
    // mixed with the source identity (pure function of the operator config).
    let kar_expert_native_digest = config.kar_expert_source.as_ref().map(|source| {
        kar_expert_mode_digest(
            MODE_DIGEST,
            &crate::model_binding::kar_expert_source::config_identity_digest(source),
        )
    });
    let worker_shared = Arc::clone(&shared);
    let instance = INSTANCE.fetch_add(1, Ordering::Relaxed);
    thread::Builder::new()
        .name("leleka-cuda-owner".into())
        .spawn(move || {
            let _guard = OwnerGuard(Arc::clone(&worker_shared));
            owner(config, rx, &worker_shared, instance, observer, selection);
        })
        .map_err(|_| unavailable("native owner thread unavailable"))?;
    Ok(Box::new(Proxy {
        tx,
        shared,
        seen: RecentIds::default(),
        kar_configured,
        mtp_configured,
        kar_experts_configured,
        kar_expert_native_digest,
        execution,
        optimized_execution,
        queued_owners,
        streamed_spill,
        retained_scratch,
        resident_owners,
        adaptive_slots,
        original_serve,
    }))
}
