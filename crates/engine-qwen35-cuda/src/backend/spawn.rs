//! The common owner-thread spawn of every backend (Original serve and preview alike). The preview factories
//! (Native and evaluation-only backends) live in `spawn_preview.rs`, behind the `preview-path` feature.
use leleka_memory::MemoryServices;

use super::{
    Arc, AtomicBool, Backend, BackendError, Command, ErrorCode, EvaluationExecution, EvaluationObserver, INSTANCE,
    MODE_DIGEST, Mutex, NativeBackendConfig, Ordering, OwnerExecution, OwnerGuard, OwnerThread, PolicyFlags, Proxy,
    QUEUE, RecentIds, ServingContext, Shared, SyncSender, invalid, kar_expert_mode_digest, mpsc, platform_activity,
    thread, unavailable,
};

/// The configuration limits every native spawn checks before any thread or CUDA owner exists, and the serving
/// context (cells, RoPE scaling) this backend serves: made here, once per backend, and handed down to every Load.
fn admit_native_resources(config: &NativeBackendConfig) -> Result<ServingContext, BackendError> {
    if config.context_tokens == 0
        || u64::from(config.context_tokens) > leleka_context::rope_scaling::MAX_CHARTER_CONTEXT
        || config.gpu_budget_bytes == 0
        || usize::try_from(config.gpu_budget_bytes).is_err()
        || i32::try_from(config.gpu_device_ordinal).is_err()
        || (config.kar_ple_source.is_some() && config.kar_ple_inherited.is_some())
    {
        return Err(invalid("invalid native resource configuration"));
    }
    crate::serving::admit_context_tokens(config.context_tokens, config.gpu_budget_bytes).map_err(|e| BackendError {
        code: ErrorCode::InvalidRequest,
        message: format!("native context not servable: {e}"),
        retryable: false,
    })
}

/// What the caller-side handle records about the configuration, taken before the config moves into the owner thread.
struct ProxyFacts {
    kar_configured: bool,
    mtp_configured: bool,
    kar_experts_configured: bool,
    kar_expert_native_digest: Option<String>,
    execution: EvaluationExecution,
    optimized_execution: bool,
    flags: PolicyFlags,
    original_serve: bool,
}

fn proxy_facts(config: &NativeBackendConfig, selection: &OwnerExecution) -> ProxyFacts {
    ProxyFacts {
        kar_configured: config.kar_ple_source.is_some() || config.kar_ple_inherited.is_some(),
        mtp_configured: config.mtp_source.is_some(),
        kar_experts_configured: config.kar_expert_source.is_some(),
        // The Native handle a KAR-expert Load will publish: the base Native digest
        // mixed with the source identity (pure function of the operator config).
        kar_expert_native_digest: config.kar_expert_source.as_ref().map(|source| {
            kar_expert_mode_digest(
                MODE_DIGEST,
                &crate::model_binding::kar_expert_source::config_identity_digest(source),
            )
        }),
        execution: selection.kind,
        optimized_execution: selection.optimized.is_some(),
        flags: PolicyFlags::of(selection.optimized.as_ref()),
        original_serve: selection.original.is_some(),
    }
}

impl ProxyFacts {
    fn into_proxy(self, tx: SyncSender<Command>, shared: Arc<Shared>, memory: MemoryServices) -> Proxy {
        Proxy {
            tx,
            shared,
            memory,
            seen: RecentIds::default(),
            kar_configured: self.kar_configured,
            mtp_configured: self.mtp_configured,
            kar_experts_configured: self.kar_experts_configured,
            kar_expert_native_digest: self.kar_expert_native_digest,
            execution: self.execution,
            optimized_execution: self.optimized_execution,
            queued_owners: self.flags.queued_owners,
            streamed_spill: self.flags.streamed_spill,
            retained_scratch: self.flags.retained_scratch,
            resident_owners: self.flags.resident_owners,
            adaptive_slots: self.flags.adaptive_slots,
            original_serve: self.original_serve,
        }
    }
}

pub(super) fn spawn_backend_configured(
    config: NativeBackendConfig,
    observer: Option<EvaluationObserver>,
    selection: OwnerExecution,
) -> Result<Box<dyn Backend>, BackendError> {
    let serving = admit_native_resources(&config)?;
    let (tx, rx) = mpsc::sync_channel(QUEUE);
    let shared = Arc::new(Shared {
        ready: AtomicBool::new(false),
        shutdown: AtomicBool::new(false),
        active: Mutex::new(None),
        activity: platform_activity(),
    });
    let facts = proxy_facts(&config, &selection);
    // The memory services of this engine: one governor, installed by the first Load, shared by every owner below.
    let memory = MemoryServices::new();
    let (worker_shared, proxy_memory) = (Arc::clone(&shared), memory.clone());
    let instance = INSTANCE.fetch_add(1, Ordering::Relaxed);
    let settings = Arc::new(crate::settings::Settings::from_environment());
    thread::Builder::new()
        .name("leleka-cuda-owner".into())
        .spawn(move || {
            let _guard = OwnerGuard(Arc::clone(&worker_shared));
            let shared = &*worker_shared;
            OwnerThread { selection, observer, commands: rx, config, serving, shared, instance, settings, memory }
                .run();
        })
        .map_err(|_| unavailable("native owner thread unavailable"))?;
    Ok(Box::new(facts.into_proxy(tx, shared, proxy_memory)))
}
