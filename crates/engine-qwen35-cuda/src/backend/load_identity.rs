//! Load phases that fix the identity a Load publishes: the mode digest chain and the loaded-model handle.
use super::{
    BackendError, EvaluationExecution, InferenceMode, LOAD_CONFIG_VERSION, LoadEnv, LoadPhase, LoadedModel,
    ModelBinding, ModelDescriptor, OptimizedBackendConfig, Ordering, PolicyFlags, RuntimeConfig, Shared,
    adaptive_slots_execution_digest, execution_mode_digest, experimental_modes, invalid, kar_expert_mode_digest,
    load_failure, optimized_execution_digest, original_serve_execution_digest, queued_owners_execution_digest,
    read_ranked_expert_profile, resident_owners_execution_digest, retained_scratch_execution_digest,
    selected_bound_mode, streamed_spill_execution_digest, unavailable,
};

/// The model, the effective mode and the digest that identify what this Load publishes.
pub(super) struct Identity {
    pub(super) model: ModelDescriptor,
    pub(super) mode: InferenceMode,
    pub(super) digest: String,
}

/// What a Load announces about itself: the identity it publishes and the configuration the caller asked for; together
/// they make the `LoadedModel` the caller receives.
pub(super) struct Announcement<'a> {
    pub(super) identity: Identity,
    pub(super) requested: &'a RuntimeConfig,
}

/// The mode the binding really implements and the digest of everything that changes the model's outputs.
pub(super) fn effective_identity(
    env: &LoadEnv<'_>,
    binding: &ModelBinding,
    requested: &RuntimeConfig,
) -> Result<(InferenceMode, String), BackendError> {
    let (mode, digest) = selected_bound_mode(binding, &requested.inference_mode)
        .map_err(|e| load_failure(LoadPhase::EffectiveMode, e))?;
    Ok((mode, fold_mode_digest(env, binding, digest)))
}

fn fold_mode_digest(env: &LoadEnv<'_>, binding: &ModelBinding, digest: String) -> String {
    let digest = if env.execution == EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr {
        execution_mode_digest(&digest)
    } else {
        digest
    };
    // The KAR expert identity changes model outputs, so it changes the mode.
    let digest = match binding.kar_expert_source() {
        Some(source) => kar_expert_mode_digest(&digest, source.identity_digest()),
        None => digest,
    };
    // An experimental mode changes model outputs, so it changes the mode (all-off leaves the digest alone).
    let digest = experimental_modes::mode_digest(&digest, &env.config.experimental);
    if env.original.is_some() { original_serve_execution_digest(&digest) } else { digest }
}

pub(super) fn check_not_cancelled(shared: &Shared) -> Result<(), BackendError> {
    if shared.shutdown.load(Ordering::Acquire) {
        return Err(load_failure(LoadPhase::Cancellation, unavailable("native load cancelled")));
    }
    Ok(())
}

// Only a bounded, pinned metadata file is read here. Complete source SHA
// admission precedes Driver/Context allocation and cannot change on RPCs.
pub(super) fn read_profile(optimized: Option<&OptimizedBackendConfig>) -> Result<Option<Vec<u8>>, BackendError> {
    optimized
        .and_then(|options| options.ranked_profile.as_ref())
        .map(read_ranked_expert_profile)
        .transpose()
        .map_err(|e| load_failure(LoadPhase::Selection, e))
}

/// The digest of the optimized owner policy, folded over the digest of the bound mode.
pub(super) fn policy_digest(
    optimized: Option<&OptimizedBackendConfig>,
    flags: PolicyFlags,
    digest: String,
) -> Result<String, BackendError> {
    let Some(options) = optimized else {
        return Ok(digest);
    };
    let profile = options.ranked_profile.as_ref();
    if !flags.queued_owners {
        return Ok(optimized_execution_digest(&digest, profile.map(|source| source.sha256.as_str())));
    }
    let source =
        profile.ok_or_else(|| load_failure(LoadPhase::Selection, invalid("queued owners require ranked profile")))?;
    Ok(queued_family_digest(flags, &digest, &source.sha256))
}

fn queued_family_digest(flags: PolicyFlags, digest: &str, profile: &str) -> String {
    if flags.adaptive_slots {
        adaptive_slots_execution_digest(digest, profile)
    } else if flags.resident_owners {
        resident_owners_execution_digest(digest, profile)
    } else if flags.retained_scratch {
        retained_scratch_execution_digest(digest, profile)
    } else if flags.streamed_spill {
        streamed_spill_execution_digest(digest, profile)
    } else {
        queued_owners_execution_digest(digest, profile)
    }
}

/// The handle this Load publishes, checked against the request it answers.
pub(super) fn build_loaded(
    env: &LoadEnv<'_>,
    identity: Identity,
    requested: &RuntimeConfig,
) -> Result<LoadedModel, BackendError> {
    let loaded = LoadedModel {
        handle: format!("native-{}-{}-{}", std::process::id(), env.instance, env.serial),
        descriptor: identity.model,
        load_config_version: LOAD_CONFIG_VERSION,
        effective_mode: identity.mode,
        mode_identity_digest: identity.digest,
    };
    loaded
        .validate_for_load(&loaded.descriptor, requested)
        .map_err(|_| load_failure(LoadPhase::Identity, unavailable("native load identity failed")))?;
    Ok(loaded)
}
