//! Admission checks of loads, handles and generation requests.
use super::{
    BackendError, Duration, GenerationRequest, InferenceMode, KAR_LOAD_REPLY_TIMEOUT, KAR_MTP_PROFILE, KAR_PROFILE,
    LOAD_CONFIG_VERSION, LoadedModel, MODE_DIGEST, ModelDescriptor, NATIVE_MTP_PROFILE, OUTPUT_LIMIT, PROMPT_LIMIT,
    REPLY_TIMEOUT, RuntimeConfig, invalid, pinned_model_descriptors, request_sampler, unsupported,
};

pub(super) fn validate_load(model: &ModelDescriptor, config: &RuntimeConfig) -> Result<(), BackendError> {
    config.validate().map_err(|_| invalid("invalid load configuration"))?;
    if !pinned_model_descriptors().contains(model) {
        return Err(unsupported("unsupported pinned model identity"));
    }
    match &config.inference_mode {
        InferenceMode::Native => {}
        InferenceMode::ExperimentalKarPle { profile_id } if profile_id == KAR_PROFILE => {}
        InferenceMode::ExperimentalMtp { profile_id }
            if profile_id == NATIVE_MTP_PROFILE || profile_id == KAR_MTP_PROFILE => {}
        _ => return Err(unsupported("experimental mode is not supported")),
    }
    Ok(())
}
pub(super) fn load_reply_timeout(mode: &InferenceMode, kar_experts_configured: bool) -> Duration {
    if requires_kar(mode) || kar_experts_configured || matches!(mode, InferenceMode::ExperimentalMtp { .. }) {
        KAR_LOAD_REPLY_TIMEOUT
    } else {
        REPLY_TIMEOUT
    }
}
pub(super) fn validate_kar_selection(config: &RuntimeConfig, source_present: bool) -> Result<(), BackendError> {
    if requires_kar(&config.inference_mode) && !source_present {
        return Err(unsupported("KAR PLE operator source is absent"));
    }
    Ok(())
}

pub(super) fn requires_kar(mode: &InferenceMode) -> bool {
    matches!(mode, InferenceMode::ExperimentalKarPle { .. })
        || matches!(mode, InferenceMode::ExperimentalMtp { profile_id } if profile_id == KAR_MTP_PROFILE)
}
pub(super) fn validate_mtp_selection(config: &RuntimeConfig, present: bool) -> Result<(), BackendError> {
    if matches!(config.inference_mode, InferenceMode::ExperimentalMtp { .. }) && !present {
        return Err(unsupported("MTP operator source is absent"));
    }
    Ok(())
}
pub(super) fn validate_handle(model: &LoadedModel, kar_expert_native_digest: Option<&str>) -> Result<(), BackendError> {
    if model.handle.is_empty()
        || model.handle.len() > 128
        || model.handle.chars().any(char::is_control)
        || !pinned_model_descriptors().contains(&model.descriptor)
        || model.load_config_version != LOAD_CONFIG_VERSION
        || !mode_identity_valid(model, kar_expert_native_digest)
    {
        return Err(invalid("invalid loaded model identity"));
    }
    Ok(())
}

fn mode_identity_valid(model: &LoadedModel, kar_expert_native_digest: Option<&str>) -> bool {
    match &model.effective_mode {
        // With a KAR expert source the Native handle carries the source
        // identity; it must equal the digest this owner would publish.
        InferenceMode::Native => model.mode_identity_digest == kar_expert_native_digest.unwrap_or(MODE_DIGEST),
        InferenceMode::ExperimentalKarPle { profile_id } => profile_id == KAR_PROFILE && sha256_digest(model),
        InferenceMode::ExperimentalMtp { profile_id } => {
            (profile_id == NATIVE_MTP_PROFILE || profile_id == KAR_MTP_PROFILE) && sha256_digest(model)
        }
        _ => false,
    }
}

fn sha256_digest(model: &LoadedModel) -> bool {
    model
        .mode_identity_digest
        .strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)))
}

pub(super) fn validate_request(request: &GenerationRequest) -> Result<(), BackendError> {
    if request.request_id.is_empty()
        || request.request_id.len() > 128
        || request.request_id.chars().any(char::is_control)
        || request.prompt.len() > PROMPT_LIMIT
        || request.max_output_tokens == 0
        || request.max_output_tokens > OUTPUT_LIMIT
        || request_sampler(request, 1).is_err()
    {
        return Err(invalid("unsupported generation request"));
    }
    Ok(())
}
