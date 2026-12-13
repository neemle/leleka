//! The first half of a Load, before any CUDA object exists: sources, binding, identity, the expert bank.
use super::{
    BackendError, Identity, InputBindingError, LoadEnv, LoadPhase, ModelBinding, ModelDescriptor, PolicyFlags,
    RuntimeConfig, ServedArtifact, Tokenizer, admit_kar_experts, bind_artifact, bind_selected, check_mtp_context,
    check_not_cancelled, effective_identity, exhausted, invalid, load_failure, open_sources, original_serve,
    policy_digest, read_profile, unavailable,
};
use crate::model_binding::expert_weights;
use leleka_model_format::qwen4exp::{ProvisionalExpertSource, Qwen4ExpArtifact};

/// The host-side result of binding: what the CUDA half and the serve loop work on.
pub(super) struct Bound {
    pub(super) binding: ModelBinding,
    pub(super) tokenizer: Tokenizer,
    pub(super) eos: u32,
    /// The pinned ranked expert profile, read once, for the optimized owners.
    pub(super) ranked_profile: Option<Vec<u8>>,
    pub(super) flags: PolicyFlags,
}

pub(super) fn bind_model(
    env: &LoadEnv<'_>,
    requested: &RuntimeConfig,
    model: ModelDescriptor,
) -> Result<(Bound, Identity), BackendError> {
    let flags = PolicyFlags::of(env.optimized);
    let (mut bound, capture) = bind_providers(env, requested, flags)?;
    let (mode, digest) = effective_identity(env, &bound.binding, requested)?;
    check_not_cancelled(env.shared)?;
    bound.ranked_profile = read_profile(env.optimized)?;
    let digest = policy_digest(env.optimized, flags, digest)?;
    adopt_bank(env, &mut bound.binding, capture, flags)?;
    Ok((bound, Identity { model, mode, digest }))
}

/// Verify the sources, bind the artifact to the selected providers and admit the KAR expert source.
fn bind_providers(
    env: &LoadEnv<'_>,
    requested: &RuntimeConfig,
    flags: PolicyFlags,
) -> Result<(Bound, Option<ProvisionalExpertSource>), BackendError> {
    let opened = open_sources(env, requested, flags)?;
    let mut parts = bind_artifact(opened.shard0, opened.shard1)?;
    attach_expert_weights(env, &mut parts.artifact)?;
    check_mtp_context(env.config, requested)?;
    let served = ServedArtifact::new(parts.artifact, env.serving, std::sync::Arc::clone(env.settings));
    let selected = bind_selected(env.config, requested, served, opened.kar)?;
    let binding = admit_kar_experts(env, selected)?;
    let bound = Bound { binding, tokenizer: parts.tokenizer, eos: parts.eos, ranked_profile: None, flags };
    Ok((bound, opened.capture))
}

/// The operator's expert weight files replace the GGUF experts before any descriptor of the artifact is handed out.
/// They are served from anonymous memory, so the bank must be mapped (a RAM copy would hold the experts twice), and the
/// optimized owners, whose compiled owners know the GGUF formats only, are refused.
fn attach_expert_weights(env: &LoadEnv<'_>, artifact: &mut Qwen4ExpArtifact) -> Result<(), BackendError> {
    let refused = |why: String| {
        eprintln!("leleka-serve: expert weight files refused: {why}");
        load_failure(LoadPhase::SelectedBinding, invalid("expert weight files refused"))
    };
    let Some(request) = expert_weights::request(env.settings).map_err(refused)? else {
        return Ok(());
    };
    let mapped = env.original.is_some_and(|options| options.expert_source == original_serve::ExpertSource::Mapped);
    if env.optimized.is_some() || !mapped {
        return Err(refused("they need the Original serve path with --expert-source mapped".to_owned()));
    }
    request.attach(artifact, env.serving.kernel_set.geometry.trunk_layers).map_err(refused)?;
    crate::load_clock::lap("expert_weight_bank");
    Ok(())
}

// Only this fresh unpublished selected binding can gain the raw RAM bank.
// Complete GGUF/KAR/MTP admission already finished; no sessions or Ready exist.
// The Original serve stack reads the same bank (CPU window tier, prompt arena); without it the stack's
// arena fails with InputRead at Load. The operator picks the RAM copy (server) or the mappings (laptop).
fn adopt_bank(
    env: &LoadEnv<'_>,
    binding: &mut ModelBinding,
    capture: Option<ProvisionalExpertSource>,
    flags: PolicyFlags,
) -> Result<(), BackendError> {
    if env.optimized.is_none() && env.original.is_none() {
        return Ok(());
    }
    let bank_stage = crate::memory_governor::begin(env.memory, "expert bank (resident copy or mappings)", None);
    admit_expert_bank(env, binding, capture, flags)?;
    crate::memory_governor::end(bank_stage, None);
    drop_shard_page_cache(env);
    crate::load_clock::lap("expert_bank_admission");
    settle_huge_pages();
    check_not_cancelled(env.shared)
}

fn admit_expert_bank(
    env: &LoadEnv<'_>,
    binding: &mut ModelBinding,
    capture: Option<ProvisionalExpertSource>,
    flags: PolicyFlags,
) -> Result<(), BackendError> {
    let mapped = env.original.is_some_and(|options| options.expert_source == original_serve::ExpertSource::Mapped);
    let adopted = if flags.streamed_spill {
        binding.adopt_resident_expert_capture(
            capture
                .ok_or_else(|| load_failure(LoadPhase::SelectedBinding, invalid("streamed expert capture absent")))?,
        )
    } else if mapped {
        binding.load_mapped_expert_source()
    } else {
        binding.load_resident_expert_source()
    };
    adopted.map_err(|error| load_failure(LoadPhase::SelectedBinding, expert_bank_refusal(error)))?;
    Ok(())
}

fn expert_bank_refusal(error: InputBindingError) -> BackendError {
    match error {
        InputBindingError::Allocation => exhausted("resident expert RAM unavailable"),
        InputBindingError::Read => unavailable("resident expert source read failed"),
        _ => invalid("resident expert source admission failed"),
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn drop_shard_page_cache(env: &LoadEnv<'_>) {
    if env.original.is_some_and(|options| options.expert_source == original_serve::ExpertSource::Resident) {
        crate::memory_governor::drop_file_cache(
            env.memory,
            &[env.config.shard0.as_path(), env.config.shard1.as_path()],
        );
    }
}
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn drop_shard_page_cache(_: &LoadEnv<'_>) {}

// LELEKA_HUGEPAGES (opt-in): coverage of the bank copies and a collapse of the ranges that fell back, now that the
// shard page cache is gone and before the banks are page-locked.
fn settle_huge_pages() {
    if let Some(report) = leleka_model_format::huge_pages::settle() {
        eprintln!("{report}");
        crate::load_clock::lap("expert_bank_huge_pages");
    }
}
