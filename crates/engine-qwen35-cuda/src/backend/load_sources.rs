//! Load phases that read the pinned sources: verify the shards, bind the artifact and the selected input providers.
use super::{
    BackendError, InferenceMode, InheritedKarArchive, InputBindingError, InputResultKar, KAR_MTP_PROFILE,
    KarExpertSource, LoadEnv, LoadPhase, ModelBinding, ModelPins, NativeBackendConfig, PolicyFlags, Qwen4ExpArtifact,
    RuntimeConfig, ServedArtifact, Tokenizer, VerifiedGgufFile, VerifiedSources, invalid, kar_mtp_requested,
    load_failure, selected_binding_failure, unsupported, unsupported_dynamic, verify_sources_parallel,
};
use leleka_model_format::gguf::kernel_set_refusal;
use leleka_model_format::qwen4exp::ProvisionalExpertSource;
use leleka_model_format::verify_stamp::VerifyPolicy;
use std::path::Path;

/// The two verified shards, plus what the capture variants of the optimized modes took from shard 0 and the
/// inherited KAR archive when it was verified at the same time.
pub(super) struct Opened {
    pub(super) shard0: VerifiedGgufFile,
    pub(super) shard1: VerifiedGgufFile,
    pub(super) capture: Option<ProvisionalExpertSource>,
    pub(super) kar: Option<InputResultKar>,
}

type Shard0 = Result<(VerifiedGgufFile, Option<ProvisionalExpertSource>), ()>;
type Binding = Result<ModelBinding, InputBindingError>;

// The Original path (no capture variants) verifies shard 0, shard 1 and the inherited archive at once;
// the capture variants of the optimized modes read shard 0 incrementally and keep the sequential order.
pub(super) fn open_sources(
    env: &LoadEnv<'_>,
    requested: &RuntimeConfig,
    flags: PolicyFlags,
) -> Result<Opened, BackendError> {
    require_ready_kernel_set(&env.config.shard0)?;
    let parallel_sources = !flags.resident_owners && !flags.streamed_spill;
    let archive_wanted = kar_mtp_requested(requested);
    let mut prefetched = parallel_sources.then(|| verify_sources_parallel(env.config, archive_wanted, &env.clock));
    let (shard0, capture) = open_shard0(env.config, prefetched.as_mut(), flags).map_err(shard0_refusal)?;
    crate::load_clock::lap("shard0_result");
    let shard1 = open_shard1(env.config, prefetched.as_mut()).map_err(shard1_refusal)?;
    crate::load_clock::lap("shard1_result");
    let kar = prefetched.and_then(|sources| sources.kar);
    Ok(Opened { shard0, shard1, capture, kar })
}

/// A model whose kernel set is not ready is refused before any of its files is hashed.
fn require_ready_kernel_set(shard0: &Path) -> Result<(), BackendError> {
    match kernel_set_refusal(shard0) {
        Some(refusal) => Err(load_failure(LoadPhase::Shard0, unsupported_dynamic(refusal))),
        None => Ok(()),
    }
}

fn shard0_refusal(_: ()) -> BackendError {
    load_failure(LoadPhase::Shard0, invalid("pinned shard 0 verification failed"))
}

fn shard1_refusal(_: ()) -> BackendError {
    load_failure(LoadPhase::Shard1, invalid("pinned shard 1 verification failed"))
}

/// The owned KAR file the capture observes (never KAR admission), when an inherited archive is configured.
fn capture_observation(config: &NativeBackendConfig) -> Option<&std::fs::File> {
    config.kar_ple_inherited.as_ref().map(InheritedKarArchive::expert_capture_observation)
}

fn open_shard0(config: &NativeBackendConfig, prefetched: Option<&mut VerifiedSources>, flags: PolicyFlags) -> Shard0 {
    if let Some(sources) = prefetched {
        let shard0 = std::mem::replace(&mut sources.shard0, Err(String::new()));
        return shard0.map(|shard| (shard, None)).map_err(|_| ());
    }
    if flags.resident_owners {
        return captured_shard0(config, true);
    }
    if flags.streamed_spill {
        return captured_shard0(config, false);
    }
    let pinned = ModelPins::of_shard0(&config.shard0).shard0;
    VerifiedGgufFile::open_with(&config.shard0, &pinned, &config.verification)
        .map(|shard| (shard, None))
        .map_err(|_| ())
}

// Borrow metadata only from the operator's actual owned sealed archive.
// Capture's provisional errors remain deferred to the old bank boundary;
// original whole SHA/index failure order still determines model validity.
fn captured_shard0(config: &NativeBackendConfig, incremental: bool) -> Shard0 {
    let (path, observation) = (&config.shard0, capture_observation(config));
    let pinned = ModelPins::of_shard0(path).shard0;
    let opened = if incremental {
        Qwen4ExpArtifact::open_shard0_with_expert_capture_incremental(path, &pinned, observation)
    } else {
        Qwen4ExpArtifact::open_shard0_with_expert_capture(path, &pinned, observation)
    };
    opened.map(|(shard, capture)| (shard, Some(capture))).map_err(|_| ())
}

fn open_shard1(config: &NativeBackendConfig, prefetched: Option<&mut VerifiedSources>) -> Result<VerifiedGgufFile, ()> {
    match prefetched {
        Some(sources) => std::mem::replace(&mut sources.shard1, Err(String::new())).map_err(|_| ()),
        None => {
            let pinned = ModelPins::of_shard0(&config.shard0).shard1;
            VerifiedGgufFile::open_with(&config.shard1, &pinned, &config.verification).map_err(|_| ())
        }
    }
}

/// The bound artifact with the tokenizer and the end-of-sequence id its metadata carries.
pub(super) struct Parts {
    pub(super) artifact: Qwen4ExpArtifact,
    pub(super) tokenizer: Tokenizer,
    pub(super) eos: u32,
}

pub(super) fn bind_artifact(shard0: VerifiedGgufFile, shard1: VerifiedGgufFile) -> Result<Parts, BackendError> {
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1)
        .map_err(|_| load_failure(LoadPhase::Artifact, invalid("pinned model binding failed")))?;
    let (tokenizer, eos) = tokenizer_of(&artifact)?;
    crate::load_clock::lap("artifact_bind_and_tokenizer");
    Ok(Parts { artifact, tokenizer, eos })
}

fn tokenizer_of(artifact: &Qwen4ExpArtifact) -> Result<(Tokenizer, u32), BackendError> {
    let metadata = artifact.tokenizer();
    let tokenizer = Tokenizer::from_vocabulary(
        &metadata.model,
        &metadata.pre,
        metadata.tokens.clone(),
        metadata.merges.clone(),
        metadata.token_types.clone(),
    )
    .map_err(|_| load_failure(LoadPhase::Tokenizer, invalid("verified tokenizer construction failed")))?;
    let eos = *metadata
        .special_ids
        .get("tokenizer.ggml.eos_token_id")
        .ok_or_else(|| load_failure(LoadPhase::Eos, invalid("verified EOS is absent")))?;
    Ok((tokenizer, eos))
}

// The Original-literal MTP drafter bank (mapped host image, page table, ring) is frozen at the trained
// 262144-cell geometry (`MTP_ORIGINAL_MAX_CELLS`); it is refused, not resized, past it.
pub(super) fn check_mtp_context(config: &NativeBackendConfig, requested: &RuntimeConfig) -> Result<(), BackendError> {
    if matches!(requested.inference_mode, InferenceMode::ExperimentalMtp { .. })
        && u64::from(config.context_tokens) > leleka_context::rope_scaling::TRAINED_CONTEXT
    {
        return Err(load_failure(
            LoadPhase::EffectiveMode,
            unsupported("the MTP drafter bank is frozen at the trained context"),
        ));
    }
    Ok(())
}

/// Bind the artifact to the providers the requested mode selects. A refusal of an absent operator source
/// is a plain `BackendError`; a failure inside the binding is mapped to the selected-binding failure.
pub(super) fn bind_selected(
    config: &NativeBackendConfig,
    requested: &RuntimeConfig,
    artifact: ServedArtifact,
    kar: Option<InputResultKar>,
) -> Result<ModelBinding, BackendError> {
    let bound = match &requested.inference_mode {
        InferenceMode::Native => ModelBinding::from_artifact(artifact),
        InferenceMode::ExperimentalKarPle { .. } => bind_kar_ple(config, artifact)?,
        InferenceMode::ExperimentalMtp { profile_id } => bind_mtp(config, profile_id, artifact, kar)?,
        _ => return Err(unsupported("experimental mode is not supported")),
    };
    let binding = bound.map_err(selected_binding_failure)?;
    crate::load_clock::lap("binding_kar_and_mtp_total");
    Ok(binding)
}

fn bind_kar_ple(config: &NativeBackendConfig, artifact: ServedArtifact) -> Result<Binding, BackendError> {
    if let Some(source) = config.kar_ple_inherited.as_ref() {
        return Ok(ModelBinding::from_artifact_with_inherited_kar_ple(artifact, source, &config.verification));
    }
    let (source, staging) =
        config.kar_ple_source.as_ref().ok_or_else(|| unsupported("KAR PLE operator source is absent"))?;
    Ok(ModelBinding::from_artifact_with_pinned_kar_ple(artifact, (source, staging), &config.verification))
}

fn bind_mtp(
    config: &NativeBackendConfig,
    profile_id: &str,
    artifact: ServedArtifact,
    kar: Option<InputResultKar>,
) -> Result<Binding, BackendError> {
    let (source, staging) = config.mtp_source.as_ref().ok_or_else(|| unsupported("MTP operator source is absent"))?;
    if profile_id != KAR_MTP_PROFILE {
        return Ok(ModelBinding::from_artifact_with_pinned_mtp(artifact, source, staging));
    }
    bind_kar_mtp(config, artifact, kar, (source.as_path(), staging.as_path()))
}

fn bind_kar_mtp(
    config: &NativeBackendConfig,
    artifact: ServedArtifact,
    kar: Option<InputResultKar>,
    (source, staging): (&Path, &Path),
) -> Result<Binding, BackendError> {
    if let Some(inherited) = config.kar_ple_inherited.as_ref() {
        return Ok(bind_inherited_kar_mtp(artifact, inherited, kar, (source, staging), &config.verification));
    }
    let (kar_source, kar_staging) =
        config.kar_ple_source.as_ref().ok_or_else(|| unsupported("KAR PLE operator source is absent"))?;
    Ok(ModelBinding::from_artifact_with_pinned_kar_mtp(
        artifact,
        (kar_source, kar_staging),
        (source, staging),
        &config.verification,
    ))
}

/// The archive verified at the same time as the shards when it was, otherwise verified by the binding itself.
fn bind_inherited_kar_mtp(
    artifact: ServedArtifact,
    inherited: &InheritedKarArchive,
    prefetched: Option<InputResultKar>,
    (source, staging): (&Path, &Path),
    verify: &VerifyPolicy,
) -> Binding {
    match prefetched {
        Some(verified) => verified.and_then(|verified| {
            ModelBinding::from_artifact_with_verified_kar_mtp(artifact, verified, source, staging)
        }),
        None => ModelBinding::from_artifact_with_inherited_kar_mtp(artifact, inherited, source, staging, verify),
    }
}

// Routed experts from a pinned KAR archive: verified whole (SHA-256 and
// every payload CRC), mapped completely, and bound before publication.
pub(super) fn admit_kar_experts(env: &LoadEnv<'_>, binding: ModelBinding) -> Result<ModelBinding, BackendError> {
    let Some(kar_config) = env.config.kar_expert_source.as_ref() else {
        return Ok(binding);
    };
    if env.optimized.is_some() {
        return Err(load_failure(
            LoadPhase::Selection,
            invalid("KAR expert source is exclusive with the optimized owners"),
        ));
    }
    let source = KarExpertSource::open(kar_config).map_err(kar_expert_admission_failure)?;
    binding.with_kar_expert_source(source).map_err(selected_binding_failure)
}

fn kar_expert_admission_failure(error: impl std::fmt::Debug) -> BackendError {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "leleka-load phase={:?} class={error:?}", LoadPhase::SelectedBinding);
    invalid("KAR expert source admission failed")
}
