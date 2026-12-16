//! Load admission: every refusal that needs no model byte, and the start of the memory governor.
use super::{
    BackendError, EvaluationExecution, InferenceMode, InheritedKarArchive, KAR_MTP_PROFILE, LoadEnv, LoadPhase,
    ModelDescriptor, ModelPins, NATIVE_MTP_PROFILE, NativeBackendConfig, RuntimeConfig, exhausted, experimental_error,
    experimental_modes, invalid, load_failure, original_serve, unsupported, validate_kar_selection, validate_load,
    validate_mtp_selection,
};
use crate::ple_source::gguf_ple_admitted;
use std::io::Write;

/// Refuse what cannot be served, before any model byte is read. Returns the experimental plan, if any,
/// that the Load probes once the CUDA context exists.
pub(super) fn admit_load(
    env: &LoadEnv<'_>,
    model: &ModelDescriptor,
    requested: &RuntimeConfig,
) -> Result<Option<experimental_modes::Plan>, BackendError> {
    validate_load(model, requested).map_err(|e| load_failure(LoadPhase::Config, e))?;
    if *model != ModelPins::of_shard0(&env.config.shard0).descriptor() {
        return Err(load_failure(
            LoadPhase::Config,
            unsupported("the model identity is not the one of the configured shards"),
        ));
    }
    refuse_kar_experts_with_mtp(env.config, requested)?;
    let plan = plan_experimental(env.config)?;
    let gguf_ple = gguf_ple_load(env, requested);
    check_original_gate(env, requested, plan.is_some(), gguf_ple)?;
    check_execution_gates(env, requested, gguf_ple)?;
    validate_selection(env.config, requested)?;
    check_memory_ceiling(env.config, requested)?;
    Ok(plan)
}

pub(super) fn kar_mtp_requested(requested: &RuntimeConfig) -> bool {
    matches!(&requested.inference_mode,
        InferenceMode::ExperimentalMtp { profile_id } if profile_id == KAR_MTP_PROFILE)
}

// Only the single-token step consults the KAR expert source. The MTP flow
// prefills prompt tiles and verifies draft windows through chunked/grouped
// MoE paths that read the GGUF experts, so combining them would build the
// KV cache from one expert set and decode from another. Refuse, not mix.
fn refuse_kar_experts_with_mtp(config: &NativeBackendConfig, requested: &RuntimeConfig) -> Result<(), BackendError> {
    if config.kar_expert_source.is_some() && matches!(requested.inference_mode, InferenceMode::ExperimentalMtp { .. }) {
        return Err(load_failure(LoadPhase::Selection, unsupported("KAR expert source does not support the MTP flow")));
    }
    Ok(())
}

// Experimental modes: validate the combination with the Original's selection rules and refuse cheaply,
// before any model byte is read, while nothing in the forward pass consumes them.
fn plan_experimental(config: &NativeBackendConfig) -> Result<Option<experimental_modes::Plan>, BackendError> {
    experimental_modes::plan(&config.experimental)
        .and_then(|plan| experimental_modes::ensure_consumed(&plan).map(|()| plan))
        .map_err(|e| load_failure(LoadPhase::Config, experimental_error(e)))
}

// The native-PLE MTP load is a valid Original-serve load where the GGUF shard is an admitted PLE source
// (`gguf_ple_admitted`), only with no KAR source configured
fn gguf_ple_load(env: &LoadEnv<'_>, requested: &RuntimeConfig) -> bool {
    matches!(&requested.inference_mode,
            InferenceMode::ExperimentalMtp { profile_id } if profile_id == NATIVE_MTP_PROFILE)
        && gguf_ple_admitted(env.settings, env.serving.kernel_set)
        && env.config.kar_ple_source.is_none()
        && env.config.kar_ple_inherited.is_none()
}

fn check_original_gate(
    env: &LoadEnv<'_>,
    requested: &RuntimeConfig,
    has_plan: bool,
    gguf_ple: bool,
) -> Result<(), BackendError> {
    if env.original.is_none() {
        return Ok(());
    }
    let refused = env.observer.is_some()
        || env.optimized.is_some()
        || env.config.kar_expert_source.is_some()
        || has_plan
        || !(gguf_ple || kar_mtp_requested(requested));
    if !refused {
        return Ok(());
    }
    log_original_refusal(env, requested, has_plan);
    Err(load_failure(
        LoadPhase::Selection,
        invalid(
            "Original serve requires explicit KAR PLE MTP Load without observer, optimized owners, \
             a KAR expert source or an experimental mode",
        ),
    ))
}

// booleans only (no model or request data): which of the gate's conditions refused the load
fn log_original_refusal(env: &LoadEnv<'_>, requested: &RuntimeConfig, has_plan: bool) {
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-load detail: observer={} optimized={} kar_expert={} experimental={} gguf_env={} \
         kar_source={} mode={}",
        env.observer.is_some(),
        env.optimized.is_some(),
        env.config.kar_expert_source.is_some(),
        has_plan,
        env.settings.serve.gguf_ple,
        env.config.kar_ple_source.is_some() || env.config.kar_ple_inherited.is_some(),
        match &requested.inference_mode {
            InferenceMode::ExperimentalMtp { profile_id } => profile_id.as_str(),
            _ => "other",
        }
    );
}

/// The evaluation executions each demand an explicit KAR PLE MTP Load (and, for most, an observer).
fn check_execution_gates(env: &LoadEnv<'_>, requested: &RuntimeConfig, gguf_ple: bool) -> Result<(), BackendError> {
    let kar_mtp = kar_mtp_requested(requested);
    match execution_gate_message(env.execution, kar_mtp, env.observer.is_some(), gguf_ple) {
        Some(message) => Err(load_failure(LoadPhase::Selection, invalid(message))),
        None => Ok(()),
    }
}

/// The refusal an execution gets for the Load it was asked to serve, if any.
pub(super) fn execution_gate_message(
    execution: EvaluationExecution,
    kar_mtp: bool,
    observed: bool,
    gguf_ple: bool,
) -> Option<&'static str> {
    match execution {
        EvaluationExecution::ExperimentalResidentMmq
        | EvaluationExecution::ExperimentalNativeResidentMmq
        | EvaluationExecution::ExperimentalNativeIntegerIq3Mmq
            if !kar_mtp || !observed =>
        {
            Some("resident MMQ evaluation requires explicit KAR PLE MTP Load")
        }
        EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr if !gguf_ple && !kar_mtp => {
            Some("IQ3 windowed256 retained GR experiment requires explicit KAR PLE MTP Load")
        }
        EvaluationExecution::ExperimentalWindowed256RetainedGr if !kar_mtp || !observed => {
            Some("windowed256 retained GR evaluation requires explicit KAR PLE MTP Load")
        }
        _ => None,
    }
}

fn validate_selection(config: &NativeBackendConfig, requested: &RuntimeConfig) -> Result<(), BackendError> {
    let kar_present = config.kar_ple_source.is_some() || config.kar_ple_inherited.is_some();
    validate_kar_selection(requested, kar_present).map_err(|e| load_failure(LoadPhase::Selection, e))?;
    validate_mtp_selection(requested, config.mtp_source.is_some()).map_err(|e| load_failure(LoadPhase::Selection, e))
}

fn check_memory_ceiling(config: &NativeBackendConfig, requested: &RuntimeConfig) -> Result<(), BackendError> {
    if requested.gpu_memory_limit_bytes.is_some_and(|limit| limit < config.gpu_budget_bytes) {
        return Err(load_failure(
            LoadPhase::Config,
            exhausted("requested memory ceiling is below native owner budget"),
        ));
    }
    Ok(())
}

/// What the memory governor hands back at startup; nothing off the CUDA platforms.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) type Governed = Option<leleka_memory::Governor>;
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
pub(super) type Governed = ();

// The memory budget, before a single model byte is read: refuse with numbers when the fixed footprint does not fit,
// otherwise size the caches from what is left and keep the sealed KAR memfd resident.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn start_governor(env: &LoadEnv<'_>) -> Result<Governed, BackendError> {
    let Some(options) = env.original else {
        return Ok(None);
    };
    let fail = |e| load_failure(LoadPhase::Config, e);
    let args = governor_args(env, options);
    let governor = crate::memory_governor::startup(env.memory, &args, env.settings).map_err(fail)?;
    if let Some(archive) = env.config.kar_ple_inherited.as_ref() {
        crate::memory_governor::guard_archive(&governor, archive).map_err(fail)?;
    }
    Ok(Some(governor))
}
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
pub(super) fn start_governor(_: &LoadEnv<'_>) -> Result<Governed, BackendError> {
    Ok(())
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn governor_args(
    env: &LoadEnv<'_>,
    options: &original_serve::OriginalServeOptions,
) -> crate::memory_governor::StartArgs {
    let config = env.config;
    let inherited = config.kar_ple_inherited.as_ref();
    let weights = weight_bank(env);
    crate::memory_governor::StartArgs {
        geometry: env.serving.geometry,
        kv_resident: options.kv_resident.unwrap_or(leleka_cuda_driver::KV_RESIDENT_DEFAULT_CELLS),
        qsa_layers: env.serving.kernel_set.geometry.dims().qsa_layers(),
        gpu_budget_bytes: config.gpu_budget_bytes,
        kar_file_backed: inherited.map(InheritedKarArchive::file_backed),
        kar_sparse_bytes: inherited
            .and_then(InheritedKarArchive::sparse_extents)
            .map(|spans| leleka_memory::lock::spans_bytes(&spans)),
        // A bank converted from expert weight files is anonymous memory: planned as a resident copy, not a mapping.
        expert_source_mapped: options.expert_source == original_serve::ExpertSource::Mapped
            && !weights.is_some_and(|bank| bank.anonymous),
        expert_bank_bytes: weights.map_or_else(|| served_bank_bytes(env), |bank| bank.bytes),
        prefix: options.prefix_cache.as_ref().map(|p| p.budget_bytes),
        prompt_cache: options.prompt_cache,
    }
}

/// The bank the operator's expert weight files make; `None` without them. A request that cannot be read is refused at
/// binding, so the plan falls back to the GGUF bank for it here.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn weight_bank(env: &LoadEnv<'_>) -> Option<crate::model_binding::expert_weights::PlannedBank> {
    let request = crate::model_binding::expert_weights::request(env.settings).ok()??;
    let trunk = env.serving.kernel_set.geometry.trunk_layers;
    request.planned_bank(served_bank_bytes(env), trunk).ok()
}

/// The routed-expert bank of the model this load serves, as the header of its shard 0 declares it.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn served_bank_bytes(env: &LoadEnv<'_>) -> u64 {
    let trunk = env.serving.kernel_set.geometry.trunk_layers;
    leleka_model_format::qwen4exp::routed_expert_bytes(&env.config.shard0, trunk).unwrap_or(0)
}
