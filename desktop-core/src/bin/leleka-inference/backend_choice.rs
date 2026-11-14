//! Choose and start the engine: the Original serve path, or one of the experimental owners.

use super::{
    Failure, NativeBackendConfig, Operator, OriginalServeChoice, OriginalServeMode, OriginalServeOptions, Qwen35Cuda,
    Qwen35CudaStart, RankedExpertProfileSource, Selection, evaluation_measurement, original_serve_choice, select_mode,
    spawn, spawn_backend_experimental_native_integer_iq3_windowed256_retained_gr,
    spawn_backend_experimental_optimized_windowed256, spawn_backend_experimental_optimized_windowed256_adaptive_slots,
    spawn_backend_experimental_optimized_windowed256_queued_owners,
    spawn_backend_experimental_optimized_windowed256_resident_owners,
    spawn_backend_experimental_optimized_windowed256_retained_scratch,
    spawn_backend_experimental_optimized_windowed256_streamed_spill,
    spawn_backend_observed_experimental_optimized_windowed256_adaptive_slots,
};
use leleka_backend_api::BackendError;
use leleka_runtime::backend::EvaluationObserver;

type Spawned = Result<Box<dyn leleka_backend_api::Backend>, BackendError>;
type OwnerSpawn = fn(NativeBackendConfig, RankedExpertProfileSource) -> Spawned;

const ADAPTIVE_SLOTS_PROFILE_FAULT: &str = "adaptive_slots_requires_ranked_expert_profile";

/// Resolve the serve mode and start the engine; the transport stays closed for model admission.
pub(super) fn start_backend(
    operator: Operator,
) -> Result<Box<dyn leleka_backend_api::Backend>, Failure> {
    let Operator {
        config,
        requested_mode,
        mut original_options,
        mut selection,
        ..
    } = operator;
    let observer = selection
        .public_output
        .take()
        .map(evaluation_measurement::observer_adaptive_slots)
        .transpose()?;
    let mode = select_mode(requested_mode, &selection, observer.is_some())?;
    original_options.mode = mode;
    let choice = original_serve_choice(mode, &config).map_err(|error| {
        // Fixed texts naming the missing assets or unsupported configuration; never operator paths.
        eprintln!("leleka-inference: {}", error.message);
        "original_serve_unavailable"
    })?;
    announce_preview(&choice, mode);
    spawn_choice(choice, config, original_options, selection, observer)?.map_err(|error| {
        eprintln!("leleka-inference: {}", error.message);
        "runtime_startup_failed".into()
    })
}

fn announce_preview(choice: &OriginalServeChoice, mode: OriginalServeMode) {
    if let OriginalServeChoice::Preview { reason } = choice
        && mode == OriginalServeMode::Auto
    {
        eprintln!("leleka-inference: backend=preview ({reason})");
    }
}

/// The outer error is a missing ranked profile; the inner one is the engine's own start-up failure.
fn spawn_choice(
    choice: OriginalServeChoice,
    config: NativeBackendConfig,
    original_options: OriginalServeOptions,
    selection: Selection,
    observer: Option<EvaluationObserver>,
) -> Result<Spawned, &'static str> {
    if matches!(choice, OriginalServeChoice::Original) {
        return Ok(spawn::<Qwen35Cuda>(Qwen35CudaStart::OriginalServe(
            config,
            original_options,
        )));
    }
    if let Some(observer) = observer {
        let profile = selection
            .ranked_profile
            .ok_or(ADAPTIVE_SLOTS_PROFILE_FAULT)?;
        return Ok(
            spawn_backend_observed_experimental_optimized_windowed256_adaptive_slots(
                config, profile, observer,
            ),
        );
    }
    if let Some((spawn_owner, fault)) = owner_spawner(&selection) {
        return Ok(spawn_owner(config, selection.ranked_profile.ok_or(fault)?));
    }
    Ok(spawn_plain(config, selection))
}

/// The owner variant the selection names, with the error text for its missing ranked profile.
fn owner_spawner(selection: &Selection) -> Option<(OwnerSpawn, &'static str)> {
    adaptive_resident_scratch_spawner(selection).or_else(|| spill_queued_spawner(selection))
}

fn adaptive_resident_scratch_spawner(selection: &Selection) -> Option<(OwnerSpawn, &'static str)> {
    let owners: [(bool, OwnerSpawn, &'static str); 3] = [
        (
            selection.adaptive_slots,
            spawn_backend_experimental_optimized_windowed256_adaptive_slots,
            ADAPTIVE_SLOTS_PROFILE_FAULT,
        ),
        (
            selection.resident_owners,
            spawn_backend_experimental_optimized_windowed256_resident_owners,
            "resident_owners_requires_ranked_expert_profile",
        ),
        (
            selection.retained_scratch,
            spawn_backend_experimental_optimized_windowed256_retained_scratch,
            "retained_scratch_requires_ranked_expert_profile",
        ),
    ];
    first_selected(owners)
}

fn spill_queued_spawner(selection: &Selection) -> Option<(OwnerSpawn, &'static str)> {
    let owners: [(bool, OwnerSpawn, &'static str); 2] = [
        (
            selection.streamed_spill,
            spawn_backend_experimental_optimized_windowed256_streamed_spill,
            "streamed_spill_requires_ranked_expert_profile",
        ),
        (
            selection.queued_owners,
            spawn_backend_experimental_optimized_windowed256_queued_owners,
            "queued_owners_require_ranked_expert_profile",
        ),
    ];
    first_selected(owners)
}

fn first_selected<const N: usize>(
    owners: [(bool, OwnerSpawn, &'static str); N],
) -> Option<(OwnerSpawn, &'static str)> {
    owners
        .into_iter()
        .find(|(selected, ..)| *selected)
        .map(|(_, spawn_owner, fault)| (spawn_owner, fault))
}

/// The optimized, the integer-windowed or the native engine.
fn spawn_plain(config: NativeBackendConfig, selection: Selection) -> Spawned {
    if selection.optimized {
        spawn_backend_experimental_optimized_windowed256(config, selection.ranked_profile)
    } else if selection.integer_windowed {
        spawn_backend_experimental_native_integer_iq3_windowed256_retained_gr(config)
    } else {
        spawn::<Qwen35Cuda>(Qwen35CudaStart::Native(config))
    }
}
