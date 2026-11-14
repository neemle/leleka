//! Load-time probes of the experimental and KAR level-decode PTX.
use super::{BackendError, ExperimentalConfig, experimental_modes, invalid, unavailable, unsupported};

pub(super) fn experimental_error(error: experimental_modes::ExperimentalError) -> BackendError {
    match error {
        experimental_modes::ExperimentalError::Invalid(message) => invalid(message),
        experimental_modes::ExperimentalError::Unsupported(message) => unsupported(message),
    }
}
#[cfg(feature = "preview-path")]
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(super) fn probe_experimental(
    context: &leleka_cuda_driver::Context<'_>,
    config: &ExperimentalConfig,
    plan: &experimental_modes::Plan,
) -> Result<(), BackendError> {
    use leleka_cuda_driver::experimental::ExperimentalError;
    for program in &plan.programs {
        leleka_cuda_driver::experimental_gpu::Experimental::open(context, *program, &config.opt_in)
            .and_then(|opened| opened.close())
            .map_err(|error| match error {
                ExperimentalError::Unpinned(_) => unsupported("experimental PTX is not pinned"),
                ExperimentalError::NotEnabled(_) | ExperimentalError::Invalid(_) => {
                    invalid("experimental program is not enabled for this configuration")
                }
                ExperimentalError::Driver(_) => unavailable("experimental program failed to load"),
            })?;
    }
    Ok(())
}
#[cfg(feature = "preview-path")]
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")))]
pub(super) fn probe_experimental(
    _: &leleka_cuda_driver::Context<'_>,
    _: &ExperimentalConfig,
    _: &experimental_modes::Plan,
) -> Result<(), BackendError> {
    Err(unsupported("experimental modes require Linux CUDA"))
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(super) fn probe_kar_level_decode(context: &leleka_cuda_driver::Context<'_>) -> Result<(), BackendError> {
    leleka_cuda_driver::kar_decode_levels_gpu::KarDecodeLevels::open(context).map(|_| ()).map_err(|error| match error {
        leleka_cuda_driver::kar_decode_levels::KarDecodeError::Unpinned => {
            unsupported("KAR level-decode PTX is not pinned")
        }
        _ => unavailable("KAR level-decode program failed to load"),
    })
}
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")))]
pub(super) fn probe_kar_level_decode(_: &leleka_cuda_driver::Context<'_>) -> Result<(), BackendError> {
    Err(unsupported("KAR expert source requires Linux CUDA"))
}
