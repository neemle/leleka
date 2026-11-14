//! PromptPleHistory: the device copy of the PLE history a prefill chunk advances, seeded from the session's prior and
//! returned as the completed history; plus the transfer helper and GR driver error mapping of the PLE micro path.

use super::{
    BindingIdentity, Context, Error, ModelBinding, OriginalPleHistory, OriginalPromptDevice, PlePrior,
    PromptPleHistory, PromptWeights, Result,
};
use leleka_cuda_driver::NativeBatchWorkspace;

impl<'ctx> PromptPleHistory<'ctx> {
    pub(in super::super) fn from_prior(
        binding: BindingIdentity,
        prior: PlePrior,
        device: OriginalPleHistory<'ctx>,
    ) -> Self {
        Self { binding, prior, device, completed_rows: None }
    }
    pub(in super::super) fn into_completed(
        self,
        binding: &ModelBinding,
        prior: &PlePrior,
    ) -> Result<(PlePrior, usize, Box<[f32]>)> {
        if !self.binding.matches(&binding.identity()) || !self.prior.same_state(prior) {
            return Err(Error::IdentityMismatch);
        }
        let count = self.completed_rows.ok_or(Error::IdentityMismatch)?;
        let result = self.device.final_values().map_err(micro_driver_error);
        let close = self.device.close().map_err(micro_driver_error);
        let values = match result {
            Err(e) => return Err(e),
            Ok(v) => {
                close?;
                v
            }
        };
        Ok((self.prior, count, values))
    }
    pub(in crate::qwen_forward) fn close(self) -> Result<()> {
        self.device.close().map_err(micro_driver_error)
    }
}

// Same closed GR transport classification; numeric flags remain NonFinite.
pub(super) fn micro_driver_error(error: leleka_cuda_driver::Error) -> Error {
    use leleka_cuda_driver::Error as E;
    crate::bringup_trace!("DBG micro_driver_error(prompt_device_rows): {error:?}");
    match error {
        E::NonFiniteMmqOutput(_) => Error::NonFinite,
        E::UnsupportedQwenOperation | E::Disabled | E::UnsupportedPlatform | E::LibraryUnavailable => {
            Error::Unsupported(super::super::contract::Stage::Gr)
        }
        E::BudgetExceeded | E::HostAllocation => Error::InputAllocation,
        E::ContextMismatch => Error::IdentityMismatch,
        E::InvalidQwenShape | E::InvalidBf16ProjectionShape | E::ShapeMismatch { .. } | E::InvalidSize => {
            Error::InvalidDimension
        }
        _ => Error::CudaExecution,
    }
}

/// One producer transfer under the cache's native batch workspace. `span` (a profiling guard, or `()`) ends as soon as
/// the transfer has returned; a producer that failed then marks the transport failed, before the transfer's own result
/// is handed back.
pub(super) fn run_transfer<'ctx, T>(
    weights: PromptWeights<'_, 'ctx>,
    context: &Context<'_>,
    producer: &mut OriginalPromptDevice<'ctx>,
    span: impl Sized,
    transfer: impl FnOnce(&mut OriginalPromptDevice<'ctx>, &mut NativeBatchWorkspace<'ctx>) -> Result<T>,
) -> Result<T> {
    let PromptWeights { binding, dense: cache } = weights;
    let result = (|| {
        let mut workspace = cache.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
        transfer(&mut *producer, &mut workspace)
    })();
    drop(span);
    if producer.is_failed() {
        cache.transport_failure_flag(binding, context)?.set(true)
    }
    result
}
