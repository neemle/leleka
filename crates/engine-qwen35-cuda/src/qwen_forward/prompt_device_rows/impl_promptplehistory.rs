//! Moved out of the parent module by STRA-338: impl PromptPleHistory, fn micro_driver_error.

#[allow(unused_imports)]
use super::*;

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
