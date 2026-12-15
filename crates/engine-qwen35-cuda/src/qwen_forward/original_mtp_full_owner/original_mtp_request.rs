//! The load request of the Original MTP drafter (`OriginalMtpRequest`, with the Original defaults of window 32768 and
//! the INT8 window-ring draft state) and the mapping of plan, driver and engine failures onto `OriginalMtpLoadError`.
//! Also builds the load capture (device, expert count, cells of the primary QSA state) the plan is checked against.

use super::{
    Context, Error, ModelBinding, OriginalMtpCapture, OriginalMtpKvStartup, OriginalMtpLoadError,
    OriginalMtpLoadFailure, OriginalMtpPlanError, OriginalMtpRequest, Stage,
};

impl OriginalMtpRequest {
    /// Original defaults: window 32768 and the INT8 window-ring draft state.
    pub(in crate::qwen_forward) fn ring_int8(
        max_t: usize,
        prompt_capacity: usize,
        coupled: bool,
        resident_cells: u64,
    ) -> Self {
        Self {
            max_t,
            prompt_capacity,
            coupled,
            window: leleka_cuda_driver::MTP_ORIGINAL_WINDOW as i64,
            kv: OriginalMtpKvStartup::ring_int8(resident_cells),
        }
    }
}
impl From<Error> for OriginalMtpLoadError {
    fn from(error: Error) -> Self {
        Self { error, message: None }
    }
}
impl From<OriginalMtpLoadFailure> for OriginalMtpLoadError {
    fn from(failure: OriginalMtpLoadFailure) -> Self {
        let error = match failure.cause() {
            Some(leleka_cuda_driver::Error::BudgetExceeded | leleka_cuda_driver::Error::HostAllocation) => {
                Error::InputAllocation
            }
            Some(leleka_cuda_driver::Error::ContextMismatch) => Error::IdentityMismatch,
            Some(
                leleka_cuda_driver::Error::InvalidQwenShape
                | leleka_cuda_driver::Error::InvalidSize
                | leleka_cuda_driver::Error::ShapeMismatch { .. },
            ) => Error::InvalidDimension,
            Some(leleka_cuda_driver::Error::UnsupportedQwenOperation) => Error::Unsupported(Stage::Session),
            Some(_) => Error::CudaExecution,
            None => Error::InputRead,
        };
        Self { error, message: Some(failure.message().to_owned()) }
    }
}
pub(super) fn plan_error(error: OriginalMtpPlanError) -> OriginalMtpLoadError {
    let kind = match error {
        OriginalMtpPlanError::ClosedProfile(_) => Error::Unsupported(Stage::Session),
        OriginalMtpPlanError::Overflow => Error::Overflow,
        _ => Error::InvalidDimension,
    };
    OriginalMtpLoadError { error: kind, message: Some(error.message()) }
}

pub(super) fn capture_of(
    binding: &ModelBinding,
    context: &Context<'_>,
    request: &OriginalMtpRequest,
    vocabulary: usize,
) -> OriginalMtpCapture {
    OriginalMtpCapture {
        // `cudaGetDevice` at load, `g.n_expert`, `ss.k`, `max_cells` of the primary QSA state.
        device: context.device_ordinal(),
        shape: binding.serving().draft_shape(),
        n_expert: u64::from(binding.expert_count()),
        top_k: u64::from(binding.expert_used_count()),
        max_cells: u64::from(binding.input_constants().serving_context_cells()),
        max_t: request.max_t as u64,
        window: request.window,
        vocabulary: vocabulary as u64,
        kv: request.kv,
        coupled_requested: request.coupled,
    }
}
