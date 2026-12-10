//! Host-device transfer helpers of the PLE path (f32 and u16 uploads, readback, driver error mapping) and the
//! preparation of the prompt PLE history on the device: seeding it from the prior, closing it after a prefill chunk.

use super::{
    Context, DenseWeightCache, DeviceBuffer, DriverError, Error, GrRole, InputReady, InputStage, ModelBinding,
    PlePrior, PleState, QwenStepTxn, Rc, Result, Stage, ple_upload, ple_values,
};

pub(super) fn ple_upload_f32<'ctx>(context: &'ctx Context<'_>, values: &[f32]) -> Result<DeviceBuffer<'ctx>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?).map_err(|_| Error::InputAllocation)?;
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    ple_upload(context, &bytes)
}
pub(super) fn ple_upload_u16<'ctx>(context: &'ctx Context<'_>, values: &[u16]) -> Result<DeviceBuffer<'ctx>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(values.len().checked_mul(2).ok_or(Error::Overflow)?).map_err(|_| Error::InputAllocation)?;
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    ple_upload(context, &bytes)
}
pub(super) fn ple_download(buffer: &DeviceBuffer<'_>, count: usize) -> Result<Box<[f32]>> {
    let size = count.checked_mul(4).ok_or(Error::Overflow)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(|_| Error::InputAllocation)?;
    bytes.resize(size, 0);
    buffer.copy_to(&mut bytes).map_err(ple_driver_error)?;
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    values.extend(bytes.as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)));
    ple_values(&values, count)?;
    Ok(values.into_boxed_slice())
}
pub(super) fn ple_driver_error(error: DriverError) -> Error {
    #[cfg(test)]
    eprintln!("PUBLIC CUDA raw adapter=input-ple error={error:?}");
    match error {
        DriverError::UnsupportedQwenOperation
        | DriverError::Disabled
        | DriverError::UnsupportedPlatform
        | DriverError::LibraryUnavailable => Error::Unsupported(Stage::Input),
        DriverError::BudgetExceeded | DriverError::HostAllocation => Error::InputAllocation,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        DriverError::InvalidQwenShape
        | DriverError::InvalidBf16ProjectionShape
        | DriverError::ShapeMismatch { .. }
        | DriverError::InvalidSize => Error::InvalidDimension,
        _ => Error::CudaExecution,
    }
}

// Original physical prompt source adapter. No fake per-row PleReady or final
// history assigned to earlier positions; the Root chunk journal commits the
// actual completed end state separately.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl InputStage {
    pub(in crate::qwen_forward) fn prepare_original_prompt_history<'ctx>(
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        context: &Context<'_>,
        txn: &super::super::session::original_prompt::OriginalPromptTxn<'_, '_>,
    ) -> Result<super::super::prompt_device_rows::PromptPleHistory<'ctx>> {
        txn.validate_phase(GrRole::Attention(1), false)?;
        let prior = txn.ple_prior()?;
        let context = cache.retained_context(binding, context)?;
        if !std::ptr::eq(context, txn.context()?) {
            return Err(Error::IdentityMismatch);
        }
        ple_values(&prior.0.history, binding.dims().ple_history())?;
        let device = context.original_ple_history(&prior.0.history).map_err(ple_driver_error)?;
        cache.validate(binding)?;
        Ok(super::super::prompt_device_rows::PromptPleHistory::from_prior(binding.identity(), prior, device))
    }
    pub(in crate::qwen_forward) fn finish_original_prompt_history(
        binding: &ModelBinding,
        txn: &super::super::session::original_prompt::OriginalPromptTxn<'_, '_>,
        prior: &PlePrior,
        completed: super::super::prompt_device_rows::PromptPleHistory<'_>,
    ) -> Result<()> {
        let next = Self::finish_prompt_device_history(binding, prior, completed)?;
        txn.stage_ple(prior, next)
    }
    pub(in super::super) fn prepare_prompt_device_source<'source, 'ctx>(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        input: &'source InputReady,
        txn: &QwenStepTxn<'_, '_>,
    ) -> Result<super::super::prompt_device_rows::PromptDeviceSource<'source, 'ctx>> {
        super::super::prompt_device_rows::PromptDeviceSource::from_current(binding, context, input, txn)
    }
    pub(in super::super) fn prepare_prompt_device_history<'ctx>(
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        context: &Context<'_>,
        prior: &PlePrior,
        txn: &QwenStepTxn<'_, '_>,
    ) -> Result<super::super::prompt_device_rows::PromptPleHistory<'ctx>> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_ple_prior(prior)?;
        let context = cache.retained_context(binding, context)?;
        if !std::ptr::eq(context, txn.cuda_context()?) {
            return Err(Error::IdentityMismatch);
        }
        ple_values(&prior.0.history, binding.dims().ple_history())?;
        let device = context.original_ple_history(&prior.0.history).map_err(ple_driver_error)?;
        cache.validate(binding)?;
        Ok(super::super::prompt_device_rows::PromptPleHistory::from_prior(binding.identity(), prior.clone(), device))
    }
    pub(in super::super) fn finish_prompt_device_history(
        binding: &ModelBinding,
        prior: &PlePrior,
        completed: super::super::prompt_device_rows::PromptPleHistory<'_>,
    ) -> Result<PlePrior> {
        let (actual_prior, count, history) = completed.into_completed(binding, prior)?;
        if count == 0 || count > 8192 || !actual_prior.same_state(prior) {
            return Err(Error::IdentityMismatch);
        }
        ple_values(&history, binding.dims().ple_history())?;
        Ok(PlePrior(Rc::new(PleState {
            binding: prior.0.binding.clone(),
            owner: prior.0.owner.clone(),
            next_position: prior.next_position().checked_add(count as u64).ok_or(Error::Overflow)?,
            history,
        })))
    }
}
