//! Moved out of the parent module by STRA-338: impl GrMicroInput, impl GrMicroAttention, impl GrMicroDevice, fn save_micro_values, fn micro_driver_error, impl GrMicroAttentionBank ....

#[allow(unused_imports)]
use super::*;

impl GrMicroInput {
    pub(in crate::qwen_forward) fn validate_origin(
        &self,
        binding: &BindingIdentity,
        role: GrRole,
    ) -> Result<()> {
        if !self.binding.matches(binding) || self.role != role {
            return Err(Error::IdentityMismatch);
        }
        validate_streams(&self.streams)
    }
    pub(in crate::qwen_forward) fn identity(&self) -> TokenLayer {
        self.identity
    }
}
impl<'ctx> GrMicroAttention<'ctx> {
    pub(in crate::qwen_forward) fn into_parts(
        self,
    ) -> (GrMicroAttentionBank<'ctx>, Vec<DetachedGrRead>) {
        (self.bank, self.rows)
    }
}
impl<'ctx> GrMicroDevice<'ctx> {
    pub(in super::super) fn read(
        &mut self,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
    ) -> std::result::Result<leleka_cuda_driver::GrMicroValues, DriverError> {
        match self {
            Self::Legacy(owner) => owner.read(weights, epsilon),
            Self::Native(_) => Err(DriverError::InvalidDriverValue(
                "native shared workspace required",
            )),
        }
    }
    pub(in super::super) fn inject(
        &mut self,
        blocks: &[f32],
    ) -> std::result::Result<Box<[f32]>, DriverError> {
        match self {
            Self::Legacy(owner) => owner.inject(blocks),
            Self::Native(_) => Err(DriverError::InvalidDriverValue(
                "native shared workspace required",
            )),
        }
    }
    pub(in super::super) fn read_native(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        context: &Context<'_>,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
    ) -> Result<leleka_cuda_driver::GrMicroValues> {
        let mut workspace = cache
            .native_batch_workspace(binding, context)?
            .ok_or(Error::IdentityMismatch)?;
        match self {
            Self::Native(owner) => owner
                .read(weights, epsilon, &mut workspace)
                .map_err(micro_driver_error),
            Self::Legacy(_) => Err(Error::IdentityMismatch),
        }
    }
    pub(in super::super) fn inject_native(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        context: &Context<'_>,
        blocks: &[f32],
    ) -> Result<Box<[f32]>> {
        let mut workspace = cache
            .native_batch_workspace(binding, context)?
            .ok_or(Error::IdentityMismatch)?;
        match self {
            Self::Native(owner) => owner
                .inject(blocks, &mut workspace)
                .map_err(micro_driver_error),
            Self::Legacy(_) => Err(Error::IdentityMismatch),
        }
    }
    pub(in super::super) fn is_failed(&self) -> bool {
        match self {
            Self::Legacy(owner) => owner.is_failed(),
            Self::Native(owner) => owner.is_failed(),
        }
    }
    pub(in super::super) fn close(self) -> std::result::Result<(), DriverError> {
        match self {
            Self::Legacy(owner) => owner.close(),
            Self::Native(owner) => owner.close(),
        }
    }
}
pub(in super::super) fn save_micro_values(values: &[f32], count: usize) -> Result<Box<[f32]>> {
    validate_values(values, count)?;
    let mut saved = Vec::new();
    saved
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    saved.extend_from_slice(values);
    Ok(saved.into_boxed_slice())
}
pub(in super::super) fn micro_driver_error(error: DriverError) -> Error {
    crate::bringup_trace!("DBG micro_driver_error(gr_batch_chunk): {error:?}");
    match error {
        DriverError::NonFiniteMmqOutput(_) => Error::NonFinite,
        DriverError::InvalidDriverValue("GR micro input finite" | "GR micro block finite") => {
            Error::NonFinite
        }
        other => driver_error(other),
    }
}
impl GrMicroAttentionBank<'_> {
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_device()
    }
    pub(super) fn close_device(&mut self) -> Result<()> {
        if let Some(device) = self.device.take() {
            let result = device.close().map_err(micro_driver_error);
            if result.is_err() {
                self.failed.set(true);
            }
            result
        } else {
            Ok(())
        }
    }
}
impl Drop for GrMicroAttentionBank<'_> {
    fn drop(&mut self) {
        let _ = self.close_device();
    }
}
