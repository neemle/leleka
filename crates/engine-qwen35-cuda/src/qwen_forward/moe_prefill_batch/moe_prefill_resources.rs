//! Persistent resources of the batched prefill MoE router and shared expert, and the products it hands to the caller.
//! Owns the allocation charge, context check and close of both; validates that every route row and window come from
//! the genuine FFN reads of the layer under the same binding, and that route ids and weights are valid.

use super::{
    BindingIdentity, Context, DeviceBuffer, EXPERTS, Error, GdnNativeFormat, GrRole, LayerId, MOE_BATCH_SCRATCH_BYTES,
    MOE_PREFILL_PERSISTENT_BYTES, MoeBf16Profile, MoeMicroProducts, MoePrefillBatch, MoePrefillResources,
    MoeWeightDescriptor, RESERVE, Result, RouteRow, SELECTED, TokenLayer, driver_error,
};

impl<'ctx> MoePrefillResources<'ctx> {
    pub(in crate::qwen_forward) fn new(context: &'ctx Context<'ctx>, profile: MoeBf16Profile) -> Result<Self> {
        admit(context, MOE_PREFILL_PERSISTENT_BYTES)?;
        let batch = context.moe_prefill_batch().map_err(driver_error)?;
        let scratch = match context.allocate(MOE_BATCH_SCRATCH_BYTES) {
            Ok(scratch) => scratch,
            Err(error) => {
                let _ = batch.close();
                return Err(driver_error(error));
            }
        };
        Ok(Self { context, batch: Some(batch), scratch: Some(scratch), profile })
    }
    pub(in crate::qwen_forward) fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if context.is_poisoned() || self.batch.as_ref().is_none_or(MoePrefillBatch::is_failed) || self.scratch.is_none()
        {
            return Err(Error::CudaExecution);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn allocated_bytes(&self) -> usize {
        self.batch.as_ref().map_or(0, MoePrefillBatch::allocated_bytes)
            + self.scratch.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        let mut failure = None;
        if let Some(scratch) = self.scratch.take()
            && let Err(error) = scratch.release()
        {
            failure.get_or_insert(driver_error(error));
        }
        if let Some(batch) = self.batch.take()
            && let Err(error) = batch.close()
        {
            failure.get_or_insert(driver_error(error));
        }
        failure.map_or(Ok(()), Err)
    }
}
impl Drop for MoePrefillResources<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

pub(super) fn admit(context: &Context<'_>, bytes: usize) -> Result<()> {
    if context
        .allocated_bytes()
        .checked_add(bytes)
        .and_then(|n| n.checked_add(RESERVE))
        .is_none_or(|n| n > context.budget_bytes())
    {
        return Err(Error::InputAllocation);
    }
    let required = bytes.checked_add(RESERVE).ok_or(Error::Overflow)?;
    if context.is_poisoned() || context.memory_info().map_err(driver_error)?.0 < required {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
pub(super) fn gate_up_format(key: MoeWeightDescriptor) -> Result<GdnNativeFormat> {
    match key.raw_kind {
        12 => Ok(GdnNativeFormat::Q4K),
        13 => Ok(GdnNativeFormat::Q5K),
        14 => Ok(GdnNativeFormat::Q6K),
        23 => Ok(GdnNativeFormat::Iq4Xs),
        8 => Ok(GdnNativeFormat::Q8_0),
        _ => Err(Error::InvalidDimension),
    }
}
pub(super) fn down_format(key: MoeWeightDescriptor) -> Result<GdnNativeFormat> {
    match key.raw_kind {
        8 => Ok(GdnNativeFormat::Q8_0),
        20 => Ok(GdnNativeFormat::Iq4Nl),
        _ => Err(Error::InvalidDimension),
    }
}

impl RouteRow {
    /// The consumer's origin fence: the row came from a genuine FFN read of `layer` under exactly this binding.
    pub(in crate::qwen_forward) fn validate_origin(&self, binding: &BindingIdentity, layer: LayerId) -> Result<()> {
        if !self.binding.matches(binding) || self.origin != GrRole::Ffn(layer.get()) || self.identity.layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
impl<'ctx> MoeMicroProducts<'ctx> {
    pub(in crate::qwen_forward) fn rows(&self) -> &[RouteRow] {
        &self.rows
    }
    /// The consumer's origin fence over the whole window: exactly these genuine FFN rows (`expected`, in order) of
    /// `layer`, all routed under exactly this binding.
    pub(in crate::qwen_forward) fn validate_window(
        &self,
        binding: &BindingIdentity,
        layer: LayerId,
        expected: &[TokenLayer],
    ) -> Result<()> {
        if self.rows.is_empty() || self.rows.len() != expected.len() {
            return Err(Error::IdentityMismatch);
        }
        for (row, identity) in self.rows.iter().zip(expected) {
            row.validate_origin(binding, layer)?;
            if row.identity != *identity {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn into_rows(mut self) -> (Vec<RouteRow>, Result<()>) {
        let rows = std::mem::take(&mut self.rows);
        let release = self.close_inner();
        (rows, release)
    }
    /// Shared expert output `[T][2560]` f32 and the shared scalar gate logits `[T]` f32.
    pub(in crate::qwen_forward) fn shared(&self) -> Result<(&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>)> {
        Ok((self.shared.as_ref().ok_or(Error::IdentityMismatch)?, self.sg.as_ref().ok_or(Error::IdentityMismatch)?))
    }
    /// The combined `[T][2560]` output when the optional combine ran.
    pub(in crate::qwen_forward) fn combined(&self) -> Option<&DeviceBuffer<'ctx>> {
        self.bo.as_ref()
    }
    pub(in crate::qwen_forward) fn release(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        let mut failure = None;
        for buffer in
            [self.shared.take(), self.sg.take(), self.bo.take(), self.route_weights.take()].into_iter().flatten()
        {
            if let Err(error) = buffer.release() {
                failure.get_or_insert(driver_error(error));
            }
        }
        failure.map_or(Ok(()), Err)
    }
}
impl Drop for MoeMicroProducts<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// The same checks `route_with` applies to a CUDA route, on raw values: ids in range and distinct, weights
/// finite, inside `[0, 1]` and non-increasing (equal weights are valid).
pub(in crate::qwen_forward) fn validate_route_row(ids: &[i32; SELECTED], weights: &[f32; SELECTED]) -> Result<()> {
    let mut seen = [false; EXPERTS];
    for index in 0..SELECTED {
        let slot = usize::try_from(ids[index]).map_err(|_| Error::InvalidExpert)?;
        if slot >= EXPERTS || std::mem::replace(&mut seen[slot], true) {
            return Err(Error::InvalidExpert);
        }
        if !weights[index].is_finite() {
            return Err(Error::NonFinite);
        }
        if !(0.0..=1.0).contains(&weights[index]) {
            return Err(Error::InvalidDimension);
        }
        if index > 0 && weights[index] > weights[index - 1] {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(())
}

pub(super) fn f32_bytes(values: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?).map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}
