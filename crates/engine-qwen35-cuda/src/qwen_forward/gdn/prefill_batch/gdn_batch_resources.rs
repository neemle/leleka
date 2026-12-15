//! The persistent owner of the batched GDN prefill program: closed driver program, dequantization scratch and the
//! per-call buffers, charged once per context before the routed prefix plan is admitted.
//! Buffers grow to a prompt's token count; closing releases scratch, program and buffers (also on Drop).
use crate::qwen_forward::gdn::shape_of;

use super::{
    BATCH_RESERVE, Bf16Profile, Buffers, Context, DeviceBuffer, EAGER_TOKENS, Error, GDN_BATCH_MAX_TOKENS,
    GdnBatchResources, GdnMatrixKind, GdnNativeFormat, GdnPrefillBatch, GdnShape, Result, Stage, alpha_beta,
    batch_scratch_bytes, driver_error,
};

impl<'ctx> GdnBatchResources<'ctx> {
    pub(in crate::qwen_forward) fn new(context: &'ctx Context<'ctx>, profile: Bf16Profile) -> Result<Self> {
        Self::new_capacity(context, profile, EAGER_TOKENS, GDN_BATCH_MAX_TOKENS)
    }
    pub(in crate::qwen_forward) fn new_for_prompt(
        context: &'ctx Context<'ctx>,
        profile: Bf16Profile,
        capacity: usize,
    ) -> Result<Self> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidDimension);
        }
        Self::new_capacity(context, profile, capacity, capacity)
    }
    pub(super) fn new_capacity(
        context: &'ctx Context<'ctx>,
        profile: Bf16Profile,
        eager: usize,
        capacity: usize,
    ) -> Result<Self> {
        Self::admit_capacity(context, profile, eager)?;
        let (batch, scratch) = Self::open_owners(context, capacity)?;
        let mut resources = Self {
            context,
            batch: Some(batch),
            scratch: Some(scratch),
            buffers: None,
            capacity,
            buffer_tokens: eager,
            profile,
        };
        match Buffers::new(context, eager, profile) {
            Ok(buffers) => resources.buffers = Some(buffers),
            Err(primary) => {
                let _ = resources.close_inner();
                return Err(primary);
            }
        }
        Ok(resources)
    }
    // Charge the actual persistent bank, dequant scratch and fifteen
    // status words before the model's routed PrefixPlan is admitted.
    // Typed budget and physical free memory must both leave the reserve.
    fn admit_capacity(context: &'ctx Context<'ctx>, profile: Bf16Profile, eager: usize) -> Result<()> {
        admit_batch_bytes(
            context,
            batch_scratch_bytes(shape_of(context))
                .checked_add(15 * 4)
                .and_then(|n| n.checked_add(batch_device_bytes(shape_of(context), eager, profile).ok()?))
                .ok_or(Error::Overflow)?,
        )
    }
    fn open_owners(
        context: &'ctx Context<'ctx>,
        capacity: usize,
    ) -> Result<(GdnPrefillBatch<'ctx>, DeviceBuffer<'ctx>)> {
        let batch = Self::open_batch(context, capacity)?;
        match context.allocate(batch_scratch_bytes(shape_of(context))) {
            Ok(scratch) => Ok((batch, scratch)),
            Err(error) => {
                let _ = batch.close();
                Err(driver_error(error))
            }
        }
    }
    fn open_batch(context: &'ctx Context<'ctx>, capacity: usize) -> Result<GdnPrefillBatch<'ctx>> {
        let batch = if capacity == GDN_BATCH_MAX_TOKENS {
            context.gdn_prefill_batch()
        } else {
            context.gdn_prefill_batch_for_prompt(capacity)
        }
        .map_err(driver_error)?;
        if batch.allocated_bytes() != 15 * 4 {
            let _ = batch.close();
            return Err(Error::IdentityMismatch);
        }
        Ok(batch)
    }
    pub(in crate::qwen_forward) fn prompt_device_bytes(shape: GdnShape, capacity: usize) -> Result<usize> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidDimension);
        }
        batch_device_bytes(shape, capacity, Bf16Profile::HighOnly)?
            .checked_add(batch_scratch_bytes(shape) + 60)
            .ok_or(Error::Overflow)
    }
    pub(in crate::qwen_forward) fn allocated_bytes(&self) -> usize {
        self.batch.as_ref().map_or(0, GdnPrefillBatch::allocated_bytes)
            + self.scratch.as_ref().map_or(0, DeviceBuffer::len)
            + self.buffers.as_ref().map_or(0, Buffers::allocated_bytes)
    }
    pub(super) fn prepare_buffers(&mut self, context: &Context<'_>, tokens: usize) -> Result<()> {
        if !std::ptr::eq(self.context, context) || tokens == 0 || tokens > self.capacity {
            return Err(Error::IdentityMismatch);
        }
        if self.buffer_tokens == tokens && self.buffers.is_some() {
            // The previous whole prefix has drained. Reuse the exact genuine
            // owners; never shorten a DeviceBuffer to invent an active extent.
            return admit_batch_bytes(self.context, 0);
        }
        self.replace_buffers(tokens)
    }
    // The old owners are released and a fresh set for `tokens` is admitted and allocated.
    fn replace_buffers(&mut self, tokens: usize) -> Result<()> {
        if let Some(buffers) = self.buffers.take() {
            buffers.release()?;
        }
        admit_batch_bytes(self.context, batch_device_bytes(shape_of(self.context), tokens, self.profile)?)?;
        self.buffers = Some(Buffers::new(self.context, tokens, self.profile)?);
        self.buffer_tokens = tokens;
        Ok(())
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        let mut failure = None;
        if let Some(buffers) = self.buffers.take()
            && let Err(error) = buffers.release()
        {
            failure.get_or_insert(error);
        }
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

pub(super) fn admit_batch_bytes(context: &Context<'_>, additional: usize) -> Result<()> {
    let required = additional.checked_add(BATCH_RESERVE).ok_or(Error::Overflow)?;
    if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget_bytes())
        || context.memory_info().map_err(driver_error)?.0 < required
    {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
impl Drop for GdnBatchResources<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// The GGUF block format of a native GDN projection; BF16 matrices are not
/// native blocks and have no FP16 dequantization.
pub(super) fn native_format(kind: GdnMatrixKind) -> Result<GdnNativeFormat> {
    match kind {
        GdnMatrixKind::Q8_0 => Ok(GdnNativeFormat::Q8_0),
        GdnMatrixKind::Q4K => Ok(GdnNativeFormat::Q4K),
        GdnMatrixKind::Q5K => Ok(GdnNativeFormat::Q5K),
        GdnMatrixKind::Q6K => Ok(GdnNativeFormat::Q6K),
        GdnMatrixKind::Iq4Nl => Ok(GdnNativeFormat::Iq4Nl),
        GdnMatrixKind::Iq4Xs => Ok(GdnNativeFormat::Iq4Xs),
        GdnMatrixKind::Bf16 => Err(Error::Unsupported(Stage::Gdn)),
    }
}

/// Device bytes one batched step allocates for `tokens` rows (without the
/// persistent scratch and status words).
pub(in crate::qwen_forward) fn batch_device_bytes(
    shape: GdnShape,
    tokens: usize,
    profile: Bf16Profile,
) -> Result<usize> {
    let GdnShape { mixed, channels, values, heads, history, .. } = shape;
    let images = tokens * mixed * 2;
    let lo = if profile == Bf16Profile::HighPlusLow { images } else { 0 };
    [
        tokens * mixed * 4,             // mixed (f32 upload)
        images,                         // mixed_h
        images,                         // mixed_bf
        lo,                             // mixed_bf_lo
        tokens * channels * 4,          // qkv
        tokens * values * 4,            // z
        tokens * alpha_beta(shape) * 4, // ab
        tokens * heads * 4,             // gate
        tokens * heads * 4,             // beta
        history * 4,                    // history
        history * 4,                    // next_history
        tokens * channels * 4,          // h
        tokens * values * 4,            // y
        tokens * values * 2,            // y16
        tokens * mixed * 4,             // bo
    ]
    .into_iter()
    .try_fold(0usize, |sum, bytes| sum.checked_add(bytes))
    .ok_or(Error::Overflow)
}

pub(super) fn f32_bytes(values: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?).map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}
