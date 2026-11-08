//! Moved out of the parent module by STRA-338: fn compute_row, impl ActiveLease, impl VerifiedRow.

#[allow(unused_imports)]
use super::*;

pub(in super::super::super) fn compute_row(
    context: &Context<'_>,
    state: &DeviceBuffer<'_>,
    operands: [&DeviceBuffer<'_>; 4],
    next: &mut DeviceBuffer<'_>,
    readout: &mut DeviceBuffer<'_>,
    guard: &mut GdnStateFiniteGuard<'_>,
) -> Result<Box<[f32]>> {
    context
        .gdn_step_from_products_f32(
            state,
            leleka_cuda_driver::GdnStepProducts { qk_normalized: operands[0], conv_activated: operands[1] },
            leleka_cuda_driver::GdnGates { gate: operands[2], beta: operands[3] },
            leleka_cuda_driver::GdnStepResult { next_state: next, output: readout },
        )
        .map_err(driver_error)?;
    if !guard.check_next_state(next).map_err(driver_error)? {
        return Err(Error::NonFinite);
    }
    download(readout, VALUES)
}
impl ActiveLease {
    pub(in crate::qwen_forward) fn validate(
        &self,
        binding: &BindingIdentity,
        origin: &TargetStepOrigin,
        chunk: &Rc<()>,
        count: usize,
    ) -> Result<()> {
        if !self.valid.get()
            || !self.binding.matches(binding)
            || !self.origin.same_prefix(origin)
            || !Rc::ptr_eq(&self.chunk, chunk)
            || self.count != count
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super::super) fn refuse(&self) {
        self.valid.set(false);
    }
}
impl VerifiedRow {
    pub(in super::super::super) fn history(&self) -> &[f32] {
        &self.history
    }
    pub(in crate::qwen_forward) fn validate(
        &self,
        lease: &Rc<ActiveLease>,
        layer: LayerId,
        index: usize,
        identity: TokenLayer,
    ) -> Result<()> {
        if !Rc::ptr_eq(&self.lease, lease)
            || !lease.valid.get()
            || self.row.identity() != identity
            || identity.layer() != layer
        {
            return Err(Error::IdentityMismatch);
        }
        self.row.validate(&self.start, index, &lease.binding)?;
        validate_values(&self.history, HISTORY_ELEMENTS)
    }
}
