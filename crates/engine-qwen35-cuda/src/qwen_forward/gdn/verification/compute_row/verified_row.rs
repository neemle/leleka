//! One verified GDN row of MTP verification: the recurrence compute over the workspace buffers, plus the checks
//! of the active lease and of a saved `VerifiedRow`. A refused lease invalidates every row minted under it.
use crate::qwen_forward::gdn::shape_of;

use super::{
    ActiveLease, BindingIdentity, Context, Error, GdnShape, GdnStateFiniteGuard, LayerId, Rc, Result, TargetStepOrigin,
    TokenLayer, VerifiedRow, VerifiedRowBuffers, download, driver_error, validate_values,
};

pub(in super::super::super) fn compute_row(
    context: &Context<'_>,
    buffers: VerifiedRowBuffers<'_, '_>,
    guard: &mut GdnStateFiniteGuard<'_>,
) -> Result<Box<[f32]>> {
    let VerifiedRowBuffers { state, products, next, readout } = buffers;
    context
        .gdn_step_from_products_f32(
            state,
            leleka_cuda_driver::GdnStepProducts { qk_normalized: products[0], conv_activated: products[1] },
            leleka_cuda_driver::GdnGates { gate: products[2], beta: products[3] },
            leleka_cuda_driver::GdnStepResult { next_state: next, output: readout },
        )
        .map_err(driver_error)?;
    if !guard.check_next_state(next).map_err(driver_error)? {
        return Err(Error::NonFinite);
    }
    download(readout, shape_of(context).values)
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
        validate_values(&self.history, GdnShape::of(self.start.binding().dims()).history)
    }
}
