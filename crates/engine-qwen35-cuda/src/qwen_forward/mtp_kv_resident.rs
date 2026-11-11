//! Mirror of authoritative immutable MTP KV, owned by one explicit actor cache.
use super::super::{
    contract::{Error, Result},
    mtp::{DenseKv, MtpFrame},
    qsa_index::driver_error,
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding};
use leleka_cuda_driver::{Context, DeviceBuffer, MtpDenseKvRing};
use std::rc::Rc;
const RING_BYTES: usize = 128 * 1024 * 1024;
/// The binding, device context and cache owner token a caller claims the mirror for; the mirror refuses any other.
#[derive(Clone, Copy)]
pub(super) struct MtpKvClaim<'a, 'c> {
    pub(super) binding: &'a ModelBinding,
    pub(super) context: &'a Context<'c>,
    pub(super) owner: &'a Rc<()>,
}
/// A cache entry is a numerical mirror, never a checkpoint or host publication.
pub(super) struct MtpKvResident<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    owner: Rc<()>,
    ring: MtpDenseKvRing<'ctx>,
    prior: Option<DenseKv>,
}
impl<'ctx> MtpKvResident<'ctx> {
    pub(super) fn new(
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        owner: Rc<()>,
        ring: MtpDenseKvRing<'ctx>,
    ) -> Result<Self> {
        ring.validate_context(context).map_err(driver_error)?;
        if ring.allocated_bytes() != RING_BYTES {
            return Err(Error::IdentityMismatch);
        }
        Ok(Self { binding, context, owner, ring, prior: None })
    }
    pub(super) fn prepare(&mut self, claim: MtpKvClaim<'_, '_>, next: &DenseKv, frame: &MtpFrame) -> Result<()> {
        self.admit(claim.binding, claim.context, claim.owner)?;
        next.ring_validate(frame)?;
        let position = u32::try_from(frame.position().get()).map_err(|_| Error::Overflow)?;
        if self.prior.as_ref().map(|old| next.ring_same(old, frame)).transpose()?.unwrap_or(false) {
            return Ok(());
        }
        let append = self.prior.as_ref().map(|old| next.ring_append(old, frame)).transpose()?.unwrap_or(false);
        let result = self.transport(next, frame, position, append)?;
        // Do not advertise a partial transport or retain a stale proof after it.
        self.prior = None;
        result?;
        self.prior = Some(next.clone());
        Ok(())
    }
    fn admit(&self, binding: &ModelBinding, context: &Context<'_>, owner: &Rc<()>) -> Result<()> {
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, context)
            || !Rc::ptr_eq(&self.owner, owner)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Outer error: the payload could not be read and the mirror is untouched; inner: the driver transport.
    fn transport(&mut self, next: &DenseKv, frame: &MtpFrame, position: u32, append: bool) -> Result<Result<()>> {
        Ok(if append {
            let (key, value) = next.ring_last(frame)?;
            self.ring.append(position, key, value).map_err(driver_error)
        } else {
            let (keys, values) = next.window(frame)?;
            self.ring.reload(position, &keys, &values).map_err(driver_error)
        })
    }
    pub(super) fn attend(
        &mut self,
        query: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        position: u32,
    ) -> Result<()> {
        let result = self.ring.attend(query, output, position).map_err(driver_error);
        if result.is_err() {
            self.prior = None;
        }
        result
    }
    pub(super) fn close(self) -> Result<()> {
        self.ring.close().map_err(driver_error)
    }
}
