//! The retained whole-QK scratch slot of the GDN chain and the q/k normalisation that writes into it.
//! One slot is lent to a chain at a time and must come back as the same allocation; a failed return forbids every
//! later take. Also gives each chain `Role` its element count and the products and borrows their accessors.
use crate::qwen_forward::gdn::shape_of;

use super::{
    BindingIdentity, Cell, Context, DeviceBuffer, Error, MirrorAuthority, Product, QK_RESERVE, qk_bytes, QkScratch, Rc,
    RecurrenceBorrow, RecurrenceParts, RefCell, Result, Role, ScalarRecurrenceBorrow, TokenLayer, allocate, download,
    driver_error, GdnShape,
};

pub(super) fn allocate_qk_slot<'ctx>(context: &'ctx Context<'ctx>) -> Result<DeviceBuffer<'ctx>> {
    let qk_bytes = qk_bytes(context);
    let required = qk_bytes.checked_add(QK_RESERVE).ok_or(Error::Overflow)?;
    if context.allocated_bytes().checked_add(required).is_none_or(|total| total > context.budget_bytes()) {
        return Err(Error::InputAllocation);
    }
    let (free, _) = context.memory_info().map_err(driver_error)?;
    if free < required {
        return Err(Error::InputAllocation);
    }
    let mut buffer = allocate(context, shape_of(context).channels)?;
    if let Err(primary) = buffer.copy_from(&vec![0u8; qk_bytes]).map_err(driver_error) {
        let _ = buffer.release();
        return Err(primary);
    }
    Ok(buffer)
}
pub(super) fn normalize_retained_qk(
    context: &Context<'_>,
    h: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
    epsilon: f32,
) -> Result<Box<[f32]>> {
    if h.len() != qk_bytes(context) || output.len() != qk_bytes(context) {
        return Err(Error::InvalidDimension);
    }
    context.gdn_qk_l2_f32(h, output, epsilon).map_err(driver_error)?;
    // Keep the entire original finite boundary, including the initialized tail.
    download(output, shape_of(context).channels)
}
impl<'ctx> QkScratch<'ctx> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_slot_bytes(&self) -> Result<usize> {
        let slot = self.buffer.try_borrow().map_err(|_| Error::IdentityMismatch)?;
        slot.as_ref().map(DeviceBuffer::len).ok_or(Error::IdentityMismatch)
    }
    pub(in crate::qwen_forward) fn new(
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        let buffer = allocate_qk_slot(context).inspect_err(|error| {
            if *error == Error::CudaExecution {
                failed.set(true);
            }
        })?;
        Ok(Self { context, binding, failed, buffer: RefCell::new(Some(buffer)) })
    }
    pub(super) fn validate(
        &self,
        context: &Context<'_>,
        binding: &BindingIdentity,
        failed: &Rc<Cell<bool>>,
    ) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !std::ptr::eq(self.context, context) || !self.binding.matches(binding) || !Rc::ptr_eq(&self.failed, failed) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn take(
        &self,
        context: &Context<'_>,
        binding: &BindingIdentity,
        failed: &Rc<Cell<bool>>,
    ) -> Result<DeviceBuffer<'ctx>> {
        self.validate(context, binding, failed)?;
        self.buffer.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.take().ok_or(Error::IdentityMismatch)
    }
    pub(super) fn put(&self, buffer: DeviceBuffer<'ctx>) -> Result<()> {
        // The private caller returns the SAME actual allocation after a
        // completed consumer. Transport failure forbids every future take.
        let mut slot = match self.buffer.try_borrow_mut() {
            Ok(slot) if slot.is_none() && buffer.len() == qk_bytes(self.context) => slot,
            _ => {
                self.failed.set(true);
                let _ = buffer.release();
                return Err(Error::IdentityMismatch);
            }
        };
        *slot = Some(buffer);
        Ok(())
    }
    pub(in crate::qwen_forward) fn close(owner: Rc<Self>) -> Result<()> {
        let slot = match Rc::try_unwrap(owner) {
            Ok(slot) => slot,
            Err(owner) => {
                // An active chain keeps its allocation alive. Never free it
                // through a separate cache close while a producer loan exists.
                owner.failed.set(true);
                return Err(Error::IdentityMismatch);
            }
        };
        let primary = slot.failed.get().then_some(Error::CudaExecution);
        let cleanup = slot.buffer.into_inner().ok_or(Error::IdentityMismatch)?.release().map_err(driver_error);
        if cleanup.is_err() {
            slot.failed.set(true);
        }
        primary.map_or(cleanup, Err)
    }
}
impl Role {
    pub(super) fn count(self, shape: GdnShape) -> usize {
        match self {
            Self::Input | Self::Out => shape.mixed,
            Self::Qkv | Self::Raw | Self::H | Self::Qk => shape.channels,
            Self::History | Self::NextHistory => shape.history,
            Self::Conv => 4 * shape.channels,
            Self::Alpha | Self::BetaRaw | Self::Dt | Self::A | Self::Gate | Self::Beta => shape.heads,
            Self::Readout | Self::Z | Self::Normalized => shape.values,
            Self::Gamma => shape.head,
        }
    }
}
impl Product {
    pub(in super::super) fn values(&self) -> &[f32] {
        &self.values
    }
    pub(in super::super) fn into_values(self) -> Box<[f32]> {
        self.values
    }
}
impl<'chain, 'ctx> RecurrenceBorrow<'chain, 'ctx> {
    pub(in super::super) fn into_parts(
        self,
        context: &Context<'_>,
        binding: &BindingIdentity,
        failed: &Rc<Cell<bool>>,
        row: &super::super::super::session::chunk::GdnChunkRow,
    ) -> Result<RecurrenceParts<'chain, 'ctx>> {
        self.chain.validate(context, binding, row.identity())?;
        if !Rc::ptr_eq(&self.chain.failed, failed)
            || !Rc::ptr_eq(&self.chain.epoch, &self.scope)
            || !row.matches_readout(&self.row, self.chain.identity)
        {
            return Err(Error::IdentityMismatch);
        }
        let [qk, h, gate, beta] = self.products;
        Ok((
            self.scope,
            [
                self.chain.buffer(qk, Role::Qk)?,
                self.chain.buffer(h, Role::H)?,
                self.chain.buffer(gate, Role::Gate)?,
                self.chain.buffer(beta, Role::Beta)?,
            ],
        ))
    }
}
impl<'chain, 'ctx> ScalarRecurrenceBorrow<'chain, 'ctx> {
    fn validate_borrow(
        &self,
        authority: MirrorAuthority<'_, '_>,
        prior: &super::super::GdnPrior,
        identity: TokenLayer,
        txn: &super::super::QwenStepTxn<'_, '_>,
    ) -> Result<()> {
        let MirrorAuthority { context, binding, failed } = authority;
        txn.validate_binding(binding)?;
        txn.validate_input(identity.token(), identity.position())?;
        txn.validate_gdn_prior(prior, identity.layer())?;
        self.chain.validate(context, binding, identity)?;
        if !std::ptr::eq(txn.cuda_context()?, context)
            || !Rc::ptr_eq(&self.chain.failed, failed)
            || !Rc::ptr_eq(&self.chain.epoch, &self.scope)
            || !self.prior.same_state(prior)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn into_parts(
        self,
        authority: MirrorAuthority<'_, '_>,
        prior: &super::super::GdnPrior,
        identity: TokenLayer,
        txn: &super::super::QwenStepTxn<'_, '_>,
    ) -> Result<RecurrenceParts<'chain, 'ctx>> {
        self.validate_borrow(authority, prior, identity, txn)?;
        let [qk, h, gate, beta] = self.products;
        Ok((
            self.scope,
            [
                self.chain.buffer(qk, Role::Qk)?,
                self.chain.buffer(h, Role::H)?,
                self.chain.buffer(gate, Role::Gate)?,
                self.chain.buffer(beta, Role::Beta)?,
            ],
        ))
    }
}
