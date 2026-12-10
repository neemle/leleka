//! Construction of a step-local `Chain` and its slot bookkeeping: pending operands, products, buffer lookup.
//! Every lookup refuses a stale epoch, a wrong role or a foreign chain, so a capability cannot outlive its drain.
use crate::qwen_forward::gdn::shape_of;

use super::{
    BindingIdentity, Cell, Chain, Context, DeviceBuffer, DeviceOperand, DeviceProduct, Error, GdnMatrixKind,
    GdnMatrixLayout, Product, QkReturn, QkScratch, Rc, RefCell, Result, Role, TokenLayer, allocate, dispatch_projection,
    download, driver_error, validate_values, GdnShape,
};

impl<'ctx> Chain<'ctx> {
    pub(in super::super::super) fn new(
        context: &'ctx Context<'ctx>,
        binding: BindingIdentity,
        identity: TokenLayer,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        if identity.layer().get() >= 48 || identity.layer().get() % 4 == 3 {
            return Err(Error::InvalidLayer);
        }
        let mut buffers = Vec::new();
        buffers.try_reserve_exact(32).map_err(|_| Error::InputAllocation)?;
        Ok(Self {
            context,
            binding,
            identity,
            epoch: Rc::new(()),
            failed,
            buffers,
            qk_workspace: None,
            qk_return: None,
            verification_pool: None,
            fixed_slots: Vec::new(),
        })
    }
    pub(in super::super::super) fn validate(
        &self,
        context: &Context<'_>,
        binding: &BindingIdentity,
        identity: TokenLayer,
    ) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !std::ptr::eq(self.context, context) || !self.binding.matches(binding) || self.identity != identity {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super::super) fn set_verification_pool(
        &mut self,
        pool: super::super::super::verification::PoolRow<'ctx>,
    ) -> Result<()> {
        self.check()?;
        if !self.buffers.is_empty() || self.qk_workspace.is_some() || self.verification_pool.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.fixed_slots.try_reserve_exact(5).map_err(|_| Error::InputAllocation)?;
        self.verification_pool = Some(RefCell::new(pool));
        Ok(())
    }
    pub(in super::super) fn return_fixed(&self, role: Role, buffer: DeviceBuffer<'ctx>) -> Option<Error> {
        let result = self
            .verification_pool
            .as_ref()
            .ok_or(Error::IdentityMismatch)
            .and_then(|pool| pool.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.put(role, buffer));
        if result.is_err() {
            self.failed.set(true);
        }
        result.err()
    }
    pub(in super::super::super) fn set_qk_workspace(&mut self, owner: Rc<QkScratch<'ctx>>) -> Result<()> {
        self.check()?;
        if self.qk_workspace.is_some()
            || !self.buffers.is_empty()
            || self.identity.layer().get() >= 48
            || self.identity.layer().get() % 4 == 3
        {
            return Err(Error::IdentityMismatch);
        }
        owner.validate(self.context, &self.binding, &self.failed)?;
        self.qk_workspace = Some(owner);
        Ok(())
    }
    pub(in super::super::super) fn scope_key(&self) -> Rc<()> {
        self.epoch.clone()
    }
    pub(in super::super) fn check(&self) -> Result<()> {
        if self.failed.get() { Err(Error::CudaExecution) } else { Ok(()) }
    }
    pub(in super::super::super) fn buffer(&self, product: &Product, role: Role) -> Result<&DeviceBuffer<'ctx>> {
        self.check()?;
        if product.role != role || !Rc::ptr_eq(&self.epoch, &product.epoch) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&product.values, role.count(shape_of(self.context)))?;
        self.check_returning_qk(product.slot, role)?;
        self.slot_buffer(product.slot, role)
    }
    fn check_returning_qk(&self, slot: usize, role: Role) -> Result<()> {
        if let Some(returning) = &self.qk_return
            && returning.slot == slot
        {
            if role != Role::Qk || returning.row != self.identity || !Rc::ptr_eq(&returning.epoch, &self.epoch) {
                return Err(Error::IdentityMismatch);
            }
            returning.owner.validate(self.context, &self.binding, &self.failed)?;
        }
        Ok(())
    }
    fn slot_buffer(&self, slot: usize, role: Role) -> Result<&DeviceBuffer<'ctx>> {
        let buffer = self.buffers.get(slot).and_then(Option::as_ref).ok_or(Error::IdentityMismatch)?;
        if buffer.len() != role.count(shape_of(self.context)) * 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(buffer)
    }
    // Shared slot validation of pending operands and completed products.
    pub(in super::super) fn device_slot(
        &self,
        slot: usize,
        product_role: Role,
        epoch: &Rc<()>,
        role: Role,
    ) -> Result<&DeviceBuffer<'ctx>> {
        self.check()?;
        if product_role != role || !Rc::ptr_eq(&self.epoch, epoch) {
            return Err(Error::IdentityMismatch);
        }
        self.check_returning_qk(slot, role)?;
        self.slot_buffer(slot, role)
    }
    pub(in super::super::super) fn device_buffer(
        &self,
        product: &DeviceProduct,
        role: Role,
    ) -> Result<&DeviceBuffer<'ctx>> {
        self.device_slot(product.slot, product.role, &product.epoch, role)
    }
    // Pending operands are admissible only as inputs/outputs of the queued prefix.
    pub(in super::super) fn operand_buffer(&self, operand: &DeviceOperand, role: Role) -> Result<&DeviceBuffer<'ctx>> {
        self.device_slot(operand.slot, operand.role, &operand.epoch, role)
    }
    // Mint the completed product from a pending operand. Callable only after a
    // clean complete drain that scanned that operand's buffer.
    pub(in super::super) fn complete(&self, operand: DeviceOperand) -> DeviceProduct {
        DeviceProduct { slot: operand.slot, role: operand.role, epoch: operand.epoch }
    }
    pub(in super::super) fn track_device(&mut self, role: Role, buffer: DeviceBuffer<'ctx>) -> DeviceOperand {
        let slot = self.buffers.len();
        self.buffers.push(Some(buffer));
        DeviceOperand { slot, role, epoch: self.epoch.clone() }
    }
    // Queued rows never use the fixed verification pool; those rows keep the
    // scalar path unchanged.
    pub(in super::super) fn reserve_device(&mut self, role: Role) -> Result<DeviceOperand> {
        self.check()?;
        if self.verification_pool.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        let buffer = allocate(self.context, role.count(shape_of(self.context)))?;
        Ok(self.track_device(role, buffer))
    }
    // The retained whole QK slot with its preset positive-zero tail; only the
    // original GdnQk kernel writes its first 4096 words. It returns to the
    // workspace through the same slot bookkeeping as `normalize_qk`.
    pub(in super::super) fn reserve_qk_device(&mut self) -> Result<DeviceOperand> {
        self.check()?;
        let owner = self.qk_workspace.clone().ok_or(Error::IdentityMismatch)?;
        if self.qk_return.is_some() || self.verification_pool.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        let buffer = owner.take(self.context, &self.binding, &self.failed)?;
        let product = self.track_device(Role::Qk, buffer);
        self.qk_return =
            Some(QkReturn { owner, slot: product.slot, row: self.identity, epoch: Rc::clone(&self.epoch) });
        Ok(product)
    }
    // Same projection call as `project`, but the output stays on device; its
    // finite scan is queued, never skipped. Only the three queue-scanned roles.
    pub(in super::super::super) fn project_device(
        &mut self,
        matrix: &DeviceBuffer<'_>,
        kind: GdnMatrixKind,
        source: &DeviceBuffer<'_>,
        role: Role,
    ) -> Result<DeviceOperand> {
        if !matches!(role, Role::Alpha | Role::BetaRaw | Role::Z) {
            return Err(Error::IdentityMismatch);
        }
        let product = self.reserve_device(role)?;
        let operation = {
            let output = self.buffers.get_mut(product.slot).and_then(Option::as_mut).ok_or(Error::IdentityMismatch)?;
            let shape = shape_of(self.context);
            let layout = GdnMatrixLayout { kind, columns: shape.mixed, rows: role.count(shape) };
            dispatch_projection(self.context, matrix, source, output, layout).map_err(driver_error)
        };
        if let Err(primary) = operation {
            self.note(primary);
            return Err(primary);
        }
        Ok(product)
    }
    pub(in super::super::super) fn project_out_device(
        &mut self,
        matrix: &DeviceBuffer<'_>,
        kind: GdnMatrixKind,
        normalized: &DeviceProduct,
    ) -> Result<Product> {
        let shape = shape_of(self.context);
        let [product] = self.produce([Role::Out], |chain, out| {
            dispatch_projection(
                chain.context,
                matrix,
                chain.device_buffer(normalized, Role::Normalized)?,
                &mut out[0],
                GdnMatrixLayout { kind, columns: shape.values, rows: shape.mixed },
            )
            .map_err(driver_error)?;
            Ok([download(&out[0], shape.mixed)?])
        })?;
        Ok(product)
    }
}
