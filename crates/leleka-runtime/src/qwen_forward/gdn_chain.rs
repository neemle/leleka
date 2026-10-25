//! Step-local actual CUDA products; canonical finite host readbacks stay intact.
use super::{
    BindingIdentity, CHANNELS, Context, DeviceBuffer, Error, GdnMatrixKind, HISTORY_ELEMENTS,
    Result, TokenLayer, VALUES, allocate, dispatch_projection, download, driver_error,
    validate_values,
};
use std::{cell::{Cell, RefCell}, rc::Rc};
use leleka_cuda_driver::GdnRowQueue;
// The fused T1 row of the chain (STRA-169): needs the private slot/epoch/operand machinery.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_chain_fused.rs"]
mod fused;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) use fused::FusedInputs;


// One physical whole QK owner. Only the original GdnQk kernel may write its
// first4096 words; the remaining6144 words stay initialized positive zero.
const QK_BYTES: usize = CHANNELS * 4;
const QK_RESERVE: usize = 128 * 1024 * 1024;
fn allocate_qk_slot<'ctx>(context: &'ctx Context<'ctx>) -> Result<DeviceBuffer<'ctx>> {
    let required = QK_BYTES.checked_add(QK_RESERVE).ok_or(Error::Overflow)?;
    if context.allocated_bytes().checked_add(required)
        .is_none_or(|total| total > context.budget_bytes())
    {
        return Err(Error::InputAllocation);
    }
    let (free, _) = context.memory_info().map_err(driver_error)?;
    if free < required { return Err(Error::InputAllocation); }
    let mut buffer = allocate(context, CHANNELS)?;
    if let Err(primary) = buffer.copy_from(&[0u8; QK_BYTES]).map_err(driver_error) {
        let _ = buffer.release();
        return Err(primary);
    }
    Ok(buffer)
}
fn normalize_retained_qk(
    context: &Context<'_>, h: &DeviceBuffer<'_>, output: &mut DeviceBuffer<'_>, epsilon: f32,
) -> Result<Box<[f32]>> {
    if h.len() != QK_BYTES || output.len() != QK_BYTES {
        return Err(Error::InvalidDimension);
    }
    context.gdn_qk_l2_f32(h, output, epsilon).map_err(driver_error)?;
    // Keep the entire original finite boundary, including the initialized tail.
    download(output, CHANNELS)
}
pub(in crate::qwen_forward) struct QkScratch<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    failed: Rc<Cell<bool>>,
    buffer: RefCell<Option<DeviceBuffer<'ctx>>>,
}
impl<'ctx> QkScratch<'ctx> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_slot_bytes(&self) -> Result<usize> {
        let slot = self.buffer.try_borrow().map_err(|_| Error::IdentityMismatch)?;
        slot.as_ref().map(DeviceBuffer::len).ok_or(Error::IdentityMismatch)
    }
    pub(in crate::qwen_forward) fn new(
        binding: BindingIdentity, context: &'ctx Context<'ctx>, failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        if failed.get() { return Err(Error::CudaExecution); }
        let buffer = allocate_qk_slot(context).inspect_err(|error| {
            if *error == Error::CudaExecution { failed.set(true); }
        })?;
        Ok(Self { context, binding, failed, buffer: RefCell::new(Some(buffer)) })
    }
    fn validate(&self, context: &Context<'_>, binding: &BindingIdentity, failed: &Rc<Cell<bool>>) -> Result<()> {
        if self.failed.get() { return Err(Error::CudaExecution); }
        if !std::ptr::eq(self.context, context) || !self.binding.matches(binding)
            || !Rc::ptr_eq(&self.failed, failed)
        { return Err(Error::IdentityMismatch); }
        Ok(())
    }
    fn take(&self, context: &Context<'_>, binding: &BindingIdentity, failed: &Rc<Cell<bool>>) -> Result<DeviceBuffer<'ctx>> {
        self.validate(context, binding, failed)?;
        self.buffer.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?
            .take().ok_or(Error::IdentityMismatch)
    }
    fn put(&self, buffer: DeviceBuffer<'ctx>) -> Result<()> {
        // The private caller returns the SAME actual allocation after a
        // completed consumer. Transport failure forbids every future take.
        let mut slot = match self.buffer.try_borrow_mut() {
            Ok(slot) if slot.is_none() && buffer.len() == QK_BYTES => slot,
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
        let cleanup = slot.buffer.into_inner().ok_or(Error::IdentityMismatch)?
            .release().map_err(driver_error);
        if cleanup.is_err() { slot.failed.set(true); }
        primary.map_or(cleanup, Err)
    }
}
struct QkReturn<'ctx> {
    owner: Rc<QkScratch<'ctx>>,
    slot: usize,
    row: TokenLayer,
    epoch: Rc<()>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Role {
    Input,
    Qkv,
    History,
    Conv,
    NextHistory,
    Raw,
    H,
    Qk,
    Alpha,
    BetaRaw,
    Dt,
    A,
    Gate,
    Beta,
    Readout,
    Z,
    Gamma,
    Normalized,
    Out,
}
impl Role {
    fn count(self) -> usize {
        match self {
            Self::Input | Self::Out => 2560,
            Self::Qkv | Self::Raw | Self::H | Self::Qk => CHANNELS,
            Self::History | Self::NextHistory => HISTORY_ELEMENTS,
            Self::Conv => 4 * CHANNELS,
            Self::Alpha | Self::BetaRaw | Self::Dt | Self::A | Self::Gate | Self::Beta => 48,
            Self::Readout | Self::Z | Self::Normalized => VALUES,
            Self::Gamma => 128,
        }
    }
}
pub(super) struct Product {
    slot: usize,
    role: Role,
    epoch: Rc<()>,
    values: Box<[f32]>,
}
impl Product {
    pub(super) fn values(&self) -> &[f32] {
        &self.values
    }
    pub(super) fn into_values(self) -> Box<[f32]> {
        self.values
    }
}
// A device-resident stage output that has been produced (or reserved to be
// produced) but NOT yet scanned. It carries no host values and NO finiteness
// claim: it is usable only as an operand of the one queued prefix, which scans
// it before any consumer reads it. `Chain::operand_buffer` refuses any stale
// epoch, wrong role or foreign chain, exactly like `Chain::buffer`.
pub(super) struct DeviceOperand {
    slot: usize,
    role: Role,
    epoch: Rc<()>,
}
// A completed device-resident stage output. It carries NO host values: its
// finiteness is the private receipt of a completed full device scan. Only
// `Chain::complete`, called by a producer after a clean complete drain, mints
// it from a pending `DeviceOperand`; `Chain::device_buffer` refuses any stale
// epoch, wrong role or foreign chain.
pub(super) struct DeviceProduct {
    slot: usize,
    role: Role,
    epoch: Rc<()>,
}
// Every operand of one queued row. The host-backed products (history, QKV) are
// the unchanged scalar-chain products; alpha, raw beta and Z stay on device.
pub(super) enum QkvInput<'a, 'ctx> {
    // The scalar chain's host-validated, uploaded QKV product.
    Host(&'a Product),
    // Row `row` of an actual retained batched projection output; the queue
    // scans that fixed range on device before any consumer reads it.
    Columns { buffer: &'a DeviceBuffer<'ctx>, row: usize },
}
pub(super) struct QueueInputs<'a, 'ctx> {
    pub history: &'a Product,
    pub qkv: QkvInput<'a, 'ctx>,
    pub alpha: &'a DeviceOperand,
    pub beta_raw: &'a DeviceOperand,
    pub z: &'a DeviceOperand,
    pub conv_weights: &'a DeviceBuffer<'ctx>,
    pub dt: &'a DeviceBuffer<'ctx>,
    pub a: &'a DeviceBuffer<'ctx>,
    pub gamma: &'a DeviceBuffer<'ctx>,
    pub state: &'a DeviceBuffer<'ctx>,
    pub next_state: &'a DeviceBuffer<'ctx>,
    pub epsilon: f32,
}
// Canonical next history is the only host product of the queued prefix; the
// normalized readout stays on device for the unchanged Out projection.
pub(super) struct QueuedRow {
    pub next_history: Product,
    pub normalized: DeviceProduct,
}
// Only this chain can create the consuming recurrence borrow. Both actual
// device owners and their mandatory finite host witnesses remain immutable
// until the synchronous recurrence/finite/readout consumer has completed.
pub(super) struct RecurrenceBorrow<'chain, 'ctx> {
    chain: &'chain Chain<'ctx>,
    products: [&'chain Product; 4], // QK, H, Gate, Beta: fixed full owners.
    row: Rc<()>,
    scope: Rc<()>,
}
type RecurrenceParts<'chain, 'ctx> = (Rc<()>, [&'chain DeviceBuffer<'ctx>; 4]);
impl<'chain, 'ctx> RecurrenceBorrow<'chain, 'ctx> {
    pub(super) fn into_parts(
        self,
        context: &Context<'_>,
        binding: &BindingIdentity,
        failed: &Rc<Cell<bool>>,
        row: &super::super::session::chunk::GdnChunkRow,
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
// Exact scalar current-row loan. The immutable canonical prior and current
// transaction authenticate this path; it does not manufacture a chunk row.
pub(super) struct ScalarRecurrenceBorrow<'chain, 'ctx> {
    chain: &'chain Chain<'ctx>,
    products: [&'chain Product; 4],
    prior: super::GdnPrior,
    scope: Rc<()>,
}
impl<'chain, 'ctx> ScalarRecurrenceBorrow<'chain, 'ctx> {
    pub(super) fn into_parts(
        self,
        context: &Context<'_>,
        binding: &BindingIdentity,
        failed: &Rc<Cell<bool>>,
        prior: &super::GdnPrior,
        identity: TokenLayer,
        txn: &super::QwenStepTxn<'_, '_>,
    ) -> Result<RecurrenceParts<'chain, 'ctx>> {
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
pub(super) struct Chain<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    identity: TokenLayer,
    epoch: Rc<()>,
    failed: Rc<Cell<bool>>,
    buffers: Vec<Option<DeviceBuffer<'ctx>>>,
    qk_workspace: Option<Rc<QkScratch<'ctx>>>,
    qk_return: Option<QkReturn<'ctx>>,
    verification_pool: Option<RefCell<super::verification::PoolRow<'ctx>>>,
    fixed_slots: Vec<(usize, Role)>,
}
impl<'ctx> Chain<'ctx> {
    pub(super) fn new(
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
        buffers
            .try_reserve_exact(32)
            .map_err(|_| Error::InputAllocation)?;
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
    pub(super) fn validate(
        &self,
        context: &Context<'_>,
        binding: &BindingIdentity,
        identity: TokenLayer,
    ) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !std::ptr::eq(self.context, context)
            || !self.binding.matches(binding)
            || self.identity != identity
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn set_verification_pool(&mut self, pool: super::verification::PoolRow<'ctx>) -> Result<()> {
        self.check()?;
        if !self.buffers.is_empty() || self.qk_workspace.is_some() || self.verification_pool.is_some() { return Err(Error::IdentityMismatch); }
        self.fixed_slots.try_reserve_exact(5).map_err(|_| Error::InputAllocation)?;
        self.verification_pool = Some(RefCell::new(pool));
        Ok(())
    }
    fn return_fixed(&self, role: Role, buffer: DeviceBuffer<'ctx>) -> Option<Error> {
        let result = self.verification_pool.as_ref().ok_or(Error::IdentityMismatch).and_then(|pool| {
            pool.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.put(role, buffer)
        });
        if result.is_err() { self.failed.set(true); }
        result.err()
    }
    pub(super) fn set_qk_workspace(&mut self, owner: Rc<QkScratch<'ctx>>) -> Result<()> {
        self.check()?;
        if self.qk_workspace.is_some() || !self.buffers.is_empty()
            || self.identity.layer().get() >= 48 || self.identity.layer().get() % 4 == 3
        { return Err(Error::IdentityMismatch); }
        owner.validate(self.context, &self.binding, &self.failed)?;
        self.qk_workspace = Some(owner);
        Ok(())
    }
    pub(super) fn scope_key(&self) -> Rc<()> {
        self.epoch.clone()
    }
    fn check(&self) -> Result<()> {
        if self.failed.get() {
            Err(Error::CudaExecution)
        } else {
            Ok(())
        }
    }
    pub(super) fn buffer(&self, product: &Product, role: Role) -> Result<&DeviceBuffer<'ctx>> {
        self.check()?;
        if product.role != role || !Rc::ptr_eq(&self.epoch, &product.epoch) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&product.values, role.count())?;
        if let Some(returning) = &self.qk_return
            && returning.slot == product.slot
        {
            if role != Role::Qk || returning.row != self.identity
                || !Rc::ptr_eq(&returning.epoch, &self.epoch)
            { return Err(Error::IdentityMismatch); }
            returning.owner.validate(self.context, &self.binding, &self.failed)?;
        }
        let buffer = self
            .buffers
            .get(product.slot)
            .and_then(Option::as_ref)
            .ok_or(Error::IdentityMismatch)?;
        if buffer.len() != role.count() * 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(buffer)
    }
    // Shared slot validation of pending operands and completed products.
    fn device_slot(&self, slot: usize, product_role: Role, epoch: &Rc<()>, role: Role) -> Result<&DeviceBuffer<'ctx>> {
        self.check()?;
        if product_role != role || !Rc::ptr_eq(&self.epoch, epoch) {
            return Err(Error::IdentityMismatch);
        }
        if let Some(returning) = &self.qk_return
            && returning.slot == slot
        {
            if role != Role::Qk || returning.row != self.identity
                || !Rc::ptr_eq(&returning.epoch, &self.epoch)
            { return Err(Error::IdentityMismatch); }
            returning.owner.validate(self.context, &self.binding, &self.failed)?;
        }
        let buffer = self
            .buffers
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or(Error::IdentityMismatch)?;
        if buffer.len() != role.count() * 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(buffer)
    }
    pub(super) fn device_buffer(&self, product: &DeviceProduct, role: Role) -> Result<&DeviceBuffer<'ctx>> {
        self.device_slot(product.slot, product.role, &product.epoch, role)
    }
    // Pending operands are admissible only as inputs/outputs of the queued prefix.
    fn operand_buffer(&self, operand: &DeviceOperand, role: Role) -> Result<&DeviceBuffer<'ctx>> {
        self.device_slot(operand.slot, operand.role, &operand.epoch, role)
    }
    // Mint the completed product from a pending operand. Callable only after a
    // clean complete drain that scanned that operand's buffer.
    fn complete(&self, operand: DeviceOperand) -> DeviceProduct {
        DeviceProduct { slot: operand.slot, role: operand.role, epoch: operand.epoch }
    }
    fn track_device(&mut self, role: Role, buffer: DeviceBuffer<'ctx>) -> DeviceOperand {
        let slot = self.buffers.len();
        self.buffers.push(Some(buffer));
        DeviceOperand { slot, role, epoch: self.epoch.clone() }
    }
    // Queued rows never use the fixed verification pool; those rows keep the
    // scalar path unchanged.
    fn reserve_device(&mut self, role: Role) -> Result<DeviceOperand> {
        self.check()?;
        if self.verification_pool.is_some() { return Err(Error::IdentityMismatch); }
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        let buffer = allocate(self.context, role.count())?;
        Ok(self.track_device(role, buffer))
    }
    // The retained whole QK slot with its preset positive-zero tail; only the
    // original GdnQk kernel writes its first 4096 words. It returns to the
    // workspace through the same slot bookkeeping as `normalize_qk`.
    fn reserve_qk_device(&mut self) -> Result<DeviceOperand> {
        self.check()?;
        let owner = self.qk_workspace.clone().ok_or(Error::IdentityMismatch)?;
        if self.qk_return.is_some() || self.verification_pool.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        let buffer = owner.take(self.context, &self.binding, &self.failed)?;
        let product = self.track_device(Role::Qk, buffer);
        self.qk_return = Some(QkReturn {
            owner, slot: product.slot, row: self.identity, epoch: Rc::clone(&self.epoch),
        });
        Ok(product)
    }
    // Same projection call as `project`, but the output stays on device; its
    // finite scan is queued, never skipped. Only the three queue-scanned roles.
    pub(super) fn project_device(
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
            let output = self
                .buffers
                .get_mut(product.slot)
                .and_then(Option::as_mut)
                .ok_or(Error::IdentityMismatch)?;
            dispatch_projection(self.context, matrix, source, output, kind, 2560, role.count())
                .map_err(driver_error)
        };
        if let Err(primary) = operation {
            self.note(primary);
            return Err(primary);
        }
        Ok(product)
    }
    pub(super) fn project_out_device(
        &mut self,
        matrix: &DeviceBuffer<'_>,
        kind: GdnMatrixKind,
        normalized: &DeviceProduct,
    ) -> Result<Product> {
        let [product] = self.produce([Role::Out], |chain, out| {
            dispatch_projection(
                chain.context,
                matrix,
                chain.device_buffer(normalized, Role::Normalized)?,
                &mut out[0],
                kind,
                VALUES,
                2560,
            )
            .map_err(driver_error)?;
            Ok([download(&out[0], 2560)?])
        })?;
        Ok(product)
    }
    // ONE drain for conv, QK, beta sigmoid, gates, recurrence, out-norm and a
    // full finite scan of every stage output. The scalar chain's twelve
    // intermediate host readbacks and its separate launch fences are gone; the
    // arithmetic assets, operand order and finite boundaries are the same, and
    // the earliest non-finite stage still refuses the row. Nothing is published
    // unless the complete drain was clean.
    pub(super) fn run_row_queue(
        &mut self,
        queue: &mut GdnRowQueue<'ctx>,
        inputs: QueueInputs<'_, 'ctx>,
    ) -> Result<QueuedRow> {
        self.check()?;
        if self.verification_pool.is_some() || self.qk_workspace.is_none() {
            return Err(Error::IdentityMismatch);
        }
        // Product allocations first: all of them are chain slots, so any later
        // refusal is freed or returned by the ordinary drain.
        let raw = self.reserve_device(Role::Raw)?;
        let next = self.reserve_device(Role::NextHistory)?;
        let h = self.reserve_device(Role::H)?;
        let qk = self.reserve_qk_device()?;
        let sigmoid = self.reserve_device(Role::Beta)?;
        let gate = self.reserve_device(Role::Gate)?;
        let readout = self.reserve_device(Role::Readout)?;
        let normalized = self.reserve_device(Role::Normalized)?;
        let drained = (|| -> Result<_> {
            let this = &*self;
            let history = this.buffer(inputs.history, Role::History)?;
            let qkv = match &inputs.qkv {
                QkvInput::Host(product) => Some(this.buffer(product, Role::Qkv)?),
                QkvInput::Columns { .. } => None,
            };
            let alpha = this.operand_buffer(inputs.alpha, Role::Alpha)?;
            let beta_raw = this.operand_buffer(inputs.beta_raw, Role::BetaRaw)?;
            let z = this.operand_buffer(inputs.z, Role::Z)?;
            let raw_buffer = this.operand_buffer(&raw, Role::Raw)?;
            let next_buffer = this.operand_buffer(&next, Role::NextHistory)?;
            let h_buffer = this.operand_buffer(&h, Role::H)?;
            let qk_buffer = this.operand_buffer(&qk, Role::Qk)?;
            let sigmoid_buffer = this.operand_buffer(&sigmoid, Role::Beta)?;
            let gate_buffer = this.operand_buffer(&gate, Role::Gate)?;
            let readout_buffer = this.operand_buffer(&readout, Role::Readout)?;
            let normalized_buffer = this.operand_buffer(&normalized, Role::Normalized)?;
            let mut prefix = queue.begin().map_err(driver_error)?;
            if let QkvInput::Columns { buffer, row } = &inputs.qkv {
                prefix.scan_qkv_columns(buffer, *row).map_err(driver_error)?;
            }
            prefix.scan_alpha(alpha).map_err(driver_error)?;
            prefix.scan_beta_raw(beta_raw).map_err(driver_error)?;
            match (&inputs.qkv, qkv) {
                (QkvInput::Host(_), Some(qkv)) => prefix
                    .conv_silu(history, qkv, inputs.conv_weights, next_buffer, raw_buffer, h_buffer)
                    .map_err(driver_error)?,
                (QkvInput::Columns { buffer, row }, None) => prefix
                    .conv_silu_columns(
                        history,
                        buffer,
                        *row,
                        inputs.conv_weights,
                        next_buffer,
                        raw_buffer,
                        h_buffer,
                    )
                    .map_err(driver_error)?,
                _ => return Err(Error::IdentityMismatch),
            }
            prefix.qk_l2(h_buffer, qk_buffer, inputs.epsilon).map_err(driver_error)?;
            prefix.beta_sigmoid(beta_raw, sigmoid_buffer).map_err(driver_error)?;
            prefix
                .gate_softplus(alpha, inputs.dt, inputs.a, gate_buffer)
                .map_err(driver_error)?;
            prefix
                .recurrence(
                    inputs.state,
                    qk_buffer,
                    h_buffer,
                    gate_buffer,
                    sigmoid_buffer,
                    inputs.next_state,
                    readout_buffer,
                )
                .map_err(driver_error)?;
            prefix.scan_z(z).map_err(driver_error)?;
            prefix
                .out_norm(readout_buffer, z, inputs.gamma, normalized_buffer, inputs.epsilon)
                .map_err(driver_error)?;
            prefix.fetch_next_history(next_buffer).map_err(driver_error)?;
            prefix.finish().map_err(driver_error)
        })();
        let completion = match drained {
            Ok(completion) => completion,
            Err(primary) => {
                self.note(primary);
                return Err(primary);
            }
        };
        // A completed numerical refusal is the same NonFinite as the scalar
        // chain's full readback validation; no history is returned.
        let values = completion
            .into_next_history()
            .map_err(|_| Error::NonFinite)?;
        validate_values(&values, Role::NextHistory.count())?;
        Ok(QueuedRow {
            next_history: Product {
                slot: next.slot,
                role: Role::NextHistory,
                epoch: next.epoch.clone(),
                values,
            },
            normalized: self.complete(normalized),
        })
    }
    pub(super) fn borrow_recurrence<'chain>(
        &'chain mut self,
        row: &super::super::session::chunk::GdnChunkRow,
        products: [&'chain Product; 4],
    ) -> Result<RecurrenceBorrow<'chain, 'ctx>> {
        self.check()?;
        if row.identity() != self.identity {
            return Err(Error::IdentityMismatch);
        }
        let roles = [Role::Qk, Role::H, Role::Gate, Role::Beta];
        // Validate every source/witness before freeing anything. Product fields
        // are private and only completed producers can mint these identities.
        for (product, role) in products.into_iter().zip(roles) {
            self.buffer(product, role)?;
        }
        let slots = products.map(|product| product.slot);
        for (index, slot) in slots.iter().enumerate() {
            if slots[..index].contains(slot) {
                return Err(Error::IdentityMismatch);
            }
        }
        // History has already been consumed as its unchanged canonical host
        // product. Retain only the four current recurrence input allocations.
        self.release_in_scope(&slots)?;
        Ok(RecurrenceBorrow {
            row: row.readout_key(),
            scope: Rc::clone(&self.epoch),
            chain: self,
            products,
        })
    }
    pub(super) fn borrow_scalar_recurrence<'chain>(
        &'chain mut self,
        prior: &super::GdnPrior,
        txn: &super::QwenStepTxn<'_, '_>,
        products: [&'chain Product; 4],
    ) -> Result<ScalarRecurrenceBorrow<'chain, 'ctx>> {
        txn.validate_binding(&self.binding)?;
        txn.validate_input(self.identity.token(), self.identity.position())?;
        txn.validate_gdn_prior(prior, self.identity.layer())?;
        self.validate(txn.cuda_context()?, &self.binding, self.identity)?;
        for (product, role) in products
            .into_iter()
            .zip([Role::Qk, Role::H, Role::Gate, Role::Beta])
        {
            self.buffer(product, role)?;
        }
        let slots = products.map(|product| product.slot);
        for (index, slot) in slots.iter().enumerate() {
            if slots[..index].contains(slot) {
                return Err(Error::IdentityMismatch);
            }
        }
        // All witnesses and current producer identities precede any cleanup.
        self.release_in_scope(&slots)?;
        Ok(ScalarRecurrenceBorrow {
            prior: prior.clone(),
            scope: Rc::clone(&self.epoch),
            chain: self,
            products,
        })
    }
    pub(super) fn release_chunk_sources(&mut self) -> Result<()> {
        self.release_in_scope(&[])
    }
    fn release_in_scope(&mut self, retained: &[usize]) -> Result<()> {
        let mut error = None;
        for slot in (0..self.buffers.len()).rev() {
            if !retained.contains(&slot)
                && let Some(buffer) = self.buffers[slot].take()
            {
                let failure = if self.qk_return.as_ref().is_some_and(|v| v.slot == slot) {
                    let returning = self.qk_return.take().expect("actual retained QK slot");
                    returning.owner.put(buffer).err()
                } else if let Some((_, role)) = self.fixed_slots.iter().find(|(actual, _)| *actual == slot) {
                    self.return_fixed(*role, buffer)
                } else {
                    self.free(buffer)
                };
                if let Some(failure) = failure { error.get_or_insert(failure); }
            }
        }
        // Keep every vacated slot until ordinary drain rotates the epoch.
        // Later readout/Z products append; no stale product can alias a reused
        // slot while the completed readout still carries this exact scope.
        error.map_or(Ok(()), Err)
    }
    fn track(&mut self, role: Role, buffer: DeviceBuffer<'ctx>, values: Box<[f32]>) -> Product {
        let slot = self.buffers.len();
        if self.verification_pool.is_some() && matches!(role, Role::Qk | Role::H | Role::Gate | Role::Beta | Role::Readout) {
            self.fixed_slots.push((slot, role));
        }
        self.buffers.push(Some(buffer));
        Product {
            slot,
            role,
            epoch: self.epoch.clone(),
            values,
        }
    }
    pub(super) fn upload(&mut self, role: Role, values: &[f32]) -> Result<Product> {
        self.check()?;
        if !matches!(
            role,
            Role::Input | Role::History | Role::Conv | Role::Dt | Role::A | Role::Gamma
        ) {
            return Err(Error::IdentityMismatch);
        }
        self.upload_values(role, values)
    }
    // Only this importer can admit computed QKV: the real sealed producer
    // must pass all original branch/source/provider/one-use checks first.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn import_projected_qkv(
        &mut self,
        projection: &mut super::super::q6_attention_columns::ProjectionRow<'_, '_>,
        binding: &super::ModelBinding,
        cache: &super::DenseWeightCache<'_>,
        txn: &super::QwenStepTxn<'_, '_>,
        layer: super::LayerId,
        input: &super::ResidualReady,
    ) -> Result<Product> {
        self.validate(txn.cuda_context()?, &binding.identity(), input.identity())?;
        let values = projection.take(
            binding,
            cache,
            txn,
            layer,
            input,
            super::super::q6_attention_columns::Role::GdnQkv,
        )?;
        self.upload_values(Role::Qkv, &values)
    }
    fn upload_values(&mut self, role: Role, values: &[f32]) -> Result<Product> {
        self.check()?;
        self.buffers
            .try_reserve(1)
            .map_err(|_| Error::InputAllocation)?;
        validate_values(values, role.count())?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(values.len() * 4)
            .map_err(|_| Error::InputAllocation)?;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut host = Vec::new();
        host.try_reserve_exact(values.len())
            .map_err(|_| Error::InputAllocation)?;
        host.extend_from_slice(values);
        let mut buffer = allocate(self.context, role.count())?;
        if let Err(error) = buffer.copy_from(&bytes) {
            let primary = driver_error(error);
            self.note(primary);
            self.free(buffer);
            return Err(primary);
        }
        Ok(self.track(role, buffer, host.into_boxed_slice()))
    }
    fn note(&self, error: Error) {
        if error == Error::CudaExecution {
            self.failed.set(true);
        }
    }
    fn free(&self, buffer: DeviceBuffer<'ctx>) -> Option<Error> {
        match buffer.release() {
            Ok(()) => None,
            Err(error) => {
                self.failed.set(true);
                Some(driver_error(error))
            }
        }
    }
    // Producers perform the kernel and all mandatory finite D2H themselves.
    // Callers never provide a separately computed numeric proof for a buffer.
    fn produce<const N: usize>(
        &mut self,
        roles: [Role; N],
        operation: impl FnOnce(&Self, &mut [DeviceBuffer<'ctx>]) -> Result<[Box<[f32]>; N]>,
    ) -> Result<[Product; N]> {
        self.check()?;
        self.buffers
            .try_reserve(N)
            .map_err(|_| Error::InputAllocation)?;
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(N)
            .map_err(|_| Error::InputAllocation)?;
        let mut products = Vec::new();
        products
            .try_reserve_exact(N)
            .map_err(|_| Error::InputAllocation)?;
        let result = (|| {
            for role in roles {
                let fixed = self.verification_pool.as_ref().map(|pool| {
                    pool.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.take(role)
                }).transpose()?.flatten();
                buffers.push(match fixed { Some(buffer) => buffer, None => allocate(self.context, role.count())? });
            }
            operation(self, &mut buffers)
        })();
        let values = match result {
            Ok(values) => values,
            Err(primary) => {
                self.note(primary);
                for (buffer, role) in buffers.into_iter().zip(roles) {
                    if self.verification_pool.is_some() && matches!(role, Role::Qk | Role::H | Role::Gate | Role::Beta) {
                        self.return_fixed(role, buffer);
                    } else { self.free(buffer); }
                }
                return Err(primary);
            }
        };
        for ((buffer, values), role) in buffers.into_iter().zip(values).zip(roles) {
            products.push(self.track(role, buffer, values));
        }
        products.try_into().map_err(|_| Error::IdentityMismatch)
    }
    pub(super) fn project(
        &mut self,
        matrix: &DeviceBuffer<'_>,
        kind: GdnMatrixKind,
        source: &DeviceBuffer<'_>,
        role: Role,
    ) -> Result<Product> {
        let columns = match role {
            Role::Qkv | Role::Alpha | Role::BetaRaw | Role::Z => 2560,
            _ => return Err(Error::IdentityMismatch),
        };
        let [product] = self.produce([role], |chain, out| {
            dispatch_projection(
                chain.context,
                matrix,
                source,
                &mut out[0],
                kind,
                columns,
                role.count(),
            )
            .map_err(driver_error)?;
            Ok([download(&out[0], role.count())?])
        })?;
        Ok(product)
    }
    pub(super) fn project_out(
        &mut self,
        matrix: &DeviceBuffer<'_>,
        kind: GdnMatrixKind,
        normalized: &Product,
    ) -> Result<Product> {
        let [product] = self.produce([Role::Out], |chain, out| {
            dispatch_projection(
                chain.context,
                matrix,
                chain.buffer(normalized, Role::Normalized)?,
                &mut out[0],
                kind,
                VALUES,
                2560,
            )
            .map_err(driver_error)?;
            Ok([download(&out[0], 2560)?])
        })?;
        Ok(product)
    }
    pub(super) fn convolve(
        &mut self,
        history: &Product,
        qkv: &Product,
        weights: &DeviceBuffer<'_>,
    ) -> Result<(Product, Product)> {
        let [next, _raw, h] =
            self.produce([Role::NextHistory, Role::Raw, Role::H], |chain, out| {
                let (next, rest) = out.split_at_mut(1);
                let (raw, h) = rest.split_at_mut(1);
                chain
                    .context
                    .gdn_conv_silu_f32(
                        chain.buffer(history, Role::History)?,
                        chain.buffer(qkv, Role::Qkv)?,
                        weights,
                        &mut next[0],
                        &mut raw[0],
                        &mut h[0],
                    )
                    .map_err(driver_error)?;
                let raw_values = download(&raw[0], CHANNELS)?;
                let next_values = download(&next[0], HISTORY_ELEMENTS)?;
                let h_values = download(&h[0], CHANNELS)?;
                Ok([next_values, raw_values, h_values])
            })?;
        Ok((next, h))
    }
    pub(super) fn normalize_qk(&mut self, h: &Product, epsilon: f32) -> Result<Product> {
        if let Some(owner) = self.qk_workspace.clone() {
            self.check()?;
            if self.qk_return.is_some() { return Err(Error::IdentityMismatch); }
            self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
            let mut buffer = owner.take(self.context, &self.binding, &self.failed)?;
            let operation = self.buffer(h, Role::H).and_then(|h| {
                normalize_retained_qk(self.context, h, &mut buffer, epsilon)
            });
            let values = match operation {
                Ok(values) => values,
                Err(primary) => {
                    self.note(primary);
                    let _ = owner.put(buffer);
                    return Err(primary);
                }
            };
            let product = self.track(Role::Qk, buffer, values);
            self.qk_return = Some(QkReturn {
                owner, slot: product.slot, row: self.identity, epoch: Rc::clone(&self.epoch),
            });
            return Ok(product);
        }
        let [product] = self.produce([Role::Qk], |chain, out| {
            // Fixed ABI writes only4096 words; preserve original initialized tail.
            out[0]
                .copy_from(&[0u8; CHANNELS * 4])
                .map_err(driver_error)?;
            chain
                .context
                .gdn_qk_l2_f32(chain.buffer(h, Role::H)?, &mut out[0], epsilon)
                .map_err(driver_error)?;
            Ok([download(&out[0], CHANNELS)?])
        })?;
        Ok(product)
    }
    pub(super) fn gates(
        &mut self,
        alpha: &Product,
        beta: &Product,
        dt: &DeviceBuffer<'_>,
        a: &DeviceBuffer<'_>,
    ) -> Result<(Product, Product)> {
        let [sigmoid, gate] = self.produce([Role::Beta, Role::Gate], |chain, out| {
            chain
                .context
                .gdn_beta_sigmoid_f32(chain.buffer(beta, Role::BetaRaw)?, &mut out[0])
                .map_err(driver_error)?;
            // Read and validate sigmoid before invoking gate, matching legacy.
            let sigmoid = download(&out[0], 48)?;
            chain
                .context
                .gdn_gate_softplus_f32(chain.buffer(alpha, Role::Alpha)?, dt, a, &mut out[1])
                .map_err(driver_error)?;
            Ok([sigmoid, download(&out[1], 48)?])
        })?;
        Ok((gate, sigmoid))
    }
    pub(super) fn import_readout(
        &mut self,
        readout: super::mirror::MirrorReadout<'ctx>,
        prior: &super::GdnPrior,
    ) -> Result<Product> {
        self.check()?;
        if !prior.mirror_admits(&self.binding, self.identity.layer().get()) {
            return Err(Error::IdentityMismatch);
        }
        self.buffers
            .try_reserve(1)
            .map_err(|_| Error::InputAllocation)?;
        let (buffer, values) = readout.into_parts(
            self.context,
            &self.failed,
            prior,
            self.identity,
            &self.epoch,
        )?;
        Ok(self.track(Role::Readout, buffer, values))
    }
    pub(super) fn import_chunk_readout(
        &mut self,
        readout: super::chunk_device::ChunkReadout<'ctx>,
        row: &super::super::session::chunk::GdnChunkRow,
    ) -> Result<Product> {
        self.check()?;
        self.buffers
            .try_reserve(1)
            .map_err(|_| Error::InputAllocation)?;
        if row.identity() != self.identity {
            return Err(Error::IdentityMismatch);
        }
        let (buffer, values) = readout.into_parts(self.context, &self.failed, row, &self.epoch)?;
        Ok(self.track(Role::Readout, buffer, values))
    }
    pub(super) fn out_norm(
        &mut self,
        readout: &Product,
        z: &Product,
        gamma: &DeviceBuffer<'_>,
        epsilon: f32,
    ) -> Result<Product> {
        let [product] = self.produce([Role::Normalized], |chain, out| {
            chain
                .context
                .gdn_out_norm_f32(
                    chain.buffer(readout, Role::Readout)?,
                    chain.buffer(z, Role::Z)?,
                    gamma,
                    &mut out[0],
                    epsilon,
                )
                .map_err(driver_error)?;
            Ok([download(&out[0], VALUES)?])
        })?;
        Ok(product)
    }
    pub(super) fn drain(&mut self) -> Result<()> {
        // Epoch change makes all old capabilities invalid even when slots are reused.
        self.epoch = Rc::new(());
        let mut error = None;
        while let Some(buffer) = self.buffers.pop() {
            let slot = self.buffers.len();
            if let Some(buffer) = buffer {
                let failure = if self.qk_return.as_ref().is_some_and(|v| v.slot == slot) {
                    let returning = self.qk_return.take().expect("actual retained QK slot");
                    returning.owner.put(buffer).err()
                } else if let Some((_, role)) = self.fixed_slots.iter().find(|(actual, _)| *actual == slot) {
                    self.return_fixed(*role, buffer)
                } else {
                    self.free(buffer)
                };
                if let Some(failure) = failure { error.get_or_insert(failure); }
            }
        }
        error.map_or(Ok(()), Err)
    }
    pub(super) fn finish(mut self) -> Result<()> {
        self.drain()
    }
}
impl Drop for Chain<'_> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_chain_reuse_gpu.rs"]
mod gpu_tests;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_row_queue_gpu.rs"]
mod row_queue_gpu_tests;

// Numerical transport proof only: real Context/whole buffers, no Binding or
// Session certificate. The authentic factory/row loan is reviewed separately.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod retained_qk_gpu {
    use super::*;
    use leleka_cuda_driver::Driver;

    fn raw_h<'ctx>(context: &'ctx Context<'ctx>, values: &[f32]) -> Result<DeviceBuffer<'ctx>> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut h = context.allocate(bytes.len()).map_err(driver_error)?;
        if let Err(primary) = h.copy_from(&bytes).map_err(driver_error) {
            let _ = h.release();
            return Err(primary);
        }
        Ok(h)
    }
    fn original<'ctx>(context: &'ctx Context<'ctx>, h: &DeviceBuffer<'_>, bad_tail: bool) -> Result<Box<[f32]>> {
        let mut out = allocate(context, CHANNELS)?;
        let operation = (|| {
            let mut zeros = vec![0u8; QK_BYTES];
            if bad_tail {
                zeros[QK_BYTES-4..].copy_from_slice(&f32::NAN.to_le_bytes());
            }
            out.copy_from(&zeros).map_err(driver_error)?;
            context.gdn_qk_l2_f32(h, &mut out, 1e-6).map_err(driver_error)?;
            download(&out, CHANNELS)
        })();
        let cleanup = out.release().map_err(driver_error);
        match operation {
            Err(primary) => Err(primary),
            Ok(values) => cleanup.map(|()| values),
        }
    }
    #[test]
    #[ignore = "Root runs one changed retained QK transport boundary after current model terminal"]
    fn original_first_retained_whole_qk_repeat_tail_reset_guards_cleanup() {
        assert_eq!(std::env::var("LELEKA_STRA169_RUN_GDN_QK_SLOT").as_deref(), Ok("yes"));
        let driver = Driver::load().unwrap();
        let device = driver.device(0).unwrap();
        let context = device.create_context(160*1024*1024).unwrap();
        let foreign = device.create_context(160*1024*1024).unwrap();
        let small = device.create_context(16*1024*1024).unwrap();
        let mut retained = None;
        let operation = (|| -> Result<(usize, usize)> {
            let ordinary: Vec<f32> = (0..CHANNELS).map(|i| (i%23) as f32/64.-11./64.).collect();
            let mut signed = vec![0.; CHANNELS];
            for (i, value) in signed.iter_mut().enumerate() { if i%2 == 0 { *value = -0.; } }
            let mut changed = ordinary.clone();
            changed[4095] = -0.75;
            let mut words = 0;
            let mut guards = 0;
            for input in [&ordinary, &signed, &changed, &ordinary, &changed, &signed] {
                let h = raw_h(&context, input)?;
                let pair = (|| -> Result<()> {
                    // Original per-call allocation/zero/projection/readback FIRST.
                    let expected = original(&context, &h, false)?;
                    if retained.is_none() { retained = Some(allocate_qk_slot(&context)?); }
                    let actual = normalize_retained_qk(&context, &h, retained.as_mut().ok_or(Error::IdentityMismatch)?, 1e-6)?;
                    if expected.len() != actual.len() || expected.iter().zip(actual.iter()).any(|(a,b)| a.to_bits()!=b.to_bits()) {
                        return Err(Error::IdentityMismatch);
                    }
                    words += actual.len();
                    Ok(())
                })();
                let cleanup = h.release().map_err(driver_error);
                pair?; cleanup?;
            }
            let h = raw_h(&context, &ordinary)?;
            let faults = (|| -> Result<()> {
                if !matches!(original(&context, &h, true), Err(Error::NonFinite)) { return Err(Error::IdentityMismatch); }
                let slot = retained.as_mut().ok_or(Error::IdentityMismatch)?;
                // A private proof poisons the unused final tail word. The kernel
                // writes only4096 words, so the full finite boundary must refuse.
                slot.copy_from_range(QK_BYTES-4, &f32::NAN.to_le_bytes()).map_err(driver_error)?;
                if !matches!(normalize_retained_qk(&context, &h, slot, 1e-6), Err(Error::NonFinite)) { return Err(Error::IdentityMismatch); }
                guards += 1;
                slot.copy_from_range(QK_BYTES-4, &0f32.to_le_bytes()).map_err(driver_error)?;
                let expected = original(&context, &h, false)?;
                let actual = normalize_retained_qk(&context, &h, slot, 1e-6)?;
                if expected.iter().zip(actual.iter()).any(|(a,b)| a.to_bits()!=b.to_bits()) { return Err(Error::IdentityMismatch); }
                words += actual.len();
                let before = slot.copy_to_owned(QK_BYTES).map_err(driver_error)?;
                let short = raw_h(&context, &[0.; CHANNELS-1])?;
                let refused = matches!(normalize_retained_qk(&context, &short, slot, 1e-6), Err(Error::InvalidDimension));
                let cleanup = short.release().map_err(driver_error);
                if !refused { return Err(Error::IdentityMismatch); } cleanup?;
                let other = raw_h(&foreign, &ordinary)?;
                let refused = normalize_retained_qk(&context, &other, slot, 1e-6).is_err();
                let cleanup = other.release().map_err(driver_error);
                if !refused { return Err(Error::IdentityMismatch); } cleanup?;
                let after = slot.copy_to_owned(QK_BYTES).map_err(driver_error)?;
                if before != after { return Err(Error::IdentityMismatch); }
                guards += 2;
                if !matches!(allocate_qk_slot(&small), Err(Error::InputAllocation)) { return Err(Error::IdentityMismatch); }
                guards += 1;
                Ok(())
            })();
            let cleanup = h.release().map_err(driver_error);
            faults?; cleanup?;
            Ok((words, guards))
        })();
        let release = retained.take().map(|buffer| buffer.release()).transpose();
        drop(retained);
        let allocated = [context.allocated_bytes(), foreign.allocated_bytes(), small.allocated_bytes()];
        let closes = [context.close(), foreign.close(), small.close()];
        // Every owned buffer and Context is closed before final proof assertions.
        assert!(release.is_ok());
        assert_eq!(allocated, [0;3]);
        assert!(closes.into_iter().all(|result| result.is_ok()));
        assert_eq!(operation.unwrap(), (71680, 4));
        println!("GDN_QK_SLOT exact_words=71680 guards=4 allocated=0");
    }
}
