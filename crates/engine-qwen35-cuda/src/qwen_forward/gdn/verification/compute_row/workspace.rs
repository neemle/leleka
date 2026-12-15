//! The verification `Workspace`: fixed device owners (three state buffers, readout, finite guard, per-row operands)
//! for one verify round. Admits a lease, lends layers and rows out, takes them back and records verified rows.
use crate::qwen_forward::gdn::shape_of;

use super::{
    ActiveLease, BindingIdentity, Cell, Context, DeviceBuffer, Error, GdnChunkRow, GdnChunkStart, GdnPrior, GdnShape,
    GdnStateFiniteGuard, LayerId, LayerStorage, PoolRow, RESERVE, ROWS_PER_LAYER, Rc, RefCell, Result,
    TargetStepOrigin, VerifiedRow, Weak, Workspace, allocate, counts, device_bytes, driver_error, slots,
    validate_values,
};

impl<'ctx> Workspace<'ctx> {
    pub(in crate::qwen_forward) fn new(
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        let needed = device_bytes(shape_of(context)).checked_add(RESERVE).ok_or(Error::Overflow)?;
        if context.allocated_bytes().checked_add(needed).is_none_or(|v| v > context.budget_bytes())
            || context.memory_info().map_err(driver_error)?.0 < needed
        {
            return Err(Error::InputAllocation);
        }
        let mut owner = Self::empty(binding, context, failed);
        if let Err(primary) = owner.allocate_owners() {
            if primary == Error::CudaExecution {
                owner.failed.set(true);
            }
            let _ = owner.cleanup();
            return Err(primary);
        }
        Ok(owner)
    }
    fn empty(binding: BindingIdentity, context: &'ctx Context<'ctx>, failed: Rc<Cell<bool>>) -> Self {
        Self {
            context,
            binding,
            failed,
            operands: Vec::new(),
            states: [None, None, None],
            readout: None,
            guard: None,
            ready: Vec::new(),
            active: Weak::new(),
            generation: 0,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native_fused: None,
        }
    }
    // The slot tables, whose bounded metadata is charged separately to host admission.
    fn reserve_slot_tables(&mut self) -> Result<()> {
        let slots = slots(shape_of(self.context));
        self.operands.try_reserve_exact(slots).map_err(|_| Error::InputAllocation)?;
        self.ready.try_reserve_exact(slots).map_err(|_| Error::InputAllocation)?;
        self.operands.resize_with(slots, || [None, None, None, None]);
        self.ready.resize_with(slots, || None);
        // Actual capacities are bounded metadata charged separately to host admission.
        let metadata = self.metadata_bytes()?;
        if metadata > 1024 * 1024 {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }
    fn allocate_owners(&mut self) -> Result<()> {
        self.reserve_slot_tables()?;
        self.allocate_operands()?;
        for state in &mut self.states {
            *state = Some(allocate(self.context, shape_of(self.context).state)?);
        }
        self.readout = Some(allocate(self.context, shape_of(self.context).values)?);
        self.guard = Some(self.context.gdn_state_finite_guard().map_err(driver_error)?);
        if self.context.memory_info().map_err(driver_error)?.0 < RESERVE {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }
    fn allocate_operands(&mut self) -> Result<()> {
        for slot in &mut self.operands {
            for (buffer, count) in slot.iter_mut().zip(counts(shape_of(self.context))) {
                *buffer = Some(allocate(self.context, count)?);
            }
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn begin(
        &mut self,
        binding: &BindingIdentity,
        origin: &TargetStepOrigin,
        chunk: &Rc<()>,
        count: usize,
    ) -> Result<Rc<ActiveLease>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.begin_admissible(binding, count) {
            return Err(Error::IdentityMismatch);
        }
        let generation = self.generation.checked_add(1).ok_or(Error::Overflow)?;
        self.reset_ready();
        let lease = Rc::new(ActiveLease {
            binding: binding.clone(),
            origin: origin.clone(),
            chunk: chunk.clone(),
            generation,
            count,
            valid: Cell::new(true),
        });
        self.generation = generation;
        self.active = Rc::downgrade(&lease);
        Ok(lease)
    }
    fn reset_ready(&mut self) {
        self.ready.iter_mut().for_each(|entry| *entry = None);
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        {
            self.native_fused = None;
        }
    }
    fn begin_admissible(&self, binding: &BindingIdentity, count: usize) -> bool {
        self.binding.matches(binding)
            && (1..=3).contains(&count)
            && self.active.upgrade().is_none()
            && !self.operands.iter().any(|row| row.iter().any(Option::is_none))
            && !self.states.iter().any(Option::is_none)
            && self.readout.is_some()
            && self.guard.is_some()
    }
    pub(in crate::qwen_forward) fn metadata_bytes(&self) -> Result<usize> {
        self.operands
            .capacity()
            .checked_mul(std::mem::size_of::<[Option<DeviceBuffer<'ctx>>; 4]>())
            .and_then(|n| {
                self.ready
                    .capacity()
                    .checked_mul(std::mem::size_of::<Option<Weak<VerifiedRow>>>())
                    .and_then(|bytes| n.checked_add(bytes))
            })
            .and_then(|n| {
                let row = std::mem::size_of::<VerifiedRow>() + 2 * std::mem::size_of::<usize>();
                n.checked_add(slots(shape_of(self.context)) * row)
            })
            .and_then(|n| {
                n.checked_add(
                    std::mem::size_of::<Self>() + std::mem::size_of::<ActiveLease>() + 4 * std::mem::size_of::<usize>(),
                )
            })
            .ok_or(Error::Overflow)
    }
    pub(in super::super) fn check(&self, lease: &Rc<ActiveLease>) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !lease.valid.get()
            || lease.generation != self.generation
            || !Weak::ptr_eq(&self.active, &Rc::downgrade(lease))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn slot(shape: GdnShape, layer: LayerId, index: usize) -> Result<usize> {
        let layer = layer.get() as usize;
        if layer >= shape.layers || layer % shape.interval == shape.interval - 1 || index >= ROWS_PER_LAYER {
            return Err(Error::InvalidDimension);
        }
        Ok((layer - layer / shape.interval) * ROWS_PER_LAYER + index)
    }
    pub(in super::super::super) fn take_layer(
        &mut self,
        lease: &Rc<ActiveLease>,
        start: &GdnChunkStart,
    ) -> Result<LayerStorage<'ctx>> {
        self.validate_take(lease, start)?;
        self.reupload_prior(lease, start.prior())?;
        Ok((
            [
                self.states[0].take().ok_or(Error::IdentityMismatch)?,
                self.states[1].take().ok_or(Error::IdentityMismatch)?,
                self.states[2].take().ok_or(Error::IdentityMismatch)?,
            ],
            self.guard.take().ok_or(Error::IdentityMismatch)?,
        ))
    }
    // The lease is current, the chunk start matches it and the owners to hand out are all present.
    fn validate_take(&self, lease: &Rc<ActiveLease>, start: &GdnChunkStart) -> Result<()> {
        self.check(lease)?;
        start.validate_binding(&self.binding)?;
        if start.count() != lease.count {
            return Err(Error::IdentityMismatch);
        }
        validate_values(start.prior().values(), shape_of(self.context).state)?;
        if self.states.iter().any(Option::is_none) || self.guard.is_none() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    // Immutable device prior occupies state2; state0/1 alone roll.
    pub(in super::super) fn reupload_prior(&mut self, lease: &Rc<ActiveLease>, prior: &GdnPrior) -> Result<()> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(shape_of(self.context).state_bytes()).map_err(|_| Error::InputAllocation)?;
        for value in prior.values() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        self.states[2].as_mut().ok_or(Error::IdentityMismatch)?.copy_from_owned(bytes).map_err(|error| {
            self.failed.set(true);
            lease.refuse();
            driver_error(error)
        })
    }
    pub(in super::super::super) fn return_layer(
        &mut self,
        states: [DeviceBuffer<'ctx>; 3],
        guard: GdnStateFiniteGuard<'ctx>,
    ) -> Result<()> {
        if self.states.iter().any(Option::is_some) || self.guard.is_some() {
            self.failed.set(true);
            return Err(Error::IdentityMismatch);
        }
        self.states = states.map(Some);
        self.guard = Some(guard);
        Ok(())
    }
    pub(in super::super::super) fn row_pool(
        owner: Rc<RefCell<Self>>,
        lease: Rc<ActiveLease>,
        row: &GdnChunkRow,
    ) -> Result<PoolRow<'ctx>> {
        let mut workspace = owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        workspace.check(&lease)?;
        let index = Self::slot(shape_of(workspace.context), row.identity().layer(), row.ordinal())?;
        if row.ordinal() >= lease.count || workspace.ready[index].is_some() {
            return Err(Error::IdentityMismatch);
        }
        if workspace.operands[index].iter().any(Option::is_none) {
            lease.refuse();
            return Err(Error::IdentityMismatch);
        }
        let buffers = std::array::from_fn(|i| workspace.operands[index][i].take());
        drop(workspace);
        Ok(PoolRow { owner, lease, index, buffers })
    }
    pub(in super::super::super) fn take_readout(&mut self, lease: &Rc<ActiveLease>) -> Result<DeviceBuffer<'ctx>> {
        self.check(lease)?;
        self.readout.take().ok_or(Error::IdentityMismatch)
    }
    pub(in super::super::super) fn put_readout(&mut self, buffer: DeviceBuffer<'ctx>) -> Result<()> {
        if self.readout.is_some() || buffer.len() != shape_of(self.context).values * 4 {
            self.failed.set(true);
            return Err(Error::IdentityMismatch);
        }
        self.readout = Some(buffer);
        Ok(())
    }
    pub(in super::super::super) fn record(
        &mut self,
        lease: &Rc<ActiveLease>,
        start: &GdnChunkStart,
        row: GdnChunkRow,
        history: Box<[f32]>,
    ) -> Result<Rc<VerifiedRow>> {
        self.check(lease)?;
        row.validate(start, row.ordinal(), &self.binding)?;
        validate_values(&history, shape_of(self.context).history)?;
        let slot = Self::slot(shape_of(self.context), row.identity().layer(), row.ordinal())?;
        if self.ready[slot].is_some() || self.operands[slot].iter().any(Option::is_none) {
            return Err(Error::IdentityMismatch);
        }
        let proof = Rc::new(VerifiedRow { lease: lease.clone(), start: start.clone(), row, history: Rc::new(history) });
        self.ready[slot] = Some(Rc::downgrade(&proof));
        Ok(proof)
    }
}
