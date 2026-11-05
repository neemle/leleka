//! Moved out of the parent module by STRA-338: fn compute_row, impl ActiveLease, impl VerifiedRow, impl Workspace, impl Drop_for_Workspace, impl ReplaySeal ....

#[allow(unused_imports)]
use super::*;


pub(in super::super) fn compute_row(
    context:&Context<'_>, state:&DeviceBuffer<'_>, operands:[&DeviceBuffer<'_>;4],
    next:&mut DeviceBuffer<'_>, readout:&mut DeviceBuffer<'_>, guard:&mut GdnStateFiniteGuard<'_>,
)->Result<Box<[f32]>>{
    context.gdn_step_from_products_f32(state,operands[0],operands[1],operands[2],operands[3],next,readout).map_err(driver_error)?;
    if !guard.check_next_state(next).map_err(driver_error)? {return Err(Error::NonFinite);}
    download(readout,VALUES)
}
impl ActiveLease {
    pub(in crate::qwen_forward) fn validate(
        &self, binding: &BindingIdentity, origin: &TargetStepOrigin, chunk: &Rc<()>, count: usize,
    ) -> Result<()> {
        if !self.valid.get() || !self.binding.matches(binding) || !self.origin.same_prefix(origin)
            || !Rc::ptr_eq(&self.chunk, chunk) || self.count != count
        { return Err(Error::IdentityMismatch); }
        Ok(())
    }
    pub(in super::super) fn refuse(&self) { self.valid.set(false); }
}
impl VerifiedRow {
    pub(in super::super) fn history(&self) -> &[f32] { &self.history }
    pub(in crate::qwen_forward) fn validate(
        &self, lease: &Rc<ActiveLease>, layer: LayerId, index: usize, identity: TokenLayer,
    ) -> Result<()> {
        if !Rc::ptr_eq(&self.lease, lease) || !lease.valid.get() || self.row.identity() != identity
            || identity.layer() != layer
        { return Err(Error::IdentityMismatch); }
        self.row.validate(&self.start, index, &lease.binding)?;
        validate_values(&self.history, HISTORY_ELEMENTS)
    }
}
impl<'ctx> Workspace<'ctx> {
    pub(in crate::qwen_forward) fn new(binding: BindingIdentity, context: &'ctx Context<'ctx>, failed: Rc<Cell<bool>>) -> Result<Self> {
        let needed = DEVICE_BYTES.checked_add(RESERVE).ok_or(Error::Overflow)?;
        if context.allocated_bytes().checked_add(needed).is_none_or(|v| v > context.budget_bytes())
            || context.memory_info().map_err(driver_error)?.0 < needed
        { return Err(Error::InputAllocation); }
        let mut owner = Self { context, binding, failed, operands: Vec::new(), states: [None,None,None], readout: None, guard: None,
            ready: Vec::new(), active: Weak::new(), generation: 0, #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native_fused: None };
        let allocation = (|| -> Result<()> {
            owner.operands.try_reserve_exact(SLOTS).map_err(|_| Error::InputAllocation)?;
            owner.ready.try_reserve_exact(SLOTS).map_err(|_| Error::InputAllocation)?;
            owner.operands.resize_with(SLOTS, || [None,None,None,None]);
            owner.ready.resize_with(SLOTS, || None);
            // Actual capacities are bounded metadata charged separately to host admission.
            let metadata = owner.metadata_bytes()?;
            if metadata > 1024*1024 { return Err(Error::InputAllocation); }
            for slot in &mut owner.operands {
                for (buffer, count) in slot.iter_mut().zip(COUNTS) { *buffer = Some(allocate(context, count)?); }
            }
            for state in &mut owner.states { *state = Some(allocate(context, STATE_ELEMENTS)?); }
            owner.readout = Some(allocate(context, VALUES)?);
            owner.guard = Some(context.gdn_state_finite_guard().map_err(driver_error)?);
            if context.memory_info().map_err(driver_error)?.0 < RESERVE { return Err(Error::InputAllocation); }
            Ok(())
        })();
        if let Err(primary) = allocation { if primary == Error::CudaExecution { owner.failed.set(true); } let _ = owner.cleanup(); return Err(primary); }
        Ok(owner)
    }
    pub(in crate::qwen_forward) fn begin(&mut self, binding: &BindingIdentity, origin: &TargetStepOrigin, chunk: &Rc<()>, count: usize) -> Result<Rc<ActiveLease>> {
        if self.failed.get() { return Err(Error::CudaExecution); }
        if !self.binding.matches(binding) || !(1..=3).contains(&count) || self.active.upgrade().is_some()
            || self.operands.iter().any(|row| row.iter().any(Option::is_none))
            || self.states.iter().any(Option::is_none) || self.readout.is_none() || self.guard.is_none()
        { return Err(Error::IdentityMismatch); }
        let generation = self.generation.checked_add(1).ok_or(Error::Overflow)?;
        self.ready.iter_mut().for_each(|entry| *entry = None);
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        { self.native_fused = None; }
        let lease = Rc::new(ActiveLease { binding: binding.clone(), origin: origin.clone(), chunk: chunk.clone(), generation, count, valid: Cell::new(true) });
        self.generation = generation; self.active = Rc::downgrade(&lease); Ok(lease)
    }
    pub(in crate::qwen_forward) fn metadata_bytes(&self)->Result<usize>{
        self.operands.capacity().checked_mul(std::mem::size_of::<[Option<DeviceBuffer<'ctx>>;4]>())
            .and_then(|n|self.ready.capacity().checked_mul(std::mem::size_of::<Option<Weak<VerifiedRow>>>()).and_then(|bytes|n.checked_add(bytes)))
            .and_then(|n|n.checked_add(SLOTS*(std::mem::size_of::<VerifiedRow>()+2*std::mem::size_of::<usize>())))
            .and_then(|n|n.checked_add(std::mem::size_of::<Self>()+std::mem::size_of::<ActiveLease>()+4*std::mem::size_of::<usize>()))
            .ok_or(Error::Overflow)
    }
    pub(super) fn check(&self, lease: &Rc<ActiveLease>) -> Result<()> {
        if self.failed.get() { return Err(Error::CudaExecution); }
        if !lease.valid.get() || lease.generation != self.generation || !Weak::ptr_eq(&self.active, &Rc::downgrade(lease)) { return Err(Error::IdentityMismatch); }
        Ok(())
    }
    pub(super) fn slot(layer: LayerId, index: usize) -> Result<usize> {
        let layer = layer.get() as usize;
        if layer >=48 || layer%4 ==3 || index>=3 { return Err(Error::InvalidDimension); }
        Ok((layer-layer/4)*3+index)
    }
    pub(in super::super) fn take_layer(&mut self, lease: &Rc<ActiveLease>, start: &GdnChunkStart) -> Result<LayerStorage<'ctx>> {
        self.check(lease)?; start.validate_binding(&self.binding)?;
        if start.count() != lease.count { return Err(Error::IdentityMismatch); }
        validate_values(start.prior().values(), STATE_ELEMENTS)?;
        if self.states.iter().any(Option::is_none) || self.guard.is_none() { return Err(Error::IdentityMismatch); }
        // Immutable device prior occupies state2; state0/1 alone roll.
        let mut bytes = Vec::new(); bytes.try_reserve_exact(STATE_ELEMENTS*4).map_err(|_| Error::InputAllocation)?;
        for value in start.prior().values() { bytes.extend_from_slice(&value.to_le_bytes()); }
        self.states[2].as_mut().ok_or(Error::IdentityMismatch)?.copy_from_owned(bytes).map_err(|error| { self.failed.set(true); lease.refuse(); driver_error(error) })?;
        Ok(([
            self.states[0].take().ok_or(Error::IdentityMismatch)?,
            self.states[1].take().ok_or(Error::IdentityMismatch)?,
            self.states[2].take().ok_or(Error::IdentityMismatch)?,
        ], self.guard.take().ok_or(Error::IdentityMismatch)?))
    }
    pub(in super::super) fn return_layer(&mut self, states: [DeviceBuffer<'ctx>;3], guard: GdnStateFiniteGuard<'ctx>) -> Result<()> {
        if self.states.iter().any(Option::is_some) || self.guard.is_some() { self.failed.set(true); return Err(Error::IdentityMismatch); }
        self.states = states.map(Some); self.guard = Some(guard); Ok(())
    }
    pub(in super::super) fn row_pool(owner: Rc<RefCell<Self>>, lease: Rc<ActiveLease>, row: &GdnChunkRow) -> Result<PoolRow<'ctx>> {
        let mut workspace = owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        workspace.check(&lease)?;
        let index = Self::slot(row.identity().layer(), row.ordinal())?;
        if row.ordinal() >= lease.count || workspace.ready[index].is_some() { return Err(Error::IdentityMismatch); }
        if workspace.operands[index].iter().any(Option::is_none) { lease.refuse(); return Err(Error::IdentityMismatch); }
        let buffers = std::array::from_fn(|i| workspace.operands[index][i].take());
        drop(workspace);
        Ok(PoolRow { owner, lease, index, buffers })
    }
    pub(in super::super) fn take_readout(&mut self, lease: &Rc<ActiveLease>) -> Result<DeviceBuffer<'ctx>> {
        self.check(lease)?; self.readout.take().ok_or(Error::IdentityMismatch)
    }
    pub(in super::super) fn put_readout(&mut self, buffer: DeviceBuffer<'ctx>) -> Result<()> {
        if self.readout.is_some() || buffer.len()!=VALUES*4 { self.failed.set(true); return Err(Error::IdentityMismatch); }
        self.readout = Some(buffer); Ok(())
    }
    pub(in super::super) fn record(&mut self, lease: &Rc<ActiveLease>, start: &GdnChunkStart, row: GdnChunkRow, history: Box<[f32]>) -> Result<Rc<VerifiedRow>> {
        self.check(lease)?; row.validate(start, row.ordinal(), &self.binding)?; validate_values(&history,HISTORY_ELEMENTS)?;
        let slot = Self::slot(row.identity().layer(),row.ordinal())?;
        if self.ready[slot].is_some() || self.operands[slot].iter().any(Option::is_none) { return Err(Error::IdentityMismatch); }
        let proof=Rc::new(VerifiedRow { lease: lease.clone(), start:start.clone(), row, history:Rc::new(history) });
        self.ready[slot]=Some(Rc::downgrade(&proof)); Ok(proof)
    }
    pub(in crate::qwen_forward) fn replay(&mut self, lease: &Rc<ActiveLease>, rows: &[Rc<VerifiedRow>], mut cancelled: impl FnMut()->bool) -> Result<GdnPrior> {
        self.check(lease)?;
        let last=rows.last().ok_or(Error::IdentityMismatch)?;
        if rows.len()>lease.count { return Err(Error::IdentityMismatch); }
        let start=&last.start; let prior=start.prior();
        let mut state=0usize;
        for (index,row) in rows.iter().enumerate() {
            if cancelled() { return Err(Error::Unsupported(Stage::Executor)); }
            row.validate(lease,prior.layer(),index,row.row.identity())?;
            let slot=Self::slot(prior.layer(),index)?;
            if self.ready[slot].as_ref().and_then(Weak::upgrade).is_none_or(|saved| !Rc::ptr_eq(&saved,row)) { return Err(Error::IdentityMismatch); }
            let input=if index==0 { 2 } else { state };
            let output=if index==0 { 0 } else { 1-state };
            // Re-upload untouched actual prior once per replayed layer. The same
            // third whole owner is immutable throughout its accepted prefix.
            if index==0 {
                let mut bytes=Vec::new();bytes.try_reserve_exact(STATE_ELEMENTS*4).map_err(|_|Error::InputAllocation)?;
                for value in prior.values(){bytes.extend_from_slice(&value.to_le_bytes());}
                self.states[2].as_mut().ok_or(Error::IdentityMismatch)?.copy_from_owned(bytes).map_err(|error| { self.failed.set(true); lease.refuse(); driver_error(error) })?;
            }
            let operands=&self.operands[slot];
            let mut out=self.states[output].take().ok_or(Error::IdentityMismatch)?;
            let operation=(|| -> Result<()> {
                // Preserve the completed full readout finite boundary even on replay.
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                let native_completed = if let Some((generation, program)) = &self.native_fused {
                    if *generation != lease.generation { return Err(Error::IdentityMismatch); }
                    let mut program = program.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
                    program.validate_context(self.context).map_err(driver_error)?;
                    if !program.replay_state_from_products(
                        self.states[input].as_ref().ok_or(Error::IdentityMismatch)?,
                        operands[0].as_ref().ok_or(Error::IdentityMismatch)?,
                        operands[1].as_ref().ok_or(Error::IdentityMismatch)?,
                        operands[2].as_ref().ok_or(Error::IdentityMismatch)?,
                        operands[3].as_ref().ok_or(Error::IdentityMismatch)?, &out,
                        self.readout.as_ref().ok_or(Error::IdentityMismatch)?,
                    ).map_err(driver_error)? { return Err(Error::NonFinite); }
                    // Preserve the actual complete state boundary and whole
                    // readout domain on accepted-prefix replay.
                    if !self.guard.as_mut().ok_or(Error::IdentityMismatch)?
                        .check_next_state(&out).map_err(driver_error)? { return Err(Error::NonFinite); }
                    let _ = download(self.readout.as_ref().ok_or(Error::IdentityMismatch)?, VALUES)?;
                    true
                } else { false };
                #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
                let native_completed = false;
                if !native_completed {
                let _=compute_row(self.context,self.states[input].as_ref().ok_or(Error::IdentityMismatch)?,[
                    operands[0].as_ref().ok_or(Error::IdentityMismatch)?,operands[1].as_ref().ok_or(Error::IdentityMismatch)?,
                    operands[2].as_ref().ok_or(Error::IdentityMismatch)?,operands[3].as_ref().ok_or(Error::IdentityMismatch)?],
                    &mut out,self.readout.as_mut().ok_or(Error::IdentityMismatch)?,self.guard.as_mut().ok_or(Error::IdentityMismatch)?)?;
                }
                Ok(())
            })();
            self.states[output]=Some(out);
            if let Err(primary)=operation { lease.refuse();if primary==Error::CudaExecution{self.failed.set(true);}return Err(primary); }
            state=output;
        }
        if cancelled(){return Err(Error::Unsupported(Stage::Executor));}
        let values=download(self.states[state].as_ref().ok_or(Error::IdentityMismatch)?,STATE_ELEMENTS)?;
        let mut history=Vec::new();history.try_reserve_exact(HISTORY_ELEMENTS).map_err(|_|Error::InputAllocation)?;
        history.extend_from_slice(&last.history);
        GdnPrior::from_verified_prefix(prior, ReplaySeal { lease:lease.clone(), last:last.clone(), count:rows.len() }, values,history.into_boxed_slice())
    }
    pub(in crate::qwen_forward) fn close(mut self)->Result<()> {self.cleanup()}
    pub(super) fn cleanup(&mut self)->Result<()> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        { self.native_fused = None; }
        let mut failure=None;
        if let Some(guard)=self.guard.take() && let Err(error)=guard.close(){self.failed.set(true);failure.get_or_insert(driver_error(error));}
        for row in &mut self.operands {for buffer in row {if let Some(buffer)=buffer.take() && let Err(error)=buffer.release(){self.failed.set(true);failure.get_or_insert(driver_error(error));}}}
        for buffer in self.states.iter_mut().filter_map(Option::take).chain(self.readout.take()) {if let Err(error)=buffer.release(){self.failed.set(true);failure.get_or_insert(driver_error(error));}}
        failure.map_or(Ok(()),Err)
    }
}
impl Drop for Workspace<'_>{fn drop(&mut self){let _=self.cleanup();}}
impl ReplaySeal {
    pub(in super::super) fn validate_prior(&self,prior:&GdnPrior)->Result<u64>{
        if !self.last.start.prior().same_state(prior) || self.count==0 || self.count>self.lease.count
            || self.last.row.ordinal()+1 !=self.count {return Err(Error::IdentityMismatch);}
        self.last.validate(&self.lease,prior.layer(),self.count-1,self.last.row.identity())?;
        prior.next_position().checked_add(self.count as u64).ok_or(Error::Overflow)
    }
}
impl<'ctx> PoolRow<'ctx>{
    pub(in super::super) fn take(&mut self,role:chain::Role)->Result<Option<DeviceBuffer<'ctx>>>{
        let index=match role{chain::Role::Qk=>0,chain::Role::H=>1,chain::Role::Gate=>2,chain::Role::Beta=>3,_=>return Ok(None)};
        self.owner.try_borrow().map_err(|_|Error::IdentityMismatch)?.check(&self.lease)?;
        Ok(Some(self.buffers[index].take().ok_or(Error::IdentityMismatch)?))
    }
    pub(in super::super) fn put(&mut self,role:chain::Role,buffer:DeviceBuffer<'ctx>)->Result<()> {
        if role==chain::Role::Readout { return self.owner.try_borrow_mut().map_err(|_|Error::IdentityMismatch)?.put_readout(buffer); }
        let index=match role{chain::Role::Qk=>0,chain::Role::H=>1,chain::Role::Gate=>2,chain::Role::Beta=>3,_=>return Err(Error::IdentityMismatch)};
        let mut owner=self.owner.try_borrow_mut().map_err(|_|Error::IdentityMismatch)?;
        if owner.operands[self.index][index].is_some() || buffer.len()!=COUNTS[index]*4 {owner.failed.set(true);return Err(Error::IdentityMismatch);}
        owner.operands[self.index][index]=Some(buffer);Ok(())
    }
}
impl Drop for PoolRow<'_>{fn drop(&mut self){
    for index in 0..4 {if let Some(buffer)=self.buffers[index].take(){let role=[chain::Role::Qk,chain::Role::H,chain::Role::Gate,chain::Role::Beta][index];let _=self.put(role,buffer);}}
}}
