//! Private actual device owners for bounded MTP verification, never canonical state.
use super::*;
use super::super::session::{chunk::{GdnChunkRow, GdnChunkStart}, TargetStepOrigin};
use leleka_cuda_driver::GdnStateFiniteGuard;
use std::{cell::{Cell, RefCell}, rc::{Rc, Weak}};

pub(super) fn compute_row(
    context:&Context<'_>, state:&DeviceBuffer<'_>, operands:[&DeviceBuffer<'_>;4],
    next:&mut DeviceBuffer<'_>, readout:&mut DeviceBuffer<'_>, guard:&mut GdnStateFiniteGuard<'_>,
)->Result<Box<[f32]>>{
    context.gdn_step_from_products_f32(state,operands[0],operands[1],operands[2],operands[3],next,readout).map_err(driver_error)?;
    if !guard.check_next_state(next).map_err(driver_error)? {return Err(Error::NonFinite);}
    download(readout,VALUES)
}

pub(in crate::qwen_forward) const DEVICE_BYTES: usize = 18_350_596;
const SLOTS: usize = 36 * 3;
const COUNTS: [usize; 4] = [CHANNELS, CHANNELS, 48, 48];
const RESERVE: usize = 128 * 1024 * 1024;
type LayerStorage<'ctx> = ([DeviceBuffer<'ctx>;3], GdnStateFiniteGuard<'ctx>);

pub(in crate::qwen_forward) struct ActiveLease {
    binding: BindingIdentity,
    origin: TargetStepOrigin,
    chunk: Rc<()>,
    generation: u64,
    count: usize,
    valid: Cell<bool>,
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
    pub(super) fn refuse(&self) { self.valid.set(false); }
}
pub(in crate::qwen_forward) struct VerifiedRow {
    lease: Rc<ActiveLease>,
    start: GdnChunkStart,
    row: GdnChunkRow,
    history: Rc<Box<[f32]>>,
}
impl VerifiedRow {
    pub(super) fn history(&self) -> &[f32] { &self.history }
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

pub(in crate::qwen_forward) struct Workspace<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    failed: Rc<Cell<bool>>,
    operands: Vec<[Option<DeviceBuffer<'ctx>>; 4]>,
    states: [Option<DeviceBuffer<'ctx>>; 3],
    readout: Option<DeviceBuffer<'ctx>>,
    guard: Option<GdnStateFiniteGuard<'ctx>>,
    ready: Vec<Option<Weak<VerifiedRow>>>,
    active: Weak<ActiveLease>,
    generation: u64,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_fused: Option<(u64, Rc<RefCell<leleka_cuda_driver::GdnFusedT1<'ctx>>>)>,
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
    fn check(&self, lease: &Rc<ActiveLease>) -> Result<()> {
        if self.failed.get() { return Err(Error::CudaExecution); }
        if !lease.valid.get() || lease.generation != self.generation || !Weak::ptr_eq(&self.active, &Rc::downgrade(lease)) { return Err(Error::IdentityMismatch); }
        Ok(())
    }
    fn slot(layer: LayerId, index: usize) -> Result<usize> {
        let layer = layer.get() as usize;
        if layer >=48 || layer%4 ==3 || index>=3 { return Err(Error::InvalidDimension); }
        Ok((layer-layer/4)*3+index)
    }
    pub(super) fn take_layer(&mut self, lease: &Rc<ActiveLease>, start: &GdnChunkStart) -> Result<LayerStorage<'ctx>> {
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
    pub(super) fn return_layer(&mut self, states: [DeviceBuffer<'ctx>;3], guard: GdnStateFiniteGuard<'ctx>) -> Result<()> {
        if self.states.iter().any(Option::is_some) || self.guard.is_some() { self.failed.set(true); return Err(Error::IdentityMismatch); }
        self.states = states.map(Some); self.guard = Some(guard); Ok(())
    }
    pub(super) fn row_pool(owner: Rc<RefCell<Self>>, lease: Rc<ActiveLease>, row: &GdnChunkRow) -> Result<PoolRow<'ctx>> {
        let mut workspace = owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        workspace.check(&lease)?;
        let index = Self::slot(row.identity().layer(), row.ordinal())?;
        if row.ordinal() >= lease.count || workspace.ready[index].is_some() { return Err(Error::IdentityMismatch); }
        if workspace.operands[index].iter().any(Option::is_none) { lease.refuse(); return Err(Error::IdentityMismatch); }
        let buffers = std::array::from_fn(|i| workspace.operands[index][i].take());
        drop(workspace);
        Ok(PoolRow { owner, lease, index, buffers })
    }
    pub(super) fn take_readout(&mut self, lease: &Rc<ActiveLease>) -> Result<DeviceBuffer<'ctx>> {
        self.check(lease)?; self.readout.take().ok_or(Error::IdentityMismatch)
    }
    pub(super) fn put_readout(&mut self, buffer: DeviceBuffer<'ctx>) -> Result<()> {
        if self.readout.is_some() || buffer.len()!=VALUES*4 { self.failed.set(true); return Err(Error::IdentityMismatch); }
        self.readout = Some(buffer); Ok(())
    }
    pub(super) fn record(&mut self, lease: &Rc<ActiveLease>, start: &GdnChunkStart, row: GdnChunkRow, history: Box<[f32]>) -> Result<Rc<VerifiedRow>> {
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
    fn cleanup(&mut self)->Result<()> {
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

pub(super) struct ReplaySeal {lease:Rc<ActiveLease>,last:Rc<VerifiedRow>,count:usize}
impl ReplaySeal {
    pub(super) fn validate_prior(&self,prior:&GdnPrior)->Result<u64>{
        if !self.last.start.prior().same_state(prior) || self.count==0 || self.count>self.lease.count
            || self.last.row.ordinal()+1 !=self.count {return Err(Error::IdentityMismatch);}
        self.last.validate(&self.lease,prior.layer(),self.count-1,self.last.row.identity())?;
        prior.next_position().checked_add(self.count as u64).ok_or(Error::Overflow)
    }
}

pub(super) struct PoolRow<'ctx>{owner:Rc<RefCell<Workspace<'ctx>>>,lease:Rc<ActiveLease>,index:usize,buffers:[Option<DeviceBuffer<'ctx>>;4]}
impl<'ctx> PoolRow<'ctx>{
    pub(super) fn take(&mut self,role:chain::Role)->Result<Option<DeviceBuffer<'ctx>>>{
        let index=match role{chain::Role::Qk=>0,chain::Role::H=>1,chain::Role::Gate=>2,chain::Role::Beta=>3,_=>return Ok(None)};
        self.owner.try_borrow().map_err(|_|Error::IdentityMismatch)?.check(&self.lease)?;
        Ok(Some(self.buffers[index].take().ok_or(Error::IdentityMismatch)?))
    }
    pub(super) fn put(&mut self,role:chain::Role,buffer:DeviceBuffer<'ctx>)->Result<()> {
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


// Numerical transport proof only. This helper owns real CUDA buffers and calls
// the same production recurrence; it does not mint Binding/Row/Prefix authority.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod numeric_gpu {
    use super::*;
    use leleka_cuda_driver::Driver;

    struct Numerical<'ctx> {
        prior: Option<DeviceBuffer<'ctx>>,
        rolling: [Option<DeviceBuffer<'ctx>>; 2],
        operands: Vec<[Option<DeviceBuffer<'ctx>>; 4]>,
        readout: Option<DeviceBuffer<'ctx>>,
        guard: Option<GdnStateFiniteGuard<'ctx>>,
    }
    impl<'ctx> Numerical<'ctx> {
        fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
            let mut owner = Self { prior: None, rolling: [None,None], operands: Vec::new(), readout: None, guard: None };
            let operation = (|| -> Result<()> {
                owner.operands.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
                for _ in 0..3 {
                    owner.operands.push([None,None,None,None]);
                    for (buffer,count) in owner.operands.last_mut().ok_or(Error::IdentityMismatch)?.iter_mut().zip(COUNTS) {
                        *buffer=Some(allocate(context,count)?);
                    }
                }
                owner.prior=Some(allocate(context,STATE_ELEMENTS)?);
                for state in &mut owner.rolling {*state=Some(allocate(context,STATE_ELEMENTS)?);}
                owner.readout=Some(allocate(context,VALUES)?);
                owner.guard=Some(context.gdn_state_finite_guard().map_err(driver_error)?);
                Ok(())
            })();
            if let Err(primary)=operation {let _=owner.close();return Err(primary);}
            Ok(owner)
        }
        fn row(&mut self,context:&Context<'_>,index:usize,input:Option<usize>,output:usize)->Result<Box<[f32]>> {
            let mut next=self.rolling[output].take().ok_or(Error::IdentityMismatch)?;
            let operation=(|| {
                let state=match input {Some(slot)=>self.rolling[slot].as_ref(),None=>self.prior.as_ref()}.ok_or(Error::IdentityMismatch)?;
                let row=self.operands.get(index).ok_or(Error::IdentityMismatch)?;
                compute_row(context,state,[row[0].as_ref().ok_or(Error::IdentityMismatch)?,row[1].as_ref().ok_or(Error::IdentityMismatch)?,
                    row[2].as_ref().ok_or(Error::IdentityMismatch)?,row[3].as_ref().ok_or(Error::IdentityMismatch)?],
                    &mut next,self.readout.as_mut().ok_or(Error::IdentityMismatch)?,self.guard.as_mut().ok_or(Error::IdentityMismatch)?)
            })();
            self.rolling[output]=Some(next);
            operation
        }
        fn close(&mut self)->Result<()> {
            let mut primary=None;
            if let Some(guard)=self.guard.take() && let Err(error)=guard.close(){primary.get_or_insert(driver_error(error));}
            for row in &mut self.operands {for buffer in row {if let Some(buffer)=buffer.take() && let Err(error)=buffer.release(){primary.get_or_insert(driver_error(error));}}}
            for buffer in self.rolling.iter_mut().filter_map(Option::take).chain(self.prior.take()).chain(self.readout.take()) {
                if let Err(error)=buffer.release(){primary.get_or_insert(driver_error(error));}
            }
            primary.map_or(Ok(()),Err)
        }
    }
    impl Drop for Numerical<'_>{fn drop(&mut self){let _=self.close();}}
    fn write(buffer:&mut DeviceBuffer<'_>,values:&[f32])->Result<()> {
        let mut bytes=Vec::new();bytes.try_reserve_exact(values.len()*4).map_err(|_|Error::InputAllocation)?;
        for value in values {bytes.extend_from_slice(&value.to_le_bytes());}
        buffer.copy_from_owned(bytes).map_err(driver_error)
    }
    // Literal old five-input native recurrence, including its complete state
    // D2H finite check BEFORE readout. Always called before candidate execution.
    fn original(context:&Context<'_>,state:&[f32],row:&[Vec<f32>;4])->Result<CandidatePair> {
        let mut buffers=Vec::new();buffers.try_reserve_exact(8).map_err(|_|Error::InputAllocation)?;
        let operation=(|| -> Result<CandidatePair> {
            for values in [state,&row[0][..2048],&row[0][2048..4096],&row[1][4096..],&row[2],&row[3]] {buffers.push(upload(context,values)?);}
            let mut next=allocate(context,STATE_ELEMENTS)?;
            let mut readout=allocate(context,VALUES)?;
            let run=(|| {
                context.gdn_step_f32(&buffers[0],&buffers[1],&buffers[2],&buffers[3],&buffers[4],&buffers[5],&mut next,&mut readout).map_err(driver_error)?;
                Ok((download(&next,STATE_ELEMENTS)?,download(&readout,VALUES)?))
            })();
            buffers.push(next);buffers.push(readout);run
        })();
        let mut cleanup=None;
        for buffer in buffers {if let Err(error)=buffer.release(){cleanup.get_or_insert(driver_error(error));}}
        operation.and_then(|pair|cleanup.map_or(Ok(pair),Err))
    }
    fn exact(actual:&[f32],expected:&[f32],words:&mut usize)->Result<()> {
        if actual.len()!=expected.len() || actual.iter().zip(expected).any(|(a,b)|a.to_bits()!=b.to_bits()){return Err(Error::IdentityMismatch);}
        *words=words.checked_add(actual.len()).ok_or(Error::Overflow)?;Ok(())
    }
    fn rows(signed_zero:bool)->[[Vec<f32>;4];3] {
        std::array::from_fn(|row|std::array::from_fn(|role| {
            (0..COUNTS[role]).map(|index| {
                if signed_zero && role<2 {if (index+row)%2==0 {-0.0}else{0.0}}
                else {match role {
                    0=>((index%17) as f32-8.0)/128.0+(row as f32)/256.0,
                    1=>((index%23) as f32-11.0)/64.0-(row as f32)/128.0,
                    2=>0.875+(index%2) as f32/16.0,
                    _=>0.25+(row as f32)/16.0,
                }}
            }).collect()
        }))
    }
    #[test]
    #[ignore = "Root runs only this changed exact-device journal recurrence boundary"]
    fn original_first_three_rows_and_each_accepted_replay_full_state_finite_abort_cleanup() {
        assert_eq!(std::env::var("LELEKA_STRA169_RUN_GDN_MTP_JOURNAL").as_deref(),Ok("yes"));
        let driver=Driver::load().unwrap();let device=driver.device(0).unwrap();
        let context=device.create_context(192*1024*1024).unwrap();
        let mut owner=None;
        let operation=(|| -> Result<(usize,usize)> {
            let mut words=0usize;let mut guards=0usize;
            for signed_zero in [false,true] {
                let prior:Vec<f32>=(0..STATE_ELEMENTS).map(|index| {
                    if signed_zero {if index%2==0 {-0.0}else{0.0}} else {((index%19)as f32-9.0)/1024.0}
                }).collect();
                let inputs=rows(signed_zero);
                let mut expected=Vec::new();expected.try_reserve_exact(3).map_err(|_|Error::InputAllocation)?;
                // All three genuine causal old results FIRST, not fitted to candidate.
                for row in &inputs {
                    let previous=expected.last().map(|pair:&CandidatePair|pair.0.as_ref()).unwrap_or(&prior);
                    expected.push(original(&context,previous,row)?);
                }
                if owner.is_none(){owner=Some(Numerical::new(&context)?);}
                let workspace=owner.as_mut().ok_or(Error::IdentityMismatch)?;
                write(workspace.prior.as_mut().ok_or(Error::IdentityMismatch)?,&prior)?;
                for (buffers,row) in workspace.operands.iter_mut().zip(&inputs) {
                    for (buffer,values) in buffers.iter_mut().zip(row){write(buffer.as_mut().ok_or(Error::IdentityMismatch)?,values)?;}
                }
                let before=workspace.prior.as_ref().ok_or(Error::IdentityMismatch)?.copy_to_owned(STATE_ELEMENTS*4).map_err(driver_error)?;
                // Provisional full T3, then discard/replay each real accepted length.
                for (index,pair) in expected.iter().enumerate() {
                    let output=index%2;
                    let actual=workspace.row(&context,index,index.checked_sub(1).map(|n|n%2),output)?;
                    exact(&actual,&pair.1,&mut words)?;
                }
                for accepted in 1..=3 {
                    for (index,pair) in expected.iter().take(accepted).enumerate() {
                        let actual=workspace.row(&context,index,index.checked_sub(1).map(|n|n%2),index%2)?;
                        exact(&actual,&pair.1,&mut words)?;
                    }
                    let actual=download(workspace.rolling[(accepted-1)%2].as_ref().ok_or(Error::IdentityMismatch)?,STATE_ELEMENTS)?;
                    exact(&actual,&expected[accepted-1].0,&mut words)?;
                }
                let after=workspace.prior.as_ref().ok_or(Error::IdentityMismatch)?.copy_to_owned(STATE_ELEMENTS*4).map_err(driver_error)?;
                if before!=after {return Err(Error::IdentityMismatch);}
                guards+=1; // Abort/rejected prefix scratch never mutated the actual prior.
                for bad in [17usize,STATE_ELEMENTS-17] {
                    let state=workspace.rolling[0].as_mut().ok_or(Error::IdentityMismatch)?;
                    state.copy_from_range(bad*4,&f32::NAN.to_le_bytes()).map_err(driver_error)?;
                    if !matches!(download(state,STATE_ELEMENTS),Err(Error::NonFinite)) {return Err(Error::IdentityMismatch);}
                    if workspace.guard.as_mut().ok_or(Error::IdentityMismatch)?.check_next_state(state).map_err(driver_error)? {return Err(Error::IdentityMismatch);}
                    guards+=1;
                    write(state,&expected[0].0)?;
                    if !workspace.guard.as_mut().ok_or(Error::IdentityMismatch)?.check_next_state(state).map_err(driver_error)? {return Err(Error::IdentityMismatch);}
                    guards+=1;
                }
                // A valid row after the final late nonfinite refusal resets guard status.
                let actual=workspace.row(&context,0,None,0)?;
                exact(&actual,&expected[0].1,&mut words)?;
                exact(&download(workspace.rolling[0].as_ref().ok_or(Error::IdentityMismatch)?,STATE_ELEMENTS)?,&expected[0].0,&mut words)?;
            }
            Ok((words,guards))
        })();
        let cleanup=owner.take().map(|mut owner|owner.close()).transpose();
        drop(owner);
        let allocated=context.allocated_bytes();let close=context.close();
        // Cleanup and Context close precede every final quality assertion.
        assert!(cleanup.is_ok());assert_eq!(allocated,0);assert!(close.is_ok());
        assert_eq!(operation.unwrap(),(6_414_336,10));
        println!("GDN_MTP_JOURNAL exact_words=6414336 guards=10 allocated=0 numerical_only=true");
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> Workspace<'ctx> {
    pub(super) fn bind_native_fused(
        &mut self, lease: &Rc<ActiveLease>,
        program: Rc<RefCell<leleka_cuda_driver::GdnFusedT1<'ctx>>>,
    ) -> Result<()> {
        self.check(lease)?;
        program.try_borrow().map_err(|_| Error::IdentityMismatch)?
            .validate_context(self.context).map_err(driver_error)?;
        if let Some((generation, current)) = &self.native_fused {
            if *generation != lease.generation || !Rc::ptr_eq(current, &program) {
                return Err(Error::IdentityMismatch);
            }
        } else { self.native_fused = Some((lease.generation, program)); }
        Ok(())
    }
}
