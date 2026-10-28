//! One actual outer-layer recurrence. Host state is published only at its seal.
use super::super::session::chunk::{GdnChunkRow, GdnChunkSeal, GdnChunkStart};
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::session::chunk::GdnChunkMicro;
use super::*;
use leleka_cuda_driver::{GdnRowQueue, GdnStateFiniteGuard};
use std::{cell::Cell, rc::Rc};

fn mirror_reuse_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LELEKA_PREFILL_GDN_MIRROR").map_or(true, |v| v != "0"))
}
pub(in crate::qwen_forward) const CHUNK_DEVICE_CHARGE: usize = 2 * STATE_ELEMENTS * 4 + 4;

pub(in crate::qwen_forward) struct ChunkEdge {
    row: GdnChunkRow,
    verified: Option<Rc<super::verification::VerifiedRow>>,
}
impl ChunkEdge {
    pub(in crate::qwen_forward) fn into_parts(self) -> (GdnChunkRow, Option<Rc<super::verification::VerifiedRow>>) { (self.row, self.verified) }
    pub(in crate::qwen_forward) fn into_row(self) -> GdnChunkRow {
        self.row
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn micro_rows(micro: &GdnChunkMicro) -> Result<Vec<GdnChunkRow>> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(micro.len())
        .map_err(|_| Error::InputAllocation)?;
    for local in 0..micro.len() {
        rows.push(micro.row(local)?.clone());
    }
    Ok(rows)
}

pub(super) struct ChunkReadout<'ctx> {
    context: &'ctx Context<'ctx>,
    failed: Rc<Cell<bool>>,
    row: Rc<()>,
    identity: TokenLayer,
    scope: Rc<()>,
    buffer: Option<DeviceBuffer<'ctx>>,
    values: Option<Box<[f32]>>,
    verification: Option<Rc<std::cell::RefCell<super::verification::Workspace<'ctx>>>>,
}
impl<'ctx> ChunkReadout<'ctx> {
    pub(super) fn into_parts(
        mut self,
        context: &Context<'_>,
        failed: &Rc<Cell<bool>>,
        row: &GdnChunkRow,
        scope: &Rc<()>,
    ) -> Result<(DeviceBuffer<'ctx>, Box<[f32]>)> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !std::ptr::eq(self.context, context)
            || !Rc::ptr_eq(&self.failed, failed)
            || !row.matches_readout(&self.row, self.identity)
            || !Rc::ptr_eq(&self.scope, scope)
        {
            return Err(Error::IdentityMismatch);
        }
        if self.buffer.as_ref().is_none_or(|b| b.len() != VALUES * 4) {
            return Err(Error::InvalidDimension);
        }
        validate_values(
            self.values.as_deref().ok_or(Error::IdentityMismatch)?,
            VALUES,
        )?;
        Ok((
            self.buffer.take().ok_or(Error::IdentityMismatch)?,
            self.values.take().ok_or(Error::IdentityMismatch)?,
        ))
    }
}
impl Drop for ChunkReadout<'_> {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            let cleanup = if let Some(owner) = &self.verification {
                owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch).and_then(|mut owner| owner.put_readout(buffer))
            } else { buffer.release().map_err(driver_error) };
            if cleanup.is_err() { self.failed.set(true); }
        }
    }
}

pub(in crate::qwen_forward) struct GdnChunkDevice<'ctx> {
    context: &'ctx Context<'ctx>,
    failed: Rc<Cell<bool>>,
    start: GdnChunkStart,
    state: Option<DeviceBuffer<'ctx>>,
    next: Option<DeviceBuffer<'ctx>>,
    guard: Option<GdnStateFiniteGuard<'ctx>>,
    history: Option<Box<[f32]>>,
    cursor: usize,
    inflight: bool,
    valid: bool,
    verification: Option<(Rc<std::cell::RefCell<super::verification::Workspace<'ctx>>>, Rc<super::verification::ActiveLease>)>,
    verified_rows: Vec<Rc<super::verification::VerifiedRow>>,
    initial: Option<DeviceBuffer<'ctx>>,
    // Explicit opt-in closed row queue; absent unless `enable_row_queue` ran.
    queue: Option<GdnRowQueue<'ctx>>,
    queue_enabled: bool,
}
impl<'ctx> GdnChunkDevice<'ctx> {
    pub(in crate::qwen_forward) fn new(
        binding: &ModelBinding,
        current: &Context<'_>,
        cache: &DenseWeightCache<'ctx>,
        start: GdnChunkStart,
    ) -> Result<Self> {
        let context = cache.retained_context(binding, current)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        start.validate_binding(&binding.identity())?;
        validate_values(start.prior().values(), STATE_ELEMENTS)?;
        validate_values(start.prior().history(), HISTORY_ELEMENTS)?;
        preflight_budget(
            context.budget_bytes(),
            context
                .allocated_bytes()
                .checked_add(CHUNK_DEVICE_CHARGE)
                .ok_or(Error::Overflow)?,
        )?;
        let mut owner = Self {
            context,
            failed,
            start,
            state: None,
            next: None,
            guard: None,
            history: None,
            cursor: 0,
            inflight: false,
            valid: true,
            verification: None,
            verified_rows: Vec::new(),
            initial: None,
            queue: None,
            queue_enabled: false,
        };
        let operation = (|| {
            let mut history = Vec::new();
            history
                .try_reserve_exact(HISTORY_ELEMENTS)
                .map_err(|_| Error::InputAllocation)?;
            history.extend_from_slice(owner.start.prior().history());
            owner.history = Some(history.into_boxed_slice());
            // One canonical upload per layer/chunk, even on an old mirror hit.
            // No position-only key or intermediate host state is manufactured.
            // LELEKA_PREFILL_GDN_MIRROR=0: always upload the canonical host values (the A/B arm)
            let resident = if mirror_reuse_enabled() {
                cache
                    .gdn_mirror(binding, owner.start.prior().layer().get(), context)?
                    .take_resident_for(owner.start.prior(), cache)?
            } else {
                None
            };
            owner.state = Some(match resident {
                Some(buffer) => buffer,
                None => upload(context, owner.start.prior().values())?,
            });
            owner.next = Some(cache.take_gdn_scratch(context, STATE_ELEMENTS * 4)?);
            owner.guard = Some(cache.take_gdn_guard(binding, context)?);
            Ok(())
        })();
        if let Err(primary) = operation {
            owner.note(primary);
            let _ = owner.cleanup();
            return Err(primary);
        }
        Ok(owner)
    }
    pub(in crate::qwen_forward) fn new_verification(
        binding: &ModelBinding, current: &Context<'_>, cache: &DenseWeightCache<'ctx>, start: GdnChunkStart,
        lease: Rc<super::verification::ActiveLease>,
    ) -> Result<Self> {
        let context = cache.retained_context(binding, current)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        let workspace = cache.gdn_verification_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
        validate_values(start.prior().history(), HISTORY_ELEMENTS)?;
        let mut history = Vec::new(); history.try_reserve_exact(HISTORY_ELEMENTS).map_err(|_|Error::InputAllocation)?;
        history.extend_from_slice(start.prior().history());
        let mut verified_rows = Vec::new(); verified_rows.try_reserve_exact(start.count()).map_err(|_|Error::InputAllocation)?;
        let ([state,next,initial],guard) = workspace.try_borrow_mut().map_err(|_|Error::IdentityMismatch)?.take_layer(&lease,&start)?;
        Ok(Self { context, failed, start, state:Some(state),next:Some(next),guard:Some(guard),history:Some(history.into_boxed_slice()),
            cursor:0,inflight:false,valid:true,verification:Some((workspace,lease)),verified_rows,initial:Some(initial),
            queue:None,queue_enabled:false })
    }
    pub(super) fn verification_pool(&self, row:&GdnChunkRow)->Result<Option<super::verification::PoolRow<'ctx>>> {
        if self.verification.is_none(){return Ok(None);}
        self.validate_row(row,&self.start.binding(),self.context)?;
        self.verification.as_ref().map(|(owner,lease)|super::verification::Workspace::row_pool(owner.clone(),lease.clone(),row)).transpose()
    }
    pub(in crate::qwen_forward) fn is_verification(&self)->bool {self.verification.is_some()}
    fn note(&mut self, error: Error) {
        self.valid = false;
        if let Some((_,lease))=&self.verification { lease.refuse(); }
        if error == Error::CudaExecution {
            self.failed.set(true);
        }
    }
    pub(super) fn refuse(&mut self, error: Error) {
        self.note(error);
    }
    pub(super) fn validate_row(
        &self,
        row: &GdnChunkRow,
        binding: &BindingIdentity,
        context: &Context<'_>,
    ) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.valid || self.inflight || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        row.validate(&self.start, self.cursor, binding)
    }
    /// Explicit opt-in for the closed one-drain row queue. Verification rows
    /// keep their fixed pool path; the scalar chain stays the default.
    pub(in crate::qwen_forward) fn enable_row_queue(&mut self) -> Result<()> {
        if self.verification.is_some() || !self.valid || self.inflight {
            return Err(Error::IdentityMismatch);
        }
        self.queue_enabled = true;
        Ok(())
    }
    pub(super) fn row_queue_enabled(&self) -> bool {
        self.queue_enabled && self.verification.is_none()
    }
    /// Lend the persistent queue for one row; `put_row_queue` returns it. The
    /// first call creates and charges it. A queue lost on an error path is
    /// simply closed by Drop and recreated by the next row.
    pub(super) fn take_row_queue(&mut self) -> Result<GdnRowQueue<'ctx>> {
        if !self.row_queue_enabled() {
            return Err(Error::IdentityMismatch);
        }
        match self.queue.take() {
            Some(queue) => Ok(queue),
            None => self.context.gdn_row_queue().map_err(|error| {
                let error = driver_error(error);
                self.note(error);
                error
            }),
        }
    }
    pub(super) fn put_row_queue(&mut self, queue: GdnRowQueue<'ctx>) {
        if queue.is_failed() || self.queue.is_some() {
            self.failed.set(true);
            return;
        }
        self.queue = Some(queue);
    }
    /// The authenticated current-state and next-state owners for one queued
    /// recurrence. Nothing is mutated; the step only becomes `inflight` after a
    /// clean complete drain (`complete_queued_step`).
    pub(super) fn queue_operands(
        &self,
        row: &GdnChunkRow,
    ) -> Result<(&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>)> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        if !self.row_queue_enabled() {
            return Err(Error::IdentityMismatch);
        }
        Ok((
            self.state.as_ref().ok_or(Error::IdentityMismatch)?,
            self.next.as_ref().ok_or(Error::IdentityMismatch)?,
        ))
    }
    pub(super) fn complete_queued_step(&mut self, row: &GdnChunkRow) -> Result<()> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        if !self.row_queue_enabled() {
            return Err(Error::IdentityMismatch);
        }
        self.inflight = true;
        Ok(())
    }
    /// The authenticated prior-state and final-state owners for one batched
    /// Strata-prefill step over `rows`, which must be the next consecutive
    /// rows of this chunk starting at the cursor. Nothing is mutated; verification
    /// devices keep their per-row pool path and refuse batches.
    pub(super) fn batch_operands(
        &self,
        rows: &[GdnChunkRow],
    ) -> Result<(&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>)> {
        if rows.is_empty() {
            return Err(Error::IdentityMismatch);
        }
        for (offset, row) in rows.iter().enumerate() {
            let cursor = self.cursor.checked_add(offset).ok_or(Error::Overflow)?;
            self.validate_batch_row(row, cursor)?;
        }
        Ok((
            self.state.as_ref().ok_or(Error::IdentityMismatch)?,
            self.next.as_ref().ok_or(Error::IdentityMismatch)?,
        ))
    }
    fn validate_batch_row(&self, row: &GdnChunkRow, cursor: usize) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.valid || self.inflight || self.verification.is_some() {
            return Err(Error::IdentityMismatch);
        }
        row.validate(&self.start, cursor, &self.start.binding())
    }
    /// Genuine current micro-window operands: the micro must be exactly this
    /// chunk's next rows from the cursor (its own capability checks), then the
    /// ordinary consecutive-row validation applies.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn micro_operands(
        &self,
        micro: &GdnChunkMicro,
        binding: &BindingIdentity,
    ) -> Result<(&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>)> {
        micro.validate(&self.start, self.cursor, binding)?;
        self.batch_operands(&micro_rows(micro)?)
    }
    /// Adopt the final state of a micro-window batch that drained clean; the
    /// edges are the micro's own genuine rows.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn finish_micro(
        &mut self,
        micro: &GdnChunkMicro,
        binding: &BindingIdentity,
        history: Box<[f32]>,
    ) -> Result<Vec<ChunkEdge>> {
        micro.validate(&self.start, self.cursor, binding)?;
        self.finish_batch(micro_rows(micro)?, history)
    }
    /// Adopt the final state of a batch that drained clean: the separate `next`
    /// owner becomes the chunk state, the history becomes the batch's canonical
    /// next history, the cursor advances over all rows, and only now are the
    /// row edges minted. No mid-chunk state exists to relabel.
    pub(super) fn finish_batch(
        &mut self,
        rows: Vec<GdnChunkRow>,
        history: Box<[f32]>,
    ) -> Result<Vec<ChunkEdge>> {
        if rows.is_empty() {
            return Err(Error::IdentityMismatch);
        }
        for (offset, row) in rows.iter().enumerate() {
            let cursor = self.cursor.checked_add(offset).ok_or(Error::Overflow)?;
            self.validate_batch_row(row, cursor)?;
        }
        validate_values(&history, HISTORY_ELEMENTS)?;
        if self.state.is_none() || self.next.is_none() {
            return Err(Error::IdentityMismatch);
        }
        let cursor = self.cursor.checked_add(rows.len()).ok_or(Error::Overflow)?;
        let mut edges = Vec::new();
        edges
            .try_reserve_exact(rows.len())
            .map_err(|_| Error::InputAllocation)?;
        std::mem::swap(&mut self.state, &mut self.next);
        self.history = Some(history);
        self.cursor = cursor;
        self.inflight = false;
        edges.extend(rows.into_iter().map(|row| ChunkEdge { row, verified: None }));
        Ok(edges)
    }
    pub(super) fn history(&self) -> Result<&[f32]> {
        if let Some(row)=self.verified_rows.last() { return Ok(row.history()); }
        self.history.as_deref().ok_or(Error::IdentityMismatch)
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn compute(
        &mut self,
        row: &GdnChunkRow,
        scope: Rc<()>,
        inputs: [&[f32]; 5],
    ) -> Result<ChunkReadout<'ctx>> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        for (values, count) in inputs.into_iter().zip([2048, 2048, VALUES, 48, 48]) {
            validate_values(values, count)?;
        }
        preflight_budget(self.context.budget_bytes(), self.context.allocated_bytes())?;
        let mut temporary = Vec::new();
        temporary
            .try_reserve_exact(5)
            .map_err(|_| Error::InputAllocation)?;
        let mut output = None;
        let operation = (|| {
            for values in inputs {
                temporary.push(upload(self.context, values)?);
            }
            output = Some(allocate(self.context, VALUES)?);
            self.context
                .gdn_step_f32(
                    self.initial.as_ref().filter(|_| self.cursor==0).or(self.state.as_ref()).ok_or(Error::IdentityMismatch)?,
                    &temporary[0],
                    &temporary[1],
                    &temporary[2],
                    &temporary[3],
                    &temporary[4],
                    self.next.as_mut().ok_or(Error::IdentityMismatch)?,
                    output.as_mut().ok_or(Error::IdentityMismatch)?,
                )
                .map_err(driver_error)?;
            // Preserve earliest full-state refusal before readout or any later operation.
            if !self
                .guard
                .as_mut()
                .ok_or(Error::IdentityMismatch)?
                .check_next_state(self.next.as_ref().ok_or(Error::IdentityMismatch)?)
                .map_err(driver_error)?
            {
                return Err(Error::NonFinite);
            }
            download(output.as_ref().ok_or(Error::IdentityMismatch)?, VALUES)
        })();
        let mut cleanup = None;
        for buffer in temporary {
            if let Err(error) = buffer.release() {
                self.failed.set(true);
                cleanup.get_or_insert(driver_error(error));
            }
        }
        let result = operation.and_then(|values| cleanup.map_or(Ok(values), Err));
        match result {
            Ok(values) => {
                self.inflight = true;
                Ok(ChunkReadout {
                    context: self.context,
                    failed: self.failed.clone(),
                    row: row.readout_key(),
                    identity: row.identity(),
                    scope,
                    buffer: output.take(),
                    values: Some(values),
                    verification: None,
                })
            }
            Err(primary) => {
                self.note(primary);
                if let Some(buffer) = output
                    && buffer.release().is_err()
                {
                    self.failed.set(true);
                }
                Err(primary)
            }
        }
    }
    pub(super) fn compute_borrowed(
        &mut self,
        row: &GdnChunkRow,
        inputs: super::chain::RecurrenceBorrow<'_, 'ctx>,
    ) -> Result<ChunkReadout<'ctx>> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        let (scope, [qk, h, gate, beta]) =
            inputs.into_parts(self.context, &self.start.binding(), &self.failed, row)?;
        preflight_budget(self.context.budget_bytes(), self.context.allocated_bytes())?;
        let mut output = None;
        let operation = (|| {
            output = Some(if let Some((workspace,lease))=&self.verification {
                workspace.try_borrow_mut().map_err(|_|Error::IdentityMismatch)?.take_readout(lease)?
            } else { allocate(self.context, VALUES)? });
            if self.verification.is_some(){
                return super::verification::compute_row(self.context,
                    self.initial.as_ref().filter(|_|self.cursor==0).or(self.state.as_ref()).ok_or(Error::IdentityMismatch)?,
                    [qk,h,gate,beta],self.next.as_mut().ok_or(Error::IdentityMismatch)?,
                    output.as_mut().ok_or(Error::IdentityMismatch)?,self.guard.as_mut().ok_or(Error::IdentityMismatch)?);
            }
            // The driver admits these actual whole producers, then derives
            // only fixed Q/K/V subspans. No view/handle is fabricated here.
            self.context
                .gdn_step_from_products_f32(
                    self.initial.as_ref().filter(|_| self.cursor==0).or(self.state.as_ref()).ok_or(Error::IdentityMismatch)?,
                    qk,
                    h,
                    gate,
                    beta,
                    self.next.as_mut().ok_or(Error::IdentityMismatch)?,
                    output.as_mut().ok_or(Error::IdentityMismatch)?,
                )
                .map_err(driver_error)?;
            // Identical full-state refusal precedes readout and all consumers.
            if !self
                .guard
                .as_mut()
                .ok_or(Error::IdentityMismatch)?
                .check_next_state(self.next.as_ref().ok_or(Error::IdentityMismatch)?)
                .map_err(driver_error)?
            {
                return Err(Error::NonFinite);
            }
            download(output.as_ref().ok_or(Error::IdentityMismatch)?, VALUES)
        })();
        match operation {
            Ok(values) => {
                self.inflight = true;
                Ok(ChunkReadout {
                    context: self.context,
                    failed: self.failed.clone(),
                    row: row.readout_key(),
                    identity: row.identity(),
                    scope,
                    buffer: output.take(),
                    values: Some(values),
                    verification: self.verification.as_ref().map(|(workspace,_)|workspace.clone()),
                })
            }
            Err(primary) => {
                self.note(primary);
                if let Some(buffer) = output {
                    let cleanup=if let Some((workspace,_))=&self.verification {
                        workspace.try_borrow_mut().map_err(|_|Error::IdentityMismatch).and_then(|mut owner|owner.put_readout(buffer))
                    } else {buffer.release().map_err(driver_error)};
                    if cleanup.is_err(){self.failed.set(true);}
                }
                Err(primary)
            }
        }
    }
    pub(super) fn finish_row(
        &mut self,
        row: GdnChunkRow,
        history: Box<[f32]>,
    ) -> Result<ChunkEdge> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.valid || !self.inflight {
            return Err(Error::IdentityMismatch);
        }
        row.validate(&self.start, self.cursor, &self.start.binding())?;
        validate_values(&history, HISTORY_ELEMENTS)?;
        if let Some((workspace,lease))=&self.verification {
            let proof=workspace.try_borrow_mut().map_err(|_|Error::IdentityMismatch)?.record(lease,&self.start,row.clone(),history)?;
            self.verified_rows.push(proof.clone());
            std::mem::swap(&mut self.state,&mut self.next);
            self.history=None;self.cursor=self.cursor.checked_add(1).ok_or(Error::Overflow)?;self.inflight=false;
            return Ok(ChunkEdge {row,verified:Some(proof)});
        }
        std::mem::swap(&mut self.state, &mut self.next);
        self.history = Some(history);
        self.cursor = self.cursor.checked_add(1).ok_or(Error::Overflow)?;
        self.inflight = false;
        Ok(ChunkEdge { row, verified: None })
    }
    pub(in crate::qwen_forward) fn finish(
        mut self,
        seal: GdnChunkSeal,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
    ) -> Result<GdnPrior> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Gdn,
        );
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.valid || self.inflight {
            return Err(Error::IdentityMismatch);
        }
        seal.validate(&self.start, self.cursor)?;
        cache.retained_context(binding, self.context)?;
        // `from_chunk_boundary` below scans the same values for finiteness; with the pool switch the first scan (in `download`) is skipped.
        let values = if pool_enabled() {
            download_unchecked(self.state.as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?
        } else {
            download(self.state.as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?
        };
        let prior = GdnPrior::from_chunk_boundary(
            self.start.prior(),
            &seal,
            values,
            self.history.take().ok_or(Error::IdentityMismatch)?,
        )?;
        // Complete scratch/guard cleanup before adopting a live mirror identity.
        if let Some(next) = self.next.take() {
            cache.return_gdn_scratch(next).inspect_err(|_| self.failed.set(true))?;
        }
        if let Some(guard) = self.guard.take() {
            cache.return_gdn_guard(guard).inspect_err(|_| self.failed.set(true))?;
        }
        let mut mirror = cache.gdn_mirror(binding, prior.layer().get(), self.context)?;
        let buffer = self.state.take().ok_or(Error::IdentityMismatch)?;
        mirror.adopt_chunk(self.context, buffer, &prior, cache)?;
        self.valid = false;
        Ok(prior)
    }
    pub(in crate::qwen_forward) fn finish_verification(mut self, seal:GdnChunkSeal, binding:&ModelBinding, cache:&DenseWeightCache<'ctx>)->Result<()> {
        if self.failed.get(){return Err(Error::CudaExecution);}
        if !self.valid || self.inflight || self.verification.is_none() || self.verified_rows.len()!=self.cursor {return Err(Error::IdentityMismatch);}
        seal.validate(&self.start,self.cursor)?;cache.retained_context(binding,self.context)?;
        self.return_verification_owners()?;self.valid=false;Ok(())
    }
    fn return_verification_owners(&mut self)->Result<()> {
        let Some((workspace,_))=self.verification.as_ref() else {return Ok(());};
        if self.state.is_none() || self.next.is_none() || self.initial.is_none() || self.guard.is_none() {
            self.failed.set(true);return Err(Error::IdentityMismatch);
        }
        let mut workspace=workspace.try_borrow_mut().map_err(|_|Error::IdentityMismatch)?;
        workspace.return_layer([self.state.take().ok_or(Error::IdentityMismatch)?,
            self.next.take().ok_or(Error::IdentityMismatch)?,self.initial.take().ok_or(Error::IdentityMismatch)?],
            self.guard.take().ok_or(Error::IdentityMismatch)?)
    }
    fn cleanup(&mut self) -> Result<()> {
        self.valid = false;
        let mut queue_error = None;
        if let Some(queue) = self.queue.take()
            && let Err(e) = queue.close()
        {
            self.failed.set(true);
            queue_error = Some(driver_error(e));
        }
        if self.verification.is_some() && self.initial.is_some() {
            match self.return_verification_owners() {
                Ok(())=>return Ok(()),
                Err(primary)=>{
                    self.failed.set(true);
                    if let Some(guard)=self.guard.take(){let _=guard.close();}
                    for buffer in [self.state.take(),self.next.take(),self.initial.take()].into_iter().flatten(){let _=buffer.release();}
                    return Err(primary);
                }
            }
        }
        let mut error = queue_error;
        if let Some(guard) = self.guard.take()
            && let Err(e) = guard.close()
        {
            self.failed.set(true);
            error.get_or_insert(driver_error(e));
        }
        for buffer in [self.state.take(), self.next.take()].into_iter().flatten() {
            if let Err(e) = buffer.release() {
                self.failed.set(true);
                error.get_or_insert(driver_error(e));
            }
        }
        error.map_or(Ok(()), Err)
    }
}
impl Drop for GdnChunkDevice<'_> {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_chunk_numeric_gpu.rs"]
pub(in crate::qwen_forward) mod numeric_gpu;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> GdnChunkDevice<'ctx> {
    pub(super) fn bind_native_fused(
        &self, row: &GdnChunkRow,
        program: Rc<std::cell::RefCell<leleka_cuda_driver::GdnFusedT1<'ctx>>>,
    ) -> Result<()> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        let (workspace, lease) = self.verification.as_ref().ok_or(Error::IdentityMismatch)?;
        workspace.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?
            .bind_native_fused(lease, program)
    }
    pub(super) fn native_fused_operands(
        &self, row: &GdnChunkRow,
    ) -> Result<(&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>)> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        Ok((self.initial.as_ref().filter(|_| self.cursor == 0).or(self.state.as_ref())
                .ok_or(Error::IdentityMismatch)?,
            self.next.as_ref().ok_or(Error::IdentityMismatch)?))
    }
    pub(super) fn complete_native_fused_step(&mut self, row: &GdnChunkRow) -> Result<()> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        self.inflight = true;
        Ok(())
    }
}
