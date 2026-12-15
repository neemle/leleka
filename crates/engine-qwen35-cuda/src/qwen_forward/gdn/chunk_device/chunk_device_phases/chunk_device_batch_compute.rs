//! Per-row and per-batch recurrence compute of a `GdnChunkDevice`: upload or borrow the inputs, run the step,
//! read the readout back and mint the row edges. The earliest full-state refusal precedes the readout and any user.
//! Also adopts the final state of a batch that drained clean.
use crate::qwen_forward::gdn::shape_of;

#[cfg(test)]
use super::upload;
use super::{
    ChunkEdge, ChunkReadout, DeviceBuffer, Error, GdnChunkDevice, GdnChunkRow, GdnShape, Rc, ReadoutDownload, Result,
    allocate, download, driver_error, preflight_budget, validate_values,
};

impl<'ctx> GdnChunkDevice<'ctx> {
    /// Adopt the final state of a batch that drained clean: the separate `next`
    /// owner becomes the chunk state, the history becomes the batch's canonical
    /// next history, the cursor advances over all rows, and only now are the
    /// row edges minted. No mid-chunk state exists to relabel.
    pub(in super::super::super) fn finish_batch(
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
        validate_values(&history, shape_of(self.context).history)?;
        if self.state.is_none() || self.next.is_none() {
            return Err(Error::IdentityMismatch);
        }
        let cursor = self.cursor.checked_add(rows.len()).ok_or(Error::Overflow)?;
        let mut edges = Vec::new();
        edges.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        std::mem::swap(&mut self.state, &mut self.next);
        self.history = Some(history);
        self.cursor = cursor;
        self.inflight = false;
        edges.extend(rows.into_iter().map(|row| ChunkEdge { row, verified: None }));
        Ok(edges)
    }
    pub(in super::super::super) fn history(&self) -> Result<&[f32]> {
        if let Some(row) = self.verified_rows.last() {
            return Ok(row.history());
        }
        self.history.as_deref().ok_or(Error::IdentityMismatch)
    }
    // The state the step reads: the chunk's initial owner on its first row, else the running state.
    fn step_source<'a>(
        initial: &'a Option<DeviceBuffer<'ctx>>,
        cursor: usize,
        state: &'a Option<DeviceBuffer<'ctx>>,
    ) -> Result<&'a DeviceBuffer<'ctx>> {
        initial.as_ref().filter(|_| cursor == 0).or(state.as_ref()).ok_or(Error::IdentityMismatch)
    }
    // The earliest full-state refusal precedes the readout and every consumer.
    fn read_checked(&mut self, output: &Option<DeviceBuffer<'ctx>>) -> Result<Box<[f32]>> {
        if !self
            .guard
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .check_next_state(self.next.as_ref().ok_or(Error::IdentityMismatch)?)
            .map_err(driver_error)?
        {
            return Err(Error::NonFinite);
        }
        download(output.as_ref().ok_or(Error::IdentityMismatch)?, shape_of(self.context).values)
    }
    fn minted_readout(
        &self,
        row: &GdnChunkRow,
        scope: Rc<()>,
        download: ReadoutDownload<'ctx>,
        verification: Option<Rc<std::cell::RefCell<super::super::super::verification::Workspace<'ctx>>>>,
    ) -> ChunkReadout<'ctx> {
        let ReadoutDownload { buffer, values } = download;
        ChunkReadout {
            context: self.context,
            failed: self.failed.clone(),
            row: row.readout_key(),
            identity: row.identity(),
            scope,
            buffer,
            values: Some(values),
            verification,
        }
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn compute(
        &mut self,
        row: &GdnChunkRow,
        scope: Rc<()>,
        inputs: [&[f32]; 5],
    ) -> Result<ChunkReadout<'ctx>> {
        self.check_compute_inputs(row, inputs)?;
        let mut temporary = Vec::new();
        temporary.try_reserve_exact(5).map_err(|_| Error::InputAllocation)?;
        let mut output = None;
        let operation = self.step_uploaded(inputs, &mut temporary, &mut output);
        let cleanup = self.release_temporaries(temporary);
        let result = operation.and_then(|values| cleanup.map_or(Ok(values), Err));
        match result {
            Ok(values) => {
                self.inflight = true;
                Ok(self.minted_readout(row, scope, ReadoutDownload { buffer: output.take(), values }, None))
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
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn check_compute_inputs(&self, row: &GdnChunkRow, inputs: [&[f32]; 5]) -> Result<()> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        let shape = shape_of(self.context);
        for (values, count) in inputs.into_iter().zip([shape.qk, shape.qk, shape.values, shape.heads, shape.heads]) {
            validate_values(values, count)?;
        }
        preflight_budget(self.context.budget_bytes(), self.context.allocated_bytes())
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn step_uploaded(
        &mut self,
        inputs: [&[f32]; 5],
        temporary: &mut Vec<DeviceBuffer<'ctx>>,
        output: &mut Option<DeviceBuffer<'ctx>>,
    ) -> Result<Box<[f32]>> {
        for values in inputs {
            temporary.push(upload(self.context, values)?);
        }
        *output = Some(allocate(self.context, shape_of(self.context).values)?);
        self.context
            .gdn_step_f32(
                Self::step_source(&self.initial, self.cursor, &self.state)?,
                leleka_cuda_driver::GdnQkv { q: &temporary[0], k: &temporary[1], v: &temporary[2] },
                leleka_cuda_driver::GdnGates { gate: &temporary[3], beta: &temporary[4] },
                leleka_cuda_driver::GdnStepResult {
                    next_state: self.next.as_mut().ok_or(Error::IdentityMismatch)?,
                    output: output.as_mut().ok_or(Error::IdentityMismatch)?,
                },
            )
            .map_err(driver_error)?;
        // Preserve earliest full-state refusal before readout or any later operation.
        self.read_checked(output)
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn release_temporaries(&self, temporary: Vec<DeviceBuffer<'ctx>>) -> Option<Error> {
        let mut cleanup = None;
        for buffer in temporary {
            if let Err(error) = buffer.release() {
                self.failed.set(true);
                cleanup.get_or_insert(driver_error(error));
            }
        }
        cleanup
    }
    pub(in super::super::super) fn compute_borrowed(
        &mut self,
        row: &GdnChunkRow,
        inputs: super::super::super::chain::RecurrenceBorrow<'_, 'ctx>,
    ) -> Result<ChunkReadout<'ctx>> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        let (scope, products) = inputs.into_parts(self.context, &self.start.binding(), &self.failed, row)?;
        preflight_budget(self.context.budget_bytes(), self.context.allocated_bytes())?;
        let mut output = None;
        let operation = self.step_products(products, &mut output);
        match operation {
            Ok(values) => {
                self.inflight = true;
                let verification = self.verification.as_ref().map(|(workspace, _)| workspace.clone());
                let download = ReadoutDownload { buffer: output.take(), values };
                Ok(self.minted_readout(row, scope, download, verification))
            }
            Err(primary) => {
                self.note(primary);
                if let Some(buffer) = output {
                    self.discard_readout(buffer);
                }
                Err(primary)
            }
        }
    }
    fn take_readout_buffer(&self) -> Result<DeviceBuffer<'ctx>> {
        if let Some((workspace, lease)) = &self.verification {
            workspace.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.take_readout(lease)
        } else {
            allocate(self.context, shape_of(self.context).values)
        }
    }
    fn step_products(
        &mut self,
        products: [&DeviceBuffer<'ctx>; 4],
        output: &mut Option<DeviceBuffer<'ctx>>,
    ) -> Result<Box<[f32]>> {
        *output = Some(self.take_readout_buffer()?);
        if self.verification.is_some() {
            return self.step_verified_products(products, output);
        }
        // The driver admits these actual whole producers, then derives
        // only fixed Q/K/V subspans. No view/handle is fabricated here.
        self.context
            .gdn_step_from_products_f32(
                Self::step_source(&self.initial, self.cursor, &self.state)?,
                leleka_cuda_driver::GdnStepProducts { qk_normalized: products[0], conv_activated: products[1] },
                leleka_cuda_driver::GdnGates { gate: products[2], beta: products[3] },
                leleka_cuda_driver::GdnStepResult {
                    next_state: self.next.as_mut().ok_or(Error::IdentityMismatch)?,
                    output: output.as_mut().ok_or(Error::IdentityMismatch)?,
                },
            )
            .map_err(driver_error)?;
        // Identical full-state refusal precedes readout and all consumers.
        self.read_checked(output)
    }
    fn step_verified_products(
        &mut self,
        products: [&DeviceBuffer<'ctx>; 4],
        output: &mut Option<DeviceBuffer<'ctx>>,
    ) -> Result<Box<[f32]>> {
        let buffers = super::super::super::verification::VerifiedRowBuffers {
            state: Self::step_source(&self.initial, self.cursor, &self.state)?,
            products,
            next: self.next.as_mut().ok_or(Error::IdentityMismatch)?,
            readout: output.as_mut().ok_or(Error::IdentityMismatch)?,
        };
        super::super::super::verification::compute_row(
            self.context,
            buffers,
            self.guard.as_mut().ok_or(Error::IdentityMismatch)?,
        )
    }
    fn discard_readout(&mut self, buffer: DeviceBuffer<'ctx>) {
        let cleanup = if let Some((workspace, _)) = &self.verification {
            workspace
                .try_borrow_mut()
                .map_err(|_| Error::IdentityMismatch)
                .and_then(|mut owner| owner.put_readout(buffer))
        } else {
            buffer.release().map_err(driver_error)
        };
        if cleanup.is_err() {
            self.failed.set(true);
        }
    }
    pub(in super::super::super) fn finish_row(&mut self, row: GdnChunkRow, history: Box<[f32]>) -> Result<ChunkEdge> {
        self.check_finish_row(&row, &history)?;
        if let Some((workspace, lease)) = &self.verification {
            let proof = workspace.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.record(
                lease,
                &self.start,
                row.clone(),
                history,
            )?;
            self.verified_rows.push(proof.clone());
            self.advance_row(None)?;
            return Ok(ChunkEdge { row, verified: Some(proof) });
        }
        self.advance_row(Some(history))?;
        Ok(ChunkEdge { row, verified: None })
    }
    fn check_finish_row(&self, row: &GdnChunkRow, history: &[f32]) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.valid || !self.inflight {
            return Err(Error::IdentityMismatch);
        }
        row.validate(&self.start, self.cursor, &self.start.binding())?;
        validate_values(history, shape_of(self.context).history)
    }
    fn advance_row(&mut self, history: Option<Box<[f32]>>) -> Result<()> {
        std::mem::swap(&mut self.state, &mut self.next);
        self.history = history;
        self.cursor = self.cursor.checked_add(1).ok_or(Error::Overflow)?;
        self.inflight = false;
        Ok(())
    }
}
