//! Admission and compute half of `GdnStateMirror`: allocate the resident state buffer at load, check that a prior is
//! exactly the state the mirror holds, upload it on a miss, run the step and mint the candidate.
//! Nothing here changes the mirror's identity; only `publish` does.

use super::{
    BindingIdentity, Cell, Context, DeviceBuffer, Error, GdnPrior, GdnStateMirror, MirrorNext, MirrorReadout, Rc,
    RecurrenceOperands, Result, StepBuffers, TokenLayer, allocate, download, driver_error, preflight_budget,
    upload_checked, validate_values, GdnShape, shape_of,
};

impl<'ctx> GdnStateMirror<'ctx> {
    pub(in crate::qwen_forward) fn new(
        binding: BindingIdentity,
        layer: u32,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        if layer as usize >= shape_of(context).layers {
            return Err(Error::InvalidLayer);
        }
        let buffer = Self::allocate_mirror(context)?;
        Ok(Self {
            context,
            binding,
            layer,
            buffer: Some(buffer),
            key: None,
            failed,
            #[cfg(test)]
            hits: 0,
            #[cfg(test)]
            misses: 0,
        })
    }

    // Charge all fixed mirrors while the actor loads, before lazy MoE can
    // consume the scratch reserve. Uninitialized placeholders cannot hit.
    fn allocate_mirror(context: &'ctx Context<'ctx>) -> Result<DeviceBuffer<'ctx>> {
        preflight_budget(
            context.budget_bytes(),
            context.allocated_bytes().checked_add(shape_of(context).state_bytes()).ok_or(Error::Overflow)?,
        )?;
        context.allocate(shape_of(context).state_bytes()).map_err(driver_error)
    }

    pub(in super::super::super) fn compute(
        &mut self,
        prior: &GdnPrior,
        operands: RecurrenceOperands<'_>,
    ) -> Result<(Box<[f32]>, MirrorNext<'ctx>)> {
        let (readout, next) = self.compute_inner(prior, operands)?;
        match readout.into_host() {
            Ok(values) => Ok((values, next)),
            Err(primary) => {
                let _ = self.discard(next);
                Err(primary)
            }
        }
    }

    pub(in super::super::super) fn compute_retained(
        &mut self,
        prior: &GdnPrior,
        identity: TokenLayer,
        scope: Rc<()>,
        inputs: [&[f32]; 5],
    ) -> Result<(MirrorReadout<'ctx>, MirrorNext<'ctx>)> {
        if identity.layer() != prior.layer() || identity.position().get() != prior.next_position() {
            return Err(Error::IdentityMismatch);
        }
        let [q, k, v, gate, beta] = inputs;
        let (mut readout, next) = self.compute_inner(prior, RecurrenceOperands { q, k, v, gate, beta })?;
        readout.identity = Some(identity);
        readout.scope = Some(scope);
        Ok((readout, next))
    }

    pub(in super::super) fn compute_inner(
        &mut self,
        prior: &GdnPrior,
        operands: RecurrenceOperands<'_>,
    ) -> Result<(MirrorReadout<'ctx>, MirrorNext<'ctx>)> {
        let RecurrenceOperands { q, k, v, gate, beta } = operands;
        self.admit_prior(prior)?;
        let shape = shape_of(self.context);
        let operands = [
            (prior.values(), shape.state),
            (q, shape.qk),
            (k, shape.qk),
            (v, shape.values),
            (gate, shape.heads),
            (beta, shape.heads),
        ];
        for (values, count) in operands {
            validate_values(values, count)?;
        }
        let hit = self.admit_resident(prior)?;
        let mut buffers = StepBuffers::with_capacity(7)?;
        let operation = self.step_uploaded(prior, hit, [q, k, v, gate, beta], &mut buffers);
        self.settle_step(prior, (None, None), operation, buffers)
    }
    // The failed flag and the prior's mirror admission, checked before anything else.
    pub(in super::super) fn admit_prior(&self, prior: &GdnPrior) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !prior.mirror_admits(&self.binding, self.layer) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    // The resident buffer's shape and the budget; whether `prior` is exactly the state the mirror holds.
    pub(in super::super) fn admit_resident(&mut self, prior: &GdnPrior) -> Result<bool> {
        let resident = self.buffer.as_ref().ok_or(Error::CudaExecution)?;
        if resident.len() != shape_of(self.context).state_bytes() {
            return Err(Error::InvalidDimension);
        }
        preflight_budget(self.context.budget_bytes(), self.context.allocated_bytes())?;
        let hit = self.key.as_ref().is_some_and(|key| key.matches(prior));
        #[cfg(test)]
        if hit {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        Ok(hit)
    }
    pub(in super::super) fn resident_buffer(&self) -> Result<&DeviceBuffer<'ctx>> {
        self.buffer.as_ref().ok_or(Error::CudaExecution)
    }
    // A rollback/reset miss uploads canonical host bytes into a
    // transient prior; it never changes the identity of the mirror.
    pub(in super::super) fn upload_prior_on_miss(
        &self,
        prior: &GdnPrior,
        hit: bool,
        temporary: &mut Vec<DeviceBuffer<'ctx>>,
    ) -> Result<()> {
        if !hit {
            temporary.push(upload_checked(self.context, prior.values(), &self.failed)?);
        }
        Ok(())
    }
    // The prior on a miss, then the five step inputs; returns where the inputs start in `temporary`.
    fn upload_step_inputs(
        &self,
        prior: &GdnPrior,
        hit: bool,
        inputs: [&[f32]; 5],
        temporary: &mut Vec<DeviceBuffer<'ctx>>,
    ) -> Result<usize> {
        self.upload_prior_on_miss(prior, hit, temporary)?;
        let first = temporary.len();
        for values in inputs {
            temporary.push(upload_checked(self.context, values, &self.failed)?);
        }
        Ok(first)
    }
    fn step_uploaded(
        &self,
        prior: &GdnPrior,
        hit: bool,
        inputs: [&[f32]; 5],
        buffers: &mut StepBuffers<'ctx>,
    ) -> Result<super::super::super::CandidatePair> {
        let StepBuffers { temporary, next, output } = buffers;
        let first = self.upload_step_inputs(prior, hit, inputs, temporary)?;
        *next = Some(allocate(self.context, shape_of(self.context).state)?);
        *output = Some(allocate(self.context, shape_of(self.context).values)?);
        let state = if hit { self.resident_buffer()? } else { &temporary[0] };
        self.context
            .gdn_step_f32(
                state,
                leleka_cuda_driver::GdnQkv { q: &temporary[first], k: &temporary[first + 1], v: &temporary[first + 2] },
                leleka_cuda_driver::GdnGates { gate: &temporary[first + 3], beta: &temporary[first + 4] },
                leleka_cuda_driver::GdnStepResult {
                    next_state: next.as_mut().ok_or(Error::IdentityMismatch)?,
                    output: output.as_mut().ok_or(Error::IdentityMismatch)?,
                },
            )
            .map_err(driver_error)?;
        Self::read_step(next, output, shape_of(self.context))
    }
    pub(in super::super) fn read_step(
        next: &Option<DeviceBuffer<'ctx>>,
        output: &Option<DeviceBuffer<'ctx>>,
        shape: GdnShape,
    ) -> Result<super::super::super::CandidatePair> {
        Ok((
            download(next.as_ref().ok_or(Error::IdentityMismatch)?, shape.state)?,
            download(output.as_ref().ok_or(Error::IdentityMismatch)?, shape.values)?,
        ))
    }
    // Release the transient uploads, then mint the candidate pair or free what the refused step still holds.
    pub(in super::super) fn settle_step(
        &self,
        prior: &GdnPrior,
        (identity, scope): (Option<TokenLayer>, Option<Rc<()>>),
        operation: Result<super::super::super::CandidatePair>,
        buffers: StepBuffers<'ctx>,
    ) -> Result<(MirrorReadout<'ctx>, MirrorNext<'ctx>)> {
        let StepBuffers { temporary, mut next, mut output } = buffers;
        let cleanup = self.release_temporaries(temporary);
        match operation.and_then(|values| cleanup.map_or(Ok(values), Err)) {
            Ok((state, readout)) => Ok((
                self.minted_readout(prior, (identity, scope), output.take(), readout),
                MirrorNext {
                    context: self.context,
                    source: prior.clone(),
                    buffer: next.take().ok_or(Error::IdentityMismatch)?,
                    values: state,
                },
            )),
            Err(primary) => {
                self.discard_step_buffers(primary, next, output);
                Err(primary)
            }
        }
    }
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
    fn minted_readout(
        &self,
        prior: &GdnPrior,
        (identity, scope): (Option<TokenLayer>, Option<Rc<()>>),
        buffer: Option<DeviceBuffer<'ctx>>,
        readout: Box<[f32]>,
    ) -> MirrorReadout<'ctx> {
        MirrorReadout {
            context: self.context,
            source: prior.clone(),
            identity,
            scope,
            buffer,
            values: Some(readout),
            failed: self.failed.clone(),
        }
    }
    fn discard_step_buffers(
        &self,
        primary: Error,
        next: Option<DeviceBuffer<'ctx>>,
        output: Option<DeviceBuffer<'ctx>>,
    ) {
        if primary == Error::CudaExecution {
            self.failed.set(true);
        }
        if let Some(buffer) = next
            && buffer.release().is_err()
        {
            self.failed.set(true);
        }
        if let Some(buffer) = output
            && buffer.release().is_err()
        {
            self.failed.set(true);
        }
    }

    pub(in super::super::super) fn discard(&mut self, next: MirrorNext<'ctx>) -> Result<()> {
        next.buffer.release().map_err(|error| {
            self.failed.set(true);
            driver_error(error)
        })
    }
}
