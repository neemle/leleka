//! Moved out of the parent module by STRA-338: impl GdnStateMirror.

#[allow(unused_imports)]
use super::*;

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
        if layer >= 48 {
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
            context.allocated_bytes().checked_add(MIRROR_BYTES).ok_or(Error::Overflow)?,
        )?;
        context.allocate(MIRROR_BYTES).map_err(driver_error)
    }

    pub(in super::super::super) fn compute(
        &mut self,
        prior: &GdnPrior,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gate: &[f32],
        beta: &[f32],
    ) -> Result<(Box<[f32]>, MirrorNext<'ctx>)> {
        let (readout, next) = self.compute_inner(prior, q, k, v, gate, beta)?;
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
        let (mut readout, next) = self.compute_inner(prior, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4])?;
        readout.identity = Some(identity);
        readout.scope = Some(scope);
        Ok((readout, next))
    }

    pub(in super::super) fn compute_inner(
        &mut self,
        prior: &GdnPrior,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gate: &[f32],
        beta: &[f32],
    ) -> Result<(MirrorReadout<'ctx>, MirrorNext<'ctx>)> {
        self.admit_prior(prior)?;
        for (values, count) in
            [(prior.values(), STATE_ELEMENTS), (q, 2048), (k, 2048), (v, VALUES), (gate, 48), (beta, 48)]
        {
            validate_values(values, count)?;
        }
        let hit = self.admit_resident(prior)?;
        let mut temporary = Vec::new();
        temporary.try_reserve_exact(7).map_err(|_| Error::InputAllocation)?;
        let mut next = None;
        let mut output = None;
        let operation = self.step_uploaded(prior, hit, [q, k, v, gate, beta], &mut temporary, (&mut next, &mut output));
        self.settle_step(prior, (None, None), operation, temporary, next, output)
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
        if resident.len() != MIRROR_BYTES {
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
        temporary: &mut Vec<DeviceBuffer<'ctx>>,
        (next, output): (&mut Option<DeviceBuffer<'ctx>>, &mut Option<DeviceBuffer<'ctx>>),
    ) -> Result<super::super::super::CandidatePair> {
        let first = self.upload_step_inputs(prior, hit, inputs, temporary)?;
        *next = Some(allocate(self.context, STATE_ELEMENTS)?);
        *output = Some(allocate(self.context, VALUES)?);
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
        Self::read_step(next, output)
    }
    pub(in super::super) fn read_step(
        next: &Option<DeviceBuffer<'ctx>>,
        output: &Option<DeviceBuffer<'ctx>>,
    ) -> Result<super::super::super::CandidatePair> {
        Ok((
            download(next.as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?,
            download(output.as_ref().ok_or(Error::IdentityMismatch)?, VALUES)?,
        ))
    }
    // Release the transient uploads, then mint the candidate pair or free what the refused step still holds.
    pub(in super::super) fn settle_step(
        &self,
        prior: &GdnPrior,
        (identity, scope): (Option<TokenLayer>, Option<Rc<()>>),
        operation: Result<super::super::super::CandidatePair>,
        temporary: Vec<DeviceBuffer<'ctx>>,
        mut next: Option<DeviceBuffer<'ctx>>,
        mut output: Option<DeviceBuffer<'ctx>>,
    ) -> Result<(MirrorReadout<'ctx>, MirrorNext<'ctx>)> {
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
