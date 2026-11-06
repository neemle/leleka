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
        // Charge all fixed mirrors while the actor loads, before lazy MoE can
        // consume the scratch reserve. Uninitialized placeholders cannot hit.
        preflight_budget(
            context.budget_bytes(),
            context
                .allocated_bytes()
                .checked_add(MIRROR_BYTES)
                .ok_or(Error::Overflow)?,
        )?;
        let buffer = context.allocate(MIRROR_BYTES).map_err(driver_error)?;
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
        let (mut readout, next) =
            self.compute_inner(prior, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4])?;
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
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !prior.mirror_admits(&self.binding, self.layer) {
            return Err(Error::IdentityMismatch);
        }
        for (values, count) in [
            (prior.values(), STATE_ELEMENTS),
            (q, 2048),
            (k, 2048),
            (v, VALUES),
            (gate, 48),
            (beta, 48),
        ] {
            validate_values(values, count)?;
        }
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
        let mut temporary = Vec::new();
        temporary
            .try_reserve_exact(7)
            .map_err(|_| Error::InputAllocation)?;
        let mut next = None;
        let mut output = None;
        let operation = (|| -> Result<super::super::super::CandidatePair> {
            // A rollback/reset miss uploads canonical host bytes into a
            // transient prior; it never changes the identity of the mirror.
            if !hit {
                temporary.push(upload_checked(self.context, prior.values(), &self.failed)?);
            }
            let first = temporary.len();
            for values in [q, k, v, gate, beta] {
                temporary.push(upload_checked(self.context, values, &self.failed)?);
            }
            next = Some(allocate(self.context, STATE_ELEMENTS)?);
            output = Some(allocate(self.context, VALUES)?);
            let state = if hit { resident } else { &temporary[0] };
            self.context
                .gdn_step_f32(
                    state,
                    &temporary[first],
                    &temporary[first + 1],
                    &temporary[first + 2],
                    &temporary[first + 3],
                    &temporary[first + 4],
                    next.as_mut().ok_or(Error::IdentityMismatch)?,
                    output.as_mut().ok_or(Error::IdentityMismatch)?,
                )
                .map_err(driver_error)?;
            Ok((
                download(
                    next.as_ref().ok_or(Error::IdentityMismatch)?,
                    STATE_ELEMENTS,
                )?,
                download(output.as_ref().ok_or(Error::IdentityMismatch)?, VALUES)?,
            ))
        })();
        let mut cleanup = None;
        for buffer in temporary {
            if let Err(error) = buffer.release() {
                self.failed.set(true);
                cleanup.get_or_insert(driver_error(error));
            }
        }
        let result = match operation {
            Err(primary) => Err(primary),
            Ok(values) => cleanup.map_or(Ok(values), Err),
        };
        match result {
            Ok((state, readout)) => Ok((
                MirrorReadout {
                    context: self.context,
                    source: prior.clone(),
                    identity: None,
                    scope: None,
                    buffer: output.take(),
                    values: Some(readout),
                    failed: self.failed.clone(),
                },
                MirrorNext {
                    context: self.context,
                    source: prior.clone(),
                    buffer: next.take().ok_or(Error::IdentityMismatch)?,
                    values: state,
                },
            )),
            Err(primary) => {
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
                Err(primary)
            }
        }
    }

    pub(in super::super::super) fn discard(&mut self, next: MirrorNext<'ctx>) -> Result<()> {
        next.buffer.release().map_err(|error| {
            self.failed.set(true);
            driver_error(error)
        })
    }
}
