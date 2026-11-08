//! Moved out of the parent module by STRA-338: impl GdnStateMirror (2).

#[allow(unused_imports)]
use super::*;

impl<'ctx> GdnStateMirror<'ctx> {
    pub(in super::super::super) fn compute_borrowed(
        &mut self,
        prior: &GdnPrior,
        identity: TokenLayer,
        txn: &super::super::super::QwenStepTxn<'_, '_>,
        inputs: super::super::super::chain::ScalarRecurrenceBorrow<'_, 'ctx>,
    ) -> Result<(MirrorReadout<'ctx>, MirrorNext<'ctx>)> {
        let (scope, products) = inputs.into_parts(self.context, &self.binding, &self.failed, prior, identity, txn)?;
        self.admit_prior(prior)?;
        validate_values(prior.values(), STATE_ELEMENTS)?;
        let hit = self.admit_resident(prior)?;
        let mut temporary = Vec::new();
        temporary.try_reserve_exact(1).map_err(|_| Error::InputAllocation)?;
        let mut next = None;
        let mut output = None;
        let operation = self.step_products(prior, hit, products, &mut temporary, (&mut next, &mut output));
        self.settle_step(prior, (Some(identity), Some(scope)), operation, temporary, next, output)
    }

    fn step_products(
        &self,
        prior: &GdnPrior,
        hit: bool,
        [qk, h, gate, beta]: [&DeviceBuffer<'ctx>; 4],
        temporary: &mut Vec<DeviceBuffer<'ctx>>,
        (next, output): (&mut Option<DeviceBuffer<'ctx>>, &mut Option<DeviceBuffer<'ctx>>),
    ) -> Result<super::super::super::CandidatePair> {
        self.upload_prior_on_miss(prior, hit, temporary)?;
        *next = Some(allocate(self.context, STATE_ELEMENTS)?);
        *output = Some(allocate(self.context, VALUES)?);
        let state = if hit { self.resident_buffer()? } else { &temporary[0] };
        self.context
            .gdn_step_from_products_f32(
                state,
                leleka_cuda_driver::GdnStepProducts { qk_normalized: qk, conv_activated: h },
                leleka_cuda_driver::GdnGates { gate, beta },
                leleka_cuda_driver::GdnStepResult {
                    next_state: next.as_mut().ok_or(Error::IdentityMismatch)?,
                    output: output.as_mut().ok_or(Error::IdentityMismatch)?,
                },
            )
            .map_err(driver_error)?;
        Self::read_step(next, output)
    }

    pub(in super::super::super) fn publish(
        &mut self,
        next: MirrorNext<'ctx>,
        identity: TokenLayer,
        history: Box<[f32]>,
    ) -> Result<GdnPending> {
        let MirrorNext { context, source, buffer, values } = next;
        let admitted = self.admit_publish(context, &buffer, &source, identity, (values, history));
        let (key, pending) = match admitted {
            Ok(value) => value,
            Err(primary) => {
                let _ = self.release_buffer(buffer);
                return Err(primary);
            }
        };
        self.replace_buffer(buffer, key)?;
        Ok(pending)
    }

    fn admit_publish(
        &self,
        context: &Context<'_>,
        buffer: &DeviceBuffer<'ctx>,
        source: &GdnPrior,
        identity: TokenLayer,
        (values, history): (Box<[f32]>, Box<[f32]>),
    ) -> Result<(GdnStateKey, GdnPending)> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !std::ptr::eq(self.context, context)
            || buffer.len() != MIRROR_BYTES
            || !source.mirror_admits(&self.binding, self.layer)
        {
            return Err(Error::IdentityMismatch);
        }
        // Only this producer owns the values downloaded from this exact
        // candidate buffer. A caller cannot pair it with another payload.
        let pending = GdnPending::new(source, identity, values, history)?;
        Ok((pending.mirror_next(source)?.mirror_key(), pending))
    }

    // Never publish a hit key until replacement cleanup succeeded.
    fn replace_buffer(&mut self, buffer: DeviceBuffer<'ctx>, key: GdnStateKey) -> Result<()> {
        self.key = None;
        let old = match self.buffer.take() {
            Some(old) => old,
            None => {
                let _ = self.release_buffer(buffer);
                return Err(Error::CudaExecution);
            }
        };
        if let Err(error) = old.release() {
            self.failed.set(true);
            let primary = driver_error(error);
            let _ = self.release_buffer(buffer);
            return Err(primary);
        }
        self.buffer = Some(buffer);
        self.key = Some(key);
        Ok(())
    }

    /// The device image of `prior` when this mirror holds exactly that state (identity of the producing state, never a
    /// position): the buffer moves to the caller and a fresh one takes its place, so the chunk starts from the very
    /// bytes it downloaded as `prior` instead of converting and uploading them again. `adopt_chunk` releases the
    /// stand-in.
    pub(in super::super::super) fn take_resident_for(
        &mut self,
        prior: &GdnPrior,
        cache: &super::super::super::DenseWeightCache<'ctx>,
    ) -> Result<Option<DeviceBuffer<'ctx>>> {
        if self.failed.get()
            || !prior.mirror_admits(&self.binding, self.layer)
            || !self.key.as_ref().is_some_and(|key| key.matches(prior))
            || self.buffer.as_ref().is_none_or(|b| b.len() != MIRROR_BYTES)
        {
            return Ok(None);
        }
        let spare = cache.take_gdn_scratch(self.context, MIRROR_BYTES)?;
        self.key = None;
        Ok(self.buffer.replace(spare))
    }

    /// Actual sealed chunk producer alone provides canonical payload and buffer.
    pub(in super::super::super) fn adopt_chunk(
        &mut self,
        context: &Context<'_>,
        buffer: DeviceBuffer<'ctx>,
        prior: &GdnPrior,
        cache: &super::super::super::DenseWeightCache<'ctx>,
    ) -> Result<()> {
        if self.failed.get()
            || !std::ptr::eq(self.context, context)
            || buffer.len() != MIRROR_BYTES
            || !prior.mirror_admits(&self.binding, self.layer)
        {
            let _ = self.release_buffer(buffer);
            return Err(if self.failed.get() { Error::CudaExecution } else { Error::IdentityMismatch });
        }
        self.key = None;
        let Some(old) = self.buffer.take() else {
            let _ = self.release_buffer(buffer);
            return Err(Error::CudaExecution);
        };
        if let Err(error) = cache.return_gdn_scratch(old) {
            self.failed.set(true);
            let _ = self.release_buffer(buffer);
            return Err(error);
        }
        self.buffer = Some(buffer);
        self.key = Some(prior.mirror_key());
        Ok(())
    }

    pub(in super::super) fn release_buffer(&mut self, buffer: DeviceBuffer<'ctx>) -> Result<()> {
        buffer.release().map_err(|error| {
            self.failed.set(true);
            driver_error(error)
        })
    }

    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.key = None;
        match self.buffer.take() {
            Some(buffer) => buffer.release().map_err(|error| {
                self.failed.set(true);
                driver_error(error)
            }),
            None if self.failed.get() => Err(Error::CudaExecution),
            None => Ok(()),
        }
    }
}
