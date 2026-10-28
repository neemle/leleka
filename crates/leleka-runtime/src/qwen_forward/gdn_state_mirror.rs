//! One latest device recurrence per layer; immutable host state remains canonical.
use super::{
    BindingIdentity, Context, DeviceBuffer, Error, GdnPending, GdnPrior, GdnStateKey, Result,
    STATE_ELEMENTS, TokenLayer, VALUES, allocate, download, driver_error, preflight_budget,
    validate_values,
};
use std::{cell::Cell, rc::Rc};
// In-place fused T1 candidate (STRA-169): needs the private resident buffer, key and candidate constructor.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_state_mirror_fused.rs"]
mod fused;

pub(super) const MIRROR_BYTES: usize = STATE_ELEMENTS * 4;
pub(in crate::qwen_forward) const ALL_MIRROR_BYTES: usize = 36 * MIRROR_BYTES;

pub(in crate::qwen_forward) struct GdnStateMirror<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    layer: u32,
    buffer: Option<DeviceBuffer<'ctx>>,
    key: Option<GdnStateKey>,
    failed: Rc<Cell<bool>>,
    #[cfg(test)]
    pub(super) hits: usize,
    #[cfg(test)]
    pub(super) misses: usize,
}

/// Only compute can construct this candidate. Its source stays alive until
/// pending validation, but published mirrors retain only a weak state key.
pub(super) struct MirrorNext<'ctx> {
    context: &'ctx Context<'ctx>,
    source: GdnPrior,
    buffer: DeviceBuffer<'ctx>,
    values: Box<[f32]>,
}

/// Only the recurrence producer can pair this buffer with its finite readback.
pub(super) struct MirrorReadout<'ctx> {
    context: &'ctx Context<'ctx>,
    source: GdnPrior,
    identity: Option<TokenLayer>,
    scope: Option<Rc<()>>,
    buffer: Option<DeviceBuffer<'ctx>>,
    values: Option<Box<[f32]>>,
    failed: Rc<Cell<bool>>,
}
impl<'ctx> MirrorReadout<'ctx> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn test_values(&self) -> Result<&[f32]> {
        self.values.as_deref().ok_or(Error::IdentityMismatch)
    }

    pub(super) fn into_parts(
        mut self,
        context: &Context<'_>,
        failed: &Rc<Cell<bool>>,
        prior: &GdnPrior,
        identity: TokenLayer,
        scope: &Rc<()>,
    ) -> Result<(DeviceBuffer<'ctx>, Box<[f32]>)> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !std::ptr::eq(self.context, context)
            || !Rc::ptr_eq(&self.failed, failed)
            || !self.source.same_state(prior)
            || self.identity != Some(identity)
            || self
                .scope
                .as_ref()
                .is_none_or(|key| !Rc::ptr_eq(key, scope))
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
    fn into_host(mut self) -> Result<Box<[f32]>> {
        if let Some(buffer) = self.buffer.take() {
            buffer.release().map_err(|error| {
                self.failed.set(true);
                driver_error(error)
            })?;
        }
        self.values.take().ok_or(Error::IdentityMismatch)
    }
}
impl Drop for MirrorReadout<'_> {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take()
            && buffer.release().is_err()
        {
            self.failed.set(true);
        }
    }
}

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

    pub(super) fn compute(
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

    pub(super) fn compute_retained(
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

    fn compute_inner(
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
        let operation = (|| -> Result<super::CandidatePair> {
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

    pub(super) fn discard(&mut self, next: MirrorNext<'ctx>) -> Result<()> {
        next.buffer.release().map_err(|error| {
            self.failed.set(true);
            driver_error(error)
        })
    }

    pub(super) fn compute_borrowed(
        &mut self,
        prior: &GdnPrior,
        identity: TokenLayer,
        txn: &super::QwenStepTxn<'_, '_>,
        inputs: super::chain::ScalarRecurrenceBorrow<'_, 'ctx>,
    ) -> Result<(MirrorReadout<'ctx>, MirrorNext<'ctx>)> {
        let (scope, [qk, h, gate, beta]) = inputs.into_parts(
            self.context,
            &self.binding,
            &self.failed,
            prior,
            identity,
            txn,
        )?;
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !prior.mirror_admits(&self.binding, self.layer) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(prior.values(), STATE_ELEMENTS)?;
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
            .try_reserve_exact(1)
            .map_err(|_| Error::InputAllocation)?;
        let mut next = None;
        let mut output = None;
        let operation = (|| -> Result<super::CandidatePair> {
            // A rollback/reset miss uploads canonical host bytes into a
            // transient prior; it never changes the identity of the mirror.
            if !hit {
                temporary.push(upload_checked(self.context, prior.values(), &self.failed)?);
            }
            next = Some(allocate(self.context, STATE_ELEMENTS)?);
            output = Some(allocate(self.context, VALUES)?);
            let state = if hit { resident } else { &temporary[0] };
            self.context
                .gdn_step_from_products_f32(
                    state,
                    qk,
                    h,
                    gate,
                    beta,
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
                    identity: Some(identity),
                    scope: Some(scope),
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

    pub(super) fn publish(
        &mut self,
        next: MirrorNext<'ctx>,
        identity: TokenLayer,
        history: Box<[f32]>,
    ) -> Result<GdnPending> {
        let MirrorNext {
            context,
            source,
            buffer,
            values,
        } = next;
        let admitted = (|| -> Result<(GdnStateKey, GdnPending)> {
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
            let pending = GdnPending::new(&source, identity, values, history)?;
            Ok((pending.mirror_next(&source)?.mirror_key(), pending))
        })();
        let (key, pending) = match admitted {
            Ok(value) => value,
            Err(primary) => {
                let _ = self.release_buffer(buffer);
                return Err(primary);
            }
        };
        // Never publish a hit key until replacement cleanup succeeded.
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
        Ok(pending)
    }

    /// The device image of `prior` when this mirror holds exactly that state (identity of the producing state, never a
    /// position): the buffer moves to the caller and a fresh one takes its place, so the chunk starts from the very bytes
    /// it downloaded as `prior` instead of converting and uploading them again. `adopt_chunk` releases the stand-in.
    pub(super) fn take_resident_for(&mut self, prior: &GdnPrior, cache: &super::DenseWeightCache<'ctx>) -> Result<Option<DeviceBuffer<'ctx>>> {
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
    pub(super) fn adopt_chunk(
        &mut self,
        context: &Context<'_>,
        buffer: DeviceBuffer<'ctx>,
        prior: &GdnPrior,
        cache: &super::DenseWeightCache<'ctx>,
    ) -> Result<()> {
        if self.failed.get()
            || !std::ptr::eq(self.context, context)
            || buffer.len() != MIRROR_BYTES
            || !prior.mirror_admits(&self.binding, self.layer)
        {
            let _ = self.release_buffer(buffer);
            return Err(if self.failed.get() {
                Error::CudaExecution
            } else {
                Error::IdentityMismatch
            });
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

    fn release_buffer(&mut self, buffer: DeviceBuffer<'ctx>) -> Result<()> {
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

fn upload_checked<'ctx>(
    context: &'ctx Context<'ctx>,
    values: &[f32],
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    let size = values.len().checked_mul(4).ok_or(Error::Overflow)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut buffer = context.allocate(size).map_err(driver_error)?;
    if let Err(error) = buffer.copy_from(&bytes) {
        let primary = driver_error(error);
        if primary == Error::CudaExecution {
            failed.set(true);
        }
        if buffer.release().is_err() {
            failed.set(true);
        }
        return Err(primary);
    }
    Ok(buffer)
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_state_mirror_gpu.rs"]
mod gpu_tests;
