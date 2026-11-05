//! Moved out of the parent module by STRA-338: impl HeadOwned, impl Drop_for_HeadOwned, impl Context, impl OriginalNativeHead.

#[allow(unused_imports)]
use super::*;

impl HeadOwned<'_> {
    pub(super) fn validate(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.failed.get() || c.is_poisoned() || self.weights.is_none() || self.kernels.is_none()
        {
            Err(Error::ContextPoisoned)
        } else {
            Ok(())
        }
    }
    pub(super) fn close(&mut self) -> Result<()> {
        if self.weights.is_none()
            && self.scalar_q8.is_none()
            && self.kernels.is_none()
            && self.sampling.get_mut().is_empty()
        {
            return Ok(());
        }
        self.failed.set(true);
        if self.context.is_poisoned() {
            if let Some(b) = self.scalar_q8.take() {
                std::mem::forget(b);
            }
            if let Some(b) = self.weights.take() {
                std::mem::forget(b);
            }
            if let Some(k) = self.kernels.take() {
                std::mem::forget(k);
            }
            std::mem::forget(std::mem::take(self.sampling.get_mut()));
            self.context.retain_driver();
            return Err(Error::ContextPoisoned);
        }
        let sync = self.context.synchronize();
        if sync.is_err() {
            self.context.poison();
            return combine(sync, self.close());
        }
        let mut scratch = self.scalar_q8.take().map_or(Ok(()), DeviceBuffer::release);
        for mut slot in self.sampling.get_mut().drain(..) {
            if let Some(b) = slot.buffer.take() {
                scratch = combine(scratch, b.release());
            }
            for b in slot.retired {
                scratch = combine(scratch, b.release());
            }
        }
        let weights = self
            .weights
            .take()
            .map_or(Ok(()), |b| match Rc::try_unwrap(b) {
                Ok(b) => b.release(),
                Err(b) => {
                    drop(b);
                    Ok(())
                }
            });
        let guard = self.context.enter()?;
        let module = self.kernels.take().map_or(Ok(()), Kernels::close);
        let pop = guard.finish();
        if module.is_err() || pop.is_err() {
            self.context.poison();
        }
        combine(combine(combine(scratch, weights), module), pop)
    }
}
impl Drop for HeadOwned<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
impl<'ctx> Context<'ctx> {
    pub fn original_native_head(
        &'ctx self,
        kind: u32,
        n: usize,
        vocab: usize,
        payload: &[u8],
        dispatch: NativeHeadDispatch,
    ) -> Result<OriginalNativeHead<'ctx>> {
        geometry(n, vocab)?;
        if !native_head_supported(kind) {
            return Err(Error::UnsupportedQwenOperation);
        }
        let bytes = native_head_row_bytes(kind, n)?
            .checked_mul(vocab)
            .ok_or(Error::InvalidSize)?;
        if payload.len() != bytes {
            return Err(Error::ShapeMismatch {
                expected: bytes,
                actual: payload.len(),
            });
        }
        // Unsealed assets refuse before admission/allocation; modules have a real owner
        // before pop so an uncertain Context never drops their driver dependencies.
        if native_asset().is_none() || iq_asset().is_none() || sampler_asset().is_none() {
            return Err(Error::UnsupportedQwenOperation);
        }
        admission(
            self,
            bytes.checked_add(n / 32 * 36).ok_or(Error::InvalidSize)?,
        )?;
        let mut owner = HeadOwned {
            context: self,
            weights: None,
            scalar_q8: None,
            kernels: None,
            kind,
            n,
            vocab,
            dispatch,
            failed: Cell::new(false),
            sampling: RefCell::new(Vec::new()),
        };
        let op = (|| {
            let guard = self.enter()?;
            let load = match Kernels::load() {
                Ok(k) => {
                    owner.kernels = Some(k);
                    Ok(())
                }
                Err(e) => Err(e),
            };
            let pop = guard.finish();
            if pop.is_err() {
                self.poison();
                self.retain_driver();
            }
            combine(load, pop)?;
            let mut weights = self.allocate(bytes)?;
            weights.copy_from(payload)?;
            owner.weights = Some(Rc::new(weights));
            owner.scalar_q8 = Some(self.allocate(n / 32 * 36)?);
            Ok(())
        })();
        if let Err(primary) = op {
            return combine(Err(primary), owner.close());
        }
        Ok(OriginalNativeHead {
            inner: Rc::new(owner),
        })
    }
}
impl<'ctx> OriginalNativeHead<'ctx> {
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.inner.validate(c)
    }
    pub fn kind(&self) -> u32 {
        self.inner.kind
    }
    pub fn columns(&self) -> usize {
        self.inner.n
    }
    pub fn vocabulary(&self) -> usize {
        self.inner.vocab
    }
    pub fn dispatch(&self) -> NativeHeadDispatch {
        self.inner.dispatch
    }
    pub fn weight_bytes(&self) -> usize {
        self.inner.weights.as_ref().map_or(0, |buffer| buffer.len())
    }
    /// Original MtpDrafter::bind borrows this exact native-head allocation for
    /// its full-vocabulary logits path. The returned owner is the same device
    /// allocation; retaining it adds no staging buffer or data copy.
    pub fn retain_weights(&self) -> Result<Rc<DeviceBuffer<'ctx>>> {
        self.inner.validate(self.inner.context)?;
        Ok(Rc::clone(
            self.inner.weights.as_ref().ok_or(Error::ContextPoisoned)?,
        ))
    }
    pub fn rows(&self, t: usize) -> Result<OriginalNativeHeadRows<'ctx>> {
        OriginalNativeHeadRows::new(self.inner.clone(), t)
    }
    /// Literal NativeHead::run: same model-owned scalar Q8 scratch, one
    /// quantization plus native MMVQ on the supplied actual explicit stream.
    pub fn run<'a>(
        &'a mut self,
        stream: &'a mut OriginalGpuStream<'ctx>,
        mixed: &'a DeviceBuffer<'ctx>,
        logits: &'a mut DeviceBuffer<'ctx>,
    ) -> Result<NativeHeadProjectionFlight<'a, 'ctx>> {
        self.inner.validate(self.inner.context)?;
        stream.validate_context(self.inner.context)?;
        let q8 = self
            .inner
            .scalar_q8
            .as_ref()
            .ok_or(Error::ContextPoisoned)?;
        let mut commands = projection_commands(&self.inner, mixed, q8, logits, 1)?;
        let kernels = self.inner.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        for command in &commands {
            kernels.module(command.name)?.admit(command)?;
        }
        let op = stream.with_enqueue(|h| {
            if h == 0 {
                return Err(Error::InvalidQwenShape);
            }
            for command in &mut commands {
                kernels.module(command.name)?.launch(h, command)?;
            }
            Ok(())
        });
        if let Err(primary) = op {
            let sync = stream.synchronize();
            if sync.is_err() || self.inner.context.is_poisoned() {
                self.inner.failed.set(true);
                std::mem::forget(commands);
            }
            return combine(Err(primary), sync);
        }
        Ok(NativeHeadProjectionFlight {
            head: self,
            stream,
            _mixed: mixed,
            _logits: logits,
            commands: Some(commands),
            active: true,
        })
    }
    pub fn close(self) -> Result<()> {
        match Rc::try_unwrap(self.inner) {
            Ok(mut h) => h.close(),
            Err(_) => Err(Error::InvalidQwenShape),
        }
    }
}
