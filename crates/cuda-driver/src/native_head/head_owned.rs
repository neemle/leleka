//! HeadOwned, the owner of the native head weights, scalar Q8 scratch and kernels: validation, upload, ordered release
//! or leak on an uncertain context, plus the Context entry point original_native_head and the OriginalNativeHead API.

use super::{
    Cell, Command, Context, DeviceBuffer, Error, HeadOwned, Kernels, NativeHeadDispatch, NativeHeadPayload,
    NativeHeadProjectionFlight, OriginalGpuStream, OriginalNativeHead, OriginalNativeHeadRows, Rc, RefCell, Result,
    admission, combine, geometry, iq_asset, native_asset, native_head_row_bytes, native_head_supported,
    projection_commands, sampler_asset,
};

impl HeadOwned<'_> {
    pub(super) fn validate(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.failed.get() || c.is_poisoned() || self.weights.is_none() || self.kernels.is_none() {
            Err(Error::ContextPoisoned)
        } else {
            Ok(())
        }
    }
    pub(super) fn close(&mut self) -> Result<()> {
        if self.is_released() {
            return Ok(());
        }
        self.failed.set(true);
        if self.context.is_poisoned() {
            self.leak_all();
            return Err(Error::ContextPoisoned);
        }
        let sync = self.context.synchronize();
        if sync.is_err() {
            self.context.poison();
            return combine(sync, self.close());
        }
        let scratch = self.release_scratch();
        let weights = self.release_weights();
        let guard = self.context.enter()?;
        let module = self.kernels.take().map_or(Ok(()), Kernels::close);
        let pop = guard.finish();
        if module.is_err() || pop.is_err() {
            self.context.poison();
        }
        combine(combine(combine(scratch, weights), module), pop)
    }
    fn is_released(&mut self) -> bool {
        self.weights.is_none()
            && self.scalar_q8.is_none()
            && self.kernels.is_none()
            && self.sampling.get_mut().is_empty()
    }
    /// An uncertain Context never frees: every owner is leaked and the driver retained.
    fn leak_all(&mut self) {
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
    }
    fn release_scratch(&mut self) -> Result<()> {
        let mut scratch = self.scalar_q8.take().map_or(Ok(()), DeviceBuffer::release);
        for mut slot in self.sampling.get_mut().drain(..) {
            if let Some(b) = slot.buffer.take() {
                scratch = combine(scratch, b.release());
            }
            for b in slot.retired {
                scratch = combine(scratch, b.release());
            }
        }
        scratch
    }
    fn release_weights(&mut self) -> Result<()> {
        self.weights.take().map_or(Ok(()), |b| match Rc::try_unwrap(b) {
            Ok(b) => b.release(),
            Err(b) => {
                drop(b);
                Ok(())
            }
        })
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
        head: NativeHeadPayload<'_>,
        dispatch: NativeHeadDispatch,
    ) -> Result<OriginalNativeHead<'ctx>> {
        let NativeHeadPayload { kind, columns: n, vocabulary: vocab, bytes: payload } = head;
        let bytes = head_payload_bytes(kind, n, vocab, payload)?;
        // Unsealed assets refuse before admission/allocation; modules have a real owner
        // before pop so an uncertain Context never drops their driver dependencies.
        if native_asset().is_none() || iq_asset().is_none() || sampler_asset().is_none() {
            return Err(Error::UnsupportedQwenOperation);
        }
        admission(self, bytes.checked_add(n / 32 * 36).ok_or(Error::InvalidSize)?)?;
        let mut owner = HeadOwned::empty(self, kind, n, vocab, dispatch);
        if let Err(primary) = owner.upload(bytes, payload) {
            return combine(Err(primary), owner.close());
        }
        Ok(OriginalNativeHead { inner: Rc::new(owner) })
    }
}
/// Validated byte size of the native head payload for `kind`, `n` columns and `vocab` rows.
fn head_payload_bytes(kind: u32, n: usize, vocab: usize, payload: &[u8]) -> Result<usize> {
    geometry(n, vocab)?;
    if !native_head_supported(kind) {
        return Err(Error::UnsupportedQwenOperation);
    }
    let bytes = native_head_row_bytes(kind, n)?.checked_mul(vocab).ok_or(Error::InvalidSize)?;
    if payload.len() != bytes {
        return Err(Error::ShapeMismatch { expected: bytes, actual: payload.len() });
    }
    Ok(bytes)
}
impl<'ctx> HeadOwned<'ctx> {
    fn empty(context: &'ctx Context<'ctx>, kind: u32, n: usize, vocab: usize, dispatch: NativeHeadDispatch) -> Self {
        Self {
            context,
            weights: None,
            scalar_q8: None,
            kernels: None,
            kind,
            n,
            vocab,
            dispatch,
            failed: Cell::new(false),
            sampling: RefCell::new(Vec::new()),
        }
    }
    fn upload(&mut self, bytes: usize, payload: &[u8]) -> Result<()> {
        let context = self.context;
        let guard = context.enter()?;
        let load = match Kernels::load() {
            Ok(k) => {
                self.kernels = Some(k);
                Ok(())
            }
            Err(e) => Err(e),
        };
        let pop = guard.finish();
        if pop.is_err() {
            context.poison();
            context.retain_driver();
        }
        combine(load, pop)?;
        let mut weights = context.allocate(bytes)?;
        weights.copy_from(payload)?;
        self.weights = Some(Rc::new(weights));
        self.scalar_q8 = Some(context.allocate(self.n / 32 * 36)?);
        Ok(())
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
        Ok(Rc::clone(self.inner.weights.as_ref().ok_or(Error::ContextPoisoned)?))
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
        let q8 = self.inner.scalar_q8.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut commands = projection_commands(&self.inner, mixed, q8, logits, 1)?;
        let kernels = self.inner.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        admit_all(kernels, &commands)?;
        if let Err(primary) = launch_all(stream, kernels, &mut commands) {
            return self.abort_run(stream, commands, primary);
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
    /// A failed enqueue drains the stream; an uncertain drain leaks the commands the device may still read.
    fn abort_run<T>(&self, stream: &mut OriginalGpuStream<'ctx>, commands: Vec<Command>, primary: Error) -> Result<T> {
        let sync = stream.synchronize();
        if sync.is_err() || self.inner.context.is_poisoned() {
            self.inner.failed.set(true);
            std::mem::forget(commands);
        }
        combine(Err(primary), sync)
    }
    pub fn close(self) -> Result<()> {
        match Rc::try_unwrap(self.inner) {
            Ok(mut h) => h.close(),
            Err(_) => Err(Error::InvalidQwenShape),
        }
    }
}
fn admit_all(kernels: &Kernels, commands: &[Command]) -> Result<()> {
    for command in commands {
        kernels.module(command.name)?.admit(command)?;
    }
    Ok(())
}
fn launch_all(stream: &mut OriginalGpuStream<'_>, kernels: &Kernels, commands: &mut [Command]) -> Result<()> {
    stream.with_enqueue(|h| {
        if h == 0 {
            return Err(Error::InvalidQwenShape);
        }
        for command in commands {
            kernels.module(command.name)?.launch(h, command)?;
        }
        Ok(())
    })
}
