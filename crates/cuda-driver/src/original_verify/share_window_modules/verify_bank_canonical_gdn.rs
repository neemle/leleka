//! Entry points that open a verify bank and the canonical GDN image on a Context, the checked helpers shared by the
//! bank files (admit, poison, sealed asset), and the canonical state upload, reseed, read and close.

use super::{
    ASSET, ASSET_SHA, Arg, Canonical, Cell, Command, Context, DeviceBuffer, ENTRIES, Error, Module, OriginalGdnShape,
    OriginalVerifyBank, OriginalVerifyCanonicalGdn, OriginalVerifyGeometry, RESERVE, Rc, Result, combine,
};

/// `LELEKA_WINDOW_MODULE_CACHE=off`: every verifier bank loads its window modules again (A/B control).
pub(in super::super) fn share_window_modules() -> bool {
    crate::settings::WINDOW_MODULE_CACHE.get()
}
pub(in super::super) fn admission(c: &Context<'_>, n: usize) -> Result<()> {
    let need = n.checked_add(RESERVE).ok_or(Error::InvalidSize)?;
    if c.is_poisoned() {
        return Err(Error::ContextPoisoned);
    }
    if c.allocated_bytes().checked_add(need).is_none_or(|x| x > c.budget_bytes()) || c.memory_info()?.0 < need {
        return Err(Error::BudgetExceeded);
    }
    Ok(())
}
pub(in super::super) fn handle(b: &DeviceBuffer<'_>) -> Result<crate::ffi::BufferHandle> {
    b.handle.ok_or(Error::ContextPoisoned)
}
pub(in super::super) fn admit(c: &Context<'_>, b: &DeviceBuffer<'_>, bytes: usize) -> Result<u64> {
    if !std::ptr::eq(c, b.context) {
        return Err(Error::ContextMismatch);
    }
    if b.len() != bytes {
        return Err(Error::ShapeMismatch { expected: bytes, actual: b.len() });
    }
    handle(b)?.validate_projection_extent(bytes, 4)?;
    Ok(handle(b)?.qwen_address())
}
/// The bank's poison: the flag plus the retained driver API. `#[track_caller]` so the line the first poison prints
/// names the call that gave up, not this helper (STRA-507).
#[track_caller]
pub(in super::super) fn poison(c: &Context<'_>) {
    c.poison();
    c.retain_driver()
}
pub(in super::super) fn transport(e: &Error) -> bool {
    match e {
        Error::Driver { .. } | Error::ContextPoisoned | Error::UnexpectedContext => true,
        Error::Multiple { primary, secondary } => transport(primary) || transport(secondary),
        _ => false,
    }
}
pub(in super::super) fn zero(n: usize) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    b.try_reserve_exact(n).map_err(|_| Error::HostAllocation)?;
    b.resize(n, 0);
    Ok(b)
}
pub(in super::super) fn check_commands(c: &Vec<Command>) -> Result<()> {
    let mut bytes = c.capacity().checked_mul(std::mem::size_of::<Command>()).ok_or(Error::InvalidSize)?;
    for x in c {
        bytes = bytes.checked_add(x.abi_bytes()?).ok_or(Error::InvalidSize)?;
    }
    if bytes > 16 << 20 {
        return Err(Error::HostAllocation);
    }
    Ok(())
}
pub(in super::super) fn command(
    name: &'static str,
    grid: [u32; 3],
    block: [u32; 3],
    args: Vec<Arg>,
) -> Result<Command> {
    Command::new(name, grid, block, 0, args)
}
pub(in super::super) fn sealed_asset(asset: &'static [u8], digest: [u8; 32]) -> Result<&'static [u8]> {
    if asset.len() < 2
        || asset.last() != Some(&0)
        || asset[..asset.len() - 1].contains(&0)
        || crate::qwen_ffi::sha256(&asset[..asset.len() - 1]) != digest
    {
        return Err(Error::UnsupportedQwenOperation);
    }
    Ok(asset)
}
/// Sealed `verify_gather_rows_*` kernels for the Original draft-head gather of
/// `MtpDrafter::bind` (`gather_rows`, mtp.cpp:406). The caller must hold the
/// owning context current and close the module while it still is.
pub(crate) fn gather_rows_module() -> Result<Module> {
    Module::load(sealed_asset(ASSET, ASSET_SHA)?, ENTRIES)
}
impl<'ctx> Context<'ctx> {
    pub fn original_verify_canonical_gdn(
        &'ctx self,
        states: &[&[f32]],
        histories: &[&[f32]],
    ) -> Result<OriginalVerifyCanonicalGdn<'ctx>> {
        let _span_canonical = crate::host_profile::span("drv.canonical_gdn");
        let shape = OriginalGdnShape::of(self.dims());
        check_canonical_lengths(shape, states, histories)?;
        admission(self, shape.canonical_bytes())?;
        let buffer = Some(self.allocate(shape.canonical_bytes())?);
        let mut owner = Canonical { context: self, shape, buffer, failed: Cell::new(false) };
        if let Err(primary) = owner.upload_layers(states, histories) {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(OriginalVerifyCanonicalGdn { inner: Rc::new(owner) })
    }
    pub fn original_verify_bank(&'ctx self, geometry: OriginalVerifyGeometry) -> Result<OriginalVerifyBank<'ctx>> {
        OriginalVerifyBank::new(self, geometry)
    }
}
pub(in super::super) fn check_canonical_lengths(
    shape: OriginalGdnShape,
    states: &[&[f32]],
    histories: &[&[f32]],
) -> Result<()> {
    let state_ok = states.len() == shape.layers && states.iter().all(|s| s.len() == shape.state_words());
    let history_ok = histories.len() == shape.layers && histories.iter().all(|h| h.len() == shape.history_words());
    if !state_ok || !history_ok {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}

/// Little-endian bytes of one layer's state then history; whether every word is finite. Two plain slice loops, not a
/// chained iterator: they compile to wide copies.
fn encode_layer(bytes: &mut [u8], state: &[f32], history: &[f32]) -> bool {
    let (head, tail) = bytes.split_at_mut(state.len() * 4);
    let mut finite = true;
    for (x, b) in state.iter().zip(head.as_chunks_mut::<4>().0.iter_mut()) {
        finite &= x.is_finite();
        b.copy_from_slice(&x.to_le_bytes())
    }
    for (x, b) in history.iter().zip(tail.as_chunks_mut::<4>().0.iter_mut()) {
        finite &= x.is_finite();
        b.copy_from_slice(&x.to_le_bytes())
    }
    finite
}

impl Canonical<'_> {
    /// One pass per layer converts to little-endian bytes and checks every word finite; a non-finite word refuses the
    /// intake before the layer is uploaded.
    fn upload_layers(&self, states: &[&[f32]], histories: &[&[f32]]) -> Result<()> {
        let layer_bytes = self.shape.layer_bytes();
        let mut bytes = zero(layer_bytes)?;
        for (i, (state, history)) in states.iter().zip(histories).enumerate() {
            if !encode_layer(&mut bytes, state, history) {
                return Err(Error::NonFiniteMmqOutput("Original canonical GDN intake"));
            }
            self.buffer.as_ref().ok_or(Error::ContextPoisoned)?.copy_from_range_shared(i * layer_bytes, &bytes)?;
        }
        Ok(())
    }
    /// Overwrite the image in place (same device address, so every graph that captured it stays valid) with the next
    /// request's priors: the same checks and the same per-layer transfers as the intake of `new`.
    pub(in super::super) fn reseed(&self, states: &[&[f32]], histories: &[&[f32]]) -> Result<()> {
        check_canonical_lengths(self.shape, states, histories)?;
        self.validate_context(self.context)?;
        self.upload_layers(states, histories)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffer.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.failed.get() || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        admit(c, self.buffer.as_ref().ok_or(Error::ContextPoisoned)?, self.shape.canonical_bytes()).map(|_| ())
    }
    pub(in super::super) fn span(&self, layer: usize, history: bool) -> Result<u64> {
        self.validate_context(self.context)?;
        if layer >= self.shape.layers {
            return Err(Error::InvalidQwenShape);
        }
        let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        let state_bytes = self.shape.state_words() * 4;
        let offset = layer * self.shape.layer_bytes() + if history { state_bytes } else { 0 };
        let bytes = if history { self.shape.history_words() * 4 } else { state_bytes };
        Ok(handle(b)?.checked_subspan(b.len(), offset, bytes)?.qwen_address())
    }
    pub fn with_layer<R>(&self, layer: usize, read: impl FnOnce(&[f32], &[f32]) -> Result<R>) -> Result<R> {
        self.validate_context(self.context)?;
        if layer >= self.shape.layers {
            return Err(Error::InvalidQwenShape);
        }
        let bytes = self.read_layer_bytes(layer)?;
        let mut values = Vec::new();
        values.try_reserve_exact(bytes.len() / 4).map_err(|_| Error::HostAllocation)?;
        values.extend(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
        if values.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("Original committed GDN"));
        }
        let (state, history) = values.split_at(self.shape.state_words());
        read(state, history)
    }
    /// The bytes of `layer` copied to the host and synchronized; a failed transfer poisons the context and leaks them.
    fn read_layer_bytes(&self, layer: usize) -> Result<Vec<u8>> {
        let layer_bytes = self.shape.layer_bytes();
        let mut bytes = zero(layer_bytes)?;
        let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        let h = handle(b)?.checked_subspan(b.len(), layer * layer_bytes, layer_bytes)?;
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_to(h, &mut bytes);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.as_ref().err().is_some_and(transport) || sync.is_err() || pop.is_err() {
            poison(self.context);
            std::mem::forget(bytes);
            return combine(combine(copy, sync), pop).map(|()| unreachable!());
        }
        combine(combine(copy, sync), pop)?;
        Ok(bytes)
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed.set(true);
        let Some(b) = self.buffer.take() else { return Ok(()) };
        if self.context.is_poisoned() {
            std::mem::forget(b);
            return Err(Error::ContextPoisoned);
        }
        b.release()
    }
}
impl Drop for Canonical<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl OriginalVerifyCanonicalGdn<'_> {
    pub fn allocated_bytes(&self) -> usize {
        self.inner.allocated_bytes()
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.inner.validate_context(c)
    }
    pub fn with_layer<R>(&self, layer: usize, read: impl FnOnce(&[f32], &[f32]) -> Result<R>) -> Result<R> {
        if Rc::strong_count(&self.inner) != 1 {
            return Err(Error::InvalidQwenShape);
        }
        self.inner.with_layer(layer, read)
    }
    /// Overwrite the image in place (same device address) with `states` and `histories`, all layers host to device. The
    /// graphs that captured the image are idle: the caller parked the verifier first. A non-finite word refuses the
    /// layer that holds it, after the layers before it were written (a partial reseed: the caller retires the set).
    pub fn reseed(&self, states: &[&[f32]], histories: &[&[f32]]) -> Result<()> {
        self.inner.reseed(states, histories)
    }
    pub fn close(self) -> Result<()> {
        match Rc::try_unwrap(self.inner) {
            Ok(mut owner) => owner.close_inner(),
            Err(_) => Err(Error::InvalidQwenShape),
        }
    }
}
