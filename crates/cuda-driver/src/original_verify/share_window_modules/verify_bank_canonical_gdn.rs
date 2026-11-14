//! Entry points that open a verify bank and the canonical GDN image on a Context, the checked helpers shared by the
//! bank files (admit, poison, sealed asset), and the canonical state upload, reseed, read and close.

use super::{
    ASSET, ASSET_SHA, Arg, CANONICAL_BYTES, Canonical, Cell, Command, Context, DeviceBuffer, ENTRIES, Error,
    HISTORY_WORDS, LAYER_BYTES, Module, OriginalVerifyBank, OriginalVerifyCanonicalGdn, OriginalVerifyGeometry,
    RESERVE, Rc, Result, STATE_WORDS, combine,
};

/// `LELEKA_WINDOW_MODULE_CACHE=off`: every verifier bank loads its window modules again (A/B control).
pub(in super::super) fn share_window_modules() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::settings::var("LELEKA_WINDOW_MODULE_CACHE").is_ok_and(|v| v == "off" || v == "0"))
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
        states: [&[f32]; 36],
        histories: [&[f32]; 36],
    ) -> Result<OriginalVerifyCanonicalGdn<'ctx>> {
        let _span_canonical = crate::host_profile::span("drv.canonical_gdn");
        check_canonical_lengths(&states, &histories)?;
        admission(self, CANONICAL_BYTES)?;
        let mut owner =
            Canonical { context: self, buffer: Some(self.allocate(CANONICAL_BYTES)?), failed: Cell::new(false) };
        if let Err(primary) = owner.upload_layers(&states, &histories) {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(OriginalVerifyCanonicalGdn { inner: Rc::new(owner) })
    }
    pub fn original_verify_bank(&'ctx self, geometry: OriginalVerifyGeometry) -> Result<OriginalVerifyBank<'ctx>> {
        OriginalVerifyBank::new(self, geometry)
    }
}
pub(in super::super) fn check_canonical_lengths(states: &[&[f32]; 36], histories: &[&[f32]; 36]) -> Result<()> {
    for i in 0..36 {
        if states[i].len() != STATE_WORDS || histories[i].len() != HISTORY_WORDS {
            return Err(Error::InvalidQwenShape);
        }
    }
    Ok(())
}

/// Little-endian bytes of one layer's state then history; whether every word is finite. Two plain slice loops, not a
/// chained iterator: they compile to wide copies.
fn encode_layer(bytes: &mut [u8], state: &[f32], history: &[f32]) -> bool {
    let (head, tail) = bytes.split_at_mut(STATE_WORDS * 4);
    let mut finite = true;
    for (x, b) in state.iter().zip(head.chunks_exact_mut(4)) {
        finite &= x.is_finite();
        b.copy_from_slice(&x.to_le_bytes())
    }
    for (x, b) in history.iter().zip(tail.chunks_exact_mut(4)) {
        finite &= x.is_finite();
        b.copy_from_slice(&x.to_le_bytes())
    }
    finite
}

impl Canonical<'_> {
    /// One pass per layer converts to little-endian bytes and checks every word finite; a non-finite word refuses the
    /// intake before the layer is uploaded.
    fn upload_layers(&self, states: &[&[f32]; 36], histories: &[&[f32]; 36]) -> Result<()> {
        let mut bytes = zero(LAYER_BYTES)?;
        for i in 0..36 {
            if !encode_layer(&mut bytes, states[i], histories[i]) {
                return Err(Error::NonFiniteMmqOutput("Original canonical GDN intake"));
            }
            self.buffer.as_ref().ok_or(Error::ContextPoisoned)?.copy_from_range_shared(i * LAYER_BYTES, &bytes)?;
        }
        Ok(())
    }
    /// Overwrite the image in place (same device address, so every graph that captured it stays valid) with the next
    /// request's priors: the same checks and the same per-layer transfers as the intake of `new`.
    pub(in super::super) fn reseed(&self, states: [&[f32]; 36], histories: [&[f32]; 36]) -> Result<()> {
        check_canonical_lengths(&states, &histories)?;
        self.validate_context(self.context)?;
        self.upload_layers(&states, &histories)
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
        admit(c, self.buffer.as_ref().ok_or(Error::ContextPoisoned)?, CANONICAL_BYTES).map(|_| ())
    }
    pub(in super::super) fn span(&self, layer: usize, history: bool) -> Result<u64> {
        self.validate_context(self.context)?;
        if layer >= 36 {
            return Err(Error::InvalidQwenShape);
        }
        let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        let offset = layer * LAYER_BYTES + if history { STATE_WORDS * 4 } else { 0 };
        let bytes = if history { HISTORY_WORDS * 4 } else { STATE_WORDS * 4 };
        Ok(handle(b)?.checked_subspan(b.len(), offset, bytes)?.qwen_address())
    }
    pub fn with_layer<R>(&self, layer: usize, read: impl FnOnce(&[f32], &[f32]) -> Result<R>) -> Result<R> {
        self.validate_context(self.context)?;
        if layer >= 36 {
            return Err(Error::InvalidQwenShape);
        }
        let bytes = self.read_layer_bytes(layer)?;
        let mut values = Vec::new();
        values.try_reserve_exact(STATE_WORDS + HISTORY_WORDS).map_err(|_| Error::HostAllocation)?;
        values.extend(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
        if values.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("Original committed GDN"));
        }
        read(&values[..STATE_WORDS], &values[STATE_WORDS..])
    }
    /// The bytes of `layer` copied to the host and synchronized; a failed transfer poisons the context and leaks them.
    fn read_layer_bytes(&self, layer: usize) -> Result<Vec<u8>> {
        let mut bytes = zero(LAYER_BYTES)?;
        let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        let h = handle(b)?.checked_subspan(b.len(), layer * LAYER_BYTES, LAYER_BYTES)?;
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
    /// Overwrite the image in place (same device address) with `states` and `histories`, 117.7 MB host to device. The
    /// graphs that captured the image are idle: the caller parked the verifier first. A non-finite word refuses the
    /// layer that holds it, after the layers before it were written (a partial reseed: the caller retires the set).
    pub fn reseed(&self, states: [&[f32]; 36], histories: [&[f32]; 36]) -> Result<()> {
        self.inner.reseed(states, histories)
    }
    pub fn close(self) -> Result<()> {
        match Rc::try_unwrap(self.inner) {
            Ok(mut owner) => owner.close_inner(),
            Err(_) => Err(Error::InvalidQwenShape),
        }
    }
}
