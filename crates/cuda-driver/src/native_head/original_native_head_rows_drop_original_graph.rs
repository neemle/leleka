//! Lifecycle of the head results: Drop and graph-resource impls of OriginalNativeHeadRows, NativeHeadFlight finish and
//! drop, NativeHeadSelection accessors, and EmbedOwned (the embedding table owner) with original_native_embed.

use super::{
    Cell, Context, DeviceBuffer, EmbedOwned, Error, IQ_ENTRIES, MappedAllocation, Module, NativeHeadFlight,
    NativeHeadSampling, NativeHeadSelection, OriginalGraphResources, OriginalNativeEmbed, OriginalNativeHeadRows, Rc,
    Result, address, admission, combine, geometry, iq_asset, native_embed_supported, native_head_row_bytes, resources,
};

impl Drop for OriginalNativeHeadRows<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl resources::Sealed for OriginalNativeHeadRows<'_> {}
impl OriginalGraphResources for OriginalNativeHeadRows<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        OriginalNativeHeadRows::validate_context(self, c)
    }
}
impl<'ctx> NativeHeadFlight<'_, 'ctx> {
    pub fn finish(mut self, sampling: NativeHeadSampling<'_, 'ctx>) -> Result<NativeHeadSelection> {
        self.stream.synchronize()?;
        self.active = false;
        self.rows.finish_same_stream(self.stream, sampling)
    }
}
impl Drop for NativeHeadFlight<'_, '_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.stream.synchronize();
        }
    }
}
impl NativeHeadSelection {
    pub fn ids(&self) -> &[i32] {
        &self.ids
    }
    pub fn position(&self) -> u64 {
        self.position
    }
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }
    pub fn into_ids(self) -> Box<[i32]> {
        self.ids
    }
}
impl EmbedOwned<'_> {
    pub(super) fn validate(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.failed.get()
            || c.is_poisoned()
            || self.kernels.is_none()
            || self.mapped.is_none() && self.device.is_none()
        {
            Err(Error::ContextPoisoned)
        } else {
            Ok(())
        }
    }
    pub(super) fn address(&self) -> Result<u64> {
        if let Some(m) = &self.mapped {
            m.address(0, self.row * self.vocab)
        } else {
            address(self.device.as_ref().ok_or(Error::ContextPoisoned)?)
        }
    }
    pub(super) fn close(&mut self) -> Result<()> {
        if self.mapped.is_none() && self.device.is_none() && self.kernels.is_none() {
            return Ok(());
        }
        self.failed.set(true);
        let sync = self.context.synchronize();
        if sync.is_err() || self.context.is_poisoned() {
            return self.leak_after_failed_drain(sync);
        }
        self.release_drained()
    }
    fn leak_after_failed_drain(&mut self, sync: Result<()>) -> Result<()> {
        self.context.poison();
        self.context.retain_driver();
        std::mem::forget(self.mapped.take());
        std::mem::forget(self.device.take());
        std::mem::forget(self.kernels.take());
        combine(sync, Err(Error::ContextPoisoned))
    }
    fn release_drained(&mut self) -> Result<()> {
        let device = self.device.take().map_or(Ok(()), DeviceBuffer::release);
        let guard = self.context.enter()?;
        let mapped = self.mapped.take().map_or(Ok(()), |mut m| m.close());
        let kernels = self.kernels.take().map_or(Ok(()), Module::close);
        let pop = guard.finish();
        if mapped.is_err() || kernels.is_err() || pop.is_err() {
            self.context.poison();
        }
        combine(combine(combine(device, mapped), kernels), pop)
    }
}
impl Drop for EmbedOwned<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
impl<'ctx> Context<'ctx> {
    pub fn original_native_embed(
        &'ctx self,
        kind: u32,
        n: usize,
        vocab: usize,
        payload: &[u8],
    ) -> Result<OriginalNativeEmbed<'ctx>> {
        let (row, bytes) = embed_payload_bytes(kind, n, vocab, payload)?;
        let ptx = iq_asset().ok_or(Error::UnsupportedQwenOperation)?;
        let mut owner = EmbedOwned {
            context: self,
            mapped: None,
            device: None,
            kernels: None,
            kind,
            n,
            vocab,
            row,
            failed: Cell::new(false),
        };
        if let Err(primary) = owner.populate(ptx, bytes, payload) {
            return combine(Err(primary), owner.close());
        }
        Ok(OriginalNativeEmbed { inner: Rc::new(owner) })
    }
}
/// Validated (row bytes, table bytes) of the native embedding payload.
fn embed_payload_bytes(kind: u32, n: usize, vocab: usize, payload: &[u8]) -> Result<(usize, usize)> {
    geometry(n, vocab)?;
    if !native_embed_supported(kind) {
        return Err(Error::UnsupportedQwenOperation);
    }
    let row = native_head_row_bytes(kind, n)?;
    let bytes = row.checked_mul(vocab).ok_or(Error::InvalidSize)?;
    if payload.len() != bytes {
        return Err(Error::ShapeMismatch { expected: bytes, actual: payload.len() });
    }
    Ok((row, bytes))
}
impl<'ctx> EmbedOwned<'ctx> {
    fn populate(&mut self, ptx: &'static [u8], bytes: usize, payload: &[u8]) -> Result<()> {
        let context = self.context;
        let guard = context.enter()?;
        let module = match Module::load(ptx, IQ_ENTRIES) {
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
        combine(module, pop)?;
        self.place_table(bytes, payload)
    }
    fn place_table(&mut self, bytes: usize, payload: &[u8]) -> Result<()> {
        let context = self.context;
        let guard = context.enter()?;
        let mapped = MappedAllocation::new(bytes);
        let pop = guard.finish();
        if pop.is_err() {
            context.poison();
            context.retain_driver();
        }
        match combine(mapped, pop) {
            Ok(mut m) => {
                m.write(0, payload)?;
                self.mapped = Some(m);
            }
            Err(Error::Driver { operation: "cuMemHostAlloc", .. }) => {
                admission(context, bytes)?;
                self.device = Some(context.allocate(bytes)?);
                self.device.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(payload)?;
                eprintln!("strata: native embedding: cannot pin {} MiB, kept in VRAM instead", bytes >> 20);
            }
            Err(error) => return Err(error),
        }
        Ok(())
    }
}
