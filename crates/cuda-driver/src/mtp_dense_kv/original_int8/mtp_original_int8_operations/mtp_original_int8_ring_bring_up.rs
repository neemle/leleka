//! Bring-up of the original MTP int8 ring: byte budgets, the sealed PTX check, module loading, host mapping,
//! pool initialisation, and the retained physical resources and status queries of an open ring.

use super::{
    ATTN_ENTRIES, Cell, Context, DeviceBuffer, DraftShape, Error, KV_ENTRIES, MTP_ORIGINAL_PINNED_HOST_BYTES,
    MTP_ORIGINAL_SNAPSHOT_PAYLOAD_BYTES, MappedOwner, Module, MtpOriginalInt8, MtpOriginalRingResources, Origin, Page,
    PhysicalRing, RESERVE, Rc, Ref, RefCell, RefMut, Result, Snapshot, TAIL_ENTRIES, checked, combine, layout,
    zero_bytes,
};

/// The ring's tail and KV PTX images must be sealed (no placeholder artifact).
fn kv_assets_sealed() -> Result<()> {
    for ptx in [
        include_bytes!("../../../mtp_original_tail.ptx").as_slice(),
        include_bytes!("../../../mtp_original_kv.ptx").as_slice(),
    ] {
        if ptx.windows(8).any(|w| w == b"UNSEALED") {
            return Err(Error::UnsupportedQwenOperation);
        }
    }
    Ok(())
}
impl<'ctx> MtpOriginalInt8<'ctx> {
    pub fn planned_device_bytes(max_t: usize, shape: &DraftShape) -> Result<usize> {
        Ok(layout(max_t, shape)?.1.into_iter().sum())
    }
    pub fn pinned_host_bytes() -> usize {
        MTP_ORIGINAL_PINNED_HOST_BYTES
    }
    pub fn max_snapshot_payload_bytes() -> usize {
        MTP_ORIGINAL_SNAPSHOT_PAYLOAD_BYTES
    }
    pub fn max_snapshot_metadata_bytes() -> usize {
        std::mem::size_of::<Snapshot>()
            + std::mem::size_of::<Origin>()
            + 8 * std::mem::size_of::<usize>()
            + 65536 * (std::mem::size_of::<Rc<Page>>() + std::mem::size_of::<Page>() + 2 * std::mem::size_of::<usize>())
    }
    pub(in super::super) fn new(c: &'ctx Context<'ctx>, max_t: usize) -> Result<Self> {
        let (slots, sizes) = layout(max_t, &c.serving().draft_shape())?;
        if c.is_poisoned() || c.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        // Refuse placeholders before any host or device owner allocation.
        kv_assets_sealed()?;
        let needed = sizes.into_iter().sum::<usize>().checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if c.allocated_bytes().checked_add(needed).is_none_or(|n| n > c.budget) || c.memory_info()?.0 < needed {
            return Err(Error::BudgetExceeded);
        }
        let mut o = Self::unloaded(c, max_t, (slots, sizes));
        if let Err(e) = o.bring_up() {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    /// A ring that owns its (still empty) physical storage; no module, mapping or buffer exists yet.
    pub(in super::super) fn unloaded(
        c: &'ctx Context<'ctx>,
        max_t: usize,
        (slots, sizes): (usize, [usize; 15]),
    ) -> Self {
        let origin = Rc::new(Origin);
        let physical = Rc::new(PhysicalRing {
            context: c,
            origin: origin.clone(),
            sizes,
            buffers: std::array::from_fn(|_| None),
            modules: std::array::from_fn(|_| None),
            mapped: RefCell::new(None),
            selected: None,
            failed: Cell::new(false),
            active: Cell::new(true),
        });
        Self {
            context: c,
            origin,
            max_t,
            slots,
            sizes,
            physical: Some(physical),
            current: None,
            failed: false,
            generation: 0,
        }
    }
    fn bring_up(&mut self) -> Result<()> {
        let c = self.context;
        let guard = c.enter().inspect_err(|_| {
            c.poison();
            c.retain_driver();
        })?;
        let load = self.load_modules();
        let pop = guard.finish();
        if pop.is_err() {
            self.poison();
        }
        combine(load, pop)?;
        for (i, n) in self.sizes.into_iter().enumerate() {
            self.physical_mut()?.buffers[i] = Some(c.allocate(n)?);
        }
        self.init_pools()?;
        if c.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    fn load_modules(&mut self) -> Result<()> {
        self.physical_mut()?.modules[0] =
            Some(Module::load(include_bytes!("../../../mtp_original_tail.ptx"), TAIL_ENTRIES)?);
        self.physical_mut()?.modules[1] =
            Some(Module::load(include_bytes!("../../../mtp_original_kv.ptx"), KV_ENTRIES)?);
        self.physical_mut()?.modules[2] =
            Some(Module::load(include_bytes!("../../../qsa_native_decode.ptx"), ATTN_ENTRIES)?);
        self.map_host()
    }
    fn map_host(&mut self) -> Result<()> {
        *self.physical_mut()?.mapped.get_mut() = Some(MappedOwner::new()?);
        if self.physical()?.mapped.borrow().as_ref().is_none_or(|m| m.bytes() != MTP_ORIGINAL_PINNED_HOST_BYTES) {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
    /// Real initialized pools; no reader ever names an unwritten logical cell.
    fn init_pools(&mut self) -> Result<()> {
        for i in 0..4 {
            self.copy_from_physical(i, &zero_bytes(self.sizes[i])?)?;
        }
        let mut table = zero_bytes(65536 * 4)?;
        for (p, b) in table.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            b.copy_from_slice(&((p % self.slots) as i32).to_le_bytes());
        }
        self.copy_from_physical(4, &table)
    }
    pub(in super::super) fn physical(&self) -> Result<&PhysicalRing<'ctx>> {
        self.physical.as_deref().ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn physical_mut(&mut self) -> Result<&mut PhysicalRing<'ctx>> {
        Rc::get_mut(self.physical.as_mut().ok_or(Error::ContextPoisoned)?).ok_or(Error::InvalidQwenShape)
    }
    pub(in super::super) fn buffer(&self, i: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.physical()?.buffers.get(i).and_then(Option::as_ref).ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn buffers(&self) -> Result<&[Option<DeviceBuffer<'ctx>>; 15]> {
        Ok(&self.physical()?.buffers)
    }
    pub(in super::super) fn mapped(&self) -> Result<Ref<'_, MappedOwner>> {
        Ref::filter_map(self.physical()?.mapped.try_borrow().map_err(|_| Error::InvalidQwenShape)?, Option::as_ref)
            .map_err(|_| Error::ContextPoisoned)
    }
    pub(in super::super) fn mapped_mut(&self) -> Result<RefMut<'_, MappedOwner>> {
        RefMut::filter_map(
            self.physical()?.mapped.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?,
            Option::as_mut,
        )
        .map_err(|_| Error::ContextPoisoned)
    }
    pub(in super::super) fn copy_from_physical(&self, i: usize, input: &[u8]) -> Result<()> {
        if let Some(s) = &self.physical()?.selected {
            if s.provides(i) {
                return s.copy_from(i, 0, input);
            }
        }
        let b = self.buffer(i)?;
        let mut staging = b.staging(input.len())?;
        staging.copy_from_slice(input);
        b.copy_staged(staging, false).map(|_| ())
    }
    pub(crate) fn retain_physical_resources(&self) -> Result<MtpOriginalRingResources<'ctx>> {
        self.validate()?;
        Ok(MtpOriginalRingResources { physical: Rc::clone(self.physical.as_ref().ok_or(Error::ContextPoisoned)?) })
    }
    pub fn physical_metadata_bytes() -> usize {
        std::mem::size_of::<PhysicalRing<'ctx>>() + 2 * std::mem::size_of::<usize>()
    }

    pub(in super::super) fn address(&self, i: usize) -> Result<u64> {
        if let Some(s) = &self.physical()?.selected {
            if s.provides(i) {
                return Ok(s.span(i, 0, self.sizes[i])?.qwen_address());
            }
        }
        checked(self.context, self.buffer(i)?, self.sizes[i])
    }
    pub(in super::super) fn sub(&self, i: usize, o: usize, n: usize) -> Result<u64> {
        if let Some(s) = &self.physical()?.selected {
            if s.provides(i) {
                return Ok(s.span(i, o, n)?.qwen_address());
            }
        }
        Ok(self.buffer(i)?.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(self.sizes[i], o, n)?.qwen_address())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.physical.as_ref().map_or(0, |p| {
            p.buffers.iter().flatten().map(|b| b.bytes).sum::<usize>()
                + p.selected.as_ref().map_or(0, |s| s.unique_bytes())
        })
    }
    pub fn is_failed(&self) -> bool {
        self.failed
            || self.context.is_poisoned()
            || self.context.handle.is_none()
            || self.physical.as_ref().is_none_or(|p| p.failed.get() || !p.active.get())
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.validate()
    }
}
