//! State adoption of MtpOriginalInt8: seals and loads the state modules, binds the selected ring state or allocates
//! the extra pools, and exposes host addresses and encoded pages; Drop of MtpOriginalInt8 lives here too.

use super::{
    ATTN_ENTRIES, Context, DeviceBuffer, DraftShape, Error, HOST_OFFSETS, HOST_RUNS, KV_ENTRIES, MappedOwner, Module,
    MtpOriginalInt8, PAGE_BYTES, RESERVE, Rc, Result, TAIL_ENTRIES, combine, layout, ring_state,
};

impl Drop for MtpOriginalInt8<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// The tail, KV and QSA PTX images must be sealed (no placeholder artifact).
fn original_state_sealed() -> Result<()> {
    for ptx in [
        include_bytes!("../../mtp_original_tail.ptx").as_slice(),
        include_bytes!("../../mtp_original_kv.ptx").as_slice(),
        include_bytes!("../../qsa_native_decode.ptx").as_slice(),
    ] {
        if ptx.windows(8).any(|w| w == b"UNSEALED") {
            return Err(Error::UnsupportedQwenOperation);
        }
    }
    Ok(())
}
impl<'ctx> MtpOriginalInt8<'ctx> {
    pub(super) fn new_original_state(
        c: &'ctx Context<'ctx>,
        max_t: usize,
        main: Rc<DeviceBuffer<'ctx>>,
        spans: [(usize, usize); 7],
        prepared: ring_state::PreparedState<'ctx>,
    ) -> Result<Self> {
        let (slots, sizes) = layout(max_t, &c.serving().draft_shape())?;
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        original_state_sealed()?;
        let mut o = Self::unloaded(c, max_t, (slots, sizes));
        if let Err(e) = o.bring_up_state(main, spans, prepared) {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    fn bring_up_state(
        &mut self,
        main: Rc<DeviceBuffer<'ctx>>,
        spans: [(usize, usize); 7],
        prepared: ring_state::PreparedState<'ctx>,
    ) -> Result<()> {
        let c = self.context;
        let g = c.enter().inspect_err(|_| {
            c.poison();
            c.retain_driver();
        })?;
        let load = self.load_state_modules();
        let pop = g.finish();
        if pop.is_err() {
            self.poison();
        }
        combine(load, pop)?;
        let (selected, mapped) = ring_state::Selected::from_prepared(prepared, main, spans)?;
        self.adopt_selected(selected, mapped)?;
        self.allocate_extras()?;
        self.validate()?;
        if c.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    fn load_state_modules(&mut self) -> Result<()> {
        for (i, (ptx, entries)) in [
            (include_bytes!("../../mtp_original_tail.ptx").as_slice(), TAIL_ENTRIES),
            (include_bytes!("../../mtp_original_kv.ptx").as_slice(), KV_ENTRIES),
            (include_bytes!("../../qsa_native_decode.ptx").as_slice(), ATTN_ENTRIES),
        ]
        .into_iter()
        .enumerate()
        {
            self.physical_mut()?.modules[i] = Some(Module::load(ptx, entries)?);
        }
        Ok(())
    }
    /// Bind the selected state; a fully resident one resizes the five state pools to their resident extents.
    fn adopt_selected(&mut self, selected: ring_state::Selected<'ctx>, mapped: Option<MappedOwner>) -> Result<()> {
        if selected.layout.resident {
            self.slots = 65536;
            for (i, n) in [134217728, 134217728, 4194304, 4194304, 262144].into_iter().enumerate() {
                self.sizes[i] = n;
                self.physical_mut()?.sizes[i] = n;
            }
        }
        self.physical_mut()?.selected = Some(selected);
        *self.physical_mut()?.mapped.get_mut() = mapped;
        Ok(())
    }
    /// Charge and allocate the pools the selected state does not provide.
    fn allocate_extras(&mut self) -> Result<()> {
        let c = self.context;
        let extras = self
            .sizes
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !matches!(i, 0..=9 | 12..=14))
            .try_fold(0usize, |a, (_, n)| a.checked_add(n).ok_or(Error::BudgetExceeded))?;
        let need = extras.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if c.allocated_bytes().checked_add(need).is_none_or(|n| n > c.budget) || c.memory_info()?.0 < need {
            return Err(Error::BudgetExceeded);
        }
        for (i, n) in self.sizes.into_iter().enumerate() {
            if !matches!(i, 0..=9 | 12..=14) {
                self.physical_mut()?.buffers[i] = Some(c.allocate(n)?);
            }
        }
        Ok(())
    }
    pub fn fully_resident(&self) -> Result<bool> {
        self.validate()?;
        Ok(self.physical()?.selected.as_ref().is_some_and(|s| s.layout.resident))
    }
    pub fn actual_pinned_host_bytes(&self) -> Result<usize> {
        let p = self.physical()?;
        let m = p.mapped.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        Ok((if p.selected.is_some() { 116 } else { 0 }) + m.as_ref().map_or(0, MappedOwner::bytes))
    }
    pub(super) fn host_addresses(&self) -> Result<[u64; 4]> {
        if self.fully_resident()? {
            return Ok([0; 4]);
        }
        let mapped = self.mapped()?;
        let mut a = [0; 4];
        for (i, n) in HOST_RUNS.into_iter().enumerate() {
            a[i] = mapped.address(HOST_OFFSETS[i], n)?;
        }
        Ok(a)
    }
    pub(super) fn read_encoded_page(&self, page: usize, runs: &mut [Vec<u8>; 4]) -> Result<()> {
        if self.fully_resident()? {
            return self.physical()?.selected.as_ref().ok_or(Error::ContextPoisoned)?.read_page(page, runs);
        }
        let mapped = self.mapped()?;
        for (i, n) in PAGE_BYTES.into_iter().enumerate() {
            if runs[i].len() != n {
                return Err(Error::InvalidSize);
            }
            mapped.read_into(HOST_OFFSETS[i] + page * n, &mut runs[i])?;
        }
        Ok(())
    }
    pub(super) fn validate_original_main(&self, main: &Rc<DeviceBuffer<'ctx>>) -> Result<()> {
        if let Some(s) = &self.physical()?.selected {
            if !s.same_main(main) {
                return Err(Error::InvalidQwenShape);
            }
        }
        Ok(())
    }
    pub(super) fn reject_state_alias(&self, b: &DeviceBuffer<'_>) -> Result<()> {
        if let Some(s) = &self.physical()?.selected {
            s.reject_state_alias(b)?;
        }
        Ok(())
    }
    /// State+retained diagnostic owners only; main bank is counted by paired layout.
    pub fn planned_original_state_device_bytes(
        max_t: usize,
        fully_resident: bool,
        shape: &DraftShape,
    ) -> Result<usize> {
        let (_, sizes) = layout(max_t, shape)?;
        sizes
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !matches!(i,0..=9|12..=14))
            .try_fold(ring_state::StateLayout::new(max_t, fully_resident)?.bytes, |a, (_, n)| {
                a.checked_add(n).ok_or(Error::InvalidSize)
            })
    }
}
