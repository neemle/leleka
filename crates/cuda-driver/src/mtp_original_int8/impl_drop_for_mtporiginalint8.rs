//! Moved out of the parent module by STRA-338: impl Drop_for_MtpOriginalInt8, impl MtpOriginalInt8.

#[allow(unused_imports)]
use super::*;

impl Drop for MtpOriginalInt8<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

impl<'ctx> MtpOriginalInt8<'ctx> {
    pub(super) fn new_original_state(
        c: &'ctx Context<'ctx>,
        max_t: usize,
        main: Rc<DeviceBuffer<'ctx>>,
        spans: [(usize, usize); 7],
        prepared: ring_state::PreparedState<'ctx>,
    ) -> Result<Self> {
        let (slots, sizes) = layout(max_t)?;
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        for ptx in [
            include_bytes!("../mtp_original_tail.ptx").as_slice(),
            include_bytes!("../mtp_original_kv.ptx").as_slice(),
            include_bytes!("../qsa_native_decode.ptx").as_slice(),
        ] {
            if ptx.windows(8).any(|w| w == b"UNSEALED") {
                return Err(Error::UnsupportedQwenOperation);
            }
        }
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
        let mut o = Self {
            context: c,
            origin,
            max_t,
            slots,
            sizes,
            physical: Some(physical),
            current: None,
            failed: false,
            generation: 0,
        };
        let op = (|| {
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let load = (|| {
                for (i, (ptx, entries)) in [
                    (
                        include_bytes!("../mtp_original_tail.ptx").as_slice(),
                        TAIL_ENTRIES,
                    ),
                    (include_bytes!("../mtp_original_kv.ptx").as_slice(), KV_ENTRIES),
                    (
                        include_bytes!("../qsa_native_decode.ptx").as_slice(),
                        ATTN_ENTRIES,
                    ),
                ]
                .into_iter()
                .enumerate()
                {
                    o.physical_mut()?.modules[i] = Some(Module::load(ptx, entries)?);
                }
                Ok(())
            })();
            let pop = g.finish();
            if pop.is_err() {
                o.poison();
            }
            combine(load, pop)?;
            let (selected, mapped) = ring_state::Selected::from_prepared(prepared, main, spans)?;
            if selected.layout.resident {
                o.slots = 65536;
                for (i, n) in [134217728, 134217728, 4194304, 4194304, 262144]
                    .into_iter()
                    .enumerate()
                {
                    o.sizes[i] = n;
                    o.physical_mut()?.sizes[i] = n;
                }
            }
            o.physical_mut()?.selected = Some(selected);
            *o.physical_mut()?.mapped.get_mut() = mapped;
            let extras = o
                .sizes
                .into_iter()
                .enumerate()
                .filter(|(i, _)| !matches!(i,0..=9|12..=14))
                .try_fold(0usize, |a, (_, n)| {
                    a.checked_add(n).ok_or(Error::BudgetExceeded)
                })?;
            let need = extras.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
            if c.allocated_bytes()
                .checked_add(need)
                .is_none_or(|n| n > c.budget)
                || c.memory_info()?.0 < need
            {
                return Err(Error::BudgetExceeded);
            }
            for (i, n) in o.sizes.into_iter().enumerate() {
                if !matches!(i,0..=9|12..=14) {
                    o.physical_mut()?.buffers[i] = Some(c.allocate(n)?);
                }
            }
            o.validate()?;
            if c.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(e) = op {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    pub fn fully_resident(&self) -> Result<bool> {
        self.validate()?;
        Ok(self
            .physical()?
            .selected
            .as_ref()
            .is_some_and(|s| s.layout.resident))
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
            return self
                .physical()?
                .selected
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .read_page(page, runs);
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
    ) -> Result<usize> {
        let (_, sizes) = layout(max_t)?;
        sizes
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !matches!(i,0..=9|12..=14))
            .try_fold(
                ring_state::StateLayout::new(max_t, fully_resident)?.bytes,
                |a, (_, n)| a.checked_add(n).ok_or(Error::InvalidSize),
            )
    }
}
