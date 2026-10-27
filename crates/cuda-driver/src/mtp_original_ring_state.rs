//! Private Original qsa_state Cursor16 carve + selected MTP main-bank loans.
//! Addresses derive from whole owned banks; no DeviceBuffer-shaped fake views.
use super::*;
use crate::ffi::BufferHandle;
#[derive(Clone)]
pub(super) struct StateLayout {
    pub(super) sizes: [usize; 12],
    pub(super) offsets: [usize; 12],
    pub(super) bytes: usize,
    pub(super) slots: usize,
    pub(super) resident: bool,
}
fn a16(n: usize) -> Result<usize> {
    n.checked_add(15).map(|n| n & !15).ok_or(Error::InvalidSize)
}
impl StateLayout {
    pub(super) fn new(t: usize, resident: bool) -> Result<Self> {
        if !(1..=8).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let slots = if resident {
            MTP_ORIGINAL_MAX_CELLS / 4
        } else {
            (MTP_ORIGINAL_WINDOW + 4 * t + 64).div_ceil(4)
        };
        let pooled = if resident {
            MTP_ORIGINAL_MAX_CELLS / 4 + 2
        } else {
            2
        };
        // Literal qsa_state_init, INT8, without_key=false, share_rope!=nullptr.
        let sizes = [
            slots * 2048,
            slots * 2048,
            slots * 64,
            slots * 64,
            65536 * 4,
            3 * 128 * 4,
            128 * 4,
            pooled * 128 * 4,
            4,
            16,
            4,
            24 * 4,
        ];
        let mut offsets = [0; 12];
        let mut used = 0usize;
        for (i, n) in sizes.into_iter().enumerate() {
            offsets[i] = used;
            used = a16(used.checked_add(n).ok_or(Error::InvalidSize)?)?;
        }
        // qsa_state_bytes adds pool padding64 + four16 cursor allowances,
        // block_pos16 and counts/status16+16; Cursor's actual spans stay exact.
        let bytes = a16(slots * 4224 + 128 + 65536 * 4 + 1536 + 512 + pooled * 512 + 16 + 32 + 96)?
            .checked_add(256)
            .ok_or(Error::InvalidSize)?;
        if used > bytes {
            return Err(Error::InvalidSize);
        }
        Ok(Self {
            sizes,
            offsets,
            bytes,
            slots,
            resident,
        })
    }
}
pub(super) struct Selected<'ctx> {
    context: &'ctx Context<'ctx>,
    pub(super) layout: StateLayout,
    state: Option<DeviceBuffer<'ctx>>,
    main: Rc<DeviceBuffer<'ctx>>,
    main_bytes: usize,
    main_spans: [(usize, usize); 7],
    pinned: [Option<MappedOwner>; 2],
    failed: bool,
    retained: Cell<bool>,
}
impl<'ctx> Selected<'ctx> {
    pub(super) fn from_prepared(
        mut prepared: PreparedState<'ctx>,
        main: Rc<DeviceBuffer<'ctx>>,
        main_spans: [(usize, usize); 7],
    ) -> Result<(Self, Option<MappedOwner>)> {
        let c = prepared.context;
        checked(c, &main, main.bytes)?;
        let o = Self {
            context: c,
            layout: prepared.layout.clone(),
            state: prepared.state.take(),
            main_bytes: main.bytes,
            main,
            main_spans,
            pinned: std::array::from_fn(|i| prepared.pinned[i].take()),
            failed: false,
            retained: Cell::new(false),
        };
        let mapped = prepared.mapped.take();
        if let Err(e) = o.validate(c) {
            let mut o = o;
            let mut cleanup = Ok(());
            if let Some(mut m) = mapped {
                let r = if c.is_poisoned() {
                    std::mem::forget(m);
                    Err(Error::ContextPoisoned)
                } else {
                    match c.enter() {
                        Ok(g) => combine(m.close(), g.finish()),
                        Err(e) => {
                            std::mem::forget(m);
                            Err(e)
                        }
                    }
                };
                if r.is_err() {
                    c.poison();
                    c.retain_driver();
                }
                cleanup = combine(cleanup, r);
            }
            return combine(Err(e), combine(cleanup, o.close()));
        }
        Ok((o, mapped))
    }
    pub(super) fn provides(&self, i: usize) -> bool {
        matches!(i,0..=9|12..=14)
    }
    pub(super) fn span(&self, i: usize, offset: usize, n: usize) -> Result<BufferHandle> {
        if n == 0 {
            return Err(Error::InvalidSize);
        }
        let (b, base, size) = match i {
            0..=4 => (
                self.state.as_ref().ok_or(Error::ContextPoisoned)?,
                self.layout.offsets[i],
                self.layout.sizes[i],
            ),
            5..=9 | 12 | 13 => {
                let k = match i {
                    5 => 0,
                    6 => 1,
                    7 => 2,
                    8 => 3,
                    9 => 4,
                    12 => 5,
                    _ => 6,
                };
                let (o, s) = self.main_spans[k];
                (&*self.main, o, s)
            }
            14 => (
                self.state.as_ref().ok_or(Error::ContextPoisoned)?,
                self.layout.offsets[9],
                self.layout.sizes[9],
            ),
            _ => return Err(Error::InvalidSize),
        };
        if offset.checked_add(n).is_none_or(|e| e > size) {
            return Err(Error::InvalidSize);
        }
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(
            b.bytes,
            base.checked_add(offset).ok_or(Error::InvalidSize)?,
            n,
        )
    }
    pub(super) fn validate(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.failed || c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let state = self.state.as_ref().ok_or(Error::ContextPoisoned)?;
        checked(c, state, self.layout.bytes)?;
        checked(c, &self.main, self.main_bytes)?;
        if state.handle.ok_or(Error::ContextPoisoned)?.overlaps(
            state.bytes,
            self.main.handle.ok_or(Error::ContextPoisoned)?,
            self.main_bytes,
        ) {
            return Err(Error::OutputAliasesInput);
        }
        for (i, (o, n)) in self.main_spans.into_iter().enumerate() {
            self.main
                .handle
                .ok_or(Error::ContextPoisoned)?
                .checked_subspan(self.main_bytes, o, n)?;
            for (p, m) in self.main_spans.iter().take(i) {
                if o < *p + *m && *p < o + n {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        if self.pinned.iter().any(Option::is_none) {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    pub(super) fn same_main(&self, main: &Rc<DeviceBuffer<'ctx>>) -> bool {
        Rc::ptr_eq(&self.main, main)
    }
    pub(super) fn unique_bytes(&self) -> usize {
        self.state.as_ref().map_or(0, |b| b.bytes)
    }
    pub(super) fn reject_state_alias(&self, b: &DeviceBuffer<'_>) -> Result<()> {
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        let s = self.state.as_ref().ok_or(Error::ContextPoisoned)?;
        if h.overlaps(b.bytes, s.handle.ok_or(Error::ContextPoisoned)?, s.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
    pub(super) fn reject_main_alias(&self, b: &DeviceBuffer<'_>) -> Result<()> {
        if b.handle.ok_or(Error::ContextPoisoned)?.overlaps(
            b.bytes,
            self.main.handle.ok_or(Error::ContextPoisoned)?,
            self.main_bytes,
        ) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
    // Same actual Context copy/sync/pop, owning staging retained on uncertainty.
    pub(super) fn transfer(
        &self,
        handle: BufferHandle,
        mut staging: Vec<u8>,
        download: bool,
    ) -> Result<Vec<u8>> {
        self.validate(self.context)?;
        let g = self.context.enter().inspect_err(|_| {
            self.context.poison();
            self.context.retain_driver();
        })?;
        let copy = if download {
            self.context.driver.api.copy_to(handle, &mut staging)
        } else {
            self.context.driver.api.copy_from(handle, &staging)
        };
        let sync = self.context.driver.api.synchronize();
        let pop = g.finish();
        if sync.is_err() || pop.is_err() {
            std::mem::forget(staging);
            self.context.poison();
            self.context.retain_driver();
            return combine(combine(copy, sync), pop).map(|()| Vec::new());
        }
        combine(combine(copy, sync), pop)?;
        Ok(staging)
    }
    pub(super) fn copy_from(&self, i: usize, offset: usize, input: &[u8]) -> Result<()> {
        let h = self.span(i, offset, input.len())?;
        let mut v = Vec::new();
        v.try_reserve_exact(input.len())
            .map_err(|_| Error::HostAllocation)?;
        v.extend_from_slice(input);
        self.transfer(h, v, false).map(|_| ())
    }
    pub(super) fn read_page(&self, page: usize, runs: &mut [Vec<u8>; 4]) -> Result<()> {
        if !self.layout.resident || page >= 65536 {
            return Err(Error::InvalidSize);
        }
        for (i, n) in PAGE_BYTES.into_iter().enumerate() {
            if runs[i].len() != n {
                return Err(Error::InvalidSize);
            }
            let h = self.span(i, page * n, n)?;
            let v = self.transfer(h, zero_bytes(n)?, true)?;
            runs[i].copy_from_slice(&v);
        }
        Ok(())
    }
    pub(super) fn close(&mut self) -> Result<()> {
        if self.failed && self.state.is_none() && self.pinned.iter().all(Option::is_none) {
            return Ok(());
        }
        self.failed = true;
        let mut result = Ok(());
        if self.context.is_poisoned() && !self.retained.replace(true) {
            std::mem::forget(Rc::clone(&self.main));
        }
        for p in &mut self.pinned {
            if let Some(mut owner) = p.take() {
                let r = if self.context.is_poisoned() {
                    std::mem::forget(owner);
                    Err(Error::ContextPoisoned)
                } else {
                    match self.context.enter() {
                        Ok(g) => combine(owner.close(), g.finish()),
                        Err(e) => {
                            std::mem::forget(owner);
                            Err(e)
                        }
                    }
                };
                if r.is_err() {
                    self.context.poison();
                    self.context.retain_driver();
                }
                result = combine(result, r);
            }
        }
        if let Some(b) = self.state.take() {
            let r = if self.context.is_poisoned() {
                std::mem::forget(b);
                Err(Error::ContextPoisoned)
            } else {
                b.release()
            };
            if r.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            result = combine(result, r);
        }
        result
    }
}
impl Drop for Selected<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
/// Only actual CUDA pinned allocation/mapping failures choose Original fallback.
pub(super) fn pin_failure(e: &Error) -> bool {
    matches!(
        e,
        Error::Driver {
            operation: "cuMemHostAlloc" | "cuMemHostGetDevicePointer_v2",
            ..
        }
    )
}

/// Not a numerical/canonical certificate. Owns actual state initialization resources
/// before the Original main Bump arena is allocated.
pub(super) struct PreparedState<'ctx> {
    context: &'ctx Context<'ctx>,
    layout: StateLayout,
    state: Option<DeviceBuffer<'ctx>>,
    pinned: [Option<MappedOwner>; 2],
    mapped: Option<MappedOwner>,
}
impl<'ctx> PreparedState<'ctx> {
    fn attempt(c: &'ctx Context<'ctx>, t: usize, resident: bool) -> Result<Self> {
        let layout = StateLayout::new(t, resident)?;
        let need = layout
            .bytes
            .checked_add(RESERVE)
            .ok_or(Error::BudgetExceeded)?;
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if c.allocated_bytes()
            .checked_add(need)
            .is_none_or(|n| n > c.budget)
            || c.memory_info()?.0 < need
        {
            return Err(Error::BudgetExceeded);
        }
        let mut o = Self {
            context: c,
            layout,
            state: None,
            pinned: std::array::from_fn(|_| None),
            mapped: None,
        };
        let op = (|| {
            o.state = Some(c.allocate(o.layout.bytes)?);
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let pin = (|| {
                o.pinned[0] = Some(MappedOwner::new_for_state(c, 20)?);
                o.pinned[1] = Some(MappedOwner::new_for_state(c, 96)?);
                if !resident {
                    o.mapped = Some(MappedOwner::new_for_state(
                        c,
                        MTP_ORIGINAL_PINNED_HOST_BYTES,
                    )?);
                }
                Ok(())
            })();
            let pop = g.finish();
            if pop.is_err() {
                c.poison();
                c.retain_driver();
            }
            combine(pin, pop)?;
            // Literal qsa_state_init identity/modulo table followed by qsa_state_zero.
            let bank = o.state.as_mut().ok_or(Error::ContextPoisoned)?;
            let mut tab = zero_bytes(65536 * 4)?;
            for (p, b) in tab.chunks_exact_mut(4).enumerate() {
                let v = if resident { p } else { p % o.layout.slots };
                b.copy_from_slice(&(v as i32).to_le_bytes());
            }
            bank.copy_from_range(o.layout.offsets[4], &tab)?;
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let zero = (|| {
                let init = o.pinned[0].as_ref().ok_or(Error::ContextPoisoned)?;
                for i in [0, 1, 2, 3, 5, 6, 7] {
                    let h = bank.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(
                        bank.bytes,
                        o.layout.offsets[i],
                        o.layout.sizes[i],
                    )?;
                    init.zero_state(h.qwen_address(), o.layout.sizes[i])?;
                }
                Ok(())
            })();
            let sync = c.driver.api.synchronize();
            let pop = g.finish();
            if zero.is_err() || sync.is_err() || pop.is_err() {
                c.poison();
                c.retain_driver();
            }
            combine(combine(zero, sync), pop)?;
            Ok(())
        })();
        if let Err(e) = op {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    pub(super) fn new(c: &'ctx Context<'ctx>, t: usize) -> Result<Self> {
        // No fallback on allocation, loader, invalid argument or uncertain cleanup.
        match Self::attempt(c, t, false) {
            Ok(o) => Ok(o),
            Err(e) => {
                if !pin_failure(&e) || c.is_poisoned() {
                    return Err(e);
                }
                Self::attempt(c, t, true)
            }
        }
    }
    pub(super) fn close(&mut self) -> Result<()> {
        let mut result = Ok(());
        // Every partial mapped allocation is closed before releasing actual state.
        for owner in std::iter::once(&mut self.mapped).chain(self.pinned.iter_mut()) {
            if let Some(mut m) = owner.take() {
                let r = if self.context.is_poisoned() {
                    std::mem::forget(m);
                    Err(Error::ContextPoisoned)
                } else {
                    match self.context.enter() {
                        Ok(g) => combine(m.close(), g.finish()),
                        Err(e) => {
                            std::mem::forget(m);
                            Err(e)
                        }
                    }
                };
                if r.is_err() {
                    self.context.poison();
                    self.context.retain_driver();
                }
                result = combine(result, r);
            }
        }
        if let Some(b) = self.state.take() {
            let r = if self.context.is_poisoned() {
                std::mem::forget(b);
                Err(Error::ContextPoisoned)
            } else {
                b.release()
            };
            if r.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            result = combine(result, r);
        }
        result
    }
}
impl Drop for PreparedState<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
