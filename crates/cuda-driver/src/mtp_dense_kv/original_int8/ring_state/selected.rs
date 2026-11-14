//! Selected, the chosen state of the ring: the prepared state paired with the shared main-bank spans, with span lookup,
//! alias and overlap checks, page reads, transfer and close.

use super::cleanup_fns::{close_mapped, release_state};
use super::{
    BufferHandle, Cell, Context, DeviceBuffer, Error, MappedOwner, PAGE_BYTES, PreparedState, Rc, Result, Selected,
    checked, combine, zero_bytes,
};

impl<'ctx> Selected<'ctx> {
    pub(in super::super) fn from_prepared(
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
            if let Some(m) = mapped {
                cleanup = combine(cleanup, close_mapped(c, m));
            }
            return combine(Err(e), combine(cleanup, o.close()));
        }
        Ok((o, mapped))
    }
    pub(in super::super) fn provides(&self, i: usize) -> bool {
        matches!(i,0..=9|12..=14)
    }
    pub(in super::super) fn span(&self, i: usize, offset: usize, n: usize) -> Result<BufferHandle> {
        if n == 0 {
            return Err(Error::InvalidSize);
        }
        let (b, base, size) = self.locate(i)?;
        if offset.checked_add(n).is_none_or(|e| e > size) {
            return Err(Error::InvalidSize);
        }
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(
            b.bytes,
            base.checked_add(offset).ok_or(Error::InvalidSize)?,
            n,
        )
    }
    fn locate(&self, i: usize) -> Result<(&DeviceBuffer<'ctx>, usize, usize)> {
        match i {
            0..=4 => {
                Ok((self.state.as_ref().ok_or(Error::ContextPoisoned)?, self.layout.offsets[i], self.layout.sizes[i]))
            }
            5..=9 | 12 | 13 => {
                let (o, s) = self.main_spans[main_span_index(i)];
                Ok((&*self.main, o, s))
            }
            14 => {
                Ok((self.state.as_ref().ok_or(Error::ContextPoisoned)?, self.layout.offsets[9], self.layout.sizes[9]))
            }
            _ => Err(Error::InvalidSize),
        }
    }
    pub(in super::super) fn validate(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.failed || c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let state = self.state.as_ref().ok_or(Error::ContextPoisoned)?;
        checked(c, state, self.layout.bytes)?;
        checked(c, &self.main, self.main_bytes)?;
        self.check_layout(state)?;
        if self.pinned.iter().any(Option::is_none) {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    /// The state does not overlap the main buffer, and the main spans are in range and pairwise disjoint.
    fn check_layout(&self, state: &DeviceBuffer<'_>) -> Result<()> {
        if state.handle.ok_or(Error::ContextPoisoned)?.overlaps(
            state.bytes,
            self.main.handle.ok_or(Error::ContextPoisoned)?,
            self.main_bytes,
        ) {
            return Err(Error::OutputAliasesInput);
        }
        for (i, (o, n)) in self.main_spans.into_iter().enumerate() {
            self.main.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(self.main_bytes, o, n)?;
            for (p, m) in self.main_spans.iter().take(i) {
                if o < *p + *m && *p < o + n {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    pub(in super::super) fn same_main(&self, main: &Rc<DeviceBuffer<'ctx>>) -> bool {
        Rc::ptr_eq(&self.main, main)
    }
    pub(in super::super) fn unique_bytes(&self) -> usize {
        self.state.as_ref().map_or(0, |b| b.bytes)
    }
    pub(in super::super) fn reject_state_alias(&self, b: &DeviceBuffer<'_>) -> Result<()> {
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        let s = self.state.as_ref().ok_or(Error::ContextPoisoned)?;
        if h.overlaps(b.bytes, s.handle.ok_or(Error::ContextPoisoned)?, s.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
    pub(in super::super) fn reject_main_alias(&self, b: &DeviceBuffer<'_>) -> Result<()> {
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
    pub(in super::super) fn transfer(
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
    pub(in super::super) fn copy_from(&self, i: usize, offset: usize, input: &[u8]) -> Result<()> {
        let h = self.span(i, offset, input.len())?;
        let mut v = Vec::new();
        v.try_reserve_exact(input.len()).map_err(|_| Error::HostAllocation)?;
        v.extend_from_slice(input);
        self.transfer(h, v, false).map(|_| ())
    }
    pub(in super::super) fn read_page(&self, page: usize, runs: &mut [Vec<u8>; 4]) -> Result<()> {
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
    pub(in super::super) fn close(&mut self) -> Result<()> {
        if self.failed && self.state.is_none() && self.pinned.iter().all(Option::is_none) {
            return Ok(());
        }
        self.failed = true;
        let mut result = Ok(());
        if self.context.is_poisoned() && !self.retained.replace(true) {
            std::mem::forget(Rc::clone(&self.main));
        }
        let c = self.context;
        for p in &mut self.pinned {
            if let Some(owner) = p.take() {
                result = combine(result, close_mapped(c, owner));
            }
        }
        if let Some(b) = self.state.take() {
            result = combine(result, release_state(c, b));
        }
        result
    }
}
impl Drop for Selected<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// Index into `main_spans` of the main-bank roles 5..=9, 12 and 13.
fn main_span_index(i: usize) -> usize {
    match i {
        5..=9 => i - 5,
        12 => 5,
        _ => 6,
    }
}
