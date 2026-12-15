//! Preparation of the ring state (PreparedState): budgeted layout, device and pinned host allocation, identity table,
//! zeroing and rollback on failure; pin_failure tells pinned-allocation failures (which allow fallback) from others.

use super::cleanup_fns::{close_mapped, release_state};
use super::{
    Context, DeviceBuffer, Error, MTP_ORIGINAL_PINNED_HOST_BYTES, MappedOwner, PreparedState, RESERVE, Result,
    StateLayout, combine, zero_bytes,
};
use crate::CurrentGuard;

/// Only actual CUDA pinned allocation/mapping failures choose Original fallback.
pub(in super::super) fn pin_failure(e: &Error) -> bool {
    matches!(e, Error::Driver { operation: "cuMemHostAlloc" | "cuMemHostGetDevicePointer_v2", .. })
}
impl<'ctx> PreparedState<'ctx> {
    pub(super) fn attempt(c: &'ctx Context<'ctx>, t: usize, resident: bool) -> Result<Self> {
        let layout = Self::budgeted_layout(c, t, resident)?;
        let mut o = Self { context: c, layout, state: None, pinned: std::array::from_fn(|_| None), mapped: None };
        if let Err(e) = o.build(resident) {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    fn budgeted_layout(c: &Context<'_>, t: usize, resident: bool) -> Result<StateLayout> {
        let layout = StateLayout::new(t, resident)?;
        let need = layout.bytes.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if c.allocated_bytes().checked_add(need).is_none_or(|n| n > c.budget) || c.memory_info()?.0 < need {
            return Err(Error::BudgetExceeded);
        }
        Ok(layout)
    }
    fn build(&mut self, resident: bool) -> Result<()> {
        self.state = Some(self.context.allocate(self.layout.bytes)?);
        self.pin_hosts(resident)?;
        self.write_identity_table(resident)?;
        self.zero_regions()
    }
    fn pin_hosts(&mut self, resident: bool) -> Result<()> {
        let c = self.context;
        let g = enter_poisoning(c)?;
        let pin = self.pin_owners(resident);
        let pop = g.finish();
        if pop.is_err() {
            c.poison();
            c.retain_driver();
        }
        combine(pin, pop)
    }
    fn pin_owners(&mut self, resident: bool) -> Result<()> {
        self.pinned[0] = Some(MappedOwner::new_for_state(self.context, 20)?);
        self.pinned[1] = Some(MappedOwner::new_for_state(self.context, 96)?);
        if !resident {
            self.mapped = Some(MappedOwner::new_for_state(self.context, MTP_ORIGINAL_PINNED_HOST_BYTES)?);
        }
        Ok(())
    }
    // Literal qsa_state_init identity/modulo table followed by qsa_state_zero.
    fn write_identity_table(&mut self, resident: bool) -> Result<()> {
        let bank = self.state.as_mut().ok_or(Error::ContextPoisoned)?;
        let mut tab = zero_bytes(65536 * 4)?;
        for (p, b) in tab.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = if resident { p } else { p % self.layout.slots };
            b.copy_from_slice(&(v as i32).to_le_bytes());
        }
        bank.copy_from_range(self.layout.offsets[4], &tab)
    }
    fn zero_regions(&self) -> Result<()> {
        let c = self.context;
        let bank = self.state.as_ref().ok_or(Error::ContextPoisoned)?;
        let g = enter_poisoning(c)?;
        let zero = self.zero_each(bank);
        let sync = c.driver.api.synchronize();
        let pop = g.finish();
        if zero.is_err() || sync.is_err() || pop.is_err() {
            c.poison();
            c.retain_driver();
        }
        combine(combine(zero, sync), pop)
    }
    fn zero_each(&self, bank: &DeviceBuffer<'_>) -> Result<()> {
        let init = self.pinned[0].as_ref().ok_or(Error::ContextPoisoned)?;
        for i in [0, 1, 2, 3, 5, 6, 7] {
            let h = bank.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(
                bank.bytes,
                self.layout.offsets[i],
                self.layout.sizes[i],
            )?;
            init.zero_state(h.qwen_address(), self.layout.sizes[i])?;
        }
        Ok(())
    }
    pub(in super::super) fn new(c: &'ctx Context<'ctx>, t: usize) -> Result<Self> {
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
    pub(in super::super) fn close(&mut self) -> Result<()> {
        let mut result = Ok(());
        // Every partial mapped allocation is closed before releasing actual state.
        let c = self.context;
        for owner in std::iter::once(&mut self.mapped).chain(self.pinned.iter_mut()) {
            if let Some(m) = owner.take() {
                result = combine(result, close_mapped(c, m));
            }
        }
        if let Some(b) = self.state.take() {
            result = combine(result, release_state(c, b));
        }
        result
    }
}
impl Drop for PreparedState<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// Enters the context; a failed entry leaves it poisoned and the driver retained.
fn enter_poisoning<'a>(c: &'a Context<'_>) -> Result<CurrentGuard<'a, 'a>> {
    c.enter().inspect_err(|_| {
        c.poison();
        c.retain_driver();
    })
}
