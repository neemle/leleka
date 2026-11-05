//! Moved out of the parent module by STRA-338: fn pin_failure, impl PreparedState, impl Drop_for_PreparedState.

#[allow(unused_imports)]
use super::*;

/// Only actual CUDA pinned allocation/mapping failures choose Original fallback.
pub(in super::super) fn pin_failure(e: &Error) -> bool {
    matches!(
        e,
        Error::Driver {
            operation: "cuMemHostAlloc" | "cuMemHostGetDevicePointer_v2",
            ..
        }
    )
}
impl<'ctx> PreparedState<'ctx> {
    pub(super) fn attempt(c: &'ctx Context<'ctx>, t: usize, resident: bool) -> Result<Self> {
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
