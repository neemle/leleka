//! Moved out of the parent module by STRA-338: impl OriginalMtpFullForward.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalMtpFullForward<'ctx> {
    pub fn planned_device_bytes(vocab: usize, max_t: usize, coupled: bool) -> Result<usize> {
        if vocab == 0 || vocab > 262144 || !(1..=8).contains(&max_t) {
            return Err(Error::InvalidSize);
        }
        Ok(TailLayout::new(vocab, max_t, coupled)?.bytes)
    }
    pub(super) fn new(
        c: &'ctx Context<'ctx>,
        weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
        max_t: usize,
        coupled: bool,
    ) -> Result<Self> {
        Self::new_internal(c, weights, max_t, coupled, false)
    }
    pub(super) fn new_internal(
        c: &'ctx Context<'ctx>,
        weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
        max_t: usize,
        coupled: bool,
        original: bool,
    ) -> Result<Self> {
        weights.validate_context(c)?;
        if !(1..=8).contains(&max_t) {
            return Err(Error::InvalidQwenShape);
        }
        if symbols::ASSETS
            .iter()
            .any(|(p, _)| p.windows(8).any(|w| w == b"UNSEALED"))
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        let layout = TailLayout::new(weights.vocab, max_t, coupled)?;
        let original_layout = if original {
            Some(physical_layout::Layout::new(max_t)?)
        } else {
            None
        };
        let sizes = physical_layout::Layout::extra_sizes(weights.vocab, max_t, coupled)?;
        let own_bytes = match &original_layout {
            Some(l) => sizes
                .iter()
                .try_fold(l.bytes, |a, n| a.checked_add(*n).ok_or(Error::InvalidSize))?,
            None => layout.bytes,
        };
        let charge = own_bytes
            .checked_add(RESERVE_BYTES)
            .ok_or(Error::BudgetExceeded)?;
        if c.allocated_bytes()
            .checked_add(charge)
            .is_none_or(|n| n > c.budget)
            || c.memory_info()?.0 < charge
        {
            return Err(Error::BudgetExceeded);
        }
        let mut o = FullOwned {
            context: c,
            modules: Vec::new(),
            scratch: None,
            original_layout,
            extras: std::array::from_fn(|_| None),
            layout,
            weights,
            failed: Cell::new(false),
            mapped: RefCell::new(None),
            max_t,
            coupled,
            source: RefCell::new(None),
        };
        o.modules
            .try_reserve_exact(symbols::ASSETS.len())
            .map_err(|_| Error::HostAllocation)?;
        let op = (|| {
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let load = (|| {
                for (p, e) in &symbols::ASSETS[..symbols::CHAIN_ASSET] {
                    o.modules.push(Rc::new(FM::load(p, e)?));
                }
                if chain_mtp_assets() || daily_mtp() {
                    // chain_window.ptx: loaded only when selected, and only if it is the sealed one
                    crate::original_verify::chain::CHAIN.sealed()?;
                    let (p, e) = &symbols::ASSETS[symbols::CHAIN_ASSET];
                    o.modules.push(Rc::new(FM::load(p, e)?));
                }
                if daily_mtp() {
                    // sm120_attn_daily.ptx: the draft step's attention (opt-in, LELEKA_SM120_ATTN_DAILY_MTP=1); slot 22 follows the chain slot
                    crate::original_verify::sm120::ATTN_DAILY.sealed()?;
                    let (p, e) = &symbols::ASSETS[symbols::DAILY_ASSET];
                    o.modules.push(Rc::new(FM::load(p, e)?));
                }
                Ok(())
            })();
            let pop = g.finish();
            if pop.is_err() {
                c.poison();
                c.retain_driver();
            }
            combine(load, pop)?;
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let config = o.modules[17].configure_gr();
            let pop = g.finish();
            if pop.is_err() {
                c.poison();
                c.retain_driver();
            }
            let _actual = combine(config, pop)?;
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let mapped = if original {
                full_mapped::MappedOwner::original(max_t, coupled)
            } else {
                full_mapped::MappedOwner::new(max_t, coupled)
            };
            let pop = g.finish();
            if pop.is_err() {
                c.poison();
                c.retain_driver();
                let primary = match mapped {
                    Ok(actual) => {
                        std::mem::forget(actual);
                        Ok(())
                    }
                    Err(error) => Err(error),
                };
                return combine(primary, pop);
            }
            if original && mapped.is_err() {
                c.poison();
                c.retain_driver();
            }
            *o.mapped.get_mut() = Some(mapped?);
            o.scratch = Some(Rc::new(
                c.allocate(
                    o.original_layout
                        .as_ref()
                        .map_or(o.layout.bytes, |l| l.bytes),
                )?,
            ));
            if original {
                for (i, n) in sizes.into_iter().enumerate() {
                    if n != 0 {
                        o.extras[i] = Some(c.allocate(n)?);
                    }
                }
            }
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            // cuMemsetD8_v2 on device memory is asynchronous with respect to the host (it only orders on the legacy
            // default stream). Fence it inside the same guard: the non-original layout has no later synchronous copy
            // (the original one does, `copy_from_range` below), and the first kernel of a non-blocking stream must not
            // race the zeroing. Same pattern as `zero_state` + `synchronize` in mtp_original_ring_state.rs.
            let zero = o.modules[0]
                .zero(
                    o.scratch
                        .as_ref()
                        .ok_or(Error::ContextPoisoned)?
                        .handle
                        .ok_or(Error::ContextPoisoned)?
                        .qwen_address(),
                    o.original_layout
                        .as_ref()
                        .map_or(o.layout.bytes, |l| l.bytes),
                )
                .and_then(|()| c.driver.api.synchronize());
            let pop = g.finish();
            if zero.is_err() || pop.is_err() {
                c.poison();
                c.retain_driver();
            }
            combine(zero, pop)?;
            if let Some(l) = &o.original_layout {
                let mut ids = Vec::new();
                ids.try_reserve_exact(l.t * l.cap * 4)
                    .map_err(|_| Error::HostAllocation)?;
                for _ in 0..l.t {
                    for i in 0..l.cap {
                        ids.extend_from_slice(&(i as i32).to_le_bytes());
                    }
                }
                Rc::get_mut(o.scratch.as_mut().ok_or(Error::ContextPoisoned)?)
                    .ok_or(Error::InvalidQwenShape)?
                    .copy_from_range(l.offsets[4], &ids)?;
            }
            Ok(())
        })();
        if let Err(e) = op {
            return combine(Err(e), o.close());
        }
        Ok(Self { inner: Rc::new(o) })
    }
    pub fn allocated_bytes(&self) -> usize {
        self.inner.scratch.as_ref().map_or(0, |b| b.bytes)
            + self
                .inner
                .extras
                .iter()
                .flatten()
                .map(|b| b.bytes)
                .sum::<usize>()
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<FullOwned<'ctx>>()
            + self.inner.modules.capacity() * std::mem::size_of::<Rc<FM>>()
            + self
                .inner
                .modules
                .iter()
                .map(|m| m.metadata_bytes())
                .sum::<usize>()
            + self
                .inner
                .source
                .try_borrow()
                .ok()
                .and_then(|s| s.as_ref().map(|s| s.selection.ids().len() * 4))
                .unwrap_or(8 * 4)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.inner.validate(c)
    }
    pub fn is_failed(&self) -> bool {
        self.inner.failed.get() || self.inner.context.is_poisoned()
    }
    pub fn close(self) -> Result<()> {
        Rc::try_unwrap(self.inner)
            .map_err(|_| Error::InvalidQwenShape)?
            .close()
    }
}
