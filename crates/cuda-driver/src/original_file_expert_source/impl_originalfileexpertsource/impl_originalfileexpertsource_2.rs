//! Moved out of the parent module by STRA-338: impl OriginalFileExpertSource.

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalFileExpertSource<'ctx> {
    pub(in super::super) fn live(&self) -> Result<()> {
        if self.closed || self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        self.metadata_bytes()?;
        self.lease
            .validate_current()
            .map_err(|_| Error::InvalidSize)
    }
    pub(crate) fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.live()?;
        if !std::ptr::eq(c, self.context) {
            return Err(Error::UnexpectedContext);
        }
        Ok(())
    }
    pub(in super::super) fn parts(&self, l: usize, e: usize) -> Result<[&[u8]; 3]> {
        key(l, e)?;
        let mut p = [&[][..]; 3];
        for (i, r) in [
            LayerRole::FfnGateExperts,
            LayerRole::FfnUpExperts,
            LayerRole::FfnDownExperts,
        ]
        .into_iter()
        .enumerate()
        {
            let m = self
                .lease
                .member(l as u8, r)
                .map_err(|_| Error::InvalidSize)?;
            let first = m
                .absolute_start()
                .checked_add(
                    (e as u64)
                        .checked_mul(m.expert_bytes() as u64)
                        .ok_or(Error::InvalidSize)?,
                )
                .ok_or(Error::InvalidSize)?;
            p[i] = self
                .map
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .part(first, m.expert_bytes())?;
        }
        Ok(p)
    }
    pub fn source_digest(&self) -> [u8; 32] {
        self.lease.digest()
    }
    pub fn counters(&self) -> OriginalFileSourceCounters {
        self.counts.get()
    }
    pub fn resident_bytes(&self) -> usize {
        self.arena.as_ref().map_or(0, abi::Arena::bytes)
    }
    pub fn pinned_bytes(&self) -> usize {
        self.arena.as_ref().map_or(0, abi::Arena::pin_limit)
    }
    pub fn locked_bytes(&self) -> usize {
        self.arena.as_ref().map_or(0, abi::Arena::locked)
    }
    pub fn resident_lent_slots(&self) -> usize {
        self.lent_slots
    }
    pub fn complement_ready(&self) -> bool {
        self.ready
    }
    pub fn has_resident(&self, l: usize, e: usize) -> bool {
        key(l, e)
            .ok()
            .and_then(|i| self.offsets.get(i))
            .is_some_and(|o| *o != NONE)
    }
    pub fn transient(&self, l: usize, e: usize) -> bool {
        key(l, e).is_ok_and(|i| {
            !self.has_resident(l, e) && self.overrides.get(i).copied().unwrap_or(NONE) == NONE
        })
    }
    pub fn pcie_layer(&self, l: usize) -> bool {
        l < LAYERS && self.ready && self.pinned_bytes() > 0
    }
    pub fn set_fetch_threads(&mut self, n: i32) {
        self.fetch_threads = n.max(1) as usize;
    }
    pub fn begin_layer(&mut self, l: usize) -> Result<()> {
        self.live()?;
        if self.last_layer != Some(l) {
            self.epoch = self.epoch.wrapping_add(1);
            self.last_layer = Some(l);
        }
        Ok(())
    }
    pub fn metadata_bytes(&self) -> Result<usize> {
        // HashMap physical bucket bound (power-of-two group buckets, <=2x capacity),
        // plus complete source directory and all actual Vec capacities.
        let buckets = self
            .stage_of
            .capacity()
            .checked_next_power_of_two()
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::BudgetExceeded)?;
        let n = self
            .lease
            .metadata_bytes()
            .checked_add(size_of::<Self>())
            .and_then(|n| {
                n.checked_add(
                    (self.offsets.capacity() + self.overrides.capacity()) * size_of::<usize>()
                        + self.warm_stamp.capacity() * size_of::<u32>()
                        + self.stage.capacity() * size_of::<Stage>()
                        + self.staged.capacity() * size_of::<Exchange>(),
                )
            })
            .and_then(|n| n.checked_add(buckets * (size_of::<(usize, usize)>() + 1) + 16))
            .ok_or(Error::BudgetExceeded)?;
        if n > META_CAP {
            return Err(Error::BudgetExceeded);
        }
        Ok(n)
    }
    pub fn charged_source_bytes(&self) -> Result<usize> {
        self.charged_bytes()
    }
    pub(in super::super) fn charged_bytes(&self) -> Result<usize> {
        self.resident_bytes()
            .checked_add(self.exchange.as_ref().map_or(0, abi::Arena::bytes))
            .and_then(|n| n.checked_add(self.stage.len().checked_mul(self.maximum)?))
            .and_then(|n| n.checked_add(self.metadata_bytes().ok()?))
            .ok_or(Error::BudgetExceeded)
    }
    pub(in super::super) fn admit_extra(&self, n: usize) -> Result<()> {
        if self
            .charged_bytes()?
            .checked_add(n)
            .is_none_or(|n| n > SOURCE_CAP)
            || available_memory()? < n.checked_add(8 * GIB).ok_or(Error::BudgetExceeded)?
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
}
