//! Bring-up of the QsaPromptKv owner: host memory check, pinned mapped host area, snapshot validation and restore,
//! selection admission and the append entries.

use super::{
    CompletedQsaKvAppend, Context, DeviceBuffer, Error, MappedAllocation, NativeBatchWorkspace, Origin, PAGE,
    PoolAddresses, Pools, QsaKvInputs, QsaKvOwnerId, QsaKvSnapshot, QsaPromptKv, QsaPromptStage, RESERVE, Rc, Resolver,
    Result, SelectedRows, Snapshot, StagedAppend, admit, checked, combine, offsets, resident_runs, stage_runs,
};
use leleka_context::geometry::QsaGeometry;

impl<'ctx> QsaPromptKv<'ctx> {
    pub(in super::super) fn new(c: &'ctx Context<'ctx>) -> Result<Self> {
        let slots = c.kv_resident_pages()?;
        admit(
            c,
            c.serving_geometry()
                .resident_bytes_with(slots, Resolver::map_bytes(slots)?)
                .map_err(|_| Error::BudgetExceeded)?,
        )?;
        let mut o = Self {
            context: c,
            origin: Rc::new(Origin),
            pools: Pools::empty(),
            current: None,
            mapped_current: None,
            mapped: None,
            resolver: None,
            slots,
            failed: false,
        };
        if let Err(e) = o.init_resources(slots) {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    /// Asset fails closed before host allocation. Root charges mapped AND immutable
    /// snapshot payload as separate actual host owners, never transient-cap credit.
    fn init_resources(&mut self, slots: usize) -> Result<()> {
        let c = self.context;
        self.resolver = Some(Resolver::new(c, slots)?);
        check_host_memory(c.serving_geometry())?;
        self.map_host()?;
        self.pools.allocate(c, resident_runs(slots)?)?;
        if c.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    /// Allocates the pinned mapped host area under the context guard.
    fn map_host(&mut self) -> Result<()> {
        let c = self.context;
        let g = c.enter()?;
        let mapped = MappedAllocation::new(c.serving_geometry());
        let pop = g.finish();
        match mapped {
            Ok(m) => {
                self.mapped = Some(m);
                if let Err(e) = pop {
                    c.poisoned.set(true);
                    return Err(e);
                }
                Ok(())
            }
            Err(e) => {
                if pop.is_err() {
                    c.poisoned.set(true);
                }
                combine(Err(e), pop)
            }
        }
    }
    pub fn empty_snapshot(&self) -> Result<QsaKvSnapshot> {
        self.validate()?;
        Ok(QsaKvSnapshot(Rc::new(Snapshot { origin: self.origin.clone(), pages: Rc::new(Box::new([])), end: 0 })))
    }
    pub fn owner_id(&self) -> QsaKvOwnerId {
        QsaKvOwnerId(self.origin.clone())
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.validate()
    }
    pub fn allocated_bytes(&self) -> usize {
        self.pools.bytes() + self.resolver.as_ref().map_or(0, Resolver::bytes)
    }
    /// Resident pages (VRAM slots) of this owner.
    pub fn resident_pages(&self) -> usize {
        self.slots
    }
    pub fn pinned_host_bytes(&self) -> usize {
        self.mapped.as_ref().map_or(0, MappedAllocation::bytes)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub fn validate(&self) -> Result<()> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        self.pools.validate(self.context, resident_runs(self.slots)?)?;
        self.resolver.as_ref().ok_or(Error::ContextPoisoned)?.validate()?;
        if self.mapped.is_none() {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    pub fn validate_snapshot(&self, s: &QsaKvSnapshot) -> Result<()> {
        self.validate()?;
        let geometry = self.context.serving_geometry();
        if !Rc::ptr_eq(&s.0.origin, &self.origin)
            || s.0.end > geometry.cells()
            || s.0.pages.len() < s.0.end.div_ceil(4)
            || s.0.pages.len() > geometry.pages()
        {
            return Err(Error::InvalidQwenShape);
        }
        for p in s.0.pages.iter().take(s.0.end.div_ceil(4)) {
            for (b, n) in p.bytes.iter().zip(PAGE) {
                if b.len() != n {
                    return Err(Error::InvalidSize);
                }
            }
        }
        Ok(())
    }
    pub(in super::super) fn host_addresses(&self) -> Result<[u64; 4]> {
        let m = self.mapped.as_ref().ok_or(Error::ContextPoisoned)?;
        let geometry = self.context.serving_geometry();
        let (offsets, runs) = (offsets(geometry)?, stage_runs(geometry)?);
        Ok([
            m.address(offsets[0], runs[0])?,
            m.address(offsets[1], runs[1])?,
            m.address(offsets[2], runs[2])?,
            m.address(offsets[3], runs[3])?,
        ])
    }
    /// Writes the pages of `s` that `previous` (the snapshot last written) does not already hold into the mapped host.
    fn write_pages(&mut self, previous: Option<&Rc<Snapshot>>, s: &QsaKvSnapshot) -> Result<()> {
        let m = self.mapped.as_mut().ok_or(Error::ContextPoisoned)?;
        let offsets = offsets(self.context.serving_geometry())?;
        for (p, page) in s.0.pages.iter().take(s.0.end.div_ceil(4)).enumerate() {
            if previous.is_some_and(|old| {
                Rc::ptr_eq(&old.origin, &s.0.origin)
                    && p < old.end.div_ceil(4)
                    && old.pages.get(p).is_some_and(|q| Rc::ptr_eq(q, page))
            }) {
                continue;
            }
            for i in 0..4 {
                m.write(offsets[i] + p * PAGE[i], &page.bytes[i])?;
            }
        }
        Ok(())
    }
    pub(in super::super) fn restore(&mut self, w: &mut NativeBatchWorkspace<'ctx>, s: &QsaKvSnapshot) -> Result<()> {
        self.validate_snapshot(s)?;
        w.validate_context(self.context)?;
        if self.current.as_ref().is_some_and(|x| Rc::ptr_eq(x, &s.0))
            && self.mapped_current.as_ref().is_some_and(|x| Rc::ptr_eq(x, &s.0))
        {
            return Ok(());
        }
        // No CPU host write may race an actual previous stream use. All successful public
        // operations drain; this fence additionally enforces the materialization dependency.
        self.context.synchronize()?;
        let previous = self.mapped_current.take();
        self.current = None;
        self.write_pages(previous.as_ref(), s)?;
        self.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(w, self.pools.table()?)?;
        self.mapped_current = Some(s.0.clone());
        self.current = Some(s.0.clone());
        Ok(())
    }
    pub(crate) fn resolved_addresses(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        s: &QsaKvSnapshot,
        inputs: &crate::QsaAttentionInputs<'_, '_>,
    ) -> Result<([u64; 4], u64, usize)> {
        let t = inputs.t;
        let (ids, steps) = self.admit_selection(s, (inputs.ids, inputs.steps), t)?;
        self.restore(w, s)?;
        let host = self.host_addresses()?;
        let resident = self.pools.addresses()?;
        let table = self.pools.table()?;
        self.resolver.as_mut().ok_or(Error::ContextPoisoned)?.resolve(
            w,
            table,
            SelectedRows { ids, steps, row_count: t },
            PoolAddresses { host, resident },
        )?;
        Ok((resident, table, s.0.end))
    }
    /// `s` belongs to this owner and the 1..=3 query rows' IDs and steps have their exact sizes; returns their
    /// device addresses.
    fn admit_selection(
        &self,
        s: &QsaKvSnapshot,
        (ids, steps): (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
        t: usize,
    ) -> Result<(u64, u64)> {
        self.validate_snapshot(s)?;
        if !(1..=3).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let ids = checked(self.context, ids, t * 2051 * 4)?;
        let steps = checked(self.context, steps, t * 16)?;
        Ok((ids, steps))
    }
    pub(crate) fn reject_alias(&self, b: &DeviceBuffer<'_>) -> Result<()> {
        for own in self.pools.buffers.iter().flatten().chain(self.pools.table.iter()) {
            if own.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                own.bytes,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
                return Err(Error::OutputAliasesInput);
            }
        }
        self.resolver.as_ref().ok_or(Error::ContextPoisoned)?.reject_alias(b)
    }
    /// Inputs are the genuine full F32 normalized/RoPE K,V outputs, not half cells.
    /// Successful result is privately minted after quantization/scales/full completion.
    pub fn append(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut QsaPromptStage<'ctx>,
        prior: &QsaKvSnapshot,
        inputs: &QsaKvInputs<'_, '_>,
    ) -> Result<CompletedQsaKvAppend> {
        self.append_bounded(workspace, StagedAppend { stage, prior }, inputs, 64)
    }
    pub fn append_for_prompt(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut QsaPromptStage<'ctx>,
        prior: &QsaKvSnapshot,
        inputs: &QsaKvInputs<'_, '_>,
    ) -> Result<CompletedQsaKvAppend> {
        self.append_bounded(workspace, StagedAppend { stage, prior }, inputs, 8192)
    }
}

/// The mapped host area plus 8 GiB of headroom must fit the available system memory.
fn check_host_memory(geometry: QsaGeometry) -> Result<()> {
    #[cfg(windows)]
    let available = libc::physical_memory()
        .and_then(|(_, available)| usize::try_from(available).ok())
        .ok_or(Error::HostAllocation)?;
    #[cfg(unix)]
    let text = std::fs::read_to_string("/proc/meminfo").map_err(|_| Error::HostAllocation)?;
    #[cfg(unix)]
    let available = text
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:")?.split_whitespace().next()?.parse::<usize>().ok())
        .and_then(|n| n.checked_mul(1024))
        .ok_or(Error::HostAllocation)?;
    let mapped_host = geometry.mapped_host_bytes().map_err(|_| Error::HostAllocation)?;
    if available < mapped_host + 8 * 1024 * 1024 * 1024 {
        return Err(Error::HostAllocation);
    }
    Ok(())
}
