//! Moved out of the parent module by STRA-338: impl QsaPromptKv.

#[allow(unused_imports)]
use super::*;

impl<'ctx> QsaPromptKv<'ctx> {
    pub(super) fn new(c: &'ctx Context<'ctx>) -> Result<Self> {
        let slots = crate::serving_context::kv_resident_pages()?;
        admit(
            c,
            geometry()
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
        let r = (|| {
            // Asset fails closed before host allocation. Root charges mapped AND immutable
            // snapshot payload as separate actual host owners, never transient-cap credit.
            o.resolver = Some(Resolver::new(c, slots)?);
            #[cfg(windows)]
            let available = libc::physical_memory()
                .and_then(|(_, available)| usize::try_from(available).ok())
                .ok_or(Error::HostAllocation)?;
            #[cfg(unix)]
            let text =
                std::fs::read_to_string("/proc/meminfo").map_err(|_| Error::HostAllocation)?;
            #[cfg(unix)]
            let available = text
                .lines()
                .find_map(|line| {
                    line.strip_prefix("MemAvailable:")?
                        .split_whitespace()
                        .next()?
                        .parse::<usize>()
                        .ok()
                })
                .and_then(|n| n.checked_mul(1024))
                .ok_or(Error::HostAllocation)?;
            let mapped_host = geometry()
                .mapped_host_bytes()
                .map_err(|_| Error::HostAllocation)?;
            if available < mapped_host + 8 * 1024 * 1024 * 1024 {
                return Err(Error::HostAllocation);
            }
            let g = c.enter()?;
            let mapped = MappedAllocation::new();
            let pop = g.finish();
            match mapped {
                Ok(m) => {
                    o.mapped = Some(m);
                    if let Err(e) = pop {
                        c.poisoned.set(true);
                        return Err(e);
                    }
                }
                Err(e) => {
                    if pop.is_err() {
                        c.poisoned.set(true);
                    }
                    return combine(Err(e), pop);
                }
            }
            o.pools.allocate(c, resident_runs(slots)?)?;
            if c.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(e) = r {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    pub fn empty_snapshot(&self) -> Result<QsaKvSnapshot> {
        self.validate()?;
        Ok(QsaKvSnapshot(Rc::new(Snapshot {
            origin: self.origin.clone(),
            pages: Rc::new(Box::new([])),
            end: 0,
        })))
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
        self.resolver
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate()?;
        if self.mapped.is_none() {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    pub fn validate_snapshot(&self, s: &QsaKvSnapshot) -> Result<()> {
        self.validate()?;
        if !Rc::ptr_eq(&s.0.origin, &self.origin)
            || s.0.end > geometry().cells()
            || s.0.pages.len() < s.0.end.div_ceil(4)
            || s.0.pages.len() > geometry().pages()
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
    pub(super) fn host_addresses(&self) -> Result<[u64; 4]> {
        let m = self.mapped.as_ref().ok_or(Error::ContextPoisoned)?;
        let (offsets, runs) = (offsets()?, stage_runs()?);
        Ok([
            m.address(offsets[0], runs[0])?,
            m.address(offsets[1], runs[1])?,
            m.address(offsets[2], runs[2])?,
            m.address(offsets[3], runs[3])?,
        ])
    }
    pub(super) fn restore(&mut self, w: &mut NativeBatchWorkspace<'ctx>, s: &QsaKvSnapshot) -> Result<()> {
        self.validate_snapshot(s)?;
        w.validate_context(self.context)?;
        if self.current.as_ref().is_some_and(|x| Rc::ptr_eq(x, &s.0))
            && self
                .mapped_current
                .as_ref()
                .is_some_and(|x| Rc::ptr_eq(x, &s.0))
        {
            return Ok(());
        }
        // No CPU host write may race an actual previous stream use. All successful public
        // operations drain; this fence additionally enforces the materialization dependency.
        self.context.synchronize()?;
        let previous = self.mapped_current.take();
        self.current = None;
        let m = self.mapped.as_mut().ok_or(Error::ContextPoisoned)?;
        let offsets = offsets()?;
        for (p, page) in s.0.pages.iter().take(s.0.end.div_ceil(4)).enumerate() {
            if previous.as_ref().is_some_and(|old| {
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
        self.resolver
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .reset(w, self.pools.table()?)?;
        self.mapped_current = Some(s.0.clone());
        self.current = Some(s.0.clone());
        Ok(())
    }
    pub(crate) fn resolved_addresses(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        s: &QsaKvSnapshot,
        ids: &DeviceBuffer<'_>,
        steps: &DeviceBuffer<'_>,
        t: usize,
    ) -> Result<([u64; 4], u64, usize)> {
        self.validate_snapshot(s)?;
        if !(1..=3).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let ids = checked(self.context, ids, t * 2051 * 4)?;
        let steps = checked(self.context, steps, t * 16)?;
        self.restore(w, s)?;
        let host = self.host_addresses()?;
        let resident = self.pools.addresses()?;
        let table = self.pools.table()?;
        self.resolver
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .resolve(w, table, ids, steps, t, host, resident)?;
        Ok((resident, table, s.0.end))
    }
    pub(crate) fn reject_alias(&self, b: &DeviceBuffer<'_>) -> Result<()> {
        for own in self
            .pools
            .buffers
            .iter()
            .flatten()
            .chain(self.pools.table.iter())
        {
            if own.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                own.bytes,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
                return Err(Error::OutputAliasesInput);
            }
        }
        self.resolver
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .reject_alias(b)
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
        self.append_bounded(workspace,stage,prior,inputs,64)
    }
    pub fn append_for_prompt(&mut self,workspace:&mut NativeBatchWorkspace<'ctx>,stage:&mut QsaPromptStage<'ctx>,prior:&QsaKvSnapshot,inputs:&QsaKvInputs<'_, '_>)->Result<CompletedQsaKvAppend> {
        self.append_bounded(workspace,stage,prior,inputs,8192)
    }
    pub(super) fn append_bounded(&mut self,workspace:&mut NativeBatchWorkspace<'ctx>,stage:&mut QsaPromptStage<'ctx>,prior:&QsaKvSnapshot,inputs:&QsaKvInputs<'_, '_>,limit:usize)->Result<CompletedQsaKvAppend> {
        let QsaKvInputs { keys, values, t } = inputs;
        let (keys, values, t) = (*keys, *values, *t);
        self.validate_snapshot(prior)?;
        stage.validate(self.context)?;
        workspace.validate_context(self.context)?;
        if !(1..=limit).contains(&t)
            || prior
                .0
                .end
                .checked_add(t)
                .is_none_or(|n| n > geometry().cells())
        {
            return Err(Error::InvalidQwenShape);
        }
        let end = prior.0.end + t;
        let k = checked(self.context, keys, t * 512 * 4)?;
        let v = checked(self.context, values, t * 512 * 4)?;
        if keys.handle.ok_or(Error::ContextPoisoned)?.overlaps(
            keys.bytes,
            values.handle.ok_or(Error::ContextPoisoned)?,
            values.bytes,
        ) {
            return Err(Error::OutputAliasesInput);
        }
        for p in self
            .pools
            .buffers
            .iter()
            .chain(stage.pools.buffers.iter())
            .flatten()
            .chain(stage.status.iter())
        {
            for b in [keys, values] {
                if p.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                    p.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        workspace.reject_alias(keys.handle.ok_or(Error::ContextPoisoned)?, keys.bytes)?;
        workspace.reject_alias(values.handle.ok_or(Error::ContextPoisoned)?, values.bytes)?;
        // Reserve snapshot metadata and completed page storage BEFORE device writes.
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(end.div_ceil(4))
            .map_err(|_| Error::HostAllocation)?;
        pages.extend(prior.0.pages[..prior.0.end.div_ceil(4)].iter().cloned());
        let first = prior.0.end / 4;
        let mut completed = Vec::new();
        completed
            .try_reserve_exact(17)
            .map_err(|_| Error::HostAllocation)?;
        for _ in first..end.div_ceil(4) {
            let mut a = Vec::new();
            a.try_reserve_exact(4).map_err(|_| Error::HostAllocation)?;
            for n in PAGE {
                let mut b = Vec::new();
                b.try_reserve_exact(n).map_err(|_| Error::HostAllocation)?;
                b.resize(n, 0);
                a.push(b);
            }
            completed.push(a);
        }
        stage.restore(self, prior)?;
        self.restore(workspace, prior)?;
        // Initialize new host-page tails; no uninitialized bytes enter canonical snapshots.
        for p in prior.0.end.div_ceil(4)..end.div_ceil(4) {
            for i in 0..4 {
                stage.pools.buffers[i]
                    .as_mut()
                    .ok_or(Error::ContextPoisoned)?
                    .copy_from_range(p * PAGE[i], &completed[p - first][i])?;
            }
        }
        let status = stage.status.as_mut().ok_or(Error::ContextPoisoned)?;
        status.copy_from(&[0; 4])?;
        let sa = checked(self.context, status, 4)?;
        let rp = self.pools.addresses()?;
        let sp = stage.pools.addresses()?;
        let hp = self.host_addresses()?;
        let guard = Arguments::new(vec![
            Arg::U64(k),
            Arg::U64(v),
            Arg::I32((t * 512) as i32),
            Arg::U64(sa),
        ])?;
        stage.run(
            workspace,
            0,
            [(t * 512).div_ceil(256) as u32, 1, 1],
            256,
            guard,
        )?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        let args = Arguments::new(vec![
            Arg::U64(k),
            Arg::U64(v),
            Arg::I64(prior.0.end as i64),
            Arg::U64(self.pools.table()?),
            Arg::I64(4),
            Arg::U64(rp[0]),
            Arg::U64(rp[1]),
            Arg::U64(rp[2]),
            Arg::U64(rp[3]),
            Arg::U64(sp[0]),
            Arg::U64(sp[1]),
            Arg::U64(sp[2]),
            Arg::U64(sp[3]),
            Arg::U64(hp[0]),
            Arg::U64(hp[1]),
            Arg::U64(hp[2]),
            Arg::U64(hp[3]),
        ])?;
        let scales = Arguments::new(vec![
            Arg::U64(sp[2]),
            Arg::U64(sp[3]),
            Arg::I32(prior.0.end as i32),
            Arg::I32(end as i32),
            Arg::U64(sa),
        ])?;
        stage.current = None;
        self.current = None;
        self.mapped_current = None;
        stage.run(workspace, 1, [t as u32, 2, 8], 64, args)?;
        stage.run(workspace, 2, [1, 1, 1], 256, scales)?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        for (p, bufs) in (first..end.div_ceil(4)).zip(completed.iter_mut()) {
            for (i, b) in bufs.iter_mut().enumerate() {
                let pool = stage.pools.buffers[i]
                    .as_ref()
                    .ok_or(Error::ContextPoisoned)?;
                read_range(pool, p * PAGE[i], b)?;
            }
        }
        for (p, bufs) in (first..end.div_ceil(4)).zip(completed) {
            let mut it = bufs.into_iter();
            let page = Rc::new(Page {
                bytes: [
                    it.next().ok_or(Error::InvalidSize)?.into_boxed_slice(),
                    it.next().ok_or(Error::InvalidSize)?.into_boxed_slice(),
                    it.next().ok_or(Error::InvalidSize)?.into_boxed_slice(),
                    it.next().ok_or(Error::InvalidSize)?.into_boxed_slice(),
                ],
            });
            if p < pages.len() {
                pages[p] = page;
            } else {
                pages.push(page);
            }
        }
        let result = QsaKvSnapshot(Rc::new(Snapshot {
            origin: self.origin.clone(),
            pages: Rc::new(pages.into_boxed_slice()),
            end,
        }));
        stage.current = Some(result.0.clone());
        self.current = Some(result.0.clone());
        self.mapped_current = Some(result.0.clone());
        Ok(CompletedQsaKvAppend {
            final_snapshot: result,
            first: prior.0.end,
            rows: t,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.current = None;
        self.mapped_current = None;
        let mut r = Ok(());
        if let Some(o) = self.resolver.take() {
            r = combine(r, o.close());
        }
        if let Some(mut m) = self.mapped.take() {
            // Closing while failed Context cannot prove DMA complete: retain actual pinned
            // host allocation/library just as actual device owners are retained on poison.
            if self.context.is_poisoned() {
                std::mem::forget(m);
                r = combine(r, Err(Error::ContextPoisoned));
            } else {
                match self.context.enter() {
                    Ok(g) => {
                        let sync = self.context.driver.api.synchronize();
                        let pop = g.finish();
                        let safe = sync.is_ok() && pop.is_ok();
                        r = combine(r, combine(sync, pop));
                        if safe {
                            // Re-enter the exact Context only after drain AND pop proved
                            // completion. No uncertain launch input is freed by this cleanup.
                            match self.context.enter() {
                                Ok(g) => {
                                    let free = m.close();
                                    let pop = g.finish();
                                    if free.is_err() || pop.is_err() {
                                        self.context.poisoned.set(true);
                                    }
                                    r = combine(r, combine(free, pop));
                                }
                                Err(e) => {
                                    std::mem::forget(m);
                                    r = combine(r, Err(e));
                                }
                            }
                        } else {
                            self.context.poisoned.set(true);
                            std::mem::forget(m);
                        }
                    }
                    Err(e) => {
                        std::mem::forget(m);
                        r = combine(r, Err(e));
                    }
                }
            }
        }
        combine(r, self.pools.close())
    }
}
