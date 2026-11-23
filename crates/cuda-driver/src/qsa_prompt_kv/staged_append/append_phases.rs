//! STRA-338 size: the phases of `QsaPromptKv::append_bounded`, extracted in call order.

use super::{
    Arg, Arguments, CompletedQsaKvAppend, DeviceBuffer, Error, LaunchGeometry, NativeBatchWorkspace, PAGE, Page,
    QsaKvSnapshot, QsaPromptKv, QsaPromptStage, Rc, Result, Snapshot, checked, read_range,
};

type Completed = Vec<Vec<Vec<u8>>>;

/// Reserves the new snapshot's page list (seeded with the prior pages) and the host pages the append completes.
fn reserve_pages(prior: &QsaKvSnapshot, end: usize, exact: bool) -> Result<(Vec<Rc<Page>>, Completed, usize)> {
    let mut pages = Vec::new();
    pages.try_reserve_exact(end.div_ceil(4)).map_err(|_| Error::HostAllocation)?;
    pages.extend(prior.0.pages[..prior.0.end.div_ceil(4)].iter().cloned());
    let first = prior.0.end / 4;
    let mut completed = Vec::new();
    let capacity = if exact { end.div_ceil(4) - first } else { 17 };
    completed.try_reserve_exact(capacity).map_err(|_| Error::HostAllocation)?;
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
    Ok((pages, completed, first))
}

/// Initialize new host-page tails; no uninitialized bytes enter canonical snapshots.
fn init_tails(
    stage: &mut QsaPromptStage<'_>,
    prior: &QsaKvSnapshot,
    end: usize,
    completed: &Completed,
    first: usize,
) -> Result<()> {
    for p in prior.0.end.div_ceil(4)..end.div_ceil(4) {
        for i in 0..4 {
            stage.pools.buffers[i]
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .copy_from_range(p * PAGE[i], &completed[p - first][i])?;
        }
    }
    Ok(())
}

/// Reads the device pages the append wrote back into the completed host pages.
fn read_completed(stage: &QsaPromptStage<'_>, completed: &mut Completed, (first, end): (usize, usize)) -> Result<()> {
    for (p, bufs) in (first..end.div_ceil(4)).zip(completed.iter_mut()) {
        for (i, b) in bufs.iter_mut().enumerate() {
            let pool = stage.pools.buffers[i].as_ref().ok_or(Error::ContextPoisoned)?;
            read_range(pool, p * PAGE[i], b)?;
        }
    }
    Ok(())
}

/// Replaces or appends each completed page in the new snapshot's list.
fn install_pages(pages: &mut Vec<Rc<Page>>, completed: Completed, first: usize, end: usize) -> Result<()> {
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
    Ok(())
}

impl<'ctx> QsaPromptKv<'ctx> {
    /// 1..=limit rows, ending within the context's cell count.
    pub(in crate::qsa_prompt_kv) fn check_rows(&self, prior: &QsaKvSnapshot, t: usize, limit: usize) -> Result<()> {
        let cells = self.context.serving_geometry().cells();
        if !(1..=limit).contains(&t) || prior.0.end.checked_add(t).is_none_or(|n| n > cells) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }

    /// Checks the row range, the K and V buffers and every alias; returns their device addresses.
    pub(super) fn check_append(
        &self,
        (workspace, stage): (&NativeBatchWorkspace<'ctx>, &QsaPromptStage<'ctx>),
        prior: &QsaKvSnapshot,
        (keys, values, t): (&DeviceBuffer<'_>, &DeviceBuffer<'_>, usize),
        limit: usize,
    ) -> Result<(u64, u64)> {
        self.check_rows(prior, t, limit)?;
        let k = checked(self.context, keys, t * 512 * 4)?;
        let v = checked(self.context, values, t * 512 * 4)?;
        let (kh, vh) = (keys.handle.ok_or(Error::ContextPoisoned)?, values.handle.ok_or(Error::ContextPoisoned)?);
        if kh.overlaps(keys.bytes, vh, values.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        self.pools_clear_of(stage, [keys, values])?;
        workspace.reject_alias(kh, keys.bytes)?;
        workspace.reject_alias(vh, values.bytes)?;
        Ok((k, v))
    }

    /// No pool nor the stage status buffer may overlap K or V.
    fn pools_clear_of(&self, stage: &QsaPromptStage<'ctx>, bufs: [&DeviceBuffer<'_>; 2]) -> Result<()> {
        for p in self.pools.buffers.iter().chain(stage.pools.buffers.iter()).flatten().chain(stage.status.iter()) {
            for b in bufs {
                if p.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                    p.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }

    /// Reserves, restores and initializes the host pages, runs the guard and append kernels and reads the pages back.
    pub(in crate::qsa_prompt_kv) fn append_pages(
        &mut self,
        (workspace, stage): (&mut NativeBatchWorkspace<'ctx>, &mut QsaPromptStage<'ctx>),
        prior: &QsaKvSnapshot,
        (k, v, t): (u64, u64, usize),
        exact: bool,
    ) -> Result<(Vec<Rc<Page>>, usize)> {
        let end = prior.0.end + t;
        let (mut pages, mut completed, first) = reserve_pages(prior, end, exact)?;
        stage.restore(self, prior)?;
        self.restore(workspace, prior)?;
        init_tails(stage, prior, end, &completed, first)?;
        self.run_append((workspace, stage), prior.0.end, (k, v, t, end))?;
        read_completed(stage, &mut completed, (first, end))?;
        install_pages(&mut pages, completed, first, end)?;
        Ok((pages, end))
    }

    /// The finite guard over K and V, then the append and scale kernels, each followed by a status check.
    fn run_append(
        &mut self,
        (workspace, stage): (&mut NativeBatchWorkspace<'ctx>, &mut QsaPromptStage<'ctx>),
        prior_end: usize,
        (k, v, t, end): (u64, u64, usize, usize),
    ) -> Result<()> {
        let (sa, rp, sp, hp) = self.append_addresses(stage)?;
        let guard = Arguments::new(vec![Arg::U64(k), Arg::U64(v), Arg::I32((t * 512) as i32), Arg::U64(sa)])?;
        stage.run(workspace, 0, LaunchGeometry::new([(t * 512).div_ceil(256) as u32, 1, 1], 256, 0), guard)?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        let args = self.append_arguments((k, v), prior_end, (rp, sp, hp))?;
        self.run_append_kernels((workspace, stage), args, (sp, sa), (prior_end, end, t))
    }

    /// Zeroes the status word; returns its address and the device, stage and host page-pool addresses.
    #[allow(clippy::type_complexity)]
    fn append_addresses(&self, stage: &mut QsaPromptStage<'ctx>) -> Result<(u64, [u64; 4], [u64; 4], [u64; 4])> {
        let status = stage.status.as_mut().ok_or(Error::ContextPoisoned)?;
        status.copy_from(&[0; 4])?;
        let sa = checked(self.context, status, 4)?;
        Ok((sa, self.pools.addresses()?, stage.pools.addresses()?, self.host_addresses()?))
    }

    /// The append kernel and the scale kernel over the freshly written pages; the current snapshots are dropped first.
    fn run_append_kernels(
        &mut self,
        (workspace, stage): (&mut NativeBatchWorkspace<'ctx>, &mut QsaPromptStage<'ctx>),
        args: Arguments,
        (sp, sa): ([u64; 4], u64),
        (prior_end, end, t): (usize, usize, usize),
    ) -> Result<()> {
        let scales = Arguments::new(vec![
            Arg::U64(sp[2]),
            Arg::U64(sp[3]),
            Arg::I32(prior_end as i32),
            Arg::I32(end as i32),
            Arg::U64(sa),
        ])?;
        stage.current = None;
        self.current = None;
        self.mapped_current = None;
        stage.run(workspace, 1, LaunchGeometry::new([t as u32, 2, 8], 64, 0), args)?;
        stage.run(workspace, 2, LaunchGeometry::new([1, 1, 1], 256, 0), scales)?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(())
    }

    fn append_arguments(
        &self,
        (k, v): (u64, u64),
        prior_end: usize,
        (rp, sp, hp): ([u64; 4], [u64; 4], [u64; 4]),
    ) -> Result<Arguments> {
        Arguments::new(vec![
            Arg::U64(k),
            Arg::U64(v),
            Arg::I64(prior_end as i64),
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
        ])
    }

    /// The finished snapshot becomes the current one of the stage, the pools and the mapped journal.
    pub(in crate::qsa_prompt_kv) fn publish_append(
        &mut self,
        stage: &mut QsaPromptStage<'ctx>,
        prior: &QsaKvSnapshot,
        (pages, end): (Vec<Rc<Page>>, usize),
        t: usize,
    ) -> CompletedQsaKvAppend {
        let result = QsaKvSnapshot(Rc::new(Snapshot {
            origin: self.origin.clone(),
            pages: Rc::new(pages.into_boxed_slice()),
            end,
        }));
        stage.current = Some(result.0.clone());
        self.current = Some(result.0.clone());
        self.mapped_current = Some(result.0.clone());
        CompletedQsaKvAppend { final_snapshot: result, first: prior.0.end, rows: t }
    }
}
