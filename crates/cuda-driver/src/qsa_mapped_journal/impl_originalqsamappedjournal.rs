//! Moved out of the parent module by STRA-338: impl OriginalQsaMappedJournal, impl OriginalQsaMappedJournal.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalQsaMappedJournal<'ctx> {
    pub fn append_resident_decode(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        prior: &OriginalQsaMappedPrefix,
        inputs: &crate::qsa_prompt_index::OriginalQsaResidentScalarSelection<'_, '_, '_, 'ctx>,
    ) -> Result<OriginalQsaMappedAppend> {
        let t = 1;
        if inputs.first_position() != prior.next_position() {
            return Err(Error::InvalidQwenShape);
        }
        self.validate_prefix(prior)?;
        stage.validate(self.owner.context)?;
        workspace.validate_context(self.owner.context)?;
        if !(1..=8192).contains(&t)
            || prior.end.checked_add(t).is_none_or(|n| n > crate::serving_context::geometry().cells())
        {
            return Err(Error::InvalidQwenShape);
        }
        let end = prior.end + t;
        let (kh, vh) = inputs.with_completed_kv(|k, v| {
            checked(self.owner.context, k, 2048)?;
            checked(self.owner.context, v, 2048)?;
            Ok((k.handle.ok_or(Error::ContextPoisoned)?, v.handle.ok_or(Error::ContextPoisoned)?))
        })?;
        let (k, v) = (kh.qwen_address(), vh.qwen_address());
        self.owner.reject_original_span(kh, t * 512 * 4)?;
        self.owner.reject_original_span(vh, t * 512 * 4)?;
        stage.reject_span(kh, t * 512 * 4)?;
        stage.reject_span(vh, t * 512 * 4)?;
        workspace.reject_alias(kh, t * 512 * 4)?;
        workspace.reject_alias(vh, t * 512 * 4)?;
        if prior.end != self.end {
            return Err(Error::InvalidQwenShape);
        }
        let table = stage.table()?;
        if self.stage_table.is_some_and(|old| old != table) {
            return Err(Error::InvalidQwenShape);
        }
        // Whole original mapped storage/staging has fixed addresses. Only new
        // cells are written; preceding prefix bytes remain actual owners.
        let status = stage.status()?;
        status.copy_from(&[0; 4])?;
        let sa = checked(self.owner.context, status, 4)?;
        let rp = self.owner.pools.addresses()?;
        let sp = [0u64; 4];
        if !self.resolver_ready {
            self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(workspace, self.owner.pools.table()?)?;
            self.resolver_ready = true;
        }
        let hp = self.owner.host_addresses()?;

        let guard = Arguments::new(vec![Arg::U64(k), Arg::U64(v), Arg::I32((t * 512) as i32), Arg::U64(sa)])?;
        stage.run(workspace, 0, [(t * 512).div_ceil(256) as u32, 1, 1], 256, guard)?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        let args = Arguments::new(vec![
            Arg::U64(k),
            Arg::U64(v),
            Arg::I64(prior.end as i64),
            Arg::U64(self.owner.pools.table()?),
            Arg::I64(4),
            Arg::U64(rp[0]),
            Arg::U64(rp[1]),
            Arg::U64(rp[2]),
            Arg::U64(rp[3]),
            Arg::U64(sp[0]),
            Arg::U64(sp[1]),
            Arg::U64(hp[2]),
            Arg::U64(hp[3]),
            Arg::U64(hp[0]),
            Arg::U64(hp[1]),
            Arg::U64(hp[2]),
            Arg::U64(hp[3]),
        ])?;
        let scales = Arguments::new(vec![
            Arg::U64(hp[2]),
            Arg::U64(hp[3]),
            Arg::I32(prior.end as i32),
            Arg::I32(end as i32),
            Arg::U64(sa),
        ])?;

        self.owner.current = None;
        self.owner.mapped_current = None;
        stage.run(workspace, 1, [t as u32, 2, 8], 64, args)?;
        stage.run(workspace, 2, [1, 1, 1], 256, scales)?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        self.end = end;
        self.coverage.end.set(end);
        self.stage_table = Some(table);
        self.stage_addresses = None;
        Ok(OriginalQsaMappedAppend { first: prior.end, rows: t, final_prefix: self.prefix() })
    }
}

/// Prefix-cache transfer of the host K/V image (`docs/prefix-cache.md`). The host image is the authority for every
/// reachable cell (every writer writes it), so a prefix parked in host RAM is a byte copy of whole 4-cell pages
/// and putting it back is a byte copy plus one invalidation of the VRAM resident window.
///
/// A span of `n` pages is stored run-major, exactly like the image itself: `[K codes n*2048 | V codes n*2048 |
/// K scales n*64 | V scales n*64]` = `n * HOST_PAGE_BYTES` bytes.
impl<'ctx> OriginalQsaMappedJournal<'ctx> {
    /// Bytes of one 4-cell page of the host image (1056 B per cell).
    pub const HOST_PAGE_BYTES: usize = QSA_PROMPT_HOST_PAGE_BYTES;
    /// Copy the pages `first_page..first_page + pages` of the reachable prefix out of the host image.
    pub fn export_pages(&self, first_page: usize, pages: usize, out: &mut Vec<u8>) -> Result<()> {
        self.validate_context(self.owner.context)?;
        // whole pages up to the one holding the last reachable cell (a request-end checkpoint ends inside a page)
        if pages == 0 || first_page.checked_add(pages).is_none_or(|e| e > self.end.div_ceil(4)) {
            return Err(Error::InvalidQwenShape);
        }
        // the GPU wrote these cells through the mapped alias; every public writer drains, this keeps the read ordered after it
        self.owner.context.synchronize()?;
        out.clear();
        out.try_reserve_exact(pages * Self::HOST_PAGE_BYTES).map_err(|_| Error::HostAllocation)?;
        out.resize(pages * Self::HOST_PAGE_BYTES, 0);
        let m = self.owner.mapped.as_ref().ok_or(Error::ContextPoisoned)?;
        let offsets = super::super::offsets()?;
        let mut at = 0;
        for (i, &page) in super::super::PAGE.iter().enumerate() {
            let n = pages * page;
            m.read(offsets[i] + first_page * page, &mut out[at..at + n])?;
            at += n;
        }
        Ok(())
    }
    /// Put parked spans `(first_page, bytes)` back into the host image and make the journal's reachable prefix end at
    /// `end` cells: the cells below `end` that no span names must already hold the prefix (the caller's live-prefix
    /// bookkeeping). Any written cell may have a stale copy in the VRAM resident window, so the resolver is reset
    /// (as `QsaPromptKv::restore` does); with no span nothing is written and nothing is reset. The epoch does not
    /// change: prefixes minted before are fenced by the new coverage, exactly as after `rollback`.
    pub fn import_pages(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        spans: &[(usize, &[u8])],
        end: usize,
    ) -> Result<OriginalQsaMappedPrefix> {
        self.validate_context(self.owner.context)?;
        w.validate_context(self.owner.context)?;
        if end > crate::serving_context::geometry().cells() {
            return Err(Error::InvalidQwenShape);
        }
        let page_limit = crate::serving_context::geometry().pages();
        for (first, bytes) in spans {
            if bytes.is_empty()
                || bytes.len() % Self::HOST_PAGE_BYTES != 0
                || first.checked_add(bytes.len() / Self::HOST_PAGE_BYTES).is_none_or(|e| e > page_limit)
                || (first + bytes.len() / Self::HOST_PAGE_BYTES) * 4 > end.div_ceil(4) * 4
            {
                return Err(Error::InvalidQwenShape);
            }
        }
        // no CPU host write may race a stream use of the old cells
        self.owner.context.synchronize().map_err(|e| {
            self.failed = true;
            e
        })?;
        if !spans.is_empty() {
            let offsets = super::super::offsets()?;
            let m = self.owner.mapped.as_mut().ok_or(Error::ContextPoisoned)?;
            for (first, bytes) in spans {
                let pages = bytes.len() / Self::HOST_PAGE_BYTES;
                let mut at = 0;
                for (i, &page) in super::super::PAGE.iter().enumerate() {
                    let n = pages * page;
                    m.write(offsets[i] + first * page, &bytes[at..at + n]).map_err(|e| {
                        self.failed = true;
                        e
                    })?;
                    at += n;
                }
            }
            let table = self.owner.pools.table()?;
            self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(w, table).map_err(|e| {
                self.failed = true;
                e
            })?;
            self.resolver_ready = true;
        }
        self.owner.current = None;
        self.owner.mapped_current = None;
        self.coverage.end.set(self.coverage.end.get().min(end));
        self.coverage = Rc::new(Coverage { end: Cell::new(end) });
        self.end = end;
        Ok(self.prefix())
    }
}
