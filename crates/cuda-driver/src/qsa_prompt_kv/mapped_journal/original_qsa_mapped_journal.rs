//! Resident append of the Original QSA mapped K/V journal for decode: admits new cells, guards, quantizes and writes
//! them to the resident pools and host copy; also the prefix-cache export/import of whole host pages.

use super::{
    Arg, Arguments, Cell, Context, Coverage, Error, LaunchGeometry, NativeBatchWorkspace, OriginalQsaMappedAppend,
    OriginalQsaMappedJournal, OriginalQsaMappedPrefix, OriginalQsaResidentTransport, QSA_PROMPT_HOST_PAGE_BYTES, Rc,
    Result, checked,
};
use leleka_context::geometry::QsaGeometry;

impl<'ctx> OriginalQsaMappedJournal<'ctx> {
    pub fn append_resident_decode(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        prior: &OriginalQsaMappedPrefix,
        inputs: &crate::qsa_prompt_index::OriginalQsaResidentScalarSelection<'_, '_, '_, 'ctx>,
    ) -> Result<OriginalQsaMappedAppend> {
        let t = 1;
        let end = self.admit_append(workspace, stage, prior, (inputs.first_position(), t))?;
        let (kh, vh) = self.completed_kv_handles(inputs)?;
        self.reject_kv_spans(workspace, stage, (kh, vh), t)?;
        let table = self.check_prior_and_table(stage, prior)?;
        // Whole original mapped storage/staging has fixed addresses. Only new
        // cells are written; preceding prefix bytes remain actual owners.
        let sa = Self::zero_stage_status(stage, self.owner.context)?;
        let rp = self.owner.pools.addresses()?;
        self.reset_resolver_once(workspace)?;
        let hp = self.owner.host_addresses()?;
        let kv = [kh.qwen_address(), vh.qwen_address()];
        let plan = AppendPlan { kv, sa, rp, sp: [0, 0, hp[2], hp[3]], hp, prior_end: prior.end, end, t };
        self.run_append(workspace, stage, &plan)?;
        Ok(self.finish_append(&plan, table, None))
    }
    /// The completed K and V buffers, each checked for 2048 bytes, as their raw handles.
    fn completed_kv_handles(
        &self,
        inputs: &crate::qsa_prompt_index::OriginalQsaResidentScalarSelection<'_, '_, '_, 'ctx>,
    ) -> Result<(crate::ffi::BufferHandle, crate::ffi::BufferHandle)> {
        inputs.with_completed_kv(|k, v| {
            checked(self.owner.context, k, 2048)?;
            checked(self.owner.context, v, 2048)?;
            Ok((k.handle.ok_or(Error::ContextPoisoned)?, v.handle.ok_or(Error::ContextPoisoned)?))
        })
    }
    /// The prior prefix is the one the new cells extend, and `t` more cells fit the serving context. Returns the new
    /// end.
    pub(super) fn admit_append(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        prior: &OriginalQsaMappedPrefix,
        (first_position, t): (usize, usize),
    ) -> Result<usize> {
        if first_position != prior.next_position() {
            return Err(Error::InvalidQwenShape);
        }
        self.validate_prefix(prior)?;
        stage.validate(self.owner.context)?;
        workspace.validate_context(self.owner.context)?;
        if !(1..=8192).contains(&t)
            || prior.end.checked_add(t).is_none_or(|n| n > self.owner.context.serving_geometry().cells())
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(prior.end + t)
    }
    /// The new K and V cells overlap neither the journal, the stage nor the workspace.
    pub(super) fn reject_kv_spans(
        &self,
        workspace: &NativeBatchWorkspace<'ctx>,
        stage: &OriginalQsaResidentTransport<'ctx>,
        (kh, vh): (crate::ffi::BufferHandle, crate::ffi::BufferHandle),
        t: usize,
    ) -> Result<()> {
        self.owner.reject_original_span(kh, t * 512 * 4)?;
        self.owner.reject_original_span(vh, t * 512 * 4)?;
        stage.reject_span(kh, t * 512 * 4)?;
        stage.reject_span(vh, t * 512 * 4)?;
        workspace.reject_alias(kh, t * 512 * 4)?;
        workspace.reject_alias(vh, t * 512 * 4)
    }
    /// The prior prefix ends where the journal does, and the stage table is the one the journal already used.
    pub(super) fn check_prior_and_table(
        &self,
        stage: &OriginalQsaResidentTransport<'ctx>,
        prior: &OriginalQsaMappedPrefix,
    ) -> Result<u64> {
        if prior.end != self.end {
            return Err(Error::InvalidQwenShape);
        }
        let table = stage.table()?;
        if self.stage_table.is_some_and(|old| old != table) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(table)
    }
    /// Zeroes the stage's status word and returns its address.
    pub(super) fn zero_stage_status(
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        context: &Context<'_>,
    ) -> Result<u64> {
        let status = stage.status()?;
        status.copy_from(&[0; 4])?;
        checked(context, status, 4)
    }
    /// Resets the streamed-KV resolver the first time only.
    pub(super) fn reset_resolver_once(&mut self, workspace: &mut NativeBatchWorkspace<'ctx>) -> Result<()> {
        if !self.resolver_ready {
            self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(workspace, self.owner.pools.table()?)?;
            self.resolver_ready = true;
        }
        Ok(())
    }
    /// The guard scan and fence: the new K and V cells must be finite and in range before they are written.
    fn guard_append(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        p: &AppendPlan,
    ) -> Result<()> {
        let [k, v] = p.kv;
        let guard = Arguments::new(vec![Arg::U64(k), Arg::U64(v), Arg::I32((p.t * 512) as i32), Arg::U64(p.sa)])?;
        stage.run(workspace, 0, LaunchGeometry::new([(p.t * 512).div_ceil(256) as u32, 1, 1], 256, 0), guard)?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(())
    }
    /// The guard scan, the quantize/append kernel and the scale kernel, each followed by its status check.
    pub(super) fn run_append(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        p: &AppendPlan,
    ) -> Result<()> {
        self.guard_append(workspace, stage, p)?;
        let [k, v] = p.kv;
        let mut args = vec![Arg::U64(k), Arg::U64(v), Arg::I64(p.prior_end as i64)];
        args.extend([Arg::U64(self.owner.pools.table()?), Arg::I64(4)]);
        args.extend(p.rp.map(Arg::U64));
        args.extend(p.sp.map(Arg::U64));
        args.extend(p.hp.map(Arg::U64));
        let args = Arguments::new(args)?;
        let mut scales = vec![Arg::U64(p.sp[2]), Arg::U64(p.sp[3])];
        scales.extend([Arg::I32(p.prior_end as i32), Arg::I32(p.end as i32), Arg::U64(p.sa)]);
        let scales = Arguments::new(scales)?;

        self.owner.current = None;
        self.owner.mapped_current = None;
        stage.run(workspace, 1, LaunchGeometry::new([p.t as u32, 2, 8], 64, 0), args)?;
        stage.run(workspace, 2, LaunchGeometry::new([1, 1, 1], 256, 0), scales)?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(())
    }
    /// The journal now ends at the appended cells; `stage_addresses` are the stage spans the append used, if any.
    pub(super) fn finish_append(
        &mut self,
        p: &AppendPlan,
        table: u64,
        stage_addresses: Option<[u64; 4]>,
    ) -> OriginalQsaMappedAppend {
        self.end = p.end;
        self.coverage.end.set(p.end);
        self.stage_table = Some(table);
        self.stage_addresses = stage_addresses;
        OriginalQsaMappedAppend { first: p.prior_end, rows: p.t, final_prefix: self.prefix() }
    }
}

/// What one append reads and writes: the K and V cells, the status word, the resident, stage (kernel slots 9..13) and
/// host pool addresses, and the cell range `prior_end..end` of `t` new cells.
pub(super) struct AppendPlan {
    pub(super) kv: [u64; 2],
    pub(super) sa: u64,
    pub(super) rp: [u64; 4],
    pub(super) sp: [u64; 4],
    pub(super) hp: [u64; 4],
    pub(super) prior_end: usize,
    pub(super) end: usize,
    pub(super) t: usize,
}

/// Prefix-cache transfer of the host K/V image. The host image is the authority for every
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
        self.check_export(first_page, pages)?;
        // the GPU wrote these cells through the mapped alias; every public writer drains, this keeps the read ordered
        // after it
        {
            let _p = crate::host_profile::span("export.sync");
            self.owner.context.synchronize()?;
        }
        out.clear();
        {
            let _p = crate::host_profile::span("export.alloc");
            out.try_reserve_exact(pages * Self::HOST_PAGE_BYTES).map_err(|_| Error::HostAllocation)?;
            out.resize(pages * Self::HOST_PAGE_BYTES, 0);
        }
        let _p = crate::host_profile::span("export.copy");
        let m = self.owner.mapped.as_ref().ok_or(Error::ContextPoisoned)?;
        let offsets = super::super::offsets(self.owner.context.serving_geometry())?;
        let mut at = 0;
        for (i, &page) in super::super::PAGE.iter().enumerate() {
            let n = pages * page;
            m.read(offsets[i] + first_page * page, &mut out[at..at + n])?;
            at += n;
        }
        Ok(())
    }
    /// The journal is this context's and the pages lie in the reachable prefix: whole pages up to the one holding the
    /// last reachable cell (a request-end checkpoint ends inside a page).
    fn check_export(&self, first_page: usize, pages: usize) -> Result<()> {
        self.validate_context(self.owner.context)?;
        if pages == 0 || first_page.checked_add(pages).is_none_or(|e| e > self.end.div_ceil(4)) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// `export_pages` for a caller that has drained the context since the last enqueue (one
    /// `Context::synchronize` for all the layers of a park, not one per layer) and for a buffer that is only ever
    /// written by the copy: the bytes are the same as `export_pages`, with no synchronize and no zero fill first.
    /// With an undrained context the cells the GPU wrote last may not have landed: the caller owns that ordering.
    pub fn export_pages_fast(&self, first_page: usize, pages: usize, out: &mut Vec<u8>) -> Result<()> {
        self.check_export(first_page, pages)?;
        let m = self.owner.mapped.as_ref().ok_or(Error::ContextPoisoned)?;
        let offsets = super::super::offsets(self.owner.context.serving_geometry())?;
        let _p = crate::host_profile::span("export.copy_fast");
        crate::exact_fill::fill_exact(out, pages * Self::HOST_PAGE_BYTES, |dst| {
            let mut rest = dst;
            let mut written = 0;
            for (i, &page) in super::super::PAGE.iter().enumerate() {
                let (run, tail) = rest.split_at_mut(pages * page);
                m.read_uninit(offsets[i] + first_page * page, run)?;
                (written, rest) = (written + run.len(), tail);
            }
            Ok(written)
        })
    }
    /// Put parked spans `(first_page, bytes)` back into the host image and make the journal's reachable prefix end at
    /// `end` cells: the cells below `end` that no span names must already hold the prefix (the caller's live-prefix
    /// bookkeeping). Any written cell may have a stale copy in the VRAM resident window, so the resolver is reset
    /// (as `QsaPromptKv::restore` does); with no span nothing is written and nothing is reset. The epoch does not
    /// change: prefixes minted before are fenced by the new coverage, exactly as after `rollback`.
    /// Every span is whole pages inside the serving context and below the new end.
    fn check_import_spans(geometry: QsaGeometry, spans: &[(usize, &[u8])], end: usize) -> Result<()> {
        let page_limit = geometry.pages();
        for (first, bytes) in spans {
            if bytes.is_empty()
                || bytes.len() % Self::HOST_PAGE_BYTES != 0
                || first.checked_add(bytes.len() / Self::HOST_PAGE_BYTES).is_none_or(|e| e > page_limit)
                || (first + bytes.len() / Self::HOST_PAGE_BYTES) * 4 > end.div_ceil(4) * 4
            {
                return Err(Error::InvalidQwenShape);
            }
        }
        Ok(())
    }
    /// Writes the spans into the host image and resets the resolver; any failure marks the journal failed.
    fn write_import_spans(&mut self, w: &mut NativeBatchWorkspace<'ctx>, spans: &[(usize, &[u8])]) -> Result<()> {
        let offsets = super::super::offsets(self.owner.context.serving_geometry())?;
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
        Ok(())
    }
    pub fn import_pages(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        spans: &[(usize, &[u8])],
        end: usize,
    ) -> Result<OriginalQsaMappedPrefix> {
        self.validate_context(self.owner.context)?;
        w.validate_context(self.owner.context)?;
        let geometry = self.owner.context.serving_geometry();
        if end > geometry.cells() {
            return Err(Error::InvalidQwenShape);
        }
        Self::check_import_spans(geometry, spans, end)?;
        // no CPU host write may race a stream use of the old cells
        self.owner.context.synchronize().map_err(|e| {
            self.failed = true;
            e
        })?;
        if !spans.is_empty() {
            self.write_import_spans(w, spans)?;
        }
        self.owner.current = None;
        self.owner.mapped_current = None;
        self.coverage.end.set(self.coverage.end.get().min(end));
        self.coverage = Rc::new(Coverage { end: Cell::new(end) });
        self.end = end;
        Ok(self.prefix())
    }
}
