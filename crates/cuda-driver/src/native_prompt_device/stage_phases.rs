//! STRA-338 size: the phases of `OriginalPromptDevice::initialize_staged`, extracted in call order.
use super::{
    A, BufferHandle, C, Error, LaunchGeometry, NativeBatchWorkspace, OriginalPromptDevice, OriginalPromptRows,
    PhaseGuards, PromptInputStage, Result, S, ScanExtent, bytes, combine, kernel, scan_gr,
};

const STAGE_ORDER: [usize; 3] = [5, 6, 7];
const STAGE_NAMES: [&str; 8] = [
    "unused",
    "unused",
    "unused",
    "unused",
    "unused",
    "Original prompt embedding",
    "Original prompt PLE",
    "Original prompt input",
];

/// Device spans of one staged initialization.
pub(super) struct StageSpans {
    t: usize,
    unique: usize,
    misses: usize,
    parts: usize,
    rh: BufferHandle,
    eh: BufferHandle,
    bh: BufferHandle,
    cache_h: BufferHandle,
    books_h: BufferHandle,
    slots_h: BufferHandle,
    index_h: BufferHandle,
    updates_h: Option<BufferHandle>,
    flags: BufferHandle,
}

/// The PLE cache and books handles, validated and rejected against the workspace.
fn ple_handles(
    input: &PromptInputStage<'_, '_>,
    workspace: &NativeBatchWorkspace<'_>,
) -> Result<(BufferHandle, BufferHandle)> {
    let cache_h = input.ple_cache.handle.ok_or(Error::ContextPoisoned)?;
    let books_h = input.ple_books.handle.ok_or(Error::ContextPoisoned)?;
    cache_h.validate_projection_extent(64 << 20, 1)?;
    books_h.validate_projection_extent(input.ple_books.bytes, 2)?;
    workspace.reject_alias(cache_h, 64 << 20)?;
    workspace.reject_alias(books_h, input.ple_books.bytes)?;
    Ok((cache_h, books_h))
}

/// Row and embedding counts of the chunk agree.
fn rows_well_formed(t: usize, input: &PromptInputStage<'_, '_>, unique: usize) -> bool {
    t != 0
        && input.embedding_index.len() == t
        && input.ple_slots.len() == t * 16
        && !input.embedding_rows.is_empty()
        && input.embedding_rows.len().is_multiple_of(10240)
        && unique <= t
}

/// The cache update records, cache buffer and books are of the expected sizes.
fn cache_well_formed(t: usize, input: &PromptInputStage<'_, '_>, (misses, parts): (usize, usize)) -> bool {
    input.ple_updates.len().is_multiple_of(56)
        && misses <= t * 16
        && input.ple_cache.bytes == 64 << 20
        && input.ple_books.bytes != 0
        && input.ple_books.bytes.is_multiple_of(8)
        && parts <= 65535
}

impl<'ctx> OriginalPromptDevice<'ctx> {
    /// The row counts (distinct embeddings, cache misses, PLE partitions) of a well-formed staged chunk.
    pub(super) fn check_stage_input(
        &self,
        t: usize,
        input: &PromptInputStage<'_, 'ctx>,
    ) -> Result<(usize, usize, usize)> {
        let unique = input.embedding_rows.len() / 10240;
        let misses = input.ple_updates.len() / 56;
        let parts = input.ple_books.bytes / 8;
        if !rows_well_formed(t, input, unique) || !cache_well_formed(t, input, (misses, parts)) {
            return Err(Error::InvalidQwenShape);
        }
        if !std::ptr::eq(input.ple_cache.context, self.context) || !std::ptr::eq(input.ple_books.context, self.context)
        {
            return Err(Error::ContextMismatch);
        }
        Ok((unique, misses, parts))
    }

    /// Resolves and admits every span of the chunk; allocates the landing scratch on first use.
    pub(super) fn stage_spans(
        &mut self,
        lease: &OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        input: &PromptInputStage<'_, 'ctx>,
        (t, unique, misses, parts): (usize, usize, usize, usize),
    ) -> Result<StageSpans> {
        let rh = Self::span(lease, S::R, 40960)?;
        let eh = Self::span(lease, S::PleEmbedding, 10240)?;
        let bh = Self::span(lease, S::Block, 10240)?.checked_subspan(t * 10240, 0, unique * 10240)?;
        let (cache_h, books_h) = ple_handles(input, workspace)?;
        let (slots_h, index_h, updates_h) = self.landing_spans(workspace, t, misses)?;
        let flags = self.status()?;
        Ok(StageSpans { t, unique, misses, parts, rh, eh, bh, cache_h, books_h, slots_h, index_h, updates_h, flags })
    }

    /// The landing scratch of exactly `total` bytes, allocated on first use.
    fn scratch_handle(&mut self, workspace: &NativeBatchWorkspace<'ctx>, total: usize) -> Result<BufferHandle> {
        if self.stage_scratch.is_none() {
            self.stage_scratch = Some(self.context.allocate(total)?);
        }
        let scratch = self.stage_scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        if scratch.bytes != total {
            return Err(Error::InvalidQwenShape);
        }
        let sh = scratch.handle.ok_or(Error::ContextPoisoned)?;
        sh.validate_projection_extent(total, 4)?;
        workspace.reject_alias(sh, total)?;
        Ok(sh)
    }

    /// Landing area: slot indices | embedding row indices | cache update records.
    fn landing_spans(
        &mut self,
        workspace: &NativeBatchWorkspace<'ctx>,
        t: usize,
        misses: usize,
    ) -> Result<(BufferHandle, BufferHandle, Option<BufferHandle>)> {
        let cap = self.capacity;
        let slot_bytes = cap * 64;
        let index_bytes = (cap * 4).next_multiple_of(16);
        let total = slot_bytes + index_bytes + cap * 16 * 56;
        let sh = self.scratch_handle(workspace, total)?;
        let slots_h = sh.checked_subspan(total, 0, t * 64)?;
        let index_h = sh.checked_subspan(total, slot_bytes, t * 4)?;
        let updates_h =
            if misses > 0 { Some(sh.checked_subspan(total, slot_bytes + index_bytes, misses * 56)?) } else { None };
        Ok((slots_h, index_h, updates_h))
    }

    /// Uploads the embedding rows, slot and index words and cache updates under the context guard.
    pub(super) fn upload_stage(
        &mut self,
        lease: &mut OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        input: &PromptInputStage<'_, 'ctx>,
        sp: &StageSpans,
    ) -> Result<()> {
        let (slot_raw, index_raw) = word_bytes(input, sp.t)?;
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(err) => {
                lease.mark_failed();
                workspace.mark_failed();
                self.context.retain_driver();
                return Err(err);
            }
        };
        let op = self.upload_words(input, sp, (&slot_raw, &index_raw));
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        self.settle_stage_upload((lease, workspace), [op, sync, pop], (slot_raw, index_raw))
    }

    fn settle_stage_upload(
        &mut self,
        (lease, workspace): (&mut OriginalPromptRows<'_, '_, 'ctx>, &mut NativeBatchWorkspace<'ctx>),
        [op, sync, pop]: [Result<()>; 3],
        raw: (Vec<u8>, Vec<u8>),
    ) -> Result<()> {
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            lease.mark_failed();
            workspace.mark_failed()
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget(raw);
            self.context.retain_driver()
        }
        combine(combine(op, sync), pop)
    }

    fn upload_words(
        &self,
        input: &PromptInputStage<'_, 'ctx>,
        sp: &StageSpans,
        (slot_raw, index_raw): (&[u8], &[u8]),
    ) -> Result<()> {
        let api = &self.context.driver.api;
        api.copy_from(sp.bh, input.embedding_rows)?;
        api.copy_from(sp.slots_h, &slot_raw[..sp.t * 64])?;
        api.copy_from(sp.index_h, index_raw)?;
        match sp.updates_h {
            Some(h) => api.copy_from(h, input.ple_updates),
            None => Ok(()),
        }
    }
}

/// The slot and embedding-index words of the chunk as little-endian bytes.
fn word_bytes(input: &PromptInputStage<'_, '_>, t: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut slot_raw = bytes(t * 64)?;
    for (x, b) in input.ple_slots.iter().zip(slot_raw.as_chunks_mut::<4>().0) {
        b.copy_from_slice(&x.to_le_bytes())
    }
    let mut index_raw = bytes(t * 4)?;
    for (x, b) in input.embedding_index.iter().zip(index_raw.as_chunks_mut::<4>().0) {
        b.copy_from_slice(&x.to_le_bytes())
    }
    Ok((slot_raw, index_raw))
}

/// The launches of one staged initialization: cache update, PLE decode, embedding broadcast, finite scan.
pub(super) fn stage_commands(sp: &StageSpans) -> Result<Vec<C>> {
    let (t, flags) = (sp.t, sp.flags);
    let mut v = Vec::new();
    v.try_reserve_exact(4).map_err(|_| Error::HostAllocation)?;
    if let Some(h) = sp.updates_h {
        let update = vec![A::Address(sp.cache_h), A::Address(h), A::U32(sp.misses as u32)];
        kernel(&mut v, 3, 0, LaunchGeometry::new((sp.misses * 64).div_ceil(256), 256), update);
    }
    kernel(&mut v, 3, 1, LaunchGeometry::new((t * 16 * 160).div_ceil(256), 256), decode_arguments(sp));
    kernel(&mut v, 3, 2, LaunchGeometry::new((t * 2560).div_ceil(256), 256), broadcast_arguments(sp));
    scan_gr(&mut v, sp.rh, flags, ScanExtent::new(10240, t), 7);
    Ok(v)
}

fn decode_arguments(sp: &StageSpans) -> Vec<A> {
    vec![
        A::Address(sp.cache_h),
        A::Address(sp.slots_h),
        A::Address(sp.books_h),
        A::Address(sp.eh),
        A::U32(sp.parts as u32),
        A::I64((sp.t * 16) as i64),
        A::Address(sp.flags),
        A::U32(8),
        A::U32(6),
    ]
}

fn broadcast_arguments(sp: &StageSpans) -> Vec<A> {
    vec![
        A::Address(sp.bh),
        A::Address(sp.index_h),
        A::Address(sp.rh),
        A::I64(sp.t as i64),
        A::U32(sp.unique as u32),
        A::Address(sp.flags),
        A::U32(8),
        A::U32(5),
    ]
}

impl<'ctx> OriginalPromptDevice<'ctx> {
    pub(super) fn run_stage(
        &mut self,
        lease: &mut OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        v: Vec<C>,
        t: usize,
    ) -> Result<()> {
        self.run(lease, workspace, v, PhaseGuards { rows: t, stride: 8, order: &STAGE_ORDER, labels: &STAGE_NAMES })
    }
}
