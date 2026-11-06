//! STRA-338 size: the phases of `OriginalFileExpertSource::build_cache_complement`, extracted in call order.

#[allow(unused_imports)]
use super::*;
use crate::CurrentGuard;

type Primary = Vec<(i32, i32, usize)>;

/// Where every expert of the complement lands in the arena, and the limits it was planned against.
pub(super) struct Layout {
    pub(super) offsets: Vec<usize>,
    pub(super) bytes: usize,
    pub(super) lend: Option<usize>,
    pub(super) budget: u64,
    pub(super) keep_from: usize,
    pub(super) physical: usize,
}

/// Marks the source failed and poisons the context (disjoint fields, so a live `api` borrow stays valid).
pub(super) fn poison_parts(failed: &mut bool, context: &Context<'_>) {
    *failed = true;
    context.poison();
    context.retain_driver();
}

/// The arena allocation failed: leave the context, and poison it on a driver error or a failed pop.
pub(super) fn alloc_failed(
    failed: &mut bool,
    context: &Context<'_>,
    guard: CurrentGuard<'_, '_>,
    primary: Error,
) -> Result<()> {
    let pop = guard.finish();
    if matches!(primary, Error::Driver { .. }) || pop.is_err() {
        poison_parts(failed, context);
    }
    combine(Err(primary), pop)
}

/// The context pop failed, so the arena may still be in use by the device: poison and leak it.
pub(super) fn leak_arena(
    failed: &mut bool,
    context: &Context<'_>,
    arena: abi::Arena,
    result: Result<()>,
) -> Result<()> {
    poison_parts(failed, context);
    std::mem::forget(arena);
    result
}

/// Closes a half-built arena after its fill failed, returning the fill error combined with the cleanup result.
pub(super) fn discard_arena(
    failed: &mut bool,
    context: &Context<'_>,
    api: &abi::Api,
    mut arena: abi::Arena,
    primary: Error,
) -> Result<()> {
    let g = match context.enter() {
        Ok(g) => g,
        Err(e) => {
            poison_parts(failed, context);
            std::mem::forget(arena);
            return combine::<()>(Err(primary), Err(e));
        }
    };
    let cleanup = combine(api.close(&mut arena), g.finish());
    if cleanup.is_err() {
        poison_parts(failed, context);
        std::mem::forget(arena);
    }
    combine(Err(primary), cleanup)
}

/// The first offset at or below `want` whose expert straddles `want`, else `want`.
fn straddling_cut(layer_bytes: &[usize; LAYERS], offsets: &[usize], want: usize) -> usize {
    for (i, &off) in offsets.iter().enumerate() {
        if off != NONE && off < want && off.checked_add(layer_bytes[i / EXPERTS]).is_some_and(|end| end > want) {
            return off;
        }
    }
    want
}

/// One worker: claims layers until none are left or an earlier error was recorded.
fn fill_worker(per_layer: &[Vec<abi::Copy>], next: &AtomicUsize, first: &Mutex<Option<Error>>) {
    loop {
        let l = next.fetch_add(1, Ordering::Relaxed);
        if l >= LAYERS {
            break;
        }
        if first.lock().is_ok_and(|e| e.is_some()) {
            break;
        }
        for j in &per_layer[l] {
            if let Err(e) = j.run() {
                if let Ok(mut f) = first.lock() {
                    if f.is_none() {
                        *f = Some(e);
                    }
                }
                break;
            }
        }
    }
}

/// Six Original layer workers; one actor participates. No Context/Rc is sent.
fn run_fill_workers(per_layer: &[Vec<abi::Copy>], stack: usize) -> Result<()> {
    let next = AtomicUsize::new(0);
    let first = Mutex::new(None);
    let work = || fill_worker(per_layer, &next, &first);
    thread::scope(|s| {
        let mut workers = Vec::new();
        workers.try_reserve_exact(5).map_err(|_| Error::HostAllocation)?;
        for _ in 0..5 {
            workers.push(
                thread::Builder::new().stack_size(stack).spawn_scoped(s, work).map_err(|_| Error::HostAllocation)?,
            );
        }
        work();
        for w in workers {
            if w.join().is_err() {
                return Err(Error::HostAllocation);
            }
        }
        Ok(())
    })?;
    if let Some(e) = first.into_inner().map_err(|_| Error::HostAllocation)? {
        return Err(e);
    }
    Ok(())
}

impl<'ctx> OriginalFileExpertSource<'ctx> {
    pub(super) fn build_preflight(&mut self, cache: &OriginalExpertCache<'ctx>) -> Result<()> {
        self.live()?;
        if self.ready {
            return Err(Error::InvalidSize);
        }
        cache.validate_file_source_context(self.context)?;
        if cache.fills() != cache.resident() as u64 {
            return Err(Error::InvalidSize);
        }
        self.context.synchronize().inspect_err(|_| {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        })
    }

    /// The (layer, expert, slot) triples resident in the cache and the byte size of every slot.
    pub(super) fn collect_primary(&self, cache: &OriginalExpertCache<'ctx>) -> Result<(Primary, Vec<usize>)> {
        let mut primary = Vec::new();
        let mut slot_bytes = vec_filled(cache.slots(), 0usize)?;
        for l in 0..LAYERS {
            for e in 0..EXPERTS {
                self.note_slot(cache, (l, e), &mut primary, &mut slot_bytes)?;
            }
        }
        Ok((primary, slot_bytes))
    }

    fn note_slot(
        &self,
        cache: &OriginalExpertCache<'ctx>,
        (l, e): (usize, usize),
        primary: &mut Primary,
        slot_bytes: &mut [usize],
    ) -> Result<()> {
        let s = cache.slot_of(l, e);
        if s < 0 {
            return Ok(());
        }
        let s = s as usize;
        if s >= cache.slots() {
            return Err(Error::InvalidSize);
        }
        primary.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        primary.push((l as i32, e as i32, s));
        slot_bytes[s] = self.layer_bytes[l];
        Ok(())
    }

    pub(super) fn plan_layout(
        &self,
        cache: &OriginalExpertCache<'ctx>,
        (primary, slot_bytes): (&Primary, &[usize]),
        (additional, rank): (&[(i32, i32)], Option<&[(i32, i32)]>),
        options: OriginalResidentOptions,
    ) -> Result<Layout> {
        let (offsets, bytes) = self.plan(primary, additional)?;
        let lend = options.lend_from_slot.filter(|s| *s < cache.slots() && additional.is_empty());
        let physical = available_memory()?;
        let room = physical.saturating_sub(options.headroom_bytes);
        let mut layout =
            Layout { offsets, bytes, lend, budget: options.budget_bytes, keep_from: cache.slots(), physical };
        if layout.budget > 0 {
            self.apply_budget(&mut layout, rank, options, room)?;
        }
        if layout.bytes > room {
            return Err(Error::BudgetExceeded);
        }
        if let Some(first) = layout.lend {
            self.lend_slots(&mut layout, (primary, slot_bytes), additional, (first, room, cache.slots()))?;
        }
        Ok(layout)
    }

    /// Replaces the planned layout by the ranked subset that fits the byte budget.
    fn apply_budget(
        &self,
        layout: &mut Layout,
        rank: Option<&[(i32, i32)]>,
        options: OriginalResidentOptions,
        room: usize,
    ) -> Result<()> {
        if layout.budget > (room as u64) {
            layout.budget = room.saturating_sub(256 << 20) as u64;
        }
        let mut ranked = vec_filled(N, NONE)?;
        let mut at = 0usize;
        let mut held = 0;
        for &entry in rank.unwrap_or_default() {
            if self.rank_one(entry, &layout.offsets, &mut ranked, &mut at, layout.budget)? {
                held += 1;
            }
        }
        if options.budget_bytes == u64::MAX && held == 0 {
            return Err(Error::BudgetExceeded);
        }
        layout.offsets = ranked;
        layout.bytes = at;
        layout.lend = None;
        Ok(())
    }

    /// Places one ranked expert at the next offset when it is planned, new and fits; reports whether it was kept.
    fn rank_one(
        &self,
        (l, e): (i32, i32),
        offsets: &[usize],
        ranked: &mut [usize],
        at: &mut usize,
        budget: u64,
    ) -> Result<bool> {
        if l < 0 || e < 0 {
            return Ok(false);
        }
        let Ok(i) = key(l as usize, e as usize) else {
            return Ok(false);
        };
        if offsets[i] == NONE || ranked[i] != NONE {
            return Ok(false);
        }
        let b = self.layer_bytes[l as usize];
        if (b as u64) > budget.saturating_sub(*at as u64) {
            return Ok(false);
        }
        ranked[i] = *at;
        *at = at.checked_add(b).ok_or(Error::InvalidSize)?;
        Ok(true)
    }

    /// Lends the highest cache slots that still fit in `room`, re-planning without the lent slots' experts.
    fn lend_slots(
        &self,
        layout: &mut Layout,
        (primary, slot_bytes): (&Primary, &[usize]),
        additional: &[(i32, i32)],
        (first, room, slots): (usize, usize, usize),
    ) -> Result<()> {
        let mut b = layout.bytes;
        let mut keep_from = slots;
        while keep_from > first {
            let n = slot_bytes[keep_from - 1];
            if n > room - b {
                break;
            }
            b += n;
            keep_from -= 1;
        }
        layout.keep_from = keep_from;
        if keep_from < slots {
            let mut core = Vec::new();
            core.try_reserve_exact(primary.len()).map_err(|_| Error::HostAllocation)?;
            core.extend(primary.iter().copied().filter(|p| p.2 < keep_from));
            (layout.offsets, layout.bytes) = self.plan(&core, additional)?;
        }
        Ok(())
    }

    #[allow(clippy::ptr_arg)]
    /// Checks the planned arena and its bookkeeping against the metadata, source and physical caps.
    pub(super) fn check_host_budget(
        &self,
        layout: &Layout,
        (primary, slot_bytes): (&Primary, &Vec<usize>),
        headroom: usize,
    ) -> Result<usize> {
        let stack = abi::worker_stack_bytes()?;
        let bookkeeping = layout.offsets.capacity() * size_of::<usize>()
            + 2 * primary.capacity() * size_of::<(i32, i32, usize)>()
            + slot_bytes.capacity() * size_of::<usize>();
        let prospective_meta = self.prospective_meta(bookkeeping)?;
        let bytes = layout.bytes;
        if prospective_meta > META_CAP
            || bytes.checked_add(prospective_meta).is_none_or(|n| n > SOURCE_CAP)
            || bytes
                .checked_add(5 * stack)
                .and_then(|n| n.checked_add(prospective_meta))
                .and_then(|n| n.checked_add(headroom))
                .is_none_or(|n| n > layout.physical)
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(stack)
    }

    /// The source metadata plus the build's own bookkeeping and the worker tables.
    fn prospective_meta(&self, bookkeeping: usize) -> Result<usize> {
        self.metadata_bytes()?
            .checked_add(
                bookkeeping
                    + N * (size_of::<abi::Copy>() + size_of::<u8>() + size_of::<usize>())
                    + LAYERS * size_of::<Vec<abi::Copy>>()
                    + 5 * size_of::<thread::ScopedJoinHandle<'_, ()>>(),
            )
            .ok_or(Error::BudgetExceeded)
    }

    /// Takes the filled arena and its layout into the source.
    pub(super) fn commit_arena(&mut self, arena: abi::Arena, layout: Layout, slots: usize) {
        self.arena = Some(arena);
        self.offsets = layout.offsets;
        self.ready = true;
        self.lent_slots = if layout.lend.is_some() { slots - layout.keep_from } else { 0 };
    }

    /// Pins the arena as asked, then copies every planned expert from the mapped source with worker threads.
    pub(super) fn fill_arena(
        &self,
        api: &abi::Api,
        arena: &mut abi::Arena,
        layout: &Layout,
        options: OriginalResidentOptions,
        stack: usize,
    ) -> Result<()> {
        if options.pin && arena.pin_limit() == 0 {
            if layout.budget > 0 && options.partial_pin {
                self.pin_partial(api, arena, layout, options)?;
            }
            arena.lock_remainder();
        }
        // Closed raw records derived only from retained mapped source and actual arena.
        let per_layer = self.write_jobs(arena, &layout.offsets)?;
        run_fill_workers(&per_layer, stack)?;
        self.lease.validate_current().map_err(|_| Error::InvalidSize)?;
        Ok(())
    }

    /// Registers the largest prefix of the arena, in 2 GiB steps down, that does not cut an expert in half.
    fn pin_partial(
        &self,
        api: &abi::Api,
        arena: &mut abi::Arena,
        layout: &Layout,
        options: OriginalResidentOptions,
    ) -> Result<()> {
        let step = 2 * GIB;
        let mut want = layout.bytes.min(options.partial_pin_cap);
        while want >= step {
            let cut = straddling_cut(&self.layer_bytes, &layout.offsets, want);
            if cut == 0 {
                break;
            }
            if api.register_prefix(arena, cut)? {
                break;
            }
            want = if want > step { want - step } else { 0 };
        }
        Ok(())
    }

    fn write_jobs(&self, arena: &abi::Arena, offsets: &[usize]) -> Result<Vec<Vec<abi::Copy>>> {
        let mut per_layer = Vec::new();
        per_layer.try_reserve_exact(LAYERS).map_err(|_| Error::HostAllocation)?;
        for l in 0..LAYERS {
            let mut jobs = Vec::new();
            jobs.try_reserve_exact(EXPERTS).map_err(|_| Error::HostAllocation)?;
            for e in 0..EXPERTS {
                let off = offsets[l * EXPERTS + e];
                if off != NONE {
                    jobs.push(arena.write(off, self.parts(l, e)?)?);
                }
            }
            per_layer.push(jobs);
        }
        Ok(per_layer)
    }
}
