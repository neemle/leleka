//! Moved out of the parent module by STRA-338: impl OriginalFileExpertSource (2).

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalFileExpertSource<'ctx> {
    /// Genuine original primary cache membership, complete fill and Context fence,
    /// not caller-provided booleans. Additional/rank lists retain Original validation.
    pub fn build_cache_complement(
        &mut self,
        cache: &OriginalExpertCache<'ctx>,
        options: OriginalResidentOptions,
        additional: &[(i32, i32)],
        rank: Option<&[(i32, i32)]>,
    ) -> Result<()> {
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
        })?;
        let mut primary = Vec::new();
        let mut slot_bytes = vec_filled(cache.slots(), 0usize)?;
        for l in 0..LAYERS {
            for e in 0..EXPERTS {
                let s = cache.slot_of(l, e);
                if s >= 0 {
                    let s = s as usize;
                    if s >= cache.slots() {
                        return Err(Error::InvalidSize);
                    }
                    primary.try_reserve(1).map_err(|_| Error::HostAllocation)?;
                    primary.push((l as i32, e as i32, s));
                    slot_bytes[s] = self.layer_bytes[l];
                }
            }
        }
        let (mut offsets, mut bytes) = self.plan(&primary, additional)?;
        let mut lend = options
            .lend_from_slot
            .filter(|s| *s < cache.slots() && additional.is_empty());
        let physical = available_memory()?;
        let room = physical.saturating_sub(options.headroom_bytes);
        let mut budget = options.budget_bytes;
        if budget > 0 {
            if budget > (room as u64) {
                budget = room.saturating_sub(256 << 20) as u64;
            }
            let mut ranked = vec_filled(N, NONE)?;
            let mut at = 0usize;
            let mut held = 0;
            if let Some(rank) = rank {
                for &(l, e) in rank {
                    if l < 0 || e < 0 {
                        continue;
                    }
                    let Ok(i) = key(l as usize, e as usize) else {
                        continue;
                    };
                    if offsets[i] == NONE || ranked[i] != NONE {
                        continue;
                    }
                    let b = self.layer_bytes[l as usize];
                    if (b as u64) > budget.saturating_sub(at as u64) {
                        continue;
                    }
                    ranked[i] = at;
                    at = at.checked_add(b).ok_or(Error::InvalidSize)?;
                    held += 1;
                }
            }
            if options.budget_bytes == u64::MAX && held == 0 {
                return Err(Error::BudgetExceeded);
            }
            offsets = ranked;
            bytes = at;
            lend = None;
        }
        if bytes > room {
            return Err(Error::BudgetExceeded);
        }
        let mut keep_from = cache.slots();
        if let Some(first) = lend {
            let mut b = bytes;
            while keep_from > first {
                let n = slot_bytes[keep_from - 1];
                if n > room - b {
                    break;
                }
                b += n;
                keep_from -= 1;
            }
            if keep_from < cache.slots() {
                let mut core = Vec::new();
                core.try_reserve_exact(primary.len())
                    .map_err(|_| Error::HostAllocation)?;
                core.extend(primary.iter().copied().filter(|p| p.2 < keep_from));
                (offsets, bytes) = self.plan(&core, additional)?;
            }
        }
        let stack = abi::worker_stack_bytes()?;
        let prospective_meta = self
            .metadata_bytes()?
            .checked_add(
                offsets.capacity() * size_of::<usize>()
                    + 2 * primary.capacity() * size_of::<(i32, i32, usize)>()
                    + slot_bytes.capacity() * size_of::<usize>()
                    + N * (size_of::<abi::Copy>() + size_of::<u8>() + size_of::<usize>())
                    + LAYERS * size_of::<Vec<abi::Copy>>()
                    + 5 * size_of::<thread::ScopedJoinHandle<'_, ()>>(),
            )
            .ok_or(Error::BudgetExceeded)?;
        if prospective_meta > META_CAP
            || bytes
                .checked_add(prospective_meta)
                .is_none_or(|n| n > SOURCE_CAP)
            || bytes
                .checked_add(5 * stack)
                .and_then(|n| n.checked_add(prospective_meta))
                .and_then(|n| n.checked_add(options.headroom_bytes))
                .is_none_or(|n| n > physical)
        {
            return Err(Error::BudgetExceeded);
        }
        let guard = self.context.enter().inspect_err(|_| {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        })?;
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut arena = match api.allocate(bytes, options.pin) {
            Ok(a) => a,
            Err(primary) => {
                let pop = guard.finish();
                if matches!(primary, Error::Driver { .. }) || pop.is_err() {
                    self.failed = true;
                    self.context.poison();
                    self.context.retain_driver();
                }
                return combine(Err(primary), pop);
            }
        };
        let prepare = (|| {
            if options.pin && arena.pin_limit() == 0 {
                if budget > 0 && options.partial_pin {
                    let step = 2 * GIB;
                    let mut want = bytes.min(options.partial_pin_cap);
                    while want >= step {
                        let mut cut = want;
                        for (i, &off) in offsets.iter().enumerate() {
                            if off != NONE
                                && off < want
                                && off
                                    .checked_add(self.layer_bytes[i / EXPERTS])
                                    .is_some_and(|end| end > want)
                            {
                                cut = off;
                                break;
                            }
                        }
                        if cut == 0 {
                            break;
                        }
                        if api.register_prefix(&mut arena, cut)? {
                            break;
                        }
                        want = if want > step { want - step } else { 0 };
                    }
                }
                arena.lock_remainder();
            }
            // Closed raw records derived only from retained mapped source and actual arena.
            // Six Original layer workers; one actor participates. No Context/Rc is sent.
            let mut per_layer = Vec::new();
            per_layer
                .try_reserve_exact(LAYERS)
                .map_err(|_| Error::HostAllocation)?;
            for l in 0..LAYERS {
                let mut jobs = Vec::new();
                jobs.try_reserve_exact(EXPERTS)
                    .map_err(|_| Error::HostAllocation)?;
                for e in 0..EXPERTS {
                    let off = offsets[l * EXPERTS + e];
                    if off != NONE {
                        jobs.push(arena.write(off, self.parts(l, e)?)?);
                    }
                }
                per_layer.push(jobs);
            }
            let next = AtomicUsize::new(0);
            let first = Mutex::new(None);
            let work = || loop {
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
            };
            thread::scope(|s| {
                let mut workers = Vec::new();
                workers
                    .try_reserve_exact(5)
                    .map_err(|_| Error::HostAllocation)?;
                for _ in 0..5 {
                    workers.push(
                        thread::Builder::new()
                            .stack_size(stack)
                            .spawn_scoped(s, work)
                            .map_err(|_| Error::HostAllocation)?,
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
            self.lease
                .validate_current()
                .map_err(|_| Error::InvalidSize)?;
            Ok(())
        })();
        let pop = guard.finish();
        if pop.is_err() {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
            std::mem::forget(arena);
            return combine(prepare, pop);
        }
        if let Err(primary) = prepare {
            let g = match self.context.enter() {
                Ok(g) => g,
                Err(e) => {
                    self.failed = true;
                    self.context.poison();
                    self.context.retain_driver();
                    std::mem::forget(arena);
                    return combine::<()>(Err(primary), Err(e));
                }
            };
            let cleanup = combine(api.close(&mut arena), g.finish());
            if cleanup.is_err() {
                self.failed = true;
                self.context.poison();
                self.context.retain_driver();
                std::mem::forget(arena);
            }
            return combine(Err(primary), cleanup);
        }
        self.arena = Some(arena);
        self.offsets = offsets;
        self.ready = true;
        self.lent_slots = if lend.is_some() {
            cache.slots() - keep_from
        } else {
            0
        };
        Ok(())
    }
}
