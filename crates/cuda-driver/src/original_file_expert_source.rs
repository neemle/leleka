//! Original FileExpertSource Linux GGUF path: compact contiguous expert G/U/D
//! RAM complement, real mapped pin predicate, age cache, prefetch and warm.
//! Bytes are transport source, never finite/model-row/CPU/GPU-hit certificates.
use crate::ffi::{original_file_source as abi, original_stager::ExpertFileMap};
use crate::{Context, Error, OriginalExpertCache, Result, combine};
use leleka_model_format::qwen4exp::{FileExpertSourceLease, LayerRole};
use std::{
    cell::Cell,
    collections::HashMap,
    mem::size_of,
    rc::Rc,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::Instant,
};
const LAYERS: usize = 48;
const EXPERTS: usize = 512;
const N: usize = LAYERS * EXPERTS;
const NONE: usize = usize::MAX;
const GIB: usize = 1 << 30;
const SOURCE_CAP: usize = 52 * GIB;
const META_CAP: usize = 16 << 20;
#[derive(Clone, Copy)]
pub struct OriginalResidentOptions {
    pub pin: bool,
    pub headroom_bytes: usize,
    pub budget_bytes: u64,
    pub lend_from_slot: Option<usize>,
    pub partial_pin: bool,
    pub partial_pin_cap: usize,
}
impl Default for OriginalResidentOptions {
    fn default() -> Self {
        Self {
            pin: true,
            headroom_bytes: 8 * GIB,
            budget_bytes: 0,
            lend_from_slot: None,
            partial_pin: false,
            partial_pin_cap: 24 * GIB,
        }
    }
}
impl OriginalResidentOptions {
    /// Original opt-in environment controls; all other resident options come from
    /// the genuine operator policy/profile, not inferred from arbitrary bytes.
    pub fn from_environment() -> Self {
        let mut s = Self::default();
        s.partial_pin = std::env::var("STRATA_PARTIAL_PIN")
            .ok()
            .is_some_and(|v| atoi(&v) != 0);
        s.partial_pin_cap =
            abi::partial_pin_cap(std::env::var("STRATA_PARTIAL_PIN_GIB").ok().as_deref());
        s
    }
}
fn atoi(v: &str) -> i32 {
    let b = v.trim_start();
    let (sign, b) = if let Some(b) = b.strip_prefix('-') {
        (-1, b)
    } else {
        (1, b.strip_prefix('+').unwrap_or(b))
    };
    let mut n = 0i32;
    for c in b.bytes() {
        if !c.is_ascii_digit() {
            break;
        }
        n = n.saturating_mul(10).saturating_add(i32::from(c - b'0'));
    }
    n.saturating_mul(sign)
}
fn key(l: usize, e: usize) -> Result<usize> {
    if l >= LAYERS || e >= EXPERTS {
        return Err(Error::InvalidSize);
    }
    Ok(l * EXPERTS + e)
}
fn vec_filled<T: Clone>(n: usize, x: T) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::HostAllocation)?;
    v.resize(n, x);
    Ok(v)
}
struct Stage {
    data: Box<[u8]>,
    key: usize,
    epoch: u64,
    used: u64,
    busy: bool,
}
#[derive(Default, Clone, Copy)]
pub struct OriginalFileSourceCounters {
    pub reads: u64,
    pub ram_reads: u64,
    pub file_reads: u64,
    pub file_read_bytes: u64,
    pub file_blob_bytes: u64,
    pub file_us: u64,
    pub warm_hits: u64,
    pub warmed: u64,
    pub exchanges: u64,
}
struct Exchange {
    incoming: usize,
    outgoing: usize,
    q: usize,
    bytes: usize,
}
pub struct OriginalFileExpertSource<'ctx> {
    context: &'ctx Context<'ctx>,
    lease: Rc<FileExpertSourceLease>,
    map: Option<ExpertFileMap>,
    api: Option<Arc<abi::Api>>,
    layer_bytes: [usize; LAYERS],
    maximum: usize,
    arena: Option<abi::Arena>,
    offsets: Vec<usize>,
    ready: bool,
    lent_slots: usize,
    stage: Vec<Stage>,
    stage_of: HashMap<usize, usize>,
    seq: u64,
    epoch: u64,
    last_layer: Option<usize>,
    warm_stamp: Vec<u32>,
    fetch_threads: usize,
    exchange: Option<abi::Arena>,
    exchange_capacity: usize,
    staged: Vec<Exchange>,
    overrides: Vec<usize>,
    counts: Cell<OriginalFileSourceCounters>,
    closed: bool,
    failed: bool,
}
/// Borrowed initialized actual source; affine parent lifetime must enclose every
/// copy/CPU consumer and its completion. Private alias is available only when
/// this entire actual expert falls in a successfully mapped registered range.
pub struct OriginalFileSourceBlob<'source, 'ctx> {
    source: &'source OriginalFileExpertSource<'ctx>,
    layer: usize,
    expert: usize,
    bytes: &'source [u8],
    alias: Option<u64>,
}
impl OriginalFileSourceBlob<'_, '_> {
    pub fn bytes(&self) -> &[u8] {
        self.bytes
    }
    pub fn layer(&self) -> usize {
        self.layer
    }
    pub fn expert(&self) -> usize {
        self.expert
    }
    pub fn source_digest(&self) -> [u8; 32] {
        self.source.lease.digest()
    }
    pub fn role_bytes(&self) -> Result<[usize; 3]> {
        let mut out = [0; 3];
        for (i, r) in [
            LayerRole::FfnGateExperts,
            LayerRole::FfnUpExperts,
            LayerRole::FfnDownExperts,
        ]
        .into_iter()
        .enumerate()
        {
            out[i] = self
                .source
                .lease
                .member(self.layer as u8, r)
                .map_err(|_| Error::InvalidSize)?
                .expert_bytes();
        }
        Ok(out)
    }
    pub fn role_kinds(&self) -> Result<[u32; 3]> {
        let mut out = [0; 3];
        for (i, r) in [
            LayerRole::FfnGateExperts,
            LayerRole::FfnUpExperts,
            LayerRole::FfnDownExperts,
        ]
        .into_iter()
        .enumerate()
        {
            out[i] = self
                .source
                .lease
                .member(self.layer as u8, r)
                .map_err(|_| Error::InvalidSize)?
                .raw_kind();
        }
        Ok(out)
    }
    pub fn parts(&self) -> Result<[&[u8]; 3]> {
        let n = self.role_bytes()?;
        let second = n[0].checked_add(n[1]).ok_or(Error::InvalidSize)?;
        if second.checked_add(n[2]) != Some(self.bytes.len()) {
            return Err(Error::InvalidSize);
        }
        Ok([
            &self.bytes[..n[0]],
            &self.bytes[n[0]..second],
            &self.bytes[second..],
        ])
    }
    pub fn pinned(&self) -> bool {
        self.alias.is_some()
    }
    pub(crate) fn device_alias(&self, context: &Context<'_>) -> Result<Option<u64>> {
        self.source.validate_context(context)?;
        Ok(self.alias)
    }
    pub(crate) fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        self.source.validate_context(context)?;
        if self.bytes.len() != self.source.layer_bytes[self.layer] {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
}
impl<'ctx> Context<'ctx> {
    pub fn original_file_expert_source(
        &'ctx self,
        lease: FileExpertSourceLease,
    ) -> Result<OriginalFileExpertSource<'ctx>> {
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        lease.validate_current().map_err(|_| Error::InvalidSize)?;
        let map = ExpertFileMap::open(&lease)?;
        let mut layer_bytes = [0usize; LAYERS];
        let mut maximum = 0usize;
        for (l, n) in layer_bytes.iter_mut().enumerate() {
            for role in [
                LayerRole::FfnGateExperts,
                LayerRole::FfnUpExperts,
                LayerRole::FfnDownExperts,
            ] {
                *n = (*n)
                    .checked_add(
                        lease
                            .member(l as u8, role)
                            .map_err(|_| Error::InvalidSize)?
                            .expert_bytes(),
                    )
                    .ok_or(Error::InvalidSize)?;
            }
            maximum = maximum.max(*n);
        }
        let guard = self.enter().inspect_err(|_| {
            self.poison();
            self.retain_driver();
        })?;
        let operation = abi::Api::load();
        let pop = guard.finish();
        if pop.is_err() {
            self.poison();
            self.retain_driver();
        }
        let api = combine(operation, pop)?;
        let source = OriginalFileExpertSource {
            context: self,
            lease: Rc::new(lease),
            map: Some(map),
            api: Some(api),
            layer_bytes,
            maximum,
            arena: None,
            offsets: Vec::new(),
            ready: false,
            lent_slots: 0,
            stage: Vec::new(),
            stage_of: HashMap::new(),
            seq: 0,
            epoch: 0,
            last_layer: None,
            warm_stamp: vec_filled(N, 0)?,
            fetch_threads: 8,
            exchange: None,
            exchange_capacity: 0,
            staged: Vec::new(),
            overrides: Vec::new(),
            counts: Cell::new(OriginalFileSourceCounters::default()),
            closed: false,
            failed: false,
        };
        source.metadata_bytes()?;
        Ok(source)
    }
}
impl<'ctx> OriginalFileExpertSource<'ctx> {
    fn live(&self) -> Result<()> {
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
    fn parts(&self, l: usize, e: usize) -> Result<[&[u8]; 3]> {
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
    fn charged_bytes(&self) -> Result<usize> {
        self.resident_bytes()
            .checked_add(self.exchange.as_ref().map_or(0, abi::Arena::bytes))
            .and_then(|n| n.checked_add(self.stage.len().checked_mul(self.maximum)?))
            .and_then(|n| n.checked_add(self.metadata_bytes().ok()?))
            .ok_or(Error::BudgetExceeded)
    }
    fn admit_extra(&self, n: usize) -> Result<()> {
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
    fn plan(
        &self,
        primary: &[(i32, i32, usize)],
        additional: &[(i32, i32)],
    ) -> Result<(Vec<usize>, usize)> {
        let mut omit = vec_filled(N, 0u8)?;
        for &(l, e, _) in primary {
            let i = key(l as usize, e as usize)?;
            if omit[i] & 1 != 0 {
                return Err(Error::InvalidSize);
            }
            omit[i] |= 1;
        }
        for &(l, e) in additional {
            if l < 0 || e < 0 {
                return Err(Error::InvalidSize);
            }
            let i = key(l as usize, e as usize)?;
            if omit[i] != 0 {
                return Err(Error::InvalidSize);
            }
            omit[i] |= 2;
        }
        let mut offsets = vec_filled(N, NONE)?;
        let mut bytes = 0usize;
        for l in 0..LAYERS {
            if self.layer_bytes[l] == 0 {
                return Err(Error::InvalidSize);
            }
            for e in 0..EXPERTS {
                let i = l * EXPERTS + e;
                if omit[i] == 0 {
                    offsets[i] = bytes;
                    bytes = bytes
                        .checked_add(self.layer_bytes[l])
                        .ok_or(Error::InvalidSize)?;
                }
            }
        }
        Ok((offsets, bytes))
    }
    fn claim_stage(&mut self, k: usize) -> Result<(usize, bool)> {
        self.seq = self.seq.wrapping_add(1);
        let seq = self.seq;
        if let Some(&v) = self.stage_of.get(&k) {
            let s = &mut self.stage[v];
            s.epoch = self.epoch;
            s.used = seq;
            return Ok((v, false));
        }
        let victim = self
            .stage
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                !s.busy
                    && (s.epoch.wrapping_add(3) <= self.epoch || s.used.wrapping_add(256) <= seq)
            })
            .min_by_key(|(_, s)| s.used)
            .map(|(i, _)| i);
        self.stage_of
            .try_reserve(1)
            .map_err(|_| Error::HostAllocation)?;
        let v = if let Some(v) = victim {
            self.stage_of.remove(&self.stage[v].key);
            v
        } else {
            self.admit_extra(self.maximum + size_of::<Stage>())?;
            self.stage
                .try_reserve(1)
                .map_err(|_| Error::HostAllocation)?;
            let mut data = Vec::new();
            data.try_reserve_exact(self.maximum)
                .map_err(|_| Error::HostAllocation)?;
            data.resize(self.maximum, 0);
            let v = self.stage.len();
            self.stage.push(Stage {
                data: data.into_boxed_slice(),
                key: NONE,
                epoch: 0,
                used: 0,
                busy: false,
            });
            v
        };
        self.metadata_bytes()?;
        let s = &mut self.stage[v];
        s.key = k;
        s.epoch = self.epoch;
        s.used = seq;
        s.busy = true;
        self.stage_of.insert(k, v);
        Ok((v, true))
    }
    fn fill_stage(&mut self, v: usize, k: usize) -> Result<()> {
        let t = Instant::now();
        let operation = (|| {
            let parts = self.parts(k / EXPERTS, k % EXPERTS)?;
            // Source slices and destination are disjoint fields; capture private records
            // before the mutable stage borrow to avoid re-borrowing the artifact owner.
            let owned = parts.map(|p| (p.as_ptr() as usize, p.len()));
            let stage = &mut self.stage[v];
            abi::copy_parts_to(owned, &mut stage.data)?;
            self.lease
                .validate_current()
                .map_err(|_| Error::InvalidSize)
        })();
        let mut c = self.counts.get();
        c.file_us = c.file_us.wrapping_add(t.elapsed().as_micros() as u64);
        if operation.is_ok() {
            c.file_read_bytes = c
                .file_read_bytes
                .wrapping_add(self.layer_bytes[k / EXPERTS] as u64);
            c.file_blob_bytes = c
                .file_blob_bytes
                .wrapping_add(self.layer_bytes[k / EXPERTS] as u64);
        }
        self.counts.set(c);
        self.stage[v].busy = false;
        if operation.is_err() {
            self.stage_of.remove(&k);
            self.stage[v].key = NONE;
        }
        operation
    }
    pub fn prepare_blob(&mut self, l: usize, e: usize) -> Result<()> {
        self.live()?;
        let k = key(l, e)?;
        if self.has_resident(l, e) || self.overrides.get(k).copied().unwrap_or(NONE) != NONE {
            return Ok(());
        }
        let (v, fill) = self.claim_stage(k)?;
        if fill {
            self.fill_stage(v, k)?;
        } else if self.stage[v].busy {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
    pub fn blob(&self, l: usize, e: usize) -> Result<OriginalFileSourceBlob<'_, 'ctx>> {
        self.live()?;
        let k = key(l, e)?;
        let off = self.offsets.get(k).copied().unwrap_or(NONE);
        let n = self.layer_bytes[l];
        let (bytes, alias) = if off != NONE {
            let a = self.arena.as_ref().ok_or(Error::InvalidSize)?;
            (a.part(off, n)?, a.alias(off, n)?)
        } else if let Some(q) = self.overrides.get(k).copied().filter(|q| *q != NONE) {
            (
                self.exchange
                    .as_ref()
                    .ok_or(Error::InvalidSize)?
                    .part(q * self.maximum, n)?,
                None,
            )
        } else {
            let v = *self.stage_of.get(&k).ok_or(Error::InvalidSize)?;
            let s = &self.stage[v];
            if s.busy || s.key != k {
                return Err(Error::InvalidSize);
            }
            (&s.data[..n], None)
        };
        let mut c = self.counts.get();
        if off != NONE {
            c.ram_reads = c.ram_reads.wrapping_add(1);
        } else if self.ready && self.overrides.get(k).copied().unwrap_or(NONE) == NONE {
            c.file_reads = c.file_reads.wrapping_add(1);
        }
        c.reads = c.reads.wrapping_add(1);
        self.counts.set(c);
        Ok(OriginalFileSourceBlob {
            source: self,
            layer: l,
            expert: e,
            bytes,
            alias,
        })
    }
    pub fn copy_blob(&self, l: usize, e: usize, out: &mut [u8]) -> Result<()> {
        self.live()?;
        let k = key(l, e)?;
        let n = self.layer_bytes[l];
        if out.len() != n {
            return Err(Error::InvalidSize);
        }
        let off = self.offsets.get(k).copied().unwrap_or(NONE);
        if off != NONE {
            out.copy_from_slice(
                self.arena
                    .as_ref()
                    .ok_or(Error::InvalidSize)?
                    .part(off, n)?,
            );
            return Ok(());
        }
        if let Some(q) = self.overrides.get(k).copied().filter(|q| *q != NONE) {
            out.copy_from_slice(
                self.exchange
                    .as_ref()
                    .ok_or(Error::InvalidSize)?
                    .part(q * self.maximum, n)?,
            );
            return Ok(());
        }
        let t = Instant::now();
        let result = abi::Copy::into_slice(self.parts(l, e)?, out)?.run();
        let mut c = self.counts.get();
        c.file_us = c.file_us.wrapping_add(t.elapsed().as_micros() as u64);
        if result.is_ok() {
            c.file_read_bytes = c.file_read_bytes.wrapping_add(n as u64);
        }
        self.counts.set(c);
        result?;
        self.lease
            .validate_current()
            .map_err(|_| Error::InvalidSize)
    }
    pub fn warm(&mut self, l: usize, experts: &[i64]) -> Result<()> {
        self.live()?;
        if l >= LAYERS {
            return Ok(());
        }
        for &e in experts {
            if e < 0 || e >= EXPERTS as i64 || self.has_resident(l, e as usize) {
                continue;
            }
            let k = l * EXPERTS + e as usize;
            self.warm_stamp[k] = (self.epoch.wrapping_add(1)) as u32;
            let mut c = self.counts.get();
            c.warmed = c.warmed.wrapping_add(1);
            self.counts.set(c);
            abi::warm(self.parts(l, e as usize)?);
        }
        Ok(())
    }
    pub fn prefetch(&mut self, l: usize, experts: &[i64]) -> Result<()> {
        let result = self.prefetch_impl(l, experts);
        if result.is_err() {
            for s in &mut self.stage {
                if s.busy {
                    self.stage_of.remove(&s.key);
                    s.key = NONE;
                    s.busy = false;
                }
            }
        }
        result
    }
    fn prefetch_impl(&mut self, l: usize, experts: &[i64]) -> Result<()> {
        self.live()?;
        if l >= LAYERS || experts.is_empty() {
            return Ok(());
        }
        let mut todo = Vec::new();
        todo.try_reserve_exact(experts.len().min(N))
            .map_err(|_| Error::HostAllocation)?;
        for &e in experts {
            if e < 0 || e >= EXPERTS as i64 {
                continue;
            }
            let k = l * EXPERTS + e as usize;
            if self.has_resident(l, e as usize)
                || self.overrides.get(k).copied().unwrap_or(NONE) != NONE
            {
                continue;
            }
            let (v, fill) = self.claim_stage(k)?;
            if fill {
                todo.push((v, k));
                let stamp = self.warm_stamp[k];
                if stamp != 0 && (stamp as u64).wrapping_add(3) >= self.epoch.wrapping_add(1) {
                    let mut c = self.counts.get();
                    c.warm_hits = c.warm_hits.wrapping_add(1);
                    self.counts.set(c);
                }
            }
        }
        if todo.is_empty() {
            return Ok(());
        }
        let mut jobs = Vec::new();
        jobs.try_reserve_exact(todo.len())
            .map_err(|_| Error::HostAllocation)?;
        for &(v, k) in &todo {
            let raw = self
                .parts(l, k % EXPERTS)?
                .map(|p| (p.as_ptr() as usize, p.len()));
            jobs.push(abi::copy_parts_record(raw, &mut self.stage[v].data)?);
        }
        let next = AtomicUsize::new(0);
        let mut result: Vec<Mutex<Option<(Result<()>, u64)>>> = Vec::new();
        result
            .try_reserve_exact(todo.len())
            .map_err(|_| Error::HostAllocation)?;
        result.resize_with(todo.len(), || Mutex::new(None));
        let work = || loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= jobs.len() {
                break;
            }
            let t = Instant::now();
            let r = jobs[i].run();
            if let Ok(mut out) = result[i].lock() {
                *out = Some((r, t.elapsed().as_micros() as u64));
            }
        };
        let nt = jobs.len().min(self.fetch_threads);
        let stack = abi::worker_stack_bytes()?;
        self.admit_extra(
            nt.saturating_sub(1)
                .checked_mul(stack)
                .ok_or(Error::BudgetExceeded)?,
        )?;
        let spawned = thread::scope(|s| {
            let mut workers = Vec::new();
            workers
                .try_reserve_exact(nt.saturating_sub(1))
                .map_err(|_| Error::HostAllocation)?;
            for _ in 1..nt {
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
        });
        let source = self
            .lease
            .validate_current()
            .map_err(|_| Error::InvalidSize);
        let mut first = None;
        for (i, &(v, k)) in todo.iter().enumerate() {
            let completed = result[i].lock().ok().and_then(|mut r| r.take());
            let ok = completed.as_ref().is_some_and(|(r, _)| r.is_ok()) && source.is_ok();
            let mut c = self.counts.get();
            if let Some((r, us)) = completed {
                c.file_us = c.file_us.wrapping_add(us);
                if r.is_ok() && source.is_ok() {
                    c.file_read_bytes = c.file_read_bytes.wrapping_add(self.layer_bytes[l] as u64);
                    c.file_blob_bytes = c.file_blob_bytes.wrapping_add(self.layer_bytes[l] as u64);
                } else if first.is_none() {
                    first = r.err().or(Some(Error::InvalidSize));
                }
            } else if first.is_none() {
                first = Some(Error::HostAllocation);
            }
            self.counts.set(c);
            self.stage[v].busy = false;
            if !ok {
                self.stage_of.remove(&k);
                self.stage[v].key = NONE;
            }
        }
        combine(combine(spawned, source), first.map_or(Ok(()), Err))
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        if self.context.is_poisoned() {
            self.retain();
            return Err(Error::ContextPoisoned);
        }
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                self.context.poison();
                self.context.retain_driver();
                self.retain();
                return Err(e);
            }
        };
        let operation = (|| {
            self.context.synchronize()?;
            let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
            let x = self.exchange.as_mut().map_or(Ok(()), |a| api.close(a));
            let a = self.arena.as_mut().map_or(Ok(()), |a| api.close(a));
            combine(x, a)
        })();
        let result = combine(operation, guard.finish());
        if result.is_err() {
            self.context.poison();
            self.context.retain_driver();
            self.retain();
        }
        result
    }
    fn retain(&mut self) {
        if let Some(a) = self.arena.take() {
            std::mem::forget(a);
        }
        if let Some(a) = self.exchange.take() {
            std::mem::forget(a);
        }
        if let Some(a) = self.api.take() {
            std::mem::forget(a);
        }
        if let Some(m) = self.map.take() {
            std::mem::forget(m);
        }
        std::mem::forget(self.lease.clone());
        let stage = std::mem::take(&mut self.stage);
        std::mem::forget(stage); /* actual uncertain source storage is retained, not just its address */
    }
}
impl Drop for OriginalFileExpertSource<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

#[derive(Clone, Copy)]
pub struct OriginalSourceSwap {
    pub layer: usize,
    pub incoming: usize,
    pub outgoing: usize,
}
impl OriginalFileExpertSource<'_> {
    pub fn reserve_exchanges(&mut self, n: usize) -> Result<()> {
        self.live()?;
        if n <= self.exchange_capacity {
            return Ok(());
        }
        if !self.staged.is_empty() || n == 0 {
            return Err(Error::InvalidSize);
        }
        let bytes = n.checked_mul(self.maximum).ok_or(Error::InvalidSize)?;
        self.admit_extra(bytes)?;
        self.staged
            .try_reserve_exact(n.saturating_sub(self.staged.len()))
            .map_err(|_| Error::HostAllocation)?;
        self.metadata_bytes()?;
        let guard = self.context.enter().inspect_err(|_| {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        })?;
        let operation = (|| {
            let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
            if let Some(old) = self.exchange.as_mut() {
                api.close(old)?;
            }
            self.exchange = None;
            self.exchange_capacity = 0;
            self.exchange = Some(api.exchange_allocate(bytes)?);
            self.exchange_capacity = n;
            Ok(())
        })();
        let pop = guard.finish();
        let r = combine(operation, pop);
        if r.is_err() {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        }
        r
    }
    /// Literal resident_stage_swaps: queue all actual evicted blobs on one real
    /// adaptive stream, drain once, then publish every override. No caller-float or
    /// bool completion certificate. Swaps beyond room are deferred as Original.
    pub fn stage_swaps(
        &mut self,
        cache: &OriginalExpertCache<'_>,
        swaps: &[OriginalSourceSwap],
        stream: &mut crate::OriginalGpuStream<'_>,
    ) -> Result<Vec<OriginalSourceSwap>> {
        self.live()?;
        cache.validate_file_source_context(self.context)?;
        stream.validate_context(self.context)?;
        if !self.ready || swaps.is_empty() {
            let mut kept = Vec::new();
            kept.try_reserve_exact(swaps.len())
                .map_err(|_| Error::HostAllocation)?;
            kept.extend_from_slice(swaps);
            return Ok(kept);
        }
        if !self.staged.is_empty() {
            return Err(Error::InvalidSize);
        }
        let mut kept = Vec::new();
        kept.try_reserve_exact(swaps.len())
            .map_err(|_| Error::HostAllocation)?;
        let mut candidates: Vec<(Exchange, crate::ffi::BufferHandle, usize)> = Vec::new();
        candidates
            .try_reserve_exact(swaps.len().min(self.exchange_capacity))
            .map_err(|_| Error::HostAllocation)?;
        if self.overrides.is_empty() {
            self.overrides = vec_filled(N, NONE)?;
        }
        self.staged
            .try_reserve(candidates.capacity())
            .map_err(|_| Error::HostAllocation)?;
        self.metadata_bytes()?;
        for &s in swaps {
            let incoming = key(s.layer, s.incoming)?;
            let outgoing = key(s.layer, s.outgoing)?;
            if !self.has_resident(s.layer, s.incoming) || self.has_resident(s.layer, s.outgoing) {
                kept.push(s);
                continue;
            }
            let q = candidates.len();
            if q >= self.exchange_capacity {
                continue;
            }
            let Some((handle, capacity)) = cache.completed_file_source_member(
                self.context,
                s.layer,
                s.outgoing,
                self.source_digest(),
            )?
            else {
                continue;
            };
            let bytes = self.layer_bytes[s.layer];
            if bytes > capacity
                || self.overrides[outgoing] != NONE
                || candidates
                    .iter()
                    .any(|(x, _, _)| x.incoming == incoming || x.outgoing == outgoing)
            {
                return Err(Error::InvalidSize);
            }
            candidates.push((
                Exchange {
                    incoming,
                    outgoing,
                    q,
                    bytes,
                },
                handle,
                capacity,
            ));
            kept.push(s);
        }
        if candidates.is_empty() {
            return Ok(kept);
        }
        let arena = self.exchange.as_ref().ok_or(Error::InvalidSize)?;
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter().inspect_err(|_| {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        })?;
        let copies = stream.with_enqueue(|h| {
            for (x, b, capacity) in &candidates {
                let b = b.checked_subspan(*capacity, 0, x.bytes)?;
                api.exchange_copy(arena, x.q * self.maximum, b, x.bytes, h)?;
            }
            Ok(())
        });
        let drain = stream.synchronize();
        let pop = guard.finish();
        let result = combine(combine(copies, drain), pop);
        if result.is_err() {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
            return result.map(|_| kept);
        }
        self.live()?;
        for (x, _, _) in candidates {
            self.overrides[x.outgoing] = x.q;
            self.staged.push(x);
        }
        Ok(kept)
    }
    /// Actual GPU refill ownership/fill state is validated for every staged member
    /// before RAM reuse, not a caller's "done" bit. Root cache updates only after
    /// the original adaptive completion event; unchanged source offsets then swap.
    pub fn commit_exchanges(&mut self, cache: &OriginalExpertCache<'_>) -> Result<usize> {
        self.live()?;
        cache.validate_file_source_context(self.context)?;
        for x in &self.staged {
            if cache
                .completed_file_source_member(
                    self.context,
                    x.incoming / EXPERTS,
                    x.incoming % EXPERTS,
                    self.source_digest(),
                )?
                .is_none()
            {
                return Err(Error::InvalidSize);
            }
        }
        let mut applied = 0;
        for x in &self.staged {
            let off = self.offsets[x.incoming];
            if self.overrides[x.outgoing] == x.q && off != NONE && self.offsets[x.outgoing] == NONE
            {
                let from = self
                    .exchange
                    .as_ref()
                    .ok_or(Error::InvalidSize)?
                    .part(x.q * self.maximum, x.bytes)?;
                self.arena
                    .as_ref()
                    .ok_or(Error::InvalidSize)?
                    .overwrite(off, from)?;
                self.offsets[x.outgoing] = off;
                self.offsets[x.incoming] = NONE;
                applied += 1;
            }
            self.overrides[x.outgoing] = NONE;
        }
        self.staged.clear();
        let mut c = self.counts.get();
        c.exchanges = c.exchanges.wrapping_add(applied as u64);
        self.counts.set(c);
        Ok(applied)
    }
}

/// Exact Linux MemAvailable + tightest cgroup-v2 ancestor semantics from
/// expert_source.cpp59/185..280. Snapshot is a guard, never a reservation.
#[cfg(windows)]
fn available_memory() -> Result<usize> {
    // No cgroups: the OS-wide available physical memory (free + standby) is the only figure.
    libc::physical_memory()
        .and_then(|(_, available)| usize::try_from(available).ok())
        .filter(|n| *n > 0)
        .ok_or(Error::BudgetExceeded)
}
#[cfg(unix)]
fn available_memory() -> Result<usize> {
    use std::{
        io::Read,
        path::{Path, PathBuf},
    };
    fn text(p: &Path) -> Result<String> {
        let f = std::fs::File::open(p).map_err(|_| Error::BudgetExceeded)?;
        let mut s = String::new();
        f.take(65537)
            .read_to_string(&mut s)
            .map_err(|_| Error::BudgetExceeded)?;
        if s.len() > 65536 {
            return Err(Error::BudgetExceeded);
        }
        Ok(s)
    }
    fn value(p: &Path) -> Result<u64> {
        let s = text(p)?;
        let mut f = s.split_ascii_whitespace();
        let n = f
            .next()
            .and_then(|n| n.parse::<u64>().ok())
            .ok_or(Error::BudgetExceeded)?;
        if f.next().is_some() {
            return Err(Error::BudgetExceeded);
        }
        Ok(n)
    }
    let info = text(Path::new("/proc/meminfo"))?;
    let mut bytes = 0u64;
    for l in info.lines() {
        let mut f = l.split_ascii_whitespace();
        if f.next() == Some("MemAvailable:") {
            let n = f
                .next()
                .and_then(|n| n.parse::<u64>().ok())
                .ok_or(Error::BudgetExceeded)?;
            if f.next() != Some("kB") {
                return Err(Error::BudgetExceeded);
            }
            bytes = n.checked_mul(1024).ok_or(Error::BudgetExceeded)?;
        }
    }
    if bytes == 0 {
        return Err(Error::BudgetExceeded);
    }
    let groups = text(Path::new("/proc/self/cgroup"))?;
    let root = Path::new("/sys/fs/cgroup");
    let mut resolved = false;
    for line in groups.lines() {
        let Some(relative) = line.strip_prefix("0::/") else {
            continue;
        };
        let mut path = PathBuf::from(root);
        for c in Path::new(relative).components() {
            match c {
                std::path::Component::Normal(n) => path.push(n),
                std::path::Component::CurDir => {}
                std::path::Component::ParentDir => {
                    if !path.pop() || !path.starts_with(root) {
                        return Err(Error::BudgetExceeded);
                    }
                }
                _ => return Err(Error::BudgetExceeded),
            }
        }
        if !path.is_dir() || !path.starts_with(root) {
            return Err(Error::BudgetExceeded);
        }
        resolved = true;
        loop {
            let cap = text(&path.join("memory.max"));
            let current = value(&path.join("memory.current"));
            match (cap, current) {
                (Ok(cap), Ok(current)) => {
                    let cap = cap.trim();
                    if cap != "max" {
                        let limit = cap.parse::<u64>().map_err(|_| Error::BudgetExceeded)?;
                        let stat = text(&path.join("memory.stat"))?;
                        let mut inactive = None;
                        let mut dirty = None;
                        let mut writeback = None;
                        for l in stat.lines() {
                            let mut f = l.split_ascii_whitespace();
                            let k = f.next().ok_or(Error::BudgetExceeded)?;
                            let n = f
                                .next()
                                .and_then(|n| n.parse::<u64>().ok())
                                .ok_or(Error::BudgetExceeded)?;
                            if f.next().is_some() {
                                return Err(Error::BudgetExceeded);
                            }
                            let dest = match k {
                                "inactive_file" => Some(&mut inactive),
                                "file_dirty" => Some(&mut dirty),
                                "file_writeback" => Some(&mut writeback),
                                _ => None,
                            };
                            if let Some(d) = dest {
                                if d.replace(n).is_some() {
                                    return Err(Error::BudgetExceeded);
                                }
                            }
                        }
                        let reclaim = inactive
                            .ok_or(Error::BudgetExceeded)?
                            .min(current)
                            .saturating_sub(dirty.ok_or(Error::BudgetExceeded)?)
                            .saturating_sub(writeback.ok_or(Error::BudgetExceeded)?);
                        let available = limit.saturating_sub(current - reclaim);
                        bytes = bytes.min(available);
                    }
                }
                _ => {
                    if path != root
                        || path.join("memory.max").exists()
                        || !path.join("cgroup.controllers").exists()
                    {
                        return Err(Error::BudgetExceeded);
                    }
                }
            }
            if path == root {
                break;
            }
            if !path.pop() || !path.starts_with(root) {
                return Err(Error::BudgetExceeded);
            }
        }
    }
    if !resolved {
        return Err(Error::BudgetExceeded);
    }
    usize::try_from(bytes).map_err(|_| Error::BudgetExceeded)
}

/// Genuine prefill source classification. Transient GGUF roles assemble in the
/// Stager ring, unpinned durable complement copies once into that ring, and a
/// wholly registered complement skips that host copy and issues one direct H2D.
/// The actor must retain this actual borrow until issuer+workers+DMA drain.
pub(crate) enum OriginalFileStreamSource<'source, 'ctx> {
    Pinned(OriginalFileSourceBlob<'source, 'ctx>),
    Durable(OriginalFileSourceBlob<'source, 'ctx>),
    Transient {
        source: &'source OriginalFileExpertSource<'ctx>,
        layer: usize,
        expert: usize,
        parts: [&'source [u8]; 3],
    },
}
impl<'ctx> OriginalFileExpertSource<'ctx> {
    pub(crate) fn stream_source(
        &self,
        l: usize,
        e: usize,
    ) -> Result<OriginalFileStreamSource<'_, 'ctx>> {
        self.live()?;
        key(l, e)?;
        if self.transient(l, e) {
            return Ok(OriginalFileStreamSource::Transient {
                source: self,
                layer: l,
                expert: e,
                parts: self.parts(l, e)?,
            });
        }
        let blob = self.blob(l, e)?;
        if blob.pinned() {
            Ok(OriginalFileStreamSource::Pinned(blob))
        } else {
            Ok(OriginalFileStreamSource::Durable(blob))
        }
    }
}
impl OriginalFileStreamSource<'_, '_> {
    pub(crate) fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        match self {
            Self::Pinned(b) | Self::Durable(b) => b.validate_context(context),
            Self::Transient { source, .. } => source.validate_context(context),
        }
    }
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::Pinned(b) | Self::Durable(b) => b.bytes.len(),
            Self::Transient { source, layer, .. } => source.layer_bytes[*layer],
        }
    }
    pub(crate) fn copy_to(&self, out: &mut [u8]) -> Result<()> {
        if out.len() != self.bytes() {
            return Err(Error::InvalidSize);
        }
        match self {
            Self::Pinned(b) | Self::Durable(b) => {
                out.copy_from_slice(b.bytes);
                Ok(())
            }
            Self::Transient {
                source,
                layer,
                expert,
                ..
            } => source.copy_blob(*layer, *expert, out),
        }
    }
    pub(crate) fn raw_parts(&self) -> Option<[&[u8]; 3]> {
        match self {
            Self::Transient { parts, .. } => Some(*parts),
            _ => None,
        }
    }
    pub(crate) fn durable_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Pinned(b) | Self::Durable(b) => Some(b.bytes),
            _ => None,
        }
    }
    pub(crate) fn directly_pinned(&self) -> bool {
        matches!(self, Self::Pinned(_))
    }
}
