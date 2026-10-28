//! Genuine Original INT8 KV: page4, two heads, 256 dimensions, four F16 scales.
//! Immutable snapshots are completed byte ownership, never a runtime causal certificate.
use crate::qsa_prompt_attention_ffi::{Arg, Arguments, Module};
use crate::qsa_prompt_host_ffi::MappedAllocation;
use crate::qsa_prompt_resolver::Resolver;
use crate::{Context, DeviceBuffer, Error, NativeBatchWorkspace, Result, combine};
use crate::serving_context::geometry;
use std::rc::Rc;
// The `pub const` sizes below are the frozen TRAINED-context (262144 cells) values and are kept for the
// public API; every internal use derives the size of the configured serving context from
// `serving_context::geometry()`, which equals these at the default (asserted in `leleka-context`).
pub const QSA_PROMPT_MAX_CELLS: usize = 262144;
/// Device bytes of one layer at the DEFAULT resident window (32768 cells); a configured `--kv-resident`
/// window changes it (`QsaPromptKv::allocated_bytes` reports the actual owner).
pub const QSA_PROMPT_RESIDENT_BYTES: usize = 34_865_152 + 163_904;
pub const QSA_PROMPT_STAGE_BYTES: usize = 277_086_212; // four pools, identity table,4B status
pub const QSA_PROMPT_HOST_PAGE_BYTES: usize = 4224;
pub const QSA_PROMPT_MAX_SNAPSHOT_PAYLOAD_BYTES: usize = 276_824_064;
/// Rust-owned table/page/control storage bound, excluding allocator-private overhead.
pub const QSA_PROMPT_MAX_SNAPSHOT_METADATA_BYTES: usize = std::mem::size_of::<Snapshot>()
    + 2 * std::mem::size_of::<usize>()
    + std::mem::size_of::<Origin>()
    + 2 * std::mem::size_of::<usize>()
    + std::mem::size_of::<Box<[Rc<Page>]>>()
    + 2 * std::mem::size_of::<usize>()
    + 65536
        * (std::mem::size_of::<Rc<Page>>()
            + std::mem::size_of::<Page>()
            + 2 * std::mem::size_of::<usize>());
pub const QSA_PROMPT_MAPPED_HOST_BYTES: usize = 276_825_088;
const RESERVE: usize = 128 * 1024 * 1024;
const PAGE: [usize; 4] = [2048, 2048, 64, 64];
/// Run offsets inside the mapped allocation for the configured context.
fn offsets() -> Result<[usize; 4]> {
    geometry().stage_offsets().map_err(|_| Error::InvalidSize)
}
/// Run lengths of the full staging pool for the configured context.
fn stage_runs() -> Result<[usize; 4]> {
    geometry().stage_runs().map_err(|_| Error::InvalidSize)
}
/// The four resident runs of `slots` resident pages (`[16777216, 16777216, 524288, 524288]` at 8192).
fn resident_runs(slots: usize) -> Result<[usize; 4]> {
    leleka_context::geometry::resident_runs(slots).map_err(|_| Error::InvalidSize)
}
/// A real borrowed normalized/RoPE K and raw V pair. Shape is not readiness.
pub struct QsaKvInputs<'loan, 'buffers> {
    keys: &'loan DeviceBuffer<'buffers>,
    values: &'loan DeviceBuffer<'buffers>,
    t: usize,
}
impl<'loan, 'buffers> QsaKvInputs<'loan, 'buffers> {
    pub fn new(
        keys: &'loan DeviceBuffer<'buffers>,
        values: &'loan DeviceBuffer<'buffers>,
        t: usize,
    ) -> Result<Self> {
        if !(1..=8192).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        checked(keys.context, keys, t * 512 * 4)?;
        checked(keys.context, values, t * 512 * 4)?;
        Ok(Self { keys, values, t })
    }
}
struct Origin;
#[derive(Clone)]
pub struct QsaKvOwnerId(Rc<Origin>);
impl QsaKvOwnerId {
    pub fn same_owner(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}
struct Page {
    bytes: [Box<[u8]>; 4],
}
struct Snapshot {
    origin: Rc<Origin>,
    pages: Rc<Box<[Rc<Page>]>>,
    end: usize,
}
#[derive(Clone)]
pub struct QsaKvSnapshot(Rc<Snapshot>);
impl QsaKvSnapshot {
    pub fn owner_id(&self) -> QsaKvOwnerId {
        QsaKvOwnerId(self.0.origin.clone())
    }
    pub fn next_position(&self) -> usize {
        self.0.end
    }
    pub fn encoded_bytes(&self) -> usize {
        self.0.pages.len() * QSA_PROMPT_HOST_PAGE_BYTES
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Snapshot>()
            + std::mem::size_of::<Origin>()
            + 4 * std::mem::size_of::<usize>()
            + std::mem::size_of::<Box<[Rc<Page>]>>()
            + 2 * std::mem::size_of::<usize>()
            + self.0.pages.len()
                * (std::mem::size_of::<Rc<Page>>()
                    + std::mem::size_of::<Page>()
                    + 2 * std::mem::size_of::<usize>())
    }
    /// Diagnostic comparison of actual encoded logical cells. Completed batch
    /// snapshots may retain future backing; it is excluded from causal equality.
    pub fn logical_payload_eq(&self, other: &Self) -> bool {
        if self.0.end != other.0.end || self.0.end > geometry().cells() {
            return false;
        }
        let pages = self.0.end.div_ceil(4);
        if self.0.pages.len() < pages || other.0.pages.len() < pages { return false; }
        for page in 0..pages {
            let cells = (self.0.end - page * 4).min(4);
            let a = &self.0.pages[page];
            let b = &other.0.pages[page];
            for run in 0..4 {
                let bytes = cells * if run < 2 { 512 } else { 16 };
                if a.bytes[run].len() < bytes || b.bytes[run].len() < bytes
                    || a.bytes[run][..bytes] != b.bytes[run][..bytes] { return false; }
            }
        }
        true
    }
}
/// Actual completed append, retaining the original p0 and real row count.
pub struct CompletedQsaKvAppend {
    final_snapshot: QsaKvSnapshot,
    first: usize,
    rows: usize,
}
impl CompletedQsaKvAppend {
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn snapshot_after(&self, row: usize) -> Result<QsaKvSnapshot> {
        if row >= self.rows {
            return Err(Error::InvalidQwenShape);
        }
        let end = self.first + row + 1;
        Ok(QsaKvSnapshot(Rc::new(Snapshot {
            origin: self.final_snapshot.0.origin.clone(),
            pages: self.final_snapshot.0.pages.clone(),
            end,
        })))
    }
    /// Borrow the genuine final completion without changing its current snapshot identity.
    pub fn final_snapshot(&self) -> &QsaKvSnapshot {
        &self.final_snapshot
    }
    pub fn into_final_snapshot(self) -> QsaKvSnapshot {
        self.final_snapshot
    }
}
struct Pools<'ctx> {
    buffers: [Option<DeviceBuffer<'ctx>>; 4],
    table: Option<DeviceBuffer<'ctx>>,
}
impl<'ctx> Pools<'ctx> {
    fn empty() -> Self {
        Self {
            buffers: [None, None, None, None],
            table: None,
        }
    }
    fn allocate(&mut self, c: &'ctx Context<'ctx>, sizes: [usize; 4]) -> Result<()> {
        for (i, n) in sizes.into_iter().enumerate() {
            self.buffers[i] = Some(c.allocate(n)?);
        }
        self.table = Some(c.allocate(geometry().page_table_bytes())?);
        Ok(())
    }
    fn addresses(&self) -> Result<[u64; 4]> {
        let mut a = [0; 4];
        for (i, b) in self.buffers.iter().enumerate() {
            a[i] = b
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .handle
                .ok_or(Error::ContextPoisoned)?
                .qwen_address();
        }
        Ok(a)
    }
    fn table(&self) -> Result<u64> {
        Ok(self
            .table
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .handle
            .ok_or(Error::ContextPoisoned)?
            .qwen_address())
    }
    fn validate(&self, c: &Context<'_>, sizes: [usize; 4]) -> Result<()> {
        for (b, n) in self.buffers.iter().zip(sizes) {
            checked(c, b.as_ref().ok_or(Error::ContextPoisoned)?, n)?;
        }
        checked(
            c,
            self.table.as_ref().ok_or(Error::ContextPoisoned)?,
            geometry().page_table_bytes(),
        )?;
        Ok(())
    }
    fn close(&mut self) -> Result<()> {
        let mut r = Ok(());
        for b in &mut self.buffers {
            if let Some(b) = b.take() {
                r = combine(r, b.release());
            }
        }
        if let Some(b) = self.table.take() {
            r = combine(r, b.release());
        }
        r
    }
    fn bytes(&self) -> usize {
        self.buffers
            .iter()
            .flatten()
            .map(DeviceBuffer::len)
            .sum::<usize>()
            + self.table.as_ref().map_or(0, DeviceBuffer::len)
    }
}
pub(crate) fn checked(c: &Context<'_>, b: &DeviceBuffer<'_>, n: usize) -> Result<u64> {
    if c.is_poisoned() {
        return Err(Error::ContextPoisoned);
    }
    if !std::ptr::eq(c, b.context) {
        return Err(Error::ContextMismatch);
    }
    if b.bytes != n {
        return Err(Error::ShapeMismatch {
            expected: n,
            actual: b.bytes,
        });
    }
    let h = b.handle.ok_or(Error::ContextPoisoned)?;
    h.validate_projection_extent(n, 4)?;
    Ok(h.qwen_address())
}
fn admit(c: &Context<'_>, n: usize) -> Result<()> {
    if c.is_poisoned() {
        return Err(Error::ContextPoisoned);
    }
    let n = n.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
    if c.allocated_bytes()
        .checked_add(n)
        .is_none_or(|x| x > c.budget)
        || c.memory_info()?.0 < n
    {
        return Err(Error::BudgetExceeded);
    }
    Ok(())
}
fn bytes_i32(xs: impl Iterator<Item = i32>) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(xs.size_hint().0.saturating_mul(4))
        .map_err(|_| Error::HostAllocation)?;
    for x in xs {
        v.extend_from_slice(&x.to_le_bytes());
    }
    Ok(v)
}
/// Per-layer actual32K resident pool. The host snapshot remains authoritative on rollback.
pub struct QsaPromptKv<'ctx> {
    context: &'ctx Context<'ctx>,
    origin: Rc<Origin>,
    pools: Pools<'ctx>,
    current: Option<Rc<Snapshot>>,
    mapped_current: Option<Rc<Snapshot>>,
    mapped: Option<MappedAllocation>,
    resolver: Option<Resolver<'ctx>>,
    /// Resident pages (VRAM slots) of this owner, fixed at construction (`--kv-resident` / 4).
    slots: usize,
    failed: bool,
}
/// ONE model-owned full-context staging pool; shared serially among QSA layers.
pub struct QsaPromptStage<'ctx> {
    context: &'ctx Context<'ctx>,
    pools: Pools<'ctx>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<Module>,
    current: Option<Rc<Snapshot>>,
    failed: bool,
}
impl Context<'_> {
    pub fn qsa_prompt_kv(&self) -> Result<QsaPromptKv<'_>> {
        QsaPromptKv::new(self)
    }
    pub fn qsa_prompt_stage(&self) -> Result<QsaPromptStage<'_>> {
        QsaPromptStage::new(self)
    }
}
impl<'ctx> QsaPromptKv<'ctx> {
    fn new(c: &'ctx Context<'ctx>) -> Result<Self> {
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
    fn host_addresses(&self) -> Result<[u64; 4]> {
        let m = self.mapped.as_ref().ok_or(Error::ContextPoisoned)?;
        let (offsets, runs) = (offsets()?, stage_runs()?);
        Ok([
            m.address(offsets[0], runs[0])?,
            m.address(offsets[1], runs[1])?,
            m.address(offsets[2], runs[2])?,
            m.address(offsets[3], runs[3])?,
        ])
    }
    fn restore(&mut self, w: &mut NativeBatchWorkspace<'ctx>, s: &QsaKvSnapshot) -> Result<()> {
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
    fn append_bounded(&mut self,workspace:&mut NativeBatchWorkspace<'ctx>,stage:&mut QsaPromptStage<'ctx>,prior:&QsaKvSnapshot,inputs:&QsaKvInputs<'_, '_>,limit:usize)->Result<CompletedQsaKvAppend> {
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
    fn close_inner(&mut self) -> Result<()> {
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
impl Drop for QsaPromptKv<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl<'ctx> QsaPromptStage<'ctx> {
    fn new(c: &'ctx Context<'ctx>) -> Result<Self> {
        admit(
            c,
            geometry()
                .stage_bytes()
                .map_err(|_| Error::BudgetExceeded)?,
        )?;
        let g = c.enter()?;
        let load = Module::load(
            include_bytes!("qsa_prompt_kv.ptx"),
            &[
                c"leleka_qsa_kv_guard",
                c"leleka_qsa_kv_append",
                c"leleka_qsa_kv_scale_guard",
            ],
        );
        let pop = g.finish();
        let module = match load {
            Ok(m) => {
                if let Err(e) = pop {
                    c.poisoned.set(true);
                    std::mem::forget(m);
                    return Err(e);
                }
                m
            }
            Err(e) => return combine(Err(e), pop),
        };
        let mut s = Self {
            context: c,
            pools: Pools::empty(),
            status: None,
            module: Some(module),
            current: None,
            failed: false,
        };
        let r = (|| {
            s.pools.allocate(c, stage_runs()?)?;
            s.status = Some(c.allocate(4)?);
            s.pools
                .table
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .copy_from(&bytes_i32((0..geometry().pages()).map(|x| x as i32))?)?;
            if c.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(e) = r {
            return combine(Err(e), s.close());
        }
        Ok(s)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.pools.bytes() + self.status.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub fn validate(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.is_failed() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        self.pools.validate(c, stage_runs()?)?;
        checked(c, self.status.as_ref().ok_or(Error::ContextPoisoned)?, 4)?;
        Ok(())
    }
    pub fn restore(&mut self, owner: &QsaPromptKv<'_>, s: &QsaKvSnapshot) -> Result<()> {
        self.validate(self.context)?;
        owner.validate_context(self.context)?;
        owner.validate_snapshot(s)?;
        if s.0.end > geometry().cells()
            || s.0.pages.len() < s.0.end.div_ceil(4)
            || s.0.pages.len() > geometry().pages()
        {
            return Err(Error::InvalidQwenShape);
        }
        if self.current.as_ref().is_some_and(|x| Rc::ptr_eq(x, &s.0)) {
            return Ok(());
        }
        let previous = self.current.take();
        for (p, page) in s.0.pages.iter().take(s.0.end.div_ceil(4)).enumerate() {
            if previous.as_ref().is_some_and(|old| {
                Rc::ptr_eq(&old.origin, &s.0.origin)
                    && p < old.end.div_ceil(4)
                    && old.pages.get(p).is_some_and(|q| Rc::ptr_eq(q, page))
            }) {
                continue;
            }
            for i in 0..4 {
                self.pools.buffers[i]
                    .as_mut()
                    .ok_or(Error::ContextPoisoned)?
                    .copy_from_range(p * PAGE[i], &page.bytes[i])?;
            }
        }
        self.current = Some(s.0.clone());
        Ok(())
    }
    fn flags(&self) -> Result<u32> {
        let b = self
            .status
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .copy_to_owned(4)?;
        Ok(u32::from_le_bytes(
            b.try_into().map_err(|_| Error::InvalidSize)?,
        ))
    }
    fn run(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        index: usize,
        grid: [u32; 3],
        block: u32,
        mut a: Arguments,
    ) -> Result<()> {
        self.validate(self.context)?;
        w.validate_context(self.context)?;
        let g = self.context.enter()?;
        let dependency = self.context.driver.api.synchronize();
        let op = dependency.and_then(|()| {
            self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                index,
                grid,
                block,
                0,
                w.blas()?.stream(),
                &mut a,
            )
        });
        let sync = w.blas()?.synchronize();
        let pop = g.finish();
        if sync.is_err() || pop.is_err() {
            std::mem::forget(a);
        }
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
            w.mark_failed();
        }
        combine(combine(op, sync), pop)
    }
    pub(crate) fn completed_addresses(
        &self,
        owner: &QsaPromptKv<'_>,
        s: &QsaKvSnapshot,
    ) -> Result<([u64; 4], u64, usize)> {
        self.validate(self.context)?;
        owner.validate_context(self.context)?;
        owner.validate_snapshot(s)?;
        if !self.current.as_ref().is_some_and(|x| Rc::ptr_eq(x, &s.0)) {
            return Err(Error::InvalidQwenShape);
        }
        Ok((self.pools.addresses()?, self.pools.table()?, s.0.end))
    }
    pub(crate) fn reject_alias(&self, b: &DeviceBuffer<'_>) -> Result<()> {
        for p in self
            .pools
            .buffers
            .iter()
            .flatten()
            .chain(self.pools.table.iter())
            .chain(self.status.iter())
        {
            if p.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                p.bytes,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.current = None;
        let mut r = Ok(());
        if let Some(m) = self.module.take() {
            if self.context.is_poisoned() {
                std::mem::forget(m);
                r = Err(Error::ContextPoisoned);
            } else {
                match self.context.enter() {
                    Ok(g) => {
                        r = combine(m.close(), g.finish());
                    }
                    Err(e) => {
                        std::mem::forget(m);
                        r = Err(e);
                    }
                }
            }
        }
        r = combine(r, self.pools.close());
        if let Some(b) = self.status.take() {
            r = combine(r, b.release());
        }
        r
    }
}
impl Drop for QsaPromptStage<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
pub(crate) fn read_range(b: &DeviceBuffer<'_>, offset: usize, bytes: &mut Vec<u8>) -> Result<()> {
    let h =
        b.handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(b.bytes, offset, bytes.len())?;
    let g = b.context.enter()?;
    let op = b.context.driver.api.copy_to(h, bytes);
    let sync = b.context.driver.api.synchronize();
    let pop = g.finish();
    if sync.is_err() || pop.is_err() {
        b.context.poisoned.set(true);
        let held = std::mem::take(bytes);
        std::mem::forget(held);
    }
    combine(combine(op, sync), pop)
}

#[path = "qsa_prompt_device_kv.rs"]
mod device_kv;

#[path="qsa_mapped_journal.rs"]
mod mapped_journal;
pub use mapped_journal::{OriginalQsaMappedJournal,OriginalQsaMappedPrefix,OriginalQsaMappedAppend};

#[path="qsa_resident_transport.rs"]
mod resident_transport;
pub use resident_transport::{OriginalQsaResidentTransport,set_qsa_prefetch_override};
