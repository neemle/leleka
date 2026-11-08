//! Literal Original clock state and mapped-host miss copy. No selectable policy or public address.
//! The resident page count (`n_slots`, `--kv-resident` / 4) is fixed per owner at construction.
use crate::qsa_prompt_attention_ffi::{Arg, Arguments, LaunchGeometry, Module};
use crate::qsa_prompt_kv::checked;
use crate::{Context, DeviceBuffer, Error, NativeBatchWorkspace, Result, combine};
use leleka_context::geometry::{RESOLVE_BLOCK, stream_map_bytes};
const CTL_BYTES: usize = 64;
const RESOLVER_PTX: &str = include_str!("qsa_prompt_resolver.ptx");
/// Blocks one query's selection can name: `2051 / 4` whole blocks plus the partial and the spare one.
pub(crate) const BLOCKS_PER_QUERY: usize = 2051 / 4 + 2;

/// The committed PTX must take `n_blocks, n_slots` in the reset and `n_slots` in the resolve.
fn check_abi() -> Result<()> {
    use leleka_context::ptx_abi::entry_param_count;
    static ABI: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let ok = *ABI.get_or_init(|| {
        entry_param_count(RESOLVER_PTX, "leleka_qsa_stream_reset") == Some(9)
            && entry_param_count(RESOLVER_PTX, "leleka_qsa_resolve") == Some(11)
            && entry_param_count(RESOLVER_PTX, "leleka_qsa_miss_copy") == Some(11)
    });
    if ok { Ok(()) } else { Err(Error::UnsupportedQwenOperation) }
}
/// `KvStreamCounters` of `kv_stream.hpp`: totals of one streamed layer since its last reset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvStreamCounters {
    /// Blocks copied in from the host copy.
    pub misses: u64,
    /// Distinct blocks looked up.
    pub lookups: u64,
    /// Resolve calls.
    pub calls: u64,
    /// A call named more blocks than the window holds (never with a legal window; the attention masks them).
    pub overflow: bool,
}
/// The device addresses of the selected block IDs and steps of the `row_count` query rows a resolve pass looks up.
#[derive(Clone, Copy)]
pub(crate) struct SelectedRows {
    pub(crate) ids: u64,
    pub(crate) steps: u64,
    pub(crate) row_count: usize,
}
/// The host (pinned) and resident (VRAM) KV pool addresses a resolve pass copies missed pages between.
#[derive(Clone, Copy)]
pub(crate) struct PoolAddresses {
    pub(crate) host: [u64; 4],
    pub(crate) resident: [u64; 4],
}
pub(crate) struct Resolver<'ctx> {
    context: &'ctx Context<'ctx>,
    slots: [Option<DeviceBuffer<'ctx>>; 5],
    ctl: Option<DeviceBuffer<'ctx>>,
    module: Option<Module>,
    epoch: i32,
    /// Resident pages of the owner (the clock's slot count).
    n_slots: usize,
    failed: bool,
}
impl<'ctx> Resolver<'ctx> {
    /// Resolver state of `n_slots` resident pages (`kv_stream_map_bytes`).
    pub(crate) fn map_bytes(n_slots: usize) -> Result<usize> {
        stream_map_bytes(n_slots).map_err(|_| Error::InvalidSize)
    }
    pub(crate) fn new(c: &'ctx Context<'ctx>, n_slots: usize) -> Result<Self> {
        check_abi()?;
        // kv_stream_resolve's guard: one sweep step looks at RT consecutive slots
        if n_slots < RESOLVE_BLOCK || n_slots > i32::MAX as usize / 4 {
            return Err(Error::InvalidQwenShape);
        }
        let ptx = include_bytes!("qsa_prompt_resolver.ptx");
        let entries = &[c"leleka_qsa_stream_reset", c"leleka_qsa_resolve", c"leleka_qsa_miss_copy"];
        let module = crate::qsa_prompt_attention_ffi::load_in_context(c, ptx, entries)?;
        let mut o = Self {
            context: c,
            slots: [None, None, None, None, None],
            ctl: None,
            module: Some(module),
            epoch: 0,
            n_slots,
            failed: false,
        };
        if let Err(e) = o.allocate_all() {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    /// The five slot arrays and the control block.
    fn allocate_all(&mut self) -> Result<()> {
        let (c, n_slots) = (self.context, self.n_slots);
        for b in &mut self.slots {
            *b = Some(c.allocate(n_slots * 4)?);
        }
        self.ctl = Some(c.allocate(CTL_BYTES)?);
        Ok(())
    }
    pub(crate) fn bytes(&self) -> usize {
        self.slots.iter().flatten().map(DeviceBuffer::len).sum::<usize>()
            + self.ctl.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub(crate) fn validate(&self) -> Result<()> {
        if self.failed || self.context.is_poisoned() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for b in &self.slots {
            checked(self.context, b.as_ref().ok_or(Error::ContextPoisoned)?, self.n_slots * 4)?;
        }
        checked(self.context, self.ctl.as_ref().ok_or(Error::ContextPoisoned)?, CTL_BYTES)?;
        Ok(())
    }
    /// The seven resolver device addresses in the order `leleka_qsa_resolve` takes them
    /// (page table, slot block, slot stamp, slot ref, ctl, miss block, miss slot), for the
    /// captured verifier window; the miss copy kernel takes entries 4..7.
    pub(crate) fn window_addresses(&self, table: u64) -> Result<[u64; 7]> {
        self.validate()?;
        let slot =
            |i: usize| checked(self.context, self.slots[i].as_ref().ok_or(Error::ContextPoisoned)?, self.n_slots * 4);
        let ctl = checked(self.context, self.ctl.as_ref().ok_or(Error::ContextPoisoned)?, CTL_BYTES)?;
        Ok([table, slot(0)?, slot(1)?, slot(2)?, ctl, slot(3)?, slot(4)?])
    }
    /// The device address of slot array `i`, checked for its exact size.
    fn slot_address(&self, i: usize) -> Result<u64> {
        checked(self.context, self.slots[i].as_ref().ok_or(Error::ContextPoisoned)?, self.n_slots * 4)
    }
    /// The device address of the control block, checked for its exact size.
    fn ctl_address(&self) -> Result<u64> {
        checked(self.context, self.ctl.as_ref().ok_or(Error::ContextPoisoned)?, CTL_BYTES)
    }
    fn addresses(&self, table: u64) -> Result<Vec<Arg>> {
        self.validate()?;
        let mut v = Vec::new();
        v.try_reserve_exact(7).map_err(|_| Error::HostAllocation)?;
        v.push(Arg::U64(table));
        for i in 0..3 {
            v.push(Arg::U64(self.slot_address(i)?));
        }
        v.push(Arg::U64(self.ctl_address()?));
        for i in 3..5 {
            v.push(Arg::U64(self.slot_address(i)?));
        }
        Ok(v)
    }
    /// Runs kernel `i` of the resolver module on the workspace stream; any failure marks the owners failed.
    fn run(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        i: usize,
        geometry: LaunchGeometry,
        mut a: Arguments,
    ) -> Result<()> {
        self.validate()?;
        w.validate_context(self.context)?;
        let g = self.context.enter()?;
        let op = self.launch_synced(w, (i, geometry), &mut a);
        let sync = w.blas()?.synchronize();
        let pop = g.finish();
        self.settle_run(w, a, (&op, &sync, &pop));
        combine(combine(op, sync), pop)
    }
    /// Drains the stream, then launches kernel `i`.
    fn launch_synced(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        (i, geometry): (usize, LaunchGeometry),
        a: &mut Arguments,
    ) -> Result<()> {
        self.context.driver.api.synchronize().and_then(|()| {
            self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(i, geometry, w.blas()?.stream(), a)
        })
    }
    /// Keeps the arguments alive when the stream or context state is unknown and marks the owners failed on any error.
    fn settle_run(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        a: Arguments,
        (op, sync, pop): (&Result<()>, &Result<()>, &Result<()>),
    ) {
        if sync.is_err() || pop.is_err() {
            std::mem::forget(a);
        }
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
            w.mark_failed();
        }
    }
    /// The owner's resident page count.
    pub(crate) fn n_slots(&self) -> usize {
        self.n_slots
    }
    pub(crate) fn reset(&mut self, w: &mut NativeBatchWorkspace<'ctx>, table: u64) -> Result<()> {
        let mut values = self.addresses(table)?;
        let pages = crate::serving_context::geometry().pages();
        values.push(Arg::I64(pages as i64));
        values.push(Arg::I64(self.n_slots as i64));
        let a = Arguments::new(values)?;
        self.run(w, 0, LaunchGeometry::new([128, 1, 1], 256, 0), a)?;
        self.epoch = 0;
        Ok(())
    }
    /// The miss-copy kernel arguments: control block, the two newest slot arrays, then the host and resident pools.
    fn copy_arguments(&self, host: [u64; 4], resident: [u64; 4]) -> Result<Vec<Arg>> {
        let mut copy = Vec::new();
        copy.try_reserve_exact(11).map_err(|_| Error::HostAllocation)?;
        copy.push(Arg::U64(self.ctl_address()?));
        for i in 3..5 {
            copy.push(Arg::U64(self.slot_address(i)?));
        }
        for x in host.into_iter().chain(resident) {
            copy.push(Arg::U64(x));
        }
        Ok(copy)
    }
    /// Guarded Q/IDs/steps must already be completed and shape-checked. The selections name whole
    /// 4-cell blocks plus the partial one, so one query touches at most `BLOCKS_PER_QUERY` blocks and
    /// T<=3 queries at most 1542 (`kv_stream_resolve`'s `n_q x (cap / page_size + 2)` bound), below the
    /// smallest window (5120 slots).
    pub(crate) fn resolve(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        table: u64,
        selection: SelectedRows,
        pools: PoolAddresses,
    ) -> Result<()> {
        let SelectedRows { ids, steps, row_count: t } = selection;
        let PoolAddresses { host, resident } = pools;
        if !(1..=3).contains(&t) || t * BLOCKS_PER_QUERY > self.n_slots {
            return Err(Error::InvalidQwenShape);
        }
        let epoch = self.epoch.checked_add(1).ok_or(Error::InvalidQwenShape)?;
        let (a, copy) = self.resolve_arguments(table, (ids, steps, t), (host, resident))?;
        self.run(w, 1, LaunchGeometry::new([1, 1, 1], 1024, 0), a)?;
        self.run(w, 2, LaunchGeometry::new([96, 1, 1], 128, 0), copy)?;
        self.epoch = epoch;
        Ok(())
    }
    /// The resolve and miss-copy kernel arguments; every ABI allocation happens before the first table mutation.
    fn resolve_arguments(
        &self,
        table: u64,
        (ids, steps, t): (u64, u64, usize),
        (host, resident): ([u64; 4], [u64; 4]),
    ) -> Result<(Arguments, Arguments)> {
        let mut a = self.addresses(table)?;
        a.try_reserve_exact(4).map_err(|_| Error::HostAllocation)?;
        a.extend([Arg::U64(ids), Arg::U64(steps), Arg::I32(t as i32), Arg::I64(self.n_slots as i64)]);
        let copy = self.copy_arguments(host, resident)?;
        let a = Arguments::new(a)?;
        let copy = Arguments::new(copy)?;
        Ok((a, copy))
    }
    /// `kv_stream_counters`: a synchronous read of the control block (debug and end-of-request summary).
    pub(crate) fn counters(&self) -> Result<KvStreamCounters> {
        self.validate()?;
        let c = self.ctl.as_ref().ok_or(Error::ContextPoisoned)?.copy_to_owned(CTL_BYTES)?;
        let word = |i: usize| i32::from_le_bytes([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]]);
        let wide = |i: usize| u64::from_le_bytes(c[4 * i..4 * i + 8].try_into().expect("8 bytes"));
        Ok(KvStreamCounters { misses: wide(4), lookups: wide(6), calls: wide(8), overflow: word(3) != 0 })
    }
    pub(crate) fn reject_alias(&self, b: &DeviceBuffer<'_>) -> Result<()> {
        for own in self.slots.iter().flatten().chain(self.ctl.iter()) {
            if own.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                own.bytes,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    pub(crate) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut r = Ok(());
        if let Some(m) = self.module.take() {
            if self.context.is_poisoned() {
                std::mem::forget(m);
                r = Err(Error::ContextPoisoned);
            } else {
                match self.context.enter() {
                    Ok(g) => r = combine(m.close(), g.finish()),
                    Err(e) => {
                        std::mem::forget(m);
                        r = Err(e);
                    }
                }
            }
        }
        for b in &mut self.slots {
            if let Some(b) = b.take() {
                r = combine(r, b.release());
            }
        }
        if let Some(b) = self.ctl.take() {
            r = combine(r, b.release());
        }
        r
    }
}
impl Drop for Resolver<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

impl Resolver<'_> {
    pub(crate) fn reject_original_span(&self, h: crate::ffi::BufferHandle, n: usize) -> Result<()> {
        for b in self.slots.iter().flatten().chain(self.ctl.iter()) {
            if h.overlaps(n, b.handle.ok_or(Error::ContextPoisoned)?, b.len()) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
}
