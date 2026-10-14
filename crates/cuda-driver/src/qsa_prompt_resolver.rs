//! Literal Original clock state and mapped-host miss copy. No selectable policy or public address.
use crate::qsa_prompt_attention_ffi::{Arg, Arguments, Module};
use crate::qsa_prompt_kv::checked;
use crate::{Context, DeviceBuffer, Error, NativeBatchWorkspace, Result, combine};
pub(crate) const MAP_BYTES: usize = 163904; // five8192*i32 owners +16i32 ctl
/// Page-table entries `leleka_qsa_stream_reset` clears in the committed PTX (`262144 / 4`).
const FROZEN_RESET_BLOCKS: usize = 65536;
const RESOLVER_PTX: &str = include_str!("qsa_prompt_resolver.ptx");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResetAbi {
    /// Seven parameters, the page count baked in the kernel.
    Frozen,
    /// Regenerated PTX: an eighth `n_blocks` parameter.
    Extended,
}

/// Inspect the embedded PTX once; anything but the frozen or the extended list is refused.
fn reset_abi() -> Result<ResetAbi> {
    use leleka_context::ptx_abi::{AbiState, abi_state};
    static ABI: std::sync::OnceLock<Result<ResetAbi>> = std::sync::OnceLock::new();
    ABI.get_or_init(
        || match abi_state(RESOLVER_PTX, "leleka_qsa_stream_reset", 7, 1) {
            AbiState::Frozen => Ok(ResetAbi::Frozen),
            AbiState::Extended => Ok(ResetAbi::Extended),
            AbiState::Unknown => Err(Error::UnsupportedQwenOperation),
        },
    )
    .clone()
}
pub(crate) struct Resolver<'ctx> {
    context: &'ctx Context<'ctx>,
    slots: [Option<DeviceBuffer<'ctx>>; 5],
    ctl: Option<DeviceBuffer<'ctx>>,
    module: Option<Module>,
    epoch: i32,
    failed: bool,
}
impl<'ctx> Resolver<'ctx> {
    pub(crate) fn new(c: &'ctx Context<'ctx>) -> Result<Self> {
        let g = c.enter()?;
        let load = Module::load(
            include_bytes!("qsa_prompt_resolver.ptx"),
            &[
                c"leleka_qsa_stream_reset",
                c"leleka_qsa_resolve",
                c"leleka_qsa_miss_copy",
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
        let mut o = Self {
            context: c,
            slots: [None, None, None, None, None],
            ctl: None,
            module: Some(module),
            epoch: 0,
            failed: false,
        };
        let r = (|| {
            for b in &mut o.slots {
                *b = Some(c.allocate(32768)?);
            }
            o.ctl = Some(c.allocate(64)?);
            Ok(())
        })();
        if let Err(e) = r {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    pub(crate) fn bytes(&self) -> usize {
        self.slots
            .iter()
            .flatten()
            .map(DeviceBuffer::len)
            .sum::<usize>()
            + self.ctl.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub(crate) fn validate(&self) -> Result<()> {
        if self.failed || self.context.is_poisoned() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for b in &self.slots {
            checked(
                self.context,
                b.as_ref().ok_or(Error::ContextPoisoned)?,
                32768,
            )?;
        }
        checked(
            self.context,
            self.ctl.as_ref().ok_or(Error::ContextPoisoned)?,
            64,
        )?;
        Ok(())
    }
    /// The seven resolver device addresses in the order `leleka_qsa_resolve` takes them
    /// (page table, slot block, slot stamp, slot ref, ctl, miss block, miss slot), for the
    /// captured verifier window; the miss copy kernel takes entries 4..7.
    pub(crate) fn window_addresses(&self, table: u64) -> Result<[u64; 7]> {
        self.validate()?;
        let slot = |i: usize| checked(self.context, self.slots[i].as_ref().ok_or(Error::ContextPoisoned)?, 32768);
        let ctl = checked(self.context, self.ctl.as_ref().ok_or(Error::ContextPoisoned)?, 64)?;
        Ok([table, slot(0)?, slot(1)?, slot(2)?, ctl, slot(3)?, slot(4)?])
    }
    fn addresses(&self, table: u64) -> Result<Vec<Arg>> {
        self.validate()?;
        let mut v = Vec::new();
        v.try_reserve_exact(7).map_err(|_| Error::HostAllocation)?;
        v.push(Arg::U64(table));
        for i in 0..3 {
            v.push(Arg::U64(checked(
                self.context,
                self.slots[i].as_ref().ok_or(Error::ContextPoisoned)?,
                32768,
            )?));
        }
        v.push(Arg::U64(checked(
            self.context,
            self.ctl.as_ref().ok_or(Error::ContextPoisoned)?,
            64,
        )?));
        for i in 3..5 {
            v.push(Arg::U64(checked(
                self.context,
                self.slots[i].as_ref().ok_or(Error::ContextPoisoned)?,
                32768,
            )?));
        }
        Ok(v)
    }
    fn run(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        i: usize,
        grid: [u32; 3],
        block: u32,
        mut a: Arguments,
    ) -> Result<()> {
        self.validate()?;
        w.validate_context(self.context)?;
        let g = self.context.enter()?;
        let op = self.context.driver.api.synchronize().and_then(|()| {
            self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                i,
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
    pub(crate) fn reset(&mut self, w: &mut NativeBatchWorkspace<'ctx>, table: u64) -> Result<()> {
        let mut values = self.addresses(table)?;
        let pages = crate::serving_context::geometry().pages();
        match reset_abi()? {
            // The committed PTX bakes 65536 page-table entries (the trained 262144 cells).
            ResetAbi::Frozen if pages > FROZEN_RESET_BLOCKS => {
                return Err(Error::UnsupportedQwenOperation);
            }
            ResetAbi::Frozen => {}
            ResetAbi::Extended => values.push(Arg::I64(pages as i64)),
        }
        let a = Arguments::new(values)?;
        self.run(w, 0, [128, 1, 1], 256, a)?;
        self.epoch = 0;
        Ok(())
    }
    /// Guarded Q/IDs/steps must already be completed and shape-checked. T<=3 bounds
    /// distinct miss count by3*2051 (<8192), even without exploiting sorted page overlap.
    pub(crate) fn resolve(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        table: u64,
        ids: u64,
        steps: u64,
        t: usize,
        host: [u64; 4],
        resident: [u64; 4],
    ) -> Result<()> {
        if !(1..=3).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let epoch = self.epoch.checked_add(1).ok_or(Error::InvalidQwenShape)?;
        let mut a = self.addresses(table)?;
        a.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
        a.extend([Arg::U64(ids), Arg::U64(steps), Arg::I32(t as i32)]);
        let mut copy = Vec::new();
        copy.try_reserve_exact(11)
            .map_err(|_| Error::HostAllocation)?;
        copy.push(Arg::U64(checked(
            self.context,
            self.ctl.as_ref().ok_or(Error::ContextPoisoned)?,
            64,
        )?));
        for i in 3..5 {
            copy.push(Arg::U64(checked(
                self.context,
                self.slots[i].as_ref().ok_or(Error::ContextPoisoned)?,
                32768,
            )?));
        }
        for x in host.into_iter().chain(resident) {
            copy.push(Arg::U64(x));
        }
        let a = Arguments::new(a)?;
        let copy = Arguments::new(copy)?; // all ABI allocations before first table mutation
        self.run(w, 1, [1, 1, 1], 1024, a)?;
        self.run(w, 2, [96, 1, 1], 128, copy)?;
        self.epoch = epoch;
        Ok(())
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

impl Resolver<'_>{
    pub(crate) fn reject_original_span(&self,h:crate::ffi::BufferHandle,n:usize)->Result<()>{
        for b in self.slots.iter().flatten().chain(self.ctl.iter()){
            if h.overlaps(n,b.handle.ok_or(Error::ContextPoisoned)?,b.len()){return Err(Error::OutputAliasesInput)}
        }Ok(())
    }
}
