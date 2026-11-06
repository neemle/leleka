//! Original prompt KV staging uses actual cache-tail arena spans. Only the
//! fixed module/status/identity table are owned here; no second full KV bank.
use super::*;
pub struct OriginalQsaResidentTransport<'ctx> {
    context: &'ctx Context<'ctx>,
    table: Option<DeviceBuffer<'ctx>>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<Module>,
    transfer: Option<crate::qsa_prompt_index::resident_transfer::Transfer>,
    failed: bool,
    prefix: Option<([u64; 4], [u64; 4], usize)>,
}
impl<'ctx> Context<'ctx> {
    pub fn original_qsa_resident_transport(&'ctx self) -> Result<OriginalQsaResidentTransport<'ctx>> {
        OriginalQsaResidentTransport::new(self)
    }
}
impl<'ctx> OriginalQsaResidentTransport<'ctx> {
    pub fn device_bytes() -> usize {
        crate::serving_context::geometry().page_table_bytes() + 4
    }
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        admit(context, Self::device_bytes())?;
        let mut s =
            Self { context, table: None, status: None, module: None, transfer: None, failed: false, prefix: None };
        let r = (|| -> Result<()> {
            s.transfer = Some(crate::qsa_prompt_index::resident_transfer::Transfer::new()?);
            let g = context.enter().map_err(|e| {
                context.poison();
                context.retain_driver();
                e
            })?;
            let load = Module::load(
                include_bytes!("qsa_prompt_kv.ptx"),
                &[c"leleka_qsa_kv_guard", c"leleka_qsa_kv_append", c"leleka_qsa_kv_scale_guard"],
            );
            let pop = g.finish();
            if pop.is_err() {
                context.poison();
                context.retain_driver()
            }
            s.module = Some(load?);
            pop?;
            let mut table = context.allocate(crate::serving_context::geometry().page_table_bytes())?;
            table.copy_from(&bytes_i32((0..crate::serving_context::geometry().pages()).map(|p| p as i32))?)?;
            s.table = Some(table);
            s.status = Some(context.allocate(4)?);
            if context.memory_info()?.0 < RESERVE {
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
        self.table.as_ref().map_or(0, DeviceBuffer::len) + self.status.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(crate) fn validate(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.is_failed() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        checked(
            c,
            self.table.as_ref().ok_or(Error::ContextPoisoned)?,
            crate::serving_context::geometry().page_table_bytes(),
        )?;
        checked(c, self.status.as_ref().ok_or(Error::ContextPoisoned)?, 4)?;
        Ok(())
    }
    pub(crate) fn table(&self) -> Result<u64> {
        checked(
            self.context,
            self.table.as_ref().ok_or(Error::ContextPoisoned)?,
            crate::serving_context::geometry().page_table_bytes(),
        )
    }
    pub(crate) fn status(&mut self) -> Result<&mut DeviceBuffer<'ctx>> {
        self.status.as_mut().ok_or(Error::ContextPoisoned)
    }
    pub(crate) fn flags(&self) -> Result<u32> {
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?.copy_to_owned(4)?;
        Ok(u32::from_le_bytes(b.try_into().map_err(|_| Error::InvalidSize)?))
    }
    pub(crate) fn reject_span(&self, h: crate::ffi::BufferHandle, n: usize) -> Result<()> {
        for b in self.table.iter().chain(self.status.iter()) {
            if h.overlaps(n, b.handle.ok_or(Error::ContextPoisoned)?, b.len()) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    pub(crate) fn run(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        index: usize,
        grid: [u32; 3],
        block: u32,
        mut a: Arguments,
    ) -> Result<()> {
        self.validate(self.context)?;
        w.validate_context(self.context)?;
        let c = self.context;
        let g = c.enter().map_err(|e| {
            self.failed = true;
            w.mark_failed();
            c.poison();
            c.retain_driver();
            e
        })?;
        let op = c.driver.api.synchronize().and_then(|()| {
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
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            w.mark_failed();
            c.poison();
            c.retain_driver()
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget(a)
        }
        combine(combine(op, sync), pop)
    }

    fn prefix_ranges(
        &self,
        w: &mut NativeBatchWorkspace<'ctx>,
        host: [u64; 4],
        stage: [crate::ffi::BufferHandle; 4],
        pages: usize,
    ) -> Result<[(u64, u64, usize); 4]> {
        let mut ranges = [(0, 0, 0); 4];
        for i in 0..4 {
            let n = pages * [2048, 2048, 64, 64][i];
            stage[i].validate_projection_extent(n, 1)?;
            self.reject_span(stage[i], n)?;
            w.reject_alias(stage[i], n)?;
            ranges[i] = (host[i], stage[i].qwen_address(), n);
        }
        Ok(ranges)
    }
    /// `LELEKA_PREFILL_QSA_PREFETCH` (docs/upstream-port-plan.md, 256k prefill gap): the prior-KV prefix copy of a QSA layer starts on a side
    /// stream at the beginning of the layer, under its projections and indexer, instead of between the indexer and the attention.
    /// `1` on, `0` off; unset: `QSA_PREFETCH_DEFAULT`. A per-arm override wins.
    pub fn prefetch_enabled() -> bool {
        match PREFETCH_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
            0 => return false,
            1 => return true,
            _ => {}
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("LELEKA_PREFILL_QSA_PREFETCH").map_or(QSA_PREFETCH_DEFAULT, |v| v != "0"))
    }
    /// Start the prefix copy of the layer that is about to run (its stage spans and host mirror are known before the indexer runs). The
    /// layer's `copy_prefix` then only orders the compute stream after it. Falls back to nothing (the blocking copy runs later) when the
    /// driver cannot overlap or the switch is off.
    pub(crate) fn begin_prefix(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        host: [u64; 4],
        stage: [crate::ffi::BufferHandle; 4],
        pages: usize,
    ) -> Result<()> {
        self.validate(self.context)?;
        if pages > crate::serving_context::geometry().pages() {
            return Err(Error::InvalidQwenShape);
        }
        if let Some(t) = self.transfer.as_ref() {
            if t.is_pending() {
                t.cancel(self.context)?;
            }
        }
        self.prefix = None;
        if pages == 0 || !Self::prefetch_enabled() || !self.transfer.as_ref().is_some_and(|t| t.can_overlap()) {
            return Ok(());
        }
        let ranges = self.prefix_ranges(w, host, stage, pages)?;
        let result = self.transfer.as_ref().ok_or(Error::ContextPoisoned)?.begin(self.context, w, &ranges);
        if result.is_err() {
            self.failed = true
        } else {
            self.prefix = Some((
                host,
                [stage[0].qwen_address(), stage[1].qwen_address(), stage[2].qwen_address(), stage[3].qwen_address()],
                pages,
            ))
        }
        result
    }
    /// Abandon a started prefetch (host wait): nothing may reuse or free the stage under the copy.
    pub fn cancel_prefix(&mut self) -> Result<()> {
        self.prefix = None;
        match self.transfer.as_ref() {
            Some(t) => t.cancel(self.context),
            None => Ok(()),
        }
    }
    pub(crate) fn copy_prefix(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        host: [u64; 4],
        stage: [crate::ffi::BufferHandle; 4],
        pages: usize,
    ) -> Result<()> {
        self.validate(self.context)?;
        if pages > crate::serving_context::geometry().pages() {
            return Err(Error::InvalidQwenShape);
        }
        if pages == 0 {
            return Ok(());
        }
        let ranges = self.prefix_ranges(w, host, stage, pages)?;
        // a prefix started at the layer's beginning for exactly these ranges: order the compute stream after it
        if let Some((h, s, p)) = self.prefix.take() {
            if h == host
                && p == pages
                && s == [
                    stage[0].qwen_address(),
                    stage[1].qwen_address(),
                    stage[2].qwen_address(),
                    stage[3].qwen_address(),
                ]
            {
                let result = self.transfer.as_ref().ok_or(Error::ContextPoisoned)?.wait_pending(self.context, w);
                if result.is_err() {
                    self.failed = true
                }
                return result;
            }
            if let Some(t) = self.transfer.as_ref() {
                t.cancel(self.context)?;
            }
        }
        let result = self.transfer.as_ref().ok_or(Error::ContextPoisoned)?.copy(self.context, w, &ranges);
        if result.is_err() {
            self.failed = true
        }
        result
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut r = Ok(());
        if let Some(t) = self.transfer.take() {
            if !self.context.is_poisoned() {
                let _ = t.cancel(self.context);
            }
            if self.context.is_poisoned() {
                std::mem::forget(t);
                r = Err(Error::ContextPoisoned)
            } else {
                drop(t)
            }
        }
        if let Some(m) = self.module.take() {
            if self.context.is_poisoned() {
                std::mem::forget(m);
                r = Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(g) => {
                        let x = combine(m.close(), g.finish());
                        if x.is_err() {
                            self.context.poison();
                            self.context.retain_driver()
                        }
                        r = combine(r, x)
                    }
                    Err(e) => {
                        self.context.poison();
                        self.context.retain_driver();
                        std::mem::forget(m);
                        r = combine(r, Err(e))
                    }
                }
            }
        }
        for b in [self.status.take(), self.table.take()].into_iter().flatten() {
            if self.context.is_poisoned() {
                std::mem::forget(b);
                r = combine(r, Err(Error::ContextPoisoned))
            } else {
                r = combine(r, b.release())
            }
        }
        r
    }
}
/// Per-arm override of `LELEKA_PREFILL_QSA_PREFETCH` (-1: none, 0: off, 1: on).
static PREFETCH_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
pub fn set_qsa_prefetch_override(value: i8) {
    PREFETCH_OVERRIDE.store(value, std::sync::atomic::Ordering::Relaxed);
}
/// Default of `LELEKA_PREFILL_QSA_PREFETCH` (flipped after its gates).
const QSA_PREFETCH_DEFAULT: bool = true;
impl Drop for OriginalQsaResidentTransport<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
