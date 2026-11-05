//! Moved out of the parent module by STRA-338: impl Drop_for_QsaPromptKv, impl QsaPromptStage, impl Drop_for_QsaPromptStage, fn read_range.

#[allow(unused_imports)]
use super::*;

impl Drop for QsaPromptKv<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl<'ctx> QsaPromptStage<'ctx> {
    pub(super) fn new(c: &'ctx Context<'ctx>) -> Result<Self> {
        admit(
            c,
            geometry()
                .stage_bytes()
                .map_err(|_| Error::BudgetExceeded)?,
        )?;
        let g = c.enter()?;
        let load = Module::load(
            include_bytes!("../qsa_prompt_kv.ptx"),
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
    pub(super) fn flags(&self) -> Result<u32> {
        let b = self
            .status
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .copy_to_owned(4)?;
        Ok(u32::from_le_bytes(
            b.try_into().map_err(|_| Error::InvalidSize)?,
        ))
    }
    pub(super) fn run(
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
    pub(super) fn close_inner(&mut self) -> Result<()> {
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
