//! Moved out of the parent module by STRA-338: impl MtpOriginalInt8 (2).

#[allow(unused_imports)]
use super::*;


impl<'ctx> MtpOriginalInt8<'ctx> {
    pub(in super::super) fn validate(&self) -> Result<()> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        self.physical()?.validate_context(self.context)?;
        for i in 0..15 {
            if self
                .physical()?
                .selected
                .as_ref()
                .is_some_and(|s| s.provides(i))
            {
                continue;
            }
            let b = self.buffer(i)?;
            checked(self.context, b, self.sizes[i])?;
            if let Some(s) = &self.physical()?.selected {
                s.reject_state_alias(b)?;
                s.reject_main_alias(b)?;
            }
            for j in 0..i {
                if self
                    .physical()?
                    .selected
                    .as_ref()
                    .is_some_and(|s| s.provides(j))
                {
                    continue;
                }
                let other = self.buffer(j)?;
                if b.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                    b.bytes,
                    other.handle.ok_or(Error::ContextPoisoned)?,
                    other.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    pub(in super::super) fn external(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        b: &DeviceBuffer<'_>,
        n: usize,
    ) -> Result<u64> {
        let addr = checked(self.context, b, n)?;
        self.reject_state_alias(b)?;
        if self
            .physical()?
            .mapped
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .is_some()
        {
            let mapped = self.mapped()?;
            let ma = mapped.address(0, MTP_ORIGINAL_PINNED_HOST_BYTES)?;
            if addr < ma + MTP_ORIGINAL_PINNED_HOST_BYTES as u64 && ma < addr + n as u64 {
                return Err(Error::OutputAliasesInput);
            }
        }
        if let Some(s) = &self.physical()?.selected {
            s.reject_main_alias(b)?;
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        w.reject_alias(h, n)?;
        for own in self.buffers()?.iter().flatten() {
            if h.overlaps(n, own.handle.ok_or(Error::ContextPoisoned)?, own.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(addr)
    }
    pub fn empty_snapshot(&self) -> Result<MtpInt8Snapshot> {
        self.validate()?;
        Ok(MtpInt8Snapshot(Rc::new(Snapshot {
            origin: self.origin.clone(),
            pages: Pages::empty(),
            end: 0,
            checked: std::cell::Cell::new(true),
        })))
    }
    pub fn validate_snapshot(&self, s: &MtpInt8Snapshot) -> Result<()> {
        self.validate()?;
        if !Rc::ptr_eq(&self.origin, &s.0.origin)
            || s.0.end > MTP_ORIGINAL_MAX_CELLS
            || s.0.pages.len() < s.0.end.div_ceil(4)
        {
            return Err(Error::InvalidQwenShape);
        }
        if s.0.checked.get() && snapshot_memo() {
            return Ok(());
        }
        for p in s.0.pages.iter().take(s.0.end.div_ceil(4)) {
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                if p.runs[i].len() != n {
                    return Err(Error::InvalidSize);
                }
            }
        }
        s.0.checked.set(true);
        Ok(())
    }
    pub(in super::super) fn poison(&mut self) {
        self.failed = true;
        self.current = None;
        if let Some(p) = &self.physical {
            p.failed.set(true);
        }
        self.context.poison();
        self.context.retain_driver();
    }
    pub(in super::super) fn execute(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        mut commands: Vec<Command>,
    ) -> Result<()> {
        self.validate()?;
        w.validate_context(self.context)?;
        let blas = w.blas()?;
        let stream = blas.stream();
        let modules = &self.physical()?.modules;
        let g = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                self.poison();
                w.mark_failed();
                return Err(e);
            }
        };
        // Inputs may be produced on Original default stream. This confirmed dependency
        // precedes the model-owned nonblocking stream, never a guessed ready flag.
        let mut op = self.context.driver.api.synchronize();
        if op.is_ok() {
            for command in &mut commands {
                let result = match command {
                    Command::Kernel {
                        asset,
                        index,
                        grid,
                        block,
                        args,
                    } => modules[*asset]
                        .as_ref()
                        .map_or(Err(Error::ContextPoisoned), |m| {
                            m.launch(*index, *grid, *block, 0, stream, args)
                        }),
                    Command::Copy { dst, src, bytes } => modules[1]
                        .as_ref()
                        .map_or(Err(Error::ContextPoisoned), |m| {
                            m.copy(*dst, *src, *bytes, stream)
                        }),
                };
                if let Err(e) = result {
                    op = Err(e);
                    break;
                }
            }
        }
        let sync = blas.synchronize();
        let pop = g.finish();
        let uncertain = sync.is_err() || pop.is_err();
        if uncertain {
            std::mem::forget(commands);
        }
        if op.is_err() || uncertain {
            self.poison();
            w.mark_failed();
        }
        combine(combine(op, sync), pop)
    }
    pub(in super::super) fn push(
        commands: &mut Vec<Command>,
        asset: usize,
        index: usize,
        grid: [u32; 3],
        block: [u32; 3],
        values: Vec<Arg>,
    ) -> Result<()> {
        commands.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        commands.push(Command::Kernel {
            asset,
            index,
            grid,
            block,
            args: Arguments::new(values)?,
        });
        Ok(())
    }
    pub(in super::super) fn finite(&self, commands: &mut Vec<Command>, a: u64, n: usize, status: usize) -> Result<()> {
        Self::push(
            commands,
            0,
            11,
            [64, 1, 1],
            [256, 1, 1],
            vec![
                Arg::U64(a),
                Arg::I32(n as i32),
                Arg::U64(self.sub(10, status * 4, 4)?),
            ],
        )
    }
    pub(in super::super) fn flags(&mut self) -> Result<[u32; STATUS_WORDS]> {
        let b = self.buffer(10)?.copy_to_owned(STATUS_WORDS * 4)?;
        let mut s = [0; STATUS_WORDS];
        for (i, v) in b.chunks_exact(4).enumerate() {
            s[i] = u32::from_le_bytes(v.try_into().map_err(|_| Error::InvalidSize)?);
            if s[i] > 1 {
                self.poison();
                return Err(Error::InvalidDriverValue("MTP finite flags"));
            }
        }
        Ok(s)
    }
}
