//! Admission and execution of the original MTP int8 ring: pool and snapshot validation (overlap and mapped-alias
//! checks), launching command lists on the model stream, and settling their completion or poisoning.

use super::{
    Arg, Arguments, Command, DeviceBuffer, Error, LaunchDims, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_PINNED_HOST_BYTES,
    Module, MtpInt8Snapshot, MtpOriginalInt8, NativeBatchWorkspace, PAGE_BYTES, Pages, Rc, Result, STATUS_WORDS,
    Snapshot, abi, checked, combine, snapshot_memo,
};
use abi::LaunchShape;

impl<'ctx> MtpOriginalInt8<'ctx> {
    pub(in super::super) fn validate(&self) -> Result<()> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        self.physical()?.validate_context(self.context)?;
        for i in 0..15 {
            self.validate_pool(i)?;
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    /// Whether the selected state provides pool `i` itself (so no ring-owned buffer exists for it).
    fn provided(&self, i: usize) -> Result<bool> {
        Ok(self.physical()?.selected.as_ref().is_some_and(|s| s.provides(i)))
    }
    fn validate_pool(&self, i: usize) -> Result<()> {
        if self.provided(i)? {
            return Ok(());
        }
        let b = self.buffer(i)?;
        checked(self.context, b, self.sizes[i])?;
        if let Some(s) = &self.physical()?.selected {
            s.reject_state_alias(b)?;
            s.reject_main_alias(b)?;
        }
        self.reject_earlier_overlap(i, b)
    }
    fn reject_earlier_overlap(&self, i: usize, b: &DeviceBuffer<'ctx>) -> Result<()> {
        for j in 0..i {
            if self.provided(j)? {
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
        self.reject_mapped_alias(addr, n)?;
        if let Some(s) = &self.physical()?.selected {
            s.reject_main_alias(b)?;
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        w.reject_alias(h, n)?;
        self.reject_own_overlap(h, n)?;
        Ok(addr)
    }
    /// The `n`-byte span at `h` must not overlap any ring-owned buffer.
    fn reject_own_overlap(&self, h: crate::ffi::BufferHandle, n: usize) -> Result<()> {
        for own in self.buffers()?.iter().flatten() {
            if h.overlaps(n, own.handle.ok_or(Error::ContextPoisoned)?, own.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    /// The `n`-byte external span at `addr` must stay clear of the pinned host mapping.
    fn reject_mapped_alias(&self, addr: u64, n: usize) -> Result<()> {
        if self.physical()?.mapped.try_borrow().map_err(|_| Error::InvalidQwenShape)?.is_some() {
            let mapped = self.mapped()?;
            let ma = mapped.address(0, MTP_ORIGINAL_PINNED_HOST_BYTES)?;
            if addr < ma + MTP_ORIGINAL_PINNED_HOST_BYTES as u64 && ma < addr + n as u64 {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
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
    /// Inputs may be produced on Original default stream. This confirmed dependency
    /// precedes the model-owned nonblocking stream, never a guessed ready flag.
    fn launch_commands(&self, modules: &[Option<Module>; 3], stream: usize, commands: &mut [Command]) -> Result<()> {
        let mut op = self.context.driver.api.synchronize();
        if op.is_ok() {
            for command in commands {
                let result = match command {
                    Command::Kernel { asset, index, grid, block, args } => {
                        let shape = LaunchShape::new(*grid, *block, 0);
                        modules[*asset]
                            .as_ref()
                            .map_or(Err(Error::ContextPoisoned), |m| m.launch(*index, shape, stream, args))
                    }
                    Command::Copy { dst, src, bytes } => {
                        modules[1].as_ref().map_or(Err(Error::ContextPoisoned), |m| m.copy(*dst, *src, *bytes, stream))
                    }
                };
                if let Err(e) = result {
                    op = Err(e);
                    break;
                }
            }
        }
        op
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
        let op = self.launch_commands(modules, stream, &mut commands);
        let sync = blas.synchronize();
        let pop = g.finish();
        self.settle_execute(w, commands, [op, sync, pop])
    }
    /// An uncertain completion retains the commands' argument storage; any failure poisons the ring and workspace.
    fn settle_execute(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        commands: Vec<Command>,
        [op, sync, pop]: [Result<()>; 3],
    ) -> Result<()> {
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
        dims: LaunchDims,
        values: Vec<Arg>,
    ) -> Result<()> {
        let LaunchDims { grid, block } = dims;
        commands.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        commands.push(Command::Kernel { asset, index, grid, block, args: Arguments::new(values)? });
        Ok(())
    }
    pub(in super::super) fn finite(&self, commands: &mut Vec<Command>, a: u64, n: usize, status: usize) -> Result<()> {
        Self::push(
            commands,
            0,
            11,
            LaunchDims { grid: [64, 1, 1], block: [256, 1, 1] },
            vec![Arg::U64(a), Arg::I32(n as i32), Arg::U64(self.sub(10, status * 4, 4)?)],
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
