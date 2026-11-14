//! Transport of the stream-all producer: the command list, flag and status buffers, host and device budget checks,
//! enqueue onto the GPU stream and copy-back of statuses; Drop of Transport and Producer release them.

use super::{
    Api, COMMAND_CAP, Command, Context, DeviceBuffer, Error, OriginalGpuStream, Producer, Result, Transport, combine,
    ffi,
};

impl<'ctx> Transport<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>, groups: usize, host_allowance: usize) -> Result<Self> {
        if !(1..=32).contains(&groups) || context.is_poisoned() {
            return Err(Error::InvalidProjectionShape);
        }
        let mut owner = Self {
            context,
            api: None,
            commands: Vec::new(),
            status: None,
            flags: Vec::new(),
            submitted: false,
            drained: false,
        };
        owner.reserve_host(groups)?;
        owner.check_host_budget(host_allowance)?;
        Self::check_device_budget(context, groups)?;
        owner.api = Some(Api::load()?);
        owner.status = Some(context.allocate(groups * 16)?);
        Ok(owner)
    }
    fn reserve_host(&mut self, groups: usize) -> Result<()> {
        self.commands.try_reserve_exact(COMMAND_CAP).map_err(|_| Error::HostAllocation)?;
        self.flags.try_reserve_exact(groups * 16).map_err(|_| Error::HostAllocation)?;
        self.flags.resize(groups * 16, 0);
        Ok(())
    }
    fn check_host_budget(&self, host_allowance: usize) -> Result<()> {
        let metadata = self
            .commands
            .capacity()
            .checked_mul(std::mem::size_of::<Command>() + 512)
            .and_then(|n| n.checked_add(self.flags.capacity() + std::mem::size_of::<Self>() + 1024))
            .ok_or(Error::BudgetExceeded)?;
        if self.commands.capacity() > COMMAND_CAP || metadata > host_allowance || metadata > 16 << 20 {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    fn check_device_budget(context: &Context<'ctx>, groups: usize) -> Result<()> {
        let required = (groups * 16).checked_add(128 << 20).ok_or(Error::BudgetExceeded)?;
        if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    pub(super) fn flag(&self, group: usize, stage: usize) -> Result<ffi::BufferHandle> {
        if stage >= 4 {
            return Err(Error::InvalidProjectionShape);
        }
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(
            b.bytes,
            group.checked_mul(16).and_then(|n| n.checked_add(stage * 4)).ok_or(Error::InvalidSize)?,
            4,
        )
    }
    pub(super) fn enqueue(&mut self, command: Command, stream: &mut OriginalGpuStream<'_>) -> Result<()> {
        stream.validate_context(self.context)?;
        if self.context.is_poisoned() || self.commands.len() >= COMMAND_CAP {
            return Err(Error::ContextPoisoned);
        }
        self.commands.push(command);
        self.submitted = true;
        self.drained = false;
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let command = self.commands.last_mut().ok_or(Error::ContextPoisoned)?;
        stream.with_enqueue(|s| api.enqueue(command, s))
    }
    pub(super) fn statuses(&mut self, stream: &mut OriginalGpuStream<'_>) -> Result<&[u8]> {
        stream.validate_context(self.context)?;
        let wait = stream.synchronize();
        self.drained = wait.is_ok();
        wait?;
        self.copy_flags()?;
        Ok(&self.flags)
    }
    fn copy_flags(&mut self) -> Result<()> {
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter().inspect_err(|_| {
            self.context.poison();
            self.context.retain_driver();
        })?;
        let copy = self.context.driver.api.copy_to(b.handle.ok_or(Error::ContextPoisoned)?, &mut self.flags);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        if sync.is_err() || pop.is_err() {
            self.drained = false;
        }
        combine(combine(copy, sync), pop)
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        if self.submitted && !self.drained || self.context.is_poisoned() {
            self.context.poison();
            self.context.retain_driver();
            std::mem::forget(std::mem::take(&mut self.commands));
            std::mem::forget(std::mem::take(&mut self.flags));
            if let Some(v) = self.api.take() {
                std::mem::forget(v);
            }
            if let Some(v) = self.status.take() {
                std::mem::forget(v);
            }
            return Err(Error::ContextPoisoned);
        }
        self.commands.clear();
        self.api.take();
        self.status.take().map_or(Ok(()), DeviceBuffer::release)
    }
}
impl Drop for Transport<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl Drop for Producer<'_, '_, '_> {
    fn drop(&mut self) {
        if self.transport.submitted && !self.transport.drained || self.transport.context.is_poisoned() {
            let workspace = &mut *self.layer.workspace;
            workspace.failed = true;
            workspace.functions = None;
            workspace.context.poison();
            workspace.context.retain_driver();
            std::mem::forget((workspace.original_group.take(), workspace.helper.take(), workspace.experiment.take()));
        }
    }
}
