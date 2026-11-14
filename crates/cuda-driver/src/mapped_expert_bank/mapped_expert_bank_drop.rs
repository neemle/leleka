//! Lifetime of an in-flight mapped expert copy: PendingMappedExpertCopy (event poll / wait, cleanup, leaking on
//! uncertain completion), its reusable scratch and completion owners, and the Drop of the bank that unregisters it.

use super::{
    Context, DeviceBuffer, Error, MappedExpertBank, MappedExpertCopyCompletion, MappedExpertCopyScratch,
    PendingMappedExpertCopy, Rc, ResidentExpertBankSpan, Result, api, combine, size_of,
};

impl Drop for MappedExpertBank<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl<'ctx> PendingMappedExpertCopy<'ctx> {
    pub fn destination_bytes(&self) -> usize {
        self.destinations.as_ref().map_or(0, |b| b.iter().map(DeviceBuffer::len).sum())
    }
    pub(super) fn new(
        bank: &Rc<MappedExpertBank<'ctx>>,
        spans: [ResidentExpertBankSpan; 3],
        destinations: [DeviceBuffer<'ctx>; 3],
        scratch: &mut MappedExpertCopyScratch<'ctx>,
    ) -> Self {
        Self {
            bank: Some(Rc::clone(bank)),
            spans: Some(spans),
            destinations: Some(destinations),
            tables: std::mem::take(&mut scratch.tables),
            arguments: std::mem::take(&mut scratch.arguments),
            stream: None,
            event: None,
            attempted: false,
            recorded: false,
            complete: false,
        }
    }
    pub(super) fn observe(&mut self, wait: bool) -> Result<bool> {
        if self.complete {
            return Ok(true);
        }
        let bank = Rc::clone(self.bank.as_ref().ok_or(Error::ContextPoisoned)?);
        if !self.recorded || bank.context.is_poisoned() {
            self.retain_uncertain();
            return Err(Error::ContextPoisoned);
        }
        let guard = match bank.context.enter() {
            Ok(guard) => guard,
            Err(primary) => {
                self.retain_uncertain();
                return Err(primary);
            }
        };
        let api = bank.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let result = if wait {
            api.wait(self.event.ok_or(Error::ContextPoisoned)?).map(|()| true)
        } else {
            api.query(self.event.ok_or(Error::ContextPoisoned)?)
        };
        self.settle_observation(combine(result, guard.finish()))
    }
    fn settle_observation(&mut self, observed: Result<bool>) -> Result<bool> {
        match observed {
            Ok(true) => {
                self.complete = true;
                Ok(true)
            }
            Ok(false) => Ok(false),
            Err(primary) => {
                self.retain_uncertain();
                Err(primary)
            }
        }
    }
    pub(super) fn cleanup(&mut self) -> Result<()> {
        if self.attempted && !self.complete {
            self.observe(true)?;
        }
        let Some(bank) = self.bank.as_ref().map(Rc::clone) else {
            return Ok(());
        };
        let guard = match bank.context.enter() {
            Ok(guard) => guard,
            Err(primary) => {
                self.retain_uncertain();
                return Err(primary);
            }
        };
        let api = bank.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let destroyed = self.destroy_stream_and_event(api);
        let result = combine(destroyed, guard.finish());
        if result.is_err() {
            self.retain_uncertain();
            return result;
        }
        self.release_tables(result)
    }
    fn destroy_stream_and_event(&mut self, api: &api::MappedApi) -> Result<()> {
        let mut result = Ok(());
        if let Some(event) = self.event.take() {
            result = combine(result, api.destroy_event(event));
        }
        if let Some(stream) = self.stream.take() {
            result = combine(result, api.destroy_stream(stream));
        }
        result
    }
    fn release_tables(&mut self, mut result: Result<()>) -> Result<()> {
        for buffer in std::mem::take(&mut self.tables) {
            result = combine(result, buffer.release());
        }
        if result.is_err() {
            self.retain_uncertain();
        }
        result
    }
    pub(super) fn retain_uncertain(&mut self) {
        if let Some(bank) = self.bank.take() {
            bank.context.poisoned.set(true);
            std::mem::forget(bank);
        }
        if let Some(spans) = self.spans.take() {
            std::mem::forget(spans);
        }
        if let Some(destinations) = self.destinations.take() {
            std::mem::forget(destinations);
        }
        std::mem::forget(std::mem::take(&mut self.tables));
        std::mem::forget(std::mem::take(&mut self.arguments));
        self.stream = None;
        self.event = None;
        self.attempted = false;
    }
    pub fn wait(mut self) -> Result<MappedExpertCopyCompletion<'ctx>> {
        self.observe(true)?;
        let tables = std::mem::take(&mut self.tables);
        let arguments = std::mem::take(&mut self.arguments);
        // Event/stream cleanup is complete before usable destination exposure.
        // Keep fixed table owners for the same actual slot's next invocation.
        if let Err(primary) = self.cleanup() {
            if self.bank.as_ref().is_none_or(|b| b.context.is_poisoned()) {
                std::mem::forget(tables);
                std::mem::forget(arguments);
            }
            return Err(primary);
        }
        let bank = self.bank.as_ref().ok_or(Error::ContextPoisoned)?;
        let scratch = MappedExpertCopyScratch { context: bank.context, tables, arguments };
        drop(self.spans.take());
        Ok(MappedExpertCopyCompletion {
            destinations: self.destinations.take().ok_or(Error::ContextPoisoned)?,
            scratch,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.cleanup()?;
        let mut result = Ok(());
        if let Some(destinations) = self.destinations.take() {
            for buffer in destinations {
                result = combine(result, buffer.release());
            }
        }
        drop(self.spans.take());
        result
    }
}
impl Drop for PendingMappedExpertCopy<'_> {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}
impl Context<'_> {
    pub fn mapped_expert_copy_scratch<'ctx>(&'ctx self) -> Result<MappedExpertCopyScratch<'ctx>> {
        let mut tables = Vec::new();
        tables.try_reserve_exact(6).map_err(|_| Error::HostAllocation)?;
        let mut arguments = Vec::new();
        arguments.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
        arguments.resize(3, api::MappedCopyArguments::default());
        for _ in 0..3 {
            tables.push(self.allocate(8)?);
            tables.push(self.allocate(4)?);
        }
        Ok(MappedExpertCopyScratch { context: self, tables, arguments })
    }
}
impl MappedExpertCopyScratch<'_> {
    pub fn allocated_bytes(&self) -> usize {
        self.tables.iter().map(DeviceBuffer::len).sum()
    }
    pub fn metadata_bytes(&self) -> usize {
        size_of::<Self>()
            + self.tables.capacity() * size_of::<DeviceBuffer<'_>>()
            + self.arguments.capacity() * size_of::<api::MappedCopyArguments>()
    }
    pub fn close(mut self) -> Result<()> {
        let mut result = Ok(());
        for table in std::mem::take(&mut self.tables) {
            result = combine(result, table.release());
        }
        result
    }
}
impl<'ctx> MappedExpertCopyCompletion<'ctx> {
    pub fn into_parts(self) -> ([DeviceBuffer<'ctx>; 3], MappedExpertCopyScratch<'ctx>) {
        (self.destinations, self.scratch)
    }
}

/// Whether `[start, start + len)` lies inside one of `ranges` (sorted by start, not overlapping).
pub(super) fn range_covered(ranges: &[(usize, usize)], start: usize, len: usize) -> bool {
    let after = ranges.partition_point(|&(a, _)| a <= start);
    after > 0 && start + len <= ranges[after - 1].0 + ranges[after - 1].1
}
