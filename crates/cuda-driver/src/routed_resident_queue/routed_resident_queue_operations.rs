//! The operations on `RoutedResidentQueue`: handles and owner checks, `compose`, `close` and release, and the
//! allocated-bytes and failed queries.
//! Apart from `routed_resident_queue.rs`, which holds the types and fields.

#[allow(unused_imports)]
use super::compose_phases::{ComposeHostBuffers, compose_operations, zeroed_staging};
use super::{
    DeviceBuffer, Error, Q8, Rc, Result, RoutedGateUpQ8, RoutedResidentCompletion, RoutedResidentOutputs,
    RoutedResidentQueue, RoutedResidentWeights, STATUS, TABLE, combine, ffi,
};

impl<'ctx> RoutedResidentQueue<'ctx> {
    pub fn allocated_bytes(&self) -> usize {
        [&self.table, &self.q8, &self.status].into_iter().filter_map(Option::as_ref).map(DeviceBuffer::len).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(super) fn handles(&self) -> Result<[ffi::BufferHandle; 3]> {
        if self.is_failed() || self.context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let mut out: [Option<ffi::BufferHandle>; 3] = [None; 3];
        for (i, (buffer, size, align)) in
            [(&self.table, TABLE, 8), (&self.q8, Q8, 4), (&self.status, STATUS, 4)].into_iter().enumerate()
        {
            out[i] = Some(self.checked_owner(buffer, (size, align), &out[..i])?);
        }
        Ok(out.map(|h| h.expect("three validated whole owners")))
    }
    /// A whole internal owner of this context with exactly `size` bytes, overlapping no earlier owner.
    fn checked_owner(
        &self,
        buffer: &Option<DeviceBuffer<'ctx>>,
        (size, align): (usize, u64),
        prior: &[Option<ffi::BufferHandle>],
    ) -> Result<ffi::BufferHandle> {
        let buffer = buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(buffer.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != size {
            return Err(Error::InvalidProjectionShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(size, align)?;
        for (j, prior) in prior.iter().enumerate() {
            let bytes = [TABLE, Q8, STATUS][j];
            if handle.overlaps(size, prior.ok_or(Error::ContextPoisoned)?, bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(handle)
    }
    pub(super) fn input(
        &self,
        buffer: &DeviceBuffer<'_>,
        bytes: usize,
        alignment: u64,
        internal: [ffi::BufferHandle; 3],
    ) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(buffer.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != bytes {
            return Err(Error::InvalidProjectionShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(bytes, alignment)?;
        for (scratch, size) in internal.into_iter().zip([TABLE, Q8, STATUS]) {
            if handle.overlaps(bytes, scratch, size) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(handle)
    }
    /// Every shape/format/owner/alias and all fallible host preparation precede
    /// the first write. Later transport failure conservatively outranks flags.
    pub fn compose<'loan, 'buffer>(
        &'loan mut self,
        weights: RoutedResidentWeights<'loan, '_>,
        columns: &'loan [&'loan RoutedGateUpQ8<'_>],
        outputs: RoutedResidentOutputs<'loan, 'buffer>,
    ) -> Result<RoutedResidentCompletion<'loan, 'buffer, 'ctx>> {
        let RoutedResidentOutputs { gate, up, hidden, down } = outputs;
        let internal = self.handles()?;
        let t = columns.len();
        let (ops, down_op) = compose_operations(&weights, t)?;
        let outs = [&*gate, &*up, &*hidden, &*down];
        let (spans, pointers) = self.compose_spans((&weights, columns), outs, internal)?;
        let kernels = self.compose_kernels(ops, down_op)?;
        let commands = self.compose_commands(&spans, kernels, internal[2])?;
        let bufs = ComposeHostBuffers { commands, pointers, staging: zeroed_staging()? };
        let flags = self.drain_compose((spans.table, internal[2]), bufs)?;
        self.check_witness(flags)?;
        Ok(RoutedResidentCompletion { owner: self, hidden, down, flags })
    }
    pub fn close(mut self) -> Result<()> {
        self.release()
    }
    pub(super) fn release(&mut self) -> Result<()> {
        self.finite = None;
        let mut result = Ok(());
        for slot in [&mut self.status, &mut self.q8, &mut self.table] {
            if let Some(buffer) = slot.take() {
                let release = buffer.release();
                if release.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, release);
            }
        }
        if let Some(module) = self.module.take() {
            let unload = match self.context.enter() {
                Ok(guard) => combine(self.context.driver.api.unload(module), guard.finish()),
                Err(error) => Err(error),
            };
            if unload.is_err() {
                self.context.poisoned.set(true);
                std::mem::forget(Rc::clone(&self.context.driver.api));
            }
            result = combine(result, unload);
        }
        result
    }
}
