//! Attend side of the QSA selected-K/V workspace: the products handle that attends one query over the gathered
//! selected cells, the alias and size checks of its query/output buffers, the launch, and the workspace Drop.

use super::{
    CELL, DeviceBuffer, Error, Operation, PACKED, QsaSelectedKvProducts, QsaSelectedKvWorkspace, Result, SIZES,
    combine, ffi, qwen_ffi,
};

impl Drop for QsaSelectedKvWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

impl QsaSelectedKvProducts<'_, '_> {
    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn attend(&self, query: &DeviceBuffer<'_>, output: &mut DeviceBuffer<'_>) -> Result<()> {
        let w = &*self.workspace;
        let h = w.handles()?;
        if self.generation != w.generation {
            return Err(Error::InvalidQwenShape);
        }
        let function = w.functions.ok_or(Error::ContextPoisoned)?[2];
        let (q, o) = w.attend_io(&h, query, output)?;
        let bytes = self.width as usize * CELL;
        let k = h[2].checked_subspan(PACKED, 0, bytes)?;
        let v = h[3].checked_subspan(PACKED, 0, bytes)?;
        let layout = qwen_ffi::qsa_layout(Operation::QsaAttend, self.width)?;
        let mut handles = [q; 9];
        handles[..4].copy_from_slice(&[q, k, v, o]);
        let args = qwen_ffi::Arguments::with_layout(Operation::QsaAttend, layout, handles, 0.0);
        w.launch_attend(function, args)
    }
}
impl QsaSelectedKvWorkspace<'_> {
    /// The query and output spans of an attend, once both belong to this context, have the exact size and overlap
    /// neither each other nor any buffer of the workspace.
    fn attend_io(
        &self,
        h: &[ffi::BufferHandle; 8],
        query: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        self.check_attend_buffers(query, output)?;
        let q = query.handle.ok_or(Error::ContextPoisoned)?;
        let o = output.handle.ok_or(Error::ContextPoisoned)?;
        q.validate_projection_extent(24576, 4)?;
        o.validate_projection_extent(24576, 4)?;
        if q.overlaps(24576, o, 24576) {
            return Err(Error::OutputAliasesInput);
        }
        for (i, handle) in h.iter().enumerate() {
            if q.overlaps(24576, *handle, SIZES[i]) || o.overlaps(24576, *handle, SIZES[i]) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok((q, o))
    }
    /// Both buffers belong to this context and have the exact query size.
    fn check_attend_buffers(&self, query: &DeviceBuffer<'_>, output: &DeviceBuffer<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, query.context) || !std::ptr::eq(self.context, output.context) {
            return Err(Error::ContextMismatch);
        }
        if query.bytes != 24576 || output.bytes != 24576 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    fn launch_attend(&self, function: ffi::FunctionHandle, mut args: qwen_ffi::Arguments) -> Result<()> {
        let guard = match self.context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.failed.set(true);
                return Err(error);
            }
        };
        let launch = self.context.driver.api.launch_qwen(function, Operation::QsaAttend, &mut args);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if launch.is_err() || sync.is_err() || pop.is_err() {
            self.failed.set(true);
        }
        if sync.is_err() || pop.is_err() {
            self.context.poisoned.set(true);
            std::mem::forget(args);
        }
        combine(combine(launch, sync), pop)
    }
}
pub(super) fn owned_bytes(input: &[u8]) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(input.len()).map_err(|_| Error::HostAllocation)?;
    v.extend_from_slice(input);
    Ok(v)
}
pub(super) fn slot_bytes(input: &[u32]) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(input.len() * 4).map_err(|_| Error::HostAllocation)?;
    for n in input {
        v.extend_from_slice(&n.to_le_bytes());
    }
    Ok(v)
}
