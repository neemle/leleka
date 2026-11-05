//! Moved out of the parent module by STRA-338: fn value_width, impl GgufSourceFence, impl VerifiedGgufFile.

#[allow(unused_imports)]
use super::*;


pub(super) fn value_width(kind: u32) -> Result<u64> {
    match kind {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => Err(format!("invalid GGUF array element type {kind}").into()),
    }
}
impl GgufSourceFence<'_> {
    pub(crate) fn validate_tensor(&self, tensor_number: usize) -> Result<()> {
        self.source.validate_empty_tensor_span(tensor_number)
    }
    pub(crate) fn stream_tensor(
        &mut self,
        tensor_number: usize,
        offset: u64,
        bytes: u64,
        consume: impl FnMut(&[u8]) -> std::io::Result<()>,
    ) -> Result<()> {
        // Real misses preserve the original full range and before/after source
        // checks, cursor behavior, read errors and bounded stream buffer.
        self.source
            .stream_tensor(tensor_number, offset, bytes, consume)
    }
    pub(crate) fn read_tensor_owned(
        &mut self,
        tensor_number: usize,
        offset: u64,
        bytes: Box<[u8]>,
    ) -> Result<Box<[u8]>> {
        self.source.read_tensor_owned(tensor_number, offset, bytes)
    }
    pub(crate) fn finish(self) -> Result<()> {
        self.source.check_size()
    }
}
impl VerifiedGgufFile {
    /// Recheck the same descriptor admission performed by an empty stream
    /// without borrowing the retained reader mutably.  This preserves the
    /// geometry and both same-FD size observations while leaving its cursor
    /// untouched for an immutable source lease.
    pub(crate) fn validate_empty_tensor_source(&self, tensor_number: usize) -> Result<()> {
        self.validate_empty_tensor_span(tensor_number)?;
        self.check_size()?;
        self.check_size()
    }

    pub(super) fn validate_empty_tensor_span(&self, tensor_number: usize) -> Result<()> {
        let tensor = self
            .index
            .tensors
            .get(tensor_number)
            .ok_or("GGUF tensor index is out of bounds")?;
        if tensor.bytes == 0 {
            return Err("GGUF tensor byte range is out of bounds".into());
        }
        let absolute = self
            .index
            .summary
            .data_start
            .checked_add(tensor.offset)
            .ok_or("GGUF tensor offset overflow")?;
        if absolute > self.index.summary.file_size {
            return Err("GGUF tensor exceeds indexed file".into());
        }
        Ok(())
    }
    pub(crate) fn begin_source_fence(
        &mut self,
        tensor_number: usize,
    ) -> Result<GgufSourceFence<'_>> {
        // Exactly the original first empty-span geometry precedes the first
        // size observation. No seek, read, allocation or cursor mutation.
        self.validate_empty_tensor_span(tensor_number)?;
        self.check_size()?;
        Ok(GgufSourceFence { source: self })
    }
}
