//! Source identity and admission of captured tensors: VerifiedGgufFile hands out a resident source id, checks that
//! captured or retained bytes match the indexed tensor, and ResidentTensor is retained (Rc) with its metadata size.

use super::{ResidentStorage, ResidentTensor, Result, VerifiedGgufFile, next_source_id};

impl VerifiedGgufFile {
    pub(crate) fn capture_source_identity(&mut self) -> Result<u64> {
        self.check_size()?;
        if let Some(source) = self.resident_source_id {
            return Ok(source);
        }
        let source = next_source_id()?;
        self.resident_source_id = Some(source);
        Ok(source)
    }
    pub(crate) fn admit_captured_tensor(
        &mut self,
        source: u64,
        tensor_number: usize,
        bytes: Box<[u8]>,
        charged_bytes: usize,
    ) -> Result<ResidentTensor> {
        if self.resident_source_id != Some(source)
            || self
                .index
                .tensors
                .get(tensor_number)
                .is_none_or(|tensor| tensor.bytes != bytes.len() as u64 || tensor.bytes == 0)
            || charged_bytes < bytes.len()
        {
            return Err("GGUF resident source identity mismatch".into());
        }
        self.stream_tensor(tensor_number, 0, 0, |_| Ok(()))?;
        Ok(ResidentTensor { source, tensor_number, bytes: ResidentStorage::Owned(bytes), charged_bytes })
    }
}

impl VerifiedGgufFile {
    pub(crate) fn validate_capture_identity(&self, source: u64) -> Result<()> {
        if self.resident_source_id != Some(source) {
            return Err("GGUF resident source identity mismatch".into());
        }
        self.check_size()
    }
}

// Retains the initialized Box itself; Rc payload is only the small owner.
impl ResidentTensor {
    pub(crate) fn into_retained(self) -> std::rc::Rc<Self> {
        std::rc::Rc::new(self)
    }
    pub(crate) fn retained_bytes(&self) -> &[u8] {
        self.bytes.as_slice()
    }
    pub(crate) const fn retention_metadata_bytes() -> usize {
        std::mem::size_of::<Self>() + 2 * std::mem::size_of::<usize>()
    }
}
impl VerifiedGgufFile {
    pub(crate) fn validate_retained_tensor(&self, resident: &ResidentTensor) -> Result<()> {
        if self.resident_source_id != Some(resident.source) {
            return Err("resident tensor source identity mismatch".into());
        }
        let tensor = self.index.tensors.get(resident.tensor_number).ok_or("GGUF tensor index is out of bounds")?;
        if tensor.bytes == 0
            || resident.bytes.len() as u64 != tensor.bytes
            || resident.charged_bytes < resident.bytes.len()
        {
            return Err("resident tensor extent".into());
        }
        let end = self
            .index
            .summary
            .data_start
            .checked_add(tensor.offset)
            .and_then(|start| start.checked_add(tensor.bytes))
            .ok_or("GGUF tensor offset overflow")?;
        if end > self.index.summary.file_size {
            return Err("GGUF tensor exceeds indexed file".into());
        }
        self.check_size()
    }
}
