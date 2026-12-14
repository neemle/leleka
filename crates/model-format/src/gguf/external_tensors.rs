//! Tensors whose bytes are a whole file of their own (an expert weight file) instead of a span of this GGUF. The
//! index describes them like any other tensor, so every read and mapping of the file serves them unchanged, and no
//! byte of theirs is copied into this process before it is asked for.

use super::{File, Result, VerifiedGgufFile, ensure_size};
use std::collections::BTreeMap;

/// The tensor of number `tensor_number`, served as the whole of `file`, its type now `kind`.
pub(crate) struct ExternalTensor {
    pub(crate) tensor_number: usize,
    pub(crate) kind: u32,
    pub(crate) file: File,
}

/// Where a tensor's bytes are in the file that holds them, and that file's indexed length.
pub(super) struct TensorPlace {
    pub(super) start: u64,
    pub(super) bytes: u64,
    pub(super) file_size: u64,
}

impl VerifiedGgufFile {
    /// This file with `tensors` served from files of their own. `identity` stands where the digest of a verified
    /// file does and is not a hash of the contents.
    pub(crate) fn with_external_tensors(&self, tensors: Vec<ExternalTensor>, identity: [u8; 32]) -> Result<Self> {
        let mut index = self.index.clone();
        let mut external = BTreeMap::new();
        for tensor in tensors {
            let info = index.tensors.get_mut(tensor.tensor_number).ok_or("GGUF tensor index is out of bounds")?;
            (info.kind, info.offset, info.bytes) = (tensor.kind, 0, tensor.file.metadata()?.len());
            external.insert(tensor.tensor_number, tensor.file);
        }
        let file = self.duplicate_descriptor()?;
        let resident_source_id = None;
        Ok(Self { file, index, external, artifact_sha256: identity, resident_source_id, writable_views: false })
    }

    /// Whether some tensor is read from a file of its own, so that one descriptor does not reach every byte.
    pub(crate) fn has_external_tensors(&self) -> bool {
        !self.external.is_empty()
    }

    /// Where the bytes of tensor `tensor_number` are; a file of its own must still have its indexed length.
    pub(super) fn place(&self, tensor_number: usize) -> Result<TensorPlace> {
        let tensor = self.index.tensors.get(tensor_number).ok_or("GGUF tensor index is out of bounds")?;
        let bytes = tensor.bytes;
        if let Some(file) = self.external.get(&tensor_number) {
            ensure_size(file, bytes, "expert weight file size changed after verification")?;
            return Ok(TensorPlace { start: 0, bytes, file_size: bytes });
        }
        let summary = &self.index.summary;
        let start = summary.data_start.checked_add(tensor.offset).ok_or("GGUF tensor offset overflow")?;
        Ok(TensorPlace { start, bytes, file_size: summary.file_size })
    }

    /// The file the bytes of tensor `tensor_number` are read and mapped from.
    pub(super) fn holder(&self, tensor_number: usize) -> &File {
        self.external.get(&tensor_number).unwrap_or(&self.file)
    }

    pub(super) fn holder_mut(&mut self, tensor_number: usize) -> &mut File {
        self.external.get_mut(&tensor_number).unwrap_or(&mut self.file)
    }
}

#[cfg(test)]
mod tests;
