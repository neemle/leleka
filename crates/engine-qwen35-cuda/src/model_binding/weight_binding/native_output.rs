//! Whole compressed head/embedding bytes from the actual retained bound artifact.
//! Child of qwen4exp_input, not an association between arbitrary host/device bytes.
use super::{BindingIdentity, GlobalRole, InputBindingError, InputResult, ModelBinding, TensorRole};
pub(crate) enum NativeOutputRole {
    Head,
    Embedding,
}
pub(crate) struct NativeOutputBlock {
    binding: BindingIdentity,
    kind: u32,
    n: usize,
    vocab: usize,
    bytes: Box<[u8]>,
}
impl NativeOutputBlock {
    pub(crate) fn matches(&self, b: &BindingIdentity) -> bool {
        self.binding.matches(b)
    }
    pub(crate) fn kind(&self) -> u32 {
        self.kind
    }
    pub(crate) fn columns(&self) -> usize {
        self.n
    }
    pub(crate) fn vocabulary(&self) -> usize {
        self.vocab
    }
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}
impl ModelBinding {
    pub(crate) fn native_output_block(&self, role: NativeOutputRole) -> InputResult<NativeOutputBlock> {
        let key = TensorRole::Global(match role {
            NativeOutputRole::Head => GlobalRole::Output,
            NativeOutputRole::Embedding => GlobalRole::TokenEmbedding,
        });
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| InputBindingError::Busy)?;
        let tensor = artifact.tensor(key).map_err(|_| InputBindingError::Geometry)?;
        let (n, vocab) = native_dims(tensor.dimensions())?;
        let kind = tensor.kind();
        let size = native_size(&role, kind, n, vocab)?;
        if tensor.byte_length() != size as u64 {
            return Err(InputBindingError::Geometry);
        }
        let bytes = stream_whole_tensor(&mut artifact, key, vocab, size)?;
        Ok(NativeOutputBlock { binding: self.identity(), kind, n, vocab, bytes: bytes.into_boxed_slice() })
    }
}

fn native_dims(shape: &[u64]) -> InputResult<(usize, usize)> {
    if shape.len() != 2
        || shape[0] == 0
        || shape[1] == 0
        || shape[0] > i32::MAX as u64
        || shape[1] > i32::MAX as u64
        || !shape[0].is_multiple_of(256)
    {
        return Err(InputBindingError::Geometry);
    }
    Ok((shape[0] as usize, shape[1] as usize))
}

fn native_size(role: &NativeOutputRole, kind: u32, n: usize, vocab: usize) -> InputResult<usize> {
    let supported = match role {
        NativeOutputRole::Head => leleka_cuda_driver::native_head_supported(kind),
        NativeOutputRole::Embedding => leleka_cuda_driver::native_embed_supported(kind),
    };
    if !supported {
        return Err(InputBindingError::UnsupportedKind);
    }
    let row = leleka_cuda_driver::native_head_row_bytes(kind, n).map_err(|_| InputBindingError::Geometry)?;
    row.checked_mul(vocab).ok_or(InputBindingError::Geometry)
}

fn stream_whole_tensor(
    artifact: &mut super::Qwen4ExpArtifact,
    key: TensorRole,
    vocab: usize,
    size: usize,
) -> InputResult<Vec<u8>> {
    artifact.validate_tensor_source(key).map_err(|_| InputBindingError::Read)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(|_| InputBindingError::Allocation)?;
    // One genuine whole-tensor stream, bounded chunks; no per-vocabulary-row source syscalls.
    artifact
        .stream_rows(key, 0, vocab as u64, |part| {
            if bytes.len().checked_add(part.len()).is_none_or(|end| end > size) {
                return Err(std::io::Error::from(std::io::ErrorKind::InvalidData));
            }
            bytes.extend_from_slice(part);
            Ok(())
        })
        .map_err(|_| InputBindingError::Read)?;
    artifact.validate_tensor_source(key).map_err(|_| InputBindingError::Read)?;
    if bytes.len() != size {
        return Err(InputBindingError::Read);
    }
    Ok(bytes)
}
