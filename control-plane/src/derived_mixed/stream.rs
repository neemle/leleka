//! The per-file virtual F32 stream of the mixed derivation (STRA-338 size-fn split of `fingerprint_inner`).

use std::{fs::File, path::Path};

use sha2::{Digest, Sha256};

use super::{Identity, TensorIdentity, hash_file};
use crate::{gguf, gguf_f32_stream};

pub(super) fn fingerprint_inner(
    path: &Path,
    mut combined: Option<&mut Sha256>,
    require_mixed: bool,
) -> Result<Identity, String> {
    let index = gguf::tensor_index(path).map_err(|error| error.to_string())?;
    check_supported(&index.tensors, require_mixed)?;
    let gguf_sha256 = hash_file(path)?;
    let mut source = File::open(path).map_err(|error| error.to_string())?;
    let mut run = Run {
        derived: Sha256::new(),
        derived_bytes: 0,
        tensors: Vec::with_capacity(index.tensors.len()),
    };
    for tensor in &index.tensors {
        run.add_tensor(&mut source, index.summary.data_start, tensor, &mut combined)?;
    }
    ensure_unchanged(&source, path, index.summary.file_size, &gguf_sha256)?;
    Ok(Identity {
        gguf_sha256,
        derived_sha256: run.derived.finalize().into(),
        derived_bytes: run.derived_bytes,
        tensors: run.tensors,
    })
}

fn check_supported(tensors: &[gguf::TensorInfo], require_mixed: bool) -> Result<(), String> {
    let has_iq3 = || tensors.iter().any(|tensor| tensor.kind == 21);
    let has_other = || tensors.iter().any(|tensor| tensor.kind != 21);
    let unsupported = || {
        tensors.iter().any(|tensor| {
            !matches!(
                tensor.kind,
                0 | 1 | 8 | 12 | 13 | 14 | 18 | 20 | 21 | 22 | 23 | 30 | 42
            )
        })
    };
    if tensors.is_empty() || (require_mixed && (!has_iq3() || !has_other())) || unsupported() {
        return Err("mixed derivation requires IQ3_S and supported F32/quantized tensors".into());
    }
    Ok(())
}

fn ensure_unchanged(
    source: &File,
    path: &Path,
    file_size: u64,
    gguf_sha256: &[u8; 32],
) -> Result<(), String> {
    if source.metadata().map_err(|error| error.to_string())?.len() != file_size
        || hash_file(path)? != *gguf_sha256
    {
        return Err("GGUF source changed during mixed derivation".into());
    }
    Ok(())
}

/// The running state of one file derivation: the derived digest, its byte count and the tensor identities so far.
struct Run {
    derived: Sha256,
    derived_bytes: u64,
    tensors: Vec<TensorIdentity>,
}

/// The digests of one tensor: its byte count and the SHA-256 of its source bytes and of its F32 values.
struct Streamed {
    bytes: u64,
    source_sha256: [u8; 32],
    f32_sha256: [u8; 32],
}

impl Run {
    fn add_tensor(
        &mut self,
        source: &mut File,
        data_start: u64,
        tensor: &gguf::TensorInfo,
        combined: &mut Option<&mut Sha256>,
    ) -> Result<(), String> {
        let absolute = data_start
            .checked_add(tensor.offset)
            .ok_or("GGUF tensor offset overflow")?;
        let offset = self.derived_bytes;
        let streamed = self.stream_tensor(source, absolute, tensor, combined)?;
        self.derived_bytes = self
            .derived_bytes
            .checked_add(streamed.bytes)
            .ok_or("mixed derived byte count overflow")?;
        check_shape(tensor, streamed.bytes)?;
        self.tensors.push(TensorIdentity {
            name: tensor.name.clone(),
            source_kind: tensor.kind,
            source_sha256: streamed.source_sha256,
            derived_offset: offset,
            derived_bytes: streamed.bytes,
            f32_sha256: streamed.f32_sha256,
        });
        Ok(())
    }

    /// Feeds the tensor F32 values to the derived digest (and the shard-wide one) and hashes source and values.
    fn stream_tensor(
        &mut self,
        source: &mut File,
        absolute: u64,
        tensor: &gguf::TensorInfo,
        combined: &mut Option<&mut Sha256>,
    ) -> Result<Streamed, String> {
        let mut source_hash = Sha256::new();
        let mut f32_hash = Sha256::new();
        let bytes = gguf_f32_stream::visit(
            source,
            absolute,
            tensor.kind,
            tensor.bytes,
            |raw, f32_bytes| {
                source_hash.update(raw);
                f32_hash.update(f32_bytes);
                self.derived.update(f32_bytes);
                if let Some(combined) = combined {
                    combined.update(f32_bytes);
                }
                Ok(())
            },
        )?;
        Ok(Streamed {
            bytes,
            source_sha256: source_hash.finalize().into(),
            f32_sha256: f32_hash.finalize().into(),
        })
    }
}

fn check_shape(tensor: &gguf::TensorInfo, tensor_bytes: u64) -> Result<(), String> {
    let shape_bytes = tensor
        .dimensions
        .iter()
        .try_fold(4u64, |product, dim| product.checked_mul(*dim))
        .ok_or("mixed derived tensor shape overflow")?;
    if tensor_bytes != shape_bytes {
        return Err(format!(
            "{}: derived tensor size differs from shape",
            tensor.name
        ));
    }
    Ok(())
}
