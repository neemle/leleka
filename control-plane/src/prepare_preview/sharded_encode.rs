//! Tensor-by-tensor encoding of the sharded preview (STRA-338 size-fn).

use super::{
    Digest, File, MAX_TENSOR_ELEMENTS, Path, PreparedTensor, Sha256, SourceTensorRef, StagingDir, checked_offset,
    decode_source_tensor, derived_mixed, encode_preview_tensor, f32_digest, gguf, open_shard, read_raw_tensor,
    require_shard_unchanged, tensor_elements,
};

pub(super) struct ShardedEncoding {
    pub(super) prepared: Vec<PreparedTensor>,
    pub(super) architecture: Option<String>,
    pub(super) maximum_relative_l2: f64,
}

pub(super) fn encode_shards(
    identity: &derived_mixed::ShardedIdentity,
    source_dir: &Path,
    staging: &StagingDir,
    levels: u8,
) -> Result<ShardedEncoding, String> {
    let mut encoding = ShardedEncoding {
        prepared: Vec::with_capacity(identity.tensors.len()),
        architecture: None,
        maximum_relative_l2: 0.0,
    };
    let mut number = 0usize;
    for shard in &identity.shards {
        let mut open = open_shard(source_dir, shard, &mut encoding.architecture)?;
        let data_start = open.index.summary.data_start;
        for tensor in &open.index.tensors {
            let section_path = staging.0.join(format!("{number:06}.section"));
            let derived = TensorSlot::new(&identity.tensors, number, data_start);
            let (coded, relative_l2) =
                encode_sharded_tensor(&mut open.source, tensor, &derived, &section_path, levels)?;
            encoding.maximum_relative_l2 = encoding.maximum_relative_l2.max(relative_l2);
            encoding.prepared.push(coded);
            number += 1;
        }
        require_shard_unchanged(&open, shard)?;
    }
    Ok(encoding)
}

/// Where a shard tensor sits in the derived identity and in the shard file.
struct TensorSlot<'a> {
    tensors: &'a [derived_mixed::TensorIdentity],
    number: usize,
    data_start: u64,
}

impl<'a> TensorSlot<'a> {
    fn new(tensors: &'a [derived_mixed::TensorIdentity], number: usize, data_start: u64) -> Self {
        Self {
            tensors,
            number,
            data_start,
        }
    }
}

fn require_preview_shape(tensor: &gguf::TensorInfo) -> Result<u64, String> {
    if tensor.dimensions.len() > 4 {
        return Err(format!(
            "{}: KAR preview supports up to four dimensions",
            tensor.name
        ));
    }
    let elements = tensor_elements(&tensor.dimensions)?;
    if elements > MAX_TENSOR_ELEMENTS {
        return Err("sharded preview exceeds its per-tensor element limit".into());
    }
    Ok(elements)
}

fn decode_sharded_tensor(
    tensor: &gguf::TensorInfo,
    derived: &derived_mixed::TensorIdentity,
    raw: &[u8],
    elements: u64,
) -> Result<Vec<f32>, String> {
    if derived.name != tensor.name
        || derived.source_kind != tensor.kind
        || Sha256::digest(raw).as_slice() != derived.source_sha256
        || derived.derived_bytes != elements * 4
    {
        return Err(format!(
            "{}: sharded source tensor identity mismatch",
            tensor.name
        ));
    }
    let weights = decode_source_tensor(tensor.kind, raw, elements as usize)?;
    if f32_digest(&weights) != derived.f32_sha256 {
        return Err(format!(
            "{}: sharded derived F32 tensor mismatch",
            tensor.name
        ));
    }
    Ok(weights)
}

fn encode_sharded_tensor(
    source: &mut File,
    tensor: &gguf::TensorInfo,
    slot: &TensorSlot<'_>,
    section_path: &Path,
    levels: u8,
) -> Result<(PreparedTensor, f64), String> {
    let elements = require_preview_shape(tensor)?;
    let derived = &slot.tensors[slot.number];
    let absolute = checked_offset(
        slot.data_start,
        tensor.offset,
        "GGUF tensor offset overflow",
    )?;
    let raw = read_raw_tensor(source, absolute, tensor.bytes)?;
    let weights = decode_sharded_tensor(tensor, derived, &raw, elements)?;
    let source_tensor = SourceTensorRef {
        name: &tensor.name,
        dimensions: &tensor.dimensions,
        digest: derived.f32_sha256,
        offset: derived.derived_offset,
    };
    encode_preview_tensor(source_tensor, &weights, section_path, levels)
}
