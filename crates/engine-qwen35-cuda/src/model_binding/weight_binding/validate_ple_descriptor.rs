//! Bind-time admission of a Qwen4Exp artifact: the per-layer token-embedding (PLE) descriptor and the ordered list of
//! bound layers with their kinds. Also the test fixtures for `InputConstants` and `BindingIdentity`.

#[cfg(test)]
use super::{BindingIdentity, InputConstants};
use super::{
    BoundLayer, BoundLayerKind, GlobalRole, InputBindingError, InputResult, LayerRole, PLE_ROWS, Qwen4ExpArtifact,
    TensorRole,
};

/// Admits the IQ4_NL n-gram table of `width` values a row and returns its rows.
pub(super) fn validate_ple_descriptor(artifact: &Qwen4ExpArtifact, width: usize) -> InputResult<u64> {
    let ple = artifact
        .tensor(TensorRole::Global(GlobalRole::PerLayerTokenEmbedding))
        .map_err(|_| InputBindingError::Geometry)?;
    let &[columns, rows] = ple.dimensions() else {
        return Err(InputBindingError::Geometry);
    };
    if ple.shard() != 1 || ple.kind() != 20 || columns != width as u64 || rows == 0 {
        return Err(InputBindingError::Geometry);
    }
    let row_bytes = super::ple_reader::row_bytes(width) as u64;
    if ple.byte_length() != rows.checked_mul(row_bytes).ok_or(InputBindingError::Geometry)? {
        return Err(InputBindingError::Geometry);
    }
    Ok(rows)
}

#[cfg(test)]
impl InputConstants {
    pub(crate) fn test_fixture() -> Self {
        Self {
            offsets: [
                0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374, 180000455,
                200000548, 220000655, 240000802, 260000955, 280001114, 300001275,
            ],
            vocabularies: [
                20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081, 20000093,
                20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
            ],
            multipliers: [23703573157769, 20109073645365, 8052911324071],
            eos: 248044,
            context_length: 262144,
            serving_cells: 262144,
            ple_rows: PLE_ROWS,
        }
    }
}

/// The trunk layers of a file of `file_blocks` blocks; blocks past the trunk are the in-file predictor.
pub(super) fn bind_layers(
    artifact: &Qwen4ExpArtifact,
    trunk: u32,
    file_blocks: u32,
) -> InputResult<Box<[BoundLayer]>> {
    let interval = artifact.topology().full_attention_interval();
    if artifact.topology().block_count() != file_blocks || interval != 4 {
        return Err(InputBindingError::Metadata);
    }
    let count = trunk;
    let mut layers = Vec::new();
    layers.try_reserve_exact(count as usize).map_err(|_| InputBindingError::Allocation)?;
    for index in 0..count {
        layers.push(bind_layer(artifact, index, interval)?);
    }
    Ok(layers.into_boxed_slice())
}
pub(super) fn bind_layer(artifact: &Qwen4ExpArtifact, index: u32, interval: u32) -> InputResult<BoundLayer> {
    let qsa = (index + 1).is_multiple_of(interval);
    let role = |role| TensorRole::Layer { layer: index as u8, role };
    let has = |role_| artifact.tensor(role(role_)).is_ok();
    // a linear layer's input projection is one tensor, or the fused qkv-and-gate tensor of the Qwen4 file
    let (present, absent) = if qsa {
        (has(LayerRole::AttnQ), !has(LayerRole::AttnQkv) && !has(LayerRole::AttnQkvGate))
    } else {
        (has(LayerRole::AttnQkv) || has(LayerRole::AttnQkvGate), !has(LayerRole::AttnQ))
    };
    if !present || !absent {
        return Err(InputBindingError::Geometry);
    }
    Ok(BoundLayer { index, kind: if qsa { BoundLayerKind::Qsa } else { BoundLayerKind::Gdn } })
}

#[cfg(test)]
impl BindingIdentity {
    pub(crate) fn test_identity() -> Self {
        Self::test_identity_with(leleka_cuda_driver::FLASH_NEXT.geometry.dims())
    }
    /// An identity of a model of the given widths and counts.
    pub(crate) fn test_identity_with(dims: leleka_cuda_driver::Dims) -> Self {
        Self::new(262_144, dims)
    }
}
