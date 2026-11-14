//! Support and descriptor admission of one MMQ chunk (STRA-338 size: extract-method only).

use super::{
    ChunkFfnRow, Error, K, LayerId, ModelBinding, MoeExpertSelection, MoeMatrixKind, MoeMatrixRole, QwenChunkTxn,
    Result, binding_error,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;
use crate::model_binding::qwen4exp_input::MoeWeightDescriptor;

/// Whether every routed slot of every row has an MMQ-capable Gate/Up/Down kind. `supported` is the starting verdict.
pub(super) fn rows_supported(
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    rows: &[ChunkFfnRow],
    original_prompt: bool,
    mut supported: bool,
) -> Result<bool> {
    for (index, row) in rows.iter().enumerate() {
        chunk.validate_ffn_row(chunk.micro_row_index(index)?, layer, row)?;
        for slot in 0..K {
            supported &= slot_supported(row, slot, original_prompt)?;
        }
    }
    Ok(supported)
}

fn slot_supported(row: &ChunkFfnRow, slot: usize, original_prompt: bool) -> Result<bool> {
    let selection = MoeExpertSelection::Routed { slot };
    let gate = row.row().weights.kind(selection, MoeMatrixRole::Gate).map_err(binding_error)?;
    let up = row.row().weights.kind(selection, MoeMatrixRole::Up).map_err(binding_error)?;
    let down = row.row().weights.kind(selection, MoeMatrixRole::Down).map_err(binding_error)?;
    let gate_kind = if original_prompt {
        matches!(
            gate,
            MoeMatrixKind::Iq3Xxs
                | MoeMatrixKind::Iq2S
                | MoeMatrixKind::Iq3S
                | MoeMatrixKind::RoutedIq4Xs
                | MoeMatrixKind::RoutedIq4Nl
        )
    } else {
        matches!(gate, MoeMatrixKind::Iq3Xxs | MoeMatrixKind::Iq2S)
    };
    Ok(gate_kind && gate == up && matches!(down, MoeMatrixKind::RoutedIq4Nl | MoeMatrixKind::Q2_0))
}

/// Every row's ten Gate/Up/Down descriptor triplets, all bound to this layer.
pub(super) fn mmq_triplets(
    binding: &ModelBinding,
    layer: LayerId,
    rows: &[ChunkFfnRow],
) -> Result<Vec<[MoeWeightDescriptor; 3]>> {
    let mut triplets = Vec::new();
    triplets
        .try_reserve_exact(rows.len().checked_mul(K).ok_or(Error::Overflow)?)
        .map_err(|_| Error::InputAllocation)?;
    for row in rows {
        for slot in 0..K {
            let keys = slot_keys(binding, row, slot)?;
            if keys.iter().any(|key| key.layer != layer.get()) {
                return Err(Error::IdentityMismatch);
            }
            triplets.push(keys);
        }
    }
    Ok(triplets)
}

fn slot_keys(binding: &ModelBinding, row: &ChunkFfnRow, slot: usize) -> Result<[MoeWeightDescriptor; 3]> {
    let selection = MoeExpertSelection::Routed { slot };
    let weights = &row.row().weights;
    Ok([
        binding.moe_weight_descriptor(weights, selection, MoeMatrixRole::Gate).map_err(binding_error)?,
        binding.moe_weight_descriptor(weights, selection, MoeMatrixRole::Up).map_err(binding_error)?,
        binding.moe_weight_descriptor(weights, selection, MoeMatrixRole::Down).map_err(binding_error)?,
    ])
}
