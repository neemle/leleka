//! Q6K projection of the attention rows of a layer: the validated residual input of each row goes through the layer's
//! Q6K matrices (GDN or QSA roles), giving the projected columns per row for the retained GR bank.

use super::{BoundLayerKind, DenseWeightCache, Error, LayerId, ModelBinding, QwenChunkTxn, Result};
use crate::model_binding::qwen4exp_input::{GdnMatrixKind, GdnMatrixRole, QsaMatrixKind, QsaMatrixRole};
use crate::qwen_forward::gr::ResidualReady;
use crate::qwen_forward::prompt_device_rows::PromptWeights;
use crate::qwen_forward::q6_attention_columns::{self, ColumnKey, ColumnTarget, ProjectionRow, Role};
use crate::qwen_forward::session::chunk::ChunkAttentionRow;

pub(super) fn prepare_q6_layer_columns<'source, 'ctx>(
    weights: PromptWeights<'_, 'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    (layer, kind): (LayerId, BoundLayerKind),
    attention: &'source [ChunkAttentionRow],
    retain_gdn_qkv: bool,
) -> Result<Vec<Vec<ProjectionRow<'source, 'ctx>>>> {
    let PromptWeights { binding, dense: cache } = weights;
    let mut columns = Vec::new();
    columns.try_reserve_exact(attention.len()).map_err(|_| Error::InputAllocation)?;
    columns.resize_with(attention.len(), Vec::new);
    let inputs = q6_inputs(chunk, layer, attention)?;
    for role in q6_roles(binding, cache, layer, kind)? {
        let target = ColumnTarget { key: ColumnKey { layer, role }, is_retained: retain_gdn_qkv };
        let rows = q6_project(binding, cache, chunk, &inputs, target)?;
        if rows.len() != attention.len() {
            return Err(Error::IdentityMismatch);
        }
        for (slot, row) in columns.iter_mut().zip(rows) {
            slot.try_reserve_exact(1).map_err(|_| Error::InputAllocation)?;
            slot.push(row);
        }
    }
    Ok(columns)
}

/// The validated residual input of every attention row.
fn q6_inputs<'source>(
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    attention: &'source [ChunkAttentionRow],
) -> Result<Vec<&'source ResidualReady>> {
    let mut inputs = Vec::new();
    inputs.try_reserve_exact(attention.len()).map_err(|_| Error::InputAllocation)?;
    for (index, row) in attention.iter().enumerate() {
        chunk.validate_attention_column(chunk.micro_row_index(index)?, layer, row)?;
        inputs.push(row.ready());
    }
    Ok(inputs)
}

/// The projection roles of the layer whose matrices are Q6K.
fn q6_roles(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'_>,
    layer: LayerId,
    kind: BoundLayerKind,
) -> Result<Vec<Role>> {
    let mut roles = Vec::new();
    roles.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    match kind {
        BoundLayerKind::Gdn => {
            let entry = cache.gdn(binding, layer.get())?;
            if cache.gdn_matrix(entry, GdnMatrixRole::Qkv)?.1 == GdnMatrixKind::Q6K {
                roles.push(Role::GdnQkv);
            }
        }
        BoundLayerKind::Qsa => {
            let entry = cache.qsa(binding, layer.get())?;
            let matrices =
                [(QsaMatrixRole::Q, Role::QsaQ), (QsaMatrixRole::K, Role::QsaK), (QsaMatrixRole::V, Role::QsaV)];
            for (matrix, role) in matrices {
                if cache.qsa_matrix(entry, matrix)?.1 == QsaMatrixKind::Q6K {
                    roles.push(role);
                }
            }
        }
    }
    Ok(roles)
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn q6_project<'source, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    inputs: &[&'source ResidualReady],
    target: ColumnTarget,
) -> Result<Vec<ProjectionRow<'source, 'ctx>>> {
    let ColumnTarget { key, is_retained } = target;
    if is_retained && matches!(key.role, Role::GdnQkv) {
        q6_attention_columns::project_retained(binding, cache, chunk, key.layer, inputs)
    } else {
        q6_attention_columns::project(binding, cache, chunk, inputs, key)
    }
}

#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
fn q6_project<'source, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    inputs: &[&'source ResidualReady],
    target: ColumnTarget,
) -> Result<Vec<ProjectionRow<'source, 'ctx>>> {
    q6_attention_columns::project(binding, cache, chunk, inputs, target.key)
}
