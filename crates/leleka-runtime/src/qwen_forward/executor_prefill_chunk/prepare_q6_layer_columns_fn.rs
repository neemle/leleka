//! Moved out of the parent module by STRA-338: fn prepare_q6_layer_columns.

#[allow(unused_imports)]
use super::*;


pub(super) fn prepare_q6_layer_columns<'source, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    kind: BoundLayerKind,
    attention: &'source [super::super::super::session::chunk::ChunkAttentionRow],
    retain_gdn_qkv: bool,
) -> Result<Vec<Vec<super::super::super::q6_attention_columns::ProjectionRow<'source, 'ctx>>>> {
    use super::super::super::q6_attention_columns::{self, Role};
    use crate::model_binding::qwen4exp_input::{
        GdnMatrixKind, GdnMatrixRole, QsaMatrixKind, QsaMatrixRole,
    };
    let mut columns = Vec::new();
    columns
        .try_reserve_exact(attention.len())
        .map_err(|_| Error::InputAllocation)?;
    columns.resize_with(attention.len(), Vec::new);
    let mut inputs = Vec::new();
    inputs
        .try_reserve_exact(attention.len())
        .map_err(|_| Error::InputAllocation)?;
    for (index, row) in attention.iter().enumerate() {
        chunk.validate_attention_column(chunk.micro_row_index(index)?, layer, row)?;
        inputs.push(row.ready());
    }
    let mut roles = Vec::new();
    roles
        .try_reserve_exact(3)
        .map_err(|_| Error::InputAllocation)?;
    match kind {
        BoundLayerKind::Gdn => {
            let entry = cache.gdn(binding, layer.get())?;
            if cache.gdn_matrix(entry, GdnMatrixRole::Qkv)?.1 == GdnMatrixKind::Q6K {
                roles.push(Role::GdnQkv);
            }
        }
        BoundLayerKind::Qsa => {
            let entry = cache.qsa(binding, layer.get())?;
            for (matrix, role) in [
                (QsaMatrixRole::Q, Role::QsaQ),
                (QsaMatrixRole::K, Role::QsaK),
                (QsaMatrixRole::V, Role::QsaV),
            ] {
                if cache.qsa_matrix(entry, matrix)?.1 == QsaMatrixKind::Q6K {
                    roles.push(role);
                }
            }
        }
    }
    for role in roles {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let rows = if retain_gdn_qkv && matches!(role, Role::GdnQkv) {
            q6_attention_columns::project_retained(binding, cache, chunk, layer, &inputs)?
        } else {
            q6_attention_columns::project(binding, cache, chunk, layer, &inputs, role)?
        };
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let rows = {
            let _ = retain_gdn_qkv;
            q6_attention_columns::project(binding, cache, chunk, layer, &inputs, role)?
        };
        if rows.len() != attention.len() {
            return Err(Error::IdentityMismatch);
        }
        for (slot, row) in columns.iter_mut().zip(rows) {
            slot.try_reserve_exact(1)
                .map_err(|_| Error::InputAllocation)?;
            slot.push(row);
        }
    }
    Ok(columns)
}
