//! How the retained QSA matrices map onto what the driver's prompt projections run, and the shapes they must have.

use super::{Error, QsaMatrixKind, QsaMatrixRole, Result, Stage};
use crate::qwen_forward::dense_weight_cache::QsaResident;
use leleka_cuda_driver::{QsaNativeKind, QsaWidths};

/// The driver kind of a K, V or Q matrix: `None` is a BF16 matrix, which the prompt GEMM reads as it is.
pub(in crate::qwen_forward) fn native_input(kind: QsaMatrixKind) -> Result<Option<QsaNativeKind>> {
    Ok(match kind {
        QsaMatrixKind::Bf16 => None,
        QsaMatrixKind::Q8_0 => Some(QsaNativeKind::Q8_0),
        QsaMatrixKind::Q4K => Some(QsaNativeKind::Q4K),
        QsaMatrixKind::Q5K => Some(QsaNativeKind::Q5K),
        QsaMatrixKind::Q6K => Some(QsaNativeKind::Q6K),
        QsaMatrixKind::Iq4Xs => Some(QsaNativeKind::Iq4Xs),
    })
}
/// The driver kind of the Out matrix. The attended rows reach its GEMM as FP16 (`qsa_prompt_device_gate` writes no
/// other type), so a BF16 Out matrix has no prompt kernel and is refused: the missing piece is a BF16-output variant
/// of that gate kernel.
pub(in crate::qwen_forward) fn native_out(kind: QsaMatrixKind) -> Result<QsaNativeKind> {
    match kind {
        QsaMatrixKind::Bf16 => Err(Error::Unsupported(Stage::QsaIndex)),
        quantized => native_input(quantized)?.ok_or(Error::Unsupported(Stage::QsaIndex)),
    }
}
/// The roles in the order of the driver's weight array, with the `(input, output)` width of each.
pub(in crate::qwen_forward) fn role_shapes(m: QsaWidths) -> [(QsaMatrixRole, (usize, usize)); 6] {
    [
        (QsaMatrixRole::K, (m.n, m.kv)),
        (QsaMatrixRole::V, (m.n, m.kv)),
        (QsaMatrixRole::Q, (m.n, m.q_full())),
        (QsaMatrixRole::IndexK, (m.n, m.index_dim)),
        (QsaMatrixRole::IndexQ, (m.n, m.index_query)),
        (QsaMatrixRole::Out, (m.attended, m.n)),
    ]
}
/// Each of `roles` has the `(input, output)` width its model's dims give it.
pub(in crate::qwen_forward) fn check_role_shapes(
    entry: &QsaResident,
    m: QsaWidths,
    roles: &[QsaMatrixRole],
) -> Result<()> {
    for (role, shape) in role_shapes(m) {
        if roles.contains(&role) && entry.weights.shape(role) != shape {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
