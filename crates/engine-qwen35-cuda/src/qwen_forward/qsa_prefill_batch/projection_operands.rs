//! The operand groups of the native QSA prompt projections.
use super::{LayerId, NativeBatchWorkspace, QsaNativeBatchWorkspace, ResidualReady};

/// One attention-layer input row: the layer and the ready residual it was produced for.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct AttentionRow<'a> {
    pub(in crate::qwen_forward) layer: LayerId,
    pub(in crate::qwen_forward) input: &'a ResidualReady,
}

/// Row `local` of the chunk's micro batch at `layer`.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ChunkAttentionSlot {
    pub(in crate::qwen_forward) layer: LayerId,
    pub(in crate::qwen_forward) local: usize,
}

/// The QSA native workspace and the shared native batch workspace a projection runs on.
pub(in crate::qwen_forward) struct NativeQsaDevices<'a, 'ctx> {
    pub(in crate::qwen_forward) owner: &'a mut QsaNativeBatchWorkspace<'ctx>,
    pub(in crate::qwen_forward) workspace: &'a mut NativeBatchWorkspace<'ctx>,
}

/// The attended rows of a layer and the chunk proof of each row.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct AttendedRows<'a, 'ctx> {
    pub(in crate::qwen_forward) rows: &'a [super::super::qsa_attention::NativeAttended<'a, 'ctx>],
    pub(in crate::qwen_forward) proofs: &'a [super::super::session::chunk::PreparedLayerRow],
}
