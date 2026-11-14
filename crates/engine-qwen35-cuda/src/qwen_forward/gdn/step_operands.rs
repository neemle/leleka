//! The groups of values a GDN layer step passes between its phases (STRA-338: one parameter group per meaning
//! instead of long argument lists). All of them are plain stack values or borrows; none allocates.
use super::{
    BindingIdentity, Context, DenseWeightCache, GdnInputLease, GdnMatrixKind, GdnPrior, GdnStateMirror, GdnWeights,
    LayerId, ModelBinding, QwenStepTxn, ResidualReady, TokenLayer, chunk_device, mirror,
};
use crate::qwen_forward::q6_attention_columns::ProjectionRow;
use std::{cell::Cell, rc::Rc};

/// The GDN layer one step runs and the residual it consumes: the model binding, which layer, and that layer's input.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct GdnLayerInput<'a> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) layer: LayerId,
    pub(in crate::qwen_forward) input: &'a ResidualReady,
}

/// The five per-token host operands of the gated delta-rule recurrence: query, key, value, gate and beta.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct RecurrenceOperands<'h> {
    pub(in crate::qwen_forward) q: &'h [f32],
    pub(in crate::qwen_forward) k: &'h [f32],
    pub(in crate::qwen_forward) v: &'h [f32],
    pub(in crate::qwen_forward) gate: &'h [f32],
    pub(in crate::qwen_forward) beta: &'h [f32],
}

/// The step transaction and, when the attention producer already projected the QKV columns of this row, the row it
/// projected: the two things an imported QKV needs besides the layer input.
pub(in crate::qwen_forward) struct ProjectedQkvSource<'a, 'driver, 'row, 'rowctx> {
    pub(in crate::qwen_forward) txn: &'a QwenStepTxn<'a, 'driver>,
    pub(in crate::qwen_forward) projection: Option<&'a mut ProjectionRow<'row, 'rowctx>>,
}

/// One layer's state mirror seen from a single step: the prior state the step reads and the candidate state it has
/// computed into the mirror but not yet published or discarded.
pub(super) struct MirrorStep<'a, 'ctx> {
    pub(super) mirror: &'a mut GdnStateMirror<'ctx>,
    pub(super) prior: &'a GdnPrior,
    pub(super) candidate: Option<mirror::MirrorNext<'ctx>>,
}

/// A chunk row together with the chunk device that owns its recurrent state.
pub(in crate::qwen_forward) struct DeviceChunkRow<'a, 'ctx> {
    pub(in crate::qwen_forward) owner: &'a mut chunk_device::GdnChunkDevice<'ctx>,
    pub(in crate::qwen_forward) row: crate::qwen_forward::session::chunk::GdnChunkRow,
}

/// The stored format and shape of one resident GDN weight matrix, as a projection kernel is dispatched on it.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct GdnMatrixLayout {
    pub(in crate::qwen_forward) kind: GdnMatrixKind,
    pub(in crate::qwen_forward) columns: usize,
    pub(in crate::qwen_forward) rows: usize,
}

/// What a GDN projection through the device input lease reads: the layer's binding and weights, the activation the
/// lease was filled from, the lease itself and the cache that owns the resident matrices.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct LeasedProjection<'a, 'slot, 'src, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) weights: &'a GdnWeights,
    pub(in crate::qwen_forward) activation: &'a [f32],
    pub(in crate::qwen_forward) lease: &'a GdnInputLease<'slot, 'src, 'ctx>,
    pub(in crate::qwen_forward) cache: &'a DenseWeightCache<'ctx>,
}

/// Who asks the device input lease for its buffer: the lease is lent only to the binding, context, layer and source
/// activation it was filled for.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct LeaseClaim<'a, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a BindingIdentity,
    pub(in crate::qwen_forward) context: &'a Context<'ctx>,
    pub(in crate::qwen_forward) layer: u32,
    pub(in crate::qwen_forward) source: &'a [f32],
}

/// The mirror that consumes a borrowed recurrence: the borrow is accepted only when its chain was built for exactly
/// this context, model binding and failure latch.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct MirrorAuthority<'a, 'ctx> {
    pub(in crate::qwen_forward) context: &'a Context<'ctx>,
    pub(in crate::qwen_forward) binding: &'a BindingIdentity,
    pub(in crate::qwen_forward) failed: &'a Rc<Cell<bool>>,
}

/// What a consumer must prove before it may take a recurrence readout: the context and failure latch the readout
/// was produced under, the prior state it continues, and the token layer and chain scope it belongs to.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ReadoutClaim<'a, 'ctx> {
    pub(in crate::qwen_forward) context: &'a Context<'ctx>,
    pub(in crate::qwen_forward) failed: &'a Rc<Cell<bool>>,
    pub(in crate::qwen_forward) prior: &'a GdnPrior,
    pub(in crate::qwen_forward) identity: TokenLayer,
    pub(in crate::qwen_forward) scope: &'a Rc<()>,
}
