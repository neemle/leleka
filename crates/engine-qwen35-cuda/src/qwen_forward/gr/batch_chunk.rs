//! Closed prepared producer for the actual chunk FFN injection.
use super::{
    BindingIdentity, Cell, Context, DenseWeightCache, DetachedGrRead, DeviceBuffer, Dimension, DriverError, Error,
    GrRead, GrRole, GrStage, InjectedResidual, LayerId, ModelBinding, PleReady, QwenStepTxn, Rc, ResidualReady, Result,
    TokenLayer, admit_budget, download_f32, driver_error, upload_f32, validate_layer, validate_streams,
    validate_values,
};
mod gr_batch_operands;
pub(in crate::qwen_forward) use gr_batch_operands::{GrBatchScope, MicroBlockRequest};

/// An immutable current-row input minted only by one of the three original
/// producer paths, within the caller's authentic chunk phase fence.
pub(in crate::qwen_forward) struct GrMicroInput {
    binding: BindingIdentity,
    role: GrRole,
    identity: TokenLayer,
    streams: Box<[f32]>,
}

pub(in crate::qwen_forward) struct GrMicroAttention<'ctx> {
    bank: GrMicroAttentionBank<'ctx>,
    rows: Vec<DetachedGrRead>,
}
pub(in crate::qwen_forward) struct GrMicroAttentionBank<'ctx> {
    pub(super) binding: BindingIdentity,
    pub(super) role: GrRole,
    pub(super) rows: Vec<TokenLayer>,
    pub(super) owner: Rc<()>,
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) failed: Rc<Cell<bool>>,
    pub(super) device: Option<GrMicroDevice<'ctx>>,
}
// Closed choice is made at Root's explicit actual micro collector, never
// guessed from T, cache contents or env. Legacy and Native owners keep their
// own whole-buffer arithmetic and completion rules.
pub(super) enum GrMicroDevice<'ctx> {
    Legacy(leleka_cuda_driver::GrMicrobatchRead<'ctx>),
    Native(leleka_cuda_driver::GrNativeBatch<'ctx>),
}

/// Consumes no row state: actual block and current real transaction were
/// validated before minting this coupling to the one corresponding bank row.
pub(in crate::qwen_forward) struct GrMicroAttentionBlock {
    pub(super) owner: Rc<()>,
    pub(super) identity: TokenLayer,
    pub(super) block: Box<[f32]>,
}

pub(in crate::qwen_forward) struct GrBatchRow {
    ready: ResidualReady,
    block: Box<[f32]>,
}

mod gr_micro_input;
#[allow(unused_imports)]
pub(super) use gr_micro_input::micro_driver_error;
#[allow(unused_imports)]
pub(super) use gr_micro_input::save_micro_values;
mod batch_inject;
mod gr_stage;
mod gr_stage_prepare_injection;
