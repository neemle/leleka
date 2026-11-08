//! Genuine prompt source metadata coupled to affine physical device phases.
//! Does not manufacture scalar ResidualReady/PleReady or intermediate history.
//! Root's chronological chunk journal authenticates each current row before
//! consuming a phase and publishes only the completed whole prompt state.
use super::contract::{Position, TokenId};
use super::session::original_prompt::{OriginalPromptPhase, OriginalPromptRowKey, OriginalPromptTxn};
use super::{
    contract::{Dimension, Error, LayerId, Result, TokenLayer},
    dense_weight_cache::DenseWeightCache,
    input::{InputReady, PlePrior},
    session::QwenStepTxn,
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, GrRole, ModelBinding};
use leleka_cuda_driver::{
    Context, OriginalDeviceBlock, OriginalDeviceGrRead, OriginalDeviceNormedResidual, OriginalDeviceResidual,
    OriginalPleHistory, OriginalPromptDevice, OriginalPromptRows,
};
use std::rc::Rc;

pub(in crate::qwen_forward) struct PromptDeviceSource<'source, 'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    input: SourceInput<'source>,
    original: Option<OriginalPromptRowKey>,
}
enum SourceInput<'source> {
    Borrowed(&'source InputReady),
    Owned(Rc<InputReady>),
}
struct Sources<'source, 'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    rows: Vec<PromptDeviceSource<'source, 'ctx>>,
    role: GrRole,
    validated: usize,
}
pub(in crate::qwen_forward) struct PromptDeviceRows<'source, 'arena, 'loan, 'ctx> {
    sources: Sources<'source, 'ctx>,
    device: OriginalDeviceResidual<'arena, 'loan, 'ctx>,
}
/// The model binding, the dense weights and the prompt transaction every layer of one original prompt chunk runs
/// against; no layer replaces them.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct PromptLayerEnv<'a, 'weight, 'txn, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) dense: &'weight DenseWeightCache<'ctx>,
    pub(in crate::qwen_forward) txn: &'a OriginalPromptTxn<'txn, 'ctx>,
}
pub(in crate::qwen_forward) struct PromptDeviceNormedRows<'weight, 'source, 'arena, 'loan, 'ctx> {
    sources: Sources<'source, 'ctx>,
    device: OriginalDeviceNormedResidual<'weight, 'arena, 'loan, 'ctx>,
}
pub(in crate::qwen_forward) struct PromptDeviceRead<'source, 'arena, 'loan, 'ctx> {
    sources: Sources<'source, 'ctx>,
    device: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
}
/// Actual last-row product of the complete physical 48-layer prompt. Sole
/// construction below consumes the arena product and the authenticated phase.
pub(in crate::qwen_forward) struct PromptDeviceFinal {
    binding: BindingIdentity,
    phase: Rc<OriginalPromptPhase>,
    token: TokenId,
    position: Position,
    product: FinalProduct,
    lease_identity: leleka_cuda_driver::OriginalPromptLeaseIdentity,
}
// Conditioning prefill retains the actual all-row device R. It has no output
// head and does not download its final row. This variant is an affine physical
// phase descriptor, never a certificate for host float values.
enum FinalProduct {
    Host(Box<[f32]>),
    DeviceConditioning { known_next: TokenId },
}
/// One actual layer-one prior and end-only history owner. This cannot construct
/// a PlePending for an earlier row or impersonate a scalar host PleReady.
pub(in crate::qwen_forward) struct PromptPleHistory<'ctx> {
    binding: BindingIdentity,
    prior: PlePrior,
    device: OriginalPleHistory<'ctx>,
    completed_rows: Option<usize>,
}

#[path = "original_mtp_prefill.rs"]
mod mtp_prefill;
pub(in crate::qwen_forward) use mtp_prefill::{
    DraftKvRequest, FinalPromptSources, OriginalDraftKvPending, OriginalPromptDraftOutcome, ScalarDraftKvRequest,
};

mod impl_promptdeviceread;
mod impl_std_ops_deref;
#[allow(unused_imports)]
use impl_promptdeviceread::produce_original_gdn;
#[allow(unused_imports)]
use impl_promptdeviceread::produce_original_qsa;
mod impl_promptplehistory;
#[allow(unused_imports)]
use impl_promptplehistory::{micro_driver_error, run_transfer};
