//! Literal Original prompt projection boundary. Only actual GR rows construct products.
//! Root supplies the admitted model-lifetime native owners; no decode factory switch here.
#![allow(dead_code)]
use super::{
    contract::{Error, LayerId, Result, Stage},
    dense_weight_cache::{DenseWeightCache, QsaResident},
    gr::ResidualReady,
    prompt_device_rows::PromptWeights,
    qsa_index::validate_values,
    session::{QwenStepTxn, TargetStepOrigin, chunk::QwenChunkTxn},
};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GrRole, ModelBinding, QsaMatrixKind, QsaMatrixRole, QsaWeights,
};
use leleka_cuda_driver::{
    Context, DeviceBuffer, NativeBatchWorkspace, QsaGatedAttention, QsaInputWeights, QsaNativeBatchWorkspace,
    QsaNativeKind, QsaNativeWeight,
};
use std::rc::Rc;
const ROLES: [QsaMatrixRole; 5] =
    [QsaMatrixRole::K, QsaMatrixRole::V, QsaMatrixRole::Q, QsaMatrixRole::IndexK, QsaMatrixRole::IndexQ];
const WIDTHS: [usize; 5] = [512, 512, 12288, 128, 512];
pub(super) struct NativeProjectionRow<'source, 'ctx> {
    binding: BindingIdentity,
    origin: TargetStepOrigin,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    source: &'source ResidualReady,
    provider: Rc<QsaWeights>,
    values: [Option<Box<[f32]>>; 5],
}
pub(super) struct NativeOutRow<'ctx> {
    binding: BindingIdentity,
    identity: super::contract::TokenLayer,
    context: &'ctx Context<'ctx>,
    values: Box<[f32]>,
}

#[path = "qsa_prefill_batch/projection_operands.rs"]
mod projection_operands;
pub(super) use projection_operands::{AttendedRows, AttentionRow, ChunkAttentionSlot, NativeQsaDevices};
mod native_error_fn;
#[allow(unused_imports)]
use native_error_fn::check_batch;
#[allow(unused_imports)]
use native_error_fn::check_input;
#[allow(unused_imports)]
use native_error_fn::check_inputs;
#[allow(unused_imports)]
use native_error_fn::chunk_owners;
#[allow(unused_imports)]
use native_error_fn::native;
#[allow(unused_imports)]
use native_error_fn::native_error;
#[allow(unused_imports)]
pub(super) use native_error_fn::project;
#[allow(unused_imports)]
use native_error_fn::project_batches;
mod concat_mixed_fn;
#[allow(unused_imports)]
use concat_mixed_fn::check_batches;
#[allow(unused_imports)]
use concat_mixed_fn::check_shapes;
#[allow(unused_imports)]
use concat_mixed_fn::concat_mixed;
#[allow(unused_imports)]
use concat_mixed_fn::gather_rows;
#[allow(unused_imports)]
pub(super) use concat_mixed_fn::project_out;
#[allow(unused_imports)]
use concat_mixed_fn::project_rows;
#[allow(unused_imports)]
use concat_mixed_fn::ready_rows;
#[allow(unused_imports)]
use concat_mixed_fn::retained_matrices;
#[allow(unused_imports)]
use concat_mixed_fn::row_values;
#[allow(unused_imports)]
use concat_mixed_fn::split_rows;
