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

mod projection_operands;
pub(super) use projection_operands::{AttendedRows, AttentionRow, ChunkAttentionSlot, NativeQsaDevices};
mod native_projection_row;
use native_projection_row::check_batch;
use native_projection_row::native;
use native_projection_row::native_error;
pub(super) use native_projection_row::project;
mod projection_rows;
use projection_rows::check_batches;
use projection_rows::check_shapes;
use projection_rows::concat_mixed;
pub(super) use projection_rows::project_out;
use projection_rows::retained_matrices;
use projection_rows::split_rows;
