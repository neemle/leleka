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
mod native_projection_row;
#[allow(unused_imports)]
use native_projection_row::check_batch;
#[allow(unused_imports)]
use native_projection_row::check_input;
#[allow(unused_imports)]
use native_projection_row::check_inputs;
#[allow(unused_imports)]
use native_projection_row::chunk_owners;
#[allow(unused_imports)]
use native_projection_row::native;
#[allow(unused_imports)]
use native_projection_row::native_error;
#[allow(unused_imports)]
pub(super) use native_projection_row::project;
#[allow(unused_imports)]
use native_projection_row::project_batches;
mod projection_rows;
#[allow(unused_imports)]
use projection_rows::check_batches;
#[allow(unused_imports)]
use projection_rows::check_shapes;
#[allow(unused_imports)]
use projection_rows::concat_mixed;
#[allow(unused_imports)]
use projection_rows::gather_rows;
#[allow(unused_imports)]
pub(super) use projection_rows::project_out;
#[allow(unused_imports)]
use projection_rows::project_rows;
#[allow(unused_imports)]
use projection_rows::ready_rows;
#[allow(unused_imports)]
use projection_rows::retained_matrices;
#[allow(unused_imports)]
use projection_rows::row_values;
#[allow(unused_imports)]
use projection_rows::split_rows;
