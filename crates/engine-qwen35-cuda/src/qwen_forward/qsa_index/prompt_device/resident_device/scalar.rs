//! Genuine current scalar target/MTP continuation of the same live resident
//! layer. Old scalar projection/gate/Out math is retained; no index/page image.
use super::resident_qsa_layer::mint;
use super::{
    BindingIdentity, Context, DenseWeightCache, DeviceBuffer, Error, GrRole, LayerId, ModelBinding,
    NativeBatchWorkspace, OriginalQsaIndexCheckpoint, OriginalQsaMappedAppend, OriginalQsaMappedJournal,
    OriginalQsaResidentIndex, OriginalQsaResidentTransport, QsaMatrixKind, QsaMatrixRole, QsaResident, QsaWeights,
    QwenStepTxn, Rc, ResidentQsaLayer, ResidentQsaPrior, ResidentQsaSeal, ResidualReady, Result, Stage,
    TargetStepOrigin, TokenLayer, allocate, device_error, download, project, project_scratch_out_numeric, upload,
    validate_values,
};
use leleka_cuda_driver::{
    OriginalQsaResidentScalarIndex, OriginalQsaResidentScalarSelection, QsaAttentionInputs, QsaNativeDecode,
    QsaNativeGate, ResidentContinuation, ScalarStepRows,
};
use std::cell::Cell;
pub(in crate::qwen_forward) struct ResidentQsaScalar<'source, 'lease, 'index, 'weights, 'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    source: &'source ResidualReady,
    prior: ResidentQsaPrior<'ctx>,
    provider: Rc<QsaWeights>,
    transaction: Rc<()>,
    gate: Box<[f32]>,
    selected: OriginalQsaResidentScalarSelection<'lease, 'index, 'weights, 'ctx>,
    kv: &'index mut OriginalQsaMappedJournal<'ctx>,
}
pub(in crate::qwen_forward) struct ResidentQsaScalarReady<'source, 'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    source: &'source ResidualReady,
    provider: Rc<QsaWeights>,
    transaction: Rc<()>,
    values: Box<[f32]>,
    seal: ResidentQsaSeal<'ctx>,
}
/// The attention, transport and gate owners of one scalar row.
pub(in crate::qwen_forward) struct ScalarOwners<'a, 'ctx> {
    attention: &'a mut QsaNativeDecode<'ctx>,
    stage: &'a mut OriginalQsaResidentTransport<'ctx>,
    gate_owner: &'a mut QsaNativeGate<'ctx>,
}
/// The checked step one scalar row is processed for: the model binding, the dense weight cache, the step transaction
/// and the input residual.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ScalarStep<'a, 'weights, 'source, 'ctx> {
    binding: &'a ModelBinding,
    cache: &'weights DenseWeightCache<'ctx>,
    txn: &'a QwenStepTxn<'a, 'a>,
    input: &'source ResidualReady,
}
/// The layer a scalar row continues and the prior lineage (index and KV prefix) it continues from.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ScalarContinuation<'a, 'ctx> {
    layer: LayerId,
    prior: &'a ResidentQsaPrior<'ctx>,
}
/// The model binding and its dense weight cache, which a gate-and-Out launch reads weights through.
#[derive(Clone, Copy)]
struct BoundDense<'a, 'ctx> {
    binding: &'a ModelBinding,
    cache: &'a DenseWeightCache<'ctx>,
}
/// The attended values of a row and the head-gate slice they are gated with.
#[derive(Clone, Copy)]
struct GateRows<'a> {
    attended: &'a [f32],
    gate: &'a [f32],
}
/// The gate owner and the native batch workspace a gate-and-Out launch runs on.
struct GateDevices<'a, 'ctx> {
    owner: &'a mut QsaNativeGate<'ctx>,
    workspace: &'a mut NativeBatchWorkspace<'ctx>,
}
/// The five host projections of one input row and the head-gate slice of the full Q.
struct ScalarHost {
    raw: Box<[f32]>,
    k: Box<[f32]>,
    v: Box<[f32]>,
    qfull: Box<[f32]>,
    iq: Box<[f32]>,
    gate: Box<[f32]>,
}
/// The role buffers of one gate-and-Out run: attended, gate, gated, Out.
type GateBuffers<'ctx> = [Option<DeviceBuffer<'ctx>>; 4];

mod scalar_row_admission;
#[allow(unused_imports)]
use scalar_row_admission::check_scalar_shapes;
#[allow(unused_imports)]
use scalar_row_admission::check_scalar_txn;
#[allow(unused_imports)]
use scalar_row_admission::check_txn_input;
#[allow(unused_imports)]
use scalar_row_admission::driver;
#[allow(unused_imports)]
use scalar_row_admission::scalar_gate;
mod scalar_row_run;
#[allow(unused_imports)]
use scalar_row_run::apply_gate;
#[allow(unused_imports)]
use scalar_row_run::upload_gate_inputs;
mod gated_out_projection;
#[allow(unused_imports)]
use gated_out_projection::gate_and_out;
#[allow(unused_imports)]
use gated_out_projection::project_gated_out;
#[allow(unused_imports)]
use gated_out_projection::release_gate_buffers;
