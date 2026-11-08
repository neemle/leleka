//! Genuine current scalar target/MTP continuation of the same live resident
//! layer. Old scalar projection/gate/Out math is retained; no index/page image.
use super::impl_residentqsalayer::mint;
use super::*;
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
type ScalarOwners<'a, 'ctx> =
    (&'a mut QsaNativeDecode<'ctx>, &'a mut OriginalQsaResidentTransport<'ctx>, &'a mut QsaNativeGate<'ctx>);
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

#[path = "qsa_resident_scalar/driver_fn.rs"]
mod driver_fn;
#[allow(unused_imports)]
use driver_fn::check_scalar_shapes;
#[allow(unused_imports)]
use driver_fn::check_scalar_txn;
#[allow(unused_imports)]
use driver_fn::check_txn_input;
#[allow(unused_imports)]
use driver_fn::driver;
#[allow(unused_imports)]
use driver_fn::scalar_gate;
#[path = "qsa_resident_scalar/impl_residentqsascalar.rs"]
mod impl_residentqsascalar;
#[allow(unused_imports)]
use impl_residentqsascalar::apply_gate;
#[allow(unused_imports)]
use impl_residentqsascalar::upload_gate_inputs;
#[path = "qsa_resident_scalar/project_gated_out_fn.rs"]
mod project_gated_out_fn;
#[allow(unused_imports)]
use project_gated_out_fn::gate_and_out;
#[allow(unused_imports)]
use project_gated_out_fn::project_gated_out;
#[allow(unused_imports)]
use project_gated_out_fn::release_gate_buffers;
