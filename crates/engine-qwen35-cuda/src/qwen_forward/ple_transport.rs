//! Invocation-local PLE transport. Key and Value use selected native F32-input MMVF.
use super::{
    Bf16ProjectionShape, Context, DeviceBuffer, Error, PLE_HC, PLE_HISTORY, PleCandidate, Result, ple_budget,
    ple_download, ple_driver_error, ple_values,
};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Key,
    Value,
    KeyNorm,
    QueryNorm,
    Gate,
    Gated,
    Normalized,
    Conv,
    History,
    Streams,
}
#[cfg(test)]
type Observations = Vec<(Role, Box<[f32]>)>;
#[cfg(test)]
type ObservedOutput = (PleCandidate, Observations);

// Only a producer's own full finite readback can mint this certificate.
struct Finite {
    index: usize,
    values: Box<[f32]>,
    role: Role,
    invocation: Rc<()>,
}
/// The three host rows one PLE composition reads: the token embedding, the residual streams and the conv history.
#[derive(Clone, Copy)]
pub(super) struct PleRows<'a> {
    pub(super) embedding: &'a [f32],
    pub(super) streams: &'a [f32],
    pub(super) history: &'a [f32],
}
struct Transport<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: Vec<Option<DeviceBuffer<'ctx>>>,
    invocation: Rc<()>,
    failed: Rc<Cell<bool>>,
    #[cfg(test)]
    observations: Option<Observations>,
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "ple_key_retained_gpu.rs"]
mod ple_key_retained_gpu;

#[path = "ple_transport/impl_role.rs"]
mod impl_role;
#[allow(unused_imports)]
use impl_role::admit;
#[allow(unused_imports)]
use impl_role::at;
#[allow(unused_imports)]
pub(super) use impl_role::compose;
#[path = "ple_transport/compose_inner_fn.rs"]
mod compose_inner_fn;
#[allow(unused_imports)]
use compose_inner_fn::compose_inner;
#[cfg(test)]
#[allow(unused_imports)]
use compose_inner_fn::compose_observed;
#[allow(unused_imports)]
pub(super) use compose_inner_fn::compose_queued;
