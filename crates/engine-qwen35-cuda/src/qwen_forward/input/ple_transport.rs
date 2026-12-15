//! Invocation-local PLE transport. Key and Value use selected native F32-input MMVF.
use super::{
    Bf16ProjectionShape, Context, DeviceBuffer, Error, PleCandidate, Result, ple_budget, ple_download,
    ple_driver_error, ple_values,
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
    pub(super) dims: leleka_cuda_driver::Dims,
    pub(super) embedding: &'a [f32],
    pub(super) streams: &'a [f32],
    pub(super) history: &'a [f32],
}
struct Transport<'ctx> {
    context: &'ctx Context<'ctx>,
    dims: leleka_cuda_driver::Dims,
    buffers: Vec<Option<DeviceBuffer<'ctx>>>,
    invocation: Rc<()>,
    failed: Rc<Cell<bool>>,
    #[cfg(test)]
    observations: Option<Observations>,
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod ple_key_retained_gpu;

mod role;
use role::admit;
use role::at;
pub(super) use role::compose;
mod ple_inner_composition;
use ple_inner_composition::compose_inner;
#[cfg(test)]
use ple_inner_composition::compose_observed;
pub(super) use ple_inner_composition::compose_queued;
