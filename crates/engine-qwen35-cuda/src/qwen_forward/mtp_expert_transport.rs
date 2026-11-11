//! Closed current-invocation MTP expert transport; canonical host checks stay.
use super::{
    DEVICE_PEAK, Error, FF, K, N, Result, download, moe_driver_error, preflight, validate_route, validate_values,
};
use leleka_cuda_driver::{Context, DenseFormat, DeviceBuffer, ProjectionKind, ProjectionSpec};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    RoutedGu(usize, u32),
    RoutedHidden(usize, u32),
    RoutedDown(usize, u32),
    SharedGate,
    SharedUp,
    SharedHidden,
    SharedDown,
    Scalar,
    Scaled,
    Combined,
    #[cfg(test)]
    Packed,
}
#[cfg(test)]
type Observations = Vec<(Role, Box<[f32]>)>;
#[cfg(test)]
type ObservedOutput = (Box<[f32]>, Observations);
// An actual allocation and its sole full finite readback are joined by this
// private index, exact role and current invocation owner. No caller constructor.
struct Finite {
    index: usize,
    values: Box<[f32]>,
    role: Role,
    invocation: Rc<()>,
}
struct Transport<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: Vec<Option<DeviceBuffer<'ctx>>>,
    invocation: Rc<()>,
    failed: Rc<Cell<bool>>,
    #[cfg(test)]
    observations: Option<Observations>,
}
struct Packed {
    index: usize,
    invocation: Rc<()>,
    ids: [u32; K],
    next: usize,
}

#[cfg(test)]
#[path = "mtp_expert_transport_gpu.rs"]
mod mtp_expert_transport_gpu;

// Test-only old allocation path. No serving arithmetic or ownership changes.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) type FixedReference = (Box<[f32]>, Vec<(String, Box<[f32]>)>);

#[path = "mtp_expert_transport/role.rs"]
mod role;
#[allow(unused_imports)]
use role::at;
#[allow(unused_imports)]
use role::{RoutedExpert, routed};
#[path = "mtp_expert_transport/shared_project.rs"]
mod shared_project;
#[allow(unused_imports)]
use shared_project::compose_inner;
#[cfg(test)]
#[allow(unused_imports)]
use shared_project::compose_observed;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
pub(super) use shared_project::fixed_reference;
#[allow(unused_imports)]
use shared_project::shared;
#[allow(unused_imports)]
use shared_project::shared_project;
#[allow(unused_imports)]
pub(super) use shared_project::{ExpertWeights, SelectedRoute, compose};
