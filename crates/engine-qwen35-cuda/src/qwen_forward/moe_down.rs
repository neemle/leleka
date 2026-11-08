//! Step-local actual Down outputs; no host/device pair constructor.
use super::super::moe_weight_cache::{RoutedFiniteOwner, RoutedWorkspaceOwner};
use super::{Error, K, N, Result, download_f32, driver_error, validate_values};
use leleka_cuda_driver::{Context, DeviceBuffer, RoutedFiniteStage, RoutedGroupWorkspace};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DownSelection {
    Routed(usize),
    Shared,
}
/// A completed CPU miss row: the source descriptors it was computed from, the completed values of its batch and the
/// row's index among them.
#[derive(Clone, Copy)]
pub(super) struct CompletedCpuRow<'a> {
    pub(super) keys: &'a [crate::model_binding::qwen4exp_input::MoeWeightDescriptor; 3],
    pub(super) values: &'a super::super::cpu_expert_miss::CpuMissRows,
    pub(super) row_index: usize,
}
pub(super) struct DownScope<'ctx> {
    context: &'ctx Context<'ctx>,
    epoch: Rc<()>,
    failed: Rc<Cell<bool>>,
    routed_finite: Option<Rc<RoutedFiniteOwner<'ctx>>>,
    routed_workspace: Option<Rc<RoutedWorkspaceOwner<'ctx>>>,
}
pub(super) struct RetainedScalar<'ctx> {
    output: TransportBuffer<'ctx>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
}
pub(super) struct TransportBuffer<'ctx> {
    buffer: Option<DeviceBuffer<'ctx>>,
    failed: Rc<Cell<bool>>,
}
pub(super) struct RetainedDown<'ctx> {
    output: TransportBuffer<'ctx>,
    values: Box<[f32]>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
    selection: DownSelection,
}
pub(super) struct ScaledDown<'ctx> {
    output: TransportBuffer<'ctx>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
}
pub(super) struct PackedDown<'ctx> {
    output: TransportBuffer<'ctx>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
    next: usize,
}

/// Private resident destination. Only the closed chunk producer can supply a
/// copy callback; no host/device pair or caller-supplied finite bit is accepted.
pub(super) struct ResidentPackedDown<'ctx> {
    output: TransportBuffer<'ctx>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
    coverage: u16,
    refused: bool,
}

#[cfg(test)]
#[path = "moe_down_reuse_gpu.rs"]
mod moe_down_reuse_gpu;

#[path = "moe_down/impl_downscope.rs"]
mod impl_downscope;
#[path = "moe_down/impl_residentpackeddown.rs"]
mod impl_residentpackeddown;
#[path = "moe_down/impl_retainedscalar.rs"]
mod impl_retainedscalar;
