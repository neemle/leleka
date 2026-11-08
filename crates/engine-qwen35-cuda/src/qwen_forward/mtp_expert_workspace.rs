//! Explicit integer-cache fixed draft MoE storage; original arithmetic/fences stay.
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
    #[cfg(test)]
    InputScales,
    #[cfg(test)]
    HiddenScales,
}
#[cfg(test)]
type Observations = Vec<(Role, Box<[f32]>)>;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
type ObservedOutput = (Box<[f32]>, Observations);
// An actual allocation and its sole full finite readback are joined by this
// private index, exact role and current invocation owner. No caller constructor.
struct Finite {
    index: usize,
    values: Box<[f32]>,
    role: Role,
    invocation: Rc<()>,
}
struct Transport<'lease, 'ctx> {
    storage: &'lease mut FixedBuffers<'ctx>,
    slots: Vec<Slot>,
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

use super::super::{mtp::MtpFrame, session::QwenSession};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding};
const CHARGES: [usize; 17] =
    [10240, 102400, 2720, 320, 5120, 2560, 680, 80, 10240, 2560, 2560, 2560, 10240, 4, 10240, 40, 10240];
pub(in crate::qwen_forward) const ALLOCATED_BYTES: usize = 172804;
#[derive(Clone, Copy)]
#[repr(usize)]
enum Slot {
    Input,
    Packet,
    InputQ,
    InputScales,
    RoutedGu,
    RoutedHidden,
    HiddenQ,
    HiddenScales,
    RoutedDown,
    SharedGate,
    SharedUp,
    SharedHidden,
    SharedDown,
    Scalar,
    Scaled,
    Weights,
    Combined,
}
// Numeric storage only. Production access requires the enclosing binding/cache
// owner plus real current MtpFrame; test code cannot manufacture those proofs.
struct FixedBuffers<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 17],
    failed: bool,
}
pub(in crate::qwen_forward) struct MtpExpertWorkspace<'ctx> {
    binding: BindingIdentity,
    owner: Rc<()>,
    storage: FixedBuffers<'ctx>,
}
/// The draft frame, checked against the model binding and the target session before and after a composition.
pub(in crate::qwen_forward) struct FrameAnchor<'a, 'session> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) frame: &'a MtpFrame,
    pub(in crate::qwen_forward) session: &'a QwenSession<'session>,
}
/// The cache owner token and the device context that must be the ones this workspace was created for.
pub(in crate::qwen_forward) struct WorkspaceClaim<'a, 'ctx> {
    pub(in crate::qwen_forward) owner: &'a Rc<()>,
    pub(in crate::qwen_forward) context: &'a Context<'ctx>,
}
/// What one draft composition reads: the expert bank, the shared-expert matrices, the mixed hidden row and the
/// ids and weights of the ten routed experts.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct ExpertInputs<'a, 'bank, 'shared> {
    pub(in crate::qwen_forward) bank: &'a DeviceBuffer<'bank>,
    pub(in crate::qwen_forward) shared: [&'a DeviceBuffer<'shared>; 4],
    pub(in crate::qwen_forward) mixed: &'a [f32],
    pub(in crate::qwen_forward) ids: [u32; K],
    pub(in crate::qwen_forward) weights: [f32; K],
}
/// The slot a routed expert occupies in the ten-expert route and the expert it selects.
#[derive(Clone, Copy)]
struct RouteSlot {
    slot: usize,
    expert: u32,
}
/// The transport indices of the quantized input values and their scales.
#[derive(Clone, Copy)]
struct QuantizedIndices {
    values: usize,
    scales: usize,
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "mtp_expert_workspace/fixed_workspace_gpu.rs"]
mod fixed_workspace_gpu;

#[path = "mtp_expert_workspace/impl_drop_for_transport.rs"]
mod impl_drop_for_transport;
#[path = "mtp_expert_workspace/impl_role.rs"]
mod impl_role;
#[allow(unused_imports)]
use impl_drop_for_transport::at;
#[allow(unused_imports)]
use impl_drop_for_transport::compose;
#[allow(unused_imports)]
use impl_drop_for_transport::compose_inner;
#[allow(unused_imports)]
use impl_drop_for_transport::routed;
#[allow(unused_imports)]
use impl_drop_for_transport::shared;
#[allow(unused_imports)]
use impl_drop_for_transport::shared_project;
#[path = "mtp_expert_workspace/impl_fixedbuffers.rs"]
mod impl_fixedbuffers;
