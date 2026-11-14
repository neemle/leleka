//! Experimental closed shared FFN/combine queue. Every arithmetic entry is original.
//! Runtime authenticates model/frame/route provenance; this module owns only transport.
use super::{
    Admission, Arguments, Context, DeviceBuffer, Error, Operation, Result, admission, combine, ffi, qwen_ffi,
    registered,
};
use crate::{DenseFormat, ProjectionKind, ProjectionSpec, projection_ranges, projection_shape};

const SIZES: [usize; 11] = [2560, 2560, 2560, 10240, 4, 10240, 10240, 2880, 720, 48, 40];
const TOTAL: usize = 42_092;
const RESERVE: usize = 128 * 1024 * 1024;
const STAGES: [&str; 12] = [
    "gate-quant",
    "gate",
    "up-quant",
    "up",
    "hidden",
    "down-quant",
    "down",
    "scalar",
    "scaled",
    "routed-parts",
    "route-weights",
    "combined",
];
const OPERATIONS: [Operation; 4] =
    [Operation::MoeSwiglu, Operation::MoeSharedScalar, Operation::MoeSharedScale, Operation::MoeCombine];

/// Actual existing shared Gate/Up descriptors, selected independently per role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharedGuKind {
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum SharedDownKind {
    Q8_0,
    Iq4Nl,
}

/// Immutable whole weight owners. No numerical/model provenance is fabricated here.
pub struct SharedExpertWeights<'lease, 'ctx> {
    pub gate: &'lease DeviceBuffer<'ctx>,
    pub up: &'lease DeviceBuffer<'ctx>,
    pub down: &'lease DeviceBuffer<'ctx>,
    pub scalar: &'lease DeviceBuffer<'ctx>,
    pub gu_kind: [SharedGuKind; 2],
    pub down_kind: SharedDownKind,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharedTailRefusal {
    InvalidQ8Activation,
    NonFinite,
    InvalidScalar,
}

/// Completed exclusive loan. A numeric refusal never exposes final model values.
/// Dropping this loan permits a completely overwritten next invocation.
pub struct SharedTailCompletion<'lease, 'ctx> {
    workspace: &'lease mut SharedExpertWorkspace<'ctx>,
    _weights: SharedExpertWeights<'lease, 'lease>,
    _activation: &'lease DeviceBuffer<'lease>,
    _packed: &'lease DeviceBuffer<'lease>,
    statuses: [u32; 12],
    scalar: f32,
    refusal: Option<(SharedTailRefusal, &'static str)>,
    values: Box<[f32]>,
    generation: u64,
}
#[derive(Clone, Copy)]
enum ProjectionStyle {
    Common(ProjectionKind),
    Q5,
    Q6,
}
#[derive(Clone, Copy)]
struct Pair {
    quant: ffi::FunctionHandle,
    project: ffi::FunctionHandle,
    style: ProjectionStyle,
}
struct Kernels {
    gu: [Pair; 4],
    down: [Pair; 2],
    qwen: [ffi::FunctionHandle; 4],
    guard: [ffi::FunctionHandle; 2],
}

/// Eleven fixed owners. Original arithmetic modules stay in the genuine Context cache;
/// the finite helper module is owned here. Create before lazy expert cache growth.
pub struct SharedExpertWorkspace<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 11],
    module: Option<ffi::ModuleHandle>,
    kernels: Option<Kernels>,
    generation: u64,
    failed: bool,
}
enum Command {
    Guard(ffi::FunctionHandle, u32, ffi::MmqResidentArguments),
    Quant(ffi::FunctionHandle, u32, ffi::Q8QuantizeArguments),
    Common(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
    Q5(ffi::FunctionHandle, u32, ffi::Q5ProjectionArguments),
    Q6(ffi::FunctionHandle, u32, ffi::Q6ProjectionArguments),
    Qwen(ffi::FunctionHandle, Operation, Box<Arguments>),
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "qwen_shared_tail_gpu.rs"]
mod shared_tail_gpu;

#[path = "qwen_shared_tail/shared_expert_workspace.rs"]
mod shared_expert_workspace;
#[path = "qwen_shared_tail/shared_expert_workspace_drop.rs"]
mod shared_expert_workspace_drop;
#[path = "qwen_shared_tail/shared_gu_kind.rs"]
mod shared_gu_kind;
#[allow(unused_imports)]
use shared_expert_workspace_drop::append_finite;
#[allow(unused_imports)]
use shared_expert_workspace_drop::append_projection;
#[allow(unused_imports)]
use shared_expert_workspace_drop::first_refusal;
#[allow(unused_imports)]
use shared_expert_workspace_drop::staging;
#[allow(unused_imports)]
use shared_expert_workspace_drop::status_spans;
#[allow(unused_imports)]
use shared_expert_workspace_drop::{ProjectionDims, ProjectionScratch};
